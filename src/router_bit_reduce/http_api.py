"""Pure-stdlib HTTP server and testable router for CNC router-bit alignment."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Tuple
from urllib.parse import parse_qs, urlparse

from router_bit_reduce.engine import RouterBitAlignmentEngine
from router_bit_reduce.tooling_snap_wal.models import (
    CommitConflictError,
    ToolingRuleSpec,
    VersionConflictError,
)


ROUTE_TABLE: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version probe"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route catalog"},
    {"method": "POST", "path": "/api/v1/tooling/matches", "summary": "Submit CNC router-bit batch for alignment"},
    {"method": "GET", "path": "/api/v1/tooling/state", "summary": "Query active rule, weights, rankings, snapshot"},
    {"method": "GET", "path": "/api/v1/tooling/audit", "summary": "Query WAL commits, snapshots, drift audits"},
    {"method": "POST", "path": "/api/v1/tooling/rollback", "summary": "Roll back/publish rule or retract commit"},
)


class ToolingApiRouter:
    """In-process JSON HTTP dispatcher decoupled from sockets for fast unit testing."""

    def __init__(self, engine: RouterBitAlignmentEngine) -> None:
        self._engine = engine

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> Tuple[int, Dict[str, object]]:
        """Route one HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok", "service": "router_bit_reduce",
                "active_rule_version": self._engine.active_rule.version,
                "watermark_ts": self._engine.active_rule.watermark_ts,
            }
        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}
        if upper_method == "GET" and path == "/api/v1/tooling/state":
            return HTTPStatus.OK, self._engine.get_state_summary()
        if upper_method == "GET" and path == "/api/v1/tooling/audit":
            try:
                limit = max(1, min(200, int(query.get("limit", ["20"])[0])))
            except ValueError:
                return HTTPStatus.BAD_REQUEST, {"error": "invalid limit query parameter"}
            return HTTPStatus.OK, self._engine.get_audit_report(limit=limit)
        if upper_method == "POST" and path == "/api/v1/tooling/matches":
            return self._handle_matches(body_bytes)
        if upper_method == "POST" and path == "/api/v1/tooling/rollback":
            return self._handle_rollback(body_bytes)
        return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "method": upper_method, "path": path}

    @staticmethod
    def _parse_json_body(body_bytes: bytes) -> Dict[str, object]:
        """Decode UTF-8 JSON object payload."""
        if not body_bytes:
            return {}
        decoded = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded

    def _handle_matches(self, body_bytes: bytes) -> Tuple[int, Dict[str, object]]:
        """Handle POST /api/v1/tooling/matches."""
        try:
            payload = self._parse_json_body(body_bytes)
            commit_key = str(payload.get("commit_key", "")).strip()
            if not commit_key:
                raise ValueError("commit_key is required")
            raw_records = payload.get("records")
            if not isinstance(raw_records, list) or not raw_records:
                raise ValueError("records must be a non-empty list")
            apply_grad = bool(payload.get("apply_grad_step", True))
            records = self._engine.parse_records(raw_records)
            result = self._engine.submit_match_batch(
                commit_key=commit_key,
                records=records,
                apply_grad_step=apply_grad,
            )
            return HTTPStatus.OK, result
        except CommitConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "commit_conflict", "detail": str(exc)}
        except VersionConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "detail": str(exc)}
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}

    def _handle_rollback(self, body_bytes: bytes) -> Tuple[int, Dict[str, object]]:
        """Handle POST /api/v1/tooling/rollback (supports rollback, publish, retract)."""
        try:
            payload = self._parse_json_body(body_bytes)
            action = str(payload.get("action", "rollback")).strip().lower()
            if action == "retract":
                commit_key = str(payload.get("commit_key", "")).strip()
                if not commit_key:
                    raise ValueError("commit_key is required for retract action")
                reason = str(payload.get("reason", "late_shard_fault"))
                return HTTPStatus.OK, self._engine.retract_batch(commit_key, reason=reason)

            if action == "publish":
                expected = int(payload["expected_active_version"])
                rule_data = payload.get("rule")
                if not isinstance(rule_data, dict):
                    raise ValueError("rule object is required for publish action")
                spec = ToolingRuleSpec(
                    version=int(rule_data["version"]),
                    rule_name=str(rule_data.get("rule_name", f"rule-v{rule_data['version']}")),
                    watermark_ts=int(rule_data["watermark_ts"]),
                    target_chipload_mm=float(rule_data.get("target_chipload_mm", 0.18)),
                    max_grad_norm=float(rule_data.get("max_grad_norm", 1.5)),
                    tearout_limit=float(rule_data.get("tearout_limit", 2.6)),
                    lr_base=float(rule_data.get("lr_base", 0.04)),
                )
                return HTTPStatus.OK, self._engine.publish_rule_version(spec, expected)

            target_version = int(payload["target_version"])
            expected_active = int(
                payload.get("expected_active_version", self._engine.active_rule.version)
            )
            result = self._engine.rollback_rule_version(
                target_version=target_version,
                expected_active_version=expected_active,
            )
            return HTTPStatus.OK, result
        except VersionConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "detail": str(exc)}
        except KeyError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
        except (ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}


def create_http_server(
    engine: RouterBitAlignmentEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer wired to ToolingApiRouter."""
    router = ToolingApiRouter(engine)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: Dict[str, object]) -> None:
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, payload = router.dispatch("GET", self.path)
            self._send_json(status_code, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status_code, payload = router.dispatch("POST", self.path, body)
            self._send_json(status_code, payload)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    return ThreadingHTTPServer((host, port), _Handler)
