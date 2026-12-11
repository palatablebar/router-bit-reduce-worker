"""Integration tests for CLI commands and pure-stdlib HTTP API routing."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from dataclasses import asdict

from router_bit_reduce.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from router_bit_reduce.cutter_parity_probe.models import SyntheticBatchSpec
from router_bit_reduce.cutter_parity_probe.service import CutterParityProbeService
from router_bit_reduce.engine import RouterBitAlignmentEngine
from router_bit_reduce.http_api import ToolingApiRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    """Verify CLI subcommands, HTTP router endpoints, rollback, and socket smoke."""

    def _raw_batch(self, count: int = 12, seed: int = 9922) -> list[dict]:
        probe = CutterParityProbeService()
        recs = probe.generate_synthetic_batch(
            SyntheticBatchSpec(
                item_count=count,
                seed=seed,
                watermark_ts=1700001000,
                include_masked=True,
                include_future=True,
            )
        )
        return [asdict(r) for r in recs]

    def test_cli_demo_returns_parity_and_checkpoint_summary(self) -> None:
        out = run_demo_command(db_path=":memory:", items=24)
        self.assertEqual(out["command"], "demo")
        self.assertTrue(out["parity_all_passed"])
        self.assertTrue(out["idempotent_replay_detected"])
        self.assertTrue(out["retraction_exact_match"])
        self.assertLessEqual(float(out["parity_max_delta"]), 1e-12)
        self.assertTrue(bool(out["checkpoint_digest"]))

    def test_cli_bench_reports_throughput_and_tracemalloc_peak(self) -> None:
        out = run_bench_command(items=80, batches=4)
        self.assertEqual(out["command"], "bench")
        self.assertEqual(out["items_processed"], 80)
        self.assertGreater(float(out["throughput_items_per_sec"]), 0.0)
        self.assertGreater(int(out["peak_memory_bytes"]), 0)

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        out = run_fault_replay_command(items=24)
        self.assertEqual(out["command"], "fault-replay")
        self.assertTrue(out["all_faults_passed"])
        self.assertTrue(out["retract_exact_restored"])
        self.assertTrue(out["version_conflict_guarded"])
        self.assertTrue(out["rollback_exact_restored"])

    def test_http_healthz_routes_and_404(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            router = ToolingApiRouter(engine)
            s_health, p_health = router.dispatch("GET", "/healthz")
            self.assertEqual(s_health, 200)
            self.assertEqual(p_health["status"], "ok")
            self.assertEqual(p_health["active_rule_version"], 1)

            s_routes, p_routes = router.dispatch("GET", "/routes")
            self.assertEqual(s_routes, 200)
            paths = {r["path"] for r in p_routes["routes"]}
            self.assertIn("/api/v1/tooling/matches", paths)
            self.assertIn("/api/v1/tooling/state", paths)
            self.assertIn("/api/v1/tooling/audit", paths)
            self.assertIn("/api/v1/tooling/rollback", paths)

            s_404, p_404 = router.dispatch("GET", "/api/v1/tooling/does-not-exist")
            self.assertEqual(s_404, 404)
            self.assertEqual(p_404["error"], "route_not_found")
        finally:
            engine.close()

    def test_http_matches_idempotency_state_and_audit(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            router = ToolingApiRouter(engine)
            body = json.dumps(
                {"commit_key": "http-b1", "records": self._raw_batch(14, 7001)}
            ).encode("utf-8")

            s1, p1 = router.dispatch("POST", "/api/v1/tooling/matches", body)
            self.assertEqual(s1, 200)
            self.assertFalse(p1["replayed"])
            self.assertGreater(int(p1["approved_count"]), 0)

            s2, p2 = router.dispatch("POST", "/api/v1/tooling/matches", body)
            self.assertEqual(s2, 200)
            self.assertTrue(p2["replayed"])

            s_state, p_state = router.dispatch("GET", "/api/v1/tooling/state")
            self.assertEqual(s_state, 200)
            self.assertEqual(p_state["snapshot_seq"], 1)

            s_audit, p_audit = router.dispatch("GET", "/api/v1/tooling/audit?limit=10")
            self.assertEqual(s_audit, 200)
            self.assertEqual(p_audit["wal"]["commit_count"], 1)
        finally:
            engine.close()

    def test_http_publish_retract_and_rollback_endpoints(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            router = ToolingApiRouter(engine)
            b1 = json.dumps(
                {"commit_key": "c-base", "records": self._raw_batch(10, 8101)}
            ).encode("utf-8")
            _, p_base = router.dispatch("POST", "/api/v1/tooling/matches", b1)
            base_digest = p_base["ranking_digest"]

            b2 = json.dumps(
                {"commit_key": "c-late", "records": self._raw_batch(6, 8102)}
            ).encode("utf-8")
            router.dispatch("POST", "/api/v1/tooling/matches", b2)

            s_ret, p_ret = router.dispatch(
                "POST",
                "/api/v1/tooling/rollback",
                json.dumps({"action": "retract", "commit_key": "c-late"}).encode("utf-8"),
            )
            self.assertEqual(s_ret, 200)
            self.assertEqual(p_ret["ranking_digest"], base_digest)

            s_pub, _ = router.dispatch(
                "POST",
                "/api/v1/tooling/rollback",
                json.dumps(
                    {
                        "action": "publish",
                        "expected_active_version": 1,
                        "rule": {
                            "version": 2,
                            "rule_name": "hardwood-v2",
                            "watermark_ts": 1700001500,
                            "tearout_limit": 2.1,
                        },
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(s_pub, 200)

            s_rb, p_rb = router.dispatch(
                "POST",
                "/api/v1/tooling/rollback",
                json.dumps({"target_version": 1, "expected_active_version": 2}).encode("utf-8"),
            )
            self.assertEqual(s_rb, 200)
            self.assertEqual(p_rb["active_rule"]["version"], 1)
            self.assertEqual(p_rb["ranking_digest"], base_digest)
        finally:
            engine.close()

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        server = create_http_server(engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            engine.close()


if __name__ == "__main__":
    unittest.main()
