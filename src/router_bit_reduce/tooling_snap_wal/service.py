"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic locking and rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional

from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector

from .models import (
    ChiploadSnapshotRecord,
    CommitConflictError,
    CommitReceipt,
    RollbackReceipt,
    ToolingRuleSpec,
    VersionConflictError,
)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tooling_rules (
    version INTEGER PRIMARY KEY, rule_name TEXT NOT NULL, watermark_ts INTEGER NOT NULL,
    target_chipload_mm REAL NOT NULL, max_grad_norm REAL NOT NULL, tearout_limit REAL NOT NULL,
    lr_base REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS cutter_commits (
    commit_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, status TEXT NOT NULL,
    record_count INTEGER NOT NULL, active_count INTEGER NOT NULL, digest TEXT NOT NULL,
    payload_json TEXT NOT NULL, retract_reason TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chipload_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL,
    seq_no INTEGER NOT NULL, weights_json TEXT NOT NULL, accum_json TEXT NOT NULL,
    audit_json TEXT NOT NULL, digest TEXT NOT NULL, created_at INTEGER NOT NULL,
    UNIQUE(rule_version, seq_no)
);
"""


class ToolingSnapWalService:
    """Persists CNC tooling rules, idempotent batch commits, and chipload snapshots."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else "unknown"

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> ToolingRuleSpec:
        return ToolingRuleSpec(
            int(row["version"]), str(row["rule_name"]), int(row["watermark_ts"]),
            float(row["target_chipload_mm"]), float(row["max_grad_norm"]),
            float(row["tearout_limit"]), float(row["lr_base"]), bool(row["is_active"]),
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> ChiploadSnapshotRecord:
        w = json.loads(str(row["weights_json"]))
        weights = RankWeightVector(
            int(w["rule_version"]), float(w["rpm_weight"]), float(w["chipload_weight"]),
            float(w["density_weight"]), float(w["helix_weight"]), float(w["raw_score_weight"]),
        )
        return ChiploadSnapshotRecord(
            int(row["snapshot_id"]), int(row["rule_version"]), int(row["seq_no"]),
            weights, json.loads(str(row["accum_json"])), json.loads(str(row["audit_json"])),
            str(row["digest"]),
        )

    def _insert_rule(self, rule: ToolingRuleSpec, active: int) -> None:
        self._conn.execute(
            "INSERT INTO tooling_rules (version, rule_name, watermark_ts, target_chipload_mm, "
            "max_grad_norm, tearout_limit, lr_base, is_active, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (
                rule.version, rule.rule_name, rule.watermark_ts, rule.target_chipload_mm,
                rule.max_grad_norm, rule.tearout_limit, rule.lr_base, active, int(time.time()),
            ),
        )

    def ensure_default_rule(self, default_rule: ToolingRuleSpec) -> ToolingRuleSpec:
        """Insert initial rule version if table is empty and return active rule."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute("SELECT * FROM tooling_rules WHERE is_active = 1 LIMIT 1;").fetchone()
            if row is not None:
                self._conn.execute("COMMIT;")
                return self._row_to_rule(row)
            self._insert_rule(default_rule, 1)
            self._conn.execute("COMMIT;")
            return default_rule
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_active_rule(self) -> ToolingRuleSpec:
        row = self._conn.execute("SELECT * FROM tooling_rules WHERE is_active = 1 LIMIT 1;").fetchone()
        if row is None:
            raise KeyError("no active tooling rule initialized")
        return self._row_to_rule(row)

    def list_rules(self) -> List[ToolingRuleSpec]:
        rows = self._conn.execute("SELECT * FROM tooling_rules ORDER BY version ASC;").fetchall()
        return [self._row_to_rule(r) for r in rows]

    def publish_rule(self, new_rule: ToolingRuleSpec, expected_active_version: int) -> ToolingRuleSpec:
        """Atomically publish and activate a new rule version with optimistic locking."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = self._conn.execute("SELECT version FROM tooling_rules WHERE is_active = 1 LIMIT 1;").fetchone()
            active_ver = int(cur["version"]) if cur is not None else 0
            if active_ver != expected_active_version:
                raise VersionConflictError(f"expected active rule v{expected_active_version}, found v{active_ver}")
            if new_rule.version <= active_ver:
                raise VersionConflictError(f"new rule version {new_rule.version} must exceed active v{active_ver}")
            self._conn.execute("UPDATE tooling_rules SET is_active = 0 WHERE is_active = 1;")
            self._insert_rule(new_rule, 1)
            self._conn.execute("COMMIT;")
            return ToolingRuleSpec(
                new_rule.version, new_rule.rule_name, new_rule.watermark_ts,
                new_rule.target_chipload_mm, new_rule.max_grad_norm,
                new_rule.tearout_limit, new_rule.lr_base, True,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def register_commit(
        self, commit_key: str, rule_version: int, record_count: int,
        active_count: int, digest: str, payload: Dict[str, object],
    ) -> CommitReceipt:
        """Idempotently register a batch commit key inside a BEGIN IMMEDIATE lock."""
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute("SELECT * FROM cutter_commits WHERE commit_key = ?;", (commit_key,)).fetchone()
            if row is not None:
                if str(row["digest"]) != digest:
                    raise CommitConflictError(f"commit key '{commit_key}' digest mismatch on replay")
                self._conn.execute("COMMIT;")
                return CommitReceipt(
                    str(row["commit_key"]), int(row["rule_version"]), str(row["status"]), True,
                    int(row["record_count"]), int(row["active_count"]), str(row["digest"]), str(row["payload_json"]),
                )
            self._conn.execute(
                "INSERT INTO cutter_commits (commit_key, rule_version, status, record_count, active_count, "
                "digest, payload_json, retract_reason, created_at) VALUES (?, ?, 'COMMITTED', ?, ?, ?, ?, '', ?);",
                (commit_key, rule_version, record_count, active_count, digest, payload_json, int(time.time())),
            )
            self._conn.execute("COMMIT;")
            return CommitReceipt(
                commit_key, rule_version, "COMMITTED", False, record_count, active_count, digest, payload_json
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def retract_commit(self, commit_key: str, reason: str = "late_shard_fault") -> CommitReceipt:
        """Atomically mark a committed batch key as RETRACTED and return its payload."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute("SELECT * FROM cutter_commits WHERE commit_key = ?;", (commit_key,)).fetchone()
            if row is None:
                raise KeyError(f"commit key '{commit_key}' not found")
            already = str(row["status"]) == "RETRACTED"
            if not already:
                self._conn.execute(
                    "UPDATE cutter_commits SET status = 'RETRACTED', retract_reason = ? WHERE commit_key = ?;",
                    (reason, commit_key),
                )
            self._conn.execute("COMMIT;")
            return CommitReceipt(
                str(row["commit_key"]), int(row["rule_version"]), "RETRACTED", already,
                int(row["record_count"]), int(row["active_count"]), str(row["digest"]), str(row["payload_json"]),
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def save_snapshot(
        self, rule_version: int, expected_seq: int, weights: RankWeightVector,
        accumulator_payload: Dict[str, object], audit_payload: Dict[str, object],
    ) -> ChiploadSnapshotRecord:
        """Persist version-scoped chipload snapshot with optimistic sequence guard."""
        w_json = json.dumps(weights.__dict__, sort_keys=True, separators=(",", ":"))
        a_json = json.dumps(accumulator_payload, sort_keys=True, separators=(",", ":"))
        u_json = json.dumps(audit_payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(f"{rule_version}:{expected_seq}:{w_json}:{a_json}".encode("utf-8")).hexdigest()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq_no), 0) AS max_seq FROM chipload_snapshots WHERE rule_version = ?;",
                (rule_version,),
            ).fetchone()
            current_seq = int(row["max_seq"]) if row is not None else 0
            if current_seq != expected_seq:
                raise VersionConflictError(
                    f"snapshot seq conflict on v{rule_version}: expected {expected_seq}, got {current_seq}"
                )
            next_seq = current_seq + 1
            cur = self._conn.execute(
                "INSERT INTO chipload_snapshots (rule_version, seq_no, weights_json, accum_json, audit_json, "
                "digest, created_at) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (rule_version, next_seq, w_json, a_json, u_json, digest, int(time.time())),
            )
            snap_id = int(cur.lastrowid or 0)
            self._conn.execute("COMMIT;")
            return ChiploadSnapshotRecord(
                snap_id, rule_version, next_seq, weights, accumulator_payload, audit_payload, digest
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_latest_snapshot(self, rule_version: int) -> Optional[ChiploadSnapshotRecord]:
        row = self._conn.execute(
            "SELECT * FROM chipload_snapshots WHERE rule_version = ? ORDER BY seq_no DESC LIMIT 1;",
            (rule_version,),
        ).fetchone()
        return self._row_to_snapshot(row) if row is not None else None

    def rollback_to_version(self, target_version: int, expected_active_version: int) -> RollbackReceipt:
        """Atomically roll back active rule version and return restored snapshot."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            cur = self._conn.execute("SELECT version FROM tooling_rules WHERE is_active = 1 LIMIT 1;").fetchone()
            if cur is None:
                raise KeyError("no active tooling rule")
            active_ver = int(cur["version"])
            if active_ver != expected_active_version:
                raise VersionConflictError(
                    f"rollback expected active v{expected_active_version}, found v{active_ver}"
                )
            target_row = self._conn.execute("SELECT * FROM tooling_rules WHERE version = ?;", (target_version,)).fetchone()
            if target_row is None:
                raise KeyError(f"target rule version v{target_version} does not exist")
            self._conn.execute("UPDATE tooling_rules SET is_active = 0 WHERE is_active = 1;")
            self._conn.execute("UPDATE tooling_rules SET is_active = 1 WHERE version = ?;", (target_version,))
            snap_row = self._conn.execute(
                "SELECT * FROM chipload_snapshots WHERE rule_version = ? ORDER BY seq_no DESC LIMIT 1;", (target_version,)
            ).fetchone()
            self._conn.execute("COMMIT;")
            return RollbackReceipt(
                active_ver,
                self._row_to_rule(self._conn.execute("SELECT * FROM tooling_rules WHERE version = ?;", (target_version,)).fetchone()),
                self._row_to_snapshot(snap_row) if snap_row is not None else None,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def audit_summary(self, limit: int = 20) -> Dict[str, object]:
        commits = self._conn.execute(
            "SELECT commit_key, rule_version, status, record_count, active_count, digest, retract_reason "
            "FROM cutter_commits ORDER BY created_at DESC, commit_key DESC LIMIT ?;",
            (limit,),
        ).fetchall()
        snaps = self._conn.execute(
            "SELECT snapshot_id, rule_version, seq_no, digest FROM chipload_snapshots ORDER BY snapshot_id DESC LIMIT ?;",
            (limit,),
        ).fetchall()
        return {
            "journal_mode": self.journal_mode(),
            "commit_count": len(commits),
            "snapshot_count": len(snaps),
            "commits": [dict(r) for r in commits],
            "snapshots": [dict(r) for r in snaps],
        }
