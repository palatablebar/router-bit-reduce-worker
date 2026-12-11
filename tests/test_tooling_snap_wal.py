"""Unit tests for tooling_snap_wal SQLite WAL locking, idempotency, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector
from router_bit_reduce.tooling_snap_wal.models import (
    CommitConflictError,
    ToolingRuleSpec,
    VersionConflictError,
)
from router_bit_reduce.tooling_snap_wal.service import ToolingSnapWalService


class TestToolingSnapWal(unittest.TestCase):
    """Verify WAL mode, optimistic locking, idempotent replay, retraction, and rollback."""

    def _default_rule(self, version: int = 1) -> ToolingRuleSpec:
        return ToolingRuleSpec(
            version=version,
            rule_name=f"cnc-rule-v{version}",
            watermark_ts=1700001000 + version * 100,
            target_chipload_mm=0.18,
            max_grad_norm=1.5,
            tearout_limit=2.6,
            lr_base=0.04,
        )

    def test_file_backed_db_activates_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = os.path.join(tmp, "tooling.db")
            svc = ToolingSnapWalService(db_path=db_file)
            try:
                self.assertEqual(svc.journal_mode(), "wal")
                active = svc.ensure_default_rule(self._default_rule(1))
                self.assertEqual(active.version, 1)
            finally:
                svc.close()

    def test_optimistic_lock_rejects_stale_rule_publish(self) -> None:
        svc = ToolingSnapWalService(":memory:")
        try:
            svc.ensure_default_rule(self._default_rule(1))
            v2 = svc.publish_rule(self._default_rule(2), expected_active_version=1)
            self.assertEqual(v2.version, 2)
            with self.assertRaises(VersionConflictError):
                svc.publish_rule(self._default_rule(3), expected_active_version=1)
            self.assertEqual(svc.get_active_rule().version, 2)
        finally:
            svc.close()

    def test_idempotent_commit_replay_and_digest_conflict(self) -> None:
        svc = ToolingSnapWalService(":memory:")
        try:
            svc.ensure_default_rule(self._default_rule(1))
            r1 = svc.register_commit("batch-001", 1, 10, 8, "digest-abc", {"k": 1})
            self.assertFalse(r1.replayed)
            self.assertEqual(r1.status, "COMMITTED")

            r2 = svc.register_commit("batch-001", 1, 10, 8, "digest-abc", {"k": 1})
            self.assertTrue(r2.replayed)

            with self.assertRaises(CommitConflictError):
                svc.register_commit("batch-001", 1, 10, 8, "digest-different", {"k": 2})
        finally:
            svc.close()

    def test_retract_commit_transitions_status_idempotently(self) -> None:
        svc = ToolingSnapWalService(":memory:")
        try:
            svc.ensure_default_rule(self._default_rule(1))
            svc.register_commit("late-shard-7", 1, 4, 4, "dig-7", {"buckets": {}})
            ret1 = svc.retract_commit("late-shard-7", reason="chipped_flute")
            self.assertEqual(ret1.status, "RETRACTED")
            self.assertFalse(ret1.replayed)

            ret2 = svc.retract_commit("late-shard-7", reason="chipped_flute")
            self.assertEqual(ret2.status, "RETRACTED")
            self.assertTrue(ret2.replayed)
            with self.assertRaises(KeyError):
                svc.retract_commit("nonexistent-key")
        finally:
            svc.close()

    def test_snapshot_optimistic_sequence_guard(self) -> None:
        svc = ToolingSnapWalService(":memory:")
        try:
            svc.ensure_default_rule(self._default_rule(1))
            w = RankWeightVector(rule_version=1)
            s1 = svc.save_snapshot(1, 0, w, {"buckets": {}}, {"ok": True})
            self.assertEqual(s1.seq_no, 1)
            with self.assertRaises(VersionConflictError):
                svc.save_snapshot(1, 0, w, {"buckets": {}}, {"ok": True})
            s2 = svc.save_snapshot(1, 1, w, {"buckets": {"a": 1}}, {"ok": True})
            self.assertEqual(s2.seq_no, 2)
            latest = svc.get_latest_snapshot(1)
            assert latest is not None
            self.assertEqual(latest.seq_no, 2)
        finally:
            svc.close()

    def test_rollback_restores_prior_rule_and_snapshot(self) -> None:
        svc = ToolingSnapWalService(":memory:")
        try:
            svc.ensure_default_rule(self._default_rule(1))
            w1 = RankWeightVector(rule_version=1, chipload_weight=0.55)
            snap1 = svc.save_snapshot(1, 0, w1, {"tag": "v1-state"}, {"n": 1})
            svc.publish_rule(self._default_rule(2), expected_active_version=1)
            w2 = RankWeightVector(rule_version=2, chipload_weight=0.12)
            svc.save_snapshot(2, 0, w2, {"tag": "v2-state"}, {"n": 2})

            rb = svc.rollback_to_version(target_version=1, expected_active_version=2)
            self.assertEqual(rb.previous_version, 2)
            self.assertEqual(rb.active_rule.version, 1)
            assert rb.restored_snapshot is not None
            self.assertEqual(rb.restored_snapshot.digest, snap1.digest)
            self.assertEqual(rb.restored_snapshot.weights.chipload_weight, 0.55)
            self.assertEqual(svc.get_active_rule().version, 1)
        finally:
            svc.close()

    def test_audit_summary_lists_commits_and_snapshots(self) -> None:
        svc = ToolingSnapWalService(":memory:")
        try:
            svc.ensure_default_rule(self._default_rule(1))
            svc.register_commit("c-1", 1, 5, 5, "d-1", {"x": 1})
            svc.save_snapshot(1, 0, RankWeightVector(rule_version=1), {}, {})
            audit = svc.audit_summary(limit=10)
            self.assertEqual(audit["commit_count"], 1)
            self.assertEqual(audit["snapshot_count"], 1)
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
