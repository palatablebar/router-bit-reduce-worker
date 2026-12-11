"""Machine-level risk isolation, tool-change decisions, and disposition parity tests.

Covers the production requirements:
- a worn spindle quarantines only its own (species, cutter_profile, machine) bucket;
- isolated cutters leave that machine's recommendations and never skew other scores;
- healthy machines keep the same cutter available;
- split/shuffled/sharded execution produces identical recommendations and
  dispositions as the whole batch, including dull, extreme-RPM, and
  constant-RPM batches;
- the match API decides whether to change cutters and explains why.
"""

from __future__ import annotations

import json
import threading
import unittest

from router_bit_reduce.cutter_parity_probe.service import CutterParityProbeService
from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector
from router_bit_reduce.cutter_rank_reduce.service import CutterRankReduceService
from router_bit_reduce.engine import RouterBitAlignmentEngine
from router_bit_reduce.flute_feed_norm.models import NormalizedCutterFeatures
from router_bit_reduce.http_api import ToolingApiRouter
from router_bit_reduce.tearout_risk_gate.models import TearoutGateConfig
from router_bit_reduce.tearout_risk_gate.service import TearoutRiskGateService
from router_bit_reduce.timber_spec_ingest.models import CutterCandidateRecord

WATERMARK = 1700001000
HEALTHY_SHARDS = ("cnc-south-a", "cnc-north-b", "cnc-south-b")
WORN_SHARD = "cnc-north-a"


def _record(
    cid: str,
    species: str,
    profile: str,
    shard: str,
    feed: float,
    rpm: float = 18000.0,
    density: float = 740.0,
    raw: float = 3.0,
    flutes: int = 2,
    helix: float = 32.0,
    ts: int = 1700000000,
) -> CutterCandidateRecord:
    return CutterCandidateRecord(
        cid, species, profile, shard, ts, density, rpm, feed, flutes, helix, raw
    )


def _worn_spindle_records(include_alternative: bool = True) -> list[CutterCandidateRecord]:
    """One worn spindle (cnc-north-a) overfeeds spiral_upcut on OAK; others healthy."""
    records: list[CutterCandidateRecord] = []
    idx = 0
    for shard in (*HEALTHY_SHARDS, WORN_SHARD):
        worn = shard == WORN_SHARD
        for _ in range(3):
            idx += 1
            feed = 0.5 * 18000.0 * 2 if worn else 0.18 * 18000.0 * 2
            records.append(_record(f"R-{idx:03d}", "OAK", "spiral_upcut", shard, feed, raw=3.0))
        if include_alternative:
            for _ in range(2):
                idx += 1
                records.append(
                    _record(f"R-{idx:03d}", "OAK", "compression_2flute", shard, 0.18 * 18000.0 * 2, raw=2.9, helix=35.0)
                )
    return records


def _feat(
    cid: str,
    species: str,
    profile: str,
    shard: str,
    raw: float,
    rpm_z: float = 0.2,
    chip_delta: float = 0.05,
    active: bool = True,
) -> NormalizedCutterFeatures:
    return NormalizedCutterFeatures(
        candidate_id=cid, species_code=species, cutter_profile=profile, shard_id=shard,
        event_ts=1700000200, rule_version=1, active_mask=active,
        rpm_zscore=rpm_z if active else 0.0, chipload_zscore=0.1 if active else 0.0,
        chipload_target_delta=chip_delta if active else 0.0,
        density_ratio=1.05 if active else 0.0, helix_factor=0.52 if active else 0.0,
        raw_rank_score=raw if active else 0.0, zero_variance_guarded=False,
    )


class TestMachineLevelIsolation(unittest.TestCase):
    """A single worn spindle must not pull the cutter away from healthy machines."""

    def test_worn_spindle_quarantined_only_on_its_machine(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            res = engine.submit_match_batch("worn-1", _worn_spindle_records())
        finally:
            engine.close()
        self.assertEqual(res["isolated_bucket_count"], 1)
        audits = res["quarantined_audits"]
        self.assertEqual(len(audits), 1)
        audit = audits[0]
        self.assertEqual(audit["shard_id"], WORN_SHARD)
        self.assertEqual(audit["cutter_profile"], "spiral_upcut")
        self.assertEqual(audit["reason"], "tearout_index_exceeded")

        machine_rankings = res["machine_rankings"]
        worn_profiles = [e["cutter_profile"] for e in machine_rankings[WORN_SHARD]]
        self.assertNotIn("spiral_upcut", worn_profiles)
        self.assertIn("compression_2flute", worn_profiles)
        for shard in HEALTHY_SHARDS:
            healthy_profiles = [e["cutter_profile"] for e in machine_rankings[shard]]
            self.assertIn("spiral_upcut", healthy_profiles)

    def test_isolated_contribution_removed_from_fleet_scores(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            res = engine.submit_match_batch("worn-1", _worn_spindle_records())
        finally:
            engine.close()
        approved = {
            (e["species_code"], e["cutter_profile"]): e for e in res["approved_rankings"]
        }
        # The worn shard's 3 records are excluded: 9 healthy spiral_upcut remain.
        self.assertEqual(approved[("OAK", "spiral_upcut")]["active_count"], 9)
        self.assertEqual(approved[("OAK", "compression_2flute")]["active_count"], 8)

    def test_effective_scores_match_healthy_only_reduction_exactly(self) -> None:
        reduce_svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        gate = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        healthy = [_feat(f"h-{i}", "OAK", "spiral_upcut", "cnc-good", 3.0, chip_delta=0.02) for i in range(3)]
        bad = [_feat(f"b-{i}", "OAK", "spiral_upcut", "cnc-bad", 9.9, chip_delta=1.9) for i in range(3)]
        report = gate.evaluate_state(reduce_svc.reduce_shard(healthy + bad, "mix"), reduce_svc)
        healthy_rank = reduce_svc.finalize_ranking(reduce_svc.reduce_shard(healthy, "healthy"))
        effective = next(e for e in report.approved_entries if e.cutter_profile == "spiral_upcut")
        baseline = healthy_rank.ranked_entries[0]
        self.assertEqual(effective.active_count, baseline.active_count)
        self.assertEqual(effective.mean_composite_score, baseline.mean_composite_score)

    def test_masked_dull_records_never_enter_machine_buckets(self) -> None:
        reduce_svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        feats = [
            _feat("d-1", "OAK", "spiral_upcut", "cnc-a", 5.0, active=False),
            _feat("a-1", "OAK", "spiral_upcut", "cnc-a", 3.0),
        ]
        state = reduce_svc.reduce_shard(feats, "s")
        bucket = state.shard_buckets["OAK::spiral_upcut::cnc-a"]
        self.assertEqual(bucket.active_count, 1)
        self.assertEqual(bucket.masked_count, 1)
        gate = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        report = gate.evaluate_state(state, reduce_svc)
        self.assertEqual(report.quarantined_count, 0)


class TestCutterChangeDecisions(unittest.TestCase):
    """The match interface must decide whether to change cutters and explain why."""

    def test_switch_cutter_when_approved_alternative_exists(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            res = engine.submit_match_batch("worn-1", _worn_spindle_records())
        finally:
            engine.close()
        decisions = res["cutter_change_decisions"]
        self.assertEqual(len(decisions), 1)
        decision = decisions[0]
        self.assertEqual(decision["shard_id"], WORN_SHARD)
        self.assertEqual(decision["decision"], "switch_cutter")
        self.assertEqual(decision["recommended_cutter"], "compression_2flute")
        self.assertIn("tearout_index_exceeded", decision["reason"])
        self.assertTrue(decision["reason"])

    def test_stop_and_inspect_when_no_alternative_remains(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            res = engine.submit_match_batch(
                "worn-no-alt", _worn_spindle_records(include_alternative=False)
            )
        finally:
            engine.close()
        decisions = [d for d in res["cutter_change_decisions"] if d["shard_id"] == WORN_SHARD]
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["decision"], "stop_and_inspect")
        self.assertEqual(decisions[0]["recommended_cutter"], "")
        self.assertIn("no approved alternative", decisions[0]["reason"])

    def test_keep_running_for_warning_level_risk(self) -> None:
        reduce_svc = CutterRankReduceService(RankWeightVector(rule_version=1))
        gate = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        feats = [_feat(f"h-{i}", "OAK", "spiral_upcut", "cnc-good", 3.0) for i in range(3)]
        feats += [_feat(f"w-{i}", "OAK", "spiral_upcut", "cnc-warn", 3.0, rpm_z=2.5) for i in range(3)]
        report = gate.evaluate_state(reduce_svc.reduce_shard(feats, "s"), reduce_svc)
        self.assertEqual(report.quarantined_count, 0)
        keep = [d for d in report.change_decisions if d.decision == "keep_running"]
        self.assertEqual(len(keep), 1)
        self.assertEqual(keep[0].shard_id, "cnc-warn")
        self.assertIn("below quarantine limits", keep[0].reason)

    def test_healthy_batch_has_no_change_decisions(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            records = [
                _record(f"H-{i:03d}", "OAK", "spiral_upcut", f"cnc-{i % 3}", 0.18 * 18000.0 * 2)
                for i in range(12)
            ]
            res = engine.submit_match_batch("healthy-1", records)
        finally:
            engine.close()
        self.assertEqual(res["quarantined_count"], 0)
        self.assertEqual(res["cutter_change_decisions"], [])
        self.assertEqual(res["isolated_bucket_count"], 0)


class TestDispositionParityAcrossModes(unittest.TestCase):
    """Split/shuffled/sharded execution must match whole-batch dispositions."""

    def _assert_parity(self, records: list[CutterCandidateRecord]) -> None:
        probe = CutterParityProbeService(tolerance=1e-12)
        report = probe.verify_five_state_parity(records, rule_version=1, watermark_ts=WATERMARK)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.disposition_all_matched)
        self.assertLessEqual(report.max_overall_delta, 1e-12)
        for comp in report.comparisons:
            self.assertTrue(comp.disposition_exact_match, comp.mode_name)

    def test_worn_spindle_batch_disposition_parity(self) -> None:
        self._assert_parity(_worn_spindle_records())

    def test_constant_rpm_zero_variance_batch_parity(self) -> None:
        records: list[CutterCandidateRecord] = []
        profiles = (("spiral_upcut", 2, 32.0), ("straight_carbide", 2, 12.0), ("flush_trim_3flute", 3, 28.0))
        idx = 0
        for sp in ("OAK", "WALNUT", "MAPLE", "BIRCH"):
            for profile, flutes, helix in profiles:
                for shard in ("cnc-north-a", "cnc-south-a"):
                    for k in range(2):
                        idx += 1
                        feed = (0.15 + 0.01 * ((idx + k) % 5)) * 18000.0 * flutes
                        records.append(
                            CutterCandidateRecord(
                                f"C-{idx:04d}", sp, profile, shard, WATERMARK - 100 - idx,
                                640.0 + 13 * (idx % 7), 18000.0, feed, flutes, helix,
                                1.5 + 0.1 * (idx % 9), idx % 13 == 0, False,
                            )
                        )
        self._assert_parity(records)

    def test_extreme_rpm_and_score_spike_batch_parity(self) -> None:
        from router_bit_reduce.cutter_parity_probe.models import SyntheticBatchSpec

        probe = CutterParityProbeService()
        records = probe.generate_synthetic_batch(
            SyntheticBatchSpec(48, 9922, WATERMARK, True, True, 1e8, True)
        )
        self._assert_parity(records)

    def test_dull_heavy_batch_parity(self) -> None:
        records: list[CutterCandidateRecord] = []
        for i in range(36):
            shard = ("cnc-north-a", "cnc-south-a", "cnc-north-b")[i % 3]
            records.append(
                CutterCandidateRecord(
                    f"D-{i:04d}", "OAK" if i % 2 else "MAPLE", "spiral_upcut", shard,
                    WATERMARK - 50 - i, 700.0 + (i % 5) * 11.0, 18000.0 + (i % 4) * 120.0,
                    0.17 * 18000.0 * 2, 2, 30.0, 2.0 + 0.05 * (i % 7),
                    i % 3 == 1, i % 11 == 4,
                )
            )
        self._assert_parity(records)


class TestEngineConcurrencyAndHttp(unittest.TestCase):
    """Concurrent submissions stay consistent; HTTP exposes the new dispositions."""

    def test_concurrent_split_submissions_match_sequential(self) -> None:
        probe = CutterParityProbeService()
        from router_bit_reduce.cutter_parity_probe.models import SyntheticBatchSpec

        batches = [
            probe.generate_synthetic_batch(
                SyntheticBatchSpec(12, 5000 + n, WATERMARK, True, False, 0.0, False)
            )
            for n in range(4)
        ]

        def run_sequential() -> dict:
            engine = RouterBitAlignmentEngine(":memory:")
            try:
                for n, batch in enumerate(batches):
                    engine.submit_match_batch(f"seq-{n}", batch, apply_grad_step=False)
                return engine.get_state_summary()
            finally:
                engine.close()

        def run_concurrent() -> dict:
            engine = RouterBitAlignmentEngine(":memory:")
            try:
                threads = [
                    threading.Thread(
                        target=engine.submit_match_batch,
                        args=(f"seq-{n}", batch),
                        kwargs={"apply_grad_step": False},
                    )
                    for n, batch in enumerate(batches)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30.0)
                return engine.get_state_summary()
            finally:
                engine.close()

        sequential = run_sequential()
        concurrent = run_concurrent()
        self.assertEqual(sequential["state_digest"], concurrent["state_digest"])
        self.assertEqual(sequential["ranking_digest"], concurrent["ranking_digest"])
        self.assertEqual(
            sequential["effective_ranking_digest"], concurrent["effective_ranking_digest"]
        )
        self.assertEqual(
            sequential["quarantined_audits"], concurrent["quarantined_audits"]
        )

    def test_http_matches_response_exposes_machine_dispositions(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            router = ToolingApiRouter(engine)
            body = json.dumps(
                {
                    "commit_key": "http-worn",
                    "records": [r.__dict__ for r in _worn_spindle_records()],
                }
            ).encode("utf-8")
            status, payload = router.dispatch("POST", "/api/v1/tooling/matches", body)
            self.assertEqual(status, 200)
            self.assertEqual(payload["isolated_bucket_count"], 1)
            self.assertIn(WORN_SHARD, payload["machine_rankings"])
            self.assertTrue(payload["effective_ranking_digest"])
            decisions = payload["cutter_change_decisions"]
            self.assertEqual(decisions[0]["decision"], "switch_cutter")

            s_state, p_state = router.dispatch("GET", "/api/v1/tooling/state")
            self.assertEqual(s_state, 200)
            self.assertEqual(
                p_state["effective_ranking_digest"], payload["effective_ranking_digest"]
            )
            self.assertIn(WORN_SHARD, p_state["machine_rankings"])

            s_audit, p_audit = router.dispatch("GET", "/api/v1/tooling/audit")
            self.assertEqual(s_audit, 200)
            self.assertEqual(p_audit["isolated_bucket_count"], 1)
            self.assertEqual(p_audit["quarantined_audits"][0]["shard_id"], WORN_SHARD)
        finally:
            engine.close()

    def test_retract_restores_machine_level_state_exactly(self) -> None:
        engine = RouterBitAlignmentEngine(":memory:")
        try:
            base = engine.submit_match_batch("base", _worn_spindle_records())
            late_records = [
                _record(f"L-{i}", "OAK", "spiral_upcut", "cnc-south-a", 0.6 * 18000.0 * 2, raw=9.9, ts=1700000500 + i)
                for i in range(3)
            ]
            engine.submit_match_batch("late", late_records)
            retracted = engine.retract_batch("late", reason="late_spindle_fault")
            self.assertEqual(retracted["ranking_digest"], base["ranking_digest"])
            summary = engine.get_state_summary()
            self.assertEqual(summary["effective_ranking_digest"], base["effective_ranking_digest"])
            self.assertEqual(summary["quarantined_audits"], base["quarantined_audits"])
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
