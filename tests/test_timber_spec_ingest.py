"""Unit tests for timber_spec_ingest canonical ingestion, watermark, and masking."""

from __future__ import annotations

import math
import unittest

from router_bit_reduce.timber_spec_ingest.models import (
    CutterCandidateRecord,
    IngestBatchPolicy,
)
from router_bit_reduce.timber_spec_ingest.service import TimberSpecIngestService


class TestTimberSpecIngest(unittest.TestCase):
    """Verify watermark gating, dull/empty masking, and canonical sorting."""

    def _sample(self, **overrides: object) -> CutterCandidateRecord:
        base = dict(
            candidate_id="BIT-101",
            species_code="OAK",
            cutter_profile="spiral_upcut",
            shard_id="cnc-a",
            event_ts=1700000500,
            wood_density_kgm3=740.0,
            spindle_rpm=18000.0,
            feed_rate_mm_min=6480.0,
            flute_count=2,
            helix_angle_deg=32.0,
            raw_rank_score=2.4,
            is_dull_mask=False,
            is_empty_pocket=False,
        )
        base.update(overrides)
        return CutterCandidateRecord(**base)

    def test_causal_watermark_gates_future_records(self) -> None:
        svc = TimberSpecIngestService(IngestBatchPolicy(rule_version=1, watermark_ts=1700000600))
        res = svc.ingest(
            [
                self._sample(candidate_id="BIT-PAST", event_ts=1700000550),
                self._sample(candidate_id="BIT-EDGE", event_ts=1700000600),
                self._sample(candidate_id="BIT-FUTURE", event_ts=1700000601),
            ]
        )
        self.assertEqual(res.total_input, 3)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.future_gated_count, 1)
        self.assertEqual([i.candidate_id for i in res.items], ["BIT-PAST", "BIT-EDGE"])
        self.assertEqual(res.masked_audits[0].reason, "future_watermark_gated")

    def test_dull_and_empty_pocket_zero_contribution_mask(self) -> None:
        svc = TimberSpecIngestService(IngestBatchPolicy(rule_version=1, watermark_ts=1700001000))
        res = svc.ingest(
            [
                self._sample(candidate_id="BIT-OK"),
                self._sample(candidate_id="BIT-DULL", is_dull_mask=True),
                self._sample(candidate_id="BIT-EMPTY", is_empty_pocket=True),
            ]
        )
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 2)
        by_id = {i.candidate_id: i for i in res.items}
        self.assertFalse(by_id["BIT-DULL"].active_mask)
        self.assertEqual(by_id["BIT-DULL"].chipload_mm, 0.0)
        self.assertEqual(by_id["BIT-DULL"].raw_rank_score, 0.0)
        self.assertEqual(by_id["BIT-EMPTY"].mask_reason, "empty_tool_pocket")

    def test_non_finite_and_sentinel_metrics_masked(self) -> None:
        svc = TimberSpecIngestService(IngestBatchPolicy(rule_version=1, watermark_ts=1700001000))
        res = svc.ingest(
            [
                self._sample(candidate_id="BIT-NAN", raw_rank_score=math.nan),
                self._sample(candidate_id="BIT-INF", spindle_rpm=math.inf),
                self._sample(candidate_id="BIT-SENTINEL", feed_rate_mm_min=-999.0),
                self._sample(candidate_id="BIT-FLUTE0", flute_count=0),
            ]
        )
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.masked_count, 4)
        reasons = {a.candidate_id: a.reason for a in res.masked_audits}
        self.assertEqual(reasons["BIT-NAN"], "non_finite_metric")
        self.assertEqual(reasons["BIT-INF"], "non_finite_metric")
        self.assertEqual(reasons["BIT-SENTINEL"], "missing_sentinel")
        self.assertEqual(reasons["BIT-FLUTE0"], "invalid_flute_count")

    def test_canonical_order_and_digest_invariant_to_permutation(self) -> None:
        svc = TimberSpecIngestService(IngestBatchPolicy(rule_version=1, watermark_ts=1700001000))
        rows = [
            self._sample(candidate_id="BIT-3", species_code="WALNUT", event_ts=1700000200),
            self._sample(candidate_id="BIT-1", species_code="BIRCH", event_ts=1700000300),
            self._sample(candidate_id="BIT-2", species_code="OAK", event_ts=1700000100),
        ]
        res_a = svc.ingest(rows)
        res_b = svc.ingest(list(reversed(rows)))
        self.assertEqual(res_a.canonical_digest, res_b.canonical_digest)
        self.assertEqual(
            [i.candidate_id for i in res_a.items],
            ["BIT-1", "BIT-2", "BIT-3"],
        )

    def test_chipload_calculation_precision(self) -> None:
        svc = TimberSpecIngestService(IngestBatchPolicy(rule_version=1, watermark_ts=1700001000))
        res = svc.ingest(
            [self._sample(spindle_rpm=20000.0, feed_rate_mm_min=7200.0, flute_count=2)]
        )
        self.assertAlmostEqual(res.items[0].chipload_mm, 0.18, places=12)

    def test_parse_record_and_missing_field_error(self) -> None:
        svc = TimberSpecIngestService(IngestBatchPolicy(rule_version=1, watermark_ts=1700001000))
        parsed = svc.parse_record(
            {
                "candidate_id": "BIT-9",
                "species_code": "maple",
                "cutter_profile": "SPIRAL_DOWNCUT",
                "shard_id": "cnc-z",
                "event_ts": 1700000123,
                "wood_density_kgm3": 700.0,
                "spindle_rpm": 18000.0,
                "feed_rate_mm_min": 6480.0,
                "flute_count": 2,
                "helix_angle_deg": 30.0,
                "raw_rank_score": 1.8,
            }
        )
        self.assertEqual(parsed.species_code, "MAPLE")
        self.assertEqual(parsed.cutter_profile, "spiral_downcut")
        with self.assertRaises(ValueError):
            svc.parse_record({"candidate_id": "BIT-BAD"})

    def test_policy_version_update_propagates_to_items(self) -> None:
        svc = TimberSpecIngestService(IngestBatchPolicy(rule_version=1, watermark_ts=1700000500))
        svc.update_policy(IngestBatchPolicy(rule_version=3, watermark_ts=1700000900))
        res = svc.ingest([self._sample(event_ts=1700000800)])
        self.assertEqual(res.rule_version, 3)
        self.assertEqual(res.items[0].rule_version, 3)
        with self.assertRaises(ValueError):
            svc.update_policy(IngestBatchPolicy(rule_version=0, watermark_ts=1700000900))


if __name__ == "__main__":
    unittest.main()
