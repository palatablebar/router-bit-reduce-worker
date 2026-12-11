"""Unit tests for flute_feed_norm shifted-center high-baseline normalization."""

from __future__ import annotations

import math
import unittest

from router_bit_reduce.flute_feed_norm.models import FeedNormConfig
from router_bit_reduce.flute_feed_norm.service import FluteFeedNormService
from router_bit_reduce.timber_spec_ingest.models import NormalizedIngestItem


class TestFluteFeedNorm(unittest.TestCase):
    """Verify cancellation resistance, zero-variance guard, and associative merges."""

    def _item(
        self,
        cid: str,
        species: str,
        rpm: float,
        chipload: float,
        active: bool = True,
        density: float = 700.0,
    ) -> NormalizedIngestItem:
        return NormalizedIngestItem(
            candidate_id=cid,
            species_code=species,
            cutter_profile="spiral_upcut",
            shard_id="cnc-a",
            event_ts=1700000100,
            rule_version=1,
            wood_density_kgm3=density if active else 0.0,
            spindle_rpm=rpm if active else 0.0,
            feed_rate_mm_min=(chipload * rpm * 2.0) if active else 0.0,
            flute_count=2 if active else 0,
            chipload_mm=chipload if active else 0.0,
            helix_angle_deg=30.0 if active else 0.0,
            raw_rank_score=2.0 if active else 0.0,
            active_mask=active,
            mask_reason="active" if active else "dull_flute_masked",
        )

    def test_large_offset_baseline_no_catastrophic_cancellation(self) -> None:
        svc = FluteFeedNormService(FeedNormConfig(rule_version=1))
        base = 1e9
        items = [
            self._item("B-1", "OAK", base + 0.1, 0.17),
            self._item("B-2", "OAK", base + 0.2, 0.18),
            self._item("B-3", "OAK", base + 0.3, 0.19),
        ]
        stats = svc.compute_species_stats(items)["OAK"]
        expected_std = math.sqrt(0.02 / 3.0)
        self.assertAlmostEqual(stats.mean_rpm, base + 0.2, places=6)
        self.assertAlmostEqual(stats.std_rpm, expected_std, places=12)
        self.assertFalse(stats.zero_variance_guarded)

    def test_zero_variance_bucket_guarded_without_nan(self) -> None:
        svc = FluteFeedNormService(FeedNormConfig(rule_version=1))
        items = [
            self._item("B-1", "WALNUT", 18000.0, 0.18),
            self._item("B-2", "WALNUT", 18000.0, 0.18),
        ]
        res = svc.normalize(items)
        self.assertIn("WALNUT", res.zero_variance_species)
        for feat in res.features:
            self.assertTrue(math.isfinite(feat.rpm_zscore))
            self.assertEqual(feat.rpm_zscore, 0.0)
            self.assertEqual(feat.chipload_zscore, 0.0)

    def test_empty_all_masked_species_bucket_guarded(self) -> None:
        svc = FluteFeedNormService(FeedNormConfig(rule_version=1))
        items = [
            self._item("B-1", "TEAK", 18000.0, 0.18, active=False),
            self._item("B-2", "TEAK", 19000.0, 0.20, active=False),
        ]
        res = svc.normalize(items)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.masked_count, 2)
        self.assertIn("TEAK", res.empty_species)
        self.assertEqual(res.species_stats["TEAK"].active_count, 0)

    def test_masked_items_contribute_zero_to_species_stats(self) -> None:
        svc = FluteFeedNormService(FeedNormConfig(rule_version=1))
        clean = [
            self._item("B-1", "MAPLE", 17500.0, 0.16),
            self._item("B-2", "MAPLE", 18500.0, 0.20),
        ]
        with_masked = clean + [
            self._item("B-M1", "MAPLE", 999999.0, 9.99, active=False),
        ]
        s_clean = svc.compute_species_stats(clean)["MAPLE"]
        s_masked = svc.compute_species_stats(with_masked)["MAPLE"]
        self.assertEqual(s_clean.mean_rpm, s_masked.mean_rpm)
        self.assertEqual(s_clean.std_rpm, s_masked.std_rpm)
        self.assertEqual(s_masked.masked_count, 1)

    def test_associative_merge_matches_full_batch_under_high_baseline(self) -> None:
        svc = FluteFeedNormService(FeedNormConfig(rule_version=1))
        base = 1e8
        items = [
            self._item(f"B-{i}", "OAK", base + 18000.0 + i * 0.25, 0.15 + i * 0.01)
            for i in range(6)
        ]
        full_stats = svc.compute_species_stats(items)
        merged: dict = {}
        for item in reversed(items):
            part = svc.compute_species_stats([item])
            merged = svc.merge_species_stats(merged, part)
        self.assertAlmostEqual(full_stats["OAK"].mean_rpm, merged["OAK"].mean_rpm, places=12)
        self.assertAlmostEqual(full_stats["OAK"].std_rpm, merged["OAK"].std_rpm, places=12)
        self.assertAlmostEqual(
            full_stats["OAK"].std_chipload, merged["OAK"].std_chipload, places=12
        )

    def test_merge_rejects_mismatched_rule_versions(self) -> None:
        s1 = FluteFeedNormService(FeedNormConfig(rule_version=1)).compute_species_stats(
            [self._item("B-1", "OAK", 18000.0, 0.18)]
        )
        s2 = FluteFeedNormService(FeedNormConfig(rule_version=2)).compute_species_stats(
            [self._item("B-2", "OAK", 19000.0, 0.19)]
        )
        with self.assertRaises(ValueError):
            FluteFeedNormService(FeedNormConfig(rule_version=2)).merge_species_stats(s1, s2)

    def test_config_update_changes_chipload_target_delta(self) -> None:
        svc = FluteFeedNormService(FeedNormConfig(rule_version=1, target_chipload_mm=0.20))
        items = [
            self._item("B-1", "BIRCH", 18000.0, 0.20),
            self._item("B-2", "BIRCH", 19000.0, 0.24),
        ]
        r1 = svc.normalize(items)
        self.assertAlmostEqual(r1.features[0].chipload_target_delta, 0.0, places=12)
        svc.update_config(FeedNormConfig(rule_version=2, target_chipload_mm=0.16))
        r2 = svc.normalize(items)
        self.assertAlmostEqual(r2.features[0].chipload_target_delta, 0.25, places=12)


if __name__ == "__main__":
    unittest.main()
