"""Unit tests for cutter_parity_probe five-state equivalence and O(N) benchmark."""

from __future__ import annotations

import unittest

from router_bit_reduce.cutter_parity_probe.models import SyntheticBatchSpec
from router_bit_reduce.cutter_parity_probe.service import CutterParityProbeService


class TestCutterParityProbe(unittest.TestCase):
    """Verify five-state parity across execution modes and bounded memory scaling."""

    def test_synthetic_generator_is_deterministic_by_seed(self) -> None:
        probe = CutterParityProbeService()
        spec = SyntheticBatchSpec(item_count=32, seed=9922)
        a = probe.generate_synthetic_batch(spec)
        b = probe.generate_synthetic_batch(spec)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 32)

    def test_five_state_parity_standard_batch(self) -> None:
        probe = CutterParityProbeService(tolerance=1e-12)
        spec = SyntheticBatchSpec(item_count=24, seed=9922, include_masked=True, include_future=True)
        records = probe.generate_synthetic_batch(spec)
        rep = probe.verify_five_state_parity(
            records=records,
            rule_version=1,
            watermark_ts=spec.watermark_ts,
            micro_batch_size=4,
        )
        self.assertTrue(rep.all_passed)
        self.assertTrue(rep.retraction_exact_match)
        self.assertLessEqual(rep.max_overall_delta, 1e-12)
        self.assertEqual(len(rep.comparisons), 5)
        for comp in rep.comparisons:
            self.assertTrue(comp.order_exact_match)
            self.assertTrue(comp.digest_exact_match)

    def test_five_state_parity_under_high_baseline_rpm(self) -> None:
        probe = CutterParityProbeService(tolerance=1e-12)
        spec = SyntheticBatchSpec(
            item_count=24,
            seed=4421,
            high_baseline_rpm=1e8,
            include_masked=True,
            include_future=True,
        )
        records = probe.generate_synthetic_batch(spec)
        rep = probe.verify_five_state_parity(
            records=records,
            rule_version=1,
            watermark_ts=spec.watermark_ts,
            micro_batch_size=4,
        )
        self.assertTrue(rep.all_passed)
        self.assertLessEqual(rep.max_overall_delta, 1e-12)

    def test_five_state_parity_with_extreme_score_spikes(self) -> None:
        probe = CutterParityProbeService(tolerance=1e-12)
        spec = SyntheticBatchSpec(
            item_count=20,
            seed=5512,
            extreme_score_spike=True,
            include_masked=True,
        )
        records = probe.generate_synthetic_batch(spec)
        rep = probe.verify_five_state_parity(
            records=records,
            rule_version=2,
            watermark_ts=spec.watermark_ts,
        )
        self.assertTrue(rep.all_passed)
        self.assertEqual(rep.rule_version, 2)

    def test_memory_benchmark_runs_cleanly_with_bounded_peak(self) -> None:
        probe = CutterParityProbeService()
        small = probe.run_memory_benchmark(item_count=40, batches=4)
        self.assertEqual(small.items_processed, 40)
        self.assertEqual(small.batches, 4)
        self.assertGreater(small.throughput_items_per_sec, 0.0)
        self.assertGreater(small.peak_memory_bytes, 0)
        self.assertLess(small.peak_memory_bytes, 15 * 1024 * 1024)

    def test_memory_scaling_avoids_quadratic_blowup(self) -> None:
        probe = CutterParityProbeService()
        b1 = probe.run_memory_benchmark(item_count=30, batches=3)
        b2 = probe.run_memory_benchmark(item_count=90, batches=9)
        self.assertLess(b2.peak_memory_bytes, max(b1.peak_memory_bytes * 4, 2 * 1024 * 1024))


if __name__ == "__main__":
    unittest.main()
