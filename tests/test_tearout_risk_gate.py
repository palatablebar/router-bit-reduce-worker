"""Unit tests for tearout_risk_gate overflow-safe weighting and outlier quarantine."""

from __future__ import annotations

import math
import unittest

from router_bit_reduce.cutter_rank_reduce.models import RankedCutterScore
from router_bit_reduce.tearout_risk_gate.models import TearoutGateConfig
from router_bit_reduce.tearout_risk_gate.service import TearoutRiskGateService


class TestTearoutRiskGate(unittest.TestCase):
    """Verify overflow/underflow-safe normalization, quarantine, and rolling drift."""

    def _entry(
        self,
        species: str,
        profile: str,
        score: float,
        chip_delta: float = 0.05,
        rpm_z: float = 0.2,
        density_ratio: float = 1.0,
        helix_factor: float = 0.55,
    ) -> RankedCutterScore:
        return RankedCutterScore(
            species_code=species,
            cutter_profile=profile,
            rank_position=1,
            active_count=4,
            mean_composite_score=score,
            mean_raw_score=score,
            mean_chipload_delta=chip_delta,
            mean_rpm_z=rpm_z,
            mean_density_ratio=density_ratio,
            mean_helix_factor=helix_factor,
        )

    def test_extreme_positive_scores_no_overflow(self) -> None:
        svc = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        weights = svc.compute_safe_weights([1200.0, 1199.0, 1198.0])
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])

    def test_extreme_negative_scores_no_underflow_zero_division(self) -> None:
        svc = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        weights = svc.compute_safe_weights([-1500.0, -1501.0, -2500.0])
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertGreater(weights[0], 0.5)

    def test_outlier_tearout_and_scorch_profiles_quarantined(self) -> None:
        svc = TearoutRiskGateService(
            TearoutGateConfig(rule_version=1, tearout_limit=2.0, scorch_rpm_z_limit=3.0)
        )
        entries = [
            self._entry("OAK", "compression_2flute", 3.5, chip_delta=0.05, rpm_z=0.3),
            self._entry("OAK", "spiral_upcut", 3.1, chip_delta=0.08, rpm_z=0.4),
            self._entry("OAK", "bad_scorch_bit", 9.9, chip_delta=0.10, rpm_z=4.2),
            self._entry("OAK", "bad_tearout_bit", 8.8, chip_delta=1.80, rpm_z=0.5),
        ]
        rep = svc.evaluate(entries)
        self.assertEqual(rep.approved_count, 2)
        self.assertEqual(rep.quarantined_count, 2)
        self.assertAlmostEqual(rep.species_weight_sums["OAK"], 1.0, places=12)
        q_profiles = {q.cutter_profile for q in rep.quarantined_audits}
        self.assertEqual(q_profiles, {"bad_scorch_bit", "bad_tearout_bit"})

    def test_non_finite_composite_score_quarantined_safely(self) -> None:
        svc = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        rep = svc.evaluate(
            [
                self._entry("WALNUT", "spiral_downcut", 2.4),
                self._entry("WALNUT", "corrupt_bit", math.nan),
            ]
        )
        self.assertEqual(rep.approved_count, 1)
        self.assertEqual(rep.quarantined_count, 1)
        self.assertEqual(rep.quarantined_audits[0].reason, "non_finite_composite_score")

    def test_rolling_drift_alert_triggers_on_sudden_jump(self) -> None:
        svc = TearoutRiskGateService(
            TearoutGateConfig(rule_version=1, tearout_limit=3.5, rolling_window_size=4)
        )
        for _ in range(3):
            low = svc.evaluate([self._entry("MAPLE", "spiral_upcut", 2.0, chip_delta=0.05)])
            self.assertFalse(low.drift_alert)
        high = svc.evaluate(
            [self._entry("MAPLE", "spiral_upcut", 2.0, chip_delta=0.85, rpm_z=1.5)]
        )
        self.assertTrue(high.drift_alert)
        self.assertGreater(high.rolling_drift_delta, 0.45)

    def test_empty_input_returns_zero_counts_cleanly(self) -> None:
        svc = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        rep = svc.evaluate([])
        self.assertEqual(rep.approved_count, 0)
        self.assertEqual(rep.quarantined_count, 0)
        self.assertEqual(rep.mean_tearout_index, 0.0)
        self.assertEqual(svc.compute_safe_weights([]), [])

    def test_update_config_resets_window_and_validates_temperature(self) -> None:
        svc = TearoutRiskGateService(TearoutGateConfig(rule_version=1))
        svc.evaluate([self._entry("BIRCH", "spiral_upcut", 2.0, chip_delta=0.1)])
        svc.update_config(TearoutGateConfig(rule_version=2, tearout_limit=1.0))
        self.assertEqual(svc.config.rule_version, 2)
        with self.assertRaises(ValueError):
            svc.update_config(TearoutGateConfig(rule_version=2, score_temperature=0.0))


if __name__ == "__main__":
    unittest.main()
