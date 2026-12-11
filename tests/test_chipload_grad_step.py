"""Unit tests for chipload_grad_step micro-batch equivalence and version isolation."""

from __future__ import annotations

import unittest

from router_bit_reduce.chipload_grad_step.models import GradStepConfig
from router_bit_reduce.chipload_grad_step.service import ChiploadGradStepService
from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector
from router_bit_reduce.flute_feed_norm.models import NormalizedCutterFeatures


class TestChiploadGradStep(unittest.TestCase):
    """Verify micro-batch parity, norm clipping, LR decay, and stale version isolation."""

    def _feat(
        self,
        idx: int,
        rule_version: int = 1,
        raw: float = 2.5,
        active: bool = True,
    ) -> NormalizedCutterFeatures:
        return NormalizedCutterFeatures(
            candidate_id=f"BIT-{idx}",
            species_code="OAK",
            cutter_profile="spiral_upcut",
            shard_id="cnc-a",
            event_ts=1700000100 + idx,
            rule_version=rule_version,
            active_mask=active,
            rpm_zscore=0.15 * ((idx % 5) - 2),
            chipload_zscore=0.22 * ((idx % 3) - 1),
            chipload_target_delta=0.04 * (idx % 4),
            density_ratio=1.08,
            helix_factor=0.52,
            raw_rank_score=raw + 0.1 * idx,
            zero_variance_guarded=False,
        )

    def test_microbatch_and_single_record_match_full_batch_step(self) -> None:
        feats = [self._feat(i) for i in range(12)]
        cfg = GradStepConfig(rule_version=1, lr_base=0.05, max_grad_norm=2.0)

        full_svc = ChiploadGradStepService(cfg, RankWeightVector(rule_version=1))
        full_svc.accumulate_microbatch(feats)
        full_rep = full_svc.apply_step()

        micro_svc = ChiploadGradStepService(cfg, RankWeightVector(rule_version=1))
        for i in range(0, len(feats), 3):
            micro_svc.accumulate_microbatch(feats[i : i + 3])
        micro_rep = micro_svc.apply_step()

        single_svc = ChiploadGradStepService(cfg, RankWeightVector(rule_version=1))
        for feat in reversed(feats):
            single_svc.accumulate_microbatch([feat])
        single_rep = single_svc.apply_step()

        self.assertEqual(full_rep.updated_weights, micro_rep.updated_weights)
        self.assertEqual(full_rep.updated_weights, single_rep.updated_weights)
        self.assertAlmostEqual(full_rep.raw_grad_norm, micro_rep.raw_grad_norm, places=12)

    def test_gradient_norm_clipping_enforces_bound(self) -> None:
        feats = [self._feat(i, raw=15.0) for i in range(6)]
        cfg = GradStepConfig(rule_version=1, lr_base=0.05, max_grad_norm=0.25)
        svc = ChiploadGradStepService(cfg, RankWeightVector(rule_version=1))
        svc.accumulate_microbatch(feats)
        rep = svc.apply_step()
        self.assertTrue(rep.was_clipped)
        self.assertGreater(rep.raw_grad_norm, 0.25)
        self.assertAlmostEqual(rep.clipped_grad_norm, 0.25, places=9)

    def test_step_decay_schedule_reduces_effective_lr(self) -> None:
        cfg = GradStepConfig(rule_version=1, lr_base=0.10, decay_rate=0.25)
        svc = ChiploadGradStepService(cfg, RankWeightVector(rule_version=1))
        svc.accumulate_microbatch([self._feat(1), self._feat(2)])
        rep1 = svc.apply_step()
        svc.accumulate_microbatch([self._feat(3), self._feat(4)])
        rep2 = svc.apply_step()
        self.assertAlmostEqual(rep1.effective_lr, 0.10, places=12)
        self.assertAlmostEqual(rep2.effective_lr, 0.08, places=12)
        self.assertEqual(rep2.step_index, 2)

    def test_switch_version_flushes_pending_stale_gradients(self) -> None:
        svc = ChiploadGradStepService(
            GradStepConfig(rule_version=1),
            RankWeightVector(rule_version=1),
        )
        svc.accumulate_microbatch([self._feat(1), self._feat(2)])
        self.assertEqual(svc.accumulator.active_samples, 2)
        flushed = svc.switch_version(GradStepConfig(rule_version=2))
        self.assertEqual(flushed.rule_version, 2)
        self.assertEqual(flushed.active_samples, 0)
        self.assertEqual(flushed.stale_flushes, 1)

    def test_mismatched_feature_version_isolated_from_accumulator(self) -> None:
        svc = ChiploadGradStepService(
            GradStepConfig(rule_version=2),
            RankWeightVector(rule_version=2),
        )
        state = svc.accumulate_microbatch(
            [self._feat(1, rule_version=1), self._feat(2, rule_version=2)]
        )
        self.assertEqual(state.active_samples, 1)
        self.assertEqual(state.stale_flushes, 1)

    def test_masked_features_do_not_change_weights(self) -> None:
        init_w = RankWeightVector(rule_version=1)
        svc = ChiploadGradStepService(GradStepConfig(rule_version=1), init_w)
        svc.accumulate_microbatch([self._feat(1, active=False), self._feat(2, active=False)])
        rep = svc.apply_step()
        self.assertEqual(rep.active_samples, 0)
        self.assertEqual(rep.updated_weights, init_w)

    def test_invalid_rule_version_switch_raises(self) -> None:
        svc = ChiploadGradStepService(GradStepConfig(rule_version=1))
        with self.assertRaises(ValueError):
            svc.switch_version(GradStepConfig(rule_version=0))


if __name__ == "__main__":
    unittest.main()
