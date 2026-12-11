"""Micro-batch gradient accumulation, clipping, decay, and version-switch isolation."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Iterable, Tuple

from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector
from router_bit_reduce.flute_feed_norm.models import NormalizedCutterFeatures

from .models import GradAccumulatorState, GradStepConfig, GradStepReport

GRAD_PREC = 24
GRAD_QUANT = Decimal("1e-16")
DEC_ZERO = Decimal("0.0000000000000000")


def _d(value: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = GRAD_PREC
        return Decimal(repr(float(value))).quantize(GRAD_QUANT)


def _q(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = GRAD_PREC
        return value.quantize(GRAD_QUANT)


class ChiploadGradStepService:
    """Accumulates exact micro-batch gradients for router-bit ranking weights."""

    def __init__(self, config: GradStepConfig, initial_weights: RankWeightVector | None = None) -> None:
        self._config = config
        self._weights = initial_weights or RankWeightVector(rule_version=config.rule_version)
        self._state = self._zero_state(config.rule_version, 0, 0)

    @staticmethod
    def _zero_state(rule_version: int, step_index: int, stale_flushes: int) -> GradAccumulatorState:
        return GradAccumulatorState(
            rule_version, step_index, 0, 0, stale_flushes,
            DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO,
        )

    @property
    def config(self) -> GradStepConfig:
        return self._config

    @property
    def weights(self) -> RankWeightVector:
        return self._weights

    @property
    def accumulator(self) -> GradAccumulatorState:
        return self._state

    def switch_version(
        self,
        new_config: GradStepConfig,
        restored_weights: RankWeightVector | None = None,
        step_index: int = 0,
    ) -> GradAccumulatorState:
        """Isolate and flush any pending gradients when switching or rolling back rules."""
        if new_config.rule_version < 1:
            raise ValueError("rule_version must be >= 1")
        next_flushes = self._state.stale_flushes + (1 if self._state.active_samples > 0 else 0)
        self._config = new_config
        self._weights = restored_weights or RankWeightVector(
            new_config.rule_version, self._weights.rpm_weight, self._weights.chipload_weight,
            self._weights.density_weight, self._weights.helix_weight, self._weights.raw_score_weight,
        )
        self._state = self._zero_state(new_config.rule_version, step_index, next_flushes)
        return self._state

    def _compute_sample_grads(
        self, feat: NormalizedCutterFeatures
    ) -> Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
        with localcontext() as ctx:
            ctx.prec = GRAD_PREC
            w = self._weights
            pred = (
                _d(w.rpm_weight) * _d(feat.rpm_zscore)
                + _d(w.chipload_weight) * _d(feat.chipload_zscore)
                + _d(w.density_weight) * _d(feat.density_ratio)
                + _d(w.helix_weight) * _d(feat.helix_factor)
                + _d(w.raw_score_weight) * _d(feat.raw_rank_score)
            )
            target = (
                _d(feat.raw_rank_score)
                - _d(0.45) * abs(_d(feat.chipload_target_delta))
                + _d(0.25) * _d(feat.helix_factor)
            )
            clamp = _d(4.0)
            err = max(-clamp, min(clamp, pred - target))
            return (
                _q(err * _d(feat.rpm_zscore)),
                _q(err * _d(feat.chipload_zscore)),
                _q(err * _d(feat.density_ratio)),
                _q(err * _d(feat.helix_factor)),
                _q(err * _d(feat.raw_rank_score)),
            )

    def accumulate_microbatch(self, features: Iterable[NormalizedCutterFeatures]) -> GradAccumulatorState:
        """Accumulate exact micro-batch gradients while isolating mismatched versions."""
        s = self._state
        g_rpm, g_chip, g_dens, g_helix, g_raw = (
            s.sum_grad_rpm, s.sum_grad_chipload, s.sum_grad_density, s.sum_grad_helix, s.sum_grad_raw
        )
        active_samples, masked_skipped, stale_flushes = s.active_samples, s.masked_skipped, s.stale_flushes

        for feat in features:
            if feat.rule_version != self._config.rule_version:
                stale_flushes += 1
                continue
            if not feat.active_mask:
                masked_skipped += 1
                continue
            dr, dc, dd, dh, dw = self._compute_sample_grads(feat)
            g_rpm, g_chip, g_dens, g_helix, g_raw = (
                _q(g_rpm + dr), _q(g_chip + dc), _q(g_dens + dd), _q(g_helix + dh), _q(g_raw + dw)
            )
            active_samples += 1

        self._state = GradAccumulatorState(
            self._config.rule_version, s.step_index, active_samples, masked_skipped,
            stale_flushes, g_rpm, g_chip, g_dens, g_helix, g_raw,
        )
        return self._state

    def apply_step(self) -> GradStepReport:
        """Normalize accumulated gradients, apply L2 clip + decay, and reset buffer."""
        s = self._state
        effective_lr = self._config.lr_base / (1.0 + self._config.decay_rate * float(s.step_index))
        if s.active_samples <= 0:
            return GradStepReport(
                self._config.rule_version, s.step_index, 0, effective_lr,
                0.0, 0.0, False, s.stale_flushes, self._weights,
            )

        with localcontext() as ctx:
            ctx.prec = GRAD_PREC
            n_dec, reg, w = Decimal(s.active_samples), _d(self._config.l2_reg), self._weights
            mean_grads = (
                float(_q(s.sum_grad_rpm / n_dec + reg * _d(w.rpm_weight))),
                float(_q(s.sum_grad_chipload / n_dec + reg * _d(w.chipload_weight))),
                float(_q(s.sum_grad_density / n_dec + reg * _d(w.density_weight))),
                float(_q(s.sum_grad_helix / n_dec + reg * _d(w.helix_weight))),
                float(_q(s.sum_grad_raw / n_dec + reg * _d(w.raw_score_weight))),
            )

        raw_norm = math.sqrt(sum(g * g for g in mean_grads))
        max_norm = max(self._config.max_grad_norm, 1e-9)
        was_clipped = raw_norm > max_norm
        scale = (max_norm / raw_norm) if (was_clipped and raw_norm > 0.0) else 1.0
        clipped = tuple(g * scale for g in mean_grads)
        clipped_norm = math.sqrt(sum(g * g for g in clipped))

        next_weights = RankWeightVector(
            self._config.rule_version,
            round(self._weights.rpm_weight - effective_lr * clipped[0], 12),
            round(self._weights.chipload_weight - effective_lr * clipped[1], 12),
            round(self._weights.density_weight - effective_lr * clipped[2], 12),
            round(self._weights.helix_weight - effective_lr * clipped[3], 12),
            round(self._weights.raw_score_weight - effective_lr * clipped[4], 12),
        )
        next_step = s.step_index + 1
        self._weights = next_weights
        self._state = self._zero_state(self._config.rule_version, next_step, s.stale_flushes)
        return GradStepReport(
            self._config.rule_version, next_step, s.active_samples, effective_lr,
            raw_norm, clipped_norm, was_clipped, s.stale_flushes, next_weights,
        )
