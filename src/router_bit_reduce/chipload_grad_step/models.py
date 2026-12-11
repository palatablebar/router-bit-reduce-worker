"""Data contracts for chipload ranking micro-batch gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector


@dataclass(frozen=True)
class GradStepConfig:
    """Version-scoped optimizer hyperparameters for router-bit weight updates."""

    rule_version: int
    lr_base: float = 0.04
    decay_rate: float = 0.08
    max_grad_norm: float = 1.5
    l2_reg: float = 0.002


@dataclass(frozen=True)
class GradAccumulatorState:
    """Exact quantized gradient accumulator isolated to a single rule version."""

    rule_version: int
    step_index: int
    active_samples: int
    masked_skipped: int
    stale_flushes: int
    sum_grad_rpm: Decimal
    sum_grad_chipload: Decimal
    sum_grad_density: Decimal
    sum_grad_helix: Decimal
    sum_grad_raw: Decimal


@dataclass(frozen=True)
class GradStepReport:
    """Outcome of applying one clipped gradient step to ranking weights."""

    rule_version: int
    step_index: int
    active_samples: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    stale_flushes: int
    updated_weights: RankWeightVector
