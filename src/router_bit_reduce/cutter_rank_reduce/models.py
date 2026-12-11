"""Data contracts for quantized Decimal router-bit ranking shard reduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple


@dataclass(frozen=True)
class RankWeightVector:
    """Linear ranking weights applied to normalized router-bit features."""

    rule_version: int
    rpm_weight: float = -0.18
    chipload_weight: float = 0.42
    density_weight: float = 0.24
    helix_weight: float = 0.31
    raw_score_weight: float = 0.65


@dataclass(frozen=True)
class CutterProfileAccumulator:
    """Exact quantized Decimal accumulator for a (species, cutter_profile) key."""

    species_code: str
    cutter_profile: str
    active_count: int
    masked_count: int
    sum_rpm_z: Decimal
    sum_chipload_z: Decimal
    sum_chipload_delta: Decimal
    sum_density_ratio: Decimal
    sum_helix_factor: Decimal
    sum_raw_score: Decimal
    sum_weighted_score: Decimal


@dataclass(frozen=True)
class ShardAccumulatorState:
    """Associative, commutative shard reduction snapshot across species and profiles.

    ``buckets`` are keyed ``species::cutter_profile`` and drive ``state_digest``.
    ``shard_buckets`` are keyed ``species::cutter_profile::shard_id`` and mirror the
    same quantized sums per reporting machine so risk gating can isolate a single
    worn spindle without touching healthy machines. They are merged/retracted with
    the same associative Decimal arithmetic but intentionally excluded from
    ``state_digest`` so existing checkpoint digests remain stable.
    """

    rule_version: int
    shard_label: str
    total_active: int
    total_masked: int
    buckets: Dict[str, CutterProfileAccumulator] = field(default_factory=dict)
    state_digest: str = ""
    shard_buckets: Dict[str, CutterProfileAccumulator] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedCutterScore:
    """Final deterministic ranking entry for one (species, cutter_profile) pair.

    ``shard_id`` is empty for fleet-wide ranking entries and carries the machine
    identifier for per-machine risk-gating mean entries.
    """

    species_code: str
    cutter_profile: str
    rank_position: int
    active_count: int
    mean_composite_score: float
    mean_raw_score: float
    mean_chipload_delta: float
    mean_rpm_z: float
    mean_density_ratio: float
    mean_helix_factor: float
    shard_id: str = ""


@dataclass(frozen=True)
class RankReductionResult:
    """Ordered ranking table and exact Decimal accumulator state."""

    rule_version: int
    total_active: int
    total_masked: int
    ranked_entries: Tuple[RankedCutterScore, ...]
    accumulator_state: ShardAccumulatorState
    ranking_digest: str
