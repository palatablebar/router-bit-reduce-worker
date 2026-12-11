"""Data models for shifted-center spindle and chipload feature scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple


@dataclass(frozen=True)
class FeedNormConfig:
    """Version-aware scaling parameters and numerical stability guards."""

    rule_version: int
    target_chipload_mm: float = 0.18
    reference_rpm: float = 18000.0
    reference_density_kgm3: float = 680.0
    variance_eps: float = 1e-12
    z_clip_bound: float = 8.0


@dataclass(frozen=True)
class SpeciesFeedStats:
    """Associative shifted-center moment state for one timber species bucket.

    All accumulators are stored as exact quantized Decimals anchored at the
    minimum active observation to prevent large-offset cancellation while
    remaining invariant under arbitrary shard splits and arrival permutations.
    """

    species_code: str
    rule_version: int
    active_count: int
    masked_count: int
    rpm_anchor: Decimal
    rpm_sum_delta: Decimal
    rpm_sum_sq_delta: Decimal
    chipload_anchor: Decimal
    chipload_sum_delta: Decimal
    chipload_sum_sq_delta: Decimal
    mean_rpm: float
    std_rpm: float
    mean_chipload: float
    std_chipload: float
    zero_variance_guarded: bool
    empty_bucket_guarded: bool


@dataclass(frozen=True)
class NormalizedCutterFeatures:
    """Normalized CNC router-bit candidate features ready for shard reduction."""

    candidate_id: str
    species_code: str
    cutter_profile: str
    shard_id: str
    event_ts: int
    rule_version: int
    active_mask: bool
    rpm_zscore: float
    chipload_zscore: float
    chipload_target_delta: float
    density_ratio: float
    helix_factor: float
    raw_rank_score: float
    zero_variance_guarded: bool


@dataclass(frozen=True)
class FeedNormResult:
    """Bundle of per-species stats and normalized candidate feature vectors."""

    rule_version: int
    active_count: int
    masked_count: int
    zero_variance_species: Tuple[str, ...]
    empty_species: Tuple[str, ...]
    species_stats: Dict[str, SpeciesFeedStats] = field(default_factory=dict)
    features: Tuple[NormalizedCutterFeatures, ...] = field(default_factory=tuple)
