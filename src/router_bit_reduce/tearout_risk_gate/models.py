"""Data contracts for tearout risk monitoring, safe weighting, and quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class TearoutGateConfig:
    """Version-scoped thresholds for tearout/scorch risk quarantine and scoring."""

    rule_version: int
    tearout_limit: float = 2.6
    scorch_rpm_z_limit: float = 3.2
    chipload_drift_limit: float = 1.15
    score_temperature: float = 1.0
    rolling_window_size: int = 32


@dataclass(frozen=True)
class GatedCutterCandidate:
    """Approved router-bit candidate with overflow-safe normalized selection weight."""

    species_code: str
    cutter_profile: str
    rank_position: int
    active_count: int
    mean_composite_score: float
    normalized_weight: float
    tearout_risk_index: float
    scorch_risk_flag: bool


@dataclass(frozen=True)
class QuarantinedCutterAudit:
    """Audit record for an outlier router-bit profile isolated by risk gating."""

    species_code: str
    cutter_profile: str
    tearout_risk_index: float
    mean_chipload_delta: float
    mean_rpm_z: float
    reason: str


@dataclass(frozen=True)
class TearoutGateReport:
    """Complete risk-gating result with safe weights, quarantine audits, and drift."""

    rule_version: int
    approved_count: int
    quarantined_count: int
    mean_tearout_index: float
    rolling_drift_delta: float
    drift_alert: bool
    approved_entries: Tuple[GatedCutterCandidate, ...]
    quarantined_audits: Tuple[QuarantinedCutterAudit, ...] = field(default_factory=tuple)
    species_weight_sums: Dict[str, float] = field(default_factory=dict)
