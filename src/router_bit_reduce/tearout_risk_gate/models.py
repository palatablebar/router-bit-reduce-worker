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
    warn_ratio: float = 0.8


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
    """Audit record for an outlier router-bit profile isolated by risk gating.

    ``shard_id`` names the machine whose contribution was isolated; an empty
    string means the profile was quarantined fleet-wide on aggregate metrics.
    """

    species_code: str
    cutter_profile: str
    tearout_risk_index: float
    mean_chipload_delta: float
    mean_rpm_z: float
    reason: str
    shard_id: str = ""


@dataclass(frozen=True)
class CutterChangeDecision:
    """Tool-change disposition for one machine-level risk finding.

    ``decision`` is one of ``switch_cutter`` (safe approved alternative exists,
    avoid material scrap without stopping the rush order), ``stop_and_inspect``
    (no approved alternative; continuing risks the material), or ``keep_running``
    (risk below quarantine limits; stopping the rush order is unnecessary).
    """

    shard_id: str
    species_code: str
    cutter_profile: str
    decision: str
    recommended_cutter: str
    tearout_risk_index: float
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
    machine_rankings: Dict[str, Tuple[GatedCutterCandidate, ...]] = field(default_factory=dict)
    change_decisions: Tuple[CutterChangeDecision, ...] = field(default_factory=tuple)
    effective_ranking_digest: str = ""
    isolated_bucket_count: int = 0
