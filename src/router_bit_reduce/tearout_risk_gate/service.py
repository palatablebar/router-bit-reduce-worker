"""Tearout/scorch drift monitor, outlier quarantine, and safe weight normalization."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Iterable, List, Tuple

from router_bit_reduce.cutter_rank_reduce.models import RankedCutterScore

from .models import (
    GatedCutterCandidate,
    QuarantinedCutterAudit,
    TearoutGateConfig,
    TearoutGateReport,
)


class TearoutRiskGateService:
    """Monitors reverse-grain tearout/scorch risk and computes overflow-safe weights.

    Uses shifted-maximum exponential scaling so extreme ranking scores (+1e4 or
    -1e4) never trigger overflow, underflow-to-zero division, or NaN weights.
    Maintains a bounded rolling window of batch tearout indices in O(1) space.
    """

    def __init__(self, config: TearoutGateConfig) -> None:
        self._config = config
        self._history: Deque[float] = deque(maxlen=max(2, config.rolling_window_size))

    @property
    def config(self) -> TearoutGateConfig:
        """Return active tearout risk gate configuration."""
        return self._config

    def update_config(self, config: TearoutGateConfig) -> None:
        """Apply updated risk thresholds on rule version change or rollback."""
        if config.rule_version < 1:
            raise ValueError("rule_version must be >= 1")
        if config.score_temperature <= 0.0:
            raise ValueError("score_temperature must be positive")
        self._config = config
        self._history = deque(maxlen=max(2, config.rolling_window_size))

    @staticmethod
    def compute_tearout_index(entry: RankedCutterScore) -> float:
        """Estimate reverse-grain tearout and burn risk from cutting geometry."""
        chip_dev = abs(entry.mean_chipload_delta)
        scorch_term = max(0.0, entry.mean_rpm_z) * 0.42
        shear_denom = max(entry.mean_helix_factor, 0.25)
        shear_term = (max(0.0, entry.mean_density_ratio) / shear_denom) * 0.35
        return round(chip_dev * 1.15 + scorch_term + shear_term, 10)

    def _check_quarantine(
        self,
        entry: RankedCutterScore,
        tearout_idx: float,
    ) -> Tuple[bool, str]:
        """Return (is_quarantined, reason) for a ranked cutter profile."""
        if not math.isfinite(entry.mean_composite_score):
            return True, "non_finite_composite_score"
        if tearout_idx > self._config.tearout_limit:
            return True, "tearout_index_exceeded"
        if entry.mean_rpm_z > self._config.scorch_rpm_z_limit:
            return True, "spindle_scorch_risk"
        if abs(entry.mean_chipload_delta) > self._config.chipload_drift_limit:
            return True, "chipload_overload_drift"
        return False, "approved"

    def compute_safe_weights(self, scores: Iterable[float]) -> List[float]:
        """Compute overflow/underflow-safe normalized exponential weights."""
        score_list = [float(s) for s in scores]
        if not score_list:
            return []
        finite_scores = [s for s in score_list if math.isfinite(s)]
        if not finite_scores:
            uniform = 1.0 / float(len(score_list))
            return [uniform for _ in score_list]

        max_score = max(finite_scores)
        temp = max(self._config.score_temperature, 1e-6)
        raw_weights: List[float] = []
        for s in score_list:
            if not math.isfinite(s):
                raw_weights.append(0.0)
                continue
            shifted = (s - max_score) / temp
            clamped = max(-600.0, min(0.0, shifted))
            raw_weights.append(math.exp(clamped))

        denom = math.fsum(raw_weights)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / float(len(score_list))
            return [uniform for _ in score_list]
        return [w / denom for w in raw_weights]

    def evaluate(
        self,
        ranked_entries: Iterable[RankedCutterScore],
    ) -> TearoutGateReport:
        """Quarantine high-risk cutters and normalize safe weights per species."""
        entries = list(ranked_entries)
        approved_by_species: Dict[str, List[Tuple[RankedCutterScore, float]]] = {}
        quarantined: List[QuarantinedCutterAudit] = []
        tearout_values: List[float] = []

        for entry in entries:
            tearout_idx = self.compute_tearout_index(entry)
            tearout_values.append(tearout_idx)
            is_q, reason = self._check_quarantine(entry, tearout_idx)
            if is_q:
                quarantined.append(
                    QuarantinedCutterAudit(
                        species_code=entry.species_code,
                        cutter_profile=entry.cutter_profile,
                        tearout_risk_index=tearout_idx,
                        mean_chipload_delta=entry.mean_chipload_delta,
                        mean_rpm_z=entry.mean_rpm_z,
                        reason=reason,
                    )
                )
            else:
                approved_by_species.setdefault(entry.species_code, []).append(
                    (entry, tearout_idx)
                )

        approved_out: List[GatedCutterCandidate] = []
        species_weight_sums: Dict[str, float] = {}
        for species in sorted(approved_by_species.keys()):
            group = approved_by_species[species]
            group.sort(key=lambda pair: (-pair[0].mean_composite_score, pair[0].cutter_profile))
            weights = self.compute_safe_weights(
                pair[0].mean_composite_score for pair in group
            )
            species_weight_sums[species] = round(math.fsum(weights), 12)
            for idx, ((entry, tearout_idx), norm_w) in enumerate(zip(group, weights), start=1):
                scorch_flag = entry.mean_rpm_z > (self._config.scorch_rpm_z_limit * 0.75)
                approved_out.append(
                    GatedCutterCandidate(
                        species_code=entry.species_code,
                        cutter_profile=entry.cutter_profile,
                        rank_position=idx,
                        active_count=entry.active_count,
                        mean_composite_score=entry.mean_composite_score,
                        normalized_weight=norm_w,
                        tearout_risk_index=tearout_idx,
                        scorch_risk_flag=scorch_flag,
                    )
                )

        mean_tearout = (
            math.fsum(tearout_values) / float(len(tearout_values))
            if tearout_values
            else 0.0
        )
        baseline = (
            math.fsum(self._history) / float(len(self._history))
            if self._history
            else mean_tearout
        )
        drift_delta = round(mean_tearout - baseline, 10)
        self._history.append(mean_tearout)
        drift_alert = drift_delta > 0.45 or len(quarantined) > 0

        quarantined.sort(key=lambda q: (q.species_code, q.cutter_profile, q.reason))
        return TearoutGateReport(
            rule_version=self._config.rule_version,
            approved_count=len(approved_out),
            quarantined_count=len(quarantined),
            mean_tearout_index=round(mean_tearout, 10),
            rolling_drift_delta=drift_delta,
            drift_alert=drift_alert,
            approved_entries=tuple(approved_out),
            quarantined_audits=tuple(quarantined),
            species_weight_sums=species_weight_sums,
        )
