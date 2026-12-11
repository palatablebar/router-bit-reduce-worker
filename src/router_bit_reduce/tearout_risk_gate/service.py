"""Tearout/scorch drift monitor, outlier quarantine, and safe weight normalization."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Iterable, List, Tuple

from router_bit_reduce.cutter_rank_reduce.models import (
    RankedCutterScore,
    ShardAccumulatorState,
)
from router_bit_reduce.cutter_rank_reduce.service import CutterRankReduceService

from .models import (
    CutterChangeDecision,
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

    ``evaluate_state`` performs machine-level (per ``shard_id``) quarantine: only
    the worn spindle's contribution is isolated, so healthy machines keep the
    same cutter available and isolated data no longer skews fleet scores.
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
        if not (0.0 < config.warn_ratio <= 1.0):
            raise ValueError("warn_ratio must be in (0, 1]")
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

    def _is_warning_level(self, entry: RankedCutterScore, tearout_idx: float) -> bool:
        """Below-quarantine caution band that must not stop a rush order."""
        if tearout_idx > self._config.warn_ratio * self._config.tearout_limit:
            return True
        return entry.mean_rpm_z > 0.75 * self._config.scorch_rpm_z_limit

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

    def _partition_entries(
        self, entries: List[RankedCutterScore]
    ) -> Tuple[List[GatedCutterCandidate], Dict[str, float], List[QuarantinedCutterAudit], List[float]]:
        """Split ranked entries into approved candidates and quarantine audits."""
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
                        shard_id=entry.shard_id,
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
        return approved_out, species_weight_sums, quarantined, tearout_values

    def _record_drift(self, tearout_values: List[float], quarantined_count: int) -> Tuple[float, float, bool]:
        """Update the bounded rolling window and return (mean, delta, alert)."""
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
        drift_alert = drift_delta > 0.45 or quarantined_count > 0
        return round(mean_tearout, 10), drift_delta, drift_alert

    def evaluate(
        self,
        ranked_entries: Iterable[RankedCutterScore],
    ) -> TearoutGateReport:
        """Quarantine high-risk cutters and normalize safe weights per species."""
        entries = list(ranked_entries)
        approved_out, species_weight_sums, quarantined, tearout_values = self._partition_entries(entries)
        mean_tearout, drift_delta, drift_alert = self._record_drift(tearout_values, len(quarantined))

        quarantined.sort(key=lambda q: (q.species_code, q.cutter_profile, q.reason))
        return TearoutGateReport(
            rule_version=self._config.rule_version,
            approved_count=len(approved_out),
            quarantined_count=len(quarantined),
            mean_tearout_index=mean_tearout,
            rolling_drift_delta=drift_delta,
            drift_alert=drift_alert,
            approved_entries=tuple(approved_out),
            quarantined_audits=tuple(quarantined),
            species_weight_sums=species_weight_sums,
        )

    def evaluate_state(
        self,
        state: ShardAccumulatorState,
        reduce_svc: CutterRankReduceService,
    ) -> TearoutGateReport:
        """Machine-level quarantine, effective ranking, and tool-change decisions.

        Risk is checked per (species, cutter_profile, machine) bucket. Only the
        offending machine's contribution is isolated from the effective ranking
        state, so a single worn spindle cannot pull the cutter away from healthy
        machines and its data no longer skews the remaining cutters' scores.
        """
        shard_means = reduce_svc.shard_bucket_means(state)
        quarantined_keys: List[str] = []
        shard_audits: List[QuarantinedCutterAudit] = []
        warning_entries: List[Tuple[RankedCutterScore, float]] = []
        quarantined_by_shard: Dict[str, set] = {}

        for entry in shard_means:
            tearout_idx = self.compute_tearout_index(entry)
            is_q, reason = self._check_quarantine(entry, tearout_idx)
            if is_q:
                quarantined_keys.append(
                    f"{entry.species_code}::{entry.cutter_profile}::{entry.shard_id}"
                )
                shard_audits.append(
                    QuarantinedCutterAudit(
                        species_code=entry.species_code,
                        cutter_profile=entry.cutter_profile,
                        tearout_risk_index=tearout_idx,
                        mean_chipload_delta=entry.mean_chipload_delta,
                        mean_rpm_z=entry.mean_rpm_z,
                        reason=reason,
                        shard_id=entry.shard_id,
                    )
                )
                quarantined_by_shard.setdefault(entry.shard_id, set()).add(
                    (entry.species_code, entry.cutter_profile)
                )
            elif self._is_warning_level(entry, tearout_idx):
                warning_entries.append((entry, tearout_idx))

        effective_state = (
            reduce_svc.isolate_shard_buckets(state, quarantined_keys, "effective")
            if quarantined_keys
            else state
        )
        effective_rank = reduce_svc.finalize_ranking(effective_state)
        approved_out, species_weight_sums, fleet_audits, tearout_values = self._partition_entries(
            list(effective_rank.ranked_entries)
        )

        machine_ids = sorted({entry.shard_id for entry in shard_means})
        machine_rankings: Dict[str, Tuple[GatedCutterCandidate, ...]] = {}
        for machine in machine_ids:
            blocked = quarantined_by_shard.get(machine, set())
            machine_rankings[machine] = tuple(
                cand
                for cand in approved_out
                if (cand.species_code, cand.cutter_profile) not in blocked
            )

        decisions: List[CutterChangeDecision] = []
        for audit in sorted(shard_audits, key=lambda q: (q.shard_id, q.species_code, q.cutter_profile)):
            alternatives = [
                cand
                for cand in machine_rankings.get(audit.shard_id, ())
                if cand.species_code == audit.species_code
            ]
            if alternatives:
                best = alternatives[0]
                decisions.append(
                    CutterChangeDecision(
                        shard_id=audit.shard_id,
                        species_code=audit.species_code,
                        cutter_profile=audit.cutter_profile,
                        decision="switch_cutter",
                        recommended_cutter=best.cutter_profile,
                        tearout_risk_index=audit.tearout_risk_index,
                        reason=(
                            f"{audit.reason} on {audit.shard_id} "
                            f"(tearout_index={audit.tearout_risk_index:.4f}); approved alternative "
                            f"'{best.cutter_profile}' available - switch cutters to avoid material "
                            f"scrap without stopping the rush order"
                        ),
                    )
                )
            else:
                decisions.append(
                    CutterChangeDecision(
                        shard_id=audit.shard_id,
                        species_code=audit.species_code,
                        cutter_profile=audit.cutter_profile,
                        decision="stop_and_inspect",
                        recommended_cutter="",
                        tearout_risk_index=audit.tearout_risk_index,
                        reason=(
                            f"{audit.reason} on {audit.shard_id} "
                            f"(tearout_index={audit.tearout_risk_index:.4f}); no approved alternative "
                            f"for {audit.species_code} - continuing risks material damage, stop and "
                            f"inspect spindle/cutter despite rush-order delay"
                        ),
                    )
                )
        for audit in sorted(fleet_audits, key=lambda q: (q.species_code, q.cutter_profile)):
            alternatives = [
                cand for cand in approved_out if cand.species_code == audit.species_code
            ]
            if alternatives:
                best = alternatives[0]
                decisions.append(
                    CutterChangeDecision(
                        shard_id="",
                        species_code=audit.species_code,
                        cutter_profile=audit.cutter_profile,
                        decision="switch_cutter",
                        recommended_cutter=best.cutter_profile,
                        tearout_risk_index=audit.tearout_risk_index,
                        reason=(
                            f"fleet-wide {audit.reason} "
                            f"(tearout_index={audit.tearout_risk_index:.4f}); approved alternative "
                            f"'{best.cutter_profile}' available - switch cutters to avoid material scrap"
                        ),
                    )
                )
            else:
                decisions.append(
                    CutterChangeDecision(
                        shard_id="",
                        species_code=audit.species_code,
                        cutter_profile=audit.cutter_profile,
                        decision="stop_and_inspect",
                        recommended_cutter="",
                        tearout_risk_index=audit.tearout_risk_index,
                        reason=(
                            f"fleet-wide {audit.reason} "
                            f"(tearout_index={audit.tearout_risk_index:.4f}); no approved alternative "
                            f"for {audit.species_code} - stop and inspect despite rush-order delay"
                        ),
                    )
                )
        for entry, tearout_idx in sorted(
            warning_entries, key=lambda pair: (pair[0].shard_id, pair[0].species_code, pair[0].cutter_profile)
        ):
            decisions.append(
                CutterChangeDecision(
                    shard_id=entry.shard_id,
                    species_code=entry.species_code,
                    cutter_profile=entry.cutter_profile,
                    decision="keep_running",
                    recommended_cutter="",
                    tearout_risk_index=tearout_idx,
                    reason=(
                        f"risk index {tearout_idx:.4f} below quarantine limits on {entry.shard_id}; "
                        f"stopping the rush order is unnecessary - keep running with monitoring"
                    ),
                )
            )

        quarantined = shard_audits + fleet_audits
        quarantined.sort(key=lambda q: (q.shard_id, q.species_code, q.cutter_profile, q.reason))
        mean_tearout, drift_delta, drift_alert = self._record_drift(tearout_values, len(quarantined))
        return TearoutGateReport(
            rule_version=self._config.rule_version,
            approved_count=len(approved_out),
            quarantined_count=len(quarantined),
            mean_tearout_index=mean_tearout,
            rolling_drift_delta=drift_delta,
            drift_alert=drift_alert,
            approved_entries=tuple(approved_out),
            quarantined_audits=tuple(quarantined),
            species_weight_sums=species_weight_sums,
            machine_rankings=machine_rankings,
            change_decisions=tuple(decisions),
            effective_ranking_digest=effective_rank.ranking_digest,
            isolated_bucket_count=len(quarantined_keys),
        )
