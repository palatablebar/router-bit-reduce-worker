"""Shifted-center high-baseline RPM and chipload normalization service."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Dict, Iterable, List, Tuple

from router_bit_reduce.timber_spec_ingest.models import NormalizedIngestItem

from .models import (
    FeedNormConfig,
    FeedNormResult,
    NormalizedCutterFeatures,
    SpeciesFeedStats,
)

DECIMAL_PREC = 52
ZERO = Decimal("0")


def _to_dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _norm_dec(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        return +value


def _recenter_moments(
    count: int, old_anchor: Decimal, s1: Decimal, s2: Decimal, new_anchor: Decimal
) -> Tuple[Decimal, Decimal]:
    """Shift first and second central sums from old_anchor to new_anchor."""
    if count == 0 or old_anchor == new_anchor:
        return s1, s2
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        shift = old_anchor - new_anchor
        n_dec = Decimal(count)
        new_s1 = s1 + n_dec * shift
        new_s2 = s2 + (Decimal(2) * shift * s1) + (n_dec * shift * shift)
        return +new_s1, +new_s2


def _finalize_moments(
    count: int, anchor: Decimal, s1: Decimal, s2: Decimal, variance_eps: float
) -> Tuple[float, float, bool]:
    """Derive mean, std, and zero-variance guard flag from shifted moments."""
    if count <= 0:
        return 0.0, 0.0, True
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        n_dec = Decimal(count)
        mean_dec = anchor + (s1 / n_dec)
        var_dec = (s2 - ((s1 * s1) / n_dec)) / n_dec
        var_float = float(ZERO if var_dec < ZERO else var_dec)
        if var_float <= variance_eps:
            return float(mean_dec), 0.0, True
        return float(mean_dec), math.sqrt(var_float), False


def _empty_species_stats(species: str, rule_version: int, masked_count: int) -> SpeciesFeedStats:
    return SpeciesFeedStats(
        species, rule_version, 0, masked_count,
        ZERO, ZERO, ZERO, ZERO, ZERO, ZERO,
        0.0, 0.0, 0.0, 0.0, True, True,
    )


class FluteFeedNormService:
    """Normalizes high-baseline spindle RPM and chipload per timber species."""

    def __init__(self, config: FeedNormConfig) -> None:
        self._config = config

    @property
    def config(self) -> FeedNormConfig:
        return self._config

    def update_config(self, config: FeedNormConfig) -> None:
        if config.rule_version < 1:
            raise ValueError("rule_version must be >= 1")
        if config.target_chipload_mm <= 0.0:
            raise ValueError("target_chipload_mm must be positive")
        self._config = config

    def compute_species_stats(
        self, items: Iterable[NormalizedIngestItem]
    ) -> Dict[str, SpeciesFeedStats]:
        """Compute associative shifted-center stats per species bucket."""
        by_species: Dict[str, List[NormalizedIngestItem]] = {}
        for item in items:
            by_species.setdefault(item.species_code, []).append(item)

        stats_map: Dict[str, SpeciesFeedStats] = {}
        for species in sorted(by_species.keys()):
            bucket = by_species[species]
            active_items = [it for it in bucket if it.active_mask]
            masked_count = len(bucket) - len(active_items)
            if not active_items:
                stats_map[species] = _empty_species_stats(
                    species, self._config.rule_version, masked_count
                )
                continue

            rpm_vals = [_to_dec(it.spindle_rpm) for it in active_items]
            chip_vals = [_to_dec(it.chipload_mm) for it in active_items]
            rpm_anchor, chip_anchor = min(rpm_vals), min(chip_vals)

            with localcontext() as ctx:
                ctx.prec = DECIMAL_PREC
                rpm_s1 = rpm_s2 = chip_s1 = chip_s2 = ZERO
                for val in rpm_vals:
                    d_val = val - rpm_anchor
                    rpm_s1 += d_val
                    rpm_s2 += d_val * d_val
                for val in chip_vals:
                    d_val = val - chip_anchor
                    chip_s1 += d_val
                    chip_s2 += d_val * d_val

            n_active = len(active_items)
            mean_rpm, std_rpm, rpm_zv = _finalize_moments(
                n_active, rpm_anchor, rpm_s1, rpm_s2, self._config.variance_eps
            )
            mean_chip, std_chip, chip_zv = _finalize_moments(
                n_active, chip_anchor, chip_s1, chip_s2, self._config.variance_eps
            )
            stats_map[species] = SpeciesFeedStats(
                species_code=species,
                rule_version=self._config.rule_version,
                active_count=n_active,
                masked_count=masked_count,
                rpm_anchor=rpm_anchor,
                rpm_sum_delta=_norm_dec(rpm_s1),
                rpm_sum_sq_delta=_norm_dec(rpm_s2),
                chipload_anchor=chip_anchor,
                chipload_sum_delta=_norm_dec(chip_s1),
                chipload_sum_sq_delta=_norm_dec(chip_s2),
                mean_rpm=mean_rpm,
                std_rpm=std_rpm,
                mean_chipload=mean_chip,
                std_chipload=std_chip,
                zero_variance_guarded=(rpm_zv or chip_zv),
                empty_bucket_guarded=False,
            )
        return stats_map

    def merge_species_stats(
        self, left: Dict[str, SpeciesFeedStats], right: Dict[str, SpeciesFeedStats]
    ) -> Dict[str, SpeciesFeedStats]:
        """Merge two species stats maps associatively with zero cancellation."""
        merged: Dict[str, SpeciesFeedStats] = {}
        for species in sorted(set(left.keys()) | set(right.keys())):
            a, b = left.get(species), right.get(species)
            if a is None:
                assert b is not None
                merged[species] = b
                continue
            if b is None:
                merged[species] = a
                continue
            if a.rule_version != b.rule_version:
                raise ValueError(
                    f"rule version mismatch merging {species}: {a.rule_version} != {b.rule_version}"
                )
            total_active = a.active_count + b.active_count
            total_masked = a.masked_count + b.masked_count
            if total_active == 0:
                merged[species] = _empty_species_stats(species, a.rule_version, total_masked)
                continue
            if a.active_count == 0:
                merged[species] = SpeciesFeedStats(**{**b.__dict__, "masked_count": total_masked})
                continue
            if b.active_count == 0:
                merged[species] = SpeciesFeedStats(**{**a.__dict__, "masked_count": total_masked})
                continue

            rpm_anchor = min(a.rpm_anchor, b.rpm_anchor)
            a_r1, a_r2 = _recenter_moments(
                a.active_count, a.rpm_anchor, a.rpm_sum_delta, a.rpm_sum_sq_delta, rpm_anchor
            )
            b_r1, b_r2 = _recenter_moments(
                b.active_count, b.rpm_anchor, b.rpm_sum_delta, b.rpm_sum_sq_delta, rpm_anchor
            )
            rpm_s1, rpm_s2 = _norm_dec(a_r1 + b_r1), _norm_dec(a_r2 + b_r2)

            chip_anchor = min(a.chipload_anchor, b.chipload_anchor)
            a_c1, a_c2 = _recenter_moments(
                a.active_count, a.chipload_anchor, a.chipload_sum_delta, a.chipload_sum_sq_delta, chip_anchor
            )
            b_c1, b_c2 = _recenter_moments(
                b.active_count, b.chipload_anchor, b.chipload_sum_delta, b.chipload_sum_sq_delta, chip_anchor
            )
            chip_s1, chip_s2 = _norm_dec(a_c1 + b_c1), _norm_dec(a_c2 + b_c2)

            mean_rpm, std_rpm, rpm_zv = _finalize_moments(
                total_active, rpm_anchor, rpm_s1, rpm_s2, self._config.variance_eps
            )
            mean_chip, std_chip, chip_zv = _finalize_moments(
                total_active, chip_anchor, chip_s1, chip_s2, self._config.variance_eps
            )
            merged[species] = SpeciesFeedStats(
                species, a.rule_version, total_active, total_masked,
                rpm_anchor, rpm_s1, rpm_s2, chip_anchor, chip_s1, chip_s2,
                mean_rpm, std_rpm, mean_chip, std_chip, (rpm_zv or chip_zv), False,
            )
        return merged

    def _safe_z(self, value: float, mean: float, std: float) -> float:
        if std <= self._config.variance_eps:
            return 0.0
        raw_z = (value - mean) / std
        bound = self._config.z_clip_bound
        return max(-bound, min(bound, raw_z))

    def normalize(
        self,
        items: Iterable[NormalizedIngestItem],
        shared_stats: Dict[str, SpeciesFeedStats] | None = None,
    ) -> FeedNormResult:
        """Normalize candidate items using shifted-center species statistics."""
        item_list = list(items)
        stats_map = shared_stats if shared_stats is not None else self.compute_species_stats(item_list)
        features: List[NormalizedCutterFeatures] = []
        active_count = masked_count = 0
        ref_density = max(self._config.reference_density_kgm3, 1.0)
        target_chip = self._config.target_chipload_mm

        for item in item_list:
            sp_stat = stats_map.get(item.species_code)
            zv_flag = True if sp_stat is None else sp_stat.zero_variance_guarded
            if not item.active_mask or sp_stat is None or sp_stat.empty_bucket_guarded:
                masked_count += 1
                features.append(
                    NormalizedCutterFeatures(
                        item.candidate_id, item.species_code, item.cutter_profile,
                        item.shard_id, item.event_ts, self._config.rule_version,
                        False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, zv_flag,
                    )
                )
                continue

            active_count += 1
            rpm_z = self._safe_z(item.spindle_rpm, sp_stat.mean_rpm, sp_stat.std_rpm)
            chip_z = self._safe_z(item.chipload_mm, sp_stat.mean_chipload, sp_stat.std_chipload)
            chip_delta = (item.chipload_mm - target_chip) / target_chip
            density_ratio = item.wood_density_kgm3 / ref_density
            helix_factor = math.sin(math.radians(max(0.0, min(90.0, item.helix_angle_deg))))
            features.append(
                NormalizedCutterFeatures(
                    item.candidate_id, item.species_code, item.cutter_profile,
                    item.shard_id, item.event_ts, self._config.rule_version,
                    True, rpm_z, chip_z, chip_delta, density_ratio, helix_factor,
                    item.raw_rank_score, zv_flag,
                )
            )

        zv_species = tuple(sorted(k for k, v in stats_map.items() if v.zero_variance_guarded))
        empty_species = tuple(sorted(k for k, v in stats_map.items() if v.empty_bucket_guarded))
        return FeedNormResult(
            rule_version=self._config.rule_version,
            active_count=active_count,
            masked_count=masked_count,
            zero_variance_species=zv_species,
            empty_species=empty_species,
            species_stats=stats_map,
            features=tuple(features),
        )
