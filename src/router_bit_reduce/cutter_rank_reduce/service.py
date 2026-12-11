"""Quantized 24-digit Decimal shard reduction and late-batch retraction service."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from typing import Dict, Iterable, List, Tuple

from router_bit_reduce.flute_feed_norm.models import NormalizedCutterFeatures

from .models import (
    CutterProfileAccumulator,
    RankedCutterScore,
    RankReductionResult,
    RankWeightVector,
    ShardAccumulatorState,
)

RANK_PREC = 24
RANK_QUANT = Decimal("1e-16")
DEC_ZERO = Decimal("0.0000000000000000")


def _dec(value: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = RANK_PREC
        return Decimal(repr(float(value))).quantize(RANK_QUANT)


def _q(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = RANK_PREC
        return value.quantize(RANK_QUANT)


def _bucket_key(species_code: str, cutter_profile: str) -> str:
    return f"{species_code}::{cutter_profile}"


def _shard_bucket_key(species_code: str, cutter_profile: str, shard_id: str) -> str:
    return f"{species_code}::{cutter_profile}::{shard_id}"


def shard_id_from_bucket_key(shard_bucket_key: str) -> str:
    """Recover the machine id from a ``species::profile::shard`` bucket key."""
    return shard_bucket_key.rsplit("::", 1)[-1]


class CutterRankReduceService:
    """Performs associative quantized Decimal shard reduction for cutter ranking."""

    def __init__(self, weights: RankWeightVector) -> None:
        self._weights = weights

    @property
    def weights(self) -> RankWeightVector:
        return self._weights

    def update_weights(self, weights: RankWeightVector) -> None:
        if weights.rule_version < 1:
            raise ValueError("rule_version must be >= 1")
        self._weights = weights

    def empty_state(self, shard_label: str = "root") -> ShardAccumulatorState:
        return ShardAccumulatorState(
            self._weights.rule_version, shard_label, 0, 0, {},
            self._compute_state_digest(self._weights.rule_version, {}),
        )

    def _score_feature_dec(
        self, feat: NormalizedCutterFeatures, weights: RankWeightVector
    ) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = RANK_PREC
            score = (
                _dec(weights.rpm_weight) * _dec(feat.rpm_zscore)
                + _dec(weights.chipload_weight) * _dec(feat.chipload_zscore)
                - _dec(0.35) * abs(_dec(feat.chipload_target_delta))
                + _dec(weights.density_weight) * _dec(feat.density_ratio)
                + _dec(weights.helix_weight) * _dec(feat.helix_factor)
                + _dec(weights.raw_score_weight) * _dec(feat.raw_rank_score)
            )
            return score.quantize(RANK_QUANT)

    @staticmethod
    def _compute_state_digest(
        rule_version: int, buckets: Dict[str, CutterProfileAccumulator]
    ) -> str:
        serialized = [
            [
                key, acc.active_count, acc.masked_count,
                str(acc.sum_rpm_z), str(acc.sum_chipload_z), str(acc.sum_chipload_delta),
                str(acc.sum_density_ratio), str(acc.sum_helix_factor),
                str(acc.sum_raw_score), str(acc.sum_weighted_score),
            ]
            for key, acc in sorted(buckets.items())
        ]
        payload = json.dumps(
            {"rule_version": rule_version, "buckets": serialized},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def reduce_shard(
        self,
        features: Iterable[NormalizedCutterFeatures],
        shard_label: str = "shard-0",
        weights_override: RankWeightVector | None = None,
    ) -> ShardAccumulatorState:
        """Reduce a stream or micro-batch of normalized features into a shard state."""
        active_weights = weights_override or self._weights
        working: Dict[str, List[object]] = {}
        shard_working: Dict[str, List[object]] = {}
        total_active = total_masked = 0

        for feat in features:
            key = _bucket_key(feat.species_code, feat.cutter_profile)
            slot = working.get(key)
            if slot is None:
                slot = [
                    feat.species_code, feat.cutter_profile, 0, 0,
                    DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO,
                ]
                working[key] = slot
            skey = _shard_bucket_key(feat.species_code, feat.cutter_profile, feat.shard_id)
            s_slot = shard_working.get(skey)
            if s_slot is None:
                s_slot = [
                    feat.species_code, feat.cutter_profile, 0, 0,
                    DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO, DEC_ZERO,
                ]
                shard_working[skey] = s_slot
            if not feat.active_mask:
                slot[3] = int(slot[3]) + 1
                s_slot[3] = int(s_slot[3]) + 1
                total_masked += 1
                continue
            total_active += 1
            d_rpm = _dec(feat.rpm_zscore)
            d_chip = _dec(feat.chipload_zscore)
            d_delta = _dec(feat.chipload_target_delta)
            d_dens = _dec(feat.density_ratio)
            d_helix = _dec(feat.helix_factor)
            d_raw = _dec(feat.raw_rank_score)
            d_score = self._score_feature_dec(feat, active_weights)
            for acc_slot in (slot, s_slot):
                acc_slot[2] = int(acc_slot[2]) + 1
                acc_slot[4] = _q(acc_slot[4] + d_rpm)
                acc_slot[5] = _q(acc_slot[5] + d_chip)
                acc_slot[6] = _q(acc_slot[6] + d_delta)
                acc_slot[7] = _q(acc_slot[7] + d_dens)
                acc_slot[8] = _q(acc_slot[8] + d_helix)
                acc_slot[9] = _q(acc_slot[9] + d_raw)
                acc_slot[10] = _q(acc_slot[10] + d_score)

        buckets = {
            key: CutterProfileAccumulator(
                str(s[0]), str(s[1]), int(s[2]), int(s[3]),
                s[4], s[5], s[6], s[7], s[8], s[9], s[10],
            )
            for key, s in sorted(working.items())
        }
        shard_buckets = {
            key: CutterProfileAccumulator(
                str(s[0]), str(s[1]), int(s[2]), int(s[3]),
                s[4], s[5], s[6], s[7], s[8], s[9], s[10],
            )
            for key, s in sorted(shard_working.items())
        }
        digest = self._compute_state_digest(active_weights.rule_version, buckets)
        return ShardAccumulatorState(
            active_weights.rule_version, shard_label, total_active, total_masked, buckets, digest,
            shard_buckets=shard_buckets,
        )

    @staticmethod
    def _merge_bucket_maps(
        shard_list: List[ShardAccumulatorState], attr: str
    ) -> Dict[str, CutterProfileAccumulator]:
        merged: Dict[str, CutterProfileAccumulator] = {}
        for sh in shard_list:
            for key, acc in getattr(sh, attr).items():
                prev = merged.get(key)
                merged[key] = acc if prev is None else CutterProfileAccumulator(
                    prev.species_code, prev.cutter_profile,
                    prev.active_count + acc.active_count, prev.masked_count + acc.masked_count,
                    _q(prev.sum_rpm_z + acc.sum_rpm_z), _q(prev.sum_chipload_z + acc.sum_chipload_z),
                    _q(prev.sum_chipload_delta + acc.sum_chipload_delta), _q(prev.sum_density_ratio + acc.sum_density_ratio),
                    _q(prev.sum_helix_factor + acc.sum_helix_factor), _q(prev.sum_raw_score + acc.sum_raw_score),
                    _q(prev.sum_weighted_score + acc.sum_weighted_score),
                )
        return dict(sorted(merged.items()))

    def merge_shards(
        self, shards: Iterable[ShardAccumulatorState], merged_label: str = "merged"
    ) -> ShardAccumulatorState:
        """Associatively merge multiple shard states into one canonical state."""
        shard_list = list(shards)
        if not shard_list:
            return self.empty_state(shard_label=merged_label)
        rule_version = shard_list[0].rule_version
        for sh in shard_list[1:]:
            if sh.rule_version != rule_version:
                raise ValueError(f"cannot merge shards across rule versions: {rule_version} vs {sh.rule_version}")

        total_active = sum(sh.total_active for sh in shard_list)
        total_masked = sum(sh.total_masked for sh in shard_list)
        ordered = self._merge_bucket_maps(shard_list, "buckets")
        ordered_shard_buckets = self._merge_bucket_maps(shard_list, "shard_buckets")
        return ShardAccumulatorState(
            rule_version, merged_label, total_active, total_masked,
            ordered, self._compute_state_digest(rule_version, ordered),
            shard_buckets=ordered_shard_buckets,
        )

    @staticmethod
    def _subtract_bucket_maps(
        base_buckets: Dict[str, CutterProfileAccumulator],
        delta_buckets: Dict[str, CutterProfileAccumulator],
    ) -> Dict[str, CutterProfileAccumulator]:
        next_buckets: Dict[str, CutterProfileAccumulator] = dict(base_buckets)
        for key, delta in delta_buckets.items():
            prev = next_buckets.get(key)
            if prev is None:
                raise ValueError(f"cannot retract unknown bucket {key}")
            rem_active = prev.active_count - delta.active_count
            rem_masked = prev.masked_count - delta.masked_count
            if rem_active < 0 or rem_masked < 0:
                raise ValueError(f"retraction underflow on bucket {key}")
            if rem_active == 0 and rem_masked == 0:
                del next_buckets[key]
                continue
            next_buckets[key] = CutterProfileAccumulator(
                prev.species_code, prev.cutter_profile, rem_active, rem_masked,
                _q(prev.sum_rpm_z - delta.sum_rpm_z), _q(prev.sum_chipload_z - delta.sum_chipload_z),
                _q(prev.sum_chipload_delta - delta.sum_chipload_delta), _q(prev.sum_density_ratio - delta.sum_density_ratio),
                _q(prev.sum_helix_factor - delta.sum_helix_factor), _q(prev.sum_raw_score - delta.sum_raw_score),
                _q(prev.sum_weighted_score - delta.sum_weighted_score),
            )
        return dict(sorted(next_buckets.items()))

    def retract_shard(
        self,
        base_state: ShardAccumulatorState,
        late_shard: ShardAccumulatorState,
        result_label: str = "retracted",
    ) -> ShardAccumulatorState:
        """Exact additive-inverse retraction of a previously committed late shard."""
        if base_state.rule_version != late_shard.rule_version:
            raise ValueError(f"retraction rule version mismatch: {base_state.rule_version} != {late_shard.rule_version}")
        ordered = self._subtract_bucket_maps(base_state.buckets, late_shard.buckets)
        ordered_shard_buckets = self._subtract_bucket_maps(
            base_state.shard_buckets, late_shard.shard_buckets
        )
        return ShardAccumulatorState(
            base_state.rule_version, result_label,
            base_state.total_active - late_shard.total_active,
            base_state.total_masked - late_shard.total_masked,
            ordered, self._compute_state_digest(base_state.rule_version, ordered),
            shard_buckets=ordered_shard_buckets,
        )

    def isolate_shard_buckets(
        self,
        state: ShardAccumulatorState,
        shard_bucket_keys: Iterable[str],
        result_label: str = "isolated-effective",
    ) -> ShardAccumulatorState:
        """Exact Decimal removal of named (species, profile, machine) contributions.

        Returns a new state where each named machine-level bucket's sums are
        subtracted from the fleet-wide buckets, so quarantined cutters no longer
        skew the remaining cutters' scores while healthy machines keep theirs.
        """
        keys = sorted(set(shard_bucket_keys))
        if not keys:
            return ShardAccumulatorState(
                state.rule_version, result_label, state.total_active, state.total_masked,
                dict(sorted(state.buckets.items())), state.state_digest,
                shard_buckets=dict(sorted(state.shard_buckets.items())),
            )
        missing = [k for k in keys if k not in state.shard_buckets]
        if missing:
            raise ValueError(f"cannot isolate unknown shard buckets: {', '.join(missing)}")

        isolated_view: Dict[str, CutterProfileAccumulator] = {}
        rem_active = rem_masked = 0
        for key in keys:
            sub = state.shard_buckets[key]
            gkey = _bucket_key(sub.species_code, sub.cutter_profile)
            prev = isolated_view.get(gkey)
            isolated_view[gkey] = sub if prev is None else CutterProfileAccumulator(
                prev.species_code, prev.cutter_profile,
                prev.active_count + sub.active_count, prev.masked_count + sub.masked_count,
                _q(prev.sum_rpm_z + sub.sum_rpm_z), _q(prev.sum_chipload_z + sub.sum_chipload_z),
                _q(prev.sum_chipload_delta + sub.sum_chipload_delta), _q(prev.sum_density_ratio + sub.sum_density_ratio),
                _q(prev.sum_helix_factor + sub.sum_helix_factor), _q(prev.sum_raw_score + sub.sum_raw_score),
                _q(prev.sum_weighted_score + sub.sum_weighted_score),
            )
            rem_active += sub.active_count
            rem_masked += sub.masked_count

        ordered = self._subtract_bucket_maps(state.buckets, isolated_view)
        remaining_shard_buckets = {
            k: v for k, v in sorted(state.shard_buckets.items()) if k not in set(keys)
        }
        return ShardAccumulatorState(
            state.rule_version, result_label,
            state.total_active - rem_active, state.total_masked - rem_masked,
            ordered, self._compute_state_digest(state.rule_version, ordered),
            shard_buckets=remaining_shard_buckets,
        )

    def shard_bucket_means(
        self, state: ShardAccumulatorState
    ) -> Tuple[RankedCutterScore, ...]:
        """Deterministic per-(species, profile, machine) mean metrics for risk gating."""
        out: List[RankedCutterScore] = []
        with localcontext() as ctx:
            ctx.prec = RANK_PREC
            for key in sorted(state.shard_buckets.keys()):
                acc = state.shard_buckets[key]
                if acc.active_count <= 0:
                    continue
                n_dec = Decimal(acc.active_count)
                out.append(
                    RankedCutterScore(
                        acc.species_code, acc.cutter_profile, 0, acc.active_count,
                        float((acc.sum_weighted_score / n_dec).quantize(RANK_QUANT)),
                        float((acc.sum_raw_score / n_dec).quantize(RANK_QUANT)),
                        float((acc.sum_chipload_delta / n_dec).quantize(RANK_QUANT)),
                        float((acc.sum_rpm_z / n_dec).quantize(RANK_QUANT)),
                        float((acc.sum_density_ratio / n_dec).quantize(RANK_QUANT)),
                        float((acc.sum_helix_factor / n_dec).quantize(RANK_QUANT)),
                        shard_id=shard_id_from_bucket_key(key),
                    )
                )
        return tuple(out)

    def finalize_ranking(self, state: ShardAccumulatorState) -> RankReductionResult:
        """Produce deterministic species-grouped router-bit rankings from shard state."""
        grouped: Dict[str, List[Tuple[Decimal, str, CutterProfileAccumulator]]] = {}
        with localcontext() as ctx:
            ctx.prec = RANK_PREC
            for acc in state.buckets.values():
                if acc.active_count <= 0:
                    continue
                mean_dec = (acc.sum_weighted_score / Decimal(acc.active_count)).quantize(RANK_QUANT)
                grouped.setdefault(acc.species_code, []).append((mean_dec, acc.cutter_profile, acc))

            ranked: List[RankedCutterScore] = []
            for species in sorted(grouped.keys()):
                rows = grouped[species]
                rows.sort(key=lambda r: (-r[0], r[1]))
                for idx, (mean_dec, _profile, acc) in enumerate(rows, start=1):
                    n_dec = Decimal(acc.active_count)
                    ranked.append(
                        RankedCutterScore(
                            acc.species_code, acc.cutter_profile, idx, acc.active_count,
                            float(mean_dec),
                            float((acc.sum_raw_score / n_dec).quantize(RANK_QUANT)),
                            float((acc.sum_chipload_delta / n_dec).quantize(RANK_QUANT)),
                            float((acc.sum_rpm_z / n_dec).quantize(RANK_QUANT)),
                            float((acc.sum_density_ratio / n_dec).quantize(RANK_QUANT)),
                            float((acc.sum_helix_factor / n_dec).quantize(RANK_QUANT)),
                        )
                    )

        rank_blob = json.dumps(
            [[e.species_code, e.cutter_profile, e.rank_position, e.active_count, round(e.mean_composite_score, 12)] for e in ranked],
            separators=(",", ":"),
        ).encode("utf-8")
        return RankReductionResult(
            state.rule_version, state.total_active, state.total_masked,
            tuple(ranked), state, hashlib.sha256(rank_blob).hexdigest(),
        )

    @staticmethod
    def _serialize_buckets(buckets: Dict[str, CutterProfileAccumulator]) -> Dict[str, object]:
        return {
            k: {
                "species_code": a.species_code, "cutter_profile": a.cutter_profile,
                "active_count": a.active_count, "masked_count": a.masked_count,
                "sum_rpm_z": str(a.sum_rpm_z), "sum_chipload_z": str(a.sum_chipload_z),
                "sum_chipload_delta": str(a.sum_chipload_delta), "sum_density_ratio": str(a.sum_density_ratio),
                "sum_helix_factor": str(a.sum_helix_factor), "sum_raw_score": str(a.sum_raw_score),
                "sum_weighted_score": str(a.sum_weighted_score),
            }
            for k, a in sorted(buckets.items())
        }

    @staticmethod
    def _deserialize_buckets(raw_buckets: object) -> Dict[str, CutterProfileAccumulator]:
        buckets: Dict[str, CutterProfileAccumulator] = {}
        if isinstance(raw_buckets, dict):
            for key, it in sorted(raw_buckets.items()):
                buckets[str(key)] = CutterProfileAccumulator(
                    str(it["species_code"]), str(it["cutter_profile"]), int(it["active_count"]), int(it["masked_count"]),
                    Decimal(str(it["sum_rpm_z"])), Decimal(str(it["sum_chipload_z"])), Decimal(str(it["sum_chipload_delta"])),
                    Decimal(str(it["sum_density_ratio"])), Decimal(str(it["sum_helix_factor"])),
                    Decimal(str(it["sum_raw_score"])), Decimal(str(it["sum_weighted_score"])),
                )
        return buckets

    def serialize_state(self, state: ShardAccumulatorState) -> Dict[str, object]:
        return {
            "rule_version": state.rule_version, "shard_label": state.shard_label,
            "total_active": state.total_active, "total_masked": state.total_masked,
            "state_digest": state.state_digest, "buckets": self._serialize_buckets(state.buckets),
            "shard_buckets": self._serialize_buckets(state.shard_buckets),
        }

    def deserialize_state(self, payload: Dict[str, object]) -> ShardAccumulatorState:
        buckets = self._deserialize_buckets(payload.get("buckets", {}))
        shard_buckets = self._deserialize_buckets(payload.get("shard_buckets", {}))
        ver = int(payload["rule_version"])
        return ShardAccumulatorState(
            ver, str(payload.get("shard_label", "restored")), int(payload["total_active"]),
            int(payload["total_masked"]), buckets, self._compute_state_digest(ver, buckets),
            shard_buckets=shard_buckets,
        )
