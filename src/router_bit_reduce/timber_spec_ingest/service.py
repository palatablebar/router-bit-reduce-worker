"""Canonical ingestion, causal watermark gating, and mask isolation service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, Iterable, List, Tuple

from .models import (
    CutterCandidateRecord,
    IngestBatchPolicy,
    IngestBatchResult,
    MaskedRecordAudit,
    NormalizedIngestItem,
)

REQUIRED_FIELDS = (
    "candidate_id", "species_code", "cutter_profile", "shard_id", "event_ts",
    "wood_density_kgm3", "spindle_rpm", "feed_rate_mm_min",
    "flute_count", "helix_angle_deg", "raw_rank_score",
)


class TimberSpecIngestService:
    """Ingests CNC woodworking router-bit candidates into deterministic batches."""

    def __init__(self, policy: IngestBatchPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> IngestBatchPolicy:
        return self._policy

    def update_policy(self, policy: IngestBatchPolicy) -> None:
        if policy.rule_version < 1:
            raise ValueError("rule_version must be >= 1")
        self._policy = policy

    def parse_record(self, payload: Dict[str, object]) -> CutterCandidateRecord:
        missing = [key for key in REQUIRED_FIELDS if key not in payload]
        if missing:
            raise ValueError(f"missing candidate fields: {', '.join(missing)}")
        return CutterCandidateRecord(
            str(payload["candidate_id"]).strip(),
            str(payload["species_code"]).strip().upper(),
            str(payload["cutter_profile"]).strip().lower(),
            str(payload["shard_id"]).strip(),
            int(payload["event_ts"]),
            float(payload["wood_density_kgm3"]),
            float(payload["spindle_rpm"]),
            float(payload["feed_rate_mm_min"]),
            int(payload["flute_count"]),
            float(payload["helix_angle_deg"]),
            float(payload["raw_rank_score"]),
            bool(payload.get("is_dull_mask", False)),
            bool(payload.get("is_empty_pocket", False)),
        )

    def _evaluate_mask(self, record: CutterCandidateRecord) -> Tuple[bool, str]:
        if record.is_empty_pocket:
            return False, "empty_tool_pocket"
        if record.is_dull_mask:
            return False, "dull_flute_masked"
        for val in (
            record.wood_density_kgm3, record.spindle_rpm, record.feed_rate_mm_min,
            record.helix_angle_deg, record.raw_rank_score,
        ):
            if not math.isfinite(val):
                return False, "non_finite_metric"
            if val <= self._policy.sentinel_threshold:
                return False, "missing_sentinel"
        if record.flute_count <= 0 or record.flute_count > self._policy.max_flute_count:
            return False, "invalid_flute_count"
        if record.spindle_rpm < self._policy.min_spindle_rpm:
            return False, "spindle_below_minimum"
        if record.feed_rate_mm_min < 0.0:
            return False, "negative_feed_rate"
        if not (self._policy.min_density_kgm3 <= record.wood_density_kgm3 <= self._policy.max_density_kgm3):
            return False, "density_out_of_range"
        return True, "active"

    @staticmethod
    def _compute_chipload(feed_mm_min: float, spindle_rpm: float, flute_count: int) -> float:
        denom = spindle_rpm * float(flute_count)
        return (feed_mm_min / denom) if (denom > 0.0 and math.isfinite(denom)) else 0.0

    @staticmethod
    def _canonical_key(item: NormalizedIngestItem) -> Tuple[str, int, str, str]:
        return (item.species_code, item.event_ts, item.candidate_id, item.shard_id)

    @staticmethod
    def _digest_items(rule_version: int, watermark_ts: int, items: List[NormalizedIngestItem]) -> str:
        rows = [
            [
                it.candidate_id, it.species_code, it.cutter_profile, it.shard_id, it.event_ts,
                round(it.wood_density_kgm3, 8), round(it.spindle_rpm, 8),
                round(it.chipload_mm, 12), round(it.raw_rank_score, 8),
                1 if it.active_mask else 0, it.mask_reason,
            ]
            for it in items
        ]
        blob = json.dumps(
            {"rule_version": rule_version, "watermark_ts": watermark_ts, "rows": rows},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def ingest(
        self, records: Iterable[CutterCandidateRecord], policy_override: IngestBatchPolicy | None = None
    ) -> IngestBatchResult:
        """Filter by causal watermark, mask invalid/dull rows, and canonically sort."""
        active_policy = policy_override or self._policy
        original_policy = self._policy
        self._policy = active_policy
        try:
            normalized: List[NormalizedIngestItem] = []
            audits: List[MaskedRecordAudit] = []
            species_counts: Dict[str, int] = {}
            total_input = active_count = masked_count = future_gated_count = 0

            for rec in records:
                total_input += 1
                if rec.event_ts > active_policy.watermark_ts:
                    future_gated_count += 1
                    audits.append(
                        MaskedRecordAudit(
                            rec.candidate_id, rec.species_code, rec.shard_id,
                            rec.event_ts, "future_watermark_gated",
                        )
                    )
                    continue

                is_active, reason = self._evaluate_mask(rec)
                if is_active:
                    active_count += 1
                    chipload = self._compute_chipload(rec.feed_rate_mm_min, rec.spindle_rpm, rec.flute_count)
                    species_counts[rec.species_code] = species_counts.get(rec.species_code, 0) + 1
                    normalized.append(
                        NormalizedIngestItem(
                            rec.candidate_id, rec.species_code, rec.cutter_profile, rec.shard_id,
                            rec.event_ts, active_policy.rule_version, rec.wood_density_kgm3,
                            rec.spindle_rpm, rec.feed_rate_mm_min, rec.flute_count, chipload,
                            rec.helix_angle_deg, rec.raw_rank_score, True, reason,
                        )
                    )
                else:
                    masked_count += 1
                    audits.append(
                        MaskedRecordAudit(rec.candidate_id, rec.species_code, rec.shard_id, rec.event_ts, reason)
                    )
                    normalized.append(
                        NormalizedIngestItem(
                            rec.candidate_id, rec.species_code, rec.cutter_profile, rec.shard_id,
                            rec.event_ts, active_policy.rule_version, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0,
                            False, reason,
                        )
                    )

            normalized.sort(key=self._canonical_key)
            audits.sort(key=lambda a: (a.species_code, a.event_ts, a.candidate_id, a.reason))
            digest = self._digest_items(active_policy.rule_version, active_policy.watermark_ts, normalized)
            return IngestBatchResult(
                active_policy.rule_version, active_policy.watermark_ts,
                total_input, active_count, masked_count, future_gated_count,
                tuple(normalized), tuple(audits), dict(sorted(species_counts.items())), digest,
            )
        finally:
            self._policy = original_policy
