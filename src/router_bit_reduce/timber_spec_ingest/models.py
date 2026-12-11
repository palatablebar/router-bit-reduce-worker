"""Data contracts for CNC timber specification and router-bit candidate ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


SENTINEL_MISSING = -999.0


@dataclass(frozen=True)
class CutterCandidateRecord:
    """Raw CNC router-bit candidate paired with a timber species machining spec."""

    candidate_id: str
    species_code: str
    cutter_profile: str
    shard_id: str
    event_ts: int
    wood_density_kgm3: float
    spindle_rpm: float
    feed_rate_mm_min: float
    flute_count: int
    helix_angle_deg: float
    raw_rank_score: float
    is_dull_mask: bool = False
    is_empty_pocket: bool = False


@dataclass(frozen=True)
class IngestBatchPolicy:
    """Version-scoped ingestion policy including causal watermark fence."""

    rule_version: int
    watermark_ts: int
    min_density_kgm3: float = 220.0
    max_density_kgm3: float = 1450.0
    min_spindle_rpm: float = 1000.0
    max_flute_count: int = 8
    sentinel_threshold: float = SENTINEL_MISSING


@dataclass(frozen=True)
class NormalizedIngestItem:
    """Canonicalized candidate item ready for feed normalization and reduction."""

    candidate_id: str
    species_code: str
    cutter_profile: str
    shard_id: str
    event_ts: int
    rule_version: int
    wood_density_kgm3: float
    spindle_rpm: float
    feed_rate_mm_min: float
    flute_count: int
    chipload_mm: float
    helix_angle_deg: float
    raw_rank_score: float
    active_mask: bool
    mask_reason: str


@dataclass(frozen=True)
class MaskedRecordAudit:
    """Audit entry for a record isolated by mask or causal watermark."""

    candidate_id: str
    species_code: str
    shard_id: str
    event_ts: int
    reason: str


@dataclass(frozen=True)
class IngestBatchResult:
    """Deterministic output bundle from ingesting a candidate batch."""

    rule_version: int
    watermark_ts: int
    total_input: int
    active_count: int
    masked_count: int
    future_gated_count: int
    items: Tuple[NormalizedIngestItem, ...]
    masked_audits: Tuple[MaskedRecordAudit, ...] = field(default_factory=tuple)
    species_counts: Dict[str, int] = field(default_factory=dict)
    canonical_digest: str = ""
