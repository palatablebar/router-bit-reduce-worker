"""Data contracts and errors for SQLite WAL CNC tooling rule and snapshot store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from router_bit_reduce.cutter_rank_reduce.models import RankWeightVector


class VersionConflictError(RuntimeError):
    """Raised when optimistic locking detects a stale rule version or sequence."""


class CommitConflictError(RuntimeError):
    """Raised when an idempotent commit key is reused with conflicting payload."""


@dataclass(frozen=True)
class ToolingRuleSpec:
    """Versioned CNC tooling adaptation rule propagated across downstream modules."""

    version: int
    rule_name: str
    watermark_ts: int
    target_chipload_mm: float = 0.18
    max_grad_norm: float = 1.5
    tearout_limit: float = 2.6
    lr_base: float = 0.04
    is_active: bool = True


@dataclass(frozen=True)
class CommitReceipt:
    """Receipt returned after idempotent batch registration or retraction."""

    commit_key: str
    rule_version: int
    status: str
    replayed: bool
    record_count: int
    active_count: int
    digest: str
    payload_json: str


@dataclass(frozen=True)
class ChiploadSnapshotRecord:
    """Persisted checkpoint of ranking weights, Decimal accumulators, and risk audit."""

    snapshot_id: int
    rule_version: int
    seq_no: int
    weights: RankWeightVector
    accumulator_payload: Dict[str, object] = field(default_factory=dict)
    audit_payload: Dict[str, object] = field(default_factory=dict)
    digest: str = ""


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back active CNC tooling rule version in SQLite WAL."""

    previous_version: int
    active_rule: ToolingRuleSpec
    restored_snapshot: Optional[ChiploadSnapshotRecord]
