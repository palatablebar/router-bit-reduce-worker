"""Data contracts for five-state numerical parity verification and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class SyntheticBatchSpec:
    """Parameters for generating deterministic CNC woodworking cutter batches."""

    item_count: int = 48
    seed: int = 9922
    watermark_ts: int = 1700001000
    include_masked: bool = True
    include_future: bool = True
    high_baseline_rpm: float = 0.0
    extreme_score_spike: bool = False


@dataclass(frozen=True)
class ModeComparison:
    """Parity measurements comparing one execution mode against full-batch baseline."""

    mode_name: str
    active_count: int
    order_exact_match: bool
    digest_exact_match: bool
    max_score_delta: float
    max_stats_delta: float
    max_grad_delta: float
    disposition_exact_match: bool = True


@dataclass(frozen=True)
class ParityProbeReport:
    """Aggregate five-state equivalence and late-retraction verification report."""

    rule_version: int
    baseline_digest: str
    tolerance: float
    all_passed: bool
    max_overall_delta: float
    retraction_exact_match: bool
    comparisons: Tuple[ModeComparison, ...] = field(default_factory=tuple)
    disposition_all_matched: bool = True


@dataclass(frozen=True)
class BenchmarkResult:
    """Throughput, P95 latency, and tracemalloc peak memory measurement."""

    items_processed: int
    batches: int
    elapsed_seconds: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_bytes: int
    bytes_per_item: float
    species_summary: Dict[str, int] = field(default_factory=dict)
