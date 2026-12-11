"""Five-state equivalence probe, synthetic data generator, and memory benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Dict, List, Sequence, Tuple

from router_bit_reduce.chipload_grad_step.models import GradStepConfig
from router_bit_reduce.chipload_grad_step.service import ChiploadGradStepService
from router_bit_reduce.cutter_rank_reduce.models import (
    RankReductionResult,
    RankWeightVector,
    ShardAccumulatorState,
)
from router_bit_reduce.cutter_rank_reduce.service import CutterRankReduceService
from router_bit_reduce.flute_feed_norm.models import FeedNormConfig, SpeciesFeedStats
from router_bit_reduce.flute_feed_norm.service import FluteFeedNormService
from router_bit_reduce.tearout_risk_gate.models import TearoutGateConfig, TearoutGateReport
from router_bit_reduce.tearout_risk_gate.service import TearoutRiskGateService
from router_bit_reduce.timber_spec_ingest.models import (
    CutterCandidateRecord,
    IngestBatchPolicy,
)
from router_bit_reduce.timber_spec_ingest.service import TimberSpecIngestService

from .models import (
    BenchmarkResult,
    ModeComparison,
    ParityProbeReport,
    SyntheticBatchSpec,
)

SPECIES_DENSITY: Tuple[Tuple[str, float], ...] = (
    ("OAK", 740.0), ("WALNUT", 640.0), ("MAPLE", 705.0),
    ("BIRCH", 670.0), ("TEAK", 655.0), ("CHERRY", 580.0),
)
CUTTER_PROFILES: Tuple[Tuple[str, int, float], ...] = (
    ("spiral_upcut", 2, 32.0), ("spiral_downcut", 2, 30.0),
    ("compression_2flute", 2, 35.0), ("straight_carbide", 2, 12.0),
    ("flush_trim_3flute", 3, 28.0),
)
SHARDS: Tuple[str, ...] = ("cnc-north-a", "cnc-north-b", "cnc-south-a", "cnc-south-b")


class CutterParityProbeService:
    """Verifies five-state ranking/gradient parity and O(N) memory scaling."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tolerance = tolerance

    def generate_synthetic_batch(self, spec: SyntheticBatchSpec) -> List[CutterCandidateRecord]:
        """Generate deterministic CNC woodworking cutter candidate records."""
        rng = random.Random(spec.seed)
        records: List[CutterCandidateRecord] = []
        for idx in range(spec.item_count):
            species_code, base_density = SPECIES_DENSITY[idx % len(SPECIES_DENSITY)]
            profile_name, flutes, helix = CUTTER_PROFILES[idx % len(CUTTER_PROFILES)]
            shard_id = SHARDS[idx % len(SHARDS)]
            density = round(base_density + rng.uniform(-18.0, 22.0), 3)
            rpm = round(spec.high_baseline_rpm + 18000.0 + rng.uniform(-650.0, 750.0), 4)
            feed = round(rng.uniform(0.14, 0.23) * rpm * float(flutes), 4)
            raw_score = round(rng.uniform(0.45, 4.85), 6)
            if spec.extreme_score_spike and idx % 11 == 0:
                raw_score = 950.0 if (idx % 2 == 0) else -950.0
            event_ts = spec.watermark_ts - ((spec.item_count - idx) * 3)
            if spec.include_future and idx % 13 == 12:
                event_ts = spec.watermark_ts + 90 + idx
            records.append(
                CutterCandidateRecord(
                    f"BIT-{spec.seed}-{idx:05d}", species_code, profile_name, shard_id,
                    event_ts, density, rpm, feed, flutes, helix, raw_score,
                    bool(spec.include_masked and idx % 17 == 5),
                    bool(spec.include_masked and idx % 19 == 7),
                )
            )
        return records

    @staticmethod
    def _chunk(records: Sequence[CutterCandidateRecord], size: int) -> List[List[CutterCandidateRecord]]:
        step = max(1, size)
        return [list(records[i : i + step]) for i in range(0, len(records), step)]

    def _run_partitioned_mode(
        self,
        partitions: Sequence[Sequence[CutterCandidateRecord]],
        rule_version: int,
        watermark_ts: int,
    ) -> Tuple[Dict[str, SpeciesFeedStats], RankReductionResult, RankWeightVector, TearoutGateReport]:
        ingest_svc = TimberSpecIngestService(IngestBatchPolicy(rule_version, watermark_ts))
        norm_svc = FluteFeedNormService(FeedNormConfig(rule_version))
        weights = RankWeightVector(rule_version)
        reduce_svc = CutterRankReduceService(weights)
        grad_svc = ChiploadGradStepService(GradStepConfig(rule_version), weights)
        gate_svc = TearoutRiskGateService(TearoutGateConfig(rule_version))

        ingested_parts = [ingest_svc.ingest(part) for part in partitions]
        merged_stats: Dict[str, SpeciesFeedStats] = {}
        for part in ingested_parts:
            merged_stats = norm_svc.merge_species_stats(
                merged_stats, norm_svc.compute_species_stats(part.items)
            )

        shard_states: List[ShardAccumulatorState] = []
        for idx, part in enumerate(ingested_parts):
            norm_res = norm_svc.normalize(part.items, shared_stats=merged_stats)
            shard_states.append(reduce_svc.reduce_shard(norm_res.features, f"part-{idx}"))
            grad_svc.accumulate_microbatch(norm_res.features)

        merged_state = reduce_svc.merge_shards(shard_states, "merged")
        gate_report = gate_svc.evaluate_state(merged_state, reduce_svc)
        return (
            merged_stats,
            reduce_svc.finalize_ranking(merged_state),
            grad_svc.apply_step().updated_weights,
            gate_report,
        )

    @staticmethod
    def _max_stats_delta(base: Dict[str, SpeciesFeedStats], other: Dict[str, SpeciesFeedStats]) -> float:
        max_d = 0.0
        for key in set(base.keys()) | set(other.keys()):
            a, b = base.get(key), other.get(key)
            if a is None or b is None:
                return float("inf")
            max_d = max(
                max_d,
                abs(a.mean_rpm - b.mean_rpm), abs(a.std_rpm - b.std_rpm),
                abs(a.mean_chipload - b.mean_chipload), abs(a.std_chipload - b.std_chipload),
            )
        return max_d

    @staticmethod
    def _max_rank_delta(base: RankReductionResult, other: RankReductionResult) -> Tuple[bool, float]:
        b_ord = [(e.species_code, e.cutter_profile, e.rank_position) for e in base.ranked_entries]
        o_ord = [(e.species_code, e.cutter_profile, e.rank_position) for e in other.ranked_entries]
        if b_ord != o_ord:
            return False, float("inf")
        max_d = max(
            (abs(a.mean_composite_score - b.mean_composite_score) for a, b in zip(base.ranked_entries, other.ranked_entries)),
            default=0.0,
        )
        return True, max_d

    @staticmethod
    def _max_weight_delta(base: RankWeightVector, other: RankWeightVector) -> float:
        return max(
            abs(base.rpm_weight - other.rpm_weight),
            abs(base.chipload_weight - other.chipload_weight),
            abs(base.density_weight - other.density_weight),
            abs(base.helix_weight - other.helix_weight),
            abs(base.raw_score_weight - other.raw_score_weight),
        )

    @staticmethod
    def _disposition_key(report: TearoutGateReport) -> Tuple[object, ...]:
        """Canonical key for quarantine, decisions, and per-machine recommendations."""
        return (
            tuple(
                (q.species_code, q.cutter_profile, q.shard_id, q.reason, q.tearout_risk_index)
                for q in report.quarantined_audits
            ),
            tuple(
                (d.shard_id, d.species_code, d.cutter_profile, d.decision, d.recommended_cutter)
                for d in report.change_decisions
            ),
            tuple(
                (e.species_code, e.cutter_profile, e.rank_position, e.active_count,
                 round(e.mean_composite_score, 12), round(e.normalized_weight, 15))
                for e in report.approved_entries
            ),
            tuple(
                sorted(
                    (machine, tuple(e.cutter_profile for e in entries))
                    for machine, entries in report.machine_rankings.items()
                )
            ),
            report.effective_ranking_digest,
            report.isolated_bucket_count,
            report.mean_tearout_index,
            report.drift_alert,
        )

    def verify_five_state_parity(
        self,
        records: Sequence[CutterCandidateRecord],
        rule_version: int = 1,
        watermark_ts: int = 1700001000,
        micro_batch_size: int = 5,
    ) -> ParityProbeReport:
        """Verify full, single, micro, shuffled, sharded, padded parity and retraction."""
        base_stats, base_rank, base_weights, base_gate = self._run_partitioned_mode(
            [records], rule_version, watermark_ts
        )
        base_disposition = self._disposition_key(base_gate)
        shuffled = list(records)
        random.Random(1009).shuffle(shuffled)

        by_shard: Dict[str, List[CutterCandidateRecord]] = {}
        for rec in records:
            by_shard.setdefault(rec.shard_id, []).append(rec)
        shard_parts = [by_shard[k] for k in sorted(by_shard.keys())]
        padded = list(records) + [
            CutterCandidateRecord(
                f"PAD-EMPTY-{i}", "OAK", "spiral_upcut", "cnc-pad", watermark_ts - 10,
                720.0, 18000.0, 6400.0, 2, 30.0, 99.0, False, True,
            )
            for i in range(4)
        ]

        modes = (
            ("single_record", self._chunk(records, 1)),
            ("micro_batch", self._chunk(records, micro_batch_size)),
            ("shuffled_order", [shuffled]),
            ("multi_shard", shard_parts),
            ("padded_masked", [padded]),
        )
        comparisons: List[ModeComparison] = []
        max_overall = 0.0
        all_passed = True
        disposition_all = True
        for name, parts in modes:
            m_stats, m_rank, m_weights, m_gate = self._run_partitioned_mode(parts, rule_version, watermark_ts)
            s_delta = self._max_stats_delta(base_stats, m_stats)
            ord_ok, r_delta = self._max_rank_delta(base_rank, m_rank)
            g_delta = self._max_weight_delta(base_weights, m_weights)
            dig_ok = base_rank.ranking_digest == m_rank.ranking_digest and base_rank.total_active == m_rank.total_active
            disp_ok = self._disposition_key(m_gate) == base_disposition
            disposition_all = disposition_all and disp_ok
            local_max = max(s_delta, r_delta, g_delta)
            max_overall = max(max_overall, local_max)
            if not (ord_ok and dig_ok and disp_ok and local_max <= self._tolerance):
                all_passed = False
            comparisons.append(
                ModeComparison(name, m_rank.total_active, ord_ok, dig_ok, r_delta, s_delta, g_delta, disp_ok)
            )

        retract_ok = self._verify_retraction_roundtrip(records, rule_version, watermark_ts)
        return ParityProbeReport(
            rule_version, base_rank.ranking_digest, self._tolerance,
            (all_passed and retract_ok), max_overall, retract_ok, tuple(comparisons),
            disposition_all_matched=disposition_all,
        )

    def _verify_retraction_roundtrip(
        self, records: Sequence[CutterCandidateRecord], rule_version: int, watermark_ts: int
    ) -> bool:
        ingest_svc = TimberSpecIngestService(IngestBatchPolicy(rule_version, watermark_ts))
        norm_svc = FluteFeedNormService(FeedNormConfig(rule_version))
        reduce_svc = CutterRankReduceService(RankWeightVector(rule_version))
        late = self.generate_synthetic_batch(
            SyntheticBatchSpec(8, 7771, watermark_ts, include_masked=False, include_future=False)
        )
        base_ing, late_ing = ingest_svc.ingest(records), ingest_svc.ingest(late)
        shared = norm_svc.merge_species_stats(
            norm_svc.compute_species_stats(base_ing.items),
            norm_svc.compute_species_stats(late_ing.items),
        )
        b_state = reduce_svc.reduce_shard(norm_svc.normalize(base_ing.items, shared).features, "base")
        l_state = reduce_svc.reduce_shard(norm_svc.normalize(late_ing.items, shared).features, "late")
        combined = reduce_svc.merge_shards([b_state, l_state], "combined")
        return reduce_svc.retract_shard(combined, l_state, "retracted").state_digest == b_state.state_digest

    def run_memory_benchmark(
        self, item_count: int = 600, batches: int = 10, rule_version: int = 1
    ) -> BenchmarkResult:
        """Stream synthetic batches and measure throughput, P95 latency, and peak RAM."""
        total_items = max(10, int(item_count))
        batch_count = max(1, min(int(batches), total_items))
        per_batch = max(1, total_items // batch_count)
        watermark_ts = 1700005000

        ingest_svc = TimberSpecIngestService(IngestBatchPolicy(rule_version, watermark_ts))
        norm_svc = FluteFeedNormService(FeedNormConfig(rule_version))
        weights = RankWeightVector(rule_version)
        reduce_svc = CutterRankReduceService(weights)
        grad_svc = ChiploadGradStepService(GradStepConfig(rule_version), weights)
        gate_svc = TearoutRiskGateService(TearoutGateConfig(rule_version))

        latencies_ms: List[float] = []
        species_counts: Dict[str, int] = {}
        processed = 0
        running_state = reduce_svc.empty_state("bench-root")

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for b_idx in range(batch_count):
                b_start = time.perf_counter()
                batch_records = self.generate_synthetic_batch(
                    SyntheticBatchSpec(per_batch, 9922 + b_idx, watermark_ts)
                )
                ing = ingest_svc.ingest(batch_records)
                norm = norm_svc.normalize(ing.items)
                shard = reduce_svc.reduce_shard(norm.features, f"b-{b_idx}")
                running_state = reduce_svc.merge_shards([running_state, shard], "bench-root")
                grad_svc.accumulate_microbatch(norm.features)
                grad_svc.apply_step()
                gate_svc.evaluate_state(running_state, reduce_svc)
                for sp, cnt in ing.species_counts.items():
                    species_counts[sp] = species_counts.get(sp, 0) + cnt
                processed += len(batch_records)
                latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
            elapsed = max(time.perf_counter() - t_start, 1e-9)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(0.95 * float(len(latencies_ms))))
        return BenchmarkResult(
            processed, batch_count, round(elapsed, 6), round(float(processed) / elapsed, 2),
            round(latencies_ms[p95_idx], 4), int(peak_bytes),
            round(float(peak_bytes) / float(max(1, processed)), 2), dict(sorted(species_counts.items())),
        )
