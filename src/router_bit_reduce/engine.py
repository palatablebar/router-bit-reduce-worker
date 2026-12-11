"""End-to-end CNC router-bit alignment orchestration engine."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from typing import Dict, Iterable, List, Optional, Sequence

from router_bit_reduce.chipload_grad_step.models import GradStepConfig
from router_bit_reduce.chipload_grad_step.service import ChiploadGradStepService
from router_bit_reduce.cutter_parity_probe.models import (
    BenchmarkResult,
    ParityProbeReport,
    SyntheticBatchSpec,
)
from router_bit_reduce.cutter_parity_probe.service import CutterParityProbeService
from router_bit_reduce.cutter_rank_reduce.models import (
    RankReductionResult,
    RankWeightVector,
    ShardAccumulatorState,
)
from router_bit_reduce.cutter_rank_reduce.service import CutterRankReduceService
from router_bit_reduce.flute_feed_norm.models import FeedNormConfig
from router_bit_reduce.flute_feed_norm.service import FluteFeedNormService
from router_bit_reduce.tearout_risk_gate.models import TearoutGateConfig, TearoutGateReport
from router_bit_reduce.tearout_risk_gate.service import TearoutRiskGateService
from router_bit_reduce.timber_spec_ingest.models import (
    CutterCandidateRecord,
    IngestBatchPolicy,
)
from router_bit_reduce.timber_spec_ingest.service import TimberSpecIngestService
from router_bit_reduce.tooling_snap_wal.models import (
    ChiploadSnapshotRecord,
    ToolingRuleSpec,
)
from router_bit_reduce.tooling_snap_wal.service import ToolingSnapWalService

DEFAULT_RULE = ToolingRuleSpec(1, "hardwood-baseline-v1", 1700001000, 0.18, 1.5, 2.6, 0.04, True)


class RouterBitAlignmentEngine:
    """Coordinates all seven domain services with strict rule-version propagation."""

    def __init__(self, db_path: str = ":memory:", initial_rule: ToolingRuleSpec | None = None) -> None:
        self._lock = threading.RLock()
        self._wal = ToolingSnapWalService(db_path=db_path)
        self._active_rule = self._wal.ensure_default_rule(initial_rule or DEFAULT_RULE)
        r = self._active_rule
        init_w = RankWeightVector(rule_version=r.version)

        self._ingest = TimberSpecIngestService(IngestBatchPolicy(r.version, r.watermark_ts))
        self._norm = FluteFeedNormService(FeedNormConfig(r.version, r.target_chipload_mm))
        self._reduce = CutterRankReduceService(init_w)
        self._grad = ChiploadGradStepService(
            GradStepConfig(r.version, r.lr_base, max_grad_norm=r.max_grad_norm), init_w
        )
        self._gate = TearoutRiskGateService(TearoutGateConfig(r.version, r.tearout_limit))
        self._probe = CutterParityProbeService()

        self._accum_state: ShardAccumulatorState = self._reduce.empty_state("live-root")
        self._last_rank: RankReductionResult = self._reduce.finalize_ranking(self._accum_state)
        self._last_gate: TearoutGateReport = self._gate.evaluate_state(self._accum_state, self._reduce)
        self._last_snapshot: Optional[ChiploadSnapshotRecord] = None
        self._restore_from_wal_snapshot(r.version)

    def _restore_from_wal_snapshot(self, rule_version: int) -> None:
        snap = self._wal.get_latest_snapshot(rule_version)
        self._last_snapshot = snap
        if snap is None:
            return
        self._propagate_rule(self._active_rule, restored_weights=snap.weights, step_index=snap.seq_no)
        self._accum_state = (
            self._reduce.deserialize_state(snap.accumulator_payload)
            if snap.accumulator_payload
            else self._reduce.empty_state("live-root")
        )
        self._refresh_views()

    def _refresh_views(self) -> None:
        self._last_rank = self._reduce.finalize_ranking(self._accum_state)
        self._last_gate = self._gate.evaluate_state(self._accum_state, self._reduce)

    def _propagate_rule(
        self, rule: ToolingRuleSpec, restored_weights: RankWeightVector | None = None, step_index: int = 0
    ) -> None:
        """Propagate active ToolingRuleSpec across all downstream stateful services."""
        self._active_rule = rule
        weights = restored_weights or RankWeightVector(rule_version=rule.version)
        self._ingest.update_policy(IngestBatchPolicy(rule.version, rule.watermark_ts))
        self._norm.update_config(FeedNormConfig(rule.version, rule.target_chipload_mm))
        self._reduce.update_weights(weights)
        self._grad.switch_version(
            GradStepConfig(rule.version, rule.lr_base, max_grad_norm=rule.max_grad_norm),
            restored_weights=weights,
            step_index=step_index,
        )
        self._gate.update_config(TearoutGateConfig(rule.version, rule.tearout_limit))

    def close(self) -> None:
        with self._lock:
            self._wal.close()

    @property
    def active_rule(self) -> ToolingRuleSpec:
        return self._active_rule

    def parse_records(self, raw_items: Iterable[Dict[str, object]]) -> List[CutterCandidateRecord]:
        return [self._ingest.parse_record(item) for item in raw_items]

    def submit_match_batch(
        self, commit_key: str, records: Sequence[CutterCandidateRecord], apply_grad_step: bool = True
    ) -> Dict[str, object]:
        """Ingest, normalize, reduce, gate, and durably checkpoint a candidate batch."""
        with self._lock:
            ing = self._ingest.ingest(records)
            norm = self._norm.normalize(ing.items)
            batch_shard = self._reduce.reduce_shard(norm.features, f"commit-{commit_key}")
            receipt = self._wal.register_commit(
                commit_key, self._active_rule.version, ing.total_input, ing.active_count,
                ing.canonical_digest, self._reduce.serialize_state(batch_shard),
            )
            ingest_summary = {
                "total_input": ing.total_input, "active_count": ing.active_count,
                "masked_count": ing.masked_count, "future_gated_count": ing.future_gated_count,
            }
            if receipt.replayed:
                return self._build_batch_response(commit_key, True, ingest_summary, False)

            self._accum_state = self._reduce.merge_shards([self._accum_state, batch_shard], "live-root")
            self._grad.accumulate_microbatch(norm.features)
            grad_clipped = False
            if apply_grad_step:
                step_rep = self._grad.apply_step()
                grad_clipped = step_rep.was_clipped
                self._reduce.update_weights(step_rep.updated_weights)

            self._refresh_views()
            expected_seq = self._last_snapshot.seq_no if self._last_snapshot else 0
            self._last_snapshot = self._wal.save_snapshot(
                self._active_rule.version, expected_seq, self._reduce.weights,
                self._reduce.serialize_state(self._accum_state),
                {
                    "commit_key": commit_key, "approved_count": self._last_gate.approved_count,
                    "quarantined_count": self._last_gate.quarantined_count,
                    "mean_tearout_index": self._last_gate.mean_tearout_index,
                    "drift_alert": self._last_gate.drift_alert,
                    "isolated_bucket_count": self._last_gate.isolated_bucket_count,
                },
            )
            return self._build_batch_response(commit_key, False, ingest_summary, grad_clipped)

    def retract_batch(self, commit_key: str, reason: str = "late_shard_fault") -> Dict[str, object]:
        """Retract a committed late batch and apply exact Decimal inverse delta."""
        with self._lock:
            receipt = self._wal.retract_commit(commit_key, reason=reason)
            if not receipt.replayed and receipt.rule_version == self._active_rule.version:
                late_shard = self._reduce.deserialize_state(json.loads(receipt.payload_json))
                self._accum_state = self._reduce.retract_shard(self._accum_state, late_shard, "live-root")
                self._refresh_views()
                expected_seq = self._last_snapshot.seq_no if self._last_snapshot else 0
                self._last_snapshot = self._wal.save_snapshot(
                    self._active_rule.version, expected_seq, self._reduce.weights,
                    self._reduce.serialize_state(self._accum_state),
                    {
                        "retracted_commit_key": commit_key, "reason": reason,
                        "approved_count": self._last_gate.approved_count,
                        "quarantined_count": self._last_gate.quarantined_count,
                    },
                )
            return {
                "commit_key": commit_key, "status": receipt.status, "replayed": receipt.replayed,
                "active_rule_version": self._active_rule.version,
                "total_active": self._accum_state.total_active,
                "state_digest": self._accum_state.state_digest,
                "ranking_digest": self._last_rank.ranking_digest,
            }

    def publish_rule_version(self, new_rule: ToolingRuleSpec, expected_active_version: int) -> Dict[str, object]:
        """Publish and activate a new rule version, isolating prior accumulators."""
        with self._lock:
            published = self._wal.publish_rule(new_rule, expected_active_version)
            self._propagate_rule(published, restored_weights=None, step_index=0)
            self._accum_state = self._reduce.empty_state("live-root")
            self._last_snapshot = None
            self._refresh_views()
            return {
                "active_rule": asdict(published),
                "stale_flushes": self._grad.accumulator.stale_flushes,
                "state_digest": self._accum_state.state_digest,
            }

    def rollback_rule_version(self, target_version: int, expected_active_version: int) -> Dict[str, object]:
        """Roll back to a prior rule version and restore isolated WAL snapshot."""
        with self._lock:
            receipt = self._wal.rollback_to_version(target_version, expected_active_version)
            snap = receipt.restored_snapshot
            self._propagate_rule(
                receipt.active_rule,
                restored_weights=(snap.weights if snap else None),
                step_index=(snap.seq_no if snap else 0),
            )
            self._accum_state = (
                self._reduce.deserialize_state(snap.accumulator_payload)
                if (snap and snap.accumulator_payload)
                else self._reduce.empty_state("live-root")
            )
            self._last_snapshot = snap
            self._refresh_views()
            return {
                "previous_version": receipt.previous_version,
                "active_rule": asdict(receipt.active_rule),
                "restored_snapshot_seq": snap.seq_no if snap else 0,
                "stale_flushes": self._grad.accumulator.stale_flushes,
                "state_digest": self._accum_state.state_digest,
                "ranking_digest": self._last_rank.ranking_digest,
            }

    @staticmethod
    def _gate_views(report: TearoutGateReport) -> Dict[str, object]:
        return {
            "approved_rankings": [asdict(e) for e in report.approved_entries],
            "quarantined_audits": [asdict(q) for q in report.quarantined_audits],
            "machine_rankings": {
                machine: [asdict(e) for e in entries]
                for machine, entries in report.machine_rankings.items()
            },
            "cutter_change_decisions": [asdict(d) for d in report.change_decisions],
        }

    def _build_batch_response(
        self, commit_key: str, replayed: bool, ingest_summary: Dict[str, int], grad_clipped: bool
    ) -> Dict[str, object]:
        return {
            "commit_key": commit_key, "replayed": replayed,
            "rule_version": self._active_rule.version, "watermark_ts": self._active_rule.watermark_ts,
            "ingest": ingest_summary, "grad_clipped": grad_clipped,
            "weights": asdict(self._reduce.weights),
            "approved_count": self._last_gate.approved_count,
            "quarantined_count": self._last_gate.quarantined_count,
            "mean_tearout_index": self._last_gate.mean_tearout_index,
            "drift_alert": self._last_gate.drift_alert,
            "species_weight_sums": self._last_gate.species_weight_sums,
            **self._gate_views(self._last_gate),
            "isolated_bucket_count": self._last_gate.isolated_bucket_count,
            "effective_ranking_digest": self._last_gate.effective_ranking_digest,
            "ranking_digest": self._last_rank.ranking_digest,
            "snapshot_digest": self._last_snapshot.digest if self._last_snapshot else "",
            "snapshot_seq": self._last_snapshot.seq_no if self._last_snapshot else 0,
        }

    def get_state_summary(self) -> Dict[str, object]:
        with self._lock:
            return {
                "active_rule": asdict(self._active_rule),
                "weights": asdict(self._reduce.weights),
                "total_active": self._accum_state.total_active,
                "total_masked": self._accum_state.total_masked,
                "bucket_count": len(self._accum_state.buckets),
                "state_digest": self._accum_state.state_digest,
                "ranking_digest": self._last_rank.ranking_digest,
                "effective_ranking_digest": self._last_gate.effective_ranking_digest,
                "isolated_bucket_count": self._last_gate.isolated_bucket_count,
                "snapshot_seq": self._last_snapshot.seq_no if self._last_snapshot else 0,
                "snapshot_digest": self._last_snapshot.digest if self._last_snapshot else "",
                **self._gate_views(self._last_gate),
                "quarantined_count": self._last_gate.quarantined_count,
            }

    def get_audit_report(self, limit: int = 20) -> Dict[str, object]:
        with self._lock:
            return {
                "active_rule_version": self._active_rule.version,
                "rules_count": len(self._wal.list_rules()),
                "stale_gradient_flushes": self._grad.accumulator.stale_flushes,
                "mean_tearout_index": self._last_gate.mean_tearout_index,
                "rolling_drift_delta": self._last_gate.rolling_drift_delta,
                "drift_alert": self._last_gate.drift_alert,
                "quarantined_audits": [asdict(q) for q in self._last_gate.quarantined_audits],
                "cutter_change_decisions": [asdict(d) for d in self._last_gate.change_decisions],
                "isolated_bucket_count": self._last_gate.isolated_bucket_count,
                "effective_ranking_digest": self._last_gate.effective_ranking_digest,
                "wal": self._wal.audit_summary(limit=limit),
            }

    def run_parity_check(self, spec: SyntheticBatchSpec | None = None) -> ParityProbeReport:
        batch_spec = spec or SyntheticBatchSpec(
            48, 9922, self._active_rule.watermark_ts, True, True, 1e8, True
        )
        records = self._probe.generate_synthetic_batch(batch_spec)
        return self._probe.verify_five_state_parity(
            records, self._active_rule.version, batch_spec.watermark_ts
        )

    def run_benchmark(self, items: int = 400, batches: int = 8) -> BenchmarkResult:
        return self._probe.run_memory_benchmark(items, batches, self._active_rule.version)
