"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Dict, Sequence

from router_bit_reduce.cutter_parity_probe.models import SyntheticBatchSpec
from router_bit_reduce.cutter_parity_probe.service import CutterParityProbeService
from router_bit_reduce.engine import RouterBitAlignmentEngine
from router_bit_reduce.http_api import create_http_server
from router_bit_reduce.tooling_snap_wal.models import ToolingRuleSpec, VersionConflictError


def run_demo_command(db_path: str = ":memory:", items: int = 48) -> Dict[str, object]:
    """Execute end-to-end CNC router-bit alignment demo and return JSON diagnostics."""
    engine = RouterBitAlignmentEngine(db_path=db_path)
    probe = CutterParityProbeService()
    try:
        spec = SyntheticBatchSpec(items, 9922, engine.active_rule.watermark_ts, True, True, 1e7, False)
        records = probe.generate_synthetic_batch(spec)
        submit_res = engine.submit_match_batch("demo-batch-001", records)
        replay_res = engine.submit_match_batch("demo-batch-001", records)
        parity = engine.run_parity_check(spec)
        state = engine.get_state_summary()
        return {
            "command": "demo", "active_rule_version": engine.active_rule.version,
            "watermark_ts": engine.active_rule.watermark_ts, "ingest": submit_res["ingest"],
            "idempotent_replay_detected": bool(replay_res["replayed"]),
            "approved_count": submit_res["approved_count"],
            "quarantined_count": submit_res["quarantined_count"],
            "parity_all_passed": parity.all_passed, "parity_max_delta": parity.max_overall_delta,
            "retraction_exact_match": parity.retraction_exact_match,
            "checkpoint_digest": state["snapshot_digest"], "ranking_digest": state["ranking_digest"],
        }
    finally:
        engine.close()


def run_bench_command(items: int = 400, batches: int = 8) -> Dict[str, object]:
    """Execute O(N) streaming throughput and tracemalloc peak memory benchmark."""
    engine = RouterBitAlignmentEngine(db_path=":memory:")
    try:
        return {"command": "bench", **asdict(engine.run_benchmark(items=items, batches=batches))}
    finally:
        engine.close()


def run_fault_replay_command(items: int = 48) -> Dict[str, object]:
    """Replay five-state parity, optimistic version conflicts, rollback, and retraction."""
    engine = RouterBitAlignmentEngine(db_path=":memory:")
    probe = CutterParityProbeService()
    try:
        wm = engine.active_rule.watermark_ts
        spec = SyntheticBatchSpec(items, 9922, wm, True, True, 1e8, True)
        parity = engine.run_parity_check(spec)
        batch_a = probe.generate_synthetic_batch(SyntheticBatchSpec(18, 3101, wm))
        batch_late = probe.generate_synthetic_batch(SyntheticBatchSpec(6, 3102, wm, False, False))

        res_a = engine.submit_match_batch("fault-base", batch_a)
        base_digest = str(res_a["ranking_digest"])
        engine.submit_match_batch("fault-late", batch_late)
        retract_res = engine.retract_batch("fault-late", reason="chipped_carbide_retract")
        retract_restored = str(retract_res["ranking_digest"]) == base_digest

        engine.publish_rule_version(
            ToolingRuleSpec(2, "hardwood-tight-v2", wm + 500, 0.16, 1.2, 2.2, 0.03),
            expected_active_version=1,
        )
        conflict_caught = False
        try:
            engine.publish_rule_version(ToolingRuleSpec(3, "stale-writer-v3", wm + 800), 1)
        except VersionConflictError:
            conflict_caught = True

        rollback_res = engine.rollback_rule_version(target_version=1, expected_active_version=2)
        rollback_restored = (
            int(rollback_res["active_rule"]["version"]) == 1
            and str(rollback_res["ranking_digest"]) == base_digest
        )
        return {
            "command": "fault-replay", "parity_all_passed": parity.all_passed,
            "parity_max_delta": parity.max_overall_delta,
            "modes_verified": [c.mode_name for c in parity.comparisons],
            "retract_exact_restored": retract_restored,
            "version_conflict_guarded": conflict_caught,
            "rollback_exact_restored": rollback_restored,
            "all_faults_passed": bool(
                parity.all_passed and retract_restored and conflict_caught and rollback_restored
            ),
        }
    finally:
        engine.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="router_bit_reduce",
        description="CNC router-bit timber species alignment and deterministic shard reduction",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    p_demo = sub.add_parser("demo", help="Run full synthetic alignment diagnostic pipeline")
    p_demo.add_argument("--db-path", default=":memory:")
    p_demo.add_argument("--items", type=int, default=48)
    p_bench = sub.add_parser("bench", help="Run O(N) throughput and tracemalloc benchmark")
    p_bench.add_argument("--items", type=int, default=400)
    p_bench.add_argument("--batches", type=int, default=8)
    p_fault = sub.add_parser("fault-replay", aliases=["fuzz"], help="Verify parity and fault recovery")
    p_fault.add_argument("--items", type=int, default=48)
    p_serve = sub.add_parser("serve", help="Run stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--db-path", default=":memory:")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "demo":
        print(json.dumps(run_demo_command(args.db_path, args.items), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench_command(args.items, args.batches), indent=2, sort_keys=True))
        return 0
    if args.subcommand in ("fault-replay", "fuzz"):
        output = run_fault_replay_command(args.items)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0 if output["all_faults_passed"] else 1
    if args.subcommand == "serve":
        engine = RouterBitAlignmentEngine(db_path=args.db_path)
        server = create_http_server(engine, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
