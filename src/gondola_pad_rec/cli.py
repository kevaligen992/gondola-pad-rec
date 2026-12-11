from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .clamp_replay.service import ClampReplayVerifier, generate_synthetic_ropeway_records
from .grip_manifest.contracts import InspectionWindow
from .http_api import create_server
from .liner_scorer.service import default_liner_weights
from .pipeline import BatchRankRequest, RopewayLinerPipeline


def run_demo() -> dict[str, Any]:
    """Run an end-to-end alpine gondola liner matching demo and return structured JSON."""
    base_ts = 1765300000
    pipeline = RopewayLinerPipeline(db_path=":memory:")
    try:
        records = generate_synthetic_ropeway_records(
            count=20, rule_gen="RG-2026.04", base_ts=base_ts, seed=1419, include_anomalies=True, include_padding=True
        )
        req = BatchRankRequest(
            "DEMO-BATCH-001", "DEMO-IDEM-001", "RG-2026.04", 0, base_ts, base_ts + 3600,
            records, microbatch_size=5, apply_update=True, pad_to_width=True,
        )
        resp = pipeline.process_rank_batch(req)
        return {
            "command": "demo", "batch_id": resp["batch_id"], "rule_gen": resp["rule_gen"],
            "ingest": resp["ingest"],
            "sentinel": {
                "quarantined_stations": resp["sentinel"]["quarantined_stations"],
                "long_tail_preserved_count": resp["sentinel"]["long_tail_preserved_count"],
            },
            "reduction_summary": resp["reduction_summary"],
            "checkpoint_revision": resp["checkpoint"]["revision"],
            "top5_ranked_liners": resp["ranked_liners"][:5],
        }
    finally:
        pipeline.close()


def run_bench(grips: int = 600, batch_size: int = 16, seed: int = 1419) -> dict[str, Any]:
    """Execute the O(N) throughput, P95 latency, and tracemalloc memory benchmark."""
    report = ClampReplayVerifier().run_linear_benchmark(grips_count=grips, batch_size=batch_size, seed=seed)
    return {
        "command": "bench", "grips": report.grips_count, "batch_size": report.batch_size,
        "elapsed_ms": report.elapsed_ms, "throughput": report.throughput_grips_per_sec,
        "p50_ms": report.p50_ms, "p95_ms": report.p95_ms, "peak_kb": report.peak_kb,
        "linear_scaling_ratio": report.linear_scaling_ratio, "parity_passed": report.parity_passed,
    }


def run_fault_replay() -> dict[str, Any]:
    """Replay five-mode numerical parity, faulty shard quarantine, and rule-gen reset."""
    base_ts = 1765300000
    window = InspectionWindow(start_ts=base_ts, end_ts=base_ts + 3600)
    records = generate_synthetic_ropeway_records(
        count=24, rule_gen="RG-2026.04", base_ts=base_ts, seed=1419,
        include_anomalies=True, include_padding=True, large_odometer_base=1_000_000_000.0,
    )
    verifier, weights = ClampReplayVerifier(), default_liner_weights("RG-2026.04")
    parity = verifier.verify_five_mode_parity(records, window, weights, microbatch_size=4)
    pre_post = verifier.audit_pre_post_ranking(records, window, weights, microbatch_size=4)

    pipeline = RopewayLinerPipeline(db_path=":memory:")
    try:
        req = BatchRankRequest(
            "REPLAY-01", "REPLAY-IDEM-01", "RG-2026.04", 0, base_ts, base_ts + 3600, records, microbatch_size=4
        )
        first = pipeline.process_rank_batch(req)
        replayed = pipeline.process_rank_batch(req)
        retracted = pipeline.retract_station_shard(f"ST-VALLEY-01#{req.batch_id}", reason="late_ice_sensor_audit")
        # Consecutive withdrawal must accumulate tombstones and rebuild from retained history,
        # never restore a snapshot that contains the first retracted shard again.
        second_retracted = pipeline.retract_station_shard(
            f"ST-RIDGE-02#{req.batch_id}", reason="consecutive_recheck"
        )
        rule_switch = pipeline.register_rule_generation("RG-2026.05", activate=True)
    finally:
        pipeline.close()

    return {
        "command": "fault-replay",
        "five_mode_parity": {
            "all_passed": parity.all_passed, "tolerance": parity.tolerance, "modes": list(parity.modes_checked),
            "diffs": [
                {
                    "mode": d.mode_b, "order_exact_match": d.order_exact_match,
                    "max_score_abs_diff": d.max_score_abs_diff, "max_weight_abs_diff": d.max_weight_abs_diff,
                    "max_mean_abs_diff": d.max_mean_abs_diff, "max_var_abs_diff": d.max_var_abs_diff,
                    "max_odometer_var_diff": d.max_odometer_var_diff, "passed": d.passed,
                }
                for d in parity.pairwise_diffs
            ],
        },
        "pre_post_audit": {
            "candidate_count": pre_post.candidate_count, "max_score_shift": round(pre_post.max_score_shift, 8),
            "rank_swaps": pre_post.rank_swaps, "grad_clipped": pre_post.grad_clipped,
        },
        "ledger_checks": {
            "quarantined_stations": first["sentinel"]["quarantined_stations"],
            "long_tail_preserved_count": first["sentinel"]["long_tail_preserved_count"],
            "idempotent_replay_hit": replayed["idempotent_replay"],
            "retracted_shard": retracted["shard_id"],
            "restored_step_count": retracted["restored_checkpoint"]["step_count"],
            "rebuild_effective_revision": retracted["effective"]["effective_revision"],
            "consecutive_retracted_shard": second_retracted["shard_id"],
            "consecutive_revision": second_retracted["effective"]["effective_revision"],
            "consecutive_excluded_shards": second_retracted["rebuild"]["excluded_shards"],
            "rule_switch_gen": rule_switch["rule_gen"],
            "rule_switch_revision": rule_switch["revision"],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gondola_pad_rec", description="Mountain gondola liner matching engine")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end alpine liner matching demonstration")
    bench_p = sub.add_parser("bench", help="Run linear throughput, P95, and tracemalloc benchmark")
    bench_p.add_argument("--grips", type=int, default=600)
    bench_p.add_argument("--batch-size", type=int, default=16)
    bench_p.add_argument("--seed", type=int, default=1419)
    sub.add_parser("fault-replay", help="Run 5-mode parity, fault isolation, and ledger replay")
    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8080)
    serve_p.add_argument("--db", default=":memory:")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.grips, args.batch_size, args.seed), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        res = run_fault_replay()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["five_mode_parity"]["all_passed"] else 1
    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
