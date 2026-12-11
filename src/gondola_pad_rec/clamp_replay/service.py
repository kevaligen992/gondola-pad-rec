from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Mapping, Sequence

from gondola_pad_rec.cable_reduce.service import CableShardReducer
from gondola_pad_rec.friction_scale.service import FrictionScalerRegistry, load_default_scaler_registry
from gondola_pad_rec.grip_manifest.contracts import GripCandidateRecord, InspectionWindow
from gondola_pad_rec.grip_manifest.service import GripManifestAssembler
from gondola_pad_rec.liner_scorer.contracts import LinerModelWeights, RankedLinerCandidate
from gondola_pad_rec.liner_scorer.service import LinerRankEngine, default_liner_weights
from gondola_pad_rec.slope_sentinel.service import SlopeSentinelAuditor

from .contracts import (
    FiveModeParityReport,
    PrePostRankingAudit,
    RankingAuditDiff,
    ReplayBenchmarkReport,
)


def generate_synthetic_ropeway_records(
    count: int = 24,
    rule_gen: str = "RG-2026.04",
    base_ts: int = 1765300000,
    seed: int = 1419,
    include_anomalies: bool = False,
    include_padding: bool = False,
    large_odometer_base: float = 1_000_000_000.0,
) -> list[dict[str, Any]]:
    """Build deterministic alpine detachable-grip telemetry records for replay and benchmarks."""
    rng = random.Random(seed)
    stations = ("ST-VALLEY-01", "ST-RIDGE-02", "ST-SUMMIT-03", "ST-GLACIER-04")
    lots = ("PU82-L01", "PU85-L02", "RB76-L03", "PU88-L04")
    records: list[dict[str, Any]] = []

    for idx in range(count):
        if idx % 11 == 3:
            feats = [
                round(35.0 + rng.uniform(0.0, 8.5), 3), round(82.0 + rng.uniform(0.0, 14.0), 3),
                round(48.0 + rng.uniform(-1.5, 2.5), 3), round(34.0 + rng.uniform(0.0, 8.0), 3),
                round(540.0 + rng.uniform(0.0, 420.0), 2), round(20.5 + rng.uniform(0.0, 11.0), 3),
                round(-14.0 - rng.uniform(0.0, 9.0), 3), round(82.0 + rng.uniform(-2.0, 6.0), 2),
            ]
        else:
            feats = [
                round(14.0 + rng.uniform(0.0, 18.0), 3), round(45.0 + rng.uniform(0.0, 35.0), 3),
                round(46.0 + rng.uniform(-3.0, 4.0), 3), round(26.0 + rng.uniform(0.0, 12.0), 3),
                round(320.0 + rng.uniform(0.0, 680.0), 2), round(4.0 + rng.uniform(0.0, 12.0), 3),
                round(-6.0 + rng.uniform(0.0, 14.0), 3), round(74.0 + rng.uniform(-5.0, 12.0), 2),
            ]
        margin = max(0.08, min(0.96, 0.48 + 0.012 * (feats[3] - 30.0) - 0.008 * (feats[0] - 20.0) + 0.006 * (feats[7] - 78.0)))
        records.append({
            "grip_id": f"G-{(idx // 2) + 1:04d}", "station_id": stations[idx % len(stations)],
            "liner_lot": lots[(idx * 3 + idx // 4) % len(lots)], "rule_gen": rule_gen,
            "observed_ts": base_ts + (idx * 7) % 3000, "features": feats, "cabin_load_kg": feats[4],
            "is_padding": False, "is_empty_cabin": False, "target_grip_margin": round(margin, 6),
            "offset_odometer_m": large_odometer_base + round(0.125 * idx + rng.uniform(0.01, 0.99), 6),
        })

    if include_padding:
        for p in range(3):
            records.append({
                "grip_id": f"G-EMPTY-{p:02d}", "station_id": stations[p % len(stations)], "liner_lot": lots[0],
                "rule_gen": rule_gen, "observed_ts": base_ts + 100 + p,
                "features": [0.0, 0.0, 48.0, 0.0, 0.0, 0.0, 0.0, 78.0], "cabin_load_kg": 0.0,
                "is_padding": p == 0, "is_empty_cabin": p > 0, "target_grip_margin": 0.0,
                "offset_odometer_m": large_odometer_base + 500.0 + p,
            })
    if include_anomalies:
        for a in range(3):
            records.append({
                "grip_id": f"G-FAULT-{a:02d}", "station_id": "ST-FAULT-99", "liner_lot": "RB76-L03",
                "rule_gen": rule_gen, "observed_ts": base_ts + 250 + a,
                "features": [26.0, 120.0, 12.0, 95.0, 1100.0, 15.0, -5.0, 78.0], "cabin_load_kg": 1100.0,
                "is_padding": False, "is_empty_cabin": False, "target_grip_margin": 0.1,
                "offset_odometer_m": large_odometer_base + 800.0 + a,
            })
    return records


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * pct
    low, high = int(math.floor(pos)), int(math.ceil(pos))
    return sorted_vals[low] if low == high else sorted_vals[low] * (1.0 - (pos - low)) + sorted_vals[high] * (pos - low)


class ClampReplayVerifier:
    """Verifies pre/post ranking alignment, 5-mode numerical parity, and linear scaling."""

    def __init__(self, scaler_registry: FrictionScalerRegistry | None = None, sentinel: SlopeSentinelAuditor | None = None) -> None:
        self.assembler = GripManifestAssembler()
        self.scaler = scaler_registry or load_default_scaler_registry()
        self.sentinel = sentinel or SlopeSentinelAuditor()
        self.reducer = CableShardReducer()

    def _run_execution_mode(
        self, records: Sequence[Mapping[str, Any] | GripCandidateRecord], window: InspectionWindow,
        initial_weights: LinerModelWeights, mode: str, microbatch_size: int, seed: int,
    ) -> tuple[Any, LinerModelWeights, tuple[RankedLinerCandidate, ...]]:
        rule_gen, working = initial_weights.rule_gen, list(records)
        if mode == "shuffled":
            random.Random(seed).shuffle(working)
        bs = 1 if mode == "single" else (max(2, microbatch_size) if mode == "microbatch" else max(1, len(working)))
        ingest = self.assembler.ingest_payloads(
            working, window=window, batch_size=bs, default_rule_gen=rule_gen, pad_to_width=(mode == "microbatch")
        )
        all_slots = [slot for sl in ingest.slices for slot in sl.slots]
        trust_map = self.sentinel.evaluate_slots(all_slots).trust_weight_map()
        engine = LinerRankEngine(initial_weights)
        groups = (
            list(self.assembler.build_station_shards(all_slots).items())
            if mode == "station_sharded"
            else [(f"SLICE-{sl.slice_index}", sl.slots) for sl in ingest.slices]
        )
        shard_reds, scaled_all = [], []
        for label, group_slots in groups:
            scale_rep = self.scaler.transform_slots(group_slots, rule_gen)
            shard_reds.append(self.reducer.reduce_shard(label, scale_rep.samples, trust_map))
            engine.accumulate_microbatch(scale_rep.samples, trust_map)
            scaled_all.extend(scale_rep.samples)
        summary = self.reducer.merge_shard_reductions(shard_reds)
        step = engine.commit_logical_step()
        return summary, step.next_weights, engine.rank_candidates(scaled_all, trust_map)

    def verify_five_mode_parity(
        self, records: Sequence[Mapping[str, Any] | GripCandidateRecord], window: InspectionWindow,
        initial_weights: LinerModelWeights | None = None, microbatch_size: int = 4, tolerance: float = 1e-11, seed: int = 1419,
    ) -> FiveModeParityReport:
        weights = initial_weights or default_liner_weights()
        modes = ("full_batch", "single", "microbatch", "shuffled", "station_sharded")
        results = {m: self._run_execution_mode(records, window, weights, m, microbatch_size, seed) for m in modes}
        ref_sum, ref_w, ref_ranked = results["full_batch"]
        ref_order = [(c.grip_id, c.liner_lot, c.station_id) for c in ref_ranked]
        ref_scores = {(c.grip_id, c.liner_lot, c.station_id): c.priority_score for c in ref_ranked}
        diffs: list[RankingAuditDiff] = []
        for mode in modes[1:]:
            cur_sum, cur_w, cur_ranked = results[mode]
            order_ok = [(c.grip_id, c.liner_lot, c.station_id) for c in cur_ranked] == ref_order
            s_diff = max((abs(c.priority_score - ref_scores.get((c.grip_id, c.liner_lot, c.station_id), 0.0)) for c in cur_ranked), default=0.0)
            w_diff = max([abs(a - b) for a, b in zip(cur_w.weights, ref_w.weights)] + [abs(cur_w.bias - ref_w.bias)], default=0.0)
            m_diff = max((abs(a - b) for a, b in zip(cur_sum.feature_means, ref_sum.feature_means)), default=0.0)
            v_diff = max((abs(a - b) for a, b in zip(cur_sum.feature_vars, ref_sum.feature_vars)), default=0.0)
            o_diff = abs(cur_sum.odometer_var - ref_sum.odometer_var)
            passed = order_ok and max(s_diff, w_diff, m_diff, v_diff) <= tolerance and o_diff <= max(tolerance, 1e-10)
            diffs.append(RankingAuditDiff("full_batch", mode, order_ok, s_diff, w_diff, m_diff, v_diff, o_diff, passed))
        return FiveModeParityReport(
            weights.rule_gen, tolerance, modes, tuple(diffs),
            all(d.passed for d in diffs), tuple((c.grip_id, c.liner_lot) for c in ref_ranked[:5]),
        )

    def audit_pre_post_ranking(
        self, records: Sequence[Mapping[str, Any] | GripCandidateRecord], window: InspectionWindow,
        initial_weights: LinerModelWeights | None = None, microbatch_size: int = 8,
    ) -> PrePostRankingAudit:
        weights = initial_weights or default_liner_weights()
        ingest = self.assembler.ingest_payloads(records, window=window, batch_size=microbatch_size, default_rule_gen=weights.rule_gen)
        all_slots = [slot for sl in ingest.slices for slot in sl.slots]
        trust_map = self.sentinel.evaluate_slots(all_slots).trust_weight_map()
        scaled_all = self.scaler.transform_slots(all_slots, weights.rule_gen).samples
        engine = LinerRankEngine(weights)
        pre = engine.rank_candidates(scaled_all, trust_map)
        for sl in ingest.slices:
            engine.accumulate_microbatch(self.scaler.transform_slots(sl.slots, weights.rule_gen).samples, trust_map)
        step = engine.commit_logical_step()
        post = engine.rank_candidates(scaled_all, trust_map)
        pre_map = {(c.grip_id, c.liner_lot, c.station_id): (c.rank, c.priority_score) for c in pre}
        max_shift = max((abs(c.priority_score - pre_map[(c.grip_id, c.liner_lot, c.station_id)][1]) for c in post), default=0.0)
        swaps = sum(1 for c in post if c.rank != pre_map[(c.grip_id, c.liner_lot, c.station_id)][0])
        return PrePostRankingAudit(
            weights.rule_gen, len(post),
            tuple(f"{c.grip_id}:{c.liner_lot}" for c in pre[:5]),
            tuple(f"{c.grip_id}:{c.liner_lot}" for c in post[:5]),
            max_shift, swaps, step.clipped,
        )

    def run_linear_benchmark(self, grips_count: int = 600, batch_size: int = 16, seed: int = 1419) -> ReplayBenchmarkReport:
        base_ts, weights = 1765300000, default_liner_weights()
        window = InspectionWindow(start_ts=base_ts, end_ts=base_ts + 3600)
        small_n = max(40, grips_count // 4)
        small_recs = generate_synthetic_ropeway_records(small_n, weights.rule_gen, base_ts, seed=seed)
        small_ingest = self.assembler.ingest_payloads(small_recs, window=window, batch_size=batch_size, default_rule_gen=weights.rule_gen)
        small_trust = self.sentinel.evaluate_slots([s for sl in small_ingest.slices for s in sl.slots]).trust_weight_map()

        def _exec_slices(ingest_rep, trust_m) -> tuple[float, list[float]]:
            t0, lats, eng, reds, sc_all = time.perf_counter(), [], LinerRankEngine(weights), [], []
            for sl in ingest_rep.slices:
                st = time.perf_counter()
                sc = self.scaler.transform_slots(sl.slots, weights.rule_gen)
                reds.append(self.reducer.reduce_shard(f"B-{sl.slice_index}", sc.samples, trust_m))
                eng.accumulate_microbatch(sc.samples, trust_m)
                sc_all.extend(sc.samples)
                lats.append((time.perf_counter() - st) * 1000.0)
            self.reducer.merge_shard_reductions(reds)
            eng.commit_logical_step()
            eng.rank_candidates(sc_all, trust_m)
            return max(0.01, (time.perf_counter() - t0) * 1000.0), lats

        small_ms, _ = _exec_slices(small_ingest, small_trust)
        full_recs = generate_synthetic_ropeway_records(grips_count, weights.rule_gen, base_ts, seed=seed, include_padding=True)
        ingest = self.assembler.ingest_payloads(full_recs, window=window, batch_size=batch_size, default_rule_gen=weights.rule_gen)
        trust_map = self.sentinel.evaluate_slots([s for sl in ingest.slices for s in sl.slots]).trust_weight_map()
        elapsed_ms, latencies = _exec_slices(ingest, trust_map)

        tracemalloc.start()
        _exec_slices(ingest, trust_map)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies.sort()
        parity = self.verify_five_mode_parity(
            generate_synthetic_ropeway_records(24, weights.rule_gen, base_ts, seed=seed, include_padding=True),
            window, weights, microbatch_size=4,
        )
        return ReplayBenchmarkReport(
            grips_count, batch_size, round(elapsed_ms, 3), round((grips_count / elapsed_ms) * 1000.0, 1),
            round(_percentile(latencies, 0.50), 4), round(_percentile(latencies, 0.95), 4),
            round(peak_bytes / 1024.0, 2), round((elapsed_ms / small_ms) / max(grips_count / small_n, 1.0), 3),
            parity.all_passed,
        )
