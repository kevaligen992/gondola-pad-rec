from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cable_reduce.service import CableShardReducer
from .clamp_replay.service import ClampReplayVerifier
from .friction_scale.contracts import RopewayScaleProfile
from .friction_scale.service import FrictionScalerRegistry, load_default_scaler_registry
from .grip_manifest.contracts import FEATURE_NAMES, InspectionWindow
from .grip_manifest.service import GripManifestAssembler
from .lift_ledger.service import LiftCheckpointLedger
from .liner_scorer.contracts import LinerModelWeights
from .liner_scorer.service import LinerRankEngine, default_liner_weights
from .slope_sentinel.service import SlopeSentinelAuditor


@dataclass(frozen=True)
class BatchRankRequest:
    """Typed request envelope for micro-batch ranking, reduction, and checkpoint commit."""

    batch_id: str
    idempotency_key: str
    rule_gen: str
    expected_revision: int
    window_start_ts: int
    window_end_ts: int
    records: Sequence[Mapping[str, Any]]
    microbatch_size: int = 8
    apply_update: bool = True
    pad_to_width: bool = False


class RopewayLinerPipeline:
    """End-to-end coordinator connecting manifest, scaling, sentinel, reduction, scoring, and ledger."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        default_rule_gen: str = "RG-2026.04",
        scaler_registry: FrictionScalerRegistry | None = None,
    ) -> None:
        self.default_rule_gen = default_rule_gen
        self.assembler = GripManifestAssembler(default_rule_gen=default_rule_gen)
        self.scaler = scaler_registry or load_default_scaler_registry()
        self.sentinel = SlopeSentinelAuditor()
        self.reducer = CableShardReducer(feature_dim=len(FEATURE_NAMES))
        self.ledger = LiftCheckpointLedger(db_path=db_path)
        self.verifier = ClampReplayVerifier(scaler_registry=self.scaler, sentinel=self.sentinel)
        ckpt = self.ledger.register_rule_generation(default_liner_weights(default_rule_gen), activate=True)
        self.engine = LinerRankEngine(ckpt.to_model_weights())

    def close(self) -> None:
        self.ledger.close()

    def register_rule_generation(
        self,
        rule_gen: str,
        initial_weights: Sequence[float] | None = None,
        bias: float = 0.12,
        activate: bool = True,
        means: Sequence[float] | None = None,
        stds: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        dim = len(FEATURE_NAMES)
        weights_tuple = tuple(float(v) for v in initial_weights) if initial_weights is not None else default_liner_weights(rule_gen).weights
        if len(weights_tuple) != dim:
            raise ValueError(f"initial_weights must have length {dim}, got {len(weights_tuple)}")
        if not self.scaler.has_profile(rule_gen):
            base = self.scaler.get_profile(self.default_rule_gen)
            self.scaler.register_profile(
                RopewayScaleProfile(
                    rule_gen, FEATURE_NAMES,
                    tuple(float(v) for v in means) if means is not None else base.means,
                    tuple(float(v) for v in stds) if stds is not None else base.stds,
                )
            )
        ckpt = self.ledger.register_rule_generation(LinerModelWeights(rule_gen, weights_tuple, float(bias)), activate=activate)
        purged = self.engine.switch_rule_generation(ckpt.to_model_weights()) if activate else False
        return {
            "rule_gen": ckpt.rule_gen, "revision": ckpt.revision, "activated": activate,
            "accumulator_purged": purged, "weights": list(ckpt.weights), "bias": ckpt.bias,
        }

    def process_rank_batch(self, request: BatchRankRequest) -> dict[str, Any]:
        window = InspectionWindow(start_ts=request.window_start_ts, end_ts=request.window_end_ts)
        ingest = self.assembler.ingest_payloads(
            request.records, window=window, batch_size=request.microbatch_size,
            default_rule_gen=request.rule_gen, pad_to_width=request.pad_to_width,
        )
        all_slots = [slot for sl in ingest.slices for slot in sl.slots]
        sentinel_rep = self.sentinel.evaluate_slots(all_slots)
        trust_map = sentinel_rep.trust_weight_map()

        ckpt_before = self.ledger.get_latest_checkpoint(request.rule_gen)
        self.engine.switch_rule_generation(ckpt_before.to_model_weights())

        shard_reds, scaled_all = [], []
        sentinel_hits = extreme_hits = 0
        for sl in ingest.slices:
            sc = self.scaler.transform_slots(sl.slots, request.rule_gen)
            sentinel_hits += sc.sentinel_total
            extreme_hits += sc.extreme_scaled_count
            shard_reds.append(self.reducer.reduce_shard(f"SLICE-{sl.slice_index}", sc.samples, trust_map))
            if request.apply_update:
                self.engine.accumulate_microbatch(sc.samples, trust_map)
            scaled_all.extend(sc.samples)

        summary = self.reducer.merge_shard_reductions(shard_reds)
        if request.apply_update:
            step = self.engine.commit_logical_step()
            next_w = step.next_weights
            step_meta = {
                "applied": True, "grad_norm_before_clip": round(step.grad_norm_before_clip, 8),
                "grad_norm_after_clip": round(step.grad_norm_after_clip, 8),
                "clipped": step.clipped, "microbatch_count": step.microbatch_count,
            }
        else:
            next_w = ckpt_before.to_model_weights()
            step_meta = {"applied": False, "clipped": False, "microbatch_count": len(ingest.slices)}

        ranked = self.engine.rank_candidates(scaled_all, trust_map)
        active_stations = sorted(
            sid for sid, h in sentinel_rep.station_health.items() if h.active_count > 0 and h.shard_trust_weight > 0.0
        )
        result_body: dict[str, Any] = {
            "batch_id": request.batch_id,
            "rule_gen": request.rule_gen,
            "window": {"start_ts": window.start_ts, "end_ts": window.end_ts},
            "ingest": {
                "total_received": ingest.total_received, "window_dropped": ingest.window_dropped,
                "active_slots": ingest.active_slots, "masked_slots": ingest.masked_slots, "slice_count": len(ingest.slices),
            },
            "scaling": {"sentinel_hits": sentinel_hits, "extreme_compressed": extreme_hits},
            "sentinel": {
                "quarantined_stations": list(sentinel_rep.quarantined_stations),
                "long_tail_preserved_count": sentinel_rep.long_tail_preserved_count,
                "station_health": {
                    sid: {
                        "active_count": h.active_count, "quarantined_count": h.quarantined_count,
                        "damped_count": h.damped_count, "long_tail_count": h.long_tail_count,
                        "shard_trust_weight": h.shard_trust_weight, "shard_status": h.shard_status,
                    }
                    for sid, h in sentinel_rep.station_health.items()
                },
            },
            "reduction_summary": {
                "active_count": summary.active_count, "masked_count": summary.masked_count,
                "total_weight": round(summary.total_weight, 8),
                "feature_means": [round(v, 8) for v in summary.feature_means],
                "feature_vars": [round(v, 8) for v in summary.feature_vars],
                "odometer_mean": round(summary.odometer_mean, 6), "odometer_var": round(summary.odometer_var, 8),
                "weighted_margin_mean": round(summary.weighted_margin_mean, 8), "canonical_digest": summary.canonical_digest,
            },
            "step": step_meta,
            "ranked_liners": [
                {
                    "rank": c.rank, "grip_id": c.grip_id, "station_id": c.station_id, "liner_lot": c.liner_lot,
                    "rule_gen": c.rule_gen, "raw_logit": round(c.raw_logit, 8),
                    "match_probability": round(c.match_probability, 8),
                    "group_softmax_share": round(c.group_softmax_share, 8),
                    "priority_score": round(c.priority_score, 8), "trust_weight": c.trust_weight,
                }
                for c in ranked
            ],
        }
        receipt, ckpt_after = self.ledger.commit_batch_checkpoint(
            request.batch_id, request.idempotency_key, request.expected_revision, next_w,
            summary.canonical_digest, summary.active_count, active_stations, result_body,
        )
        ckpt_dict = {
            "rule_gen": ckpt_after.rule_gen, "revision": ckpt_after.revision, "step_count": ckpt_after.step_count,
            "batch_id": ckpt_after.batch_id, "weights": list(ckpt_after.weights), "bias": ckpt_after.bias,
        }
        if receipt.idempotent_replay:
            cached = json.loads(receipt.payload_json)
            cached["idempotent_replay"], cached["checkpoint"] = True, ckpt_dict
            return cached
        result_body["idempotent_replay"], result_body["checkpoint"] = False, ckpt_dict
        return result_body

    def retract_station_shard(self, shard_id: str, reason: str = "late_station_recheck") -> dict[str, Any]:
        shard_rec, restored = self.ledger.retract_shard(shard_id=shard_id, reason=reason)
        if restored.rule_gen == self.engine.rule_gen:
            self.engine.switch_rule_generation(restored.to_model_weights())
        return {
            "shard_id": shard_rec.shard_id, "batch_id": shard_rec.batch_id, "station_id": shard_rec.station_id,
            "retracted": shard_rec.retracted, "retract_reason": shard_rec.retract_reason,
            "restored_checkpoint": {
                "rule_gen": restored.rule_gen, "revision": restored.revision, "step_count": restored.step_count,
                "batch_id": restored.batch_id, "weights": list(restored.weights), "bias": restored.bias,
            },
        }
