from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cable_reduce.service import CableShardReducer
from .clamp_replay.service import ClampReplayVerifier
from .friction_scale.contracts import RopewayScaleProfile
from .friction_scale.service import FrictionScalerRegistry, load_default_scaler_registry
from .grip_manifest.contracts import FEATURE_NAMES, InspectionWindow
from .grip_manifest.service import GripManifestAssembler
from .lift_ledger.contracts import (
    BatchReceipt, CheckpointSnapshot, IdempotencyConflictError,
    RetractionRequestError, RetractionRequestRecord,
    RevisionConflictError, ShardRetractionError,
)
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


def _json_safe(value: Any) -> Any:
    """Convert pipeline-native values (dataclasses/tuples) into JSON-compatible structures."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_json_safe(v) for v in value]
    return value


def canonical_request_envelope(request: BatchRankRequest) -> tuple[str, str]:
    """Return (content fingerprint, persisted replay JSON) for a rank request.

    The fingerprint covers every business field that can change the computed weights or board:
    rule generation, inspection window, micro-batch width, update flag and the raw records.
    The identity numbers (``batch_id`` / ``idempotency_key``) and the optimistic-lock token
    ``expected_revision`` are intentionally excluded: the ledger uses the identity columns for
    dedup, while this fingerprint detects "same number, different data" even when a retry carries
    a different (but still batch-unique) idempotency key.
    """
    records = [_json_safe(record) for record in request.records]
    content: dict[str, Any] = {
        "rule_gen": request.rule_gen,
        "window_start_ts": request.window_start_ts,
        "window_end_ts": request.window_end_ts,
        "microbatch_size": request.microbatch_size,
        "apply_update": request.apply_update,
        "pad_to_width": request.pad_to_width,
        "records": records,
    }
    compact = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    fingerprint = hashlib.sha256(compact.encode("utf-8")).hexdigest()
    stored_envelope = {"batch_id": request.batch_id, "idempotency_key": request.idempotency_key, **content}
    stored = json.dumps(stored_envelope, ensure_ascii=False, sort_keys=True)
    return fingerprint, stored


@dataclass
class _BatchComputation:
    window: InspectionWindow
    ingest: Any
    sentinel_rep: Any
    trust_map: dict[tuple[Any, ...], float]
    summary: Any
    scaled_all: list[Any]
    step: Any
    sentinel_hits: int
    extreme_hits: int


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
        # Serializes engine mutation + ledger publication so the published board switches atomically.
        self._op_lock = threading.RLock()
        self._restore_scale_profiles()
        default_profile = self.scaler.get_profile(default_rule_gen) if self.scaler.has_profile(default_rule_gen) else None
        ckpt = self.ledger.register_rule_generation(
            default_liner_weights(default_rule_gen), activate=True, scale_profile=default_profile,
        )
        self.engine = LinerRankEngine(ckpt.to_model_weights())
        # Crash/restart and version-switch hardening: rebuild effective weights from persisted
        # batches + tombstone set so retracted shards can never re-enter the board after recovery.
        self._reconcile_all_generations()

    def close(self) -> None:
        self.ledger.close()

    def _restore_scale_profiles(self) -> None:
        for profile in self.ledger.list_rule_scale_profiles():
            if not self.scaler.has_profile(profile.rule_gen):
                self.scaler.register_profile(profile)

    @staticmethod
    def _checkpoint_dict(ckpt: CheckpointSnapshot) -> dict[str, Any]:
        return {
            "rule_gen": ckpt.rule_gen, "revision": ckpt.revision, "step_count": ckpt.step_count,
            "batch_id": ckpt.batch_id, "weights": list(ckpt.weights), "bias": ckpt.bias,
        }

    def _replay_response(self, receipt: BatchReceipt, ckpt: CheckpointSnapshot) -> dict[str, Any]:
        """Rebuild the original receipt body for an exact retry, without touching current weights."""
        cached = json.loads(receipt.payload_json) if receipt.payload_json else {}
        cached["idempotent_replay"] = True
        cached["checkpoint"] = self._checkpoint_dict(ckpt)
        return cached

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
        with self._op_lock:
            if not self.scaler.has_profile(rule_gen):
                base = self.scaler.get_profile(self.default_rule_gen)
                profile = RopewayScaleProfile(
                    rule_gen, FEATURE_NAMES,
                    tuple(float(v) for v in means) if means is not None else base.means,
                    tuple(float(v) for v in stds) if stds is not None else base.stds,
                )
                self.scaler.register_profile(profile)
            profile = self.scaler.get_profile(rule_gen)
            ckpt = self.ledger.register_rule_generation(
                LinerModelWeights(rule_gen, weights_tuple, float(bias)), activate=activate, scale_profile=profile,
            )
            purged = self.engine.switch_rule_generation(ckpt.to_model_weights()) if activate else False
            if activate:
                # Re-activating a historical generation must honor every durable retraction tombstone.
                ckpt, _rebuilt, _batches, repaired = self._reconcile_generation(rule_gen)
                if repaired:
                    purged = True
                self.engine.switch_rule_generation(ckpt.to_model_weights())
            return {
                "rule_gen": ckpt.rule_gen, "revision": ckpt.revision, "activated": activate,
                "accumulator_purged": purged, "weights": list(ckpt.weights), "bias": ckpt.bias,
            }

    def _compute_batch(self, request: BatchRankRequest, engine: LinerRankEngine) -> _BatchComputation:
        """Run the weight-affecting pipeline for one batch against the supplied engine.

        Shared by live submissions and deterministic retraction rebuilds so both paths execute the
        identical ingest -> sentinel -> scale -> accumulate -> logical-step sequence.
        """
        window = InspectionWindow(start_ts=request.window_start_ts, end_ts=request.window_end_ts)
        ingest = self.assembler.ingest_payloads(
            request.records, window=window, batch_size=request.microbatch_size,
            default_rule_gen=request.rule_gen, pad_to_width=request.pad_to_width,
        )
        all_slots = [slot for sl in ingest.slices for slot in sl.slots]
        sentinel_rep = self.sentinel.evaluate_slots(all_slots)
        trust_map = sentinel_rep.trust_weight_map()

        shard_reds, scaled_all = [], []
        sentinel_hits = extreme_hits = 0
        for sl in ingest.slices:
            sc = self.scaler.transform_slots(sl.slots, request.rule_gen)
            sentinel_hits += sc.sentinel_total
            extreme_hits += sc.extreme_scaled_count
            shard_reds.append(self.reducer.reduce_shard(f"SLICE-{sl.slice_index}", sc.samples, trust_map))
            if request.apply_update:
                engine.accumulate_microbatch(sc.samples, trust_map)
            scaled_all.extend(sc.samples)

        summary = self.reducer.merge_shard_reductions(shard_reds)
        step = engine.commit_logical_step() if request.apply_update else None
        return _BatchComputation(window, ingest, sentinel_rep, trust_map, summary, scaled_all, step, sentinel_hits, extreme_hits)

    def process_rank_batch(self, request: BatchRankRequest) -> dict[str, Any]:
        with self._op_lock:
            fingerprint, request_json = canonical_request_envelope(request)
            # Fast path for exact retries: return the original receipt without mutating the engine.
            replay = self.ledger.lookup_idempotent_replay(
                request.idempotency_key, request.batch_id, fingerprint,
            )
            if replay is not None:
                receipt, ckpt = replay
                return self._replay_response(receipt, ckpt)
            return self._process_rank_batch_locked(request, fingerprint, request_json)

    def _process_rank_batch_locked(
        self, request: BatchRankRequest, fingerprint: str, request_json: str,
    ) -> dict[str, Any]:
        ckpt_before = self.ledger.get_latest_checkpoint(request.rule_gen)
        self.engine.switch_rule_generation(ckpt_before.to_model_weights())
        # Make sure the scaling profile used by this request is durable for later replay.
        if self.scaler.has_profile(request.rule_gen):
            self.ledger.upsert_rule_scale_profile(self.scaler.get_profile(request.rule_gen))

        comp = self._compute_batch(request, self.engine)
        window, ingest = comp.window, comp.ingest
        sentinel_rep, trust_map, summary = comp.sentinel_rep, comp.trust_map, comp.summary
        ranked = self.engine.rank_candidates(comp.scaled_all, trust_map)
        active_stations = sorted(
            sid for sid, h in sentinel_rep.station_health.items() if h.active_count > 0 and h.shard_trust_weight > 0.0
        )
        if request.apply_update and comp.step is not None:
            step = comp.step
            step_meta = {
                "applied": True, "grad_norm_before_clip": round(step.grad_norm_before_clip, 8),
                "grad_norm_after_clip": round(step.grad_norm_after_clip, 8),
                "clipped": step.clipped, "microbatch_count": step.microbatch_count,
            }
            next_w = step.next_weights
        else:
            next_w = ckpt_before.to_model_weights()
            step_meta = {"applied": False, "clipped": False, "microbatch_count": len(ingest.slices)}

        result_body: dict[str, Any] = {
            "batch_id": request.batch_id,
            "rule_gen": request.rule_gen,
            "window": {"start_ts": window.start_ts, "end_ts": window.end_ts},
            "ingest": {
                "total_received": ingest.total_received, "window_dropped": ingest.window_dropped,
                "active_slots": ingest.active_slots, "masked_slots": ingest.masked_slots, "slice_count": len(ingest.slices),
            },
            "scaling": {"sentinel_hits": comp.sentinel_hits, "extreme_compressed": comp.extreme_hits},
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
            request_fingerprint=fingerprint, request_json=request_json,
        )
        if receipt.idempotent_replay:
            return self._replay_response(receipt, ckpt_after)
        result_body["idempotent_replay"] = False
        result_body["checkpoint"] = self._checkpoint_dict(ckpt_after)
        return result_body

    # ------------------------------------------------------------------
    # Tombstone-driven rebuild: weights == world where retracted shards never arrived
    # ------------------------------------------------------------------

    def _rebuild_weights(
        self, rule_gen: str, excluded_pairs: frozenset[tuple[str, str]] | set[tuple[str, str]],
    ) -> tuple[LinerModelWeights, int]:
        """Replay every persisted batch in commit order, dropping records of tombstoned shards.

        Starts from the rule generation's revision-0 baseline and runs the exact same model update
        path as live submissions. Returns the rebuilt weights and the number of replayed batches.
        """
        excluded = frozenset(excluded_pairs)
        init_ckpt = self.ledger.get_checkpoint(rule_gen, 0)
        replay_engine = LinerRankEngine(init_ckpt.to_model_weights())
        replayed = 0
        for batch in self.ledger.load_replay_batches(rule_gen):
            envelope = batch.request
            records = [
                record for record in envelope.get("records", [])
                if (batch.batch_id, str(_record_station(record))) not in excluded
            ]
            if not records:
                continue
            replay_req = BatchRankRequest(
                batch_id=batch.batch_id,
                idempotency_key=batch.idempotency_key,
                rule_gen=rule_gen,
                expected_revision=0,
                window_start_ts=int(envelope.get("window_start_ts", 0)),
                window_end_ts=int(envelope.get("window_end_ts", 4_102_444_800)),
                records=records,
                microbatch_size=int(envelope.get("microbatch_size", 8)),
                apply_update=bool(envelope.get("apply_update", True)) and batch.apply_update,
                pad_to_width=bool(envelope.get("pad_to_width", False)),
            )
            self._compute_batch(replay_req, replay_engine)
            replayed += 1
        return replay_engine.weights, replayed

    def _reconcile_generation(
        self, rule_gen: str,
    ) -> tuple[CheckpointSnapshot, LinerModelWeights, int, bool]:
        """Compare the published checkpoint against a tombstone-aware replay; repair on drift."""
        latest = self.ledger.get_latest_checkpoint(rule_gen)
        excluded = self.ledger.retracted_pairs(rule_gen)
        rebuilt, replayed = self._rebuild_weights(rule_gen, excluded)
        weight_drift = max(
            [abs(a - b) for a, b in zip(rebuilt.weights, latest.weights)]
            + [abs(rebuilt.bias - latest.bias)],
            default=0.0,
        )
        drifted = rebuilt.step_count != latest.step_count or weight_drift > 1e-12
        if drifted:
            ckpt = self.ledger.append_rebuilt_checkpoint(
                rule_gen, rebuilt, f"RECOVERY-REBUILD:{rule_gen}",
            )
            return ckpt, rebuilt, replayed, True
        return latest, rebuilt, replayed, False

    def _reconcile_all_generations(self) -> None:
        for record in self.ledger.list_rule_generations():
            self._reconcile_generation(record.rule_gen)
        active_gen = self.ledger.get_active_rule_gen()
        ckpt = self.ledger.get_latest_checkpoint(active_gen)
        self.engine.switch_rule_generation(ckpt.to_model_weights())

    def _retraction_payload(
        self,
        shard_rec: Any,
        restored: CheckpointSnapshot,
        replayed_batches: int,
        excluded_pairs: frozenset[tuple[str, str]],
        request_rec: RetractionRequestRecord | None,
    ) -> dict[str, Any]:
        excluded_shards = sorted(f"{station_id}#{batch_id}" for batch_id, station_id in excluded_pairs)
        return {
            "shard_id": shard_rec.shard_id,
            "batch_id": shard_rec.batch_id,
            "station_id": shard_rec.station_id,
            "retracted": True,
            "retract_reason": shard_rec.retract_reason,
            "review_request_id": request_rec.request_id if request_rec is not None else None,
            "review_status": request_rec.status if request_rec is not None else "confirmed_immediate",
            "effective": {
                "board": "published",
                "rule_gen": restored.rule_gen,
                "effective_revision": restored.revision,
                "effective_at": restored.created_at,
                "timing": "new_board_effective_at_retraction_commit",
                "mode": "atomic_tombstone_plus_full_rebuild",
            },
            "rebuild": {
                "replayed_batches": replayed_batches,
                "tombstone_count": len(excluded_pairs),
                "excluded_shards": excluded_shards,
                "equivalence": "weights_and_board_match_a_world_where_retracted_shards_never_arrived",
            },
            "restored_checkpoint": self._checkpoint_dict(restored),
        }

    def _apply_retraction_locked(
        self, shard_id: str, reason: str, request_id: str | None = None,
    ) -> dict[str, Any]:
        target = self.ledger.get_shard_commit(shard_id)
        if target.retracted:
            raise ShardRetractionError(f"Shard already retracted: {shard_id!r}")
        rule_gen = target.rule_gen
        excluded = set(self.ledger.retracted_pairs(rule_gen))
        excluded.add((target.batch_id, target.station_id))
        rebuilt_weights, replayed = self._rebuild_weights(rule_gen, frozenset(excluded))
        shard_rec, restored, request_rec = self.ledger.publish_retraction(
            shard_id, reason, rebuilt_weights, request_id=request_id,
        )
        if self.engine.rule_gen == rule_gen:
            self.engine.switch_rule_generation(restored.to_model_weights())
        return self._retraction_payload(
            shard_rec, restored, replayed, frozenset(excluded), request_rec,
        )

    def retract_station_shard(self, shard_id: str, reason: str = "late_station_recheck") -> dict[str, Any]:
        """Confirm a shard withdrawal immediately and publish the rebuilt board atomically."""
        with self._op_lock:
            return self._apply_retraction_locked(shard_id, reason)

    # ------------------------------------------------------------------
    # Two-phase review: request (board stays live) -> confirm (rebuild+publish) / cancel
    # ------------------------------------------------------------------

    def request_shard_retraction(self, shard_id: str, reason: str = "late_station_recheck") -> dict[str, Any]:
        """Open a review request; the currently effective board and weights remain in service."""
        with self._op_lock:
            record = self.ledger.create_retraction_request(shard_id=shard_id, reason=reason)
            ckpt = self.ledger.get_latest_checkpoint(record.rule_gen)
            return {
                "request_id": record.request_id,
                "shard_id": record.shard_id,
                "batch_id": record.batch_id,
                "station_id": record.station_id,
                "rule_gen": record.rule_gen,
                "reason": record.reason,
                "status": "pending_review",
                "created_at": record.created_at,
                "review": {"status": "pending", "decision": "awaiting_confirmation"},
                "board": {
                    "status": "serving_current_effective_board",
                    "rule_gen": ckpt.rule_gen,
                    "effective_revision": ckpt.revision,
                    "note": "During review the crew keeps querying the current board; weights are unchanged.",
                },
                "effective": {
                    "board": "unchanged",
                    "effective_revision": ckpt.revision,
                    "takes_effect": "atomically_when_retraction_is_confirmed",
                },
            }

    def confirm_shard_retraction(
        self, request_id: str | None = None, shard_id: str | None = None, reason: str | None = None,
    ) -> dict[str, Any]:
        """Confirm a pending review (or confirm a shard directly), rebuild and publish the new board."""
        with self._op_lock:
            resolved_request: RetractionRequestRecord | None = None
            if request_id is not None:
                resolved_request = self.ledger.get_retraction_request(request_id)
                if resolved_request.status != "pending":
                    raise RetractionRequestError(
                        f"Retraction request {request_id!r} already {resolved_request.status!r}"
                    )
                shard_id = resolved_request.shard_id
                reason = reason or resolved_request.reason
            elif shard_id is None:
                raise ValueError("confirm_shard_retraction requires request_id or shard_id")
            payload = self._apply_retraction_locked(shard_id, reason or "review_confirmed", request_id=request_id)
            # publish_retraction already flipped the review record to confirmed in the same transaction.
            return payload

    def cancel_shard_retraction(self, request_id: str, note: str | None = None) -> dict[str, Any]:
        """Reject a pending review; the disputed shard stays committed and the board stays effective."""
        with self._op_lock:
            record = self.ledger.cancel_retraction_request(request_id, note=note)
            ckpt = self.ledger.get_latest_checkpoint(record.rule_gen)
            return {
                "request_id": record.request_id,
                "shard_id": record.shard_id,
                "status": "cancelled",
                "decided_at": record.decided_at,
                "decision_note": record.decision_note,
                "board": {"status": "serving_current_effective_board", "effective_revision": ckpt.revision},
                "effective": {"board": "unchanged", "effective_revision": ckpt.revision},
            }

    def list_retraction_requests(self, status: str | None = None) -> list[dict[str, Any]]:
        return [dataclasses.asdict(record) for record in self.ledger.list_retraction_requests(status)]

    # ------------------------------------------------------------------
    # Read-only board query and effective publication status
    # ------------------------------------------------------------------

    def rank_current_board(self, request: BatchRankRequest) -> dict[str, Any]:
        """Rank candidates against the currently published weights without committing anything."""
        with self._op_lock:
            ckpt = self.ledger.get_latest_checkpoint(request.rule_gen)
            query_request = dataclasses.replace(request, apply_update=False)
            query_engine = LinerRankEngine(ckpt.to_model_weights())
            comp = self._compute_batch(query_request, query_engine)
            ranked = query_engine.rank_candidates(comp.scaled_all, comp.trust_map)
            return {
                "rule_gen": ckpt.rule_gen,
                "effective_revision": ckpt.revision,
                "idempotent_replay": False,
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

    def board_status(self, rule_gen: str | None = None) -> dict[str, Any]:
        gen = rule_gen or self.ledger.get_active_rule_gen()
        ckpt = self.ledger.get_latest_checkpoint(gen)
        excluded = sorted(f"{station_id}#{batch_id}" for batch_id, station_id in self.ledger.retracted_pairs(gen))
        pending = [r for r in self.ledger.list_retraction_requests("pending") if r.rule_gen == gen]
        return {
            "service": "gondola_pad_rec",
            "active_rule_gen": self.ledger.get_active_rule_gen(),
            "rule_gen": gen,
            "effective_revision": ckpt.revision,
            "published_at": ckpt.created_at,
            "step_count": ckpt.step_count,
            "weights": list(ckpt.weights),
            "bias": ckpt.bias,
            "excluded_shards": excluded,
            "pending_review_count": len(pending),
            "pending_requests": [dataclasses.asdict(r) for r in pending],
            "effective_timing": "Retraction rebuilds all retained history and publishes a new monotonic "
                                "checkpoint in one atomic transaction; the new board is effective at that commit.",
        }


def _record_station(record: Any) -> str:
    if isinstance(record, Mapping):
        return str(record.get("station_id", ""))
    return str(getattr(record, "station_id", ""))


# Re-exported for callers that want the conflict type from the pipeline facade.
__all__ = [
    "BatchRankRequest", "RopewayLinerPipeline",
    "IdempotencyConflictError", "RevisionConflictError", "ShardRetractionError",
]
