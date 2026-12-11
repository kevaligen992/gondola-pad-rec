from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from gondola_pad_rec.friction_scale.contracts import RopewayScaleProfile
from gondola_pad_rec.grip_manifest.contracts import FEATURE_NAMES
from gondola_pad_rec.liner_scorer.contracts import LinerModelWeights

from .contracts import (
    BatchReceipt, CheckpointSnapshot, IdempotencyConflictError,
    ReplayBatch, RetractionRequestError, RetractionRequestRecord,
    RevisionConflictError, RuleGenerationRecord, ShardCommitRecord,
    ShardRetractionError,
)

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS rule_generations (rule_gen TEXT PRIMARY KEY, feature_dim INTEGER NOT NULL, is_active INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS weight_checkpoints (rule_gen TEXT NOT NULL, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, l2_lambda REAL NOT NULL, learning_rate REAL NOT NULL, max_grad_norm REAL NOT NULL, step_count INTEGER NOT NULL, batch_id TEXT NOT NULL, created_at INTEGER NOT NULL, PRIMARY KEY (rule_gen, revision), FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen))",
    "CREATE TABLE IF NOT EXISTS batch_receipts (idempotency_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL UNIQUE, rule_gen TEXT NOT NULL, revision INTEGER NOT NULL, canonical_digest TEXT NOT NULL, active_count INTEGER NOT NULL, payload_json TEXT NOT NULL, created_at INTEGER NOT NULL, FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen))",
    "CREATE TABLE IF NOT EXISTS shard_commits (shard_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, station_id TEXT NOT NULL, rule_gen TEXT NOT NULL, prior_revision INTEGER NOT NULL, after_revision INTEGER NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, retract_reason TEXT, FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen))",
    # Full replayable request envelopes + content fingerprints for idempotency and rebuild.
    "CREATE TABLE IF NOT EXISTS batch_request_payloads (idempotency_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, rule_gen TEXT NOT NULL, request_fingerprint TEXT NOT NULL, request_json TEXT NOT NULL, created_at INTEGER NOT NULL)",
    # Two-phase withdrawal review: pending requests keep serving the current board until confirmed.
    "CREATE TABLE IF NOT EXISTS retraction_requests (request_id TEXT PRIMARY KEY, shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, station_id TEXT NOT NULL, rule_gen TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'pending', created_at INTEGER NOT NULL, decided_at INTEGER, decision_note TEXT)",
    "CREATE INDEX IF NOT EXISTS idx_retraction_requests_status ON retraction_requests(status, created_at)",
    # Persisted scaling profiles so a process restart can replay custom rule generations.
    "CREATE TABLE IF NOT EXISTS rule_scale_profiles (rule_gen TEXT PRIMARY KEY, feature_names_json TEXT NOT NULL, means_json TEXT NOT NULL, stds_json TEXT NOT NULL, sentinels_json TEXT NOT NULL, dynamic_floor REAL NOT NULL, extreme_threshold REAL NOT NULL, created_at INTEGER NOT NULL)",
)
_INS_CKPT = "INSERT INTO weight_checkpoints (rule_gen, revision, weights_json, bias, l2_lambda, learning_rate, max_grad_norm, step_count, batch_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"


class LiftCheckpointLedger:
    """SQLite WAL ledger enforcing idempotency, optimistic locking, and shard retraction."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path, self._lock = str(db_path), threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in ("PRAGMA foreign_keys = ON", "PRAGMA journal_mode = WAL", "PRAGMA synchronous = NORMAL"):
                self._conn.execute(pragma)
            for stmt in _SCHEMA:
                self._conn.execute(stmt)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def _to_ckpt(self, r: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            int(r["revision"]), str(r["rule_gen"]), tuple(float(v) for v in json.loads(r["weights_json"])),
            float(r["bias"]), float(r["l2_lambda"]), float(r["learning_rate"]),
            float(r["max_grad_norm"]), int(r["step_count"]), str(r["batch_id"]), int(r["created_at"]),
        )

    def _insert_ckpt(self, w: LinerModelWeights, rev: int, batch_id: str, now: int) -> None:
        self._conn.execute(_INS_CKPT, (w.rule_gen, rev, json.dumps(list(w.weights)), w.bias, w.l2_lambda, w.learning_rate, w.max_grad_norm, w.step_count, batch_id, now))

    @staticmethod
    def _receipt_from_row(r: sqlite3.Row, replay: bool = True) -> BatchReceipt:
        return BatchReceipt(
            str(r["batch_id"]), str(r["idempotency_key"]), str(r["rule_gen"]), int(r["revision"]),
            str(r["canonical_digest"]), int(r["active_count"]), replay,
            str(r["payload_json"]), int(r["created_at"]),
        )

    @staticmethod
    def _shard_from_row(r: sqlite3.Row, reason: str | None = None) -> ShardCommitRecord:
        return ShardCommitRecord(
            str(r["shard_id"]), str(r["batch_id"]), str(r["station_id"]), str(r["rule_gen"]),
            int(r["prior_revision"]), int(r["after_revision"]), int(r["retracted"]) != 0,
            str(r["retract_reason"]) if r["retract_reason"] is not None else reason,
        )

    @staticmethod
    def _request_from_row(r: sqlite3.Row) -> RetractionRequestRecord:
        return RetractionRequestRecord(
            str(r["request_id"]), str(r["shard_id"]), str(r["batch_id"]), str(r["station_id"]),
            str(r["rule_gen"]), str(r["reason"]), str(r["status"]), int(r["created_at"]),
            int(r["decided_at"]) if r["decided_at"] is not None else None,
            str(r["decision_note"]) if r["decision_note"] is not None else None,
        )

    def upsert_rule_scale_profile(self, profile: RopewayScaleProfile, created_at: int | None = None) -> None:
        """Persist the versioned scaling profile so replays survive process restarts."""
        now = int(time.time()) if created_at is None else int(created_at)
        with self._lock:
            self._conn.execute(
                "INSERT INTO rule_scale_profiles (rule_gen, feature_names_json, means_json, stds_json, sentinels_json, dynamic_floor, extreme_threshold, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(rule_gen) DO UPDATE SET feature_names_json=excluded.feature_names_json, means_json=excluded.means_json, stds_json=excluded.stds_json, "
                "sentinels_json=excluded.sentinels_json, dynamic_floor=excluded.dynamic_floor, extreme_threshold=excluded.extreme_threshold, created_at=excluded.created_at",
                (
                    profile.rule_gen, json.dumps(tuple(profile.feature_names)), json.dumps(tuple(profile.means)),
                    json.dumps(tuple(profile.stds)), json.dumps(sorted(profile.sentinels)),
                    float(profile.dynamic_floor), float(profile.extreme_threshold), now,
                ),
            )

    def list_rule_scale_profiles(self) -> tuple[RopewayScaleProfile, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM rule_scale_profiles ORDER BY rule_gen ASC").fetchall()
        profiles: list[RopewayScaleProfile] = []
        for r in rows:
            profiles.append(RopewayScaleProfile(
                rule_gen=str(r["rule_gen"]),
                feature_names=tuple(json.loads(r["feature_names_json"])),
                means=tuple(float(v) for v in json.loads(r["means_json"])),
                stds=tuple(float(v) for v in json.loads(r["stds_json"])),
                sentinels=frozenset(float(v) for v in json.loads(r["sentinels_json"])),
                dynamic_floor=float(r["dynamic_floor"]),
                extreme_threshold=float(r["extreme_threshold"]),
            ))
        return tuple(profiles)

    def register_rule_generation(
        self, initial_weights: LinerModelWeights, activate: bool = True, created_at: int | None = None,
        scale_profile: RopewayScaleProfile | None = None,
    ) -> CheckpointSnapshot:
        now = int(time.time()) if created_at is None else int(created_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if activate:
                    self._conn.execute("UPDATE rule_generations SET is_active = 0")
                exists = self._conn.execute("SELECT 1 FROM rule_generations WHERE rule_gen = ?", (initial_weights.rule_gen,)).fetchone()
                if exists is None:
                    self._conn.execute("INSERT INTO rule_generations VALUES (?, ?, ?, ?)", (initial_weights.rule_gen, len(initial_weights.weights), int(activate), now))
                    self._insert_ckpt(initial_weights, 0, "INIT", now)
                elif activate:
                    self._conn.execute("UPDATE rule_generations SET is_active = 1 WHERE rule_gen = ?", (initial_weights.rule_gen,))
                if scale_profile is not None:
                    self._conn.execute(
                        "INSERT INTO rule_scale_profiles (rule_gen, feature_names_json, means_json, stds_json, sentinels_json, dynamic_floor, extreme_threshold, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(rule_gen) DO UPDATE SET means_json=excluded.means_json, stds_json=excluded.stds_json, created_at=excluded.created_at",
                        (
                            scale_profile.rule_gen, json.dumps(tuple(scale_profile.feature_names)),
                            json.dumps(tuple(scale_profile.means)), json.dumps(tuple(scale_profile.stds)),
                            json.dumps(sorted(scale_profile.sentinels)), float(scale_profile.dynamic_floor),
                            float(scale_profile.extreme_threshold), now,
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_latest_checkpoint(initial_weights.rule_gen)

    def get_active_rule_gen(self) -> str:
        with self._lock:
            row = self._conn.execute("SELECT rule_gen FROM rule_generations WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1").fetchone()
            if row is None:
                raise KeyError("No active rule generation registered in ledger")
            return str(row["rule_gen"])

    def list_rule_generations(self) -> tuple[RuleGenerationRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT rule_gen, feature_dim, is_active, created_at FROM rule_generations ORDER BY created_at ASC, rule_gen ASC").fetchall()
            return tuple(RuleGenerationRecord(str(r["rule_gen"]), int(r["feature_dim"]), bool(r["is_active"]), int(r["created_at"])) for r in rows)

    def get_latest_checkpoint(self, rule_gen: str | None = None) -> CheckpointSnapshot:
        with self._lock:
            target = rule_gen or self.get_active_rule_gen()
            row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_gen = ? ORDER BY revision DESC LIMIT 1", (target,)).fetchone()
            if row is None:
                raise KeyError(f"No checkpoint found for rule_gen={target!r}")
            return self._to_ckpt(row)

    def get_checkpoint(self, rule_gen: str, revision: int) -> CheckpointSnapshot:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND revision = ?",
                (rule_gen, int(revision)),
            ).fetchone()
        if row is None:
            raise KeyError(f"No checkpoint revision {revision} found for rule_gen={rule_gen!r}")
        return self._to_ckpt(row)

    def _stored_fingerprint(self, idempotency_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT request_fingerprint FROM batch_request_payloads WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        return str(row["request_fingerprint"]) if row is not None else None

    def _assert_same_request(self, idempotency_key: str, fingerprint: str | None) -> None:
        """Reject a reused number whose payload fingerprint differs (same number, new data)."""
        if fingerprint is None:
            return
        stored = self._stored_fingerprint(idempotency_key)
        if stored is not None and stored != fingerprint:
            raise IdempotencyConflictError(
                f"Idempotency key {idempotency_key!r} was already committed with different request data; "
                "identical retries are replayed, but a changed payload under the same number is rejected"
            )

    def lookup_idempotent_replay(
        self, idempotency_key: str, batch_id: str, fingerprint: str | None = None,
    ) -> tuple[BatchReceipt, CheckpointSnapshot] | None:
        """Return the original receipt/checkpoint for an exact retry, or raise on same-number/data-mismatch."""
        with self._lock:
            cached = self._conn.execute("SELECT * FROM batch_receipts WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if cached is not None:
                self._assert_same_request(idempotency_key, fingerprint)
                ckpt_row = self._conn.execute(
                    "SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND revision = ?",
                    (cached["rule_gen"], cached["revision"]),
                ).fetchone()
                return self._receipt_from_row(cached), self._to_ckpt(ckpt_row)
            same_batch = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ? ORDER BY created_at ASC LIMIT 1", (batch_id,)).fetchone()
            if same_batch is not None:
                self._assert_same_request(str(same_batch["idempotency_key"]), fingerprint)
                ckpt_row = self._conn.execute(
                    "SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND revision = ?",
                    (same_batch["rule_gen"], same_batch["revision"]),
                ).fetchone()
                return self._receipt_from_row(same_batch), self._to_ckpt(ckpt_row)
            return None

    def commit_batch_checkpoint(
        self, batch_id: str, idempotency_key: str, expected_revision: int, next_weights: LinerModelWeights,
        canonical_digest: str, active_count: int, station_ids: Sequence[str], result_payload: Mapping[str, Any], created_at: int | None = None,
        request_fingerprint: str | None = None, request_json: str | None = None,
    ) -> tuple[BatchReceipt, CheckpointSnapshot]:
        now = int(time.time()) if created_at is None else int(created_at)
        payload_text = json.dumps(dict(result_payload), ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cached = self._conn.execute("SELECT * FROM batch_receipts WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
                if cached is not None:
                    self._assert_same_request(idempotency_key, request_fingerprint)
                    ckpt_row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND revision = ?", (cached["rule_gen"], cached["revision"])).fetchone()
                    self._conn.execute("COMMIT")
                    return self._receipt_from_row(cached), self._to_ckpt(ckpt_row)

                same_batch = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ? ORDER BY created_at ASC LIMIT 1", (batch_id,)).fetchone()
                if same_batch is not None:
                    self._assert_same_request(str(same_batch["idempotency_key"]), request_fingerprint)
                    ckpt_row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND revision = ?", (same_batch["rule_gen"], same_batch["revision"])).fetchone()
                    self._conn.execute("COMMIT")
                    return self._receipt_from_row(same_batch), self._to_ckpt(ckpt_row)

                latest = self._conn.execute("SELECT revision FROM weight_checkpoints WHERE rule_gen = ? ORDER BY revision DESC LIMIT 1", (next_weights.rule_gen,)).fetchone()
                if latest is None:
                    raise KeyError(f"Unregistered rule_gen={next_weights.rule_gen!r}")
                cur_rev = int(latest["revision"])
                if cur_rev != expected_revision:
                    raise RevisionConflictError(f"Optimistic lock conflict for {next_weights.rule_gen}: expected {expected_revision}, got {cur_rev}")
                new_rev = cur_rev + 1
                self._insert_ckpt(next_weights, new_rev, batch_id, now)
                self._conn.execute("INSERT INTO batch_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (idempotency_key, batch_id, next_weights.rule_gen, new_rev, canonical_digest, active_count, payload_text, now))
                if request_json is not None:
                    fingerprint = request_fingerprint or canonical_digest
                    self._conn.execute(
                        "INSERT INTO batch_request_payloads (idempotency_key, batch_id, rule_gen, request_fingerprint, request_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (idempotency_key, batch_id, next_weights.rule_gen, fingerprint, request_json, now),
                    )
                for sid in sorted(set(station_ids)):
                    self._conn.execute("INSERT INTO shard_commits VALUES (?, ?, ?, ?, ?, ?, 0, NULL)", (f"{sid}#{batch_id}", batch_id, sid, next_weights.rule_gen, cur_rev, new_rev))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            ckpt = self.get_latest_checkpoint(next_weights.rule_gen)
            return BatchReceipt(batch_id, idempotency_key, next_weights.rule_gen, ckpt.revision, canonical_digest, active_count, False, payload_text, now), ckpt

    def retract_shard(self, shard_id: str, reason: str = "late_station_recheck", created_at: int | None = None) -> tuple[ShardCommitRecord, CheckpointSnapshot]:
        """Atomically retract a late or faulty station shard and restore its prior weights."""
        now = int(time.time()) if created_at is None else int(created_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                shard = self._conn.execute("SELECT * FROM shard_commits WHERE shard_id = ?", (shard_id,)).fetchone()
                if shard is None:
                    raise ShardRetractionError(f"Unknown shard_id: {shard_id!r}")
                if int(shard["retracted"]) != 0:
                    raise ShardRetractionError(f"Shard already retracted: {shard_id!r}")
                rule_gen, prior_rev = str(shard["rule_gen"]), int(shard["prior_revision"])
                prior = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND revision = ?", (rule_gen, prior_rev)).fetchone()
                if prior is None:
                    raise ShardRetractionError(f"Missing prior revision {prior_rev} for {rule_gen}")
                rollback_rev = int(self._conn.execute("SELECT MAX(revision) FROM weight_checkpoints WHERE rule_gen = ?", (rule_gen,)).fetchone()[0]) + 1
                self._conn.execute("UPDATE shard_commits SET retracted = 1, retract_reason = ? WHERE shard_id = ?", (reason, shard_id))
                self._conn.execute(_INS_CKPT, (rule_gen, rollback_rev, prior["weights_json"], prior["bias"], prior["l2_lambda"], prior["learning_rate"], prior["max_grad_norm"], prior["step_count"], f"RETRACT:{shard_id}", now))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return ShardCommitRecord(str(shard["shard_id"]), str(shard["batch_id"]), str(shard["station_id"]), rule_gen, prior_rev, int(shard["after_revision"]), True, reason), self.get_latest_checkpoint(rule_gen)

    # ------------------------------------------------------------------
    # Tombstone-driven rebuild model (retraction == exclude + full replay)
    # ------------------------------------------------------------------

    def get_shard_commit(self, shard_id: str) -> ShardCommitRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM shard_commits WHERE shard_id = ?", (shard_id,)).fetchone()
        if row is None:
            raise ShardRetractionError(f"Unknown shard_id: {shard_id!r}")
        return self._shard_from_row(row)

    def retracted_pairs(self, rule_gen: str) -> frozenset[tuple[str, str]]:
        """Return the durable tombstone set as (batch_id, station_id) pairs for a rule generation."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT batch_id, station_id FROM shard_commits WHERE rule_gen = ? AND retracted = 1",
                (rule_gen,),
            ).fetchall()
        return frozenset((str(r["batch_id"]), str(r["station_id"])) for r in rows)

    def load_replay_batches(self, rule_gen: str) -> tuple[ReplayBatch, ...]:
        """Load persisted request envelopes in commit (revision) order for deterministic rebuild."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT r.revision AS revision, r.batch_id AS batch_id, r.idempotency_key AS idempotency_key, "
                "r.rule_gen AS rule_gen, p.request_json AS request_json "
                "FROM batch_receipts r JOIN batch_request_payloads p ON p.idempotency_key = r.idempotency_key "
                "WHERE r.rule_gen = ? ORDER BY r.revision ASC, r.created_at ASC",
                (rule_gen,),
            ).fetchall()
        batches: list[ReplayBatch] = []
        for row in rows:
            envelope = json.loads(str(row["request_json"]))
            batches.append(ReplayBatch(
                int(row["revision"]), str(row["batch_id"]), str(row["idempotency_key"]), str(row["rule_gen"]),
                bool(envelope.get("apply_update", True)), dict(envelope),
            ))
        return tuple(batches)

    def append_rebuilt_checkpoint(
        self, rule_gen: str, rebuilt_weights: LinerModelWeights, batch_id: str, created_at: int | None = None,
    ) -> CheckpointSnapshot:
        """Append a rebuilt weight snapshot as the next monotonic revision (recovery repair / publication)."""
        now = int(time.time()) if created_at is None else int(created_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                latest = self._conn.execute("SELECT MAX(revision) FROM weight_checkpoints WHERE rule_gen = ?", (rule_gen,)).fetchone()[0]
                new_rev = int(latest or 0) + 1
                self._insert_ckpt(rebuilt_weights, new_rev, batch_id, now)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_latest_checkpoint(rule_gen)

    def publish_retraction(
        self, shard_id: str, reason: str, rebuilt_weights: LinerModelWeights,
        request_id: str | None = None, created_at: int | None = None, decision_note: str | None = None,
    ) -> tuple[ShardCommitRecord, CheckpointSnapshot, RetractionRequestRecord | None]:
        """Atomically record the tombstone and publish the replay-rebuilt checkpoint.

        The new board becomes effective exactly when this transaction commits: readers of the
        latest checkpoint see either the old revision or the rebuilt revision, never a half state.
        A pending review request for the shard (or the explicitly supplied request_id) is confirmed
        in the same transaction.
        """
        now = int(time.time()) if created_at is None else int(created_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            request_rec: RetractionRequestRecord | None = None
            try:
                shard = self._conn.execute("SELECT * FROM shard_commits WHERE shard_id = ?", (shard_id,)).fetchone()
                if shard is None:
                    raise ShardRetractionError(f"Unknown shard_id: {shard_id!r}")
                if int(shard["retracted"]) != 0:
                    raise ShardRetractionError(f"Shard already retracted: {shard_id!r}")
                rule_gen = str(shard["rule_gen"])

                req_row = None
                if request_id is not None:
                    req_row = self._conn.execute("SELECT * FROM retraction_requests WHERE request_id = ?", (request_id,)).fetchone()
                    if req_row is None:
                        raise RetractionRequestError(f"Unknown retraction request_id: {request_id!r}")
                    if str(req_row["shard_id"]) != shard_id:
                        raise RetractionRequestError(
                            f"Retraction request {request_id!r} targets {req_row['shard_id']!r}, not {shard_id!r}"
                        )
                    if str(req_row["status"]) != "pending":
                        raise RetractionRequestError(
                            f"Retraction request {request_id!r} already {req_row['status']!r}"
                        )
                else:
                    req_row = self._conn.execute(
                        "SELECT * FROM retraction_requests WHERE shard_id = ? AND status = 'pending' ORDER BY created_at ASC LIMIT 1",
                        (shard_id,),
                    ).fetchone()

                max_rev = int(self._conn.execute(
                    "SELECT MAX(revision) FROM weight_checkpoints WHERE rule_gen = ?", (rule_gen,)
                ).fetchone()[0] or 0)
                new_rev = max_rev + 1
                self._conn.execute(
                    "UPDATE shard_commits SET retracted = 1, retract_reason = ? WHERE shard_id = ?",
                    (reason, shard_id),
                )
                self._insert_ckpt(rebuilt_weights, new_rev, f"RETRACT:{shard_id}", now)
                if req_row is not None:
                    self._conn.execute(
                        "UPDATE retraction_requests SET status = 'confirmed', decided_at = ?, decision_note = ? WHERE request_id = ?",
                        (now, decision_note or reason, str(req_row["request_id"])),
                    )
                    req_row = self._conn.execute(
                        "SELECT * FROM retraction_requests WHERE request_id = ?", (str(req_row["request_id"]),)
                    ).fetchone()
                    request_rec = self._request_from_row(req_row)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            shard_rec = self.get_shard_commit(shard_id)
            return shard_rec, self.get_latest_checkpoint(rule_gen), request_rec

    # ------------------------------------------------------------------
    # Two-phase review workflow (request -> confirm / cancel)
    # ------------------------------------------------------------------

    def create_retraction_request(
        self, shard_id: str, reason: str = "late_station_recheck", request_id: str | None = None,
        created_at: int | None = None,
    ) -> RetractionRequestRecord:
        """Open a review request without changing weights or the effective board."""
        now = int(time.time()) if created_at is None else int(created_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                shard = self._conn.execute("SELECT * FROM shard_commits WHERE shard_id = ?", (shard_id,)).fetchone()
                if shard is None:
                    raise ShardRetractionError(f"Unknown shard_id: {shard_id!r}")
                if int(shard["retracted"]) != 0:
                    raise ShardRetractionError(f"Shard already retracted: {shard_id!r}")
                pending = self._conn.execute(
                    "SELECT * FROM retraction_requests WHERE shard_id = ? AND status = 'pending' ORDER BY created_at ASC LIMIT 1",
                    (shard_id,),
                ).fetchone()
                if pending is not None:
                    self._conn.execute("COMMIT")
                    return self._request_from_row(pending)
                rid = request_id or f"RR-{uuid.uuid4().hex[:12]}"
                self._conn.execute(
                    "INSERT INTO retraction_requests (request_id, shard_id, batch_id, station_id, rule_gen, reason, status, created_at, decided_at, decision_note) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, NULL, NULL)",
                    (rid, shard_id, str(shard["batch_id"]), str(shard["station_id"]), str(shard["rule_gen"]), reason, now),
                )
                row = self._conn.execute("SELECT * FROM retraction_requests WHERE request_id = ?", (rid,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self._request_from_row(row)

    def get_retraction_request(self, request_id: str) -> RetractionRequestRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM retraction_requests WHERE request_id = ?", (request_id,)).fetchone()
        if row is None:
            raise RetractionRequestError(f"Unknown retraction request_id: {request_id!r}")
        return self._request_from_row(row)

    def list_retraction_requests(self, status: str | None = None) -> tuple[RetractionRequestRecord, ...]:
        with self._lock:
            if status is None:
                rows = self._conn.execute("SELECT * FROM retraction_requests ORDER BY created_at DESC, request_id ASC LIMIT 100").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM retraction_requests WHERE status = ? ORDER BY created_at DESC, request_id ASC LIMIT 100", (status,)
                ).fetchall()
        return tuple(self._request_from_row(r) for r in rows)

    def cancel_retraction_request(
        self, request_id: str, note: str | None = None, created_at: int | None = None,
    ) -> RetractionRequestRecord:
        """Reject a pending review; the shard remains committed and the board is untouched."""
        now = int(time.time()) if created_at is None else int(created_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM retraction_requests WHERE request_id = ?", (request_id,)).fetchone()
                if row is None:
                    raise RetractionRequestError(f"Unknown retraction request_id: {request_id!r}")
                if str(row["status"]) != "pending":
                    raise RetractionRequestError(
                        f"Retraction request {request_id!r} already {row['status']!r}; only pending requests can be cancelled"
                    )
                self._conn.execute(
                    "UPDATE retraction_requests SET status = 'cancelled', decided_at = ?, decision_note = ? WHERE request_id = ?",
                    (now, note or "review_rejected", request_id),
                )
                row = self._conn.execute("SELECT * FROM retraction_requests WHERE request_id = ?", (request_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self._request_from_row(row)

    def ledger_overview(self) -> dict[str, Any]:
        with self._lock:
            rules = self.list_rule_generations()
            active_gen = next((r.rule_gen for r in rules if r.is_active), None)
            latest = self.get_latest_checkpoint(active_gen) if active_gen else None
            receipts = self._conn.execute("SELECT batch_id, idempotency_key, rule_gen, revision, canonical_digest, active_count FROM batch_receipts ORDER BY created_at DESC LIMIT 20").fetchall()
            shards = self._conn.execute("SELECT shard_id, batch_id, station_id, rule_gen, prior_revision, after_revision, retracted, retract_reason FROM shard_commits ORDER BY after_revision DESC, shard_id ASC LIMIT 40").fetchall()
            requests = self._conn.execute("SELECT request_id, shard_id, batch_id, station_id, rule_gen, reason, status, created_at, decided_at, decision_note FROM retraction_requests ORDER BY created_at DESC LIMIT 50").fetchall()
            return {
                "journal_mode": self.journal_mode(), "feature_dim": len(FEATURE_NAMES), "active_rule_gen": active_gen,
                "rules": [{"rule_gen": r.rule_gen, "feature_dim": r.feature_dim, "is_active": r.is_active} for r in rules],
                "latest_checkpoint": {"rule_gen": latest.rule_gen, "revision": latest.revision, "step_count": latest.step_count, "batch_id": latest.batch_id, "bias": latest.bias, "weights": list(latest.weights)} if latest else None,
                "recent_batches": [dict(r) for r in receipts],
                "recent_shards": [{**dict(r), "retracted": bool(r["retracted"])} for r in shards],
                "retraction_requests": [dict(r) for r in requests],
            }
