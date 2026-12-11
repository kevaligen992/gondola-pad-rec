from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from gondola_pad_rec.grip_manifest.contracts import FEATURE_NAMES
from gondola_pad_rec.liner_scorer.contracts import LinerModelWeights

from .contracts import (
    BatchReceipt, CheckpointSnapshot, RevisionConflictError,
    RuleGenerationRecord, ShardCommitRecord, ShardRetractionError,
)

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS rule_generations (rule_gen TEXT PRIMARY KEY, feature_dim INTEGER NOT NULL, is_active INTEGER NOT NULL DEFAULT 0, created_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS weight_checkpoints (rule_gen TEXT NOT NULL, revision INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, l2_lambda REAL NOT NULL, learning_rate REAL NOT NULL, max_grad_norm REAL NOT NULL, step_count INTEGER NOT NULL, batch_id TEXT NOT NULL, created_at INTEGER NOT NULL, PRIMARY KEY (rule_gen, revision), FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen))",
    "CREATE TABLE IF NOT EXISTS batch_receipts (idempotency_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL UNIQUE, rule_gen TEXT NOT NULL, revision INTEGER NOT NULL, canonical_digest TEXT NOT NULL, active_count INTEGER NOT NULL, payload_json TEXT NOT NULL, created_at INTEGER NOT NULL, FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen))",
    "CREATE TABLE IF NOT EXISTS shard_commits (shard_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL, station_id TEXT NOT NULL, rule_gen TEXT NOT NULL, prior_revision INTEGER NOT NULL, after_revision INTEGER NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, retract_reason TEXT, FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen))",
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

    def register_rule_generation(self, initial_weights: LinerModelWeights, activate: bool = True, created_at: int | None = None) -> CheckpointSnapshot:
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

    def commit_batch_checkpoint(
        self, batch_id: str, idempotency_key: str, expected_revision: int, next_weights: LinerModelWeights,
        canonical_digest: str, active_count: int, station_ids: Sequence[str], result_payload: Mapping[str, Any], created_at: int | None = None,
    ) -> tuple[BatchReceipt, CheckpointSnapshot]:
        now = int(time.time()) if created_at is None else int(created_at)
        payload_text = json.dumps(dict(result_payload), ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cached = self._conn.execute("SELECT * FROM batch_receipts WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
                if cached is not None:
                    ckpt_row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND revision = ?", (cached["rule_gen"], cached["revision"])).fetchone()
                    self._conn.execute("COMMIT")
                    return BatchReceipt(str(cached["batch_id"]), str(cached["idempotency_key"]), str(cached["rule_gen"]), int(cached["revision"]), str(cached["canonical_digest"]), int(cached["active_count"]), True, str(cached["payload_json"]), int(cached["created_at"])), self._to_ckpt(ckpt_row)

                latest = self._conn.execute("SELECT revision FROM weight_checkpoints WHERE rule_gen = ? ORDER BY revision DESC LIMIT 1", (next_weights.rule_gen,)).fetchone()
                if latest is None:
                    raise KeyError(f"Unregistered rule_gen={next_weights.rule_gen!r}")
                cur_rev = int(latest["revision"])
                if cur_rev != expected_revision:
                    raise RevisionConflictError(f"Optimistic lock conflict for {next_weights.rule_gen}: expected {expected_revision}, got {cur_rev}")
                new_rev = cur_rev + 1
                self._insert_ckpt(next_weights, new_rev, batch_id, now)
                self._conn.execute("INSERT INTO batch_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (idempotency_key, batch_id, next_weights.rule_gen, new_rev, canonical_digest, active_count, payload_text, now))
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

    def ledger_overview(self) -> dict[str, Any]:
        with self._lock:
            rules = self.list_rule_generations()
            active_gen = next((r.rule_gen for r in rules if r.is_active), None)
            latest = self.get_latest_checkpoint(active_gen) if active_gen else None
            receipts = self._conn.execute("SELECT batch_id, idempotency_key, rule_gen, revision, canonical_digest, active_count FROM batch_receipts ORDER BY created_at DESC LIMIT 20").fetchall()
            shards = self._conn.execute("SELECT shard_id, batch_id, station_id, rule_gen, prior_revision, after_revision, retracted, retract_reason FROM shard_commits ORDER BY after_revision DESC, shard_id ASC LIMIT 40").fetchall()
            return {
                "journal_mode": self.journal_mode(), "feature_dim": len(FEATURE_NAMES), "active_rule_gen": active_gen,
                "rules": [{"rule_gen": r.rule_gen, "feature_dim": r.feature_dim, "is_active": r.is_active} for r in rules],
                "latest_checkpoint": {"rule_gen": latest.rule_gen, "revision": latest.revision, "step_count": latest.step_count, "batch_id": latest.batch_id, "bias": latest.bias, "weights": list(latest.weights)} if latest else None,
                "recent_batches": [dict(r) for r in receipts],
                "recent_shards": [{**dict(r), "retracted": bool(r["retracted"])} for r in shards],
            }
