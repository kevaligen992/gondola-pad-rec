from __future__ import annotations

from dataclasses import dataclass

from gondola_pad_rec.liner_scorer.contracts import LinerModelWeights


class RevisionConflictError(RuntimeError):
    """Raised on optimistic lock mismatch when committing a weight checkpoint."""


class ShardRetractionError(ValueError):
    """Raised when retracting a nonexistent or already-retracted station shard."""


@dataclass(frozen=True)
class RuleGenerationRecord:
    """Persisted safety rule generation entry in the SQLite WAL ledger."""

    rule_gen: str
    feature_dim: int
    is_active: bool
    created_at: int


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Versioned model weight checkpoint stored atomically in SQLite WAL."""

    revision: int
    rule_gen: str
    weights: tuple[float, ...]
    bias: float
    l2_lambda: float
    learning_rate: float
    max_grad_norm: float
    step_count: int
    batch_id: str
    created_at: int

    def to_model_weights(self) -> LinerModelWeights:
        return LinerModelWeights(
            rule_gen=self.rule_gen,
            weights=self.weights,
            bias=self.bias,
            l2_lambda=self.l2_lambda,
            learning_rate=self.learning_rate,
            max_grad_norm=self.max_grad_norm,
            step_count=self.step_count,
        )


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotent commit receipt for one micro-batch ranking and update transaction."""

    batch_id: str
    idempotency_key: str
    rule_gen: str
    revision: int
    canonical_digest: str
    active_count: int
    idempotent_replay: bool
    payload_json: str
    created_at: int


@dataclass(frozen=True)
class ShardCommitRecord:
    """Audit link from one station shard submission to its pre/post checkpoint revisions."""

    shard_id: str
    batch_id: str
    station_id: str
    rule_gen: str
    prior_revision: int
    after_revision: int
    retracted: bool
    retract_reason: str | None = None
