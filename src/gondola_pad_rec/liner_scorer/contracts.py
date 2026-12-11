from __future__ import annotations

from dataclasses import dataclass

from gondola_pad_rec.cable_reduce.contracts import CompensatedSum


class RuleGenerationLockedError(ValueError):
    """Raised when samples or updates violate the scorer's locked rule generation."""


@dataclass(frozen=True)
class LinerModelWeights:
    """Immutable parameter snapshot for the rule-locked anti-slip liner ranking model."""

    rule_gen: str
    weights: tuple[float, ...]
    bias: float = 0.0
    l2_lambda: float = 0.015
    learning_rate: float = 0.04
    max_grad_norm: float = 1.5
    step_count: int = 0

    def __post_init__(self) -> None:
        if not self.rule_gen:
            raise RuleGenerationLockedError("rule_gen must be non-empty")
        if not self.weights:
            raise ValueError("weights vector must be non-empty")
        if self.l2_lambda < 0.0 or self.learning_rate <= 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("l2_lambda >= 0, learning_rate > 0, and max_grad_norm > 0 are required")

    @property
    def dim(self) -> int:
        return len(self.weights)


@dataclass(frozen=True)
class GradientAccumulatorSnapshot:
    """Read-only view of compensated micro-batch gradient buffers prior to step commit."""

    rule_gen: str
    grad_sums: tuple[CompensatedSum, ...]
    bias_grad_sum: CompensatedSum
    active_weight_sum: CompensatedSum
    sample_count: int
    microbatch_count: int


@dataclass(frozen=True)
class RankedLinerCandidate:
    """Deterministic ranking output for one active detachable grip / liner lot candidate."""

    rank: int
    grip_id: str
    station_id: str
    liner_lot: str
    rule_gen: str
    raw_logit: float
    match_probability: float
    group_softmax_share: float
    priority_score: float
    trust_weight: float


@dataclass(frozen=True)
class ScoringStepResult:
    """Result of committing accumulated micro-batch gradients at the logical batch boundary."""

    rule_gen: str
    prev_weights: LinerModelWeights
    next_weights: LinerModelWeights
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    clipped: bool
    total_active_weight: float
    microbatch_count: int
