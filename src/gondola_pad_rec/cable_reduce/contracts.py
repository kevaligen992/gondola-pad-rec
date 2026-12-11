from __future__ import annotations

import math
from dataclasses import dataclass


class ReductionMismatchError(ValueError):
    """Raised when attempting to merge reductions from incompatible rule generations."""


@dataclass(frozen=True)
class CompensatedSum:
    """Two-component floating accumulator preserving low-order rounding residual."""

    primary: float = 0.0
    residual: float = 0.0

    def value(self) -> float:
        return math.fsum((self.primary, self.residual))


@dataclass(frozen=True)
class AnchorMomentState:
    """Anchor-shifted first and second central moment summary resilient to large offsets."""

    anchor: float = 0.0
    weight_sum: float = 0.0
    mean_shift: float = 0.0
    m2_centered: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0

    def mean(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return math.fsum((self.anchor, self.mean_shift))

    def variance(self) -> float:
        if self.weight_sum <= 0.0:
            return 0.0
        return max(0.0, self.m2_centered / self.weight_sum)


@dataclass(frozen=True)
class StationShardReduction:
    """Deterministic numerical reduction summary for one ropeway station shard or micro-batch."""

    shard_id: str
    rule_gen: str
    active_count: int
    masked_count: int
    total_weight: float
    feature_means: tuple[float, ...]
    feature_vars: tuple[float, ...]
    feature_moments: tuple[AnchorMomentState, ...]
    odometer_moment: AnchorMomentState
    target_margin_sum: CompensatedSum
    canonical_keys: tuple[tuple[str, str, str, int, int], ...]


@dataclass(frozen=True)
class ReducedBatchSummary:
    """Merged cross-station reduction aligned across single, micro-batch, batch, shuffle, and shards."""

    rule_gen: str
    shard_count: int
    active_count: int
    masked_count: int
    total_weight: float
    feature_means: tuple[float, ...]
    feature_vars: tuple[float, ...]
    odometer_mean: float
    odometer_var: float
    weighted_margin_mean: float
    canonical_digest: str
