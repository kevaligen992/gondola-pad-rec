from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RankingAuditDiff:
    """Pairwise numerical and ordering comparison between two execution modes."""

    mode_a: str
    mode_b: str
    order_exact_match: bool
    max_score_abs_diff: float
    max_weight_abs_diff: float
    max_mean_abs_diff: float
    max_var_abs_diff: float
    max_odometer_var_diff: float
    passed: bool


@dataclass(frozen=True)
class FiveModeParityReport:
    """Full 5-state equivalence verification report across single/micro/full/shuffled/sharded."""

    rule_gen: str
    tolerance: float
    modes_checked: tuple[str, ...]
    pairwise_diffs: tuple[RankingAuditDiff, ...]
    all_passed: bool
    canonical_order_top5: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PrePostRankingAudit:
    """Comparison of candidate liner rankings before and after a logical gradient commit."""

    rule_gen: str
    candidate_count: int
    pre_top5: tuple[str, ...]
    post_top5: tuple[str, ...]
    max_score_shift: float
    rank_swaps: int
    grad_clipped: bool


@dataclass(frozen=True)
class ReplayBenchmarkReport:
    """Throughput, latency percentile, and tracemalloc memory footprint benchmark result."""

    grips_count: int
    batch_size: int
    elapsed_ms: float
    throughput_grips_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_kb: float
    linear_scaling_ratio: float
    parity_passed: bool
