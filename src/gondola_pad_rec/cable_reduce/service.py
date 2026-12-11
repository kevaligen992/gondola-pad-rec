from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from gondola_pad_rec.friction_scale.contracts import ScaledGripSample
from gondola_pad_rec.slope_sentinel.contracts import SentinelAuditReport

from .contracts import (
    AnchorMomentState,
    CompensatedSum,
    ReducedBatchSummary,
    ReductionMismatchError,
    StationShardReduction,
)


def compensated_add(acc: CompensatedSum, delta: float) -> CompensatedSum:
    """Error-free two-component floating addition retaining low-order rounding residual."""
    total = acc.primary + delta
    err = ((acc.primary - total) + delta) if abs(acc.primary) >= abs(delta) else ((delta - total) + acc.primary)
    return CompensatedSum(primary=total, residual=acc.residual + err)


def merge_compensated(left: CompensatedSum, right: CompensatedSum) -> CompensatedSum:
    """Merge two compensated sums using exact multi-term summation."""
    combined = math.fsum((left.primary, right.primary, left.residual, right.residual))
    residual = math.fsum((left.primary, right.primary, left.residual, right.residual, -combined))
    return CompensatedSum(primary=combined, residual=residual)


def exact_weighted_sum(pairs: Iterable[tuple[float, float]]) -> float:
    """Compute exact weighted sum over (value, weight) pairs via math.fsum."""
    return math.fsum(val * weight for val, weight in pairs if weight > 0.0)


def reduce_anchor_moments(values_and_weights: Sequence[tuple[float, float]]) -> AnchorMomentState:
    """Compute order-invariant shifted first/second moments resilient to 1e9+delta cancellation."""
    positive = [(v, w) for v, w in values_and_weights if w > 0.0 and math.isfinite(v)]
    if not positive:
        return AnchorMomentState()
    anchor, max_val = min(v for v, _ in positive), max(v for v, _ in positive)
    weight_sum = math.fsum(w for _, w in positive)
    if weight_sum <= 0.0:
        return AnchorMomentState()
    shifted = [(v - anchor, w) for v, w in positive]
    mean_shift = math.fsum(u * w for u, w in shifted) / weight_sum
    m2 = math.fsum(((u - mean_shift) * (u - mean_shift)) * w for u, w in shifted)
    return AnchorMomentState(anchor, weight_sum, mean_shift, max(0.0, m2), anchor, max_val)


def merge_anchor_moments(left: AnchorMomentState, right: AnchorMomentState) -> AnchorMomentState:
    """Associatively combine two anchor-shifted moment states without large-offset cancellation."""
    if left.weight_sum <= 0.0:
        return right
    if right.weight_sum <= 0.0:
        return left
    total_w = math.fsum((left.weight_sum, right.weight_sum))
    new_anchor = min(left.anchor, right.anchor)
    shift_l = math.fsum((left.anchor - new_anchor, left.mean_shift))
    shift_r = math.fsum((right.anchor - new_anchor, right.mean_shift))
    delta_mean = math.fsum((shift_r, -shift_l))
    new_mean_shift = math.fsum((shift_l * left.weight_sum, shift_r * right.weight_sum)) / total_w
    cross = (delta_mean * delta_mean) * ((left.weight_sum * right.weight_sum) / total_w)
    new_m2 = math.fsum((left.m2_centered, right.m2_centered, cross))
    return AnchorMomentState(
        new_anchor, total_w, new_mean_shift, max(0.0, new_m2),
        min(left.min_val, right.min_val), max(left.max_val, right.max_val),
    )


def _canonical_digest(
    rule_gen: str,
    keys: Sequence[tuple[str, str, str, int, int]],
    total_weight: float,
    feature_means: Sequence[float],
) -> str:
    h = hashlib.sha256()
    h.update(rule_gen.encode("utf-8"))
    for k in sorted(keys):
        h.update(f"|{k[0]}:{k[1]}:{k[2]}:{k[3]}".encode("utf-8"))
    h.update(f"|w={total_weight:.12g}".encode("utf-8"))
    for val in feature_means:
        h.update(f"|{val:.10f}".encode("utf-8"))
    return h.hexdigest()[:20]


class CableShardReducer:
    """Deterministic multi-station shard reducer guaranteeing 5-state numerical parity."""

    def __init__(self, feature_dim: int = 8) -> None:
        self.feature_dim = feature_dim

    def reduce_shard(
        self,
        shard_id: str,
        samples: Sequence[ScaledGripSample],
        trust_weights: Mapping[tuple[str, str, str, int, int], float] | SentinelAuditReport | None = None,
    ) -> StationShardReduction:
        lookup = trust_weights.trust_weight_map() if isinstance(trust_weights, SentinelAuditReport) else (trust_weights or {})
        ordered = sorted(samples, key=lambda item: item.canonical_key)
        rule_gen = ordered[0].rule_gen if ordered else "EMPTY"
        if any(item.rule_gen != rule_gen for item in ordered):
            raise ReductionMismatchError(f"Shard {shard_id!r} mixes rule generations under {rule_gen!r}")

        buckets: list[list[tuple[float, float]]] = [[] for _ in range(self.feature_dim)]
        odo_pairs: list[tuple[float, float]] = []
        margin_acc = CompensatedSum()
        active_keys: list[tuple[str, str, str, int, int]] = []
        weights: list[float] = []
        active_count = masked_count = 0

        for sample in ordered:
            trust_w = float(lookup.get(sample.canonical_key, 1.0)) if sample.slot_active else 0.0
            if not sample.slot_active or trust_w <= 0.0:
                masked_count += 1
                continue
            active_count += 1
            active_keys.append(sample.canonical_key)
            weights.append(trust_w)
            odo_pairs.append((sample.offset_odometer_m, trust_w))
            margin_acc = compensated_add(margin_acc, sample.target_grip_margin * trust_w)
            for idx in range(self.feature_dim):
                if sample.valid_mask[idx]:
                    buckets[idx].append((sample.scaled_features[idx], trust_w))

        moments = tuple(reduce_anchor_moments(b) for b in buckets)
        return StationShardReduction(
            shard_id, rule_gen, active_count, masked_count, math.fsum(weights),
            tuple(m.mean() for m in moments), tuple(m.variance() for m in moments),
            moments, reduce_anchor_moments(odo_pairs), margin_acc, tuple(active_keys),
        )

    def merge_shard_reductions(self, reductions: Sequence[StationShardReduction]) -> ReducedBatchSummary:
        non_empty = [r for r in reductions if r.rule_gen != "EMPTY"]
        if not non_empty:
            zeros = (0.0,) * self.feature_dim
            return ReducedBatchSummary(
                "EMPTY", len(reductions), 0, sum(r.masked_count for r in reductions), 0.0,
                zeros, zeros, 0.0, 0.0, 0.0, _canonical_digest("EMPTY", (), 0.0, zeros),
            )
        rule_gen = non_empty[0].rule_gen
        if any(item.rule_gen != rule_gen for item in non_empty):
            raise ReductionMismatchError(f"Cannot merge shards across rule generations under {rule_gen!r}")

        ordered = sorted(non_empty, key=lambda r: (r.canonical_keys[0] if r.canonical_keys else (), r.shard_id))
        merged_m = [AnchorMomentState() for _ in range(self.feature_dim)]
        merged_odo, merged_margin = AnchorMomentState(), CompensatedSum()
        all_keys: list[tuple[str, str, str, int, int]] = []
        weights: list[float] = []
        active_total = 0
        masked_total = sum(r.masked_count for r in reductions if r.rule_gen == "EMPTY")

        for shard in ordered:
            active_total += shard.active_count
            masked_total += shard.masked_count
            weights.append(shard.total_weight)
            all_keys.extend(shard.canonical_keys)
            merged_odo = merge_anchor_moments(merged_odo, shard.odometer_moment)
            merged_margin = merge_compensated(merged_margin, shard.target_margin_sum)
            for idx in range(self.feature_dim):
                merged_m[idx] = merge_anchor_moments(merged_m[idx], shard.feature_moments[idx])

        total_w = math.fsum(weights)
        means = tuple(m.mean() for m in merged_m)
        variances = tuple(m.variance() for m in merged_m)
        margin_mean = (merged_margin.value() / total_w) if total_w > 0.0 else 0.0
        return ReducedBatchSummary(
            rule_gen, len(reductions), active_total, masked_total, total_w,
            means, variances, merged_odo.mean(), merged_odo.variance(),
            margin_mean, _canonical_digest(rule_gen, all_keys, total_w, means),
        )

    def reduce_samples(
        self,
        samples: Sequence[ScaledGripSample],
        trust_weights: Mapping[tuple[str, str, str, int, int], float] | SentinelAuditReport | None = None,
        shard_id: str = "FULL",
    ) -> ReducedBatchSummary:
        return self.merge_shard_reductions([self.reduce_shard(shard_id, samples, trust_weights=trust_weights)])
