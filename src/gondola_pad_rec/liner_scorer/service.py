from __future__ import annotations

import math
from typing import Mapping, Sequence

from gondola_pad_rec.cable_reduce.contracts import CompensatedSum
from gondola_pad_rec.cable_reduce.service import compensated_add
from gondola_pad_rec.friction_scale.contracts import ScaledGripSample

from .contracts import (
    GradientAccumulatorSnapshot,
    LinerModelWeights,
    RankedLinerCandidate,
    RuleGenerationLockedError,
    ScoringStepResult,
)


def default_liner_weights(rule_gen: str = "RG-2026.04") -> LinerModelWeights:
    """Return baseline rule-locked friction matching weights for the 8 grip features."""
    return LinerModelWeights(
        rule_gen=rule_gen,
        weights=(0.34, -0.28, 0.22, 0.45, -0.18, -0.24, 0.16, 0.31),
        bias=0.12, l2_lambda=0.015, learning_rate=0.04, max_grad_norm=1.5, step_count=0,
    )


def stable_sigmoid(logit: float) -> float:
    """Overflow-safe logistic probability mapping for arbitrarily large positive/negative logits."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(logit, 700.0)))
    z = math.exp(max(logit, -700.0))
    return z / (1.0 + z)


def stabilized_softmax(logits: Sequence[float]) -> tuple[float, ...]:
    """Max-shifted exponential normalization resilient to extreme positive/negative logits."""
    if not logits:
        return ()
    max_logit = max(logits)
    exps = [math.exp(max(val - max_logit, -700.0)) for val in logits]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return tuple(1.0 / len(logits) for _ in logits)
    return tuple(val / denom for val in exps)


class LinerRankEngine:
    """Rule-generation-locked ranking engine with exact micro-batch gradient accumulation."""

    def __init__(self, initial_weights: LinerModelWeights | None = None) -> None:
        self._weights: LinerModelWeights = initial_weights or default_liner_weights()
        self.clear_accumulator()

    @property
    def weights(self) -> LinerModelWeights:
        return self._weights

    @property
    def rule_gen(self) -> str:
        return self._weights.rule_gen

    def clear_accumulator(self) -> None:
        """Zero out all accumulated micro-batch gradients and counters."""
        self._grad_acc = [CompensatedSum() for _ in range(self._weights.dim)]
        self._bias_acc = CompensatedSum()
        self._weight_acc = CompensatedSum()
        self._sample_count = 0
        self._microbatch_count = 0

    def accumulator_snapshot(self) -> GradientAccumulatorSnapshot:
        return GradientAccumulatorSnapshot(
            self._weights.rule_gen, tuple(self._grad_acc), self._bias_acc,
            self._weight_acc, self._sample_count, self._microbatch_count,
        )

    def switch_rule_generation(self, next_weights: LinerModelWeights) -> bool:
        """Switch to a new rule generation and forcibly purge any stale accumulated gradients."""
        had_pending = self._sample_count > 0 or self._microbatch_count > 0
        changed = next_weights.rule_gen != self._weights.rule_gen
        self._weights = next_weights
        self.clear_accumulator()
        return had_pending or changed

    def _compute_logit(self, sample: ScaledGripSample) -> float:
        terms = [
            self._weights.weights[i] * sample.scaled_features[i]
            for i in range(self._weights.dim) if sample.valid_mask[i]
        ]
        terms.append(self._weights.bias)
        return math.fsum(terms)

    def accumulate_microbatch(
        self,
        samples: Sequence[ScaledGripSample],
        trust_weights: Mapping[tuple[str, str, str, int, int], float] | None = None,
    ) -> GradientAccumulatorSnapshot:
        """Accumulate unnormalized compensated gradients without mutating model weights."""
        lookup = trust_weights or {}
        contributed = 0
        for sample in sorted(samples, key=lambda item: item.canonical_key):
            if sample.rule_gen != self._weights.rule_gen:
                raise RuleGenerationLockedError(
                    f"Scorer locked to {self._weights.rule_gen!r}; rejected {sample.rule_gen!r}"
                )
            trust_w = float(lookup.get(sample.canonical_key, 1.0)) if sample.slot_active else 0.0
            if not sample.slot_active or trust_w <= 0.0:
                continue
            err = (stable_sigmoid(self._compute_logit(sample)) - sample.target_grip_margin) * trust_w
            for idx in range(self._weights.dim):
                if sample.valid_mask[idx]:
                    self._grad_acc[idx] = compensated_add(self._grad_acc[idx], err * sample.scaled_features[idx])
            self._bias_acc = compensated_add(self._bias_acc, err)
            self._weight_acc = compensated_add(self._weight_acc, trust_w)
            self._sample_count += 1
            contributed += 1
        if contributed > 0:
            self._microbatch_count += 1
        return self.accumulator_snapshot()

    def commit_logical_step(self) -> ScoringStepResult:
        """Normalize accumulated gradients by total active weight, clip globally, and step."""
        prev, total_w, mb_count = self._weights, self._weight_acc.value(), self._microbatch_count
        if total_w <= 0.0:
            self.clear_accumulator()
            return ScoringStepResult(prev.rule_gen, prev, prev, 0.0, 0.0, False, 0.0, mb_count)

        raw_grads = [(self._grad_acc[i].value() / total_w) + prev.l2_lambda * prev.weights[i] for i in range(prev.dim)]
        bias_grad = self._bias_acc.value() / total_w
        norm_before = math.sqrt(math.fsum(g * g for g in (raw_grads + [bias_grad])))
        clipped = norm_before > prev.max_grad_norm
        scale = (prev.max_grad_norm / norm_before) if clipped else 1.0
        eff_grads = [g * scale for g in raw_grads]
        eff_bias = bias_grad * scale
        norm_after = prev.max_grad_norm if clipped else norm_before

        updated_w = tuple(prev.weights[i] - prev.learning_rate * eff_grads[i] for i in range(prev.dim))
        next_weights = LinerModelWeights(
            prev.rule_gen, updated_w, prev.bias - prev.learning_rate * eff_bias,
            prev.l2_lambda, prev.learning_rate, prev.max_grad_norm, prev.step_count + 1,
        )
        self._weights = next_weights
        self.clear_accumulator()
        return ScoringStepResult(prev.rule_gen, prev, next_weights, norm_before, norm_after, clipped, total_w, mb_count)

    def rank_candidates(
        self,
        samples: Sequence[ScaledGripSample],
        trust_weights: Mapping[tuple[str, str, str, int, int], float] | None = None,
        score_precision: int = 12,
    ) -> tuple[RankedLinerCandidate, ...]:
        """Score active candidates with stabilized softmax and deterministic tie-breaking."""
        lookup = trust_weights or {}
        active: list[tuple[ScaledGripSample, float, float]] = []
        for sample in sorted(samples, key=lambda item: item.canonical_key):
            if sample.rule_gen != self._weights.rule_gen:
                raise RuleGenerationLockedError(f"Cannot rank {sample.rule_gen!r} under {self._weights.rule_gen!r}")
            trust_w = float(lookup.get(sample.canonical_key, 1.0)) if sample.slot_active else 0.0
            if sample.slot_active and trust_w > 0.0:
                active.append((sample, trust_w, self._compute_logit(sample)))
        if not active:
            return ()

        by_grip: dict[str, list[int]] = {}
        for idx, (sample, _, _) in enumerate(active):
            by_grip.setdefault(sample.grip_id, []).append(idx)
        shares = [0.0] * len(active)
        for indices in by_grip.values():
            for idx, prob in zip(indices, stabilized_softmax([active[i][2] for i in indices])):
                shares[idx] = prob

        prelim: list[tuple[tuple[float, str, str, str], RankedLinerCandidate]] = []
        for idx, (sample, trust_w, logit) in enumerate(active):
            prob = stable_sigmoid(logit)
            priority = prob * trust_w
            sort_key = (-round(priority, score_precision), sample.liner_lot, sample.grip_id, sample.station_id)
            cand = RankedLinerCandidate(
                0, sample.grip_id, sample.station_id, sample.liner_lot, sample.rule_gen,
                logit, prob, shares[idx], priority, trust_w,
            )
            prelim.append((sort_key, cand))
        prelim.sort(key=lambda pair: pair[0])
        return tuple(
            RankedLinerCandidate(
                pos, c.grip_id, c.station_id, c.liner_lot, c.rule_gen,
                c.raw_logit, c.match_probability, c.group_softmax_share, c.priority_score, c.trust_weight,
            )
            for pos, (_, c) in enumerate(prelim, start=1)
        )
