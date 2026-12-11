from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from gondola_pad_rec.grip_manifest.contracts import FEATURE_NAMES, MaskedGripSlot

from .contracts import (
    DEFAULT_SENTINELS,
    RopewayScaleProfile,
    RuleProfileMismatchError,
    ScaleBatchReport,
    ScaledGripSample,
)


def is_missing_sentinel(value: float | None, sentinels: frozenset[float]) -> bool:
    """Return True if value is None, non-finite, or equals a configured missing sentinel."""
    return value is None or (not math.isfinite(value)) or (value in sentinels)


def compress_extreme_scalar(value: float, threshold: float = 1e30, floor: float = 1e-12) -> tuple[float, bool]:
    """Map extreme-magnitude scalars (e.g. 1e120 or 1e-120) without overflow or collapse."""
    mag = abs(value)
    if mag == 0.0:
        return 0.0, False
    sign = 1.0 if value > 0.0 else -1.0
    if mag >= threshold:
        log_excess = math.log10(mag) - math.log10(threshold)
        return sign * (math.log10(threshold) + math.log1p(log_excess)), True
    if mag < floor:
        log_ratio = math.log10(floor) - math.log10(mag)
        return sign * (floor / (1.0 + log_ratio)), True
    return value, False


def _robust_dim_stats(values: Sequence[float], dynamic_floor: float, extreme_threshold: float) -> tuple[float, float]:
    """Compute overflow-free mean and population std using anchor-shifted pre-scaled fsum."""
    if not values:
        return 0.0, 0.0
    mapped = [compress_extreme_scalar(v, extreme_threshold, dynamic_floor)[0] for v in values]
    n, anchor = len(mapped), mapped[0]
    shifted = [v - anchor for v in mapped]
    mean_shift = math.fsum(shifted) / n
    centered = [u - mean_shift for u in shifted]
    max_abs = max((abs(c) for c in centered), default=0.0)
    if max_abs <= dynamic_floor:
        return anchor + mean_shift, 0.0
    var_val = (max_abs * max_abs) * (math.fsum((c / max_abs) ** 2 for c in centered) / n)
    return anchor + mean_shift, math.sqrt(max(0.0, var_val))


class FrictionScalerRegistry:
    """Manages rule-generation-locked scaling profiles and executes safe feature normalization."""

    def __init__(self, profiles: Iterable[RopewayScaleProfile] = ()) -> None:
        self._profiles: dict[str, RopewayScaleProfile] = {p.rule_gen: p for p in profiles}

    def register_profile(self, profile: RopewayScaleProfile) -> None:
        self._profiles[profile.rule_gen] = profile

    def has_profile(self, rule_gen: str) -> bool:
        return rule_gen in self._profiles

    def get_profile(self, rule_gen: str) -> RopewayScaleProfile:
        if rule_gen not in self._profiles:
            raise RuleProfileMismatchError(f"Unknown scaling profile for rule_gen={rule_gen!r}")
        return self._profiles[rule_gen]

    def list_rule_gens(self) -> tuple[str, ...]:
        return tuple(sorted(self._profiles))

    def fit_profile_from_slots(
        self,
        rule_gen: str,
        slots: Sequence[MaskedGripSlot],
        sentinels: frozenset[float] = DEFAULT_SENTINELS,
        dynamic_floor: float = 1e-12,
        extreme_threshold: float = 1e30,
    ) -> RopewayScaleProfile:
        """Fit a versioned scaling profile using only active, non-sentinel slot values."""
        dim = len(FEATURE_NAMES)
        buckets: list[list[float]] = [[] for _ in range(dim)]
        for slot in slots:
            if not slot.slot_active:
                continue
            if slot.record.rule_gen != rule_gen:
                raise RuleProfileMismatchError(f"Slot rule_gen {slot.record.rule_gen!r} != {rule_gen!r}")
            for idx, val in enumerate(slot.record.features):
                if not is_missing_sentinel(val, sentinels):
                    buckets[idx].append(float(val))
        stats = [_robust_dim_stats(buckets[i], dynamic_floor, extreme_threshold) for i in range(dim)]
        profile = RopewayScaleProfile(
            rule_gen=rule_gen,
            feature_names=FEATURE_NAMES,
            means=tuple(s[0] for s in stats),
            stds=tuple(s[1] for s in stats),
            sentinels=sentinels,
            dynamic_floor=dynamic_floor,
            extreme_threshold=extreme_threshold,
        )
        self.register_profile(profile)
        return profile

    def transform_slot(self, slot: MaskedGripSlot, profile: RopewayScaleProfile) -> ScaledGripSample:
        rec = slot.record
        if rec.rule_gen != profile.rule_gen:
            raise RuleProfileMismatchError(f"Cross-generation leakage blocked: {rec.rule_gen!r} vs {profile.rule_gen!r}")
        dim = len(profile.feature_names)
        if not slot.slot_active:
            return ScaledGripSample(
                rec.grip_id, rec.station_id, rec.liner_lot, rec.rule_gen, rec.observed_ts,
                slot.canonical_key, False, (0.0,) * dim, (False,) * dim,
                rec.features, rec.target_grip_margin, rec.offset_odometer_m, 0, 0,
            )
        scaled, valid_mask, sentinel_hits, extreme_hits = [], [], 0, 0
        for idx, raw_val in enumerate(rec.features):
            if is_missing_sentinel(raw_val, profile.sentinels):
                scaled.append(0.0)
                valid_mask.append(False)
                sentinel_hits += 1
                continue
            safe_val, was_ext = compress_extreme_scalar(float(raw_val), profile.extreme_threshold, profile.dynamic_floor)
            extreme_hits += int(was_ext)
            std = profile.stds[idx]
            z_val = 0.0 if std <= profile.dynamic_floor else (safe_val - profile.means[idx]) / std
            scaled.append(z_val if math.isfinite(z_val) else 0.0)
            valid_mask.append(True)
        return ScaledGripSample(
            rec.grip_id, rec.station_id, rec.liner_lot, rec.rule_gen, rec.observed_ts,
            slot.canonical_key, True, tuple(scaled), tuple(valid_mask),
            rec.features, rec.target_grip_margin, rec.offset_odometer_m, sentinel_hits, extreme_hits,
        )

    def transform_slots(self, slots: Sequence[MaskedGripSlot], rule_gen: str) -> ScaleBatchReport:
        profile = self.get_profile(rule_gen)
        transformed = tuple(self.transform_slot(slot, profile) for slot in slots)
        return ScaleBatchReport(
            rule_gen=rule_gen,
            samples=transformed,
            sentinel_total=sum(item.sentinel_hits for item in transformed),
            zero_var_dims=profile.zero_variance_indices(),
            extreme_scaled_count=sum(item.extreme_compressed for item in transformed),
        )


def load_default_scaler_registry(config_path: Path | None = None) -> FrictionScalerRegistry:
    """Load versioned scaling profiles from config/ropeway_spec.json with safe built-in defaults."""
    resolved = config_path or (Path(__file__).resolve().parents[3] / "config" / "ropeway_spec.json")
    registry = FrictionScalerRegistry()
    if resolved.is_file():
        data = json.loads(resolved.read_text(encoding="utf-8"))
        sentinels = frozenset(float(x) for x in data.get("missing_sentinels", DEFAULT_SENTINELS))
        order = tuple(data.get("feature_order", FEATURE_NAMES))
        for gen, cfg in (data.get("scale_profiles") or {}).items():
            registry.register_profile(
                RopewayScaleProfile(
                    gen, order, tuple(float(v) for v in cfg["means"]), tuple(float(v) for v in cfg["stds"]),
                    sentinels, float(cfg.get("dynamic_floor", 1e-12)), float(cfg.get("extreme_threshold", 1e30)),
                )
            )
    if not registry.has_profile("RG-2026.04"):
        registry.register_profile(
            RopewayScaleProfile(
                "RG-2026.04", FEATURE_NAMES,
                (22.5, 64.0, 48.0, 31.5, 620.0, 9.5, -4.2, 78.0),
                (9.8, 21.0, 4.5, 6.2, 240.0, 6.8, 8.4, 6.5),
            )
        )
    return registry
