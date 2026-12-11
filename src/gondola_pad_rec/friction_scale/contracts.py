from __future__ import annotations

from dataclasses import dataclass

from gondola_pad_rec.grip_manifest.contracts import FEATURE_NAMES

DEFAULT_SENTINELS: frozenset[float] = frozenset({-999.0, -9999.0, 999999.0})


class RuleProfileMismatchError(ValueError):
    """Raised when records from a different rule generation attempt to use another profile."""


@dataclass(frozen=True)
class RopewayScaleProfile:
    """Version-locked standardization profile for detachable grip operating features."""

    rule_gen: str
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    sentinels: frozenset[float] = DEFAULT_SENTINELS
    dynamic_floor: float = 1e-12
    extreme_threshold: float = 1e30

    def __post_init__(self) -> None:
        dim = len(self.feature_names)
        if dim != len(FEATURE_NAMES):
            raise ValueError(f"Profile must declare {len(FEATURE_NAMES)} features, got {dim}")
        if len(self.means) != dim or len(self.stds) != dim:
            raise ValueError("means and stds must match feature_names dimension")
        if any(s < 0.0 for s in self.stds):
            raise ValueError("Standard deviations must be non-negative")
        if self.dynamic_floor <= 0.0 or self.extreme_threshold <= 1.0:
            raise ValueError("Invalid dynamic_floor or extreme_threshold")

    def zero_variance_indices(self) -> tuple[int, ...]:
        return tuple(idx for idx, std in enumerate(self.stds) if std <= self.dynamic_floor)


@dataclass(frozen=True)
class ScaledGripSample:
    """Scaled feature sample carrying explicit per-dimension validity and slot-activity masks."""

    grip_id: str
    station_id: str
    liner_lot: str
    rule_gen: str
    observed_ts: int
    canonical_key: tuple[str, str, str, int, int]
    slot_active: bool
    scaled_features: tuple[float, ...]
    valid_mask: tuple[bool, ...]
    raw_features: tuple[float | None, ...]
    target_grip_margin: float
    offset_odometer_m: float
    sentinel_hits: int
    extreme_compressed: int


@dataclass(frozen=True)
class ScaleBatchReport:
    """Summary of versioned scaling over a micro-batch or station shard."""

    rule_gen: str
    samples: tuple[ScaledGripSample, ...]
    sentinel_total: int
    zero_var_dims: tuple[int, ...]
    extreme_scaled_count: int
