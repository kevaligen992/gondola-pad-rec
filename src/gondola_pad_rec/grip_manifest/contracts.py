from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

FEATURE_NAMES: tuple[str, ...] = (
    "slope_deg",
    "icing_humidity_pct",
    "cable_diameter_mm",
    "clamp_force_kn",
    "cabin_load_kg",
    "crosswind_mps",
    "sheave_temp_c",
    "liner_shore_a",
)


class ManifestValidationError(ValueError):
    """Raised when an incoming ropeway grip telemetry record violates schema contracts."""


@dataclass(frozen=True)
class InspectionWindow:
    """Half-open UTC inspection interval [start_ts, end_ts)."""

    start_ts: int
    end_ts: int

    def __post_init__(self) -> None:
        if self.end_ts <= self.start_ts:
            raise ManifestValidationError(
                f"InspectionWindow requires end_ts > start_ts, got [{self.start_ts}, {self.end_ts})"
            )

    def contains(self, epoch_sec: int) -> bool:
        return self.start_ts <= epoch_sec < self.end_ts


@dataclass(frozen=True)
class GripCandidateRecord:
    """Normalized telemetry for one detachable grip paired with one anti-slip liner lot."""

    grip_id: str
    station_id: str
    liner_lot: str
    rule_gen: str
    observed_ts: int
    features: tuple[float | None, ...]
    cabin_load_kg: float
    is_padding: bool = False
    is_empty_cabin: bool = False
    target_grip_margin: float = 0.5
    offset_odometer_m: float = 0.0
    extra_tags: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.grip_id or not self.station_id or not self.liner_lot:
            raise ManifestValidationError("grip_id, station_id, and liner_lot must be non-empty strings")
        if not self.rule_gen:
            raise ManifestValidationError("rule_gen must be non-empty")
        if len(self.features) != len(FEATURE_NAMES):
            raise ManifestValidationError(
                f"Expected {len(FEATURE_NAMES)} features, received {len(self.features)}"
            )

    def canonical_key(self) -> tuple[str, str, str, int, int]:
        return (
            self.grip_id,
            self.liner_lot,
            self.station_id,
            self.observed_ts,
            1 if self.is_padding else 0,
        )

    def extra_tags_dict(self) -> dict[str, str]:
        return dict(self.extra_tags)


@dataclass(frozen=True)
class MaskedGripSlot:
    """Grip record annotated with active-slot eligibility mask."""

    record: GripCandidateRecord
    canonical_key: tuple[str, str, str, int, int]
    slot_active: bool
    mask_reason: str


@dataclass(frozen=True)
class MicroBatchSlice:
    """Deterministic micro-batch chunk containing active and optionally masked slots."""

    slice_index: int
    rule_gen: str
    station_ids: tuple[str, ...]
    slots: tuple[MaskedGripSlot, ...]
    active_count: int
    masked_count: int


@dataclass(frozen=True)
class ManifestIngestReport:
    """Structured summary of window clipping, masking, and micro-batch slicing."""

    window: InspectionWindow
    total_received: int
    window_dropped: int
    active_slots: int
    masked_slots: int
    slices: tuple[MicroBatchSlice, ...]
    station_counts: Mapping[str, int]
