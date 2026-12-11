from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class PhysicalBoundSpec:
    """Physical safety boundaries and winter alpine long-tail preservation thresholds."""

    feature_bounds: Mapping[str, tuple[float, float]]
    alpine_min_slope_deg: float = 32.0
    alpine_min_crosswind_mps: float = 18.0
    alpine_max_sheave_temp_c: float = -10.0
    alpine_min_icing_humidity_pct: float = 75.0
    alpine_min_clamp_force_kn: float = 24.0
    max_residual_z: float = 4.8
    quarantine_trust_weight: float = 0.0
    damped_trust_weight: float = 0.25
    min_active_ratio_per_shard: float = 0.25


@dataclass(frozen=True)
class SlotSentinelDecision:
    """Per-slot trust weight and audit status produced by physical and shard anomaly checks."""

    canonical_key: tuple[str, str, str, int, int]
    station_id: str
    grip_id: str
    liner_lot: str
    trust_weight: float
    status: str
    long_tail_preserved: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class StationShardHealth:
    """Aggregated telemetry health summary for a single ropeway station shard."""

    station_id: str
    active_count: int
    quarantined_count: int
    damped_count: int
    long_tail_count: int
    shard_trust_weight: float
    shard_status: str


@dataclass(frozen=True)
class SentinelAuditReport:
    """Full anomaly screening report covering every inspected slot and station shard."""

    decisions: Mapping[tuple[str, str, str, int, int], SlotSentinelDecision]
    station_health: Mapping[str, StationShardHealth]
    quarantined_stations: tuple[str, ...]
    long_tail_preserved_count: int

    def trust_weight_map(self) -> dict[tuple[str, str, str, int, int], float]:
        return {key: dec.trust_weight for key, dec in self.decisions.items()}
