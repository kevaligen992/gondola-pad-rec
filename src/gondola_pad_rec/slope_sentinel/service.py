from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Sequence

from gondola_pad_rec.grip_manifest.contracts import FEATURE_NAMES, GripCandidateRecord, MaskedGripSlot

from .contracts import (
    PhysicalBoundSpec,
    SentinelAuditReport,
    SlotSentinelDecision,
    StationShardHealth,
)

_SENTINEL_VALUES: frozenset[float] = frozenset({-999.0, -9999.0, 999999.0})
_DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "slope_deg": (0.0, 48.0), "icing_humidity_pct": (0.0, 100.0),
    "cable_diameter_mm": (28.0, 68.0), "clamp_force_kn": (12.0, 65.0),
    "cabin_load_kg": (0.0, 1600.0), "crosswind_mps": (0.0, 42.0),
    "sheave_temp_c": (-40.0, 45.0), "liner_shore_a": (55.0, 98.0),
}


def load_default_bound_spec(config_path: Path | None = None) -> PhysicalBoundSpec:
    """Load physical safety bounds from config/liner_bounds.json with fallback defaults."""
    resolved = config_path or (Path(__file__).resolve().parents[3] / "config" / "liner_bounds.json")
    if not resolved.is_file():
        return PhysicalBoundSpec(feature_bounds=dict(_DEFAULT_BOUNDS))
    data = json.loads(resolved.read_text(encoding="utf-8"))
    bounds = {k: (float(v[0]), float(v[1])) for k, v in (data.get("physical_bounds") or _DEFAULT_BOUNDS).items()}
    tail, pol = data.get("alpine_winter_long_tail") or {}, data.get("sentinel_policy") or {}
    return PhysicalBoundSpec(
        feature_bounds=bounds,
        alpine_min_slope_deg=float(tail.get("min_slope_deg", 32.0)),
        alpine_min_crosswind_mps=float(tail.get("min_crosswind_mps", 18.0)),
        alpine_max_sheave_temp_c=float(tail.get("max_sheave_temp_c", -10.0)),
        alpine_min_icing_humidity_pct=float(tail.get("min_icing_humidity_pct", 75.0)),
        alpine_min_clamp_force_kn=float(tail.get("min_clamp_force_kn", 24.0)),
        max_residual_z=float(pol.get("max_residual_z", 4.8)),
        quarantine_trust_weight=float(pol.get("quarantine_trust_weight", 0.0)),
        damped_trust_weight=float(pol.get("damped_trust_weight", 0.25)),
        min_active_ratio_per_shard=float(pol.get("min_active_ratio_per_shard", 0.25)),
    )


def _is_present_finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value not in _SENTINEL_VALUES


class SlopeSentinelAuditor:
    """Quarantines sensor-fault/ice-jammed station shards while preserving winter long-tail data."""

    def __init__(self, spec: PhysicalBoundSpec | None = None) -> None:
        self.spec = spec or load_default_bound_spec()

    def check_physical_integrity(self, rec: GripCandidateRecord) -> tuple[str, ...]:
        """Return physical violation codes for a single grip candidate record."""
        violations: list[str] = []
        non_finite = 0
        for name, raw_val in zip(FEATURE_NAMES, rec.features):
            if raw_val is None or raw_val in _SENTINEL_VALUES:
                continue
            if not math.isfinite(raw_val):
                non_finite += 1
                violations.append(f"non_finite:{name}")
                continue
            lo, hi = self.spec.feature_bounds.get(name, (-math.inf, math.inf))
            if raw_val < lo or raw_val > hi:
                violations.append(f"out_of_bounds:{name}")
        if non_finite >= 2:
            violations.append("sensor_bus_corruption")
        cable_d, clamp_f, load_kg = rec.features[2], rec.features[3], rec.features[4]
        if _is_present_finite(cable_d) and _is_present_finite(clamp_f):
            ratio = float(clamp_f) / max(float(cable_d), 1.0)
            if ratio > 1.85 or ratio < 0.22:
                violations.append("ice_jam_clamp_ratio_fault")
        if _is_present_finite(clamp_f) and _is_present_finite(load_kg) and float(load_kg) > 900.0 and float(clamp_f) < 16.0:
            violations.append("underclamped_heavy_cabin_fault")
        return tuple(violations)

    def is_alpine_winter_long_tail(self, rec: GripCandidateRecord, violations: Sequence[str]) -> bool:
        """Identify physically coherent extreme winter alpine conditions that must be retained."""
        if violations:
            return False
        slope, hum, cable_d, clamp_f, _, wind, temp_c, _ = rec.features
        if not all(_is_present_finite(v) for v in (slope, hum, cable_d, clamp_f, wind, temp_c)):
            return False
        return (
            float(slope) >= self.spec.alpine_min_slope_deg
            and float(wind) >= self.spec.alpine_min_crosswind_mps
            and float(temp_c) <= self.spec.alpine_max_sheave_temp_c
            and float(hum) >= self.spec.alpine_min_icing_humidity_pct
            and float(clamp_f) >= self.spec.alpine_min_clamp_force_kn
        )

    def _compute_clamp_ratio_residuals(
        self,
        slots: Sequence[MaskedGripSlot],
        violations_map: dict[tuple[str, str, str, int, int], tuple[str, ...]],
    ) -> dict[tuple[str, str, str, int, int], float]:
        ratios = {
            s.canonical_key: float(s.record.features[3]) / float(s.record.features[2])
            for s in slots
            if s.slot_active
            and not violations_map[s.canonical_key]
            and _is_present_finite(s.record.features[2])
            and _is_present_finite(s.record.features[3])
            and float(s.record.features[2]) > 0.0
        }
        if len(ratios) < 4:
            return {}
        med = median(ratios.values())
        scale = max(1.4826 * median([abs(v - med) for v in ratios.values()]), 0.08)
        return {k: abs(v - med) / scale for k, v in ratios.items()}

    def evaluate_slots(self, slots: Sequence[MaskedGripSlot]) -> SentinelAuditReport:
        """Audit all slots and compute per-slot and per-station trust weights."""
        violations_map: dict[tuple[str, str, str, int, int], tuple[str, ...]] = {}
        long_tail_map: dict[tuple[str, str, str, int, int], bool] = {}
        for slot in slots:
            if not slot.slot_active:
                violations_map[slot.canonical_key], long_tail_map[slot.canonical_key] = (), False
            else:
                viols = self.check_physical_integrity(slot.record)
                violations_map[slot.canonical_key] = viols
                long_tail_map[slot.canonical_key] = self.is_alpine_winter_long_tail(slot.record, viols)

        residual_z = self._compute_clamp_ratio_residuals(slots, violations_map)
        by_station: dict[str, list[MaskedGripSlot]] = {}
        for slot in slots:
            by_station.setdefault(slot.record.station_id, []).append(slot)

        station_health: dict[str, StationShardHealth] = {}
        decisions: dict[tuple[str, str, str, int, int], SlotSentinelDecision] = {}
        quarantined_stations: list[str] = []
        long_tail_total = 0

        for station_id, station_slots in sorted(by_station.items()):
            active_n = sum(1 for s in station_slots if s.slot_active)
            hard_faults = soft_faults = tail_n = 0
            prelim: list[tuple[MaskedGripSlot, str, tuple[str, ...], bool]] = []
            for slot in station_slots:
                if not slot.slot_active:
                    prelim.append((slot, "masked_inactive", ("slot_inactive",), False))
                    continue
                viols, is_tail, z_val = violations_map[slot.canonical_key], long_tail_map[slot.canonical_key], residual_z.get(slot.canonical_key, 0.0)
                if viols:
                    hard_faults += 1
                    prelim.append((slot, "quarantined", viols, False))
                elif is_tail:
                    tail_n += 1
                    prelim.append((slot, "long_tail_preserved", ("winter_alpine_long_tail",), True))
                elif z_val > self.spec.max_residual_z:
                    soft_faults += 1
                    prelim.append((slot, "damped", (f"clamp_residual_z={z_val:.2f}",), False))
                else:
                    prelim.append((slot, "trusted", (), False))

            if active_n > 0 and (hard_faults / active_n) >= 0.5:
                shard_w, shard_status = self.spec.quarantine_trust_weight, "quarantined"
                quarantined_stations.append(station_id)
            elif active_n > 0 and ((hard_faults + soft_faults) / active_n) >= self.spec.min_active_ratio_per_shard:
                shard_w, shard_status = self.spec.damped_trust_weight, "damped"
            else:
                shard_w, shard_status = 1.0, "healthy"

            station_health[station_id] = StationShardHealth(
                station_id, active_n, hard_faults, soft_faults, tail_n, shard_w, shard_status
            )
            for slot, status, reasons, is_tail in prelim:
                if status == "masked_inactive":
                    weight = 0.0
                elif status == "quarantined" or shard_status == "quarantined":
                    weight = self.spec.quarantine_trust_weight
                    if shard_status == "quarantined" and status != "quarantined":
                        status, reasons, is_tail = "quarantined", reasons + ("station_shard_quarantined",), False
                elif is_tail:
                    weight = 1.0
                    long_tail_total += 1
                elif status == "damped" or shard_status == "damped":
                    weight = self.spec.damped_trust_weight
                    if shard_status == "damped" and status == "trusted":
                        status, reasons = "damped", reasons + ("station_shard_damped",)
                else:
                    weight = 1.0
                decisions[slot.canonical_key] = SlotSentinelDecision(
                    slot.canonical_key, slot.record.station_id, slot.record.grip_id,
                    slot.record.liner_lot, weight, status, is_tail, reasons,
                )
        return SentinelAuditReport(decisions, station_health, tuple(quarantined_stations), long_tail_total)
