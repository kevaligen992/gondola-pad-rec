from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from .contracts import (
    FEATURE_NAMES,
    GripCandidateRecord,
    InspectionWindow,
    ManifestIngestReport,
    ManifestValidationError,
    MaskedGripSlot,
    MicroBatchSlice,
)


def parse_utc_epoch(raw_ts: int | float | str) -> int:
    """Convert Unix seconds or ISO-8601 timestamp with offset into integer UTC epoch seconds."""
    if isinstance(raw_ts, bool):
        raise ManifestValidationError("Boolean is not a valid timestamp")
    if isinstance(raw_ts, (int, float)):
        return int(raw_ts)
    if isinstance(raw_ts, str):
        text = raw_ts.strip()
        if not text:
            raise ManifestValidationError("Timestamp string cannot be empty")
        if text.lstrip("-").isdigit():
            return int(text)
        normalized = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ManifestValidationError(f"Unparseable ISO-8601 timestamp: {raw_ts!r}") from exc
        dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        return int(dt.timestamp())
    raise ManifestValidationError(f"Unsupported timestamp type: {type(raw_ts).__name__}")


def _extract_feature_tuple(payload: Mapping[str, Any]) -> tuple[float | None, ...]:
    raw_features = payload.get("features")
    if isinstance(raw_features, Mapping):
        return tuple(None if raw_features.get(n) is None else float(raw_features[n]) for n in FEATURE_NAMES)
    if isinstance(raw_features, Sequence) and not isinstance(raw_features, (str, bytes)):
        if len(raw_features) != len(FEATURE_NAMES):
            raise ManifestValidationError(
                f"Feature vector length mismatch: expected {len(FEATURE_NAMES)}, got {len(raw_features)}"
            )
        return tuple(None if v is None else float(v) for v in raw_features)
    vals: list[float | None] = []
    for name in FEATURE_NAMES:
        if name not in payload:
            raise ManifestValidationError(f"Missing feature field {name!r} in telemetry record")
        vals.append(None if payload[name] is None else float(payload[name]))
    return tuple(vals)


def normalize_raw_record(payload: Mapping[str, Any], default_rule_gen: str = "RG-2026.04") -> GripCandidateRecord:
    """Validate and convert an arbitrary mapping payload into a GripCandidateRecord."""
    if not isinstance(payload, Mapping):
        raise ManifestValidationError("Record payload must be a mapping")
    if "observed_ts" not in payload:
        raise ManifestValidationError("Missing required field 'observed_ts'")
    features = _extract_feature_tuple(payload)
    raw_load = payload.get("cabin_load_kg")
    cabin_load = (0.0 if features[4] is None else float(features[4])) if raw_load is None else float(raw_load)
    raw_tags = payload.get("extra_tags") or {}
    extra_tags = tuple(sorted((str(k), str(v)) for k, v in raw_tags.items())) if isinstance(raw_tags, Mapping) else ()
    return GripCandidateRecord(
        str(payload.get("grip_id", "")).strip(), str(payload.get("station_id", "")).strip(),
        str(payload.get("liner_lot", "")).strip(), str(payload.get("rule_gen") or default_rule_gen).strip(),
        parse_utc_epoch(payload["observed_ts"]), features, cabin_load,
        bool(payload.get("is_padding", False)), bool(payload.get("is_empty_cabin", False)),
        float(payload.get("target_grip_margin", 0.5)), float(payload.get("offset_odometer_m", 0.0)), extra_tags,
    )


class GripManifestAssembler:
    """Performs half-open window clipping, empty-cabin/padding masking, and canonical slicing."""

    def __init__(self, default_rule_gen: str = "RG-2026.04") -> None:
        self.default_rule_gen = default_rule_gen

    def clip_inspection_window(
        self, records: Iterable[GripCandidateRecord], window: InspectionWindow
    ) -> tuple[list[GripCandidateRecord], int]:
        kept, dropped = [], 0
        for rec in records:
            if window.contains(rec.observed_ts):
                kept.append(rec)
            else:
                dropped += 1
        return kept, dropped

    def apply_slot_mask(self, records: Iterable[GripCandidateRecord]) -> list[MaskedGripSlot]:
        masked: list[MaskedGripSlot] = []
        for rec in records:
            if rec.is_padding:
                active, reason = False, "padding_slot"
            elif rec.is_empty_cabin:
                active, reason = False, "empty_cabin"
            elif rec.cabin_load_kg <= 0.0:
                active, reason = False, "zero_payload"
            else:
                active, reason = True, "active"
            masked.append(MaskedGripSlot(rec, rec.canonical_key(), active, reason))
        return masked

    def canonical_sort_slots(self, slots: Iterable[MaskedGripSlot]) -> list[MaskedGripSlot]:
        return sorted(slots, key=lambda item: item.canonical_key)

    def _build_padding_slot(self, rule_gen: str, anchor_ts: int, pad_seq: int) -> MaskedGripSlot:
        pad_rec = GripCandidateRecord(
            f"PAD-{pad_seq:05d}", "ST-PAD", "PAD-LOT", rule_gen, anchor_ts,
            (0.0,) * len(FEATURE_NAMES), 0.0, True, True, 0.0, 0.0,
        )
        return MaskedGripSlot(pad_rec, pad_rec.canonical_key(), False, "padding_slot")

    def partition_microbatches(
        self, slots: Sequence[MaskedGripSlot], batch_size: int, pad_to_width: bool = False
    ) -> tuple[MicroBatchSlice, ...]:
        if batch_size <= 0:
            raise ManifestValidationError("batch_size must be a positive integer")
        ordered = self.canonical_sort_slots(slots)
        if not ordered:
            return ()
        slices: list[MicroBatchSlice] = []
        pad_seq = 0
        for idx in range(0, len(ordered), batch_size):
            chunk = list(ordered[idx : idx + batch_size])
            rule_gen, anchor_ts = chunk[0].record.rule_gen, chunk[0].record.observed_ts
            if pad_to_width and len(chunk) < batch_size:
                for _ in range(batch_size - len(chunk)):
                    pad_seq += 1
                    chunk.append(self._build_padding_slot(rule_gen, anchor_ts, pad_seq))
            active_n = sum(1 for item in chunk if item.slot_active)
            stations = tuple(sorted({item.record.station_id for item in chunk if item.slot_active}))
            slices.append(MicroBatchSlice(len(slices), rule_gen, stations, tuple(chunk), active_n, len(chunk) - active_n))
        return tuple(slices)

    def build_station_shards(self, slots: Sequence[MaskedGripSlot]) -> dict[str, tuple[MaskedGripSlot, ...]]:
        grouped: dict[str, list[MaskedGripSlot]] = {}
        for slot in self.canonical_sort_slots(slots):
            grouped.setdefault(slot.record.station_id, []).append(slot)
        return {station: tuple(items) for station, items in sorted(grouped.items())}

    def ingest_payloads(
        self, raw_records: Sequence[Mapping[str, Any] | GripCandidateRecord], window: InspectionWindow,
        batch_size: int = 8, default_rule_gen: str | None = None, pad_to_width: bool = False,
    ) -> ManifestIngestReport:
        fallback_gen = default_rule_gen or self.default_rule_gen
        normalized = [r if isinstance(r, GripCandidateRecord) else normalize_raw_record(r, fallback_gen) for r in raw_records]
        in_window, dropped = self.clip_inspection_window(normalized, window)
        masked = self.apply_slot_mask(in_window)
        slices = self.partition_microbatches(masked, batch_size=batch_size, pad_to_width=pad_to_width)
        station_counts: dict[str, int] = {}
        for slot in masked:
            if slot.slot_active:
                station_counts[slot.record.station_id] = station_counts.get(slot.record.station_id, 0) + 1
        active_total = sum(1 for slot in masked if slot.slot_active)
        return ManifestIngestReport(window, len(normalized), dropped, active_total, len(masked) - active_total, slices, station_counts)
