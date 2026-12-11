import unittest

from gondola_pad_rec.grip_manifest import (
    FEATURE_NAMES,
    GripManifestAssembler,
    InspectionWindow,
    ManifestValidationError,
    normalize_raw_record,
    parse_utc_epoch,
)


def _sample_raw(grip_id="G-001", station_id="ST-A", liner_lot="PU82-L01", ts=1765300100, **overrides):
    base = {
        "grip_id": grip_id,
        "station_id": station_id,
        "liner_lot": liner_lot,
        "rule_gen": "RG-2026.04",
        "observed_ts": ts,
        "features": [21.0, 62.0, 48.0, 32.0, 640.0, 9.0, -3.5, 79.0],
        "cabin_load_kg": 640.0,
        "is_padding": False,
        "is_empty_cabin": False,
        "target_grip_margin": 0.72,
        "offset_odometer_m": 1_000_000_001.25,
    }
    base.update(overrides)
    return base


class TestGripManifest(unittest.TestCase):
    def test_parse_utc_epoch_normalizes_iso_offsets(self):
        utc_ts = parse_utc_epoch("2025-12-10T08:00:00Z")
        plus8_ts = parse_utc_epoch("2025-12-10T16:00:00+08:00")
        minus5_ts = parse_utc_epoch("2025-12-10T03:00:00-05:00")
        self.assertEqual(utc_ts, plus8_ts)
        self.assertEqual(utc_ts, minus5_ts)
        self.assertEqual(parse_utc_epoch(str(utc_ts)), utc_ts)

    def test_half_open_inspection_window_boundary_clipping(self):
        assembler = GripManifestAssembler()
        window = InspectionWindow(start_ts=1765300000, end_ts=1765303600)
        raws = [
            _sample_raw(grip_id="G-BEFORE", ts=1765299999),
            _sample_raw(grip_id="G-START", ts=1765300000),
            _sample_raw(grip_id="G-MID", ts=1765301800),
            _sample_raw(grip_id="G-EXACT-END", ts=1765303600),
            _sample_raw(grip_id="G-AFTER", ts=1765303601),
        ]
        report = assembler.ingest_payloads(raws, window=window, batch_size=4)
        self.assertEqual(report.total_received, 5)
        self.assertEqual(report.window_dropped, 3)
        kept_ids = [slot.record.grip_id for sl in report.slices for slot in sl.slots]
        self.assertEqual(kept_ids, ["G-MID", "G-START"])

    def test_empty_cabin_zero_payload_and_padding_slots_masked(self):
        assembler = GripManifestAssembler()
        window = InspectionWindow(start_ts=1765300000, end_ts=1765303600)
        raws = [
            _sample_raw(grip_id="G-ACTIVE", cabin_load_kg=550.0),
            _sample_raw(grip_id="G-EMPTY", is_empty_cabin=True, cabin_load_kg=200.0),
            _sample_raw(grip_id="G-ZERO", cabin_load_kg=0.0),
            _sample_raw(grip_id="G-PAD", is_padding=True, cabin_load_kg=0.0),
        ]
        report = assembler.ingest_payloads(raws, window=window, batch_size=8)
        self.assertEqual(report.active_slots, 1)
        self.assertEqual(report.masked_slots, 3)
        reasons = {slot.record.grip_id: (slot.slot_active, slot.mask_reason) for slot in report.slices[0].slots}
        self.assertEqual(reasons["G-ACTIVE"], (True, "active"))
        self.assertEqual(reasons["G-EMPTY"], (False, "empty_cabin"))
        self.assertEqual(reasons["G-ZERO"], (False, "zero_payload"))
        self.assertEqual(reasons["G-PAD"], (False, "padding_slot"))

    def test_canonical_sort_order_invariant_to_input_permutation(self):
        assembler = GripManifestAssembler()
        window = InspectionWindow(start_ts=1765300000, end_ts=1765303600)
        raws = [
            _sample_raw(grip_id="G-003", station_id="ST-B", liner_lot="PU85-L02", ts=1765300300),
            _sample_raw(grip_id="G-001", station_id="ST-A", liner_lot="PU82-L01", ts=1765300100),
            _sample_raw(grip_id="G-001", station_id="ST-A", liner_lot="PU85-L02", ts=1765300200),
            _sample_raw(grip_id="G-002", station_id="ST-C", liner_lot="RB76-L03", ts=1765300150),
        ]
        rep_a = assembler.ingest_payloads(raws, window=window, batch_size=2)
        rep_b = assembler.ingest_payloads(list(reversed(raws)), window=window, batch_size=2)
        keys_a = [s.canonical_key for sl in rep_a.slices for s in sl.slots]
        keys_b = [s.canonical_key for sl in rep_b.slices for s in sl.slots]
        self.assertEqual(keys_a, keys_b)

    def test_microbatch_pad_to_width_preserves_active_count(self):
        assembler = GripManifestAssembler()
        window = InspectionWindow(start_ts=1765300000, end_ts=1765303600)
        raws = [_sample_raw(grip_id=f"G-{i:03d}") for i in range(5)]
        report = assembler.ingest_payloads(raws, window=window, batch_size=4, pad_to_width=True)
        self.assertEqual(len(report.slices), 2)
        self.assertEqual(len(report.slices[0].slots), 4)
        self.assertEqual(len(report.slices[1].slots), 4)
        self.assertEqual(report.slices[1].active_count, 1)
        self.assertEqual(report.slices[1].masked_count, 3)

    def test_station_shard_grouping_and_feature_dict_extraction(self):
        feature_map = {name: float(idx + 10) for idx, name in enumerate(FEATURE_NAMES)}
        rec = normalize_raw_record(
            {
                "grip_id": "G-MAP-1",
                "station_id": "ST-NORTH",
                "liner_lot": "PU88-L04",
                "observed_ts": 1765300500,
                "features": feature_map,
                "cabin_load_kg": 420.0,
            }
        )
        assembler = GripManifestAssembler()
        masked = assembler.apply_slot_mask([rec])
        shards = assembler.build_station_shards(masked)
        self.assertIn("ST-NORTH", shards)
        self.assertEqual(len(shards["ST-NORTH"]), 1)
        self.assertEqual(rec.features[0], 10.0)

    def test_invalid_window_and_feature_length_raise_validation_error(self):
        with self.assertRaises(ManifestValidationError):
            InspectionWindow(start_ts=2000, end_ts=2000)
        with self.assertRaises(ManifestValidationError):
            normalize_raw_record(
                {
                    "grip_id": "G-BAD",
                    "station_id": "ST-A",
                    "liner_lot": "PU82",
                    "observed_ts": 1765300100,
                    "features": [1.0, 2.0, 3.0],
                }
            )


if __name__ == "__main__":
    unittest.main()
