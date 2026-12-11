import unittest

from gondola_pad_rec.grip_manifest import GripManifestAssembler, normalize_raw_record
from gondola_pad_rec.slope_sentinel import SlopeSentinelAuditor, load_default_bound_spec


def _make_slot(grip_id, station_id, features, load_kg=None, is_empty=False):
    cabin_load = float(features[4]) if load_kg is None else float(load_kg)
    rec = normalize_raw_record(
        {
            "grip_id": grip_id,
            "station_id": station_id,
            "liner_lot": "PU85-L02",
            "rule_gen": "RG-2026.04",
            "observed_ts": 1765300300,
            "features": features,
            "cabin_load_kg": cabin_load,
            "is_empty_cabin": is_empty,
        }
    )
    return GripManifestAssembler().apply_slot_mask([rec])[0]


class TestSlopeSentinel(unittest.TestCase):
    def test_healthy_standard_slots_receive_full_trust_weight(self):
        auditor = SlopeSentinelAuditor()
        slots = [
            _make_slot(f"G-{i}", "ST-VALLEY-01", [20.0 + i, 58.0, 48.0, 31.0, 600.0, 8.0, -2.0, 78.0])
            for i in range(4)
        ]
        report = auditor.evaluate_slots(slots)
        self.assertEqual(report.quarantined_stations, ())
        for slot in slots:
            dec = report.decisions[slot.canonical_key]
            self.assertEqual(dec.trust_weight, 1.0)
            self.assertEqual(dec.status, "trusted")

    def test_extreme_alpine_winter_long_tail_preserved_with_full_weight(self):
        auditor = SlopeSentinelAuditor()
        slots = [
            _make_slot("G-NORM-1", "ST-SUMMIT-03", [18.0, 55.0, 48.0, 30.0, 580.0, 7.0, -2.0, 77.0]),
            _make_slot("G-NORM-2", "ST-SUMMIT-03", [20.0, 60.0, 48.0, 31.0, 620.0, 9.0, -3.0, 78.0]),
            _make_slot("G-NORM-3", "ST-SUMMIT-03", [19.0, 58.0, 48.0, 30.5, 590.0, 8.0, -1.0, 79.0]),
            _make_slot("G-WINTER-TAIL", "ST-SUMMIT-03", [41.5, 94.0, 50.0, 42.0, 780.0, 29.0, -21.5, 86.0]),
        ]
        report = auditor.evaluate_slots(slots)
        tail_slot = slots[3]
        tail_dec = report.decisions[tail_slot.canonical_key]
        self.assertTrue(tail_dec.long_tail_preserved)
        self.assertEqual(tail_dec.trust_weight, 1.0)
        self.assertEqual(tail_dec.status, "long_tail_preserved")
        self.assertEqual(report.long_tail_preserved_count, 1)

    def test_sensor_fault_station_shard_quarantined_at_zero_weight(self):
        auditor = SlopeSentinelAuditor()
        slots = [
            _make_slot("G-OK-1", "ST-VALLEY-01", [20.0, 60.0, 48.0, 31.0, 600.0, 8.0, -3.0, 78.0]),
            _make_slot("G-BAD-1", "ST-FAULT-09", [22.0, 145.0, 12.0, 92.0, 900.0, 10.0, -4.0, 78.0]),
            _make_slot("G-BAD-2", "ST-FAULT-09", [25.0, 65.0, 48.0, 13.0, 1200.0, 10.0, -4.0, 78.0]),
        ]
        report = auditor.evaluate_slots(slots)
        self.assertIn("ST-FAULT-09", report.quarantined_stations)
        self.assertEqual(report.station_health["ST-FAULT-09"].shard_trust_weight, 0.0)
        for slot in slots[1:]:
            self.assertEqual(report.decisions[slot.canonical_key].trust_weight, 0.0)
        self.assertEqual(report.decisions[slots[0].canonical_key].trust_weight, 1.0)

    def test_partially_faulty_station_damped_without_total_drop(self):
        auditor = SlopeSentinelAuditor()
        slots = [
            _make_slot("G-1", "ST-RIDGE-02", [20.0, 60.0, 48.0, 31.0, 600.0, 8.0, -3.0, 78.0]),
            _make_slot("G-2", "ST-RIDGE-02", [21.0, 61.0, 48.0, 31.5, 610.0, 9.0, -3.0, 79.0]),
            _make_slot("G-3", "ST-RIDGE-02", [22.0, 62.0, 48.0, 32.0, 620.0, 8.5, -2.0, 78.0]),
            _make_slot("G-4-BAD", "ST-RIDGE-02", [24.0, 65.0, 15.0, 80.0, 650.0, 10.0, -4.0, 78.0]),
        ]
        report = auditor.evaluate_slots(slots)
        health = report.station_health["ST-RIDGE-02"]
        self.assertEqual(health.shard_status, "damped")
        self.assertAlmostEqual(health.shard_trust_weight, auditor.spec.damped_trust_weight, places=12)
        self.assertEqual(report.decisions[slots[3].canonical_key].trust_weight, 0.0)
        self.assertAlmostEqual(report.decisions[slots[0].canonical_key].trust_weight, 0.25, places=12)

    def test_ice_jam_clamp_ratio_violation_detected(self):
        auditor = SlopeSentinelAuditor()
        slot = _make_slot("G-JAM", "ST-ICE-04", [22.0, 70.0, 30.0, 62.0, 600.0, 11.0, -5.0, 78.0])
        viols = auditor.check_physical_integrity(slot.record)
        self.assertIn("ice_jam_clamp_ratio_fault", viols)

    def test_inactive_empty_slots_marked_zero_without_corrupting_station_health(self):
        auditor = SlopeSentinelAuditor()
        slots = [
            _make_slot("G-ACT-1", "ST-VALLEY-01", [20.0, 60.0, 48.0, 31.0, 600.0, 8.0, -3.0, 78.0]),
            _make_slot("G-EMPTY", "ST-VALLEY-01", [99.0, 999.0, 1.0, 0.0, 0.0, 0.0, 0.0, 10.0], load_kg=0.0, is_empty=True),
        ]
        report = auditor.evaluate_slots(slots)
        self.assertEqual(report.station_health["ST-VALLEY-01"].shard_status, "healthy")
        self.assertEqual(report.decisions[slots[1].canonical_key].status, "masked_inactive")
        self.assertEqual(report.decisions[slots[1].canonical_key].trust_weight, 0.0)
        spec = load_default_bound_spec()
        self.assertIn("clamp_force_kn", spec.feature_bounds)


if __name__ == "__main__":
    unittest.main()
