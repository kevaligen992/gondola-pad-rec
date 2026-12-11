import math
import random
import unittest
from decimal import Decimal

from gondola_pad_rec.cable_reduce import (
    CableShardReducer,
    CompensatedSum,
    ReductionMismatchError,
    compensated_add,
    merge_anchor_moments,
    reduce_anchor_moments,
)
from gondola_pad_rec.friction_scale import load_default_scaler_registry
from gondola_pad_rec.grip_manifest import GripManifestAssembler, InspectionWindow


def _build_scaled_samples(count=12, include_empty=False, rule_gen="RG-2026.04"):
    base_ts = 1765300000
    raws = []
    stations = ("ST-A", "ST-B", "ST-C")
    for idx in range(count):
        raws.append(
            {
                "grip_id": f"G-{idx:03d}",
                "station_id": stations[idx % len(stations)],
                "liner_lot": f"PU8{idx % 3}-L01",
                "rule_gen": rule_gen,
                "observed_ts": base_ts + idx * 10,
                "features": [
                    18.0 + (idx % 7) * 2.1,
                    55.0 + (idx % 5) * 6.5,
                    48.0 + (idx % 3) * 0.5,
                    29.0 + (idx % 6) * 1.8,
                    450.0 + idx * 35.0,
                    6.0 + (idx % 4) * 2.4,
                    -2.0 - (idx % 5) * 1.6,
                    76.0 + (idx % 4) * 2.0,
                ],
                "cabin_load_kg": 450.0 + idx * 35.0,
                "target_grip_margin": 0.45 + 0.03 * (idx % 5),
                "offset_odometer_m": 1_000_000_000.0 + 0.001 * (idx + 1),
            }
        )
    if include_empty:
        raws.append(
            {
                "grip_id": "G-EMPTY-PAD",
                "station_id": "ST-A",
                "liner_lot": "PAD",
                "rule_gen": rule_gen,
                "observed_ts": base_ts + 500,
                "features": [999.0, 999.0, 999.0, 999.0, 0.0, 999.0, 999.0, 999.0],
                "cabin_load_kg": 0.0,
                "is_padding": True,
                "is_empty_cabin": True,
                "target_grip_margin": 0.0,
                "offset_odometer_m": 2_000_000_000.0,
            }
        )
    assembler = GripManifestAssembler(default_rule_gen=rule_gen)
    ingest = assembler.ingest_payloads(
        raws,
        window=InspectionWindow(base_ts, base_ts + 3600),
        batch_size=len(raws),
        default_rule_gen=rule_gen,
    )
    slots = [s for sl in ingest.slices for s in sl.slots]
    scaler = load_default_scaler_registry()
    return scaler.transform_slots(slots, rule_gen).samples


class TestCableReduce(unittest.TestCase):
    def test_large_offset_1e9_plus_delta_variance_resists_cancellation(self):
        deltas = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006]
        base = 1_000_000_000.0
        values = [base + d for d in deltas]
        pairs = [(v, 1.0) for v in values]
        state = reduce_anchor_moments(pairs)
        dec_vals = [Decimal(v) for v in values]
        dec_mean = sum(dec_vals) / Decimal(len(dec_vals))
        exact_var = float(sum((x - dec_mean) ** 2 for x in dec_vals) / Decimal(len(dec_vals)))
        naive_var = (sum(v * v for v in values) / len(values)) - (sum(values) / len(values)) ** 2
        self.assertLess(abs(state.variance() - exact_var), 1e-13)
        self.assertGreater(abs(naive_var - exact_var), 1.0)

    def test_anchor_moment_merge_matches_single_pass_across_uneven_shards(self):
        base = 1_000_000_000.0
        pairs = [(base + 0.0007 * i + 0.0001 * (i % 3), 1.0 + 0.25 * (i % 2)) for i in range(15)]
        full = reduce_anchor_moments(pairs)
        shard_a = reduce_anchor_moments(pairs[:4])
        shard_b = reduce_anchor_moments(pairs[4:11])
        shard_c = reduce_anchor_moments(pairs[11:])
        merged = merge_anchor_moments(merge_anchor_moments(shard_c, shard_a), shard_b)
        self.assertAlmostEqual(merged.mean(), full.mean(), places=11)
        self.assertLess(abs(merged.variance() - full.variance()), 1e-13)

    def test_compensated_sum_preserves_small_increments_over_large_base(self):
        acc = CompensatedSum(primary=1e9, residual=0.0)
        for _ in range(1000):
            acc = compensated_add(acc, 1e-6)
        exact_delta = math.fsum((acc.primary, acc.residual, -1e9))
        self.assertAlmostEqual(exact_delta, 0.001, places=12)

    def test_five_way_reduction_parity_single_micro_full_shuffled_sharded(self):
        samples = _build_scaled_samples(count=15)
        reducer = CableShardReducer()
        full = reducer.reduce_samples(samples)

        singles = [reducer.reduce_shard(f"S-{i}", [s]) for i, s in enumerate(samples)]
        from_single = reducer.merge_shard_reductions(singles)

        micros = [reducer.reduce_shard(f"M-{i}", samples[i : i + 4]) for i in range(0, len(samples), 4)]
        from_micro = reducer.merge_shard_reductions(micros)

        shuffled = list(samples)
        random.Random(1419).shuffle(shuffled)
        from_shuffled = reducer.reduce_samples(shuffled)

        by_station = {}
        for s in samples:
            by_station.setdefault(s.station_id, []).append(s)
        station_reds = [reducer.reduce_shard(st, items) for st, items in by_station.items()]
        from_sharded = reducer.merge_shard_reductions(station_reds)

        for candidate in (from_single, from_micro, from_shuffled, from_sharded):
            self.assertEqual(candidate.active_count, full.active_count)
            self.assertEqual(candidate.canonical_digest, full.canonical_digest)
            for a, b in zip(candidate.feature_means, full.feature_means):
                self.assertLess(abs(a - b), 1e-12)
            for a, b in zip(candidate.feature_vars, full.feature_vars):
                self.assertLess(abs(a - b), 1e-12)
            self.assertLess(abs(candidate.odometer_var - full.odometer_var), 1e-12)

    def test_padding_and_zero_trust_slots_have_zero_impact_on_reduced_stats(self):
        clean = _build_scaled_samples(count=10, include_empty=False)
        padded = _build_scaled_samples(count=10, include_empty=True)
        reducer = CableShardReducer()
        sum_clean = reducer.reduce_samples(clean)
        sum_padded = reducer.reduce_samples(padded)
        self.assertEqual(sum_clean.active_count, sum_padded.active_count)
        self.assertEqual(sum_clean.canonical_digest, sum_padded.canonical_digest)
        self.assertEqual(sum_padded.masked_count, 1)
        for a, b in zip(sum_clean.feature_means, sum_padded.feature_means):
            self.assertLess(abs(a - b), 1e-12)

    def test_merging_shards_across_rule_generations_raises_error(self):
        s_v4 = _build_scaled_samples(count=4, rule_gen="RG-2026.04")
        s_v5 = _build_scaled_samples(count=4, rule_gen="RG-2026.05")
        reducer = CableShardReducer()
        r4 = reducer.reduce_shard("ST-V4", s_v4)
        r5 = reducer.reduce_shard("ST-V5", s_v5)
        with self.assertRaises(ReductionMismatchError):
            reducer.merge_shard_reductions([r4, r5])


if __name__ == "__main__":
    unittest.main()
