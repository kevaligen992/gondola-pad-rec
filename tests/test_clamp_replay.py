import unittest

from gondola_pad_rec.clamp_replay import (
    ClampReplayVerifier,
    generate_synthetic_ropeway_records,
)
from gondola_pad_rec.grip_manifest import InspectionWindow
from gondola_pad_rec.liner_scorer import default_liner_weights


class TestClampReplay(unittest.TestCase):
    def test_five_mode_parity_passes_strict_tolerance_with_padding_and_1e9_offset(self):
        base_ts = 1765300000
        window = InspectionWindow(start_ts=base_ts, end_ts=base_ts + 3600)
        records = generate_synthetic_ropeway_records(
            count=24,
            rule_gen="RG-2026.04",
            base_ts=base_ts,
            seed=1419,
            include_padding=True,
            include_anomalies=True,
            large_odometer_base=1_000_000_000.0,
        )
        verifier = ClampReplayVerifier()
        report = verifier.verify_five_mode_parity(
            records,
            window=window,
            initial_weights=default_liner_weights("RG-2026.04"),
            microbatch_size=4,
            tolerance=1e-11,
        )
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.pairwise_diffs), 4)
        for diff in report.pairwise_diffs:
            self.assertTrue(diff.order_exact_match)
            self.assertLessEqual(diff.max_score_abs_diff, 1e-11)
            self.assertLessEqual(diff.max_weight_abs_diff, 1e-11)
            self.assertLessEqual(diff.max_mean_abs_diff, 1e-11)
            self.assertLessEqual(diff.max_var_abs_diff, 1e-11)
            self.assertLessEqual(diff.max_odometer_var_diff, 1e-10)

    def test_pre_post_ranking_audit_tracks_shifts_and_candidate_count(self):
        base_ts = 1765300000
        window = InspectionWindow(start_ts=base_ts, end_ts=base_ts + 3600)
        records = generate_synthetic_ropeway_records(count=18, base_ts=base_ts, seed=2026)
        verifier = ClampReplayVerifier()
        audit = verifier.audit_pre_post_ranking(records, window=window, microbatch_size=6)
        self.assertEqual(audit.candidate_count, 18)
        self.assertEqual(len(audit.pre_top5), 5)
        self.assertEqual(len(audit.post_top5), 5)
        self.assertGreater(audit.max_score_shift, 0.0)

    def test_five_mode_parity_holds_for_alternate_rule_generation(self):
        base_ts = 1765300000
        window = InspectionWindow(start_ts=base_ts, end_ts=base_ts + 3600)
        records = generate_synthetic_ropeway_records(
            count=16,
            rule_gen="RG-2026.05",
            base_ts=base_ts,
            seed=99,
            include_padding=True,
        )
        verifier = ClampReplayVerifier()
        report = verifier.verify_five_mode_parity(
            records,
            window=window,
            initial_weights=default_liner_weights("RG-2026.05"),
            microbatch_size=3,
        )
        self.assertTrue(report.all_passed)
        self.assertEqual(report.rule_gen, "RG-2026.05")

    def test_linear_benchmark_reports_throughput_p95_and_tracemalloc_peak(self):
        verifier = ClampReplayVerifier()
        bench = verifier.run_linear_benchmark(grips_count=200, batch_size=16, seed=1419)
        self.assertEqual(bench.grips_count, 200)
        self.assertGreater(bench.throughput_grips_per_sec, 100.0)
        self.assertGreaterEqual(bench.p95_ms, bench.p50_ms)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertTrue(bench.parity_passed)

    def test_synthetic_generator_is_seed_deterministic_and_embeds_winter_tail(self):
        r1 = generate_synthetic_ropeway_records(count=15, seed=77, include_anomalies=True)
        r2 = generate_synthetic_ropeway_records(count=15, seed=77, include_anomalies=True)
        self.assertEqual(r1, r2)
        self.assertTrue(any(rec["station_id"] == "ST-FAULT-99" for rec in r1))
        self.assertTrue(any(rec["features"][0] >= 35.0 and rec["features"][5] >= 20.0 for rec in r1))

    def test_padding_records_do_not_alter_top5_canonical_order(self):
        base_ts = 1765300000
        window = InspectionWindow(start_ts=base_ts, end_ts=base_ts + 3600)
        clean = generate_synthetic_ropeway_records(count=16, base_ts=base_ts, seed=1419, include_padding=False)
        padded = generate_synthetic_ropeway_records(count=16, base_ts=base_ts, seed=1419, include_padding=True)
        verifier = ClampReplayVerifier()
        rep_clean = verifier.verify_five_mode_parity(clean, window=window)
        rep_padded = verifier.verify_five_mode_parity(padded, window=window)
        self.assertEqual(rep_clean.canonical_order_top5, rep_padded.canonical_order_top5)


if __name__ == "__main__":
    unittest.main()
