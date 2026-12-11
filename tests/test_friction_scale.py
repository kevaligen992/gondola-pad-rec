import math
import unittest

from gondola_pad_rec.friction_scale import (
    FrictionScalerRegistry,
    RopewayScaleProfile,
    RuleProfileMismatchError,
    compress_extreme_scalar,
    load_default_scaler_registry,
)
from gondola_pad_rec.grip_manifest import (
    FEATURE_NAMES,
    GripManifestAssembler,
    normalize_raw_record,
)


def _slot_from(features, rule_gen="RG-2026.04", grip_id="G-001", is_empty=False, load_kg=600.0):
    rec = normalize_raw_record(
        {
            "grip_id": grip_id,
            "station_id": "ST-VALLEY-01",
            "liner_lot": "PU82-L01",
            "rule_gen": rule_gen,
            "observed_ts": 1765300200,
            "features": features,
            "cabin_load_kg": load_kg,
            "is_empty_cabin": is_empty,
        }
    )
    return GripManifestAssembler().apply_slot_mask([rec])[0]


class TestFrictionScale(unittest.TestCase):
    def test_missing_sentinels_and_non_finite_values_isolated_in_mask(self):
        registry = load_default_scaler_registry()
        slot = _slot_from([-999.0, None, 48.0, float("nan"), 620.0, float("inf"), -4.2, 999999.0])
        report = registry.transform_slots([slot], "RG-2026.04")
        sample = report.samples[0]
        self.assertEqual(report.sentinel_total, 5)
        self.assertEqual(sample.valid_mask, (False, False, True, False, True, False, True, False))
        for idx, is_valid in enumerate(sample.valid_mask):
            if not is_valid:
                self.assertEqual(sample.scaled_features[idx], 0.0)
            self.assertTrue(math.isfinite(sample.scaled_features[idx]))

    def test_extreme_scales_1e120_and_1e_minus_120_mapped_without_overflow_or_collapse(self):
        high_pos, flag_hp = compress_extreme_scalar(1e120)
        high_neg, flag_hn = compress_extreme_scalar(-1e120)
        tiny_a, flag_ta = compress_extreme_scalar(1e-120)
        tiny_b, flag_tb = compress_extreme_scalar(1e-118)
        self.assertTrue(flag_hp and flag_hn and flag_ta and flag_tb)
        self.assertTrue(math.isfinite(high_pos) and high_pos > 0.0)
        self.assertAlmostEqual(high_pos, -high_neg, places=12)
        self.assertGreater(tiny_b, tiny_a)
        self.assertGreater(tiny_a, 0.0)

        registry = load_default_scaler_registry()
        slot = _slot_from([1e120, 1e-120, 48.0, -1e120, 620.0, -1e-120, -4.0, 78.0])
        report = registry.transform_slots([slot], "RG-2026.04")
        self.assertEqual(report.extreme_scaled_count, 4)
        self.assertTrue(all(math.isfinite(x) for x in report.samples[0].scaled_features))

    def test_zero_variance_feature_guarded_against_division_by_zero(self):
        profile = RopewayScaleProfile(
            rule_gen="RG-CONST",
            feature_names=FEATURE_NAMES,
            means=(20.0, 50.0, 48.0, 30.0, 500.0, 10.0, -5.0, 78.0),
            stds=(0.0, 1e-15, 4.0, 5.0, 100.0, 0.0, 3.0, 2.0),
        )
        registry = FrictionScalerRegistry([profile])
        slot = _slot_from([25.0, 52.0, 52.0, 35.0, 600.0, 12.0, -2.0, 80.0], rule_gen="RG-CONST")
        report = registry.transform_slots([slot], "RG-CONST")
        self.assertEqual(report.zero_var_dims, (0, 1, 5))
        scaled = report.samples[0].scaled_features
        self.assertEqual(scaled[0], 0.0)
        self.assertEqual(scaled[1], 0.0)
        self.assertEqual(scaled[5], 0.0)
        self.assertAlmostEqual(scaled[2], 1.0, places=12)

    def test_fit_profile_ignores_inactive_empty_cabins_and_sentinels(self):
        slots = [
            _slot_from([20.0, 60.0, 48.0, 30.0, 500.0, 8.0, -2.0, 76.0], grip_id="G-1"),
            _slot_from([30.0, -999.0, 48.0, 40.0, 700.0, 12.0, -6.0, 84.0], grip_id="G-2"),
            _slot_from([999.0, 999.0, 999.0, 999.0, 0.0, 999.0, 999.0, 999.0], grip_id="G-EMPTY", is_empty=True, load_kg=0.0),
        ]
        registry = FrictionScalerRegistry()
        profile = registry.fit_profile_from_slots("RG-2026.04", slots)
        self.assertAlmostEqual(profile.means[0], 25.0, places=12)
        self.assertAlmostEqual(profile.stds[0], 5.0, places=12)
        self.assertAlmostEqual(profile.means[1], 60.0, places=12)
        self.assertEqual(profile.stds[2], 0.0)

    def test_cross_generation_scaling_raises_mismatch_error(self):
        registry = load_default_scaler_registry()
        slot_v5 = _slot_from([22.0, 65.0, 49.0, 32.0, 610.0, 10.0, -4.0, 78.0], rule_gen="RG-2026.05")
        with self.assertRaises(RuleProfileMismatchError):
            registry.transform_slots([slot_v5], "RG-2026.04")

    def test_inactive_slot_transformed_to_all_zero_and_false_mask(self):
        registry = load_default_scaler_registry()
        empty_slot = _slot_from([25.0, 70.0, 48.0, 35.0, 0.0, 10.0, -5.0, 80.0], is_empty=True, load_kg=0.0)
        report = registry.transform_slots([empty_slot], "RG-2026.04")
        sample = report.samples[0]
        self.assertFalse(sample.slot_active)
        self.assertEqual(sample.scaled_features, (0.0,) * 8)
        self.assertEqual(sample.valid_mask, (False,) * 8)


if __name__ == "__main__":
    unittest.main()
