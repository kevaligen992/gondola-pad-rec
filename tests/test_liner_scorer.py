import math
import unittest

from gondola_pad_rec.friction_scale import ScaledGripSample, load_default_scaler_registry
from gondola_pad_rec.grip_manifest import GripManifestAssembler, InspectionWindow
from gondola_pad_rec.liner_scorer import (
    LinerModelWeights,
    LinerRankEngine,
    RuleGenerationLockedError,
    default_liner_weights,
    stabilized_softmax,
    stable_sigmoid,
)


def _scaled_samples(count=12, rule_gen="RG-2026.04"):
    base_ts = 1765300000
    raws = []
    for idx in range(count):
        raws.append(
            {
                "grip_id": f"G-{(idx // 3) + 1:03d}",
                "station_id": f"ST-{(idx % 2) + 1}",
                "liner_lot": f"PU8{(idx % 3) + 1}-L0{idx % 4}",
                "rule_gen": rule_gen,
                "observed_ts": base_ts + idx * 15,
                "features": [
                    19.0 + (idx % 5) * 3.0,
                    60.0 + (idx % 4) * 5.0,
                    48.0 + (idx % 2) * 1.0,
                    30.0 + (idx % 6) * 2.0,
                    500.0 + idx * 25.0,
                    8.0 + (idx % 3) * 2.0,
                    -3.0 - (idx % 4),
                    76.0 + (idx % 5) * 2.0,
                ],
                "cabin_load_kg": 500.0 + idx * 25.0,
                "target_grip_margin": 0.4 + 0.08 * (idx % 6),
                "offset_odometer_m": 1_000_000_000.0 + idx * 0.5,
            }
        )
    assembler = GripManifestAssembler(default_rule_gen=rule_gen)
    ingest = assembler.ingest_payloads(
        raws,
        window=InspectionWindow(base_ts, base_ts + 3600),
        batch_size=count,
        default_rule_gen=rule_gen,
    )
    slots = [s for sl in ingest.slices for s in sl.slots]
    return load_default_scaler_registry().transform_slots(slots, rule_gen).samples


class TestLinerScorer(unittest.TestCase):
    def test_stabilized_softmax_and_sigmoid_survive_extreme_logits(self):
        probs_hi = stabilized_softmax([900.0, 901.0, 899.0])
        probs_lo = stabilized_softmax([-900.0, -899.0, -901.0])
        self.assertTrue(all(math.isfinite(p) for p in probs_hi))
        self.assertAlmostEqual(math.fsum(probs_hi), 1.0, places=12)
        for a, b in zip(probs_hi, probs_lo):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(stable_sigmoid(900.0), 1.0, places=12)
        self.assertAlmostEqual(stable_sigmoid(-900.0), 0.0, places=12)

    def test_microbatch_accumulation_and_global_clip_match_full_batch_step(self):
        samples = _scaled_samples(count=12)
        init_w = LinerModelWeights(
            rule_gen="RG-2026.04",
            weights=(0.35, -0.25, 0.20, 0.45, -0.15, -0.20, 0.10, 0.30),
            bias=0.1,
            l2_lambda=0.02,
            learning_rate=0.05,
            max_grad_norm=0.05,
        )
        full_engine = LinerRankEngine(init_w)
        full_engine.accumulate_microbatch(samples)
        full_step = full_engine.commit_logical_step()

        mb_engine = LinerRankEngine(init_w)
        for idx in range(0, len(samples), 3):
            mb_engine.accumulate_microbatch(samples[idx : idx + 3])
        mb_step = mb_engine.commit_logical_step()

        self.assertTrue(full_step.clipped)
        self.assertTrue(mb_step.clipped)
        self.assertEqual(mb_step.microbatch_count, 4)
        self.assertLess(abs(full_step.next_weights.bias - mb_step.next_weights.bias), 1e-12)
        for a, b in zip(full_step.next_weights.weights, mb_step.next_weights.weights):
            self.assertLess(abs(a - b), 1e-12)

    def test_rule_generation_switch_hard_resets_accumulated_gradients(self):
        samples_v4 = _scaled_samples(count=6, rule_gen="RG-2026.04")
        engine = LinerRankEngine(default_liner_weights("RG-2026.04"))
        snap_before = engine.accumulate_microbatch(samples_v4)
        self.assertEqual(snap_before.sample_count, 6)
        self.assertGreater(snap_before.active_weight_sum.value(), 0.0)

        purged = engine.switch_rule_generation(default_liner_weights("RG-2026.05"))
        self.assertTrue(purged)
        snap_after = engine.accumulator_snapshot()
        self.assertEqual(snap_after.rule_gen, "RG-2026.05")
        self.assertEqual(snap_after.sample_count, 0)
        self.assertEqual(snap_after.microbatch_count, 0)
        self.assertEqual(snap_after.active_weight_sum.value(), 0.0)
        self.assertTrue(all(g.value() == 0.0 for g in snap_after.grad_sums))

    def test_cross_generation_sample_rejected_under_locked_rule_gen(self):
        samples_v5 = _scaled_samples(count=3, rule_gen="RG-2026.05")
        engine = LinerRankEngine(default_liner_weights("RG-2026.04"))
        with self.assertRaises(RuleGenerationLockedError):
            engine.accumulate_microbatch(samples_v5)
        with self.assertRaises(RuleGenerationLockedError):
            engine.rank_candidates(samples_v5)

    def test_deterministic_tie_breaking_invariant_to_candidate_input_order(self):
        def _tied_sample(grip_id, liner_lot):
            return ScaledGripSample(
                grip_id=grip_id,
                station_id="ST-1",
                liner_lot=liner_lot,
                rule_gen="RG-2026.04",
                observed_ts=1765300100,
                canonical_key=(grip_id, liner_lot, "ST-1", 1765300100, 0),
                slot_active=True,
                scaled_features=(0.5, -0.2, 0.1, 0.4, 0.0, -0.1, 0.2, 0.3),
                valid_mask=(True,) * 8,
                raw_features=(20.0,) * 8,
                target_grip_margin=0.6,
                offset_odometer_m=1e9,
                sentinel_hits=0,
                extreme_compressed=0,
            )

        candidates = [
            _tied_sample("G-002", "PU85-B"),
            _tied_sample("G-001", "PU82-A"),
            _tied_sample("G-003", "PU82-A"),
            _tied_sample("G-001", "PU88-C"),
        ]
        engine = LinerRankEngine(default_liner_weights("RG-2026.04"))
        r1 = engine.rank_candidates(candidates)
        r2 = engine.rank_candidates(list(reversed(candidates)))
        order1 = [(c.liner_lot, c.grip_id) for c in r1]
        order2 = [(c.liner_lot, c.grip_id) for c in r2]
        self.assertEqual(order1, order2)
        self.assertEqual(order1, [("PU82-A", "G-001"), ("PU82-A", "G-003"), ("PU85-B", "G-002"), ("PU88-C", "G-001")])

    def test_empty_or_masked_microbatch_commit_leaves_weights_unchanged(self):
        init_w = default_liner_weights("RG-2026.04")
        engine = LinerRankEngine(init_w)
        step = engine.commit_logical_step()
        self.assertEqual(step.next_weights, init_w)
        self.assertEqual(step.total_active_weight, 0.0)


if __name__ == "__main__":
    unittest.main()
