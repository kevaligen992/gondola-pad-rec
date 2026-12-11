import tempfile
import unittest
from pathlib import Path

from gondola_pad_rec.lift_ledger import (
    LiftCheckpointLedger,
    RevisionConflictError,
    ShardRetractionError,
)
from gondola_pad_rec.liner_scorer import LinerModelWeights, default_liner_weights


class TestLiftLedger(unittest.TestCase):
    def test_wal_mode_enabled_on_file_backed_sqlite_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ropeway.sqlite3"
            ledger = LiftCheckpointLedger(db_path=db_path)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
                ckpt = ledger.register_rule_generation(default_liner_weights("RG-2026.04"))
                self.assertEqual(ckpt.revision, 0)
                self.assertEqual(ledger.get_active_rule_gen(), "RG-2026.04")
            finally:
                ledger.close()

    def test_idempotent_batch_commit_replays_cached_receipt_without_mutation(self):
        ledger = LiftCheckpointLedger(":memory:")
        try:
            w0 = default_liner_weights("RG-2026.04")
            ledger.register_rule_generation(w0)
            w1 = LinerModelWeights(
                rule_gen="RG-2026.04",
                weights=tuple(v + 0.01 for v in w0.weights),
                bias=w0.bias + 0.02,
                step_count=1,
            )
            r1, c1 = ledger.commit_batch_checkpoint(
                batch_id="B-001",
                idempotency_key="IDEM-001",
                expected_revision=0,
                next_weights=w1,
                canonical_digest="abc123",
                active_count=12,
                station_ids=["ST-A", "ST-B"],
                result_payload={"ok": True, "score": 0.81},
            )
            self.assertFalse(r1.idempotent_replay)
            self.assertEqual(c1.revision, 1)

            r2, c2 = ledger.commit_batch_checkpoint(
                batch_id="B-001",
                idempotency_key="IDEM-001",
                expected_revision=0,
                next_weights=w1,
                canonical_digest="abc123",
                active_count=12,
                station_ids=["ST-A", "ST-B"],
                result_payload={"ok": True, "score": 0.81},
            )
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(c2.revision, 1)
            self.assertEqual(ledger.get_latest_checkpoint("RG-2026.04").revision, 1)
        finally:
            ledger.close()

    def test_optimistic_lock_rejects_stale_expected_revision_atomically(self):
        ledger = LiftCheckpointLedger(":memory:")
        try:
            w0 = default_liner_weights("RG-2026.04")
            ledger.register_rule_generation(w0)
            w1 = LinerModelWeights(rule_gen="RG-2026.04", weights=w0.weights, bias=0.15, step_count=1)
            ledger.commit_batch_checkpoint(
                batch_id="B-100",
                idempotency_key="IDEM-100",
                expected_revision=0,
                next_weights=w1,
                canonical_digest="d1",
                active_count=8,
                station_ids=["ST-A"],
                result_payload={},
            )
            w2 = LinerModelWeights(rule_gen="RG-2026.04", weights=w0.weights, bias=0.22, step_count=2)
            with self.assertRaises(RevisionConflictError):
                ledger.commit_batch_checkpoint(
                    batch_id="B-101",
                    idempotency_key="IDEM-101",
                    expected_revision=0,
                    next_weights=w2,
                    canonical_digest="d2",
                    active_count=8,
                    station_ids=["ST-B"],
                    result_payload={},
                )
            self.assertEqual(ledger.get_latest_checkpoint("RG-2026.04").revision, 1)
            self.assertAlmostEqual(ledger.get_latest_checkpoint("RG-2026.04").bias, 0.15, places=12)
        finally:
            ledger.close()

    def test_late_station_shard_retraction_restores_prior_checkpoint_weights(self):
        ledger = LiftCheckpointLedger(":memory:")
        try:
            w0 = default_liner_weights("RG-2026.04")
            ledger.register_rule_generation(w0)
            w1 = LinerModelWeights(
                rule_gen="RG-2026.04",
                weights=tuple(v + 0.05 for v in w0.weights),
                bias=0.33,
                step_count=1,
            )
            ledger.commit_batch_checkpoint(
                batch_id="B-200",
                idempotency_key="IDEM-200",
                expected_revision=0,
                next_weights=w1,
                canonical_digest="d200",
                active_count=6,
                station_ids=["ST-NORTH-01", "ST-SOUTH-02"],
                result_payload={},
            )
            retracted, restored = ledger.retract_shard("ST-NORTH-01#B-200", reason="late_ice_fault")
            self.assertTrue(retracted.retracted)
            self.assertEqual(retracted.retract_reason, "late_ice_fault")
            self.assertEqual(restored.revision, 2)
            self.assertEqual(restored.step_count, 0)
            self.assertEqual(restored.weights, w0.weights)
            self.assertAlmostEqual(restored.bias, w0.bias, places=12)
        finally:
            ledger.close()

    def test_retracting_unknown_or_already_retracted_shard_raises_error(self):
        ledger = LiftCheckpointLedger(":memory:")
        try:
            w0 = default_liner_weights("RG-2026.04")
            ledger.register_rule_generation(w0)
            with self.assertRaises(ShardRetractionError):
                ledger.retract_shard("ST-NONE#B-999")
            ledger.commit_batch_checkpoint(
                batch_id="B-300",
                idempotency_key="IDEM-300",
                expected_revision=0,
                next_weights=w0,
                canonical_digest="d300",
                active_count=4,
                station_ids=["ST-RIDGE"],
                result_payload={},
            )
            ledger.retract_shard("ST-RIDGE#B-300", reason="recheck")
            with self.assertRaises(ShardRetractionError):
                ledger.retract_shard("ST-RIDGE#B-300", reason="duplicate")
        finally:
            ledger.close()

    def test_multiple_rule_generations_isolated_in_ledger_overview(self):
        ledger = LiftCheckpointLedger(":memory:")
        try:
            ledger.register_rule_generation(default_liner_weights("RG-2026.04"), activate=True)
            ledger.register_rule_generation(default_liner_weights("RG-2026.05"), activate=True)
            overview = ledger.ledger_overview()
            self.assertEqual(overview["active_rule_gen"], "RG-2026.05")
            self.assertEqual(len(overview["rules"]), 2)
            self.assertEqual(overview["latest_checkpoint"]["rule_gen"], "RG-2026.05")
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
