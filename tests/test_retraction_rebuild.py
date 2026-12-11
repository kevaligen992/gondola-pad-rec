"""Acceptance tests for tombstone-driven shard retraction, idempotency hardening,
two-phase review, restart/version durability, and the time/memory budget.

These tests encode the issue contract:
* retracting one station shard must keep same-batch sibling stations and later batches;
* consecutive retractions accumulate tombstones and never resurrect withdrawn data;
* after confirmation weights/board equal a world where the false shard never arrived;
* tombstones survive process restart (file WAL) and rule-generation switches;
* same number + different payload is rejected; exact retries return the original receipt;
* pending reviews keep serving the current board; confirmation publishes the rebuilt board.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import tracemalloc
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from gondola_pad_rec.clamp_replay import generate_synthetic_ropeway_records
from gondola_pad_rec.http_api import create_server
from gondola_pad_rec.lift_ledger import (
    IdempotencyConflictError,
    RetractionRequestError,
    ShardRetractionError,
)
from gondola_pad_rec.pipeline import BatchRankRequest, RopewayLinerPipeline

BASE_TS = 1765300000
W1 = (BASE_TS, BASE_TS + 3600)
W2 = (BASE_TS + 3600, BASE_TS + 7200)


def make_record(grip, station, ts, margin, lot="PU82-L01", features=None):
    return {
        "grip_id": grip,
        "station_id": station,
        "liner_lot": lot,
        "rule_gen": "RG-2026.04",
        "observed_ts": ts,
        "features": features
        or [20.0, 60.0, 48.0, 30.0, 500.0, 8.0, -3.0, 76.0],
        "cabin_load_kg": 500.0,
        "is_padding": False,
        "is_empty_cabin": False,
        "target_grip_margin": margin,
        "offset_odometer_m": 1_000_000_000.0 + ts,
    }


def batch_one_records():
    """B1 mixes normal ST-ALPHA records with the false-report shard ST-BRAVO."""
    return [
        make_record("G-A1", "ST-ALPHA", BASE_TS + 10, 0.55),
        make_record("G-A2", "ST-ALPHA", BASE_TS + 11, 0.60),
        make_record("G-A3", "ST-ALPHA", BASE_TS + 12, 0.65),
        make_record("G-B1", "ST-BRAVO", BASE_TS + 20, 0.95, lot="PU85-L02"),
        make_record("G-B2", "ST-BRAVO", BASE_TS + 21, 0.90, lot="PU85-L02"),
        make_record("G-B3", "ST-BRAVO", BASE_TS + 22, 0.85, lot="PU85-L02"),
    ]


def batch_two_records():
    """B2 is a later batch containing ST-ALPHA and ST-CHARLIE."""
    return [
        make_record("G-A4", "ST-ALPHA", BASE_TS + 3700, 0.50),
        make_record("G-A5", "ST-ALPHA", BASE_TS + 3701, 0.55),
        make_record("G-C1", "ST-CHARLIE", BASE_TS + 3710, 0.20, lot="RB76-L03"),
        make_record("G-C2", "ST-CHARLIE", BASE_TS + 3711, 0.25, lot="RB76-L03"),
    ]


def board_query_records():
    return [
        make_record("G-Q1", "ST-ALPHA", BASE_TS + 100, 0.70, lot="PU82-L01"),
        make_record("G-Q2", "ST-ALPHA", BASE_TS + 101, 0.70, lot="PU85-L02"),
        make_record("G-Q3", "ST-CHARLIE", BASE_TS + 102, 0.70, lot="RB76-L03"),
    ]


def submit_batch(pipeline, batch_id, idem_key, records, window, microbatch=3):
    revision = pipeline.ledger.get_latest_checkpoint("RG-2026.04").revision
    request = BatchRankRequest(
        batch_id=batch_id,
        idempotency_key=idem_key,
        rule_gen="RG-2026.04",
        expected_revision=revision,
        window_start_ts=window[0],
        window_end_ts=window[1],
        records=records,
        microbatch_size=microbatch,
        apply_update=True,
    )
    return pipeline.process_rank_batch(request)


def query_board(pipeline, records=None):
    request = BatchRankRequest(
        batch_id="BOARD-Q", idempotency_key="BOARD-Q", rule_gen="RG-2026.04",
        expected_revision=0, window_start_ts=W1[0], window_end_ts=W1[1],
        records=records if records is not None else board_query_records(),
        microbatch_size=8, apply_update=False,
    )
    return pipeline.rank_current_board(request)["ranked_liners"]


def weight_tuple(pipeline, rule_gen="RG-2026.04"):
    ckpt = pipeline.ledger.get_latest_checkpoint(rule_gen)
    return ckpt.weights, ckpt.bias, ckpt.step_count, ckpt.revision


def assert_weights_close(testcase, actual, expected, tol=1e-12):
    aw, ab, astep, _ = actual
    ew, eb, estep, _ = expected
    testcase.assertEqual(astep, estep)
    testcase.assertEqual(len(aw), len(ew))
    for a, e in zip(aw, ew):
        testcase.assertLessEqual(abs(a - e), tol, (a, e))
    testcase.assertLessEqual(abs(ab - eb), tol)


def build_counterfactual(exclude):
    """A fresh pipeline that never received any of the excluded (batch, station) shards."""
    pipeline = RopewayLinerPipeline(db_path=":memory:")
    b1 = [r for r in batch_one_records() if ("B1", r["station_id"]) not in exclude]
    b2 = [r for r in batch_two_records() if ("B2", r["station_id"]) not in exclude]
    if b1:
        submit_batch(pipeline, "B1", "K1", b1, W1)
    if b2:
        submit_batch(pipeline, "B2", "K2", b2, W2)
    return pipeline


class TestTombstoneRebuildEquivalence(unittest.TestCase):
    def setUp(self):
        self.pipeline = RopewayLinerPipeline(db_path=":memory:")
        submit_batch(self.pipeline, "B1", "K1", batch_one_records(), W1)
        submit_batch(self.pipeline, "B2", "K2", batch_two_records(), W2)

    def tearDown(self):
        self.pipeline.close()

    def assert_weights_close(self, actual, expected, tol=1e-12):
        aw, ab, astep, _ = actual
        ew, eb, estep, _ = expected
        self.assertEqual(astep, estep)
        self.assertEqual(len(aw), len(ew))
        for a, e in zip(aw, ew):
            self.assertLessEqual(abs(a - e), tol, (a, e))
        self.assertLessEqual(abs(ab - eb), tol)

    def test_single_retraction_keeps_same_batch_siblings_and_later_batches(self):
        ref = build_counterfactual({("B1", "ST-BRAVO")})
        try:
            result = self.pipeline.retract_station_shard("ST-BRAVO#B1", reason="false_alarm_recheck")
            self.assertTrue(result["retracted"])
            self.assertEqual(result["restored_checkpoint"]["step_count"], 2)  # B1-ALPHA + B2
            self.assertEqual(result["restored_checkpoint"]["revision"], 3)
            self.assertEqual(
                result["effective"]["timing"], "new_board_effective_at_retraction_commit",
            )
            self.assert_weights_close(weight_tuple(self.pipeline), weight_tuple(ref))
            self.assertEqual(query_board(self.pipeline), query_board(ref))
            # The live engine used by direct ranking is the rebuilt one.
            self.assertAlmostEqual(
                self.pipeline.engine.weights.weights[0],
                ref.ledger.get_latest_checkpoint().weights[0], places=12,
            )
        finally:
            ref.close()

    def test_consecutive_retractions_accumulate_and_never_resurrect(self):
        self.pipeline.retract_station_shard("ST-BRAVO#B1", reason="first")
        second = self.pipeline.retract_station_shard("ST-CHARLIE#B2", reason="second")
        ref = build_counterfactual({("B1", "ST-BRAVO"), ("B2", "ST-CHARLIE")})
        try:
            self.assertEqual(second["restored_checkpoint"]["revision"], 4)
            self.assertEqual(
                sorted(second["rebuild"]["excluded_shards"]),
                ["ST-BRAVO#B1", "ST-CHARLIE#B2"],
            )
            self.assert_weights_close(weight_tuple(self.pipeline), weight_tuple(ref))
            self.assertEqual(query_board(self.pipeline), query_board(ref))
            # Every tombstone is durably flagged and the latest checkpoint is a rebuild, not an old snapshot.
            pairs = self.pipeline.ledger.retracted_pairs("RG-2026.04")
            self.assertEqual(pairs, frozenset({("B1", "ST-BRAVO"), ("B2", "ST-CHARLIE")}))
            latest = self.pipeline.ledger.get_latest_checkpoint()
            self.assertTrue(latest.batch_id.startswith("RETRACT:"))
            # Duplicate withdrawal stays rejected and does not add revisions.
            with self.assertRaises(ShardRetractionError):
                self.pipeline.retract_station_shard("ST-BRAVO#B1")
            self.assertEqual(
                self.pipeline.ledger.get_latest_checkpoint("RG-2026.04").revision, 4,
            )
        finally:
            ref.close()

    def test_new_batch_after_retraction_is_included_in_followup_rebuild(self):
        self.pipeline.retract_station_shard("ST-BRAVO#B1")
        b3 = [
            make_record("G-D1", "ST-DELTA", BASE_TS + 7400, 0.42, lot="PU88-L04"),
            make_record("G-D2", "ST-DELTA", BASE_TS + 7401, 0.47, lot="PU88-L04"),
        ]
        submit_batch(self.pipeline, "B3", "K3", b3, (BASE_TS + 7200, BASE_TS + 10800))
        self.pipeline.retract_station_shard("ST-CHARLIE#B2")

        ref = RopewayLinerPipeline(db_path=":memory:")
        try:
            submit_batch(ref, "B1", "K1",
                         [r for r in batch_one_records() if r["station_id"] != "ST-BRAVO"], W1)
            submit_batch(ref, "B2", "K2",
                         [r for r in batch_two_records() if r["station_id"] != "ST-CHARLIE"], W2)
            submit_batch(ref, "B3", "K3", b3, (BASE_TS + 7200, BASE_TS + 10800))
            self.assert_weights_close(weight_tuple(self.pipeline), weight_tuple(ref))
            self.assertEqual(query_board(self.pipeline), query_board(ref))
        finally:
            ref.close()


class TestDurabilityAcrossRestartAndRuleSwitch(unittest.TestCase):
    def test_tombstones_and_rebuilt_board_survive_process_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gondola.sqlite3"
            pipeline = RopewayLinerPipeline(db_path=str(db_path))
            submit_batch(pipeline, "B1", "K1", batch_one_records(), W1)
            submit_batch(pipeline, "B2", "K2", batch_two_records(), W2)
            pipeline.retract_station_shard("ST-BRAVO#B1")
            pipeline.retract_station_shard("ST-CHARLIE#B2")
            expected_weights = weight_tuple(pipeline)
            expected_board = query_board(pipeline)
            pipeline.close()

            reopened = RopewayLinerPipeline(db_path=str(db_path))
            try:
                self.assertEqual(weight_tuple(reopened), expected_weights)
                self.assertEqual(query_board(reopened), expected_board)
                status = reopened.board_status()
                self.assertEqual(
                    sorted(status["excluded_shards"]),
                    ["ST-BRAVO#B1", "ST-CHARLIE#B2"],
                )
                overview = reopened.ledger.ledger_overview()
                retracted = {s["shard_id"]: s["retracted"] for s in overview["recent_shards"]}
                self.assertTrue(retracted["ST-BRAVO#B1"])
                self.assertTrue(retracted["ST-CHARLIE#B2"])
            finally:
                reopened.close()

    def test_tombstones_survive_rule_generation_switch_and_switch_back(self):
        pipeline = RopewayLinerPipeline(db_path=":memory:")
        ref = RopewayLinerPipeline(db_path=":memory:")
        try:
            submit_batch(pipeline, "B1", "K1", batch_one_records(), W1)
            pipeline.retract_station_shard("ST-BRAVO#B1")
            submit_batch(
                ref, "B1", "K1",
                [r for r in batch_one_records() if r["station_id"] != "ST-BRAVO"], W1,
            )
            try:
                expected = weight_tuple(pipeline)
                expected_board = query_board(pipeline)

                switched = pipeline.register_rule_generation(
                    "RG-2026.05",
                    initial_weights=[0.30, -0.20, 0.20, 0.40, -0.10, -0.20, 0.15, 0.25],
                    bias=0.08, activate=True,
                )
                self.assertEqual(switched["rule_gen"], "RG-2026.05")
                self.assertEqual(pipeline.ledger.get_active_rule_gen(), "RG-2026.05")

                back = pipeline.register_rule_generation("RG-2026.04", activate=True)
                self.assertEqual(back["rule_gen"], "RG-2026.04")
                assert_weights_close(self, weight_tuple(pipeline), expected)
                self.assertEqual(query_board(pipeline), expected_board)
                # Switching generations and back never lets the tombstoned shard re-enter.
                assert_weights_close(self, weight_tuple(pipeline), weight_tuple(ref))
            finally:
                ref.close()
        finally:
            pipeline.close()

    def test_restart_with_pending_review_keeps_request_and_board(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gondola.sqlite3"
            pipeline = RopewayLinerPipeline(db_path=str(db_path))
            submit_batch(pipeline, "B1", "K1", batch_one_records(), W1)
            before = weight_tuple(pipeline)
            request = pipeline.request_shard_retraction("ST-BRAVO#B1")
            self.assertEqual(request["status"], "pending_review")
            self.assertEqual(pipeline.board_status()["effective_revision"], before[3])
            pipeline.close()

            reopened = RopewayLinerPipeline(db_path=str(db_path))
            try:
                requests = reopened.list_retraction_requests("pending")
                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0]["shard_id"], "ST-BRAVO#B1")
                # Pending review never changed the weights.
                self.assertEqual(weight_tuple(reopened), before)
                confirmed = reopened.confirm_shard_retraction(request_id=requests[0]["request_id"])
                self.assertEqual(confirmed["review_status"], "confirmed")
                ref = RopewayLinerPipeline(db_path=":memory:")
                try:
                    submit_batch(
                        ref, "B1", "K1",
                        [r for r in batch_one_records() if r["station_id"] != "ST-BRAVO"], W1,
                    )
                    assert_weights_close(self, weight_tuple(reopened), weight_tuple(ref))
                finally:
                    ref.close()
            finally:
                reopened.close()


class TestIdempotencyNumberGuard(unittest.TestCase):
    def test_same_key_different_data_rejected_exact_retry_returns_original_receipt(self):
        pipeline = RopewayLinerPipeline(db_path=":memory:")
        try:
            payload = BatchRankRequest(
                batch_id="IDEM-B", idempotency_key="IDEM-K", rule_gen="RG-2026.04",
                expected_revision=0, window_start_ts=W1[0], window_end_ts=W1[1],
                records=batch_one_records(), microbatch_size=3,
            )
            first = pipeline.process_rank_batch(payload)
            self.assertFalse(first["idempotent_replay"])
            self.assertEqual(first["checkpoint"]["revision"], 1)
            original_board = first["ranked_liners"]

            changed = BatchRankRequest(
                batch_id="IDEM-B", idempotency_key="IDEM-K", rule_gen="RG-2026.04",
                expected_revision=0, window_start_ts=W1[0], window_end_ts=W1[1],
                records=batch_two_records(), microbatch_size=3,
            )
            with self.assertRaises(IdempotencyConflictError):
                pipeline.process_rank_batch(changed)
            self.assertEqual(pipeline.ledger.get_latest_checkpoint("RG-2026.04").revision, 1)

            retry = pipeline.process_rank_batch(payload)
            self.assertTrue(retry["idempotent_replay"])
            self.assertEqual(retry["checkpoint"]["revision"], 1)
            self.assertEqual(retry["ranked_liners"], original_board)
            self.assertEqual(pipeline.ledger.get_latest_checkpoint("RG-2026.04").revision, 1)
        finally:
            pipeline.close()

    def test_same_batch_number_with_different_key_and_data_rejected(self):
        ledger_pipeline = RopewayLinerPipeline(db_path=":memory:")
        try:
            base = dict(
                batch_id="BATCH-NUM-1", rule_gen="RG-2026.04",
                window_start_ts=W1[0], window_end_ts=W1[1], microbatch_size=3,
            )
            req1 = BatchRankRequest(idempotency_key="KEY-A", expected_revision=0,
                                   records=batch_one_records(), **base)
            ledger_pipeline.process_rank_batch(req1)
            req2 = BatchRankRequest(idempotency_key="KEY-B", expected_revision=1,
                                   records=batch_two_records(), **base)
            with self.assertRaises(IdempotencyConflictError):
                ledger_pipeline.process_rank_batch(req2)
            # Identical business payload under another key replays the original receipt.
            req3 = BatchRankRequest(idempotency_key="KEY-C", expected_revision=1,
                                   records=batch_one_records(), **base)
            replay = ledger_pipeline.process_rank_batch(req3)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["batch_id"], "BATCH-NUM-1")
            self.assertEqual(replay["checkpoint"]["revision"], 1)
        finally:
            ledger_pipeline.close()


class TestReviewWorkflowHttp(unittest.TestCase):
    def setUp(self):
        self.server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.records = generate_synthetic_ropeway_records(count=12, base_ts=BASE_TS, seed=2026)
        code, body = self._post("/ropeway/liners/rank", {
            "batch_id": "REV-B1", "idempotency_key": "REV-K1", "rule_gen": "RG-2026.04",
            "expected_revision": 0, "window_start_ts": BASE_TS, "window_end_ts": BASE_TS + 3600,
            "microbatch_size": 4, "records": self.records,
        })
        self.assertEqual(code, 200, body)
        code_l, ledger = self._get("/ropeway/ledger")
        self.assertEqual(code_l, 200)
        self.shard_id = ledger["recent_shards"][0]["shard_id"]
        self.before_revision = ledger["latest_checkpoint"]["revision"]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)

    def _request(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _get(self, path):
        return self._request("GET", path)

    def _post(self, path, payload):
        return self._request("POST", path, payload)

    def test_pending_review_keeps_board_then_confirm_publishes_rebuild(self):
        # During review the crew can still query the board and the effective revision is unchanged.
        code, status_before = self._get("/ropeway/board")
        self.assertEqual(code, 200)
        self.assertEqual(status_before["effective_revision"], self.before_revision)
        self.assertEqual(status_before["pending_review_count"], 0)

        code, created = self._post("/ropeway/shards/retract/requests",
                                   {"shard_id": self.shard_id, "reason": "manual_review"})
        self.assertEqual(code, 200, created)
        self.assertEqual(created["status"], "pending_review")
        request_id = created["request_id"]
        self.assertEqual(created["board"]["effective_revision"], self.before_revision)

        code, status_pending = self._get("/ropeway/board")
        self.assertEqual(code, 200)
        self.assertEqual(status_pending["effective_revision"], self.before_revision)
        self.assertEqual(status_pending["pending_review_count"], 1)
        self.assertEqual(status_pending["pending_requests"][0]["request_id"], request_id)

        # Read-only board query still works against the old effective weights.
        code, board = self._post("/ropeway/board/query", {
            "batch_id": "Q1", "records": self.records[:6],
            "window_start_ts": BASE_TS, "window_end_ts": BASE_TS + 3600,
        })
        self.assertEqual(code, 200, board)
        self.assertEqual(board["effective_revision"], self.before_revision)
        self.assertGreater(len(board["ranked_liners"]), 0)

        # Listing pending requests works.
        code, listing = self._get("/ropeway/shards/retract/requests?status=pending")
        self.assertEqual(code, 200)
        self.assertEqual(len(listing["requests"]), 1)

        # Confirmation atomically rebuilds and publishes the new board revision.
        code, confirmed = self._post("/ropeway/shards/retract/confirm", {"request_id": request_id})
        self.assertEqual(code, 200, confirmed)
        self.assertEqual(confirmed["review_status"], "confirmed")
        self.assertEqual(confirmed["effective"]["effective_revision"], self.before_revision + 1)
        self.assertIn(self.shard_id, confirmed["rebuild"]["excluded_shards"])

        code, status_after = self._get("/ropeway/board")
        self.assertEqual(code, 200)
        self.assertEqual(status_after["effective_revision"], self.before_revision + 1)
        self.assertEqual(status_after["pending_review_count"], 0)
        self.assertIn(self.shard_id, status_after["excluded_shards"])

        # Confirming again is a state conflict (409).
        code, again = self._post("/ropeway/shards/retract/confirm", {"request_id": request_id})
        self.assertEqual(code, 409)
        self.assertEqual(again["error"], "retraction_review_error")

    def test_cancel_review_leaves_board_effective(self):
        code, created = self._post("/ropeway/shards/retract",
                                   {"shard_id": self.shard_id, "review": True, "reason": "hold"})
        self.assertEqual(code, 200, created)
        self.assertEqual(created["status"], "pending_review")
        rid = created["request_id"]

        code, cancelled = self._post("/ropeway/shards/retract/cancel",
                                     {"request_id": rid, "note": "false_alarm_dismissed"})
        self.assertEqual(code, 200, cancelled)
        self.assertEqual(cancelled["status"], "cancelled")

        code, status = self._get("/ropeway/board")
        self.assertEqual(status["effective_revision"], self.before_revision)
        self.assertEqual(status["excluded_shards"], [])

        # The shard can still be retracted immediately after cancellation.
        code, retracted = self._post("/ropeway/shards/retract",
                                     {"shard_id": self.shard_id, "reason": "later_confirmed"})
        self.assertEqual(code, 200, retracted)
        self.assertTrue(retracted["retracted"])

    def test_same_key_different_data_over_http_returns_409(self):
        payload = {
            "batch_id": "IDEM-HTTP", "idempotency_key": "IDEM-HTTP-KEY",
            "rule_gen": "RG-2026.04",
            "window_start_ts": BASE_TS, "window_end_ts": BASE_TS + 3600,
            "records": self.records[:8],
        }
        code1, r1 = self._post("/ropeway/liners/rank", payload)
        self.assertEqual(code1, 200, r1)
        changed = dict(payload, records=self.records[8:])
        code2, err = self._post("/ropeway/liners/rank", changed)
        self.assertEqual(code2, 409)
        self.assertEqual(err["error"], "idempotency_conflict")
        code3, retry = self._post("/ropeway/liners/rank", payload)
        self.assertEqual(code3, 200)
        self.assertTrue(retry["idempotent_replay"])
        self.assertEqual(retry["checkpoint"]["revision"], r1["checkpoint"]["revision"])

    def test_unknown_review_request_returns_404(self):
        code, err = self._post("/ropeway/shards/retract/confirm", {"request_id": "RR-NOPE"})
        self.assertEqual(code, 404)
        self.assertEqual(err["error"], "retraction_review_error")


class TestRichSyntheticEquivalence(unittest.TestCase):
    """Project generator with anomalies/padding/long-tail: rebuild stays bitwise aligned."""

    def test_anomaly_padding_batches_and_cross_batch_consecutive_retractions(self):
        ts = 1765300000
        win1 = (ts, ts + 3600)
        win2 = (ts + 100000, ts + 103600)
        b1 = generate_synthetic_ropeway_records(
            count=24, base_ts=ts, seed=1419, include_anomalies=True, include_padding=True,
        )
        b2 = generate_synthetic_ropeway_records(
            count=20, base_ts=ts + 100000, seed=77, include_padding=True,
        )
        query = generate_synthetic_ropeway_records(count=10, base_ts=ts + 500, seed=999)

        def board(pipeline):
            request = BatchRankRequest(
                "Q", "Q", "RG-2026.04", 0, win1[0], win1[1], query,
                microbatch_size=4, apply_update=False,
            )
            return [(c["liner_lot"], c["grip_id"], c["station_id"], c["priority_score"])
                    for c in pipeline.rank_current_board(request)["ranked_liners"]]

        pipeline = RopewayLinerPipeline(db_path=":memory:")
        ref = RopewayLinerPipeline(db_path=":memory:")
        try:
            submit_batch(pipeline, "B1", "K1", b1, win1)
            submit_batch(pipeline, "B2", "K2", b2, win2, microbatch=6)
            pipeline.retract_station_shard("ST-RIDGE-02#B1")

            b1_kept = [r for r in b1 if r["station_id"] != "ST-RIDGE-02"]
            submit_batch(ref, "B1", "K1", b1_kept, win1)
            submit_batch(ref, "B2", "K2", b2, win2, microbatch=6)
            assert_weights_close(self, weight_tuple(pipeline), weight_tuple(ref), tol=1e-12)
            self.assertEqual(board(pipeline), board(ref))

            pipeline.retract_station_shard("ST-SUMMIT-03#B2")
            b2_kept = [r for r in b2 if r["station_id"] != "ST-SUMMIT-03"]
            ref2 = RopewayLinerPipeline(db_path=":memory:")
            try:
                submit_batch(ref2, "B1", "K1", b1_kept, win1)
                submit_batch(ref2, "B2", "K2", b2_kept, win2, microbatch=6)
                assert_weights_close(self, weight_tuple(pipeline), weight_tuple(ref2), tol=1e-12)
                self.assertEqual(board(pipeline), board(ref2))
            finally:
                ref2.close()
        finally:
            pipeline.close()
            ref.close()


class TestRebuildBudget(unittest.TestCase):
    def test_rebuild_is_linear_and_keeps_peak_memory_small(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "budget.sqlite3"
            pipeline = RopewayLinerPipeline(db_path=str(db_path))
            try:
                for batch_idx in range(4):
                    records = generate_synthetic_ropeway_records(
                        count=120, base_ts=BASE_TS + batch_idx * 100000,
                        seed=400 + batch_idx,
                    )
                    submit_batch(
                        pipeline, f"BB{batch_idx}", f"BBK{batch_idx}", records,
                        (BASE_TS + batch_idx * 100000, BASE_TS + batch_idx * 100000 + 3600),
                    )
                shards = pipeline.ledger.ledger_overview()["recent_shards"]
                target = next(s["shard_id"] for s in shards if s["batch_id"] == "BB1")

                tracemalloc.start()
                started = time.perf_counter()
                result = pipeline.retract_station_shard(target)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                _current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                self.assertEqual(result["rebuild"]["replayed_batches"], 4)
                # 480 records replayed in well under the original benchmark's second-scale budget
                # and under 32 MiB traced peak (baseline 600-grip exec peaks around 0.7 MiB).
                self.assertLess(elapsed_ms, 5000.0, f"rebuild took {elapsed_ms:.1f} ms")
                self.assertLess(peak / 1024 / 1024, 32.0)
                # Correctness of the budget rebuild against the counterfactual.
                ref = RopewayLinerPipeline(db_path=":memory:")
                try:
                    for batch_idx in range(4):
                        records = generate_synthetic_ropeway_records(
                            count=120, base_ts=BASE_TS + batch_idx * 100000,
                            seed=400 + batch_idx,
                        )
                        if batch_idx == 1:
                            station = target.split("#", 1)[0]
                            records = [r for r in records if r["station_id"] != station]
                        submit_batch(
                            ref, f"BB{batch_idx}", f"BBK{batch_idx}", records,
                            (BASE_TS + batch_idx * 100000, BASE_TS + batch_idx * 100000 + 3600),
                        )
                    self.assertLessEqual(
                        max(abs(a - b) for a, b in zip(weight_tuple(pipeline)[0], weight_tuple(ref)[0])),
                        1e-10,
                    )
                finally:
                    ref.close()
            finally:
                pipeline.close()


if __name__ == "__main__":
    unittest.main()
