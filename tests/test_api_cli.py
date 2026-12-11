import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout

from gondola_pad_rec.clamp_replay import generate_synthetic_ropeway_records
from gondola_pad_rec.cli import main as cli_main
from gondola_pad_rec.http_api import create_server


class TestApiAndCli(unittest.TestCase):
    def setUp(self):
        self.server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)

    def _request_json(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self):
        status, health = self._request_json("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_rule_gen"], "RG-2026.04")

        status_r, routes_doc = self._request_json("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {item["path"] for item in routes_doc["routes"]}
        self.assertIn("/ropeway/liners/rank", paths)
        self.assertIn("/ropeway/shards/retract", paths)

    def test_rank_idempotency_and_optimistic_lock_conflict_over_http(self):
        base_ts = 1765300000
        records = generate_synthetic_ropeway_records(count=12, base_ts=base_ts, seed=1419, include_anomalies=True)
        payload = {
            "batch_id": "HTTP-B-01",
            "idempotency_key": "HTTP-IDEM-01",
            "rule_gen": "RG-2026.04",
            "expected_revision": 0,
            "window_start_ts": base_ts,
            "window_end_ts": base_ts + 3600,
            "microbatch_size": 4,
            "apply_update": True,
            "records": records,
        }
        code1, res1 = self._request_json("POST", "/ropeway/liners/rank", payload)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["idempotent_replay"])
        self.assertEqual(res1["checkpoint"]["revision"], 1)
        self.assertIn("ST-FAULT-99", res1["sentinel"]["quarantined_stations"])

        code2, res2 = self._request_json("POST", "/ropeway/liners/rank", payload)
        self.assertEqual(code2, 200)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res2["checkpoint"]["revision"], 1)

        stale = dict(payload, batch_id="HTTP-B-02", idempotency_key="HTTP-IDEM-02", expected_revision=0)
        code3, err3 = self._request_json("POST", "/ropeway/liners/rank", stale)
        self.assertEqual(code3, 409)
        self.assertEqual(err3["error"], "revision_conflict")

    def test_ledger_query_and_shard_retraction_over_http(self):
        base_ts = 1765300000
        records = generate_synthetic_ropeway_records(count=8, base_ts=base_ts, seed=55)
        code_rank, _ = self._request_json(
            "POST",
            "/ropeway/liners/rank",
            {
                "batch_id": "HTTP-RET-01",
                "idempotency_key": "HTTP-RET-IDEM-01",
                "rule_gen": "RG-2026.04",
                "expected_revision": 0,
                "window_start_ts": base_ts,
                "window_end_ts": base_ts + 3600,
                "records": records,
            },
        )
        self.assertEqual(code_rank, 200)
        code_l, ledger = self._request_json("GET", "/ropeway/ledger")
        self.assertEqual(code_l, 200)
        self.assertEqual(ledger["latest_checkpoint"]["revision"], 1)
        shard_id = ledger["recent_shards"][0]["shard_id"]

        code_ret, ret = self._request_json(
            "POST",
            "/ropeway/shards/retract",
            {"shard_id": shard_id, "reason": "late_station_audit"},
        )
        self.assertEqual(code_ret, 200)
        self.assertTrue(ret["retracted"])
        # Rebuild keeps the same-batch sibling stations' contribution: one logical step remains.
        self.assertEqual(ret["restored_checkpoint"]["step_count"], 1)
        self.assertEqual(ret["restored_checkpoint"]["revision"], 2)
        self.assertEqual(ret["effective"]["effective_revision"], 2)
        self.assertEqual(ret["effective"]["timing"], "new_board_effective_at_retraction_commit")
        self.assertIn(shard_id, ret["rebuild"]["excluded_shards"])

        code_l2, ledger2 = self._request_json("GET", "/ropeway/ledger")
        self.assertEqual(code_l2, 200)
        self.assertEqual(ledger2["latest_checkpoint"]["revision"], 2)
        retracted_rows = {s["shard_id"]: s for s in ledger2["recent_shards"]}
        self.assertTrue(retracted_rows[shard_id]["retracted"])

        # Consecutive withdrawal of another shard must accumulate tombstones instead of resurrecting
        # the first retracted shard via an old checkpoint restore.
        next_shard = next(
            s["shard_id"] for s in ledger2["recent_shards"]
            if s["batch_id"] == "HTTP-RET-01" and not s["retracted"]
        )
        code_ret2, ret2 = self._request_json(
            "POST", "/ropeway/shards/retract",
            {"shard_id": next_shard, "reason": "consecutive_recheck"},
        )
        self.assertEqual(code_ret2, 200, ret2)
        self.assertEqual(ret2["restored_checkpoint"]["revision"], 3)
        self.assertEqual(set(ret2["rebuild"]["excluded_shards"]), {shard_id, next_shard})

        # Repeating the same withdrawal is rejected (409) and does not append another revision.
        code_dup, dup = self._request_json(
            "POST", "/ropeway/shards/retract",
            {"shard_id": shard_id, "reason": "duplicate"},
        )
        self.assertEqual(code_dup, 409)
        self.assertEqual(dup["error"], "shard_retraction_error")
        code_l3, ledger3 = self._request_json("GET", "/ropeway/ledger")
        self.assertEqual(ledger3["latest_checkpoint"]["revision"], 3)

    def test_register_and_activate_new_rule_generation_over_http(self):
        code, created = self._request_json(
            "POST",
            "/ropeway/rules",
            {
                "rule_gen": "RG-2026.06",
                "initial_weights": [0.3, -0.2, 0.2, 0.4, -0.1, -0.2, 0.15, 0.25],
                "bias": 0.08,
                "activate": True,
            },
        )
        self.assertEqual(code, 201)
        self.assertEqual(created["rule_gen"], "RG-2026.06")
        _, health = self._request_json("GET", "/healthz")
        self.assertEqual(health["active_rule_gen"], "RG-2026.06")

    def test_cli_demo_and_fault_replay_output_valid_json(self):
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_data["command"], "demo")
        self.assertGreater(len(demo_data["top5_ranked_liners"]), 0)

        buf_replay = io.StringIO()
        with redirect_stdout(buf_replay):
            rc_replay = cli_main(["fault-replay"])
        self.assertEqual(rc_replay, 0)
        replay_data = json.loads(buf_replay.getvalue())
        self.assertTrue(replay_data["five_mode_parity"]["all_passed"])
        self.assertTrue(replay_data["ledger_checks"]["idempotent_replay_hit"])

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--grips", "120", "--batch-size", "12"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertIn("throughput", data)
        self.assertIn("p95_ms", data)
        self.assertIn("peak_kb", data)
        self.assertTrue(data["parity_passed"])


if __name__ == "__main__":
    unittest.main()
