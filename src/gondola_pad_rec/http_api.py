from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .friction_scale.contracts import RuleProfileMismatchError
from .grip_manifest.contracts import ManifestValidationError
from .lift_ledger.contracts import RevisionConflictError, ShardRetractionError
from .liner_scorer.contracts import RuleGenerationLockedError
from .pipeline import BatchRankRequest, RopewayLinerPipeline

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and WAL ledger health probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/ropeway/liners/rank", "summary": "Run micro-batch reduction and anti-slip liner ranking"},
    {"method": "GET", "path": "/ropeway/ledger", "summary": "Inspect rule generations, checkpoints, and shard commits"},
    {"method": "POST", "path": "/ropeway/shards/retract", "summary": "Retract a late station shard and rollback checkpoint"},
    {"method": "POST", "path": "/ropeway/rules", "summary": "Register or activate a safety matching rule generation"},
)


class RopewayHTTPServer(ThreadingHTTPServer):
    """Multi-threaded standard library HTTP server hosting the gondola_pad_rec pipeline."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: RopewayLinerPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, RopewayRequestHandler)


class RopewayRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler exposing ropeway liner ranking, ledger inspection, and shard retraction."""

    server: RopewayHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/healthz":
                active_gen = self.server.pipeline.ledger.get_active_rule_gen()
                ckpt = self.server.pipeline.ledger.get_latest_checkpoint(active_gen)
                self._send_json(HTTPStatus.OK, {
                    "status": "ok", "service": "gondola_pad_rec", "active_rule_gen": active_gen,
                    "revision": ckpt.revision, "journal_mode": self.server.pipeline.ledger.journal_mode(),
                })
                return
            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"service": "gondola_pad_rec", "routes": list(REGISTERED_ROUTES)})
                return
            if path == "/ropeway/ledger":
                self._send_json(HTTPStatus.OK, self.server.pipeline.ledger.ledger_overview())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "detail": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
            return
        try:
            if path == "/ropeway/liners/rank":
                self._handle_rank(body)
            elif path == "/ropeway/shards/retract":
                self._handle_retract(body)
            elif path == "/ropeway/rules":
                self._handle_register_rule(body)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except RevisionConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "revision_conflict", "detail": str(exc)})
        except ShardRetractionError as exc:
            status = HTTPStatus.NOT_FOUND if "Unknown" in str(exc) else HTTPStatus.CONFLICT
            self._send_json(status, {"error": "shard_retraction_error", "detail": str(exc)})
        except (ManifestValidationError, RuleProfileMismatchError, RuleGenerationLockedError, KeyError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "detail": str(exc)})

    def _handle_rank(self, body: dict[str, Any]) -> None:
        batch_id = str(body.get("batch_id") or "").strip()
        if not batch_id:
            raise ValueError("Missing required field 'batch_id'")
        rule_gen = str(body.get("rule_gen") or self.server.pipeline.ledger.get_active_rule_gen()).strip()
        expected_rev = (
            int(body["expected_revision"])
            if body.get("expected_revision") is not None
            else self.server.pipeline.ledger.get_latest_checkpoint(rule_gen).revision
        )
        records = body.get("records")
        if not isinstance(records, list):
            raise ValueError("'records' must be a JSON array")
        req = BatchRankRequest(
            batch_id=batch_id, idempotency_key=str(body.get("idempotency_key") or batch_id).strip(),
            rule_gen=rule_gen, expected_revision=expected_rev,
            window_start_ts=int(body.get("window_start_ts", 0)),
            window_end_ts=int(body.get("window_end_ts", 4_102_444_800)),
            records=records, microbatch_size=int(body.get("microbatch_size", 8)),
            apply_update=bool(body.get("apply_update", True)), pad_to_width=bool(body.get("pad_to_width", False)),
        )
        self._send_json(HTTPStatus.OK, self.server.pipeline.process_rank_batch(req))

    def _handle_retract(self, body: dict[str, Any]) -> None:
        shard_id = str(body.get("shard_id") or "").strip()
        if not shard_id:
            raise ValueError("Missing required field 'shard_id'")
        reason = str(body.get("reason") or "late_station_recheck").strip()
        self._send_json(HTTPStatus.OK, self.server.pipeline.retract_station_shard(shard_id, reason))

    def _handle_register_rule(self, body: dict[str, Any]) -> None:
        rule_gen = str(body.get("rule_gen") or "").strip()
        if not rule_gen:
            raise ValueError("Missing required field 'rule_gen'")
        res = self.server.pipeline.register_rule_generation(
            rule_gen=rule_gen, initial_weights=body.get("initial_weights"),
            bias=float(body.get("bias", 0.12)), activate=bool(body.get("activate", True)),
            means=body.get("means"), stds=body.get("stds"),
        )
        self._send_json(HTTPStatus.CREATED, res)


def create_server(host: str, port: int, db_path: str = ":memory:") -> RopewayHTTPServer:
    return RopewayHTTPServer((host, port), RopewayLinerPipeline(db_path=db_path))
