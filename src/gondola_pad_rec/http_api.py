from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .friction_scale.contracts import RuleProfileMismatchError
from .grip_manifest.contracts import ManifestValidationError
from .lift_ledger.contracts import (
    IdempotencyConflictError, RetractionRequestError,
    RevisionConflictError, ShardRetractionError,
)
from .liner_scorer.contracts import RuleGenerationLockedError
from .pipeline import BatchRankRequest, RopewayLinerPipeline

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and WAL ledger health probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/ropeway/liners/rank", "summary": "Run micro-batch reduction and anti-slip liner ranking"},
    {"method": "GET", "path": "/ropeway/ledger", "summary": "Inspect rule generations, checkpoints, and shard commits"},
    {"method": "GET", "path": "/ropeway/board", "summary": "Current effective board revision, weights, tombstones, and pending reviews"},
    {"method": "POST", "path": "/ropeway/board/query", "summary": "Read-only ranking against the currently effective board without committing"},
    {"method": "POST", "path": "/ropeway/shards/retract", "summary": "Confirm a shard withdrawal; atomically rebuild and publish the new board"},
    {"method": "POST", "path": "/ropeway/shards/retract/requests", "summary": "Open a two-phase retraction review; the current board stays in service"},
    {"method": "POST", "path": "/ropeway/shards/retract/request", "summary": "Alias of /ropeway/shards/retract/requests"},
    {"method": "GET", "path": "/ropeway/shards/retract/requests", "summary": "List retraction review requests"},
    {"method": "GET", "path": "/ropeway/retractions", "summary": "List all retraction review requests"},
    {"method": "POST", "path": "/ropeway/shards/retract/confirm", "summary": "Confirm a pending retraction review and publish the rebuilt board"},
    {"method": "POST", "path": "/ropeway/shards/retract/cancel", "summary": "Cancel a pending retraction review; board is unchanged"},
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
            if path == "/ropeway/board":
                from urllib.parse import parse_qs
                query = parse_qs(urlparse(self.path).query)
                rule_gen = query.get("rule_gen", [None])[0]
                self._send_json(HTTPStatus.OK, self.server.pipeline.board_status(rule_gen))
                return
            if path == "/ropeway/shards/retract/requests":
                from urllib.parse import parse_qs
                query = parse_qs(urlparse(self.path).query)
                status = query.get("status", [None])[0]
                self._send_json(HTTPStatus.OK, {
                    "requests": self.server.pipeline.list_retraction_requests(status),
                })
                return
            if path == "/ropeway/retractions":
                from urllib.parse import parse_qs
                query = parse_qs(urlparse(self.path).query)
                status = query.get("status", [None])[0]
                self._send_json(HTTPStatus.OK, {
                    "requests": self.server.pipeline.list_retraction_requests(status),
                })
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
            elif path == "/ropeway/board/query":
                self._handle_board_query(body)
            elif path == "/ropeway/shards/retract":
                self._handle_retract(body)
            elif path in ("/ropeway/shards/retract/requests", "/ropeway/shards/retract/request"):
                self._handle_retraction_request(body)
            elif path == "/ropeway/shards/retract/confirm":
                self._handle_retraction_confirm(body)
            elif path == "/ropeway/shards/retract/cancel":
                self._handle_retraction_cancel(body)
            elif path == "/ropeway/rules":
                self._handle_register_rule(body)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except IdempotencyConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "idempotency_conflict", "detail": str(exc)})
        except RevisionConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "revision_conflict", "detail": str(exc)})
        except ShardRetractionError as exc:
            status = HTTPStatus.NOT_FOUND if "Unknown" in str(exc) else HTTPStatus.CONFLICT
            self._send_json(status, {"error": "shard_retraction_error", "detail": str(exc)})
        except RetractionRequestError as exc:
            status = HTTPStatus.NOT_FOUND if "Unknown" in str(exc) else HTTPStatus.CONFLICT
            self._send_json(status, {"error": "retraction_review_error", "detail": str(exc)})
        except (ManifestValidationError, RuleProfileMismatchError, RuleGenerationLockedError, KeyError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "detail": str(exc)})

    def _build_rank_request(self, body: dict[str, Any]) -> BatchRankRequest:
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
        return BatchRankRequest(
            batch_id=batch_id, idempotency_key=str(body.get("idempotency_key") or batch_id).strip(),
            rule_gen=rule_gen, expected_revision=expected_rev,
            window_start_ts=int(body.get("window_start_ts", 0)),
            window_end_ts=int(body.get("window_end_ts", 4_102_444_800)),
            records=records, microbatch_size=int(body.get("microbatch_size", 8)),
            apply_update=bool(body.get("apply_update", True)), pad_to_width=bool(body.get("pad_to_width", False)),
        )

    def _handle_rank(self, body: dict[str, Any]) -> None:
        req = self._build_rank_request(body)
        self._send_json(HTTPStatus.OK, self.server.pipeline.process_rank_batch(req))

    def _handle_board_query(self, body: dict[str, Any]) -> None:
        req = self._build_rank_request(body)
        self._send_json(HTTPStatus.OK, self.server.pipeline.rank_current_board(req))

    def _handle_retract(self, body: dict[str, Any]) -> None:
        shard_id = str(body.get("shard_id") or "").strip()
        request_id = str(body.get("request_id") or "").strip() or None
        reason = str(body.get("reason") or "late_station_recheck").strip()
        from urllib.parse import parse_qs
        query = parse_qs(urlparse(self.path).query)
        qfirst = lambda key: query.get(key, [None])[0]  # noqa: E731
        wants_review = bool(
            body.get("review", False) or body.get("pending_review", False)
            or qfirst("review") in ("1", "true", "yes")
        )
        confirm_flag = body.get("confirm", body.get("confirmed", None))
        if confirm_flag is False or str(confirm_flag).lower() == "false":
            wants_review = True
        action = str(
            body.get("action") or body.get("phase") or body.get("stage")
            or qfirst("action") or qfirst("phase") or qfirst("stage") or ""
        ).strip().lower()

        if action in ("request", "create", "open") or (wants_review and action not in ("confirm", "approve", "cancel")):
            if not shard_id:
                raise ValueError("Missing required field 'shard_id'")
            self._send_json(HTTPStatus.OK, self.server.pipeline.request_shard_retraction(shard_id, reason))
            return
        if action in ("confirm", "approve") or confirm_flag is True or str(confirm_flag).lower() == "true":
            self._send_json(
                HTTPStatus.OK,
                self.server.pipeline.confirm_shard_retraction(request_id=request_id, shard_id=shard_id or None, reason=reason),
            )
            return
        if action == "cancel":
            if not request_id:
                raise ValueError("Missing required field 'request_id' for cancel")
            self._send_json(HTTPStatus.OK, self.server.pipeline.cancel_shard_retraction(request_id))
            return
        # Default: the withdrawal is already confirmed -> rebuild and publish immediately.
        if not shard_id and request_id:
            self._send_json(
                HTTPStatus.OK,
                self.server.pipeline.confirm_shard_retraction(request_id=request_id, reason=reason),
            )
            return
        if not shard_id:
            raise ValueError("Missing required field 'shard_id'")
        self._send_json(HTTPStatus.OK, self.server.pipeline.retract_station_shard(shard_id, reason))

    def _handle_retraction_request(self, body: dict[str, Any]) -> None:
        shard_id = str(body.get("shard_id") or "").strip()
        if not shard_id:
            raise ValueError("Missing required field 'shard_id'")
        reason = str(body.get("reason") or "late_station_recheck").strip()
        self._send_json(HTTPStatus.OK, self.server.pipeline.request_shard_retraction(shard_id, reason))

    def _handle_retraction_confirm(self, body: dict[str, Any]) -> None:
        request_id = str(body.get("request_id") or "").strip() or None
        shard_id = str(body.get("shard_id") or "").strip() or None
        reason = str(body.get("reason") or "").strip() or None
        self._send_json(
            HTTPStatus.OK,
            self.server.pipeline.confirm_shard_retraction(request_id=request_id, shard_id=shard_id, reason=reason),
        )

    def _handle_retraction_cancel(self, body: dict[str, Any]) -> None:
        request_id = str(body.get("request_id") or "").strip()
        if not request_id:
            raise ValueError("Missing required field 'request_id'")
        note = body.get("note")
        self._send_json(
            HTTPStatus.OK,
            self.server.pipeline.cancel_shard_retraction(request_id, note=str(note) if note is not None else None),
        )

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
