"""Stateless fleet ingress with SQLite-backed routing ownership."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Set
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import aiohttp
from aiohttp import WSCloseCode, WSMsgType, web
from yarl import URL

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import Authenticator, PrincipalPermissionStore, RequestAuthorizer
    from dinkster_security.machine_access import MachineAccessPolicy

from .leases import LeaseStore, LeaseStoreError
from .limits import (
    INGRESS_CLIENT_MAX_SIZE_BYTES,
    INGRESS_EVENT_FRAME_LIMIT_BYTES,
    INGRESS_EVENT_QUEUE_LIMIT_BYTES,
    INGRESS_JOB_SUBMISSION_LIMIT_BYTES,
)
from .security.auth import SINGLE_ENGINE_ACTIONS
from .supervisor import EngineLink, install_cors, install_host_validation


@dataclass(frozen=True)
class IngressMember:
    owner_id: str
    link: EngineLink
    authorize: RequestAuthorizer | None = None


MEMBERS_KEY: web.AppKey[Mapping[str, IngressMember]] = web.AppKey("ingress_members")
PRIMARY_KEY: web.AppKey[str] = web.AppKey("ingress_primary")
STORE_KEY: web.AppKey[LeaseStore] = web.AppKey("ingress_store")
SESSION_KEY: web.AppKey[aiohttp.ClientSession] = web.AppKey("ingress_session")
DESTINATIONS_KEY: web.RequestKey[dict[str, tuple[str, str | None]]] = web.RequestKey(
    "ingress_destinations"
)
USED_DESTINATIONS_KEY: web.RequestKey[set[str]] = web.RequestKey("ingress_used_destinations")
ADMITTED_REQUESTS_KEY: web.RequestKey[dict[str, web.Request]] = web.RequestKey("ingress_admitted")
SUBMISSION_KEY: web.RequestKey[tuple[bytes, str, str]] = web.RequestKey("ingress_submission")

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_WS_QUEUE_FRAMES = 64
_WS_HEARTBEAT = 30.0
_FANOUT_TIMEOUT = 5.0
_RECONNECT_INITIAL = 0.1
_RECONNECT_MAX = 2.0
# A handshake alone is not stability: short-lived connections retain backoff.
_RECONNECT_STABLE_AFTER = 5.0


class _FrameQueue:
    def __init__(self, max_frames: int, max_bytes: int) -> None:
        self._items: deque[tuple[bool, str | bytes, int]] = deque()
        self._max_frames = max_frames
        self._max_bytes = max_bytes
        self._used_bytes = 0
        self._changed = asyncio.Condition()

    async def put(self, binary: bool, data: str | bytes) -> None:
        size = len(data) if binary else len(cast("str", data).encode())
        async with self._changed:
            await self._changed.wait_for(
                lambda: (
                    len(self._items) < self._max_frames
                    and self._used_bytes + size <= self._max_bytes
                )
            )
            self._items.append((binary, data, size))
            self._used_bytes += size
            self._changed.notify_all()

    async def get(self) -> tuple[bool, str | bytes]:
        async with self._changed:
            await self._changed.wait_for(self._items.__len__)
            binary, data, size = self._items.popleft()
            self._used_bytes -= size
            self._changed.notify_all()
            return binary, data


def _not_ready(member: IngressMember) -> web.Response:
    return web.json_response(
        {"error": "engine-not-ready", "engine": member.owner_id, "state": member.link.state},
        status=503,
    )


def _owner_unavailable(owner: str) -> web.Response:
    return web.json_response(
        {"error": "engine-not-ready", "engine": owner, "state": "not-configured"},
        status=503,
    )


def _member_or_response(request: web.Request, owner: str) -> IngressMember | web.Response:
    member = request.app[MEMBERS_KEY].get(owner)
    if member is None:
        return _owner_unavailable(owner)
    if member.link.state != "ready":
        return _not_ready(member)
    return member


def _destination(request: web.Request, owner: str) -> str:
    captured = request[DESTINATIONS_KEY][owner]
    link = request.app[MEMBERS_KEY][owner].link
    if (link.base_url, link.instance) != captured:
        raise web.HTTPConflict(text="ingress destination changed during request")
    request[USED_DESTINATIONS_KEY].add(owner)
    return captured[0]


def _check_destinations(request: web.Request) -> None:
    for owner in request[USED_DESTINATIONS_KEY]:
        _destination(request, owner)


async def _request_headers(
    request: web.Request, owner: str, *, target: str | None = None
) -> dict[str, str]:
    from dinkster_security.auth import forwarding_headers

    _destination(request, owner)
    contexts = request.get(ADMITTED_REQUESTS_KEY)
    if contexts is not None and owner not in contexts:
        raise web.HTTPConflict(text="ingress owner changed during admission")
    hop_by_hop = _hop_by_hop_names(request.headers.items())
    headers = await forwarding_headers(
        contexts[owner] if contexts is not None else request, target=target
    )
    _destination(request, owner)
    return {name: value for name, value in headers.items() if not _is_hop_by_hop(name, hop_by_hop)}


async def _require_current_authority(request: web.Request) -> None:
    from dinkster_security.auth import require_current_forwarding_authority

    contexts = request.get(ADMITTED_REQUESTS_KEY)
    for context in contexts.values() if contexts is not None else (request,):
        await require_current_forwarding_authority(context)
    _check_destinations(request)


def _hop_by_hop_names(headers: Iterable[tuple[str, str]]) -> frozenset[str]:
    names = set(_HOP_BY_HOP)
    for name, value in headers:
        if name.lower() == "connection":
            names.update(token.strip().lower() for token in value.split(",") if token.strip())
    return frozenset(names)


def _is_hop_by_hop(name: str, names: Set[str]) -> bool:
    lowered = name.lower()
    return lowered in names or lowered.startswith("proxy-")


def _reconnect_delay(delay: float) -> float:
    return min(_RECONNECT_MAX, delay * random.uniform(0.8, 1.2))


async def _read_bounded(content: aiohttp.StreamReader, limit: int) -> bytes | None:
    body = bytearray()
    async for chunk in content.iter_chunked(64 * 1024):
        body.extend(chunk)
        if len(body) > limit:
            return None
    return bytes(body)


async def _forward(request: web.Request, owner: str) -> web.StreamResponse:
    found = _member_or_response(request, owner)
    if isinstance(found, web.Response):
        return found
    member = found
    response: web.StreamResponse | None = None
    try:
        async with request.app[SESSION_KEY].request(
            request.method,
            URL(_destination(request, owner) + request.rel_url.raw_path_qs, encoded=True),
            headers=await _request_headers(request, owner),
            data=request.content if request.body_exists else None,
            allow_redirects=False,
        ) as upstream:
            response = web.StreamResponse(status=upstream.status)
            hop_by_hop = _hop_by_hop_names(upstream.headers.items())
            for name, value in upstream.headers.items():
                if name.lower() != "content-length" and not _is_hop_by_hop(name, hop_by_hop):
                    response.headers.add(name, value)
            await _require_current_authority(request)
            await response.prepare(request)
            async for chunk in upstream.content.iter_chunked(64 * 1024):
                await _require_current_authority(request)
                await response.write(chunk)
            await response.write_eof()
            return response
    except (TimeoutError, aiohttp.ClientError, ConnectionResetError, web.HTTPException) as exc:
        if response is not None and response.prepared:
            response.force_close()
            if request.transport is not None:
                request.transport.close()
            return response
        if isinstance(exc, web.HTTPException):
            raise
        return _not_ready(member)


async def _forward_submit(request: web.Request, owner: str, body: bytes) -> web.Response:
    found = _member_or_response(request, owner)
    if isinstance(found, web.Response):
        return found
    member = found
    try:
        async with request.app[SESSION_KEY].request(
            request.method,
            URL(_destination(request, owner) + request.rel_url.raw_path_qs, encoded=True),
            headers=await _request_headers(request, owner),
            data=body,
            allow_redirects=False,
        ) as upstream:
            response_body = await _read_bounded(
                upstream.content, INGRESS_JOB_SUBMISSION_LIMIT_BYTES
            )
            if response_body is None:
                return web.json_response({"error": "accepted-body-too-large"}, status=502)
            response = web.Response(body=response_body, status=upstream.status)
            hop_by_hop = _hop_by_hop_names(upstream.headers.items())
            for name, value in upstream.headers.items():
                if name.lower() != "content-length" and not _is_hop_by_hop(name, hop_by_hop):
                    response.headers.add(name, value)
            return response
    except (TimeoutError, aiohttp.ClientError):
        return _not_ready(member)


async def _submission(request: web.Request) -> tuple[bytes, str, str] | web.Response:
    if SUBMISSION_KEY in request:
        return request[SUBMISSION_KEY]
    try:
        raw = await _read_bounded(request.content, INGRESS_JOB_SUBMISSION_LIMIT_BYTES)
        if raw is None:
            return web.json_response({"error": "job-body-too-large"}, status=413)
        value: object = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError
        body = cast("dict[str, object]", value)
        client_id, job_id = body["clientId"], body["jobId"]
        if not isinstance(client_id, str) or not isinstance(job_id, str):
            raise ValueError
    except (ValueError, KeyError, json.JSONDecodeError):
        return web.json_response({"error": "invalid-job-key"}, status=400)
    request[SUBMISSION_KEY] = (raw, client_id, job_id)
    return request[SUBMISSION_KEY]


async def _submit(request: web.Request) -> web.Response:
    submission = await _submission(request)
    if isinstance(submission, web.Response):
        return submission
    raw, client_id, job_id = submission
    await _require_current_authority(request)
    contexts = request.get(ADMITTED_REQUESTS_KEY)
    candidate = next(iter(contexts)) if contexts is not None else request.app[PRIMARY_KEY]
    owner = await request.app[STORE_KEY].claim_key("default", client_id, job_id, candidate)
    response = await _forward_submit(request, owner, raw)
    if response.status == 202:
        try:
            value = json.loads(cast("bytes", response.body))
            if not isinstance(value, dict):
                raise ValueError
            wire = cast("dict[str, object]", value)
            if wire.get("clientId") != client_id or wire.get("jobId") != job_id:
                raise ValueError
            job_ref = wire["jobRef"]
            if not isinstance(job_ref, str) or not job_ref:
                raise ValueError
            await _require_current_authority(request)
            await request.app[STORE_KEY].record_job(job_ref, owner)
        except LeaseStoreError:
            return web.json_response({"error": "ownership-store-unavailable"}, status=503)
        except (ValueError, KeyError, UnicodeDecodeError, json.JSONDecodeError, RuntimeError):
            return web.json_response({"error": "ownership-persistence-failed"}, status=502)
    return response


async def _by_key(request: web.Request) -> web.StreamResponse:
    owner = await request.app[STORE_KEY].lookup_key(
        "default", request.match_info["client_id"], request.match_info["job_id"]
    )
    if owner is None:
        return web.json_response({"error": "no-such-job"}, status=404)
    return await _forward(request, owner)


async def _value_by_key(request: web.Request) -> web.StreamResponse:
    client_id = request.query.get("clientId")
    job_id = request.query.get("jobId")
    if client_id is None or job_id is None:
        return web.json_response({"error": "invalid-job-key"}, status=400)
    owner = await request.app[STORE_KEY].lookup_key("default", client_id, job_id)
    if owner is None:
        return web.json_response({"error": "no-such-job"}, status=404)
    return await _forward(request, owner)


async def _by_ref(request: web.Request, *, legacy_fallback: bool = False) -> web.StreamResponse:
    ref = request.match_info["job_ref"]
    owner = await request.app[STORE_KEY].lookup_job(ref)
    if owner is None and legacy_fallback:
        # Preserve the engine's literal-route fallback for clientId="by-ref".
        owner = await request.app[STORE_KEY].lookup_key("default", "by-ref", ref)
    if owner is None:
        return web.json_response({"error": "no-such-job"}, status=404)
    return await _forward(request, owner)


async def _by_ref_status(request: web.Request) -> web.StreamResponse:
    return await _by_ref(request, legacy_fallback=True)


async def _by_ref_assignment(request: web.Request) -> web.StreamResponse:
    return await _by_ref(request)


@web.middleware
async def _ownership_errors(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    try:
        return await handler(request)
    except LeaseStoreError:
        return web.json_response({"error": "ownership-store-unavailable"}, status=503)


async def _primary(request: web.Request) -> web.StreamResponse:
    return await _forward(request, request.app[PRIMARY_KEY])


async def _aggregate(request: web.Request) -> web.Response:
    async def fetch(
        owner: str, member: IngressMember
    ) -> tuple[dict[str, object] | None, dict[str, str] | None]:
        if member.link.state != "ready":
            return None, {"engine": owner, "state": member.link.state}
        try:
            async with asyncio.timeout(_FANOUT_TIMEOUT):
                async with request.app[SESSION_KEY].get(
                    URL(_destination(request, owner) + request.rel_url.raw_path_qs, encoded=True),
                    headers=await _request_headers(request, owner),
                    allow_redirects=False,
                ) as response:
                    if response.status != 200:
                        return None, {"engine": owner, "state": f"http-{response.status}"}
                    value: object = await response.json()
                    if not isinstance(value, dict):
                        raise ValueError
                    body = cast("dict[str, object]", value)
                    if not _valid_aggregate(request.path, body):
                        raise ValueError
                    return body, None
        except (TimeoutError, aiohttp.ClientError, ValueError):
            return None, {"engine": owner, "state": "unreachable"}

    members = request.app[MEMBERS_KEY].items()
    results = await asyncio.gather(*(fetch(owner, member) for owner, member in members))
    bodies = [body for body, _ in results if body is not None]
    failures = [failure for _, failure in results if failure is not None]
    if failures:
        return web.json_response({"error": "fleet-incomplete", "members": failures}, status=503)
    if request.path == "/api/jobs":
        jobs = [
            job for body in bodies for job in cast("list[dict[str, object]]", body.get("jobs", []))
        ]
        jobs.sort(
            key=lambda job: (
                cast("float", job["submittedAt"]),
                cast("str", job["jobRef"]),
            )
        )
        return web.json_response({"jobs": jobs})
    queued = [job for body in bodies for job in cast("list[object]", body["queued"])]
    running = [job for body in bodies for job in cast("list[object]", body.get("running", []))]
    return web.json_response(
        {
            "queued": queued,
            "running": running,
            "maxRunningJobs": sum(cast("int", body["maxRunningJobs"]) for body in bodies),
            "paused": all(cast("bool", body["paused"]) for body in bodies),
        }
    )


def _history_bound(request: web.Request) -> dict[str, str]:
    return {
        "s": request.query.get("scope", ""),
        "c": request.query.get("clientId", ""),
        "d": request.query.get("sourceDocument", ""),
        "t": request.query.get("state", ""),
    }


def _encode_history_cursor(bound: Mapping[str, str], after: tuple[float, str]) -> str:
    payload = json.dumps({"b": dict(bound), "m": after[0], "i": after[1]})
    return base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")


def _decode_history_cursor(cursor: str, bound: Mapping[str, str]) -> tuple[float, str]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        value: object = json.loads(base64.urlsafe_b64decode(padded))
        if not isinstance(value, dict):
            raise TypeError
        data = cast("dict[str, object]", value)
        cursor_bound = data["b"]
        if not isinstance(cursor_bound, dict):
            raise TypeError
        entries = cast("dict[object, object]", cursor_bound).items()
        if {str(key): str(item) for key, item in entries} != dict(bound):
            raise ValueError("query mismatch")
        return float(cast("float | str", data["m"])), str(data["i"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError, binascii.Error) as exc:
        raise ValueError("malformed cursor") from exc


async def _history_member_page(
    request: web.Request,
    member: IngressMember,
    after: tuple[float, str] | None,
    wanted: int,
) -> list[dict[str, object]]:
    params = dict(request.query)
    params.pop("cursor", None)
    params["limit"] = str(min(200, wanted))
    records: list[dict[str, object]] = []
    upstream_cursor: str | None = None
    while len(records) < wanted:
        if upstream_cursor is None:
            params.pop("cursor", None)
        else:
            params["cursor"] = upstream_cursor
        url = URL(_destination(request, member.owner_id) + "/api/history").with_query(params)
        async with request.app[SESSION_KEY].get(
            url,
            headers=await _request_headers(request, member.owner_id, target=url.raw_path_qs),
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                raise ValueError(f"http-{response.status}")
            value: object = await response.json()
        if not isinstance(value, dict):
            raise ValueError("malformed")
        body = cast("dict[str, object]", value)
        page = body.get("records")
        if not isinstance(page, list) or not all(
            _valid_job_row(item, "finishedAt") for item in cast("list[object]", page)
        ):
            raise ValueError("malformed")
        for item in cast("list[dict[str, object]]", page):
            key = (cast("float", item["finishedAt"]), cast("str", item["jobRef"]))
            if after is None or key < after:
                records.append(item)
                if len(records) == wanted:
                    break
        next_cursor = body.get("cursor")
        if next_cursor is None:
            break
        if not isinstance(next_cursor, str) or next_cursor == upstream_cursor:
            raise ValueError("malformed")
        upstream_cursor = next_cursor
    return records


async def _history(request: web.Request) -> web.Response:
    scope = request.query.get("scope")
    if scope is None or not scope.strip():
        return web.json_response({"error": "scope is required (single-user: 'local')"}, status=400)
    try:
        limit = min(200, max(1, int(request.query.get("limit", "50"))))
    except ValueError:
        return web.json_response({"error": "limit must be an integer"}, status=400)
    bound = _history_bound(request)
    bound["s"] = scope.strip()
    try:
        after = (
            _decode_history_cursor(request.query["cursor"], bound)
            if "cursor" in request.query
            else None
        )
    except ValueError:
        return web.json_response({"error": "malformed cursor"}, status=400)

    async def fetch(
        owner: str, member: IngressMember
    ) -> tuple[list[dict[str, object]], dict[str, str] | None]:
        if member.link.state != "ready":
            return [], {"engine": owner, "state": member.link.state}
        try:
            async with asyncio.timeout(_FANOUT_TIMEOUT):
                return await _history_member_page(request, member, after, limit + 1), None
        except (TimeoutError, aiohttp.ClientError, ValueError):
            return [], {"engine": owner, "state": "unreachable"}

    results = await asyncio.gather(
        *(fetch(owner, member) for owner, member in request.app[MEMBERS_KEY].items())
    )
    records = [record for member_records, _ in results for record in member_records]
    failures = [failure for _, failure in results if failure is not None]
    if failures:
        return web.json_response({"error": "fleet-incomplete", "members": failures}, status=503)
    records.sort(
        key=lambda record: (
            cast("float", record["finishedAt"]),
            cast("str", record["jobRef"]),
        ),
        reverse=True,
    )
    wire: dict[str, object] = {"records": records[:limit]}
    if len(records) > limit:
        last = records[limit - 1]
        wire["cursor"] = _encode_history_cursor(
            bound, (cast("float", last["finishedAt"]), cast("str", last["jobRef"]))
        )
    return web.json_response(wire)


def _valid_job_row(item: object, timestamp: str) -> bool:
    if not isinstance(item, dict):
        return False
    row = cast("dict[str, object]", item)
    submitted = row.get(timestamp)
    return (
        isinstance(submitted, (int, float))
        and not isinstance(submitted, bool)
        and isinstance(row.get("jobRef"), str)
    )


def _valid_aggregate(path: str, value: dict[str, object]) -> bool:
    if path == "/api/jobs":
        return isinstance(value.get("jobs"), list) and all(
            _valid_job_row(item, "submittedAt") for item in cast("list[object]", value["jobs"])
        )
    return (
        isinstance(value.get("queued"), list)
        and isinstance(value.get("running"), list)
        and isinstance(value.get("maxRunningJobs"), int)
        and not isinstance(value.get("maxRunningJobs"), bool)
        and isinstance(value.get("paused"), bool)
    )


async def _health(request: web.Request) -> web.Response:
    members = {
        name: {"state": member.link.state} for name, member in request.app[MEMBERS_KEY].items()
    }
    ready = all(member.link.state == "ready" for member in request.app[MEMBERS_KEY].values())
    return web.json_response(
        {"ok": ready, "state": "ready" if ready else "degraded", "members": members},
        status=200 if ready else 503,
    )


def _correlated(data: str | bytes, binary: bool) -> bool:
    try:
        raw = data
        if binary:
            payload = cast("bytes", raw)
            if len(payload) < 4:
                return False
            length = int.from_bytes(payload[:4], "big")
            raw = payload[4 : 4 + length].decode()
        value: object = json.loads(cast("str", raw))
        if not isinstance(value, dict):
            return False
        fields = cast("dict[object, object]", value)
        return isinstance(fields.get("jobRef"), str)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False


async def _events(request: web.Request) -> web.WebSocketResponse:
    downstream = web.WebSocketResponse(heartbeat=_WS_HEARTBEAT)
    await downstream.prepare(request)
    queue = _FrameQueue(_WS_QUEUE_FRAMES, INGRESS_EVENT_QUEUE_LIMIT_BYTES)
    target = (
        request.rel_url.without_query_params("ticket").raw_path_qs
        if ADMITTED_REQUESTS_KEY in request
        else request.rel_url.raw_path_qs
    )

    async def reader(name: str, member: IngressMember) -> None:
        delay = 0.1
        while not downstream.closed:
            if member.link.state != "ready":
                await asyncio.sleep(_reconnect_delay(delay))
                delay = min(delay * 2, _RECONNECT_MAX)
                continue
            try:
                url = (
                    _destination(request, name)
                    .replace("http://", "ws://")
                    .replace("https://", "wss://")
                )
                async with request.app[SESSION_KEY].ws_connect(
                    URL(url + target, encoded=True),
                    headers={
                        header: value
                        for header, value in (
                            await _request_headers(request, name, target=target)
                        ).items()
                        if not header.lower().startswith("sec-websocket-")
                    },
                    max_msg_size=INGRESS_EVENT_FRAME_LIMIT_BYTES,
                ) as upstream:
                    connected_at = time.monotonic()
                    async for message in upstream:
                        if message.type == WSMsgType.ERROR:
                            error = upstream.exception()
                            if (
                                isinstance(error, aiohttp.WebSocketError)
                                and error.code == WSCloseCode.MESSAGE_TOO_BIG
                            ):
                                await downstream.close(
                                    code=WSCloseCode.MESSAGE_TOO_BIG,
                                    message=b"upstream websocket frame exceeds limit",
                                )
                                return
                            break
                        if message.type not in {WSMsgType.TEXT, WSMsgType.BINARY}:
                            continue
                        binary = message.type == WSMsgType.BINARY
                        if name == request.app[PRIMARY_KEY] or _correlated(message.data, binary):
                            await queue.put(binary, message.data)
                    if upstream.close_code == WSCloseCode.MESSAGE_TOO_BIG:
                        await downstream.close(
                            code=WSCloseCode.MESSAGE_TOO_BIG,
                            message=b"upstream websocket frame exceeds limit",
                        )
                        return
                if time.monotonic() - connected_at >= _RECONNECT_STABLE_AFTER:
                    delay = _RECONNECT_INITIAL
            except web.HTTPConflict:
                await downstream.close(code=WSCloseCode.POLICY_VIOLATION)
                return
            except (TimeoutError, aiohttp.ClientError):
                pass
            await asyncio.sleep(_reconnect_delay(delay))
            delay = min(delay * 2, _RECONNECT_MAX)

    async def writer() -> None:
        while not downstream.closed:
            binary, data = await queue.get()
            try:
                await _require_current_authority(request)
            except web.HTTPException:
                await downstream.close(code=WSCloseCode.POLICY_VIOLATION)
                return
            if binary:
                await downstream.send_bytes(cast("bytes", data))
            else:
                await downstream.send_str(cast("str", data))

    async def watch_destinations() -> None:
        while not downstream.closed:
            try:
                _check_destinations(request)
            except web.HTTPConflict:
                await downstream.close(code=WSCloseCode.POLICY_VIOLATION)
                return
            await asyncio.sleep(1)

    tasks = [
        asyncio.create_task(reader(name, member))
        for name, member in request.app[MEMBERS_KEY].items()
    ]
    tasks.append(asyncio.create_task(writer()))
    tasks.append(asyncio.create_task(watch_destinations()))
    try:
        async for _ in downstream:
            pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return downstream


async def _status(request: web.Request) -> web.Response:
    return web.json_response({"protocol": 1, "state": "ready", "role": "ingress"})


async def _unknown_supervisor(request: web.Request) -> web.Response:
    return web.json_response({"error": "unknown-supervisor-path"}, status=404)


async def _session(app: web.Application):  # type: ignore[no-untyped-def]
    app[SESSION_KEY] = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, connect=_FANOUT_TIMEOUT),
        auto_decompress=False,
    )
    yield
    await app[SESSION_KEY].close()


async def _native_ws_ticket(request: web.Request) -> web.Response:
    from dinkster_security.auth import handle_ws_ticket

    tickets: dict[str, str] = {}
    expiry: int | None = None
    for owner, context in request[ADMITTED_REQUESTS_KEY].items():
        response = await handle_ws_ticket(context)
        if response.status != 200:
            return response
        body = json.loads(response.text or "")
        tickets[owner] = body["ticket"]
        lifetime = int(body["expiresInSeconds"])
        expiry = lifetime if expiry is None else min(expiry, lifetime)
    ticket = "ingress." + base64.urlsafe_b64encode(json.dumps(tickets).encode()).decode()
    return web.json_response({"ticket": ticket, "expiresInSeconds": expiry})


async def _native_destinations(request: web.Request) -> list[str] | web.Response:
    handler = request.match_info.handler
    store = request.app[STORE_KEY]
    owner: str | None = None
    if handler in {_aggregate, _history, _events, _health, _native_ws_ticket}:
        return list(request.app[MEMBERS_KEY])
    if handler is _submit:
        submission = await _submission(request)
        if isinstance(submission, web.Response):
            return submission
        _, client_id, job_id = submission
        owner = await store.lookup_key("default", client_id, job_id)
    elif handler is _by_key:
        owner = await store.lookup_key(
            "default", request.match_info["client_id"], request.match_info["job_id"]
        )
    elif handler is _value_by_key:
        client_id, job_id = request.query.get("clientId"), request.query.get("jobId")
        if client_id is not None and job_id is not None:
            owner = await store.lookup_key("default", client_id, job_id)
    elif handler in {_by_ref_status, _by_ref_assignment}:
        ref = request.match_info["job_ref"]
        owner = await store.lookup_job(ref)
        if owner is None and handler is _by_ref_status:
            owner = await store.lookup_key("default", "by-ref", ref)
    return [owner if owner is not None else request.app[PRIMARY_KEY]]


@web.middleware
async def _native_admission(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    from dinkster_security.auth import REQUEST_LIFETIME_KEY

    lifetime = asyncio.current_task()
    assert lifetime is not None
    copies = {owner: request.clone() for owner in request.app[MEMBERS_KEY]}
    ticket = request.query.get("ticket", "")
    if request.match_info.handler is _events and ticket.startswith("ingress."):
        try:
            value: object = json.loads(base64.urlsafe_b64decode(ticket.removeprefix("ingress.")))
            if not isinstance(value, dict):
                raise ValueError("invalid ingress ticket")
            tickets = cast("dict[str, object]", value)
            if set(tickets) != set(copies):
                raise ValueError("ticket destinations changed")
            for owner in copies:
                member_ticket = tickets[owner]
                if not isinstance(member_ticket, str):
                    raise ValueError("invalid destination ticket")
                copies[owner] = request.clone(
                    rel_url=request.rel_url.update_query(ticket=member_ticket)
                )
        except (ValueError, TypeError, UnicodeDecodeError, binascii.Error):
            raise web.HTTPUnauthorized(text="invalid ingress ticket") from None
    selected = await _native_destinations(request)
    if isinstance(selected, web.Response):
        return selected
    for owner in selected:
        if owner not in copies:
            return _owner_unavailable(owner)
        _destination(request, owner)
    request[ADMITTED_REQUESTS_KEY] = {}
    loop = asyncio.get_running_loop()
    ready = {owner: loop.create_future() for owner in selected}
    finished: asyncio.Future[web.StreamResponse] = loop.create_future()

    async def authorize(owner: str) -> web.StreamResponse:
        context = copies[owner]
        context[REQUEST_LIFETIME_KEY] = lifetime
        authorizer = request.app[MEMBERS_KEY][owner].authorize
        assert authorizer is not None

        async def admitted(context: web.Request) -> web.StreamResponse:
            _destination(request, owner)
            request[ADMITTED_REQUESTS_KEY][owner] = context
            ready[owner].set_result(None)
            return await asyncio.shield(finished)

        return await authorizer(context, admitted)

    admissions = [asyncio.create_task(authorize(owner)) for owner in selected]
    routed: asyncio.Future[web.StreamResponse] | None = None
    try:
        while not all(signal.done() for signal in ready.values()):
            done, _ = await asyncio.wait(
                [*admissions, *(signal for signal in ready.values() if not signal.done())],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in admissions:
                if task in done:
                    return await task
        routed = asyncio.ensure_future(handler(request))
        done, _ = await asyncio.wait([routed, *admissions], return_when=asyncio.FIRST_COMPLETED)
        for task in admissions:
            if task in done:
                # An admitted stream may already have sent headers. Never append
                # an authorization error to that stream as if it were its body.
                if request.transport is not None:
                    request.transport.close()
                return await task
        response = await routed
        finished.set_result(response)
        await asyncio.gather(*admissions)
        await _require_current_authority(request)
        return response
    finally:
        tasks = [*admissions, *([routed] if routed is not None else [])]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if not finished.done():
            finished.cancel()


def create_ingress_app(
    members: Mapping[str, IngressMember],
    primary: str,
    store: LeaseStore,
    *,
    host: str = "127.0.0.1",
    allow_hosts: tuple[str, ...] = (),
    allow_origins: tuple[str, ...] = (),
    authenticator: Authenticator | None = None,
    principal_permissions: PrincipalPermissionStore | None = None,
    forward_to: Ed25519PrivateKey | None = None,
    machine_access: MachineAccessPolicy | None = None,
) -> web.Application:
    if not members or primary not in members:
        raise ValueError("ingress members must be non-empty and contain the primary")
    if any(name != member.owner_id for name, member in members.items()):
        raise ValueError("ingress member keys must match their owner ids")
    native = any(member.authorize is not None for member in members.values())
    if native and any(member.authorize is None for member in members.values()):
        raise ValueError("every ingress member must provide its native authority")

    @web.middleware
    async def single_engine_actions(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if (request.method, request.path) in SINGLE_ENGINE_ACTIONS:
            return web.json_response({"error": "single-engine-action-required"}, status=403)
        return await handler(request)

    app = web.Application(
        middlewares=[_ownership_errors, single_engine_actions],
        client_max_size=INGRESS_CLIENT_MAX_SIZE_BYTES,
    )
    app[MEMBERS_KEY], app[PRIMARY_KEY], app[STORE_KEY] = dict(members), primary, store
    app.cleanup_ctx.append(_session)
    install_host_validation(app, (host, *allow_hosts))
    install_cors(app, frozenset(allow_origins))

    @web.middleware
    async def pin_destinations(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        request[DESTINATIONS_KEY] = {
            owner: (member.link.base_url, member.link.instance)
            for owner, member in app[MEMBERS_KEY].items()
        }
        request[USED_DESTINATIONS_KEY] = set()
        response = await handler(request)
        if not response.prepared:
            _check_destinations(request)
        return response

    app.middlewares.append(pin_destinations)
    if forward_to is not None or native:

        @web.middleware
        async def browser_boundary(
            request: web.Request,
            handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
        ) -> web.StreamResponse:
            origins = request.headers.getall("Origin", [])
            if origins and (
                len(origins) != 1
                or origins[0] not in {*allow_origins, f"{request.scheme}://{request.host}"}
            ):
                return web.json_response({"error": "origin-not-allowed"}, status=403)
            return await handler(request)

        app.middlewares.append(browser_boundary)
    if native:
        app.middlewares.append(_native_admission)
        app.router.add_get("/api/principals", _primary)
        app.router.add_put("/api/principals/{principal_id}/permissions", _primary)
        app.router.add_get("/api/auth/delegations", _primary)
        app.router.add_post("/api/auth/delegations", _primary)
        app.router.add_delete("/api/auth/delegations/{delegation_id}", _primary)
        app.router.add_post("/api/auth/ws-ticket", _native_ws_ticket)
    elif authenticator is not None or forward_to is not None or machine_access is not None:
        from dinkster_security.auth import install_auth

        install_auth(
            app,
            authenticator,
            permission_store=principal_permissions,
            forward_to=forward_to,
            machine_access=machine_access,
        )
    app.router.add_get("/supervisor/status", _status)
    app.router.add_route(
        "*",
        "/supervisor/{tail:.*}",
        _unknown_supervisor,
    )
    app.router.add_post("/api/jobs", _submit)
    app.router.add_get("/api/events", _events)
    app.router.add_get("/api/jobs/by-ref/{job_ref}", _by_ref_status)
    app.router.add_delete("/api/jobs/by-ref/{job_ref}", _by_ref_status)
    app.router.add_get("/api/jobs/by-ref/{job_ref}/events", _by_ref_assignment)
    app.router.add_get("/api/jobs/{client_id}/{job_id}", _by_key)
    app.router.add_delete("/api/jobs/{client_id}/{job_id}", _by_key)
    app.router.add_get("/api/values", _value_by_key)
    app.router.add_get("/api/history/{job_ref}", _by_ref_assignment)
    app.router.add_get("/api/jobs", _aggregate)
    app.router.add_get("/api/queue", _aggregate)
    app.router.add_get("/api/history", _history)
    app.router.add_get("/api/health", _health)
    # Explicit primary-only matrix for catalog, state, and mutation surfaces.
    for prefix in (
        "nodes",
        "choices",
        "composition",
        "templates",
        "packs",
        "diagnostics",
        "assets",
        "library",
        "mounts",
        "settings",
        "memory",
        "cache",
        "queue",
    ):
        app.router.add_route("*", f"/api/{prefix}", _primary)
        app.router.add_route("*", f"/api/{prefix}/{{tail:.*}}", _primary)
    for prefix in ("assets", "memory", "cache"):
        app.router.add_route("*", f"/{prefix}", _primary)
        app.router.add_route("*", f"/{prefix}/{{tail:.*}}", _primary)
    return app
