"""Memory telemetry, peer leases, cache maintenance, and cache exchange.

Peers coordinate admission across instances through these routes
(``peers.PeerClient``, ``cache_client.PeerCacheStore``); the frontend reads
memory status and asks for peak resets and unloads.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from aiohttp import web
from dinkster_assets import is_digest
from dinkster_memory import (
    BudgetExceeded,
    ConsumerItem,
    LeaseBroker,
    MemoryGovernor,
    ReservationTimeout,
)
from dinkster_store.http_endpoints import EndpointError, Routes

from ..app import CACHE_EXPORT_KEY, STATE_KEY, lease_wire, memory_status_payload

routes = Routes("memory")
cache_exchange = Routes("memory")
"""Peer cache exchange, installed only when the instance exports its cache."""

DEFAULT_LEASE_TTL = 60.0


def _governed(request: web.Request) -> tuple[MemoryGovernor, LeaseBroker]:
    """The coordination endpoints exist only on governed instances; a peer
    probing an ungoverned one gets a clean 409, never a pretend-yes."""
    state = request.app[STATE_KEY]
    if state.governor is None or state.leases is None:
        raise EndpointError(409, "ungoverned", "this instance runs ungoverned")
    return state.governor, state.leases


def _non_empty(name: str, value: str) -> None:
    if not value:
        raise ValueError(f"'{name}' must be a non-empty string")


def _non_negative(name: str, value: int | None) -> None:
    if value is not None and value < 0:
        raise ValueError(f"'{name}' must be a non-negative integer")


def _positive_seconds(name: str, value: float | None) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"'{name}' must be a positive number of seconds")


def _item_wire(item: ConsumerItem) -> dict[str, object]:
    wire: dict[str, object] = {
        "itemId": item.item_id,
        "displayName": item.display_name,
        "bytesByResidency": dict(item.bytes_by_residency),
    }
    if item.in_use is not None:
        wire["inUse"] = item.in_use
    if item.pages is not None:
        # Geometry travels with the data: no client hardcodes a page size.
        wire["pages"] = {
            "pageBytes": item.pages.page_bytes,
            "pageCount": item.pages.page_count,
            "flags": list(item.pages.flags),
        }
    return wire


@dataclass(frozen=True)
class StatusQuery:
    details: bool = False


@routes.get(
    "/memory/status",
    audience={"frontend", "peer"},
    capability="memory:read",
    query=StatusQuery,
)
async def status(request: web.Request, *, query: StatusQuery) -> web.Response:
    state = request.app[STATE_KEY]
    payload = memory_status_payload(state)
    # Item-level contents are opt-in (?details=1): peers polling for
    # admission stay cheap; a memory panel asks for the full picture.
    if query.details and state.governor is not None:
        payload["consumerDetails"] = {
            name: [_item_wire(item) for item in items]
            for name, items in state.governor.details().items()
        }
    return web.json_response(payload)


@dataclass(frozen=True)
class DeviceBody:
    device: str

    def __post_init__(self) -> None:
        _non_empty("device", self.device)


@routes.post(
    "/memory/reset-peak",
    audience={"frontend"},
    capability="memory:read",
    body=DeviceBody,
)
async def reset_peak(request: web.Request, *, body: DeviceBody) -> web.Response:
    governor, _ = _governed(request)
    if body.device not in governor.status():
        raise EndpointError(404, "unknown-device", "Device is not reported")
    return web.json_response(
        {"device": body.device, "peakUsedBytes": governor.reset_peak(body.device)}
    )


@dataclass(frozen=True)
class ShedBody:
    device: str
    bytes: int

    def __post_init__(self) -> None:
        _non_empty("device", self.device)
        _non_negative("bytes", self.bytes)


@routes.post("/memory/shed", audience={"peer"}, capability="memory:read", body=ShedBody)
async def shed(request: web.Request, *, body: ShedBody) -> web.Response:
    governor, _ = _governed(request)
    freed = await governor.shed(body.device, body.bytes)
    # Freed is what consumers actually gave back - possibly short. The
    # caller decides what short means; this endpoint never inflates.
    return web.json_response(
        {"device": body.device, "requestedBytes": body.bytes, "freedBytes": freed}
    )


@dataclass(frozen=True)
class FreeBody:
    request_id: str

    def __post_init__(self) -> None:
        _non_empty("requestId", self.request_id)


def _full_free_worker_complete(worker: Mapping[str, object]) -> bool:
    consumers = worker.get("consumers")
    if worker.get("status") != "complete" or not isinstance(consumers, list):
        return False
    for consumer in cast("list[object]", consumers):
        if not isinstance(consumer, Mapping):
            return False
        if cast("Mapping[str, object]", consumer).get("status") != "complete":
            return False
    return True


@routes.post("/memory/free", audience={"operator"}, capability="memory:read", body=FreeBody)
async def free(request: web.Request, *, body: FreeBody) -> web.Response:
    state = request.app[STATE_KEY]
    refusal = state.queue.begin_maintenance()
    if refusal is not None:
        return web.json_response(
            {
                "requestId": body.request_id,
                "completed": False,
                "queuePaused": state.queue.paused,
                "workers": [],
            },
            status=409,
            reason=refusal,
        )
    try:
        if state.full_free is None:
            workers: list[dict[str, object]] = []
        else:
            workers = list(await state.full_free(body.request_id))
        completed = bool(workers) and all(_full_free_worker_complete(worker) for worker in workers)
        return web.json_response(
            {
                "requestId": body.request_id,
                "completed": completed,
                "queuePaused": state.queue.paused,
                "workers": workers,
            }
        )
    finally:
        state.queue.end_maintenance()


@dataclass(frozen=True)
class ReserveBody:
    device: str
    bytes: int
    ttl_seconds: float | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        _non_empty("device", self.device)
        _non_negative("bytes", self.bytes)
        _positive_seconds("ttlSeconds", self.ttl_seconds)
        _positive_seconds("timeoutSeconds", self.timeout_seconds)


@routes.post("/memory/reserve", audience={"peer"}, capability="memory:read", body=ReserveBody)
async def reserve(request: web.Request, *, body: ReserveBody) -> web.Response:
    _, broker = _governed(request)
    try:
        lease = await broker.acquire(
            body.device,
            body.bytes,
            ttl=body.ttl_seconds or DEFAULT_LEASE_TTL,
            timeout=body.timeout_seconds,
        )
    except BudgetExceeded as exc:
        # It can never fit: no amount of waiting or shedding helps.
        raise EndpointError(507, "budget-exceeded", str(exc)) from exc
    except ReservationTimeout as exc:
        # It did not fit in time: try later, or shed and retry.
        raise EndpointError(503, "reservation-timeout", str(exc)) from exc
    return web.json_response(lease_wire(lease), status=201)


@dataclass(frozen=True)
class LeaseParams:
    lease_id: str


@dataclass(frozen=True)
class RenewBody:
    ttl_seconds: float | None = None

    def __post_init__(self) -> None:
        _positive_seconds("ttlSeconds", self.ttl_seconds)


_UNKNOWN_LEASE = "no such reservation (expired or released)"


@routes.post(
    "/memory/reserve/{leaseId}/renew",
    audience={"peer"},
    capability="memory:read",
    params=LeaseParams,
    body=RenewBody,
)
async def renew(request: web.Request, *, params: LeaseParams, body: RenewBody) -> web.Response:
    _, broker = _governed(request)
    lease = broker.renew(params.lease_id, ttl=body.ttl_seconds or DEFAULT_LEASE_TTL)
    if lease is None:
        raise EndpointError(404, "unknown-reservation", _UNKNOWN_LEASE)
    return web.json_response(lease_wire(lease))


@routes.delete(
    "/memory/reserve/{leaseId}",
    audience={"peer"},
    capability="memory:read",
    params=LeaseParams,
)
async def release(request: web.Request, *, params: LeaseParams) -> web.Response:
    _, broker = _governed(request)
    if not await broker.release(params.lease_id):
        raise EndpointError(404, "unknown-reservation", _UNKNOWN_LEASE)
    return web.Response(status=204)


@dataclass(frozen=True)
class TrimBody:
    device: str
    bytes: int | None = None
    consumers: list[str] | None = None
    items: list[str] | None = None

    def __post_init__(self) -> None:
        _non_empty("device", self.device)
        _non_negative("bytes", self.bytes)
        # Item IDs come from the detail contract (?details=1 on
        # /memory/status); "unload this model" is a trim naming its
        # consumer and its item.
        if self.items is not None and (self.consumers is None or len(self.consumers) != 1):
            raise ValueError(
                "'items' requires exactly one consumer: item IDs are meaningful only "
                "within one consumer's namespace"
            )


@routes.post("/cache/trim", audience={"frontend", "peer"}, capability="cache:read", body=TrimBody)
async def trim(request: web.Request, *, body: TrimBody) -> web.Response:
    governor, _ = _governed(request)
    # Bytes omitted means full maintenance: everything sheddable goes.
    nbytes = body.bytes if body.bytes is not None else governor.footprint(body.device)
    freed = await governor.shed(body.device, nbytes, consumers=body.consumers, items=body.items)
    return web.json_response({"device": body.device, "requestedBytes": nbytes, "freedBytes": freed})


@dataclass(frozen=True)
class EntryParams:
    key: str


@cache_exchange.get(
    "/cache/entry/{key}", audience={"peer"}, capability="cache:read", params=EntryParams
)
async def cache_entry(request: web.Request, *, params: EntryParams) -> web.Response:
    manifest = await request.app[CACHE_EXPORT_KEY].entry_wire(params.key)
    if manifest is None:
        raise EndpointError(404, "cache-miss", "cache miss")
    return web.json_response(dict(manifest))


@dataclass(frozen=True)
class BlobParams:
    digest: str

    def __post_init__(self) -> None:
        if not is_digest(self.digest):
            raise ValueError("malformed digest (expected 'blake3:<64 hex>')")


@cache_exchange.get(
    "/cache/cas/{digest}", audience={"peer"}, capability="cache:read", params=BlobParams
)
async def cache_blob(request: web.Request, *, params: BlobParams) -> web.Response:
    data = await request.app[CACHE_EXPORT_KEY].blob(params.digest)
    if data is None:
        raise EndpointError(404, "unknown-blob", "unknown blob")
    return web.Response(body=data, content_type="application/octet-stream")
