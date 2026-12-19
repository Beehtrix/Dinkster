"""Reservation policy for the compat pack (DESIGN 3.10).

Materializing new resources requires explicit per-node-type policy: a
generic "asset in, resource out" heuristic would misclassify converters,
inspectors, and multi-asset nodes. Input residency is different. A resident
input's envelope declares its identity and device cost, and the child-local
pool can say whether that identity is loaded, so this observable case is
generic over every invocation. Both rules run inside the worker process and
never touch node code or devices (hazards H9/H13).

Policies:

- ``dinkster.load_checkpoint``: the selected arm determines peak incremental
  load allocation. Comfy reserves ``ceil(size * 2.6)`` RAM; native reserves
  ``ceil(size * 1.5)`` RAM and zero checkpoint VRAM because it assembles on
  CPU. Stage-time native VRAM is planned from the unloaded resident input.
  An asset that declares no byte size fails planning loudly.
- resident inputs: reserve each declared ``vram:*`` cost when the pool
  cannot prove the resource is loaded. Repeated resource ids reserve once.
  An envelope with VRAM cost but no resource id also reserves (conservative),
  but cannot be deduplicated because it has no stable identity.
"""

from __future__ import annotations

import logging
import math
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from dinkster_memory import (
    BudgetExceeded,
    InvocationView,
    ReservationRequest,
    ReservationService,
    ReservationTimeout,
)
from dinkster_memory.reservations import invocation_grants, merge_requests
from dinkster_memory.resident import default_pool
from dinkster_values import COST_META_KEY, RESOURCE_ID_META_KEY, iter_value_tree

from .devices import DeviceMap

if TYPE_CHECKING:
    from .relay import MemoryRelay

CHECKPOINT_RAM_FACTOR = 2.6
"""Comfy-arm peak incremental RAM multiplier for load_checkpoint.

This planner request is peak incremental allocation during loading. It is not
the pool's resident RAM footprint, which is retained capacity for the
resident's lifetime. The Comfy arm remains at 2.6.
"""

NATIVE_CHECKPOINT_RAM_FACTOR = 1.5
"""Native-arm peak incremental RAM multiplier for load_checkpoint.

The multiplier covers native CPU assembly and per-unit residency enrollment.
Native checkpoint loading reserves no VRAM: assembly stays on CPU, and
stage-time placement is governed from resident-input metadata.
"""


class ReservationPlanError(Exception):
    """The invocation's envelopes do not carry enough to plan honestly."""


@asynccontextmanager
async def admit_requests(
    service: ReservationService | None, requests: Sequence[ReservationRequest], *, wait: bool = True
) -> AsyncGenerator[Mapping[str, int]]:
    if service is None:
        yield {key: r.nbytes for key, r in merge_requests(requests).items()}
    else:
        async with AsyncExitStack() as stack:
            # A failed probe or shedder must answer the waiting worker. Once a
            # grant has been sent, a release failure cannot turn it into a denial.
            try:
                granted = await stack.enter_async_context(service.reserve(requests, wait=wait))
            except (BudgetExceeded, ReservationTimeout):
                raise
            except Exception as exc:
                logging.getLogger(__name__).exception("Memory admission failed")
                raise ReservationPlanError(
                    f"Memory admission failed ({type(exc).__name__})"
                ) from exc
            yield granted


def worker_requests(
    wires: Sequence[Mapping[str, Any]], devices: DeviceMap | None, relay: MemoryRelay | None
) -> tuple[ReservationRequest, ...]:
    # Device identities and reusable pools belong to the parent, not the wire.
    pools = relay.worker_pools() if relay else ()
    return tuple(
        ReservationRequest(
            residency=devices.residency(str(wire["residency"]))
            if devices
            else str(wire["residency"]),
            nbytes=wire["nbytes"],
            minimum_bytes=wire.get("minimumBytes"),
            reusable_bytes=wire.get("reusableBytes"),
            device_capacity=wire.get("deviceCapacity"),
            working_set=wire.get("workingSet"),
            current_footprint=relay.worker_footprint if relay else None,
            reusable_pools=pools,
        )
        for wire in wires
    )


def grant_for_worker(grant: Mapping[str, int], devices: DeviceMap | None) -> dict[str, int]:
    if devices is None:
        return dict(grant)
    return {
        local: size
        for key, size in grant.items()
        if (local := devices.to_child_residency(key)) is not None
    }


def limit_requests(
    batch: Sequence[ReservationRequest], grant: Mapping[str, int]
) -> list[ReservationRequest]:
    """A second authority may narrow a grant, never expand it or lower its floor."""
    requests = merge_requests(batch)
    if grant.keys() != requests.keys():
        raise ReservationPlanError("grant does not match requested devices")
    limited: list[ReservationRequest] = []
    for key, request in requests.items():
        size = grant[key]
        if type(size) is not int or not request.required <= size <= request.nbytes:
            raise ReservationPlanError(f"grant outside requested range for {key}")
        limited.append(replace(request, nbytes=size))
    return limited


ConversionRelease = Callable[[], Awaitable[None]]
ConversionReservation = Callable[[Sequence[ReservationRequest]], Awaitable[ConversionRelease]]
_conversion_reservation: ContextVar[ConversionReservation | None] = ContextVar(
    "image_conversion_reservation", default=None
)


@contextmanager
def use_conversion_reservations(reserve: ConversionReservation) -> Generator[None]:
    token = _conversion_reservation.set(reserve)
    try:
        yield
    finally:
        _conversion_reservation.reset(token)


@asynccontextmanager
async def invocation_reservations(
    service: ReservationService | None, planned: Sequence[ReservationRequest] | None
) -> AsyncGenerator[None]:
    if _conversion_reservation.get() is not None:
        # The process boundary already holds the invocation lease.
        yield
        return
    async with AsyncExitStack() as leases:
        if planned is not None:
            grants = leases.enter_context(invocation_grants())
            if planned:
                grants.update(await leases.enter_async_context(admit_requests(service, planned)))

        async def reserve(requests: Sequence[ReservationRequest]) -> ConversionRelease:
            if service is None:
                raise ReservationPlanError("image storage conversion requires memory admission")
            # Earlier allocations stay live; waiting for their leases would deadlock.
            lease = AsyncExitStack()
            await lease.enter_async_context(service.reserve(requests, wait=False))
            leases.push_async_callback(lease.aclose)
            return lease.aclose

        with use_conversion_reservations(reserve):
            yield


async def reserve_image_conversion(requests: Sequence[ReservationRequest]) -> ConversionRelease:
    reserve = _conversion_reservation.get()
    if reserve is None:
        raise ReservationPlanError("image storage conversion requires an invocation reservation")
    return await reserve(requests)


def plan_reservations(invocation: InvocationView) -> Sequence[ReservationRequest]:
    requests = _input_vram_reservations(invocation)
    if invocation.node_type != "dinkster.load_checkpoint":
        return tuple(requests)
    checkpoint = invocation.inputs.get("checkpoint")
    if checkpoint is None:
        return tuple(requests)  # schema validation owns reporting the missing input
    size = checkpoint.meta.get("size")
    if not isinstance(size, int) or size <= 0:
        raise ReservationPlanError(
            "checkpoint asset declares no byte size; cannot plan a load "
            "reservation (refusing to silently reserve zero)"
        )
    factor = (
        NATIVE_CHECKPOINT_RAM_FACTOR
        if getattr(invocation, "arm", None) == "native"
        else CHECKPOINT_RAM_FACTOR
    )
    requests.append(ReservationRequest(residency="ram", nbytes=math.ceil(size * factor)))
    return tuple(requests)


def _input_vram_reservations(
    invocation: InvocationView,
) -> list[ReservationRequest]:
    pool = default_pool()
    by_resource: dict[str, dict[str, int]] = {}
    anonymous: list[dict[str, int]] = []
    for value in invocation.inputs.values():
        for envelope in iter_value_tree(value):
            declared = envelope.meta.get(COST_META_KEY)
            if not isinstance(declared, Mapping):
                continue
            vram = {
                residency: nbytes
                for residency, nbytes in cast("Mapping[object, object]", declared).items()
                if isinstance(residency, str)
                and residency.startswith("vram:")
                and isinstance(nbytes, int)
                and not isinstance(nbytes, bool)
                and nbytes > 0
            }
            if not vram:
                continue
            resource_id = envelope.meta.get(RESOURCE_ID_META_KEY)
            if not isinstance(resource_id, str):
                anonymous.append(vram)
                continue
            merged = by_resource.setdefault(resource_id, {})
            for residency, nbytes in vram.items():
                # Duplicate envelopes describe one resident. A maximum is
                # conservative against stale siblings without double-counting
                # the same device allocation.
                merged[residency] = max(merged.get(residency, 0), nbytes)

    requests: list[ReservationRequest] = []
    for resource_id, costs in by_resource.items():
        if pool.is_loaded(resource_id) is True:
            continue
        requests.extend(
            ReservationRequest(residency=residency, nbytes=nbytes)
            for residency, nbytes in costs.items()
        )
    for costs in anonymous:
        requests.extend(
            ReservationRequest(residency=residency, nbytes=nbytes)
            for residency, nbytes in costs.items()
        )
    return requests
