"""Reservation contracts: how workers ask for memory without seeing the
governor (DESIGN 3.10, hazards H9/H13).

A worker about to materialize something large asks *before* allocating.
It speaks in ReservationRequests - bytes on a residency class - to a
ReservationService, and never holds the MemoryGovernor itself: in-process
composition hands it GovernorReservationService directly, the isolated
boundary relays the same requests as lease frames, and future remote
endpoints will speak the same shape over the network. Node code sees none
of this; planning happens in worker wrappers and pack-declared policies.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Generator, Mapping, Sequence
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    ExitStack,
    asynccontextmanager,
    contextmanager,
)
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol, TypeAlias, overload, runtime_checkable

from dinkster_values import Value

from .governor import MemoryGovernor, Shedder


@dataclass(frozen=True)
class ReservationRequest:
    """Bytes to hold on one residency class for one invocation's duration.

    residency uses the same keys budgets and COST_META_KEY use:
    ``"ram"``, ``"disk"``, ``"vram:cuda:0"``.

    Request incremental bytes only. Without minimum_bytes the full nbytes
    is required. Flexible callers must size allocations to granted_bytes().
    A streaming weight pool can report reusable_bytes to ask for idle
    capacity back before accepting a smaller grant. This hint never adds
    credit to the grant or changes the required allocation.
    """

    residency: str
    nbytes: int
    minimum_bytes: int | None = None
    reusable_bytes: int | None = None
    # Local observation only. A peer may trim the requester while it waits.
    current_footprint: Callable[[str], int] | None = None
    # Physical capacity survives narrowing by a preceding admission authority.
    device_capacity: int | None = None
    # Spare capacity above this working set is useful but not worth evicting peers for.
    working_set: int | None = None
    # Local identities only. Workers cannot name another process's pools on the wire.
    reusable_pools: tuple[Shedder, ...] = ()

    def __post_init__(self) -> None:
        if not self.residency:
            raise ValueError("residency must be a non-empty string")
        if type(self.nbytes) is not int or self.nbytes < 0:
            raise ValueError("nbytes must be >= 0")
        if self.minimum_bytes is not None and (
            type(self.minimum_bytes) is not int or not 0 <= self.minimum_bytes <= self.nbytes
        ):
            raise ValueError("minimum_bytes must be between zero and nbytes")
        if self.reusable_bytes is not None and (
            (self.residency != "ram" and not self.residency.startswith("vram:"))
            or type(self.reusable_bytes) is not int
            or self.reusable_bytes < 0
        ):
            raise ValueError("reusable_bytes requires a non-negative RAM or VRAM footprint")
        if self.device_capacity is not None and (
            not self.residency.startswith("vram:")
            or self.reusable_bytes is None
            or type(self.device_capacity) is not int
            or self.device_capacity <= 0
        ):
            raise ValueError("device_capacity requires a streaming GPU and positive byte count")
        if self.working_set is not None and (
            self.device_capacity is None
            or type(self.working_set) is not int
            or self.working_set < 0
        ):
            raise ValueError("working_set requires device capacity and a non-negative byte count")

    @property
    def required(self) -> int:
        return self.nbytes if self.minimum_bytes is None else self.minimum_bytes


_grants: ContextVar[dict[str, int] | None] = ContextVar("memory_grants", default=None)
_reclaimer: ContextVar[Callable[[str, int], int] | None] = ContextVar(
    "device_reclaimer", default=None
)


def device_reclaimer() -> Callable[[str, int], int] | None:
    """Capture the current lease's peer reclaim hook for a native allocator thread.

    Call with local residency and bytes needed. The result is bytes released,
    never extra grant capacity. Drop the hook when execution finishes.
    """
    return _reclaimer.get()


@overload
def granted_bytes(residency: str, *, default: int = 0) -> int: ...


@overload
def granted_bytes(residency: str, *, default: int | None) -> int | None: ...


def granted_bytes(residency: str, *, default: int | None = 0) -> int | None:
    """Return the worker-local growth allowance, or default outside a managed plan.

    A warm plan can be empty. Within a plan, an unrequested device always
    has zero extra bytes; only a direct caller may choose its own budget.
    """
    grants = _grants.get()
    return default if grants is None else grants.get(residency, 0)


@contextmanager
def invocation_grants(
    reclaim: Callable[[str, int], int] | None = None,
) -> Generator[dict[str, int]]:
    # A suspended invocation can resume with a different grant. Copied execution
    # contexts must see the same updates and lose access when the lease ends.
    grants: dict[str, int] = {}
    token = _grants.set(grants)
    hook = _reclaimer.set(reclaim)
    try:
        yield grants
    finally:
        grants.clear()
        _reclaimer.reset(hook)
        _grants.reset(token)


def merge_requests(requests: Sequence[ReservationRequest]) -> dict[str, ReservationRequest]:
    merged: dict[str, ReservationRequest] = {}
    for request in requests:
        key = request.residency
        previous = merged.get(key)
        merged[key] = (
            request
            if previous is None
            else ReservationRequest(
                key,
                previous.nbytes + request.nbytes,
                previous.required + request.required,
                # Requests sharing a device can describe the same pool.
                max(
                    (n for n in (previous.reusable_bytes, request.reusable_bytes) if n is not None),
                    default=None,
                ),
                previous.current_footprint or request.current_footprint,
                min(
                    (
                        n
                        for n in (previous.device_capacity, request.device_capacity)
                        if n is not None
                    ),
                    default=None,
                ),
                None
                if previous.working_set is None and request.working_set is None
                else (
                    (previous.working_set if previous.working_set is not None else previous.nbytes)
                    + (request.working_set if request.working_set is not None else request.nbytes)
                ),
                previous.reusable_pools + request.reusable_pools,
            )
        )
    return merged


@runtime_checkable
class InvocationView(Protocol):
    """What a reservation planner may observe: node type and envelopes.

    Deliberately narrower than the engine's Invocation (which satisfies it
    structurally): planning is pure observation of *what* will run and what
    metadata rides its inputs - never node code, schemas, or devices. Packs
    write planners against this view without depending on the engine.
    """

    @property
    def node_type(self) -> str: ...

    @property
    def inputs(self) -> Mapping[str, Value]: ...


ReservationPlanner: TypeAlias = Callable[[InvocationView], Sequence[ReservationRequest]]
"""Pack policy: what an invocation is about to materialize.

Returning () means "nothing worth reserving"; raising means the plan itself
cannot be trusted (for example an asset that declares no byte size), which
fails the invocation honestly instead of silently reserving zero.
"""


planning_holds: ContextVar[ExitStack | None] = ContextVar("planning_holds", default=None)


def hold_for_invocation[T](hold: AbstractContextManager[T]) -> T:
    """Protect storage from planning through admission and execution.

    Credit only the bytes the entered hold protects from all eviction paths.
    The worker releases it even if planning fails or admission is denied.
    """
    holds = planning_holds.get()
    if holds is None:
        raise RuntimeError("invocation holds require active reservation planning")
    return holds.enter_context(hold)


def plan_for_invocation(
    planner: ReservationPlanner, invocation: InvocationView, holds: ExitStack
) -> tuple[ReservationRequest, ...]:
    """Only the planner may acquire holds; the worker keeps them through execution."""
    token = planning_holds.set(holds)
    try:
        return tuple(planner(invocation))
    finally:
        planning_holds.reset(token)


@runtime_checkable
class ReservationService(Protocol):
    """Admission for a batch of reservation requests, held as one lease.

    With wait=False, shed available consumers but fail rather than waiting
    for outstanding leases. Use this while earlier allocations remain live.
    """

    def reserve(
        self, requests: Sequence[ReservationRequest], *, wait: bool = True
    ) -> AbstractAsyncContextManager[Mapping[str, int]]: ...


class GovernorReservationService:
    """The direct implementation: requests become governor reservations.

    Duplicate residency classes are merged before the governor admits all
    classes together. Nested batches must use
    wait=False so a later batch never waits for its caller's earlier lease.
    """

    def __init__(self, governor: MemoryGovernor, *, timeout: float | None = None) -> None:
        self._governor = governor
        self._timeout = timeout

    @asynccontextmanager
    async def reserve(
        self, requests: Sequence[ReservationRequest], *, wait: bool = True
    ) -> AsyncGenerator[Mapping[str, int]]:
        merged = merge_requests(requests)
        async with self._governor.reserve_batch(
            {k: r.nbytes for k, r in merged.items()},
            minimums={k: r.required for k, r in merged.items()},
            streaming={k: r for k, r in merged.items() if r.reusable_bytes is not None},
            timeout=self._timeout,
            wait=wait,
        ) as reservations:
            yield {r.device: r.nbytes for r in reservations}
