"""MemoryGovernor: budgets are declared, costs are accounted, eviction has
one arbiter (hazard H13).

- **Devices are residency classes**: ``"ram"``, ``"disk"``,
  ``"vram:cuda:0"`` - the same keys values carry in their COST_META_KEY
  metadata, so accounting is observation of envelopes, not instrumentation
  in nodes.
- **Reservation before allocation.** A worker about to materialize
  something large asks first; the governor sheds registered consumers
  (caches, idle resource pools) or delays until the reservation fits.
  This is what makes *parallel* workflows safe on one GPU: two runs
  cannot both believe the same 4 GB is free.
- **Shedding flows through one place.** Consumers register as Shedders
  with a priority; the governor is the only thing that tells a cache to
  evict.

Streaming GPU pools share the physical capacity even without an operator
budget. RAM headroom (``RamHeadroom``, ``relieve_ram``) triggers shedding
and limits optional cache growth. Cross-instance coordination
(the /memory endpoints) is a server-layer client of exactly this object.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import (
    AsyncGenerator,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

from .details import ConsumerItem, DetailedConsumer
from .system import SystemMemorySnapshot, system_memory_snapshot

if TYPE_CHECKING:
    from .reservations import ReservationRequest

log = logging.getLogger("dinkster.memory.governor")


class BudgetExceeded(Exception):
    """The request can never fit: it exceeds the device budget outright."""


class ReservationTimeout(Exception):
    """The reservation did not fit before the caller's deadline."""


@dataclass(frozen=True)
class PressureSignal:
    """A request to free memory: which device, and how many bytes short.

    ``items`` narrows the request to specific things the consumer holds
    (stable IDs from its detail contract) - how "unload this model" is
    expressed. None means anything sheddable qualifies.

    ``running`` says which cached results a running job uses may go:
    ``"none"``, ``"large"`` (``LARGE_RESULT_BYTES`` or more), or ``"any"``.
    A result cache always sheds results no running job uses first.
    """

    device: str
    bytes_needed: int
    items: tuple[str, ...] | None = None
    running: Literal["none", "large", "any"] = "any"


GIB = 1024**3
LARGE_RESULT_BYTES = 512 * 1024**2
"""Results a running job uses at or above this size go before smaller ones."""


@dataclass(frozen=True)
class RamHeadroom:
    """Available-RAM thresholds below which cached results are shed.

    None means the host default: inactive is total RAM up to 128 GiB, active
    is a tenth of RAM clamped to 2-10 GiB."""

    active_bytes: int | None = None
    inactive_bytes: int | None = None

    def resolve(self, total_bytes: int) -> tuple[int, int]:
        """(active, inactive) bytes for a host with ``total_bytes`` of RAM."""
        active = (
            min(10 * GIB, max(2 * GIB, total_bytes // 10))
            if self.active_bytes is None
            else self.active_bytes
        )
        inactive = (
            min(128 * GIB, total_bytes) if self.inactive_bytes is None else self.inactive_bytes
        )
        return active, inactive


@dataclass(frozen=True)
class MeasuredMemory:
    """What the device itself reports: ground truth beside declared budgets.

    The two disagreeing is signal, not error - a non-Dinkster process hogging
    the GPU shows up here and nowhere in the ledger. Optional accelerator
    components preserve attribution without changing the measured-free
    admission rule.
    """

    free_bytes: int
    total_bytes: int
    driver_free_bytes: int | None = None
    allocator_reclaimable_bytes: int | None = None
    dynamic_evictable_bytes: int | None = None
    dynamic_pinned_bytes: int | None = None
    torch_allocated_bytes: int | None = None
    torch_reserved_bytes: int | None = None
    process_id: int | None = None
    process_count: int | None = None
    process_rss_bytes: int | None = None
    pinned_host_bytes: int | None = None
    gpu_utilization_percent: int | None = None
    gpu_temperature_celsius: int | None = None
    gpu_power_milliwatts: int | None = None
    gpu_power_limit_milliwatts: int | None = None
    gpu_name: str | None = None

    _COMPONENT_FIELDS = (
        ("driver_free_bytes", "driverFreeBytes"),
        ("allocator_reclaimable_bytes", "allocatorReclaimableBytes"),
        ("dynamic_evictable_bytes", "dynamicEvictableBytes"),
        ("dynamic_pinned_bytes", "dynamicPinnedBytes"),
        ("torch_allocated_bytes", "torchAllocatedBytes"),
        ("torch_reserved_bytes", "torchReservedBytes"),
        ("process_id", "processId"),
        ("process_count", "processCount"),
        ("process_rss_bytes", "processRssBytes"),
        ("pinned_host_bytes", "pinnedHostBytes"),
        ("gpu_utilization_percent", "gpuUtilizationPercent"),
        ("gpu_temperature_celsius", "gpuTemperatureCelsius"),
        ("gpu_power_milliwatts", "gpuPowerMilliwatts"),
        ("gpu_power_limit_milliwatts", "gpuPowerLimitMilliwatts"),
    )

    def to_wire(self) -> dict[str, int | str] | None:
        """Validate and encode one additive measured-memory wire value."""
        if (
            type(self.free_bytes) is not int
            or type(self.total_bytes) is not int
            or self.free_bytes < 0
            or self.total_bytes <= 0
            or self.free_bytes > self.total_bytes
        ):
            return None
        wire: dict[str, int | str] = {"freeBytes": self.free_bytes, "totalBytes": self.total_bytes}
        for attribute, name in self._COMPONENT_FIELDS:
            value = getattr(self, attribute)
            if value is None:
                continue
            if type(value) is not int or value < 0:
                return None
            wire[name] = value
        if self.gpu_name is not None:
            if type(self.gpu_name) is not str or not self.gpu_name.strip():
                return None
            wire["gpuName"] = self.gpu_name
        return wire

    @classmethod
    def from_wire(cls, value: object) -> MeasuredMemory | None:
        """Decode known fields and ignore additive fields from newer workers."""
        if not isinstance(value, Mapping):
            return None
        fields = cast("Mapping[object, object]", value)
        free = fields.get("freeBytes")
        total = fields.get("totalBytes")
        if (
            type(free) is not int
            or type(total) is not int
            or free < 0
            or total <= 0
            or free > total
        ):
            return None
        components: dict[str, int] = {}
        for attribute, name in cls._COMPONENT_FIELDS:
            if name not in fields:
                continue
            component = fields[name]
            if type(component) is not int or component < 0:
                return None
            components[attribute] = component
        name = fields.get("gpuName")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            return None
        return cls(free_bytes=free, total_bytes=total, gpu_name=name, **components)


TelemetryProbe = Callable[[str], "MeasuredMemory | None"]
"""Measure one device (residency-class key), None when unmeasurable."""


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    device: str
    nbytes: int


@runtime_checkable
class Shedder(Protocol):
    """A governed consumer of memory: something that holds bytes it could
    give back (a cache store, an idle-model pool).

    Shedders must never call ``MemoryGovernor.reserve`` from ``shed`` -
    shedding runs *inside* the admission path, and a shedder that reserves
    would wait on itself.
    """

    def footprint(self, device: str) -> int:
        """Bytes currently held on a device. Cheap; called on every admission."""
        ...

    async def shed(self, pressure: PressureSignal) -> int:
        """Free up to ``pressure.bytes_needed`` bytes; return bytes actually freed."""
        ...


@runtime_checkable
class FootprintDevices(Protocol):
    """Residency classes a consumer discovers independently of configured caps."""

    def footprint_devices(self) -> Iterable[str]: ...


@runtime_checkable
class ProcessMemoryCoverage(Protocol):
    """Devices where managed bytes may omit unmeasured process allocations."""

    def unmeasured_process_devices(self) -> Iterable[str]: ...


@dataclass
class _RegisteredShedder:
    order: int
    priority: int
    name: str
    shedder: Shedder
    results: bool
    owners: int = 1


class MemoryGovernor:
    """Per-instance arbiter of memory budgets, reservations, and shedding."""

    def __init__(
        self,
        budgets: Mapping[str, int] | None = None,
        *,
        telemetry: TelemetryProbe | None = None,
        telemetry_devices: Callable[[], Iterable[str]] | None = None,
        free_vram: Callable[[str], int | None] | None = None,
        system_memory: Callable[[], SystemMemorySnapshot] = system_memory_snapshot,
        ram_headroom: RamHeadroom | None = None,
    ) -> None:
        self._budgets: dict[str, int] = dict(budgets or {})
        for device, nbytes in self._budgets.items():
            if nbytes < 0:
                raise ValueError(f"budget for {device!r} must be >= 0")
        self._telemetry = telemetry
        # The measured device universe (e.g. ReportedTelemetry.devices):
        # status() unions these in so a measured but unbudgeted device is
        # visible without inventing a budget. Worker reports can be stale;
        # admission uses only a live local reading.
        self._telemetry_devices = telemetry_devices
        self._free_vram = free_vram
        self._system_memory = system_memory
        self._ram_headroom = ram_headroom or RamHeadroom()
        self._relieving = asyncio.Lock()
        self._reserved: dict[str, int] = {}
        self._streaming_devices: set[str] = set()
        self._device_capacities: dict[str, int] = {}
        self._pending_vram: dict[str, Reservation] = {}
        self._peaks: dict[str, int] = {}
        self._shedders: list[_RegisteredShedder] = []
        self._reserved_listeners: list[Callable[[str, int], None]] = []
        self._cond = asyncio.Condition()
        self._ids = itertools.count(1)
        self._order = itertools.count()

    # -- configuration -------------------------------------------------

    def set_budget(self, device: str, nbytes: int) -> None:
        if nbytes < 0:
            raise ValueError(f"budget for {device!r} must be >= 0")
        self._budgets[device] = nbytes

    def clear_budget(self, device: str) -> None:
        """Restore uncapped admission without discarding reservations or telemetry."""
        self._budgets.pop(device, None)

    def register_shedder(
        self, shedder: Shedder, *, priority: int = 0, name: str = "", results: bool = False
    ) -> None:
        """Lower priority sheds first: caches before idle resource pools.

        Ties shed in registration order. ``results`` marks a cache of run
        results, the only kind of consumer the RAM headroom rule sheds before
        available RAM falls under the active threshold.

        Multiple packs or overlapping generations can own the same local
        pool. Charge it once until the last owner unregisters.
        """
        for registered in self._shedders:
            if registered.shedder is shedder:
                registered.owners += 1
                return
        self._shedders.append(
            _RegisteredShedder(
                order=next(self._order),
                priority=priority,
                name=name or type(shedder).__name__,
                shedder=shedder,
                results=results,
            )
        )
        self._shedders.sort(key=lambda r: (r.priority, r.order))

    def unregister_shedder(self, shedder: Shedder) -> None:
        """Remove a consumer whose bytes are gone (a closed worker's relay
        proxies). Matches by object identity, and unknown shedders are
        ignored - unregistration runs from cleanup paths that must not
        raise over already-dead state."""
        for registered in self._shedders:
            if registered.shedder is shedder:
                registered.owners -= 1
                if not registered.owners:
                    self._shedders = [r for r in self._shedders if r is not registered]
                return

    def subscribe_reserved(self, callback: Callable[[str, int], None]) -> None:
        """Observe committed reserved-total changes outside the governor lock."""
        self._reserved_listeners.append(callback)

    def _notify_reserved(self, device: str, total: int) -> None:
        for callback in self._reserved_listeners:
            try:
                callback(device, total)
            except Exception:  # noqa: BLE001 - observers cannot break admission
                name = getattr(callback, "__qualname__", repr(callback))
                log.warning("reserved-total listener %s raised", name, exc_info=True)

    # -- accounting ----------------------------------------------------

    def reserved(self, device: str) -> int:
        return self._reserved.get(device, 0)

    def footprint(self, device: str) -> int:
        return sum(r.shedder.footprint(device) for r in self._shedders)

    def _limit(self, device: str, capacity: int | None = None) -> int | None:
        budget = self._budgets.get(device)
        if capacity is None:
            capacity = self._device_capacities.get(device)
        if capacity is None or budget is None:
            return budget if capacity is None else capacity
        return min(budget, capacity)

    def available(self, device: str) -> int | None:
        """Bytes admittable now, or None without a budget or known capacity."""
        limit = self._limit(device)
        if limit is None:
            return None
        return limit - self.reserved(device) - self.footprint(device)

    def status(self) -> dict[str, dict[str, object]]:
        """One shape for observability and the cross-instance endpoints.

        Per-device ``consumers`` names each registered shedder and its
        footprint - the names /cache/trim targets are discoverable, never
        out-of-band knowledge. ``measured`` is the device's own report
        (free/total) beside the declared view; None when no probe is
        wired or the device is unmeasurable - honest absence, never zero.
        """
        # RAM is always listed: the headroom rule governs it on every host.
        devices = set(self._budgets) | set(self._reserved) | {"ram"}
        unmeasured: dict[str, list[str]] = {}
        for registered in self._shedders:
            if isinstance(registered.shedder, FootprintDevices):
                devices.update(registered.shedder.footprint_devices())
            if isinstance(registered.shedder, ProcessMemoryCoverage):
                for key in registered.shedder.unmeasured_process_devices():
                    unmeasured.setdefault(key, []).append(registered.name)
        devices.update(unmeasured)
        if self._telemetry_devices is not None:
            try:
                devices.update(self._telemetry_devices())
            except Exception:  # noqa: BLE001 - enumeration is best-effort observability
                pass
        report: dict[str, dict[str, object]] = {}
        for device in sorted(devices):
            measured = self._measure(device)
            used = self._measured_used(measured)
            if used is not None:
                self._peaks[device] = max(self._peaks.get(device, 0), used)
            report[device] = {
                "budgetBytes": self._budgets.get(device),
                "reservedBytes": self.reserved(device),
                "consumerFootprintBytes": self.footprint(device),
                "availableBytes": self.available(device),
                "measured": measured,
                "peakUsedBytes": self._peaks.get(device) if used is not None else None,
                "consumers": {r.name: r.shedder.footprint(device) for r in self._shedders},
            }
            if device in unmeasured:
                report[device]["unmeasuredProcessConsumers"] = unmeasured[device]
        return report

    @staticmethod
    def _measured_used(measured: Mapping[str, int | str] | None) -> int | None:
        if measured is None:
            return None
        total = measured["totalBytes"]
        free = measured.get("driverFreeBytes", measured["freeBytes"])
        return max(0, total - free) if isinstance(total, int) and isinstance(free, int) else None

    def reset_peak(self, device: str) -> int | None:
        """Reset observed device usage to the current measurement, not a fake zero."""
        used = self._measured_used(self._measure(device))
        if used is None:
            self._peaks.pop(device, None)
        else:
            self._peaks[device] = used
        return used

    def _measure(self, device: str) -> dict[str, int | str] | None:
        if self._telemetry is None:
            return None
        try:
            measured = self._telemetry(device)
        except Exception:  # noqa: BLE001 - probes touch drivers; absence beats a crash
            return None
        if not isinstance(measured, MeasuredMemory):
            return None
        return measured.to_wire()

    def set_ram_headroom(self, headroom: RamHeadroom) -> None:
        """Change the RAM thresholds; the caller relieves RAM to apply them."""
        self._ram_headroom = headroom

    def ram_thresholds(self) -> tuple[int, int, SystemMemorySnapshot]:
        """(active, inactive) thresholds for this host now, and the reading."""
        snapshot = self._system_memory()
        active, inactive = self._ram_headroom.resolve(snapshot.effective_total_bytes)
        return active, inactive, snapshot

    async def relieve_ram(self, incoming: int = 0) -> int:
        """Shed until effective available RAM, less ``incoming`` bytes about to
        be allocated, meets the headroom thresholds. Returns bytes freed.

        Under the inactive threshold, result caches drop results no running
        job uses. Under the active threshold they also drop results running
        jobs use, the large ones first, and then every consumer sheds in
        priority order. Freed bytes are counted as they are reported, because
        the measured figure lags memory another process gives back."""
        if not self._shedders:
            return 0
        async with self._relieving:
            try:
                active, inactive, snapshot = self.ram_thresholds()
            except (AttributeError, OSError, RuntimeError, ValueError):
                return 0
            available = snapshot.effective_available_bytes - incoming
            freed = 0
            passes: tuple[tuple[int, Literal["none", "large", "any"], bool], ...] = (
                (inactive, "none", True),
                (active, "large", True),
                (active, "any", False),
            )
            for target, running, results in passes:
                shortfall = target - available - freed
                if shortfall > 0:
                    freed += await self._shed_ram(shortfall, running, results_only=results)
            return freed

    async def _shed_ram(
        self, nbytes: int, running: Literal["none", "large", "any"], *, results_only: bool
    ) -> int:
        freed = 0
        for registered in self._shedders:
            if freed >= nbytes:
                break
            if results_only and not registered.results:
                continue
            try:
                freed += await registered.shedder.shed(
                    PressureSignal(device="ram", bytes_needed=nbytes - freed, running=running)
                )
            except Exception:  # noqa: BLE001 - relief is best effort; the next check retries
                log.warning("consumer %s could not shed RAM", registered.name, exc_info=True)
        return freed

    def details(self) -> dict[str, Sequence[ConsumerItem]]:
        """Item-level contents per consumer, for those that expose them.

        Aggregation without interpretation: the governor never reads the
        items, it only serves them. Consumers without the detail contract
        are simply absent - their footprint number remains in status().
        """
        report: dict[str, Sequence[ConsumerItem]] = {}
        for registered in self._shedders:
            if isinstance(registered.shedder, DetailedConsumer):
                report[registered.name] = tuple(registered.shedder.details())
        return report

    # -- shedding ------------------------------------------------------

    async def shed(
        self,
        device: str,
        nbytes: int,
        *,
        consumers: Collection[str] | None = None,
        items: Collection[str] | None = None,
        exclude: tuple[Shedder, ...] = (),
    ) -> int:
        """Ask consumers, in priority order, to free ``nbytes`` on ``device``.

        ``consumers`` restricts shedding to the named shedders (how
        /cache/trim targets caches without unloading idle resource pools);
        None means everyone. ``items`` narrows further to stable item IDs
        and requires naming exactly one consumer - item IDs are one
        consumer's namespace, and a signal a consumer cannot resolve must
        free nothing, so item pressure is only ever sent to a consumer
        exposing the detail contract.

        Returns bytes actually freed, which may fall short: the caller
        (a reservation, a peer instance's /memory/shed) decides what
        falling short means.
        """
        item_tuple: tuple[str, ...] | None = None
        if items is not None:
            if consumers is None or len(consumers) != 1:
                raise ValueError(
                    "item-targeted shedding requires exactly one consumer: "
                    "item IDs are meaningful only within one consumer's "
                    "namespace"
                )
            item_tuple = tuple(items)
        remaining = nbytes
        freed_total = 0
        for registered in self._shedders:
            if remaining <= 0:
                break
            if consumers is not None and registered.name not in consumers:
                continue
            if any(registered.shedder is pool for pool in exclude):
                continue
            if item_tuple is not None and not isinstance(registered.shedder, DetailedConsumer):
                continue  # cannot resolve item IDs; must not shed instead
            freed = await registered.shedder.shed(
                PressureSignal(device=device, bytes_needed=remaining, items=item_tuple)
            )
            freed_total += freed
            remaining -= freed
        return freed_total

    # -- reservations --------------------------------------------------

    async def confirm_allocation(self, reservation: Reservation) -> None:
        """Report a fixed GPU allocation held until this reservation ends.

        A drop in driver free alone cannot identify the allocating process.
        Unconfirmed grants must still fit alongside other GPU users.
        """
        async with self._cond:
            if self._pending_vram.get(reservation.reservation_id) is not reservation:
                raise ValueError("expected a pending GPU reservation")
            del self._pending_vram[reservation.reservation_id]
            self._cond.notify_all()

    @asynccontextmanager
    async def reserve(
        self, device: str, nbytes: int, *, timeout: float | None = None
    ) -> AsyncGenerator[Reservation]:
        """Admission control for a large allocation.

        Shed consumers or wait for outstanding reservations to fit a declared
        budget. Before granting RAM, also relieve pressure as if the incoming
        bytes were already allocated. The deadline covers both operations.
        """
        async with self.reserve_batch({device: nbytes}, timeout=timeout) as reservations:
            yield reservations[0]

    @asynccontextmanager
    async def reserve_batch(
        self,
        requests: Mapping[str, int],
        *,
        minimums: Mapping[str, int] | None = None,
        streaming: Mapping[str, ReservationRequest] | None = None,
        timeout: float | None = None,
        wait: bool = True,
    ) -> AsyncGenerator[tuple[Reservation, ...]]:
        """Commit together, allowing streaming pools to reclaim idle capacity."""
        costs = dict(requests)
        floors = costs if minimums is None else dict(minimums)
        if floors.keys() != costs.keys() or any(not 0 <= floors[k] <= n for k, n in costs.items()):
            raise ValueError("reservation minimum must be between zero and the requested size")
        deadline = asyncio.timeout(timeout)
        reservations: tuple[Reservation, ...] = ()
        try:
            try:
                async with deadline:
                    reservations = await self._admit(floors, costs, wait, streaming or {})
                    for device in costs:
                        self._notify_reserved(device, self.reserved(device))
                    if streaming:
                        for reservation in reservations:
                            request = streaming.get(reservation.device)
                            if request is not None:
                                await self._prepare_stream(reservation, request)
            except TimeoutError:
                if deadline.expired():
                    raise ReservationTimeout(f"could not reserve {costs}") from None
                raise
            yield reservations
        finally:
            if reservations:
                async with self._cond:
                    self._streaming_devices.difference_update(streaming or {})
                    for reservation in reservations:
                        self._reserved[reservation.device] -= reservation.nbytes
                        self._pending_vram.pop(reservation.reservation_id, None)
                    self._cond.notify_all()
                for device in costs:
                    self._notify_reserved(device, self.reserved(device))

    def _physical_room(self, device: str) -> int | None:
        if self._free_vram is None or (free := self._free_vram(device)) is None:
            return None
        pending = sum(r.nbytes for r in self._pending_vram.values() if r.device == device)
        return free - pending

    async def _prepare_stream(self, reservation: Reservation, request: ReservationRequest) -> None:
        # External allocations can consume physical pages during admission.
        # Reclaim only for the working set without increasing the grant.
        if request.working_set is None or self._free_vram is None:
            return
        device = reservation.device
        target = min(reservation.nbytes, request.working_set)
        peers = sum(
            r.shedder.footprint(device)
            for r in self._shedders
            if not any(r.shedder is pool for pool in request.reusable_pools)
        )
        if not target or not peers:
            return
        free = self._physical_room(device)
        if free is not None and free < target:
            await self.shed(device, min(peers, target - free), exclude=request.reusable_pools)

    async def _trim_for_admission(
        self, device: str, shortfall: int, required_trim: int, request: ReservationRequest | None
    ) -> None:
        # Prefer idle peers. Only a hard deficit justifies trimming reusable pages.
        protected = request.reusable_pools if request and request.reusable_bytes else ()
        freed = await self.shed(device, shortfall, exclude=protected)
        if protected and freed < required_trim:
            await self.shed(device, required_trim - freed)

    async def _admit(
        self,
        costs: Mapping[str, int],
        preferred: Mapping[str, int],
        wait: bool,
        streaming: Mapping[str, ReservationRequest],
    ) -> tuple[Reservation, ...]:
        attempted: set[str] = set()
        check_ram = "ram" in costs
        capacities = {k: r.device_capacity for k, r in streaming.items() if r.device_capacity}
        # Even a zero-growth stream can refill its pages until release. Fixed
        # requests share the device except while a trim or stream owns it.
        streams = {k for k in streaming if k.startswith("vram:")}
        devices = streams | {k for k, n in preferred.items() if n and k.startswith("vram:")}
        while True:
            async with self._cond:
                limits: dict[str, int] = {}
                for device, size in costs.items():
                    budget = self._limit(device, capacities.get(device))
                    if budget is None:
                        continue
                    limits[device] = budget
                    if size > budget:
                        raise BudgetExceeded(
                            f"{size} bytes exceeds the {budget}-byte budget for {device!r}"
                        )
                if devices & self._streaming_devices:
                    if not wait:
                        raise ReservationTimeout(f"could not reserve {costs}: GPU in use")
                    await self._cond.wait()
                    attempted.clear()
                    check_ram = "ram" in costs
                    continue
                grants = dict(preferred)
                blocked = None
                required_trim = 0
                for device, minimum in costs.items():
                    request = streaming.get(device)
                    reserved = self.reserved(device)
                    free = preferred[device]
                    footprint = self.footprint(device)
                    if device in limits:
                        free = limits[device] - reserved - footprint
                        if device in streams:
                            # A smaller limit can invalidate even a zero-growth lease.
                            required_trim = max(0, minimum - free)
                    if (minimum or reserved) and device.startswith("vram:"):
                        physical = self._physical_room(device)
                        if physical is not None:
                            free = min(free, physical)
                    if device in limits and request is not None and preferred[device]:
                        # Reclaim once, then accept what actually became available.
                        held = request.reusable_bytes or 0
                        if request.current_footprint is not None:
                            held = min(held, request.current_footprint(device))
                        target = min(preferred[device], free + footprint - held)
                        if request.working_set is not None:
                            target = min(target, request.working_set)
                        if device not in attempted and target > max(0, free):
                            blocked = (device, max(minimum, target) - free)
                            break
                        # A cold pool cannot start on a zero grant. Wait only
                        # when a live lease can return capacity.
                        if wait and reserved and free <= 0 and not held and not minimum:
                            blocked = (device, 0)
                            break
                    if required_trim:
                        blocked = (device, required_trim)
                        break
                    if free < minimum and minimum:
                        blocked = (device, minimum - free)
                        break
                    grants[device] = min(max(0, free), preferred[device])
                if blocked is None and not check_ram:
                    if "ram" in grants and grants["ram"] > costs["ram"]:
                        # Inactive headroom governs idle cache retention and can equal all RAM.
                        try:
                            active, _, snapshot = self.ram_thresholds()
                        except (AttributeError, OSError, RuntimeError, ValueError):
                            grants["ram"] = costs["ram"]
                        else:
                            spare = (
                                snapshot.effective_available_bytes - active - self.reserved("ram")
                            )
                            # Streaming can trade idle weights for fewer reloads even
                            # without a configured RAM budget. Remeasure after shedding.
                            if "ram" in streaming and "ram" not in attempted:
                                held = streaming["ram"].reusable_bytes or 0
                                reclaim = min(grants["ram"] - spare, self.footprint("ram") - held)
                                if reclaim > 0:
                                    blocked = ("ram", reclaim)
                            grants["ram"] = max(costs["ram"], min(grants["ram"], spare))
                    if blocked is None:
                        # Warm weights outlive a streaming lease. A later fixed
                        # request must still make room on the same physical GPU.
                        self._device_capacities.update(capacities)
                        self._streaming_devices.update(streams)
                        reservations = tuple(
                            self._record(key, size) for key, size in grants.items()
                        )
                        for r in reservations:
                            if (
                                r.device.startswith("vram:")
                                and r.device not in streaming
                                and r.nbytes
                            ):
                                self._pending_vram[r.reservation_id] = r
                        return reservations
                if blocked is not None and (blocked[1] == 0 or blocked[0] in attempted):
                    device = blocked[0]
                    if not wait or not self.reserved(device):
                        raise ReservationTimeout(
                            f"could not reserve {costs[device]} bytes on {device!r}"
                        )
                    await self._cond.wait()
                    attempted.clear()
                    check_ram = "ram" in costs
                    continue
                if blocked is not None and blocked[0] in devices:
                    self._streaming_devices.add(blocked[0])
            # Consumer callbacks may suspend. Rescore the whole batch afterwards.
            if blocked is not None:
                device, shortfall = blocked
                attempted.add(device)
                try:
                    await self._trim_for_admission(
                        device,
                        shortfall,
                        required_trim,
                        streaming.get(device) if device in streams else None,
                    )
                finally:
                    if device in devices:
                        async with self._cond:
                            self._streaming_devices.remove(device)
                            self._cond.notify_all()
            else:
                await self.relieve_ram(costs["ram"])
                check_ram = False

    def _record(self, device: str, nbytes: int) -> Reservation:
        reservation = Reservation(
            reservation_id=f"r{next(self._ids)}", device=device, nbytes=nbytes
        )
        self._reserved[device] = self.reserved(device) + nbytes
        return reservation
