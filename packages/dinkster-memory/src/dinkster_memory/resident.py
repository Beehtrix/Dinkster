"""Governed process-resident values with invalidation-aware release."""

from __future__ import annotations

import itertools
import logging
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from typing import Any, cast

from dinkster_values import (
    COST_META_KEY,
    ResidencyTable,
    ResourcePins,
    resident_owners,
    resident_resource_id,
)
from dinkster_values.resident import comfy_resident_meta

from .details import ConsumerItem
from .governor import PressureSignal
from .release import (
    FullReleaseCommitResult,
    FullReleaseResult,
    ReleaseCandidate,
)
from .reservations import planning_holds

log = logging.getLogger("dinkster.memory.resident")


CostFn = Callable[[object], Mapping[str, object]]
"""Meta for a resident object; the pool reads its COST_META_KEY entry."""

UnloadFn = Callable[[object], None]
"""Backend eviction of one resident's device state (not the reference)."""

TerminalReleaseFn = Callable[[object], bool]
"""Terminal backend release before dropping the reference. True means the
callback handled unloading; False leaves the existing Comfy path in charge."""

InvalidateFn = Callable[[str], object]
"""Drop every cache entry referencing a resource id; raising aborts the
release of that resident (the return value is ignored)."""


def _declared_cost(meta: Mapping[str, object]) -> dict[str, int]:
    cost = meta.get(COST_META_KEY)
    if not isinstance(cost, Mapping):
        return {}
    return {
        residency: nbytes
        for residency, nbytes in cast("Mapping[str, object]", cost).items()
        if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes > 0
    }


class _PoolEntry:
    __slots__ = ("declared", "display_name", "last_used", "loaded", "patcher", "pooled", "park")

    def __init__(self, cost: dict[str, int]) -> None:
        self.declared = cost
        self.patcher: Any = None
        self.display_name: str | None = None
        self.pooled: Mapping[str, int] = {}
        self.park: Callable[[str], int] | None = None
        self.last_used = 0
        self.loaded = True

    def can_offload(self, device: str) -> bool:
        patcher = self.patcher
        if patcher is None or device != f"vram:{patcher.load_device}":
            return False
        # A clone can have different patches on the same backing module.
        current = getattr(patcher.model, "current_weight_patches_uuid", None)
        return (
            callable(getattr(patcher, "partially_unload", None))
            and getattr(patcher, "offload_device", None) not in (None, patcher.load_device)
            and (current is None or current == getattr(patcher, "patches_uuid", None))
        )

    @property
    def cost(self) -> dict[str, int]:
        # Match inference model_management: dynamic host pages can coexist
        # with device weights; classic offload moves the weights instead.
        if self.patcher is None:
            return self.declared
        try:
            gpu = max(0, int(self.patcher.loaded_size()))
            if getattr(self.patcher, "is_dynamic", lambda: False)():
                ram = max(0, int(self.patcher.loaded_ram_size()))
            else:
                ram = max(0, self.declared["ram"] - gpu)
        except Exception:  # noqa: BLE001 - foreign counters may be unavailable during placement
            return self.declared
        cost = {"ram": ram} if ram else {}
        if gpu:
            cost[f"vram:{self.patcher.load_device}"] = gpu
        return cost


class ResidentPool(ResidencyTable):
    """A ResidencyTable that is also a governed, detail-contract consumer.

    Registration paths pass this wherever they would pass a table; the
    codec's rid_for/get calls become admission and use-tracking for free.
    Read declared sizes once. Patcher placement counters can change between
    invocations, so read them without walking tensors or moving weights.
    """

    def __init__(
        self,
        *,
        cost_of: CostFn | None = None,
        unload: UnloadFn | None = None,
        terminal_release: TerminalReleaseFn | None = None,
    ) -> None:
        super().__init__()
        self._cost_of = cost_of
        self._unload = unload
        self._terminal_release = terminal_release
        self._entries: dict[str, _PoolEntry] = {}
        self._aliases: dict[str, str] = {}
        self._dependent_owners: dict[str, set[str]] = {}
        self._owner_dependents: dict[str, set[str]] = {}
        self._clock = itertools.count(1)
        self._invalidators: list[InvalidateFn | weakref.WeakMethod[Any]] = []
        self._pin_registries: list[weakref.ReferenceType[ResourcePins]] = []
        self._coordination_lock = threading.RLock()
        self._keyed: dict[str, str] = {}
        self._loading: dict[str, Future[object]] = {}

    def pin_for_invocation(self, key: str) -> bool:
        """After checking asset access, skip a load reservation only on a pinned hit.

        A lookup outside worker planning cannot guarantee a lifetime. Treat it
        like a miss, as with a pending load or an unloaded owner.
        """
        holds = planning_holds.get()
        if holds is None:
            return False
        with self._coordination_lock:
            rid = self._keyed.get(key)
            if rid is None:
                return False
            pending = [rid]
            seen: set[str] = set()
            pins = ResourcePins()
            while pending:
                owner = pending.pop()
                if owner in seen:
                    continue
                seen.add(owner)
                pending.extend(self._dependent_owners.get(owner, ()))
                entry = self._entries.get(owner)
                if entry is None:  # A view has only its owners' storage.
                    continue
                if not entry.loaded:
                    return False
                resource = resident_resource_id(owner)
                pins.pin(resource)
                holds.callback(pins.unpin, resource)
            self.register_pins(pins)
            return True

    def obtain[T](
        self,
        key: str,
        load: Callable[[], T],
        *,
        ram_bytes: Callable[[T], int],
    ) -> T:
        """Reuse a resident by a caller's authority-checked loading key.

        Keys include the loader purpose and all loading parameters, not cheap
        transforms applied after loading. Factories run outside the pool lock
        because backend loading may acquire mechanism locks before this lock.
        """
        with self._coordination_lock:
            rid = self._keyed.get(key)
            if rid is not None:
                return cast("T", self.get(rid))
            pending = self._loading.get(key)
            loading = pending is None
            if pending is None:
                pending = self._loading[key] = Future()
        if not loading:
            return cast("T", pending.result())
        try:
            value = load()
            nbytes = ram_bytes(value)
            if type(nbytes) is not int or nbytes < 0:
                raise ValueError("resident RAM cost must be a nonnegative integer")
            with self._coordination_lock:
                rid = self.rid_for(value)
                owner_rid = self.resource_rid_for(resident_owners(value)[0])
                self._entries[owner_rid].declared["ram"] = nbytes
                self._keyed[key] = rid
                self._loading.pop(key)
        except BaseException as exc:
            with self._coordination_lock:
                self._loading.pop(key, None)
            pending.set_exception(exc)
            raise
        pending.set_result(value)
        return value

    def register_invalidator(self, invalidate: InvalidateFn) -> None:
        """Register a holder of resident references (a cache's
        ``drop_referencing``). Release calls every invalidator before
        dropping a reference - and refuses to release if any of them
        raises, because a cache that may still hold a stub makes the
        release unsafe."""
        with self._coordination_lock:
            owner = getattr(invalidate, "__self__", None)
            if owner is None:
                self._invalidators.append(invalidate)
                return
            try:
                self._invalidators.append(weakref.WeakMethod(cast("Any", invalidate)))
            except TypeError:
                self._invalidators.append(invalidate)

    def register_pins(self, pins: ResourcePins) -> None:
        """Register a run or invocation gate without retaining it."""
        with self._coordination_lock:
            if pins in self._live_pins():
                return
            self._pin_registries.append(weakref.ref(pins))

    # -- table surface (admission and use-tracking) ----------------------

    def resource_rid_for(self, obj: object) -> str:
        with self._coordination_lock:
            rid = self.rid_for(obj)
            return self._aliases.get(rid, rid)

    def _admit(self, rid: str, obj: object) -> None:
        cost = self._read_cost(obj)
        entry = _PoolEntry(cost)
        if self._cost_of is comfy_resident_meta and cost:
            entry.display_name = f"{type(obj).__name__} (estimated)"
            patcher = getattr(obj, "patcher", obj)
            model = getattr(patcher, "model", None)
            if (
                getattr(obj, "_dinkster_resident_cost", None) is None
                and model is not None
                and callable(getattr(patcher, "loaded_size", None))
                and set(cost) == {"ram", f"vram:{getattr(patcher, 'load_device', None)}"}
            ):
                # ModelPatcher.is_clone compares the backing module by identity.
                for key, existing in self._entries.items():
                    if existing.patcher is not None and existing.patcher.model is model:
                        self._aliases[rid] = key
                        return
                entry.patcher = patcher
                entry.display_name = f"{type(model).__name__} (estimated weights)"
        self._entries[rid] = entry

    def rid_for(self, obj: object) -> str:
        with self._coordination_lock:
            rid = super().rid_for(obj)
            owners = resident_owners(obj)
            owner_rids = {self.rid_for(owner) for owner in owners if owner is not obj}
            if owners[0] is obj and rid not in self._entries and rid not in self._aliases:
                self._admit(rid, obj)
            if rid in self._aliases:
                owner_rids.add(self._aliases[rid])
            if owner_rids:
                previous = self._dependent_owners.get(rid)
                if previous is not None and previous != owner_rids:
                    raise RuntimeError("resident dependency cannot change owners")
                self._dependent_owners[rid] = owner_rids
                for owner_rid in owner_rids:
                    self._owner_dependents.setdefault(owner_rid, set()).add(rid)
            if owners[0] is not obj:
                return rid
            entry = self._entries[self._aliases.get(rid, rid)]
            entry.last_used = next(self._clock)
            return rid

    def get(self, rid: str) -> object:
        with self._coordination_lock:
            obj = super().get(rid)
            owner = resident_owners(obj)[0]
            if owner is not obj:
                self.rid_for(owner)
                return obj
            entry = self._entries.get(self._aliases.get(rid, rid))
            if entry is not None:
                entry.last_used = next(self._clock)
                entry.loaded = True
            return obj

    def set_loaded(self, obj: object, loaded: bool) -> None:
        """Reconcile actual device placement without recording a use.

        Native stage placement and manager-driven cross-model eviction call
        this while holding the process-wide coordinator lock.
        """
        with self._coordination_lock:
            rid = self._ids_by_identity.get(id(obj))
            if rid is None or self._objects.get(rid) is not obj:
                return
            entry = self._entries.get(self._aliases.get(rid, rid))
            if entry is not None:
                entry.loaded = loaded

    def remove(self, rid: str) -> object | None:
        """Drop resident state and its attached provenance as one mutation."""
        with self._coordination_lock:
            return self._remove_tree(rid, set())

    def _remove_tree(self, rid: str, removing: set[str]) -> object | None:
        if rid in removing:
            return None
        removing.add(rid)
        for owner_rid in self._dependent_owners.pop(rid, set()):
            dependents = self._owner_dependents.get(owner_rid)
            if dependents is not None:
                dependents.discard(rid)
                if not dependents:
                    self._owner_dependents.pop(owner_rid, None)
        for dependent_rid in tuple(self._owner_dependents.pop(rid, set())):
            self._remove_tree(dependent_rid, removing)
        obj = super().remove(rid)
        self._aliases.pop(rid, None)
        self._entries.pop(rid, None)
        self._keyed = {key: value for key, value in self._keyed.items() if value != rid}
        return obj

    def release_resident(self, obj: object, *, honor_pins: bool = True) -> bool:
        """Invalidate references and terminally release one admitted resident."""
        with self._coordination_lock:
            rid = self._ids_by_identity.get(id(obj))
            if rid is None or self._objects.get(rid) is not obj:
                return False
            return (
                self._release_entry(self._aliases.get(rid, rid), "ram", honor_pins=honor_pins)
                is not None
            )

    def _live_invalidators(self) -> tuple[InvalidateFn, ...]:
        live: list[InvalidateFn] = []
        retained: list[InvalidateFn | weakref.WeakMethod[Any]] = []
        for registered in self._invalidators:
            invalidate = registered() if isinstance(registered, weakref.WeakMethod) else registered
            if invalidate is None:
                continue
            live.append(cast("InvalidateFn", invalidate))
            retained.append(registered)
        self._invalidators = retained
        return tuple(live)

    def _live_pins(self) -> tuple[ResourcePins, ...]:
        live: list[ResourcePins] = []
        retained: list[weakref.ReferenceType[ResourcePins]] = []
        for reference in self._pin_registries:
            pins = reference()
            if pins is None:
                continue
            live.append(pins)
            retained.append(reference)
        self._pin_registries = retained
        return tuple(live)

    def label(
        self,
        obj: object,
        display_name: str,
        *,
        pooled: Mapping[str, int] | None = None,
        park: Callable[[str], int] | None = None,
    ) -> str:
        """Attribute bytes charged by a separate pool without billing them twice.

        The physical pool handles general pressure. Only an explicit item request
        can park the named model, subject to the same pins and use clock.
        """
        with self._coordination_lock:
            rid = self.resource_rid_for(obj)
            entry = self._entries[rid]
            entry.display_name = display_name
            if pooled is not None:
                entry.pooled = pooled
                entry.park = park
            return rid

    def _read_cost(self, obj: object) -> dict[str, int]:
        if self._cost_of is None:
            return {}
        try:
            return _declared_cost(self._cost_of(obj))
        except Exception:  # noqa: BLE001 - foreign object shapes; no cost beats a crash
            return {}

    def is_loaded(self, resource_id: str) -> bool | None:
        """Whether this pool currently holds a resource's device state.

        ``resource_id`` is the identity stamped on an envelope, not the
        pool-private resident id. None means this worker does not know the
        resource (for example, a cached envelope from an earlier worker
        lifetime). The query is observational: it does not resolve the
        resident or touch its use clock.
        """
        with self._coordination_lock:
            for rid, entry in self._entries.items():
                if resident_resource_id(rid) == resource_id:
                    return entry.loaded
            return None

    # -- governed consumer (Shedder + DetailedConsumer, structurally) ----

    def footprint(self, device: str) -> int:
        """vram:* lanes are held only while loaded (advisory unload frees
        them); every other lane - "ram", the offload copy - is held for
        the reference's whole lifetime, loaded or not."""
        with self._coordination_lock:
            if device.startswith("vram:"):
                entries = (e for e in self._entries.values() if e.loaded)
            else:
                entries = iter(self._entries.values())
            return sum(e.cost.get(device, 0) for e in entries)

    async def shed(self, pressure: PressureSignal) -> int:
        """Free memory on one lane until the pressure is met.

        The lane picks the action: vram:* pressure unloads device state
        (identity survives, stubs keep resolving, next use reloads); ram
        pressure releases residents outright - invalidate references
        first, then drop (see module docstring). Item-targeted pressure
        acts on exactly the named residents - that is a human's "unload
        this model", and partial obedience would be surprising.
        Untargeted pressure goes least-recently-used first, skipping
        residents that hold nothing on the pressured lane (shedding them
        frees no pressure and costs a reload).
        """
        if not pressure.device.startswith("vram:"):
            # Local proposal and commit do not suspend between pin checks;
            # the remote relay supplies the gate across a process boundary.
            outcome = await self.release(pressure.device, self.propose_release(pressure))
            return sum(outcome.values())
        with self._coordination_lock:
            if pressure.items is not None:
                rids = [rid for rid in pressure.items if rid in self._entries]
            else:
                costed = (
                    (entry.last_used, rid)
                    for rid, entry in self._entries.items()
                    if entry.cost.get(pressure.device, 0) > 0 and entry.loaded
                )
                rids = [rid for _, rid in sorted(costed)]
            freed = 0
            pins = self._live_pins()
            for rid in rids:
                if pressure.items is None and freed >= pressure.bytes_needed:
                    break
                resource_id = resident_resource_id(rid)
                if any(registry.pinned(resource_id) for registry in pins):
                    continue
                # Pin transitions and this synchronous unload share the event loop.
                freed += self._unload_entry(rid, pressure.device)
            return freed

    # -- two-phase release (dinkster_memory.ReleasableConsumer) -------------

    def propose_release(self, pressure: PressureSignal) -> list[ReleaseCandidate]:
        """Select residents the pressure would unload or release; free
        nothing. Item-targeted pressure names exactly those residents;
        untargeted pressure picks least-recently-used first until the
        declared costs cover the need. Each candidate carries the pool's
        use-clock reading as its token - release() refuses a resident
        used since it was proposed."""
        with self._coordination_lock:
            advisory = pressure.device.startswith("vram:")
            if pressure.items is not None:
                rids = [rid for rid in pressure.items if rid in self._entries]
            else:
                costed = (
                    (entry.last_used, rid)
                    for rid, entry in self._entries.items()
                    if entry.cost.get(pressure.device, 0) > 0 and (not advisory or entry.loaded)
                )
                rids = [rid for _, rid in sorted(costed)]
            candidates: list[ReleaseCandidate] = []
            pins = self._live_pins()
            claimed = 0
            for rid in rids:
                if pressure.items is None and claimed >= pressure.bytes_needed:
                    break
                resource_id = resident_resource_id(rid)
                if any(registry.pinned(resource_id) for registry in pins):
                    continue
                entry = self._entries[rid]
                nbytes = entry.cost.get(pressure.device, 0)
                if advisory and entry.park is not None:
                    nbytes = entry.pooled.get(pressure.device, 0)
                    if pressure.items is None or not nbytes:
                        continue
                elif (
                    advisory
                    and self._unload is None
                    and (not entry.loaded or not nbytes or not entry.can_offload(pressure.device))
                ):
                    continue
                candidates.append(
                    ReleaseCandidate(
                        item_id=rid,
                        resource_id=resident_resource_id(rid),
                        nbytes=nbytes,
                        token=str(entry.last_used),
                    )
                )
                claimed += nbytes
            return candidates

    def propose_full_release(self) -> list[ReleaseCandidate]:
        """Propose every resident, including zero-cost entries."""
        with self._coordination_lock:
            return [
                ReleaseCandidate(
                    item_id=rid,
                    resource_id=resident_resource_id(rid),
                    nbytes=entry.cost.get("ram", 0),
                    token=str(entry.last_used),
                )
                for rid, entry in sorted(self._entries.items(), key=lambda item: item[1].last_used)
            ]

    async def full_release(self) -> FullReleaseResult:
        """Terminally release every resident through the ordinary safety gates."""
        return (await self.release_full(self.propose_full_release())).result

    async def release_full(self, candidates: Sequence[ReleaseCandidate]) -> FullReleaseCommitResult:
        """Terminally release the candidates approved by a reference holder."""
        failures: list[str] = []
        released: dict[str, int] = {}
        with self._coordination_lock:
            for candidate in candidates:
                entry = self._entries.get(candidate.item_id)
                if entry is None or str(entry.last_used) != candidate.token:
                    continue
                freed = self._release_entry(candidate.item_id, "ram", failures=failures)
                if freed is not None:
                    released[candidate.item_id] = freed
            if failures:
                result = FullReleaseResult("error", "; ".join(failures))
            elif self._entries:
                result = FullReleaseResult("busy")
            else:
                result = FullReleaseResult("complete")
            return FullReleaseCommitResult(released, result)

    async def release(self, device: str, candidates: Sequence[ReleaseCandidate]) -> dict[str, int]:
        """Release the still-valid candidates: a stale token means the
        resident was used since proposal and is refused (compare-and-drop,
        never destroy fresh state on a stale decision). The outcome maps
        item id -> bytes freed; refused or aborted candidates are absent,
        so the caller can roll back what it staked on them."""
        with self._coordination_lock:
            outcome: dict[str, int] = {}
            for candidate in candidates:
                entry = self._entries.get(candidate.item_id)
                if entry is None or str(entry.last_used) != candidate.token:
                    continue
                if device.startswith("vram:"):
                    resource_id = resident_resource_id(candidate.item_id)
                    if any(pins.pinned(resource_id) for pins in self._live_pins()):
                        continue
                    freed = self._unload_entry(candidate.item_id, device)
                else:
                    freed = self._release_entry(candidate.item_id, device)
                if freed is not None:
                    outcome[candidate.item_id] = freed
            return outcome

    def _unload_entry(self, rid: str, device: str, *, failures: list[str] | None = None) -> int:
        """Count only the device weight drop when a patcher can offload partially."""
        with self._coordination_lock:
            entry = self._entries.get(rid)
            if entry is None or not entry.loaded:
                return 0
            try:
                obj = ResidencyTable.get(self, rid)  # not a use: no last_used touch
            except Exception:  # noqa: BLE001 - entry raced away
                return 0
            freed = entry.cost.get(device, 0)
            try:
                if device.startswith("vram:") and entry.park is not None:
                    return entry.park(device) if entry.pooled.get(device, 0) else 0
                if self._unload is None:
                    if not freed or not entry.can_offload(device):
                        return 0
                    patcher = entry.patcher
                    reported = patcher.partially_unload(patcher.offload_device, freed)
                    remaining = max(0, int(patcher.loaded_size()))
                    entry.loaded = remaining > 0
                    return max(0, min(int(reported), freed - remaining))
                self._unload(obj)
            except Exception:  # noqa: BLE001 - backend code may fail arbitrarily
                if failures is not None:
                    failures.append(f"resident {rid} unload failed")
                log.warning(
                    "DINKSTER_COMPAT_UNLOAD_FAILED: resident %s remains loaded",
                    rid,
                    exc_info=True,
                )
                return 0
            entry.loaded = False
            return freed

    def _release_entry(
        self,
        rid: str,
        device: str,
        *,
        honor_pins: bool = True,
        failures: list[str] | None = None,
    ) -> int | None:
        """Invalidate-then-release one resident: references first, device
        state second, the strong reference last. Any invalidator failing
        aborts the release - a cache that may still hold a stub beats
        reclaimed bytes, because a dangling stub is a workflow failure.
        None means aborted or already gone (distinct from a released
        resident that happened to cost zero bytes on this lane)."""
        with self._coordination_lock:
            entry = self._entries.get(rid)
            if entry is None:
                return None
            try:
                obj = ResidencyTable.get(self, rid)
            except Exception:  # noqa: BLE001 - entry raced away
                return None
            condemned: list[ResourcePins] = []
            resource_id = resident_resource_id(rid)
            for invalidate in self._live_invalidators():
                try:
                    invalidate(resource_id)
                except Exception:  # noqa: BLE001 - cache may still reference
                    if failures is not None:
                        failures.append(f"resident {rid} cache invalidation failed")
                    return None
            if honor_pins:
                for pins in self._live_pins():
                    if not pins.condemn(resource_id):
                        for accepted in condemned:
                            accepted.absolve(resource_id)
                        return None
                    condemned.append(pins)
            freed = entry.cost.get(device, 0)
            terminal_handled = False
            if self._terminal_release is not None:
                try:
                    terminal_handled = self._terminal_release(obj)
                except Exception:  # noqa: BLE001 - no proven release
                    if failures is not None:
                        failures.append(f"resident {rid} terminal release failed")
                    for pins in condemned:
                        pins.absolve(resource_id)
                    log.warning(
                        "DINKSTER_COMPAT_RELEASE_FAILED: resident %s remains held",
                        rid,
                        exc_info=True,
                    )
                    return None
            if entry.loaded and not terminal_handled:
                failure_count = len(failures) if failures is not None else 0
                self._unload_entry(rid, device, failures=failures)
                if failures is not None and len(failures) != failure_count:
                    for pins in condemned:
                        pins.absolve(resource_id)
                    return None
            self.remove(rid)
            return freed

    def details(self) -> list[ConsumerItem]:
        with self._coordination_lock:
            pins = self._live_pins()
            rows: list[tuple[str, str, dict[str, int], bool | None]] = []
            for rid, entry in sorted(self._entries.items(), key=lambda kv: -kv[1].last_used):
                if entry.loaded:
                    nbytes = dict(entry.cost)
                    nbytes.update(entry.pooled)
                else:
                    # Unloaded: the GPU lanes are free; only the host-side
                    # lanes ("ram", the offload copy) are still held.
                    nbytes = {
                        lane: cost
                        for lane, cost in entry.cost.items()
                        if not lane.startswith("vram:")
                    }
                rows.append(
                    (
                        rid,
                        entry.display_name or f"resident {rid[:12]}",
                        nbytes,
                        any(registry.pinned(resident_resource_id(rid)) for registry in pins)
                        if pins
                        else None,
                    )
                )
        # Mechanism operations reconcile the pool while holding their own locks.
        # Query them only after releasing the pool lock to preserve lock order.
        return [
            ConsumerItem(
                item_id=rid,
                # Never a Python class name (collides); the rid cannot.
                display_name=display_name,
                bytes_by_residency=nbytes,
                pages=None,
                resource_id=resident_resource_id(rid),
                in_use=in_use,
            )
            for rid, display_name, nbytes, in_use in rows
        ]

    def __len__(self) -> int:
        with self._coordination_lock:
            return super().__len__()


_pool: ResidentPool | None = None
_pool_lock = threading.Lock()


def default_pool() -> ResidentPool:
    """The process-local generic pool for shared inference registration."""
    global _pool  # noqa: PLW0603 - process-local singleton
    with _pool_lock:
        if _pool is None:
            _pool = ResidentPool(cost_of=comfy_resident_meta)
        return _pool


def obtain_resident[T](
    key: str,
    load: Callable[[], T],
    *,
    ram_bytes: Callable[[T], int],
) -> T:
    """Obtain a keyed value in the shared inference pool.

    Validate bound asset access before every call, including cache hits. Keys
    must distinguish the loader purpose, asset digest or local binding, and
    every loading parameter. The lookup holds ids, not extra value references.
    """
    return default_pool().obtain(key, load, ram_bytes=ram_bytes)
