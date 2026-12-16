"""In-memory LRU cache store."""

from __future__ import annotations

import asyncio
from collections import Counter, OrderedDict
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from functools import partial
from itertools import islice
from typing import Any, Protocol, cast

from dinkster_assets.value import value_asset_references
from dinkster_memory import LARGE_RESULT_BYTES, PressureSignal
from dinkster_protocol import CachedResult, CacheKey
from dinkster_values import (
    COST_META_KEY,
    RESOURCE_ID_META_KEY,
    EncodedPayload,
    TypeRegistry,
    Value,
    iter_value_tree,
    value_resource_ids,
)
from dinkster_values.model import PyObjPayload


def _values_cost(values: Iterable[Value], device: str) -> int:
    """Declared bytes retained on a device; see ``_object_costs``."""
    return sum(_object_costs(values, device).values())


def _object_costs(values: Iterable[Value], device: str) -> dict[object, int]:
    """Declared bytes retained per stored object on a device.

    Costs ride the envelope (COST_META_KEY: residency class -> bytes);
    values without declared cost count as zero - honest accounting of
    what was declared, never a guess. Values carrying RESOURCE_ID_META_KEY
    are *references* to owner-resolved state (resident stubs, resource
    handles): their cost is the owner's footprint, not this cache's, and
    counting it here would show the governor the same gigabytes twice.
    Aliases across keys and list positions count once, and so does a value
    a node returned unchanged: envelopes holding views of one array region,
    or naming one worker handle, are one stored object. Derived edited media
    values sharing one resident source charge that backing source once while
    still counting each entry's recipe overhead. Separate unrelated objects
    count separately even when their encoded bytes are identical.
    Conflicting declarations for one object use the largest declared cost.
    """
    costs: dict[object, int] = {}
    for top in values:
        for value in iter_value_tree(top):
            if value.meta.get(RESOURCE_ID_META_KEY) is not None:
                continue
            if isinstance(value.payload, PyObjPayload):
                residency = getattr(value.payload.obj, "residency_items", None)
                if callable(residency):
                    for item_id, item_bytes in cast(
                        "Iterable[tuple[object, int]]", residency(device)
                    ):
                        if type(item_bytes) is int and item_bytes > 0:
                            costs[item_id] = max(costs.get(item_id, 0), item_bytes)
                    continue
            cost = value.meta.get(COST_META_KEY)
            if isinstance(cost, Mapping):
                declared = cast("Mapping[str, object]", cost).get(device, 0)
                if type(declared) is int and declared > 0:
                    identity = _stored_object(value.payload)
                    costs[identity] = max(costs.get(identity, 0), declared)
    return costs


def _stored_object(payload: object) -> object:
    if isinstance(payload, EncodedPayload) and (handle := payload.handle_ref) is not None:
        return handle
    if isinstance(payload, PyObjPayload):
        array = getattr(payload.obj, "__array_interface__", None)
        if isinstance(array, dict) and (address := cast("dict[str, Any]", array)["data"][0]):
            # Views of one array region hold the same bytes.
            return ("array", address, cast("Any", payload.obj).nbytes)
    return id(payload)


def entry_cost(entry: Mapping[str, Value], device: str) -> int:
    return _values_cost(entry.values(), device)


def _references(entry: Mapping[str, Value], resource_id: str) -> bool:
    return any(resource_id in value_resource_ids(value) for value in entry.values())


class SpillPolicy(Protocol):
    """Where a memory layer's entries go when they must outlive RAM."""

    def admitted(self, key: CacheKey, entry: CachedResult) -> None:
        """A new entry entered RAM. Returns at once; any write happens later."""
        ...

    def withdrawn(self, key: CacheKey, entry: CachedResult) -> None:
        """An admission was undone; nothing may be written for it."""
        ...

    def leaving(self, key: CacheKey, entry: CachedResult) -> asyncio.Future[None]:
        """RAM evicted an unwritten entry. Returns at once; the future settles
        when the entry is written, or with the error that kept it unwritten."""
        ...


class MemoryLRUCache:
    """LRU of execution results, shed by the memory governor's RAM rule.

    ``max_bytes`` optionally caps the RAM the kept entries cost. An evicted
    entry that is not on disk yet leaves through its spill policy's writer
    and stays readable until it is written, so admission never waits for a
    disk write. Under a cap, entries waiting for that write are limited to
    one cap: an admission that would queue more than that is declined, and
    its result is used by its run but not cached. A single entry larger than
    the cap may still queue when nothing else waits. RAM held by the cache
    therefore stays under its cap plus the larger of the cap and one result.

    The results of every node of a running job, or of the job that ended
    last, are in use (``run_scope``); shedding takes the others first. Keys
    hash input values, so a job cannot name its nodes' keys up front: the
    cache remembers the keys each node used when it last ran, and a job
    claims them for its nodes when it starts, whether or not it reaches
    them.
    """

    cache_layer = "memory"

    def __init__(self, max_entries: int = 1024, *, max_bytes: int | None = None) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._runs: list[set[CacheKey]] = []
        self._last_run: set[CacheKey] = set()
        # Node -> the keys it used when it last ran that the cache still
        # holds, oldest node first. A record goes when its keys are all gone
        # and no running job claims its node.
        self._node_keys: OrderedDict[str, set[CacheKey]] = OrderedDict()
        self._key_nodes: dict[CacheKey, set[str]] = {}
        self._claimed: Counter[str] = Counter()
        self._entries: OrderedDict[CacheKey, CachedResult] = OrderedDict()
        # Evicted entries waiting for their disk write, oldest first.
        self._leaving: OrderedDict[CacheKey, tuple[CachedResult, asyncio.Future[None]]] = (
            OrderedDict()
        )
        self._clean: set[CacheKey] = set()
        self._spill: SpillPolicy | None = None
        self._mutation_lock = asyncio.Lock()
        self._invalidate_asset_references: Callable[[], None] | None = None
        self._generation = 0
        self.hits = 0
        self.misses = 0

    @property
    def max_bytes(self) -> int | None:
        return self._max_bytes

    async def set_max_bytes(self, max_bytes: int | None) -> None:
        """Change the RAM cap; a lower cap evicts down to it at once."""
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        async with self._mutation_lock:
            self._max_bytes = max_bytes
            kept = OrderedDict(self._entries)
            victims = self._over_limits(kept)
            self._entries = kept
            self._evict(victims)

    @contextmanager
    def run_scope(self, nodes: Iterable[str] = ()) -> Generator[Callable[[str, CacheKey], None]]:
        """Mark a job's results as in use until it ends, and the next job's
        after that. ``nodes`` names the job's nodes; the keys each used when
        it last ran are in use from the start. The yielded ``note(node,
        key)`` records a key a node uses now: the first key a node notes in
        a job replaces what it used before, so results for old settings stop
        being in use."""
        claimed = set(nodes)
        keys = set[CacheKey]().union(*(self._node_keys.get(node, ()) for node in claimed))
        noted = set[str]()
        self._claimed.update(claimed)
        for node in claimed & self._node_keys.keys():
            self._node_keys.move_to_end(node)

        def note(node: str, key: CacheKey) -> None:
            keys.add(key)
            record = self._node_keys.setdefault(node, set())
            if node not in noted:
                noted.add(node)
                if node not in claimed:
                    claimed.add(node)
                    self._claimed[node] += 1
                for old in record:
                    self._unlink(old, node)
                record.clear()
            record.add(key)
            self._key_nodes.setdefault(key, set()).add(node)
            self._node_keys.move_to_end(node)
            # Records go with their keys; this backstop only bounds records
            # for keys many nodes share. Running jobs' nodes are exempt.
            excess = len(self._node_keys) - self._max_entries
            if excess > 0:
                unclaimed = (n for n in self._node_keys if not self._claimed[n])
                for stale in list(islice(unclaimed, excess)):
                    for old in self._node_keys.pop(stale):
                        self._unlink(old, stale)

        self._runs.append(keys)
        try:
            yield note
        finally:
            self._runs.remove(keys)
            self._last_run = keys
            self._claimed.subtract(claimed)
            for node in claimed:
                if self._claimed[node] <= 0:
                    del self._claimed[node]
                record = self._node_keys.get(node, set[CacheKey]())
                # Keys noted but never stored, such as a failed node's.
                for key in [key for key in record if not self._holds_key(key)]:
                    record.discard(key)
                    self._unlink(key, node)
                if not record and not self._claimed[node]:
                    self._node_keys.pop(node, None)

    def _unlink(self, key: CacheKey, node: str) -> None:
        nodes = self._key_nodes.get(key)
        if nodes is not None:
            nodes.discard(node)
            if not nodes:
                del self._key_nodes[key]

    def _holds_key(self, key: CacheKey) -> bool:
        return key in self._entries or key in self._leaving

    def _forget(self, keys: Iterable[CacheKey]) -> None:
        """Drop keys the cache no longer holds from node records, and the
        records left empty that no running job claims."""
        for key in keys:
            if self._holds_key(key):
                continue
            for node in self._key_nodes.pop(key, ()):
                record = self._node_keys.get(node)
                if record is not None:
                    record.discard(key)
                    if not record and not self._claimed[node]:
                        del self._node_keys[node]

    @asynccontextmanager
    async def hold_asset_references(self, registry: TypeRegistry) -> AsyncGenerator[frozenset[str]]:
        """Keep admissions and spill mutations outside a retained-root inspection."""
        async with self._mutation_lock:
            yield frozenset(
                digest
                for entry in self._held()
                for digest in value_asset_references(entry, complete_registry=registry)
            ) | frozenset(
                item.digest
                for entry in self._held()
                for artifact in entry.artifacts
                for item in (artifact, artifact.preview)
                if item is not None
            )

    def set_asset_reference_invalidator(self, invalidate: Callable[[], None]) -> None:
        """Bind one publisher for the cache's lifetime, before its first complete snapshot."""
        if self._invalidate_asset_references not in (None, invalidate):
            raise ValueError("memory cache already has an asset reference publisher")
        self._invalidate_asset_references = invalidate

    def set_spill_policy(self, policy: SpillPolicy | None) -> None:
        """Bind the one policy that persists this layer's entries, or None
        to stop persisting them.

        Admission and eviction tell the policy and return. An evicted entry
        the policy has not written yet stays readable until its write
        succeeds; the next admission or shed retries a failed write. Without
        a policy, evicted entries are dropped, including those still waiting
        for a write."""
        if self._spill is not None and policy is not None:
            raise ValueError("memory cache already belongs to a spill policy")
        self._spill = policy
        if policy is None:
            leaving = list(self._leaving)
            self._leaving.clear()
            self._clean.clear()
            self._forget(leaving)

    def mark_clean(self, key: CacheKey, entry: CachedResult) -> None:
        """Record that ``entry`` is persisted, if it is still the held entry."""
        if self._entries.get(key) is entry:
            self._clean.add(key)

    async def get(self, key: CacheKey) -> CachedResult | None:
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
        elif key in self._leaving:
            entry = self._leaving[key][0]
        else:
            self.misses += 1
            return None
        self.hits += 1
        return entry

    async def put(self, key: CacheKey, outputs: Mapping[str, Value]) -> None:
        await self._put(key, outputs, persisted=False)

    async def promote(self, key: CacheKey, outputs: Mapping[str, Value]) -> None:
        """Admit an already-persisted copy without writing it back on eviction."""
        await self._put(key, outputs, persisted=True)

    async def _put(self, key: CacheKey, outputs: Mapping[str, Value], *, persisted: bool) -> None:
        entry = CachedResult(outputs)
        generation = self._generation
        async with self._mutation_lock:
            if generation != self._generation:
                return
            if self._invalidate_asset_references is not None:
                await asyncio.to_thread(self._invalidate_asset_references)
                if generation != self._generation:
                    return
            kept = OrderedDict(self._entries)
            kept.pop(key, None)
            kept[key] = entry
            clean = {key} if persisted or self._spill is None else set[CacheKey]()
            victims = self._eviction_victims(kept, clean | (self._clean - {key}))
            if victims is None:
                return  # the write backlog is full; the run keeps its result
            self._entries = kept
            self._clean.discard(key)
            self._clean |= clean
            superseded = self._leaving.pop(key, None)
            if superseded is not None and self._spill is not None:
                self._spill.withdrawn(key, superseded[0])
            if self._spill is not None and not persisted:
                self._spill.admitted(key, entry)
            self._retry_failed_writes()
            self._evict(victims)

    def _eviction_victims(
        self, kept: OrderedDict[CacheKey, CachedResult], clean: set[CacheKey]
    ) -> dict[CacheKey, CachedResult] | None:
        """Remove LRU victims from ``kept`` until it fits the cap and the
        entry limit. None when their writes would overfill the write backlog."""
        victims = self._over_limits(kept)
        if self._max_bytes is not None and self._spill is not None and self._leaving:
            queued = (
                value
                for entry in (
                    *(entry for entry, _ in self._leaving.values()),
                    *(entry for key, entry in victims.items() if key not in clean),
                )
                for value in entry.values()
            )
            if _values_cost(queued, "ram") > self._max_bytes:
                return None
        return victims

    def _over_limits(
        self, kept: OrderedDict[CacheKey, CachedResult]
    ) -> dict[CacheKey, CachedResult]:
        victims: dict[CacheKey, CachedResult] = {}
        if self._max_bytes is not None:
            while (
                _values_cost((value for entry in kept.values() for value in entry.values()), "ram")
                > self._max_bytes
            ):
                victim = next(k for k, v in kept.items() if entry_cost(v, "ram") > 0)
                victims[victim] = kept.pop(victim)
        while len(kept) > self._max_entries:
            victim = next(iter(kept))
            victims[victim] = kept.pop(victim)
        return victims

    def _evict(self, victims: Mapping[CacheKey, CachedResult]) -> list[asyncio.Future[None]]:
        """Drop persisted victims; send the others to be written first."""
        writes: list[asyncio.Future[None]] = []
        for key, entry in victims.items():
            if key in self._clean or self._spill is None:
                self._clean.discard(key)
                continue
            writes.append(self._leave(key, entry))
        self._forget(victims)
        return writes

    def _leave(self, key: CacheKey, entry: CachedResult) -> asyncio.Future[None]:
        assert self._spill is not None
        written = self._spill.leaving(key, entry)
        self._leaving[key] = (entry, written)
        written.add_done_callback(partial(self._left, key))
        return written

    def _left(self, key: CacheKey, written: asyncio.Future[None]) -> None:
        # A failed write leaves the entry readable and counted until a retry.
        held = self._leaving.get(key)
        if held is not None and held[1] is written and not self._failed(written):
            del self._leaving[key]
            self._forget([key])

    @staticmethod
    def _failed(written: asyncio.Future[None]) -> bool:
        return written.done() and not written.cancelled() and written.exception() is not None

    def _retry_failed_writes(self) -> None:
        for key, (entry, written) in list(self._leaving.items()):
            if self._failed(written):
                self._leave(key, entry)

    def _held(self) -> Iterator[CachedResult]:
        yield from self._entries.values()
        for entry, _ in self._leaving.values():
            yield entry

    def __len__(self) -> int:
        return len(self._entries) + len(self._leaving)

    def clear(self) -> int:
        """Drop every entry, returning how many were held. Cache keys
        fingerprint a node's schema signature and inputs, never its
        implementation (hazard H4) - so a dev-mode pack reload whose code
        changed behind an unchanged signature would stale-hit forever.
        Reload clears the cache instead (the HotReloadHack precedent)."""
        count = len(self)
        self._generation += 1
        self._entries.clear()
        self._leaving.clear()
        self._clean.clear()
        self._forget(list(self._key_nodes))
        return count

    def drop_referencing(self, resource_id: str) -> int:
        """Drop every entry holding a value that references the resource
        (by its envelope RESOURCE_ID_META_KEY). This is the invalidation
        half of invalidate-then-release: after it returns, no stub for
        that resource can come out of this cache, so the owner may safely
        drop the resource itself. Returns entries dropped. The next
        request for a dropped entry misses and recomputes its producer -
        which reloads the resource through the ordinary path.
        """
        keys = [key for key, entry in self._entries.items() if _references(entry, resource_id)]
        leaving = [
            key for key, (entry, _) in self._leaving.items() if _references(entry, resource_id)
        ]
        self._generation += 1
        for key in keys:
            del self._entries[key]
            self._clean.discard(key)
        for key in leaving:
            del self._leaving[key]
        self._forget(keys + leaving)
        return len(keys) + len(leaving)

    # -- governed consumer (dinkster_memory.Shedder, structurally) ---------

    def footprint(self, device: str) -> int:
        return _values_cost((value for entry in self._held() for value in entry.values()), device)

    async def shed(self, pressure: PressureSignal) -> int:
        """Evict until the pressure is met or nothing it allows remains, and
        return once the victims are out of memory. Entries already waiting
        for their disk write go first, then entries no running job uses,
        then, as ``pressure.running`` allows, entries in use: the large ones
        first. Each group goes oldest first. Only the governor calls this
        (hazard H13)."""
        device = pressure.device
        async with self._mutation_lock:
            self._retry_failed_writes()
            victims: dict[CacheKey, CachedResult] = {}
            writes: list[asyncio.Future[None]] = []
            planned = 0
            for key, (entry, written) in self._leaving.items():
                if planned >= pressure.bytes_needed:
                    break
                if (cost := entry_cost(entry, device)) > 0:
                    planned += cost
                    victims[key] = entry
                    writes.append(written)
            in_use = self._last_run.union(*self._runs)
            for key, entry, cost in self._shed_order(in_use, pressure):
                if planned >= pressure.bytes_needed:
                    break
                # Zero-cost entries cannot relieve this device.
                if cost > 0:
                    planned += cost
                    victims[key] = entry
            for key in victims:
                self._entries.pop(key, None)
            writes += self._evict({k: v for k, v in victims.items() if k not in self._leaving})
        if not victims:
            return 0
        # Waiting happens outside the lock, so admissions never wait for it.
        failures = [
            outcome
            for outcome in await asyncio.gather(
                *(asyncio.shield(written) for written in writes), return_exceptions=True
            )
            if isinstance(outcome, Exception)
        ]
        gone = [entry for key, entry in victims.items() if not self._holds(key, entry)]
        freed = 0
        if gone:
            # An object a held entry still shares stays in memory.
            kept = _object_costs(
                (value for entry in self._held() for value in entry.values()), device
            )
            lost = _object_costs((value for entry in gone for value in entry.values()), device)
            freed = sum(max(0, cost - kept.get(identity, 0)) for identity, cost in lost.items())
        if failures:
            raise failures[0]
        return freed

    def _shed_order(
        self, in_use: set[CacheKey], pressure: PressureSignal
    ) -> Iterator[tuple[CacheKey, CachedResult, int]]:
        """Shedding candidates in eviction order. Costs are computed only as
        candidates are reached, so a cache whose entries are all in use
        costs nothing to check."""
        device = pressure.device
        for key, entry in self._entries.items():
            if key not in in_use:
                yield key, entry, entry_cost(entry, device)
        if pressure.running == "none":
            return
        used = [
            (key, entry, entry_cost(entry, device))
            for key, entry in self._entries.items()
            if key in in_use
        ]
        yield from (item for item in used if item[2] >= LARGE_RESULT_BYTES)
        if pressure.running == "any":
            yield from (item for item in used if item[2] < LARGE_RESULT_BYTES)

    def _holds(self, key: CacheKey, entry: CachedResult) -> bool:
        held = self._entries.get(key)
        if held is None and key in self._leaving:
            held = self._leaving[key][0]
        return held is entry
