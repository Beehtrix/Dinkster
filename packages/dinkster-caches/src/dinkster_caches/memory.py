"""In-memory LRU cache store."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Protocol, cast

from dinkster_assets.value import value_asset_references
from dinkster_memory import PressureSignal, system_memory_snapshot
from dinkster_protocol import CachedResult, CacheKey
from dinkster_values import (
    COST_META_KEY,
    RESOURCE_ID_META_KEY,
    TypeRegistry,
    Value,
    iter_value_tree,
    value_resource_ids,
)
from dinkster_values.model import PyObjPayload


def _values_cost(values: Iterable[Value], device: str) -> int:
    """Declared bytes retained per payload identity on a device.

    Costs ride the envelope (COST_META_KEY: residency class -> bytes);
    values without declared cost count as zero - honest accounting of
    what was declared, never a guess. Values carrying RESOURCE_ID_META_KEY
    are *references* to owner-resolved state (resident stubs, resource
    handles): their cost is the owner's footprint, not this cache's, and
    counting it here would show the governor the same gigabytes twice.
    Aliases across keys and list positions count once. Derived edited media
    values sharing one resident source charge that backing source once while
    still counting each entry's recipe overhead. Separate unrelated payload
    objects count separately even when their encoded bytes are identical.
    Conflicting declarations for one payload use the largest declared cost.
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
                    identity: object = id(value.payload)
                    costs[identity] = max(costs.get(identity, 0), declared)
    return sum(costs.values())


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

    async def evicting(self, key: CacheKey, entry: CachedResult) -> None:
        """Persist an unwritten entry before RAM drops it; raise to keep it."""
        ...


class MemoryLRUCache:
    cache_layer = "memory"

    def __init__(self, max_entries: int = 1024, *, max_bytes: int | None = None) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if max_bytes is None:
            max_bytes = system_memory_snapshot().effective_total_bytes // 8
        if max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries: OrderedDict[CacheKey, CachedResult] = OrderedDict()
        self._clean: set[CacheKey] = set()
        self._spill: SpillPolicy | None = None
        self._mutation_lock = asyncio.Lock()
        self._invalidate_asset_references: Callable[[], None] | None = None
        self._generation = 0
        self.hits = 0
        self.misses = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @asynccontextmanager
    async def hold_asset_references(self, registry: TypeRegistry) -> AsyncGenerator[frozenset[str]]:
        """Keep admissions and spill mutations outside a retained-root inspection."""
        async with self._mutation_lock:
            yield frozenset(
                digest
                for entry in self._entries.values()
                for digest in value_asset_references(entry, complete_registry=registry)
            ) | frozenset(
                item.digest
                for entry in self._entries.values()
                for artifact in entry.artifacts
                for item in (artifact, artifact.preview)
                if item is not None
            )

    def set_asset_reference_invalidator(self, invalidate: Callable[[], None]) -> None:
        """Bind one publisher for the cache's lifetime, before its first complete snapshot."""
        if self._invalidate_asset_references not in (None, invalidate):
            raise ValueError("memory cache already has an asset reference publisher")
        self._invalidate_asset_references = invalidate

    def set_spill_policy(self, policy: SpillPolicy) -> None:
        """Bind the one policy that persists this layer's entries.

        Admission tells the policy and returns; only eviction of an entry the
        policy has not written yet waits for the write, and a failed write
        there keeps the victim."""
        if self._spill is not None:
            raise ValueError("memory cache already belongs to a spill policy")
        self._spill = policy

    def mark_clean(self, key: CacheKey, entry: CachedResult) -> None:
        """Record that ``entry`` is persisted, if it is still the held entry."""
        if self._entries.get(key) is entry:
            self._clean.add(key)

    async def get(self, key: CacheKey) -> CachedResult | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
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
            previous = self._entries.get(key)
            self._entries[key] = entry
            self._entries.move_to_end(key)
            self._clean.discard(key)
            if persisted or self._spill is None:
                if persisted:
                    self._clean.add(key)
            else:
                self._spill.admitted(key, entry)
            try:
                while self.footprint("ram") > self._max_bytes:
                    victim = next(k for k, v in self._entries.items() if entry_cost(v, "ram") > 0)
                    await self._evict(victim)
                while len(self._entries) > self._max_entries:
                    await self._evict(next(iter(self._entries)))
            except BaseException:
                # A failed admission leaves the dirty victim available for retry;
                # the caller still owns the rejected outputs.
                if self._entries.get(key) is entry:
                    self._remove(key)
                    if self._spill is not None:
                        self._spill.withdrawn(key, entry)
                    if previous is not None and generation == self._generation:
                        self._entries[key] = previous
                raise

    def _remove(self, key: CacheKey) -> None:
        del self._entries[key]
        self._clean.discard(key)

    async def _evict(self, key: CacheKey, device: str = "ram") -> int:
        entry = self._entries[key]
        if key not in self._clean and self._spill is not None:
            await self._spill.evicting(key, entry)
        if self._entries.get(key) is not entry:
            return 0  # explicit invalidation already removed it
        before = self.footprint(device)
        self._remove(key)
        return before - self.footprint(device)

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> int:
        """Drop every entry, returning how many were held. Cache keys
        fingerprint a node's schema signature and inputs, never its
        implementation (hazard H4) - so a dev-mode pack reload whose code
        changed behind an unchanged signature would stale-hit forever.
        Reload clears the cache instead (the HotReloadHack precedent)."""
        count = len(self._entries)
        self._generation += 1
        self._entries.clear()
        self._clean.clear()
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
        self._generation += 1
        for key in keys:
            self._remove(key)
        return len(keys)

    # -- governed consumer (dinkster_memory.Shedder, structurally) ---------

    def footprint(self, device: str) -> int:
        return _values_cost(
            (value for entry in self._entries.values() for value in entry.values()), device
        )

    async def shed(self, pressure: PressureSignal) -> int:
        """Evict LRU-first until the pressure is met or nothing costed
        remains. Only the governor calls this (hazard H13)."""
        freed = 0
        async with self._mutation_lock:
            # Oldest first; zero-cost entries cannot relieve this device.
            for key in list(self._entries):
                if freed >= pressure.bytes_needed:
                    break
                entry = self._entries.get(key)
                if entry is None:
                    continue
                cost = entry_cost(entry, pressure.device)
                if cost > 0:
                    freed += await self._evict(key, pressure.device)
        return freed
