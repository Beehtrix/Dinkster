"""LayeredCache: cache stores composed fastest-first (DESIGN 3.4).

memory -> disk -> peer, or any subset: get() promotes slower hits. A memory
layer immediately followed by disk admits to RAM and returns; the disk copy
is written beside the run by one background writer, so a node never waits
for the disk and a value resident in a worker is read without leaving it.
Entries too large to write eagerly reach disk when RAM evicts them, through
the same writer, ahead of the eager writes.
Other layers retain write-through behavior. Disk refuses unpersistable entries.

Invalidation fans out: drop_referencing reaches every layer that supports
it, because a stale resident stub served from *any* layer is the dangling
reference the release gate exists to prevent. clear() likewise reaches every
mutable layer so a code reload cannot leave stale persistent entries behind.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import replace
from itertools import pairwise
from typing import cast
from weakref import WeakValueDictionary

from dinkster_memory import PressureSignal
from dinkster_protocol import (
    CachedResult,
    CacheKey,
    CacheStore,
    is_transient_cache_write,
)
from dinkster_values import Value

from .disk import DiskCacheStore
from .memory import MemoryLRUCache, entry_cost

EAGER_WRITE_BUDGET_SHARE = 64
"""An entry is written beside the run only while it costs less than this
fraction of the disk budget, so one large value cannot turn over the disk
cache; larger entries are written when RAM evicts them."""


class _DiskWriter:
    """Writes one memory layer's admitted and evicted entries to its disk layer.

    One task writes in order: entries RAM evicted before they were written
    come first, since only their writes free memory; then admitted entries,
    newest value per key. Nobody waits for a write except shedding, which
    must return memory before it reports it freed.
    """

    def __init__(
        self, memory: MemoryLRUCache, disk: DiskCacheStore, defer_min_bytes: int | None
    ) -> None:
        self._memory = memory
        self._disk = disk
        self._defer_min_bytes = defer_min_bytes
        self._evicted: OrderedDict[CacheKey, tuple[CachedResult, asyncio.Future[None]]] = (
            OrderedDict()
        )
        # key -> (entry, write it now); a deferred entry only retires the
        # copy it replaced.
        self._pending: OrderedDict[CacheKey, tuple[CachedResult, bool]] = OrderedDict()
        # (key, entry, being written, settles when done)
        self._active: tuple[CacheKey, CachedResult, bool, asyncio.Future[None]] | None = None
        self._task: asyncio.Task[None] | None = None

    def admitted(self, key: CacheKey, entry: CachedResult) -> None:
        cost = entry_cost(entry, "ram")
        defer_min_bytes = (
            self._disk.max_bytes // EAGER_WRITE_BUDGET_SHARE
            if self._defer_min_bytes is None
            else self._defer_min_bytes
        )
        self._pending.pop(key, None)
        # Entries that declare no cost are small bookkeeping values.
        self._pending[key] = (entry, cost == 0 or cost < defer_min_bytes)
        self._start()

    def withdrawn(self, key: CacheKey, entry: CachedResult) -> None:
        pending = self._pending.get(key)
        if pending is not None and pending[0] is entry:
            del self._pending[key]
        evicted = self._evicted.get(key)
        if evicted is not None and evicted[0] is entry:
            del self._evicted[key]
            evicted[1].cancel()

    def leaving(self, key: CacheKey, entry: CachedResult) -> asyncio.Future[None]:
        active = self._active
        if active is not None and active[0] == key and active[1] is entry and active[2]:
            return active[3]
        pending = self._pending.get(key)
        if pending is not None and pending[0] is entry:
            del self._pending[key]
        written = asyncio.get_running_loop().create_future()
        self._evicted[key] = (entry, written)
        self._start()
        return written

    def _start(self) -> None:
        loop = asyncio.get_running_loop()
        task = self._task
        if task is None or task.done() or task.get_loop() is not loop:
            self._task = loop.create_task(self._write_pending())

    async def _write_pending(self) -> None:
        loop = asyncio.get_running_loop()
        while self._evicted or self._pending:
            if self._evicted:
                key, (entry, done) = self._evicted.popitem(last=False)
                write = True
            else:
                key, (entry, write) = self._pending.popitem(last=False)
                done = loop.create_future()
            active = (key, entry, write, done)
            self._active = active
            try:
                await asyncio.to_thread(self._disk.discard, key)
                if write:
                    await self._disk.put(key, entry)
            except Exception as exc:
                # The entry stays unwritten in RAM; its next eviction retries.
                if not done.done():
                    done.set_exception(exc)
                    done.exception()  # retrieved: only a shed awaiting it reports it
            else:
                if write:
                    self._memory.mark_clean(key, entry)
                if not done.done():
                    done.set_result(None)
            finally:
                if self._active is active:
                    self._active = None

    def cancel(self) -> None:
        """Forget every pending write; invalidation already owns the disk copy."""
        self._pending.clear()
        for _, written in self._evicted.values():
            written.cancel()
        self._evicted.clear()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None

    async def flush(self) -> None:
        """Wait until every write pending on this loop has been attempted."""
        while (task := self._task) is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(task)


class LayeredCache:
    def __init__(
        self,
        *layers: CacheStore,
        disk_spill_min_bytes: int | None = None,
        disk_enabled: bool = True,
    ) -> None:
        """``disk_spill_min_bytes`` is the RAM cost from which an entry waits
        for eviction before it is written; by default a fixed share of the
        disk layer's budget. ``disk_enabled`` False starts with the disk
        layers turned off (``set_disk_enabled``)."""
        if not layers:
            raise ValueError("LayeredCache requires at least one layer")
        if disk_spill_min_bytes is not None and disk_spill_min_bytes < 0:
            raise ValueError("disk_spill_min_bytes must be >= 0")
        self._layers = layers
        self._disk_spill_min_bytes = disk_spill_min_bytes
        self._disk_enabled = disk_enabled
        self._spill_disks: dict[MemoryLRUCache, DiskCacheStore] = {}
        self._writers: dict[MemoryLRUCache, _DiskWriter] = {}
        for faster, slower in pairwise(layers):
            if isinstance(faster, MemoryLRUCache) and isinstance(slower, DiskCacheStore):
                self._spill_disks[faster] = slower
                if disk_enabled:
                    self._attach_disk(faster, slower)
        self._key_locks: WeakValueDictionary[CacheKey, asyncio.Lock] = WeakValueDictionary()
        self._generation = 0
        self.hits = 0
        self.misses = 0
        self.hits_by_layer: dict[str, int] = {}
        self._hit_layer: ContextVar[str | None] = ContextVar(
            "dinkster_layered_cache_hit_layer", default=None
        )

    @property
    def layers(self) -> tuple[CacheStore, ...]:
        return self._layers

    def _attach_disk(self, memory: MemoryLRUCache, disk: DiskCacheStore) -> None:
        writer = _DiskWriter(memory, disk, self._disk_spill_min_bytes)
        self._writers[memory] = writer
        memory.set_spill_policy(writer)

    @property
    def disk_enabled(self) -> bool:
        return self._disk_enabled

    def set_disk_enabled(self, enabled: bool) -> None:
        """Turn the disk layers on or off. Off, lookups and stores pass them
        by, results RAM evicts are dropped, and writes not made yet are
        dropped with them; what the disk holds stays until its owner clears
        it."""
        if enabled == self._disk_enabled:
            return
        self._disk_enabled = enabled
        for memory, disk in self._spill_disks.items():
            if enabled:
                self._attach_disk(memory, disk)
            else:
                self._writers.pop(memory).cancel()
                memory.set_spill_policy(None)
        # Lookups and stores already walking the layers stop.
        self._generation += 1

    @contextlib.contextmanager
    def run_scope(self, nodes: Iterable[str] = ()) -> Generator[Callable[[str, CacheKey], None]]:
        """``MemoryLRUCache.run_scope`` on every memory layer."""
        nodes = tuple(nodes)
        with contextlib.ExitStack() as stack:
            notes = [
                stack.enter_context(layer.run_scope(nodes))
                for layer in self._layers
                if isinstance(layer, MemoryLRUCache)
            ]

            def note(node: str, key: CacheKey) -> None:
                for each in notes:
                    each(node, key)

            yield note

    async def set_max_bytes(self, max_bytes: int | None) -> None:
        """Change every memory layer's RAM cap."""
        for layer in self._layers:
            if isinstance(layer, MemoryLRUCache):
                await layer.set_max_bytes(max_bytes)

    async def flush(self) -> None:
        """Wait for the disk writes admitted so far, for shutdown and tests."""
        for writer in list(self._writers.values()):
            await writer.flush()

    async def get(self, key: CacheKey) -> CachedResult | None:
        generation = self._generation
        async with self._key_locks.setdefault(key, asyncio.Lock()):
            for index, layer in enumerate(self._layers):
                if generation != self._generation:
                    break
                if not self._disk_enabled and isinstance(layer, DiskCacheStore):
                    continue
                hit = await layer.get(key)
                if generation != self._generation:
                    break
                if hit is not None:
                    # Persist a peer hit before admitting its clean RAM copy.
                    for faster in reversed(self._layers[:index]):
                        if generation != self._generation:
                            break
                        if isinstance(faster, MemoryLRUCache) and faster in self._spill_disks:
                            await faster.promote(key, hit)
                        else:
                            await faster.put(key, hit)
                    if generation != self._generation:
                        break
                    layer_name = getattr(layer, "cache_layer", f"layer-{index}")
                    self.hits += 1
                    self.hits_by_layer[layer_name] = self.hits_by_layer.get(layer_name, 0) + 1
                    self._hit_layer.set(layer_name)
                    return hit
        self.misses += 1
        self._hit_layer.set(None)
        return None

    async def put(self, key: CacheKey, outputs: Mapping[str, Value]) -> None:
        entry = CachedResult(outputs)
        transient = is_transient_cache_write()
        generation = self._generation
        async with self._key_locks.setdefault(key, asyncio.Lock()):
            if generation != self._generation:
                return
            for layer in self._layers:
                if generation != self._generation:
                    return
                if isinstance(layer, DiskCacheStore) and not self._disk_enabled:
                    continue
                if transient:
                    if isinstance(layer, MemoryLRUCache):
                        await layer.promote(key, entry)
                    elif isinstance(layer, DiskCacheStore):
                        continue
                    elif layer not in self._spill_disks.values():
                        await layer.put(key, entry)
                elif layer not in self._spill_disks.values():
                    await layer.put(key, entry)

    def drop_referencing(self, resource_id: str) -> int:
        self._generation += 1
        dropped = 0
        for layer in self._layers:
            dropper = getattr(layer, "drop_referencing", None)
            if callable(dropper):
                dropped += cast(int, dropper(resource_id))
        return dropped

    def clear(self) -> int:
        self._generation += 1
        for writer in self._writers.values():
            writer.cancel()
        dropped = 0
        for layer in self._layers:
            clearer = getattr(layer, "clear", None)
            if callable(clearer):
                dropped += cast(int, clearer())
        self._hit_layer.set(None)
        return dropped

    # -- governed consumer (dinkster_memory.Shedder, structurally) ---------

    def footprint(self, device: str) -> int:
        return sum(
            layer.footprint(device) for layer in self._layers if isinstance(layer, MemoryLRUCache)
        )

    async def shed(self, pressure: PressureSignal) -> int:
        """Evict from the memory layers; entries not on disk yet are written
        there first, so shedding frees memory without losing results."""
        freed = 0
        for layer in self._layers:
            if freed >= pressure.bytes_needed:
                break
            if isinstance(layer, MemoryLRUCache):
                freed += await layer.shed(
                    replace(pressure, bytes_needed=pressure.bytes_needed - freed)
                )
        return freed

    def take_hit_layer(self) -> str | None:
        """Return the source of the latest hit for engine telemetry."""
        layer = self._hit_layer.get()
        self._hit_layer.set(None)
        return layer
