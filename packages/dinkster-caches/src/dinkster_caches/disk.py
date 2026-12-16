"""DiskCacheStore: cache entries that survive the process (DESIGN 3.4).

Layout under one root:

- ``cas/`` - payload bytes, content-addressed (DiskCAS). Blobs are shared:
  two entries whose outputs carry identical bytes store them once.
- ``entries/<hash-of-key>.json`` - one manifest per cache key (wire.py's
  format, verbatim - the same shape the peer endpoint serves).

Because fingerprints travel in the envelope and cache keys derive from
them, a manifest written by one process is a hit in any other - restart
persistence and cross-machine sharing are the same mechanism. A lock file
serializes manifest publication, trimming, and garbage collection across
store instances and processes sharing the root. Queued-write cancellation
is store-local; overlapping writes from another store serialize in lock
order and can publish after an invalidation.

What never lands here: entries carrying resource stubs (references to live
process state - dangling after restart) and values with no bytes to store
(unregistered type, payload never encoded). Refusal is silent and total
per entry; the memory layer above still serves those within the run.

Budgeting is self-contained: after each put, evict least-recently-used
manifests (mtime is the LRU clock, refreshed on hit) until under
``max_bytes``, then drop CAS blobs no remaining manifest references.
Entries and blobs are separate concepts: eviction of one key never deletes
bytes another key still needs. Governor-driven shedding of *disk* is
deliberately not wired yet - disk is not a governed device today.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar, cast

from dinkster_assets import AssetError
from dinkster_store.primitives import replace_file
from dinkster_values import GIBIBYTE

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from dinkster_protocol import CachedResult, CacheKey, is_transient_cache_write
from dinkster_values import (
    EncodedPayload,
    TypeRegistry,
    UnresolvablePayload,
    Value,
    iter_value_tree,
    stable_hash,
    value_resource_ids,
)

from .cas import DiskCAS, StagedBlob
from .wire import (
    encode_entry,
    entry_from_wire_sync,
    entry_to_wire,
    iter_manifest_payloads,
    manifest_asset_references,
)

DEFAULT_DISK_CACHE_BYTES = 10 * GIBIBYTE
_log = logging.getLogger("dinkster.caches.disk")
DEFAULT_MAX_BYTES = DEFAULT_DISK_CACHE_BYTES

_ROOT_LOCKS_GUARD = threading.Lock()
_ROOT_LOCKS: dict[str, threading.RLock] = {}
_T = TypeVar("_T")


def _root_thread_lock(root: Path) -> threading.RLock:
    key = str(root.resolve())
    with _ROOT_LOCKS_GUARD:
        return _ROOT_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def _exclusive_file_lock(path: Path) -> Generator[None, None, None]:
    """Cross-platform advisory lock for one cache root."""
    with path.open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    if (
                        exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)
                        and getattr(exc, "winerror", None) != 33
                    ):
                        raise
                    time.sleep(0.05)
                else:
                    break
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def clear_disk_cache(store: DiskCacheStore) -> None:
    """Remove everything ``store`` holds and log how much that was."""
    removed = store.used_bytes()
    store.clear()
    _log.info("removed %d bytes of execution cache from %s", removed, store.root)


class DiskCacheStore:
    cache_layer = "disk"

    def __init__(
        self,
        root: Path,
        registry: TypeRegistry,
        *,
        max_bytes: int = DEFAULT_DISK_CACHE_BYTES,
    ) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        self._registry = registry
        self._max_bytes = max_bytes
        self._cas = DiskCAS(root / "cas")
        self._entries_dir = root / "entries"
        self._entries_dir.mkdir(parents=True, exist_ok=True)
        self._thread_lock = _root_thread_lock(root)
        self._lock_path = root / ".lock"
        self._pending_writes: dict[CacheKey, object] = {}
        self._invalidate_asset_references: Callable[[], None] | None = None
        # Bytes on disk as of the last write or removal; every write trims
        # and every removal collects blobs, and both measure the directory.
        self._used = 0
        self.hits = 0
        self.misses = 0
        self._with_lock(self._recover)

    def set_asset_reference_invalidator(self, invalidate: Callable[[], None]) -> None:
        """Bind each store, including aliases sharing a root, before publishing completeness."""
        with self._thread_lock:
            if self._invalidate_asset_references not in (None, invalidate):
                raise ValueError("disk cache already has an asset reference publisher")
            self._invalidate_asset_references = invalidate

    @property
    def root(self) -> Path:
        return self._entries_dir.parent

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def set_max_bytes(self, max_bytes: int) -> None:
        """Change the budget; a lower budget evicts down to it at once."""
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        self._max_bytes = max_bytes
        self._with_lock(self._trim)

    def used_bytes(self) -> int:
        """Bytes the store's entries and payloads occupied after its last
        write or removal."""
        return self._used

    def _entry_path(self, key: CacheKey) -> Path:
        return self._entries_dir / (stable_hash([key.encode("utf-8")]) + ".json")

    # -- CacheStore -------------------------------------------------------

    async def get(self, key: CacheKey) -> CachedResult | None:
        entry = await asyncio.to_thread(self._with_lock, self._get, key)
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        return entry

    async def put(self, key: CacheKey, outputs: Mapping[str, Value]) -> None:
        if is_transient_cache_write():
            return
        if any(value_resource_ids(value) for value in outputs.values()):
            return  # references live process state; never persisted
        # Values still resident in a worker are read for this write only: the
        # handle stays live and no copy is kept, so the owning process keeps
        # receiving the value by handle.
        resident: dict[int, bytes] = {}
        try:
            for top in outputs.values():
                for child in iter_value_tree(top):
                    payload = child.payload
                    if isinstance(payload, EncodedPayload) and payload.is_deferred_unmaterialized:
                        resident[id(payload)] = await payload.read_resident_async()
        except (UnresolvablePayload, OSError, RuntimeError):
            return
        token = object()
        self._pending_writes[key] = token
        try:
            await asyncio.to_thread(self._encode_and_put_pending, key, outputs, token, resident)
        finally:
            if self._pending_writes.get(key) is token:
                del self._pending_writes[key]

    def _encode_and_put_pending(
        self,
        key: CacheKey,
        outputs: Mapping[str, Value],
        token: object,
        resident: Mapping[int, bytes],
    ) -> None:
        if self._pending_writes.get(key) is not token:
            return
        encoded = encode_entry(outputs, self._registry, resident)
        if encoded is None:
            return  # structurally unpersistable (stubs / no bytes); not an error
        # Payload bytes are written before taking the store lock, so lookups
        # and other publications wait only for the renames and the manifest.
        staged: list[StagedBlob] = []

        def stage(data: bytes) -> str:
            staged.append(blob := self._cas.stage(data))
            return blob.digest

        try:
            manifest = entry_to_wire(key, encoded, stage)
            self._with_lock(self._put_pending, key, manifest, staged, token)
        finally:
            for blob in staged:
                blob.discard()

    def _put_pending(
        self, key: CacheKey, manifest: dict[str, Any], staged: list[StagedBlob], token: object
    ) -> None:
        # This store's invalidation can precede a queued writer taking the lock.
        if self._pending_writes.get(key) is token:
            if self._invalidate_asset_references is not None:
                self._invalidate_asset_references()
            self._put(key, manifest, staged)

    # -- invalidation (ReleaseGuard contract) -----------------------------

    def drop_referencing(self, resource_id: str) -> int:
        """Nothing referencing a live resource is ever persisted (put
        refuses stub entries), so there is never anything to drop."""
        return 0

    def clear(self) -> int:
        """Remove every manifest and its now-orphaned payload blobs."""
        self._pending_writes.clear()
        return self._with_lock(self._clear)

    def discard(self, key: CacheKey) -> None:
        """Invalidate a replaced key, including this store's queued publication."""
        self._pending_writes.pop(key, None)
        self._with_lock(self._discard, key)

    @contextmanager
    def hold_asset_references(self) -> Generator[frozenset[str]]:
        """Hold existing manifest publication barriers while inspecting external roots.

        This is not a deletion grant: queued publishers and other reference
        owners still require the asset collector's common barrier.
        """
        with self._thread_lock, _exclusive_file_lock(self._lock_path):
            try:
                if self._entries_dir.is_symlink():
                    raise AssetError("cache reference directory must not be a symlink")
                referenced: set[str] = set()
                for path in self._manifests():
                    if path.is_symlink():
                        raise AssetError("cache reference manifest must not be a symlink")
                    manifest = self._read_manifest(path)
                    if manifest is None:
                        raise AssetError("cache reference manifest is unavailable")
                    referenced.update(manifest_asset_references(manifest, self._registry))
            except OSError as exc:
                raise AssetError("cache reference state is unavailable") from exc
            yield frozenset(referenced)

    def _discard(self, key: CacheKey) -> None:
        path = self._entry_path(key)
        if path.exists():
            self._remove_entry(path)
            self._gc_blobs()

    # -- peer export (the server's cache-sharing endpoints call these) ----

    async def entry_wire(self, key: str) -> Mapping[str, Any] | None:
        """The raw manifest for a key - what GET /cache/entry/{key} serves."""
        return await asyncio.to_thread(self._with_lock, self._entry_wire, key)

    async def blob(self, digest: str) -> bytes | None:
        """Verified blob bytes - what GET /cache/cas/{digest} serves."""
        return await asyncio.to_thread(self._cas.get, digest)

    # -- blocking internals (called via to_thread) -------------------------

    def _with_lock(self, operation: Callable[..., _T], *args: Any) -> _T:
        with self._thread_lock, _exclusive_file_lock(self._lock_path):
            return operation(*args)

    def _get(self, key: CacheKey) -> CachedResult | None:
        path = self._entry_path(key)
        wire = self._read_manifest(path)
        if wire is None or wire.get("key") != key:
            return None

        def fetch_blob(digest: str, size: int) -> bytes | None:
            del size
            try:
                return self._cas.get(digest)
            except ValueError:
                return None

        entry = entry_from_wire_sync(wire, fetch_blob, self._registry)
        if entry is None:
            # The lock prevents a same-key replacement from landing between
            # this read and removal of its unservable manifest.
            self._remove_entry(path)
            self._gc_blobs()
            return None
        with contextlib.suppress(OSError):
            os.utime(path)  # LRU clock
        return entry

    def _put(self, key: CacheKey, manifest: dict[str, Any], staged: list[StagedBlob]) -> None:
        try:
            for blob in staged:
                self._cas.publish(blob)
            self._write_entry(key, manifest)
        except BaseException:
            self._gc_blobs()
            raise
        self._trim()

    def _entry_wire(self, key: str) -> Mapping[str, Any] | None:
        path = self._entry_path(key)
        wire = self._read_manifest(path)
        if wire is None or wire.get("key") != key:
            return None
        with contextlib.suppress(OSError):
            os.utime(path)
        return wire

    @staticmethod
    def _read_manifest(path: Path) -> dict[str, Any] | None:
        try:
            raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        return cast("dict[str, Any]", raw)

    @staticmethod
    def _remove_entry(path: Path) -> None:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()

    def _write_entry(self, key: CacheKey, manifest: dict[str, Any]) -> None:
        path = self._entry_path(key)
        tmp = self._entries_dir / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
            replace_file(tmp, path, durable=False)
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()

    def _manifests(self) -> list[Path]:
        return [p for p in self._entries_dir.iterdir() if p.suffix == ".json"]

    def _trim(self) -> None:
        """Evict LRU manifests until under budget, then GC orphaned blobs in O(M + B)."""
        manifests = self._manifests()
        total = self._used = self._disk_usage(manifests)
        if total <= self._max_bytes:
            return
        manifest_info: list[tuple[float, int, Path, tuple[str, ...]]] = []
        refcounts: dict[str, int] = {}
        manifest_bytes = 0
        for path in manifests:
            try:
                st = path.stat()
            except OSError:
                continue
            manifest = self._read_manifest(path)
            if manifest is None:
                self._remove_entry(path)
                continue
            digests = tuple(
                {
                    digest
                    for payload in iter_manifest_payloads(manifest)
                    if isinstance((digest := payload.get("digest")), str)
                }
            )
            for digest in digests:
                refcounts[digest] = refcounts.get(digest, 0) + 1
            manifest_bytes += st.st_size
            manifest_info.append((st.st_mtime, st.st_size, path, digests))

        blob_sizes: dict[str, int] = {}
        cas_bytes = 0
        for digest in self._cas.digests():
            if refcounts.get(digest, 0) == 0:
                self._cas.delete(digest)
                continue
            resolved = self._cas.resolve(digest)
            size = 0
            if resolved is not None:
                with contextlib.suppress(OSError):
                    size = resolved.stat().st_size
            blob_sizes[digest] = size
            cas_bytes += size

        total = self._used = manifest_bytes + cas_bytes
        manifest_info.sort(key=lambda item: item[0])
        for _mtime, entry_size, path, digests in manifest_info:
            if total <= self._max_bytes:
                break
            self._remove_entry(path)
            total -= entry_size
            for digest in digests:
                remaining = refcounts.get(digest, 0) - 1
                if remaining <= 0:
                    refcounts.pop(digest, None)
                    self._cas.delete(digest)
                    total -= blob_sizes.pop(digest, 0)
                else:
                    refcounts[digest] = remaining
        self._used = total

    def _recover(self) -> None:
        """Remove interrupted publications and enforce the current budget."""
        for path in self._entries_dir.iterdir():
            if path.suffix == ".tmp":
                self._remove_entry(path)
            elif path.suffix == ".json" and self._read_manifest(path) is None:
                self._remove_entry(path)
        self._gc_blobs()
        self._trim()

    def _clear(self) -> int:
        manifests = self._manifests()
        for path in manifests:
            self._remove_entry(path)
        self._gc_blobs()
        return len(manifests)

    def _disk_usage(self, manifests: list[Path]) -> int:
        return self._cas.total_bytes() + sum(
            path.stat().st_size for path in manifests if path.is_file()
        )

    def _gc_blobs(self) -> None:
        referenced: set[str] = set()
        for path in self._manifests():
            manifest = self._read_manifest(path)
            if manifest is None:
                continue
            for payload in iter_manifest_payloads(manifest):
                digest = payload.get("digest")
                if isinstance(digest, str):
                    referenced.add(digest)
        for digest in self._cas.digests():
            if digest not in referenced:
                self._cas.delete(digest)
        self._used = self._disk_usage(self._manifests())
