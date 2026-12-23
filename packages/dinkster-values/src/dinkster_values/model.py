"""Core value envelope model (hazard H2: nothing crosses an edge raw).

Every value produced or consumed by a node - including primitives - is a
``Value``: a registered type id, cheap interrogable metadata, a content
fingerprint (the basis of location-independent cache keys), and a payload
accessed through a transport.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import mmap
import threading
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, cast, runtime_checkable

if TYPE_CHECKING:
    from .video_codec import VideoPlayback

TypeId = str
Fingerprint = str
TransportProfile = Literal["local_shm", "network_compact"]
TRANSPORT_LOCAL_SHM: TransportProfile = "local_shm"
TRANSPORT_NETWORK_COMPACT: TransportProfile = "network_compact"
type JsonValue = (
    None
    | bool
    | int
    | float
    | str
    | list["JsonValue"]
    | tuple["JsonValue", ...]
    | Mapping[str, "JsonValue"]
)


def _freeze_json_value(value: JsonValue) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item) for item in value)
    if not isinstance(cast("object", value), Mapping):
        raise TypeError(f"unsupported JSON value: {type(value).__name__}")
    return _freeze_json_mapping(value)


def _freeze_json_mapping(value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    frozen: dict[str, JsonValue] = {}
    for key, item in value.items():
        if not isinstance(cast("object", key), str):
            raise TypeError("JSON object keys must be strings")
        frozen[key] = _freeze_json_value(item)
    return MappingProxyType(frozen)


def editor_row_names(writes: object, reads: object, what: str) -> tuple[Mapping[str, str], ...]:
    """An editor's ``writes`` and ``reads``: its own name for a part -> a row id.

    The ids are checked against the body when the pack loads; here only the
    shape, and that no row is both written and read."""
    frozen: list[Mapping[str, str]] = []
    for name, value in (("writes", writes), ("reads", reads)):
        if not isinstance(value, Mapping):
            raise ValueError(f"{what} {name} must be a mapping of part names to row ids")
        items = cast("Mapping[object, object]", value)
        for part, row_id in items.items():
            if not isinstance(part, str) or not part or not isinstance(row_id, str) or not row_id:
                raise ValueError(f"{what} {name} maps non-empty part names to row ids")
        frozen.append(MappingProxyType(dict(cast("Mapping[str, str]", items))))
    both = set(frozen[0].values()) & set(frozen[1].values())
    if both:
        raise ValueError(f"{what}: {', '.join(sorted(both))} is in both writes and reads")
    return tuple(frozen)


@dataclass(frozen=True)
class CustomWidgetDescriptor:
    """Pack-defined input presentation transported as inert JSON data.

    ``writes`` and ``reads`` map the widget's own name for a part to the id of
    a row it writes or reads, so the widget assumes no row id."""

    widget_type: str
    params: Mapping[str, JsonValue] = field(
        default_factory=lambda: cast("Mapping[str, JsonValue]", {})
    )
    writes: Mapping[str, str] = field(default_factory=lambda: cast("Mapping[str, str]", {}))
    reads: Mapping[str, str] = field(default_factory=lambda: cast("Mapping[str, str]", {}))

    def __post_init__(self) -> None:
        if not isinstance(cast("object", self.widget_type), str) or not self.widget_type:
            raise ValueError("custom widget type must be a non-empty string")
        reserved = {
            "ASSET",
            "BOOLEAN",
            "COLOR",
            "COMBO",
            "COMPOSITOR",
            "CURVE",
            "MOUNT",
            "MULTI_COMBO",
            "NUMBER",
            "REPRESENTATIONS",
            "SAVE_TARGET",
            "STRING",
        }
        if self.widget_type in reserved:
            raise ValueError(f"custom widget type {self.widget_type!r} is reserved")
        if not isinstance(cast("object", self.params), Mapping):
            raise ValueError("custom widget params must be a mapping")
        for name in ("type", "writes", "reads"):
            if name in self.params:
                raise ValueError(f"custom widget params must not contain {name!r}")
        writes, reads = editor_row_names(self.writes, self.reads, "custom widget")
        object.__setattr__(self, "writes", writes)
        object.__setattr__(self, "reads", reads)
        try:
            frozen = _freeze_json_mapping(self.params)
        except (TypeError, ValueError) as exc:
            raise ValueError("custom widget params must be JSON-safe") from exc
        object.__setattr__(self, "params", frozen)


RESOURCES_META_KEY = "resources"
"""Well-known ValueMeta entry: a mapping of resource kind -> concrete
instance id(s) - one (``{"gpu": "cuda:1"}``) or several for a value that
spans devices (``{"gpu": ["cuda:0", "cuda:1"]}``, the multigpu case). A
value that owns hardware (a loaded model knows which device(s) it lives on)
declares it here via its type's meta fn; the engine reads it to bind a
consuming node's abstract ``occupies`` kinds to concrete admission lanes,
all of them for a spanning value. Scheduling metadata only - never part of
the fingerprint, so residency never touches cache identity."""

RESOURCE_ID_META_KEY = "resourceId"
"""Well-known ValueMeta entry: stable identity of owner-resolved state
this value *references* (a ResourceHandle, a compat resident stub).

A value carrying this key is a reference, not the bytes: whoever owns the
resource accounts its cost, so holders (caches) must exclude such values
from their own footprint - counting them twice would make the governor
see the same gigabytes in two consumers. The key also makes references
addressable: a cache can drop every entry referencing an identity, which
is the invalidate-then-release step of reclaiming the owner's memory
(DESIGN 3.10). May appear anywhere in a value tree - always read it
through lists.py's traversal helpers, never only off the top envelope."""

RESOURCE_REFS_META_KEY = "resourceRefs"
"""Additional owner-resolved resource identities referenced by one value.

Resident composites use this alongside RESOURCE_ID_META_KEY when their
lifetime depends on more than one independently releasable resource. Read
both keys through lists.py's traversal helpers."""

RESOURCE_OWNER_META_KEY = "resourceOwner"
"""Well-known ValueMeta entry: the process-instance token of the worker
that HOLDS the referenced resource (stage 6, execution dispatch).

Stamped by the producing side only - the process where the live object
actually resides (a resident codec's stub_meta, a local ResourceHandle's
meta fn) - and preserved unchanged by every relay: an intermediate
process must never rewrite provenance it did not create. The token is
:func:`process_instance_token`, so it names one worker LIFETIME: a
restarted worker has a new token, and a stub carrying a dead token is
known-unresolvable without a round trip. Dispatch reads it to pin
consumers of resident state to the owning worker; cache admission reads
it to reject entries whose owner lifetime ended. Ephemeral routing
identity only - NEVER part of a fingerprint or cache key (the same
model reloaded by a new worker lifetime is the same computation)."""

RESOURCE_PRODUCER_ARM_META_KEY = "resourceProducerArm"
"""Well-known ValueMeta entry: the full composed dispatch arm that
produced a resident reference. Unlike the owner token, this distinguishes
multiple bodies sharing one worker session and residency domain."""

_process_token: str | None = None


def process_instance_token() -> str:
    """This process's lifetime identity: one uuid4 hex, minted lazily on
    first use and stable until the process exits. Worker children announce
    it in the hello handshake and stamp it on resident envelopes they
    produce (RESOURCE_OWNER_META_KEY); the host compares the two to decide
    whether a resident reference can still resolve. Deliberately lazy so a
    spawn-imported module in a fresh child mints its own token."""
    global _process_token
    if _process_token is None:
        import uuid

        _process_token = uuid.uuid4().hex
    return _process_token


def stable_hash(parts: Iterable[bytes | bytearray | memoryview]) -> str:
    """Order-sensitive, length-prefixed hash of byte parts (collision-safe framing)."""
    h = hashlib.blake2b(digest_size=20)
    for part in parts:
        h.update(len(part).to_bytes(8, "big"))
        h.update(part)
    return h.hexdigest()


@dataclass(frozen=True)
class ValueMeta:
    """Cheap facts about a value (shape, dtype, length, ...) - interrogable
    without touching the payload."""

    entries: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        copied = dict(self.entries)
        resources = copied.get(RESOURCES_META_KEY)
        if isinstance(resources, Mapping):
            resource_entries = cast("Mapping[object, object]", resources)
            normalized: dict[str, object] = {}
            for key, value in resource_entries.items():
                normalized[str(key)] = (
                    tuple(cast("list[object]", value)) if isinstance(value, list) else value
                )
            copied[RESOURCES_META_KEY] = normalized
        # Keep a private copy rather than MappingProxyType: metadata must
        # remain JSON/pickle serializable at worker and cache boundaries.
        object.__setattr__(self, "entries", copied)

    def get(self, key: str, default: object = None) -> object:
        return self.entries.get(key, default)

    @property
    def codec_entries(self) -> Mapping[str, object]:
        """Type metadata excludes the host's diagnostic producer attribution."""
        if "producer.pack" not in self.entries:
            return self.entries
        return {key: value for key, value in self.entries.items() if key != "producer.pack"}


@runtime_checkable
class Payload(Protocol):
    """How to actually get at the bytes/object. Which transport backs a value
    is a placement decision, never a node concern (hazard H9)."""

    @property
    def transport(self) -> str: ...  # read-only: frozen implementations satisfy it

    def load(self) -> object: ...


@dataclass(frozen=True)
class PyObjPayload:
    """Same-process fast path: zero overhead when nothing crosses a real boundary."""

    obj: object
    transport: str = "pyobj"

    def load(self) -> object:
        return self.obj


@dataclass(frozen=True)
class InlinePayload:
    """Encoded bytes carried with the envelope; decodes on demand."""

    data: bytes
    decoder: Callable[[bytes], object]
    transport: str = "inline"

    def load(self) -> object:
        return self.decoder(self.data)


class UnresolvablePayload(Exception):
    """A payload's object form cannot be produced in this process (its type
    is not registered here). The envelope stays inspectable and the encoded
    bytes stay relayable - only ``load()`` is off the table."""


@dataclass(frozen=True)
class DetachedPayload:
    """Stands in for a payload this envelope's holder does not keep.

    The envelope stays inspectable (type, fingerprint, metadata). The value
    itself belongs to another holder, such as the cache, and is read there."""

    transport: str = "detached"

    def load(self) -> object:
        raise UnresolvablePayload("this record keeps the value's description, not the value")


class _EncodedBufferStorage:
    """Owned encoded buffer whose backing resource may outlive its sender."""

    def __init__(self, view: memoryview, size: int, release: Callable[[], None]) -> None:
        self._view: memoryview | None = view
        self._size = size
        self._release = release
        self._materialized: bytes | None = None
        self._borrows = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            if self._materialized is not None:
                return len(self._materialized)
            return self._size

    def materialize(self) -> bytes:
        with self._lock:
            if self._materialized is None:
                assert self._view is not None
                self._materialized = bytes(self._view[: self._size])
                self._close_mapping_if_unused()
            return self._materialized

    @contextmanager
    def borrow(self) -> Generator[memoryview]:
        with self._lock:
            if self._materialized is not None:
                view = memoryview(self._materialized)
                mapped = False
            else:
                assert self._view is not None
                view = self._view.toreadonly()
                if view.nbytes != self._size:
                    sized_view = view[: self._size]
                    view.release()
                    view = sized_view
                self._borrows += 1
                mapped = True
        try:
            yield view
        finally:
            view.release()
            if mapped:
                with self._lock:
                    self._borrows -= 1
                    self._close_mapping_if_unused()

    def _close_mapping_if_unused(self) -> None:
        if self._materialized is None or self._borrows or self._view is None:
            return
        self._view.release()
        self._view = None
        self._release()

    def close(self) -> None:
        with self._lock:
            if self._view is None:
                return
            self._view.release()
            self._view = None
            self._release()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


type DeferredBody = bytes | mmap.mmap


class _EncodedDeferredStorage:
    """Deferred worker-resident handle materialized lazily on demand."""

    def __init__(
        self,
        handle_id: str,
        owner: str,
        size: int,
        materialize_async: Callable[[TransportProfile], Awaitable[DeferredBody]],
        release: Callable[[], None],
        available: Callable[[], bool] | None,
    ) -> None:
        self._handle_id = handle_id
        self._owner = owner
        self.available = available
        self._size = size
        self._materialize_async = materialize_async
        self._release = release
        self._materialized: DeferredBody | None = None
        self._released = False
        self._lock = threading.Lock()
        self._inflight: dict[int, asyncio.Future[DeferredBody]] = {}

    def __len__(self) -> int:
        with self._lock:
            if self._materialized is not None:
                return len(self._materialized)
            return self._size

    @property
    def handle_ref(self) -> tuple[str, str] | None:
        with self._lock:
            if self._released and self._materialized is not None:
                return None
            return (self._owner, self._handle_id)

    @property
    def is_materialized(self) -> bool:
        with self._lock:
            return self._materialized is not None

    async def ensure_materialized(
        self, profile: TransportProfile = TRANSPORT_LOCAL_SHM
    ) -> DeferredBody:
        with self._lock:
            if self._materialized is not None:
                return self._materialized
        loop = asyncio.get_running_loop()
        loop_key = id(loop)
        with self._lock:
            if self._materialized is not None:
                return self._materialized
            existing = self._inflight.get(loop_key)
            if existing is None:
                fut: asyncio.Future[DeferredBody] = loop.create_future()
                self._inflight[loop_key] = fut
                is_owner = True
            else:
                fut = existing
                is_owner = False
        if not is_owner:
            return await asyncio.shield(fut)
        try:
            data = await self._materialize_async(profile)
            release_now = False
            with self._lock:
                if self._materialized is None:
                    self._materialized = data
                result = self._materialized
                if not self._released:
                    self._released = True
                    release_now = True
                self._inflight.pop(loop_key, None)
            if release_now:
                with suppress(Exception):
                    self._release()
            if not fut.done():
                fut.set_result(result)
            return result
        except BaseException as exc:
            with self._lock:
                self._inflight.pop(loop_key, None)
            if not fut.done():
                if isinstance(exc, asyncio.CancelledError):
                    fut.cancel()
                else:
                    fut.set_exception(exc)
                    fut.exception()
            raise

    async def read_resident(self, profile: TransportProfile = TRANSPORT_LOCAL_SHM) -> bytes:
        """The value's bytes for a reader that leaves it where it lives.

        Unlike ``ensure_materialized`` this keeps the worker handle and holds
        no copy here, so later consumers in the owning process still receive
        the handle."""
        return bytes(await self.read_buffer(profile))

    async def read_buffer(self, profile: TransportProfile) -> DeferredBody:
        """Pin the received mapping without converting it into owned bytes."""
        with self._lock:
            if self._materialized is not None:
                return self._materialized
        return await self._materialize_async(profile)

    def materialize(self) -> bytes:
        with self._lock:
            if self._materialized is not None:
                self._materialized = bytes(self._materialized)
                return self._materialized
        raise UnresolvablePayload(
            f"deferred worker handle {self._handle_id!r} requires async "
            "materialization before synchronous byte access"
        )

    @contextmanager
    def borrow(self) -> Generator[memoryview]:
        # Each view pins the exporter even if another reader requests bytes
        # and replaces the mapping, or the last cache entry is evicted.
        with self._lock:
            data = self._materialized
        view = memoryview(data if data is not None else self.materialize()).toreadonly()
        try:
            yield view
        finally:
            view.release()

    def close(self) -> None:
        release_now = False
        with self._lock:
            if not self._released:
                self._released = True
                release_now = True
        if release_now:
            with suppress(Exception):
                self._release()

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class BufferDecoder:
    """A codec that retains no reference to the borrowed buffer after decoding."""

    decode: Callable[[bytes | memoryview], object]

    def __call__(self, data: bytes | memoryview) -> object:
        return self.decode(data)


@dataclass(frozen=True)
class EncodedPayload:
    """A payload carried as its type codec's bytes - arrived over a process
    boundary, referenced as a soft-resident worker handle, or rehydrated from a
    persistent cache.

    Keeps the encoded form, either as owned bytes, an owned read-only buffer
    mapping, or a deferred soft-resident worker handle. Relaying borrows that
    form without a copy; ``data`` materializes stable owned bytes only when a
    consumer explicitly needs them. A process that cannot decode the type can
    still carry, cache, interrogate, and forward the value - only ``load()``
    needs the type registered where it runs (hazard H2).
    """

    type_id: str
    data: bytes
    decoder: Callable[[bytes], object] | None
    transport: str = "inline"
    storing: str | None = None
    """The pack whose codec wrote these bytes, when the writer recorded it."""
    _encoded: ClassVar[bytes | _EncodedBufferStorage | _EncodedDeferredStorage]

    def __init__(
        self,
        type_id: str,
        data: bytes,
        decoder: Callable[[bytes], object] | None,
        transport: str = "inline",
        storing: str | None = None,
    ) -> None:
        object.__setattr__(self, "type_id", type_id)
        object.__setattr__(self, "_encoded", data)
        object.__setattr__(self, "decoder", decoder)
        object.__setattr__(self, "transport", transport)
        object.__setattr__(self, "storing", storing)

    @classmethod
    def from_buffer(
        cls,
        type_id: str,
        view: memoryview,
        decoder: Callable[[bytes], object] | None,
        transport: str,
        release: Callable[[], None],
        size: int | None = None,
        storing: str | None = None,
    ) -> EncodedPayload:
        """Take ownership of ``view`` and release its backing store when unused."""
        logical_size = view.nbytes if size is None else size
        if logical_size < 0 or logical_size > view.nbytes:
            raise ValueError("encoded buffer size must fit its backing view")
        payload = cls(type_id, b"", decoder, transport, storing)
        object.__setattr__(
            payload,
            "_encoded",
            _EncodedBufferStorage(view, logical_size, release),
        )
        return payload

    @classmethod
    def from_deferred(
        cls,
        type_id: str,
        handle_id: str,
        owner: str,
        size: int,
        decoder: Callable[[bytes], object] | None,
        materialize_async: Callable[[TransportProfile], Awaitable[DeferredBody]],
        release: Callable[[], None],
        storing: str | None = None,
        available: Callable[[], bool] | None = None,
    ) -> EncodedPayload:
        """Create a soft-resident handle payload materialized lazily on demand."""
        if size < 0:
            raise ValueError("deferred handle size must be non-negative")
        payload = cls(type_id, b"", decoder, "handle", storing)
        object.__setattr__(
            payload,
            "_encoded",
            _EncodedDeferredStorage(handle_id, owner, size, materialize_async, release, available),
        )
        return payload

    @property
    def handle_available(self) -> bool:
        """A daemon can outlive the conversation that held these bytes."""
        encoded = object.__getattribute__(self, "_encoded")
        return (
            not isinstance(encoded, _EncodedDeferredStorage)
            or encoded.is_materialized
            or encoded.available is None
            or encoded.available()
        )

    @property
    def handle_ref(self) -> tuple[str, str] | None:
        encoded = object.__getattribute__(self, "_encoded")
        if isinstance(encoded, _EncodedDeferredStorage):
            return encoded.handle_ref
        return None

    @property
    def is_deferred_unmaterialized(self) -> bool:
        encoded = object.__getattribute__(self, "_encoded")
        return isinstance(encoded, _EncodedDeferredStorage) and not encoded.is_materialized

    async def prepare_relay(self, profile: TransportProfile) -> None:
        encoded = object.__getattribute__(self, "_encoded")
        if isinstance(encoded, _EncodedDeferredStorage):
            await encoded.ensure_materialized(profile)

    async def materialize_async(self, profile: TransportProfile = TRANSPORT_LOCAL_SHM) -> bytes:
        await self.prepare_relay(profile)
        return self.data

    async def read_resident_async(self, profile: TransportProfile = TRANSPORT_LOCAL_SHM) -> bytes:
        """Encoded bytes without retiring a worker handle or keeping a copy.

        For readers such as cache persistence that run beside the graph: the
        value stays resident in its worker, so the next consumer there still
        gets it by handle."""
        encoded = object.__getattribute__(self, "_encoded")
        if isinstance(encoded, _EncodedDeferredStorage):
            return await encoded.read_resident(profile)
        return self.data

    async def readable_here_async(
        self, profile: TransportProfile = TRANSPORT_LOCAL_SHM
    ) -> EncodedPayload:
        """A payload whose bytes are readable in this process.

        A value still resident in a worker is read for the caller alone: the
        worker keeps it, and the returned payload is the only owner of the
        bytes read. Raises UnresolvablePayload when the worker no longer
        holds the value."""
        if not self.is_deferred_unmaterialized:
            return self
        encoded = self._encoded
        assert isinstance(encoded, _EncodedDeferredStorage)
        data = await encoded.read_buffer(profile)
        if isinstance(data, bytes):
            return EncodedPayload(self.type_id, data, self.decoder, storing=self.storing)
        return EncodedPayload.from_buffer(
            self.type_id,
            memoryview(data),
            self.decoder,
            "shm",
            lambda: None,
            storing=self.storing,
        )

    def __getattribute__(self, name: str) -> object:
        if name == "data":
            encoded = object.__getattribute__(self, "_encoded")
            return encoded if isinstance(encoded, bytes) else encoded.materialize()
        return object.__getattribute__(self, name)

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (
            EncodedPayload,
            (self.type_id, self.data, self.decoder, self.transport, self.storing),
        )

    @property
    def size(self) -> int:
        return len(self._encoded)

    @contextmanager
    def borrow_data(self) -> Generator[memoryview]:
        """Borrow a read-only encoded view, pinning its backing store."""
        encoded = self._encoded
        if isinstance(encoded, bytes):
            view = memoryview(encoded)
            try:
                yield view
            finally:
                view.release()
        else:
            with encoded.borrow() as view:
                yield view

    def restamped(self, type_id: str, decoder: Callable[[bytes], object] | None) -> EncodedPayload:
        """Share these codec bytes under an equivalent type stamp."""
        payload = EncodedPayload(type_id, b"", decoder, self.transport)
        object.__setattr__(payload, "_encoded", self._encoded)
        return payload

    def load(self) -> object:
        if self.decoder is None:
            raise UnresolvablePayload(
                f"value type '{self.type_id}' is not registered in this process; "
                "the payload can only be resolved where the type is registered"
            )
        if isinstance(self._encoded, _EncodedBufferStorage) and isinstance(
            self.decoder, BufferDecoder
        ):
            with self.borrow_data() as view:
                return self.decoder(view)
        return self.decoder(self.data)


@dataclass(frozen=True)
class Value:
    """The envelope. Node authors never construct these; worker shims do."""

    type_id: TypeId
    fingerprint: Fingerprint
    meta: ValueMeta
    payload: Payload
    # Private worker evidence follows only this admitted value, never persisted
    # metadata, public descriptors, or a content-addressed grant cache.
    video_playback: VideoPlayback | None = field(default=None, compare=False, repr=False)

    def resolve(self) -> object:
        return self.payload.load()
