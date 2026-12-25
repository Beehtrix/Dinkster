"""Private, descriptor-leased VIDEO snapshots for an engine's inspection child.

This transport carries facts, never grants. Its caller must authorize every
reader before preparing or reusing a snapshot. Portable VIDEO remains unchanged.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

from dinkster_store.primitives import open_read
from dinkster_values.builtin_types import VIDEO_TYPE
from dinkster_values.image_edits import (
    ArrayPixelSource,
    EditedMedia,
    VideoFileSource,
    VideoRecipeSource,
)
from dinkster_values.media_work import check_media_work
from dinkster_values.model import EncodedPayload, UnresolvablePayload, stable_hash
from dinkster_values.timeline_video import TimelineVideo
from dinkster_values.video_codec import (
    VIDEO_HEADER_LIMIT,
    VideoAssetSource,
    bind_video_sources,
    decode_video,
    encode_video,
    inspection_probe_evidence,
    known_video_probe,
    video_asset_wire,
    video_buffer_materialization,
    video_fingerprint,
    video_meta,
)

from .inspection_buffers import (
    ComponentBuffer,
    SliceReader,
    materialize_component,
    prepare_components,
)

SNAPSHOT_BYTES = 8 * 1024 * 1024
SOURCE_LIMIT = 128


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _fingerprint(fd: int) -> tuple[int, ...]:
    stat = os.fstat(fd)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class InspectionTooLarge(ValueError):
    """The value cannot enter the bounded inspection transport."""


class InspectionSnapshot:
    """Hold verified source handles until the receiving child has exited."""

    def __init__(
        self,
        obj: object,
        source_owner: AbstractContextManager[object] | None = None,
        ownership: str = "",
        check: Callable[[], None] = check_media_work,
        resolve: Callable[[Callable[[], None]], AbstractContextManager[object]] | None = None,
    ) -> None:
        self.resources = ExitStack()
        self.sources: dict[str, tuple[BinaryIO, dict[str, object], tuple[int, ...]]] = {}
        self.buffers: dict[str, ComponentBuffer] = {}
        self.probes: dict[str, list[str]] = {}
        self.ownership = ownership
        self.closed = False
        try:
            self.resources.enter_context(
                source_owner if source_owner is not None else nullcontext()
            )
            if resolve is not None:
                obj = self.resources.enter_context(resolve(check))
            if isinstance(obj, EncodedPayload):
                if obj.decoder is None:
                    raise UnresolvablePayload("VIDEO inspection requires the registered decoder")
                view = self.resources.enter_context(obj.borrow_data())
                with video_buffer_materialization(
                    lambda kind, data: materialize_component(
                        kind, data, self.buffers, check, SNAPSHOT_BYTES // 2
                    )
                ):
                    obj = cast(Callable[[memoryview], object], obj.decoder)(view)
            obj = prepare_components(obj, self.buffers, check)
            metadata = video_meta(obj)
            # Encoding joins chunks and then a complete payload. Reserve space
            # for those copies before invoking any component encoder.
            cost = cast(Mapping[str, int], metadata["cost"])
            if sum(cost.values()) + VIDEO_HEADER_LIMIT > SNAPSHOT_BYTES // 2:
                raise InspectionTooLarge("VIDEO inspection snapshot exceeds its copy budget")
            pending: list[tuple[object, Mapping[str, object]]] = []

            def source(value: VideoAssetSource) -> None:
                wire = video_asset_wire(value)
                digest = str(wire["digest"])
                handle = value.open()
                try:
                    fp = _fingerprint(handle.fileno())
                    if fp[2] != wire["size"] or not all(fp[:2]):
                        raise ValueError("inspection descriptor does not match its source")
                    previous = self.sources.get(digest)
                    if previous is not None:
                        if previous[2] != fp:
                            raise ValueError(
                                "inspection sources disagree about descriptor identity"
                            )
                        handle.close()
                        return
                    if len(self.sources) >= SOURCE_LIMIT:
                        raise InspectionTooLarge("too many inspection sources")
                    # The parent leases descriptors, not read-ahead buffers.
                    # Reopen the admitted inode without following a host path.
                    raw = open_read(f"/proc/self/fd/{handle.fileno()}", "rb", buffering=0)
                    try:
                        if _fingerprint(raw.fileno()) != fp:
                            raise ValueError("inspection descriptor was rebound")
                    except BaseException:
                        raw.close()
                        raise
                    handle.close()
                    handle = raw
                    self.resources.enter_context(handle)
                    self.sources[digest] = handle, wire, fp
                except BaseException:
                    handle.close()
                    raise

            def visit(value: object) -> None:
                if isinstance(value, ComponentBuffer):
                    return
                if isinstance(value, VideoAssetSource):
                    source(value)
                elif isinstance(value, EditedMedia):
                    visit(value.source)
                elif isinstance(value, VideoFileSource):
                    visit(value.source)
                elif isinstance(value, VideoRecipeSource):
                    visit(value.plain_video())
                elif isinstance(value, ArrayPixelSource):
                    visit(value.asset)
                    visit(value.shards)
                elif isinstance(value, Mapping):
                    row = cast(Mapping[str, object], value)
                    if "source" in row and isinstance(row.get("probe"), Mapping):
                        pending.append((row["source"], cast(Mapping[str, object], row["probe"])))
                    if isinstance(value, TimelineVideo) and value.factory is not None:
                        for ref in cast(list[Mapping[str, object]], metadata["asset_refs"]):
                            visit(value.factory(ref))
                    for item in row.values():
                        visit(item)
                elif isinstance(value, (list, tuple)):
                    for item in cast(list[object] | tuple[object, ...], value):
                        visit(item)

            visit(obj)
            for value, facts in pending:
                if isinstance(value, Mapping):
                    row = cast(Mapping[str, object], value)
                    wire = video_asset_wire(row.get("asset", row))
                    held = self.sources.get(str(wire["digest"]))
                    if held is None:
                        raise ValueError("inspection VIDEO source has no leased descriptor")
                    value = wire
                if isinstance(value, (bytes, VideoAssetSource)):
                    known = known_video_probe(facts, value)
                    if known is not None:
                        self.probes.setdefault(known[0], []).append(known[1].decode())
                elif isinstance(value, Mapping):
                    # A timeline reference has lost its local binding. Only a
                    # matching process-local cache entry can supply evidence.
                    bound = _WireSource(cast(Mapping[str, object], value))
                    known = known_video_probe(facts, bound)
                    if known is not None:
                        self.probes.setdefault(known[0], []).append(known[1].decode())
            self.payload = encode_video(obj)
            if len(self.payload) > SNAPSHOT_BYTES:
                raise InspectionTooLarge("encoded inspection VIDEO exceeds its copy budget")
            rows = [
                {"wire": wire, "fingerprint": fp, "fd": handle.fileno()}
                for handle, wire, fp in self.sources.values()
            ]
            self.header = _json(
                {
                    "sources": rows,
                    "probes": self.probes,
                    "buffers": [buffer.to_wire() for buffer in self.buffers.values()],
                    "ownership": ownership,
                }
            )
            if len(self.header) > VIDEO_HEADER_LIMIT:
                raise InspectionTooLarge("inspection evidence exceeds its header budget")
            self.admission = stable_hash([self.header, self.payload])
            self.key = stable_hash(
                [
                    _json(sorted((digest, fp) for digest, (_, _, fp) in self.sources.items())),
                    video_fingerprint(VIDEO_TYPE)(obj).encode(),
                    ownership.encode(),
                ]
            )
            self.check()
        except BaseException:
            self.close()
            raise

    @property
    def descriptors(self) -> tuple[int, ...]:
        return tuple(handle.fileno() for handle, _, _ in self.sources.values())

    def check(self) -> None:
        if self.closed or any(_fingerprint(h.fileno()) != fp for h, _, fp in self.sources.values()):
            raise ValueError("inspection descriptor lease is stale or closed")
        for buffer in self.buffers.values():
            buffer.check()

    def close(self) -> None:
        self.closed = True
        for buffer in self.buffers.values():
            buffer.close()
        self.buffers.clear()
        self.resources.close()


@dataclass
class _WireSource:
    wire: Mapping[str, object]

    def to_wire(self) -> dict[str, object]:
        return dict(self.wire)

    def open(self) -> BinaryIO:
        raise ValueError("inspection proof lookup cannot read a source")


@dataclass
class _DescriptorSource(_WireSource):
    fd: int
    fingerprint: tuple[int, ...]

    def check(self) -> None:
        if _fingerprint(self.fd) != self.fingerprint:
            raise ValueError("inspection descriptor changed")

    def open(self) -> BinaryIO:
        self.check()
        # dup() would share the seek position with concurrent streams. Linux
        # procfs opens the admitted inode with an independent file position.
        handle = open_read(Path(f"/proc/self/fd/{self.fd}"), "rb")
        try:
            if _fingerprint(handle.fileno()) != self.fingerprint:
                raise ValueError("inspection descriptor was rebound")
        except BaseException:
            handle.close()
            raise
        return handle


@dataclass
class _SliceSource(_WireSource):
    fetch: Callable[[str, int, int], bytes]

    def open(self) -> BinaryIO:
        digest, size = str(self.wire["digest"]), cast(int, self.wire["size"])
        return io.BufferedReader(
            SliceReader(size, lambda start, count: self.fetch(digest, start, count))
        )


class InspectionAdmission:
    """Single-use receiver for one privately supplied snapshot and exact FD set."""

    def __init__(
        self,
        expected: str,
        descriptors: tuple[int, ...],
        read: Callable[[str, int, int], bytes] | None = None,
    ) -> None:
        self.expected = expected
        self.descriptors = descriptors
        self.used = False
        self.sources: dict[str, _DescriptorSource] = {}
        self.probes: dict[str, tuple[bytes, ...]] = {}
        self.buffers: dict[str, _SliceSource] = {}
        self.read = read

    def restore(self, header: bytes, payload: bytes) -> dict[str, object]:
        if self.used:
            raise ValueError("inspection admission was already consumed")
        self.used = True
        if len(header) > VIDEO_HEADER_LIMIT or len(payload) > SNAPSHOT_BYTES:
            raise InspectionTooLarge("inspection admission exceeds its copy budget")
        if stable_hash([header, payload]) != self.expected:
            raise ValueError("inspection evidence belongs to another snapshot")
        metadata = json.loads(header)
        if set(metadata) != {"sources", "probes", "buffers", "ownership"}:
            raise ValueError("invalid inspection evidence")
        rows = metadata["sources"]
        if len(rows) > SOURCE_LIMIT or tuple(r["fd"] for r in rows) != self.descriptors:
            raise ValueError("inspection evidence belongs to different descriptors")
        for row in rows:
            wire = video_asset_wire(row["wire"])
            source = _DescriptorSource(wire, row["fd"], tuple(row["fingerprint"]))
            source.check()
            if source.fingerprint[2] != wire["size"] or str(wire["digest"]) in self.sources:
                raise ValueError("inspection source size or identity disagrees")
            self.sources[str(wire["digest"])] = source
        if len(rows) + len(metadata["buffers"]) > SOURCE_LIMIT:
            raise InspectionTooLarge("too many inspection sources")
        for row in metadata["buffers"]:
            wire = video_asset_wire(row)
            digest = str(wire["digest"])
            if self.read is None or digest in self.buffers or digest in self.sources:
                raise ValueError("invalid private component extent")
            self.buffers[digest] = _SliceSource(wire, self.read)
        self.probes = {
            key: tuple(value.encode() for value in values)
            for key, values in metadata["probes"].items()
        }
        with inspection_probe_evidence(self.probes):
            return bind_video_sources(decode_video(payload), self._resolve)

    def _resolve(self, wire: Mapping[str, object]) -> VideoAssetSource:
        buffer = self.buffers.get(str(wire["digest"]))
        if buffer is not None:
            if buffer.wire["size"] != wire["size"]:
                raise ValueError("VIDEO refers outside its component byte extent")
            return buffer
        source = self.sources.get(str(wire["digest"]))
        if source is None or source.wire["size"] != wire["size"]:
            raise ValueError("VIDEO refers outside its inspection descriptor lease")
        source.check()
        return source

    def check(self) -> None:
        for source in self.sources.values():
            source.check()
