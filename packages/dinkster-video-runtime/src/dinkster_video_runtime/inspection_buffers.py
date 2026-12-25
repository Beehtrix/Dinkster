"""Private read-only, demand-driven views of component array extents."""

from __future__ import annotations

import io
import math
import struct
import zlib
from collections.abc import Callable, Generator, Mapping
from dataclasses import replace
from typing import Any, BinaryIO, cast

from blake3 import blake3
from dinkster_values.image_codec import (
    IMAGE_COMPACT_MAGIC,
    borrow_image_array,
    compact_image_size,
    image_array_encoded_meta,
    image_encoded_meta,
    media_semantics,
    read_image_array_parts,
    read_image_recipe,
)
from dinkster_values.image_edits import ArrayPixelSource, EditedImage, EditedMedia
from dinkster_values.media_bytes import MediaExtent
from dinkster_values.media_work import check_media_work
from dinkster_values.storage import storage_dtype
from dinkster_values.video_codec import VideoInlineSource, video_buffer_materialization

SLICE_BYTES = 256 * 1024


class ComponentBuffer:
    """Pin exactly one logical array, never its exporter's adjacent allocation.

    Reads use logical C-order indexing. Noncontiguous inputs copy at most one
    bounded slice instead of normalizing the complete input allocation.
    """

    def __init__(
        self,
        array: Any = None,
        check: Callable[[], None] = check_media_work,
        *,
        encoded: memoryview | MediaExtent | None = None,
        prefix: bytes = b"",
    ) -> None:
        import numpy as np

        self.array = array
        self.encoded = encoded
        self.check_work = check
        self.aliases: list[ComponentBuffer] = []
        if encoded is not None:
            self.header = b""
            self.size = len(encoded)
            self.digest = self.identity()
            return
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header,
            {
                "shape": array.shape,
                "fortran_order": False,
                "descr": np.lib.format.dtype_to_descr(array.dtype),
            },
        )
        self.header = prefix + header.getvalue()
        self.size = len(self.header) + int(array.nbytes)
        self.digest = self.identity()

    def read(self, offset: int, size: int) -> bytes:
        if type(offset) is not int or type(size) is not int:
            raise ValueError("component extent requires integer bounds")
        if offset < 0 or size < 0 or size > SLICE_BYTES or offset + size > self.size:
            raise ValueError("component read exceeds its admitted byte extent")
        self.check_work()
        if self.encoded is not None:
            return (
                self.encoded.read(offset, size)
                if isinstance(self.encoded, MediaExtent)
                else bytes(self.encoded[offset : offset + size])
            )
        assert self.array is not None
        prefix = self.header[offset : min(offset + size, len(self.header))]
        start = max(offset, len(self.header)) - len(self.header)
        end = max(offset + size, len(self.header)) - len(self.header)
        if end == start:
            return prefix
        itemsize = self.array.dtype.itemsize
        first, last = start // itemsize, math.ceil(end / itemsize)
        # flat slicing owns only this slice, including for a strided view into
        # a larger shared allocation. No descriptor for that allocation leaves.
        data = self.array.flat[first:last].tobytes()
        return prefix + data[start - first * itemsize : end - first * itemsize]

    def identity(self) -> str:
        digest = blake3()
        for start in range(0, self.size, SLICE_BYTES):
            digest.update(self.read(start, min(SLICE_BYTES, self.size - start)))
        return "blake3:" + digest.hexdigest()

    def check(self) -> None:
        if self.identity() != self.digest:
            raise ValueError("component buffer changed during inspection")
        for alias in self.aliases:
            alias.check()

    def to_wire(self) -> dict[str, object]:
        return {"digest": self.digest, "size": self.size}

    def open(self) -> BinaryIO:
        return io.BufferedReader(SliceReader(self.size, self.read))

    def close(self) -> None:
        self.array = None
        self.encoded = None
        for alias in self.aliases:
            alias.close()
        self.aliases.clear()


class CompactComponentBuffer(ComponentBuffer):
    """Validate the complete compact stream, retaining only one read window."""

    def __init__(
        self,
        encoded: memoryview | MediaExtent,
        buffers: dict[str, ComponentBuffer],
        check: Callable[[], None],
        copy_budget: int = 0,
    ) -> None:
        self.encoded = encoded
        self.check_work = check
        self.buffers = buffers
        self.aliases: list[ComponentBuffer] = []
        self.header = b""
        prefix = (
            encoded.read(0, min(len(encoded), len(IMAGE_COMPACT_MAGIC) + 8))
            if isinstance(encoded, MediaExtent)
            else encoded
        )
        size = compact_image_size(prefix)
        assert size is not None
        self.size = size
        self.stream_size = size
        self.cursor: Generator[bytes] | None = None
        self.chunk = b""
        self.position = 0
        self.chunk_offset = 0
        self.original_digest = self.identity(complete=True)
        self.expanded_size = 0
        self.parts: tuple[tuple[int, ...], bool, Any, int, dict[str, object]] | None = None
        self.recipe: object | None = None
        try:
            if self.read(0, min(self.size, 6)) == b"\x93NUMPY":
                self.parts = read_image_array_parts(self.read, self.size)
                shape, _, dtype, offset, semantics = self.parts
                self.metadata = image_array_encoded_meta(shape, dtype, semantics)
                # Array assets expose the NPY extent, not the semantic trailer.
                # The original stream digest still protects those semantics.
                self.size = offset + math.prod(shape) * int(dtype.itemsize)
                self.digest = self.identity()
                _retain(self, buffers)
            else:
                self.digest = self.original_digest
                canonical = _retain(self, buffers)
                if isinstance(canonical, CompactComponentBuffer) and canonical is not self:
                    self.metadata = canonical.metadata
                    self.parts = canonical.parts
                    self.recipe = canonical.recipe
                    return
                used = sum(
                    item.expanded_size
                    for stored in buffers.values()
                    for item in (stored, *stored.aliases)
                    if isinstance(item, CompactComponentBuffer)
                )

                def charge(size: int) -> None:
                    if size > copy_budget - used - self.expanded_size:
                        raise ValueError("compact recipe exceeds the inspection copy budget")
                    self.expanded_size += size

                extent = MediaExtent(self.size, self.read, charge)
                # Validate portable facts before private sources change asset refs.
                # Structural slices and repeated inline leaves never expand the tree.
                self.metadata = _recipe_metadata(extent, copy_budget - used)
                self.recipe, _ = read_image_recipe(extent)
        finally:
            self.reset()

    def reset(self) -> None:
        if self.cursor is not None:
            self.cursor.close()
        self.cursor = None
        self.chunk = b""
        self.position = self.chunk_offset = 0

    def close(self) -> None:
        self.reset()
        # Recipe extents call back into this buffer. Break that cycle before
        # the enclosing encoded-payload borrow releases its mapped storage.
        self.recipe = None
        self.parts = None
        self.buffers = {}
        super().close()

    def chunks(self) -> Generator[bytes]:
        assert self.encoded is not None
        decoder = zlib.decompressobj()
        position = len(IMAGE_COMPACT_MAGIC) + 8
        total = 0
        pending: bytes | memoryview = b""
        while True:
            self.check_work()
            if not pending and position < len(self.encoded):
                pending = (
                    self.encoded.read(position, min(64 * 1024, len(self.encoded) - position))
                    if isinstance(self.encoded, MediaExtent)
                    else self.encoded[position : position + 64 * 1024]
                )
                position += len(pending)
            try:
                chunk = decoder.decompress(pending, SLICE_BYTES)
            except zlib.error as error:
                raise ValueError("invalid compact media stream") from error
            pending = decoder.unconsumed_tail
            total += len(chunk)
            if total > self.stream_size:
                raise ValueError("compact media payload length mismatch")
            if chunk:
                yield chunk
            if decoder.eof:
                if (
                    decoder.unused_data
                    or pending
                    or position != len(self.encoded)
                    or total != self.stream_size
                ):
                    raise ValueError("compact media payload length mismatch")
                return
            if not chunk and not pending and position == len(self.encoded):
                raise ValueError("compact media payload length mismatch")

    def identity(self, *, complete: bool = False) -> str:
        digest = blake3()
        remaining = self.stream_size if complete else self.size
        for chunk in self.chunks():
            digest.update(chunk[:remaining])
            remaining = max(0, remaining - len(chunk))
        return "blake3:" + digest.hexdigest()

    def check(self) -> None:
        if self.identity(complete=True) != self.original_digest:
            raise ValueError("compact component changed during inspection")
        for alias in self.aliases:
            alias.check()

    def read(self, offset: int, size: int) -> bytes:
        if type(offset) is not int or type(size) is not int:
            raise ValueError("component extent requires integer bounds")
        if offset < 0 or size < 0 or size > SLICE_BYTES or offset + size > self.size:
            raise ValueError("component read exceeds its admitted byte extent")
        self.check_work()
        # Only one compact input owns inflater state or a retained output chunk.
        for other in self.buffers.values():
            if isinstance(other, CompactComponentBuffer) and other is not self:
                other.reset()
        if offset < self.position:
            self.reset()
        if self.cursor is None:
            self.cursor = self.chunks()
        result = bytearray()
        end = offset + size
        while self.position < end:
            if self.chunk_offset == len(self.chunk):
                self.chunk = next(self.cursor)
                self.chunk_offset = 0
            count = min(len(self.chunk) - self.chunk_offset, end - self.position)
            skip = min(count, max(0, offset - self.position))
            result.extend(self.chunk[self.chunk_offset + skip : self.chunk_offset + count])
            self.position += count
            self.chunk_offset += count
        return bytes(result)


def _retain(buffer: ComponentBuffer, buffers: dict[str, ComponentBuffer]) -> ComponentBuffer:
    existing = buffers.get(buffer.digest)
    if existing is None:
        buffers[buffer.digest] = buffer
    elif existing is not buffer:
        existing.aliases.append(buffer)
    return existing if existing is not None else buffer


def _recipe_metadata(data: memoryview | MediaExtent, copy_budget: int) -> dict[str, object]:
    """Validate portable facts without exposing private borrowed asset identities.

    Nested VIDEO keeps its ordinary component representations. Charge their
    possible allocations before decoding, including compact expansion, rather
    than letting metadata validation bypass inspection's copy budget.
    """
    from dinkster_values.audio_codec import decode_audio

    remaining = copy_budget
    sources: dict[str, VideoInlineSource] = {}

    def materialize(kind: str, chunk: memoryview | MediaExtent) -> object:
        nonlocal remaining
        check_media_work()
        if kind == "source":
            buffer = ComponentBuffer(check=check_media_work, encoded=chunk)
            return sources.setdefault(
                buffer.digest, VideoInlineSource(buffer.size, buffer.digest, buffer.open)
            )
        prefix = (
            chunk.read(0, min(len(chunk), len(IMAGE_COMPACT_MAGIC) + 8))
            if isinstance(chunk, MediaExtent)
            else chunk
        )
        size = compact_image_size(prefix) if kind in ("images", "images-meta") else None
        allocation = len(chunk) if size is None else size
        if allocation > remaining:
            raise ValueError("recipe validation exceeds the inspection copy budget")
        remaining -= allocation
        chunk = memoryview(bytes(chunk)) if isinstance(chunk, MediaExtent) else chunk
        if kind == "images-meta":
            return image_encoded_meta(chunk)
        if kind == "images":
            return borrow_image_array(chunk)
        if kind == "audio":
            return decode_audio(chunk)
        return bytes(chunk)

    with video_buffer_materialization(materialize):
        return (
            read_image_recipe(data)[1]
            if isinstance(data, MediaExtent)
            else image_encoded_meta(data)
        )


def materialize_component(
    kind: str,
    data: memoryview | MediaExtent,
    buffers: dict[str, ComponentBuffer],
    check: Callable[[], None],
    copy_budget: int = 0,
) -> object:
    """Borrow validated codec storage while the snapshot owns its input lease."""
    if kind in ("images", "images-meta"):
        if bytes(data[: len(IMAGE_COMPACT_MAGIC)]) == IMAGE_COMPACT_MAGIC:
            buffer = next(
                (
                    item
                    for stored in buffers.values()
                    for item in (stored, *stored.aliases)
                    if isinstance(item, CompactComponentBuffer) and item.encoded is data
                ),
                None,
            )
            if buffer is None:
                buffer = CompactComponentBuffer(data, buffers, check, copy_budget)
            if kind == "images-meta":
                return buffer.metadata
            if buffer.parts is None:
                assert buffer.recipe is not None
                return buffer.recipe
            shape, fortran, dtype, offset, semantics = buffer.parts
            return EditedImage(
                source=ArrayPixelSource(
                    shape=shape,
                    storage_dtype=cast(str, buffer.metadata["storage_dtype"]),
                    dtype=str(dtype),
                    asset=buffers[buffer.digest],
                    data_offset=offset,
                    fortran_order=fortran,
                ),
                semantics=semantics,
            )
        from dinkster_values.image_codec import IMAGE_EDIT_MAGIC

        if (
            not isinstance(data, MediaExtent)
            and bytes(data[: len(IMAGE_EDIT_MAGIC)]) == IMAGE_EDIT_MAGIC
        ):
            view = data
            remaining = copy_budget

            def charge(size: int) -> None:
                nonlocal remaining
                if size > remaining:
                    raise ValueError("recipe exceeds the inspection copy budget")
                remaining -= size

            def read(offset: int, size: int) -> bytes:
                check()
                return bytes(view[offset : offset + size])

            data = MediaExtent(len(view), read, charge)
        if isinstance(data, MediaExtent):
            if kind == "images-meta":
                return _recipe_metadata(data, copy_budget)
            return read_image_recipe(data)[0]
        if kind == "images-meta":
            return image_encoded_meta(data)
        return borrow_image_array(data)
    if kind == "audio":
        from dinkster_values.audio_codec import decode_audio

        if isinstance(data, MediaExtent):
            if len(data) > copy_budget:
                raise ValueError("recipe audio exceeds the inspection copy budget")
            data = memoryview(bytes(data))

        def audio_source(chunk: memoryview, rate: int | None) -> ComponentBuffer:
            buffer = (
                ComponentBuffer(check=check, encoded=chunk)
                if rate is None
                else ComponentBuffer(
                    borrow_image_array(chunk), check, prefix=struct.pack("<Q", rate)
                )
            )
            return _retain(buffer, buffers)

        return decode_audio(data, source=audio_source)
    return _retain(ComponentBuffer(check=check, encoded=data), buffers)


def _prepare_audio(
    obj: object, buffers: dict[str, ComponentBuffer], check: Callable[[], None]
) -> object:
    from dinkster_values.audio_lazy import coerce_audio

    value = coerce_audio(obj)
    source = value["source"]
    if isinstance(source, Mapping) and "pcm" in source:
        pcm = cast(Mapping[str, Any], source)
        value["source"] = _retain(
            ComponentBuffer(pcm["pcm"], check, prefix=struct.pack("<Q", pcm["sample_rate"])),
            buffers,
        )
        value["probe"] = {**cast(Mapping[str, object], value["probe"]), "codec": "pcm_npy"}
    elif isinstance(source, bytes):
        value["source"] = _retain(ComponentBuffer(check=check, encoded=memoryview(source)), buffers)
    value["edits"] = [
        {"concat": [_prepare_audio(child, buffers, check) for child in edit["concat"]]}
        if "concat" in edit
        else edit
        for edit in cast(list[dict[str, Any]], value["edits"])
    ]
    return coerce_audio(value)


def prepare_components(
    obj: object,
    buffers: dict[str, ComponentBuffer],
    check: Callable[[], None] = check_media_work,
) -> object:
    """Replace only component storage; retain the effective VIDEO and edit tree."""
    import numpy as np

    def array_source(array: Any) -> ArrayPixelSource:
        created = ComponentBuffer(array, check)
        data_offset = len(created.header)
        buffer = _retain(created, buffers)
        return ArrayPixelSource(
            shape=tuple(array.shape),
            storage_dtype=storage_dtype(array),
            dtype=str(array.dtype),
            asset=buffer,
            data_offset=data_offset,
        )

    if isinstance(obj, EditedMedia):
        source = obj.source
        if isinstance(source, ArrayPixelSource) and source.raw_bytes is not None:
            from dinkster_values.image_edits import storage_numpy_dtype

            array = np.frombuffer(
                source.raw_bytes, dtype=storage_numpy_dtype(source.storage_dtype)
            ).reshape(source.shape)
            return replace(obj, source=array_source(array))
        return obj
    if isinstance(obj, Mapping):
        row = dict(cast(Mapping[str, object], obj))
        if "timeline" in row:
            return cast(object, obj)
        if "components" in row:
            components = dict(cast(Mapping[str, object], row["components"]))
            images = components["images"]
            components["images"] = (
                EditedImage(
                    source=array_source(images), semantics=media_semantics(cast(object, images))
                )
                if isinstance(images, np.ndarray)
                else prepare_components(images, buffers, check)
            )
            if components["audio"] is not None:
                components["audio"] = _prepare_audio(components["audio"], buffers, check)
            row["components"] = components
        if "complete_audio" in row:
            row["complete_audio"] = _prepare_audio(row["complete_audio"], buffers, check)
        if "edits" in row:
            row["edits"] = [
                prepare_components(edit, buffers, check)
                for edit in cast(list[object], row["edits"])
            ]
        if "concat" in row:
            row["concat"] = [
                prepare_components(clip, buffers, check)
                for clip in cast(list[object], row["concat"])
            ]
        return row
    return obj


class SliceReader(io.RawIOBase):
    def __init__(self, size: int, read: Callable[[int, int], bytes]) -> None:
        super().__init__()
        self.size = size
        self.fetch = read
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        position = offset + (self.position if whence == 1 else self.size if whence == 2 else 0)
        if whence not in (0, 1, 2) or not 0 <= position <= self.size:
            raise ValueError("component seek exceeds its admitted byte extent")
        self.position = position
        return position

    def readinto(self, target: Any) -> int:
        size = min(len(target), SLICE_BYTES, self.size - self.position)
        if not size:
            return 0
        data = self.fetch(self.position, size)
        if len(data) != size:
            raise ValueError("component slice response has the wrong length")
        target[:size] = data
        self.position += size
        return size
