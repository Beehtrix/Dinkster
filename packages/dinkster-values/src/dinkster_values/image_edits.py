"""Immutable recorded-edit IMAGE and MASK values and bounded window reader.

An :class:`EditedImage` or :class:`EditedMask` carries an immutable source
descriptor (video file, video recipe, or array), normalized
media semantics, and an immutable ordered tuple of validated edit descriptors.

- Appending an edit returns a new value sharing the immutable source.
- Metadata (:meth:`EditedMedia.effective_facts`, ``.shape``, ``.storage_dtype``)
  is computed without opening or decoding pixels.
- :class:`MediaWindowReader` evaluates requested frame windows in bounded
  working memory and always returns fresh caller-owned writable numpy arrays.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Any, cast

from .limits import MEDIA_MAX_ARRAY_SHARDS
from .media_edits import (
    MASK_INTERPRETATIONS,
    MEDIA_ARRAY_ASSET_LIMIT_BYTES,
    MEDIA_DEFAULT_WINDOW_BYTES,
    MEDIA_EDIT_LIMIT,
    MEDIA_INLINE_LIMIT,
    MEDIA_INTERPRETER_VERSION,
    MEDIA_MATERIALIZE_LIMIT_BYTES,
    MEDIA_MAX_BATCH,
    MEDIA_MAX_DIMENSION,
    MEDIA_MAX_WINDOW_BYTES,
    MEDIA_RECIPE_VERSION,
    FFmpegFrameResize,
    apply_resize_array,
    apply_spatial_edits,
    effective_media_facts,
    map_output_indices,
)
from .storage import BFLOAT16_FIELD, storage_array, storage_dtype

__all__ = [
    "ArrayPixelSource",
    "EditedImage",
    "EditedMask",
    "EditedMedia",
    "MediaWindowReader",
    "VideoFileSource",
    "append_media_edit",
    "append_media_edits",
    "edited_image_from_array",
    "edited_image_from_video",
    "edited_mask_from_array",
    "is_edited_image",
    "is_edited_mask",
    "is_edited_media",
    "materialize_media",
    "open_media_window",
]

_ARRAY_DTYPE_ITEMSIZES: dict[str, int] = {
    "uint8": 1,
    "uint16": 2,
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
    "float64": 8,
}

_STORAGE_TO_NUMPY_DTYPE: dict[str, Any] = {
    "uint8": "uint8",
    "uint16": "uint16",
    "fp16": "float16",
    "bf16": [(BFLOAT16_FIELD, "<u2")],
    "fp32": "float32",
    "float64": "float64",
}

_VIDEO_CHANNELS: dict[str, int] = {"gray": 1, "rgb": 3, "rgba": 4}


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("recorded image/mask edits require numpy in this interpreter") from exc
    return numpy


def _freeze_value(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(k): _freeze_value(v) for k, v in cast("Mapping[object, object]", value).items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in cast("Sequence[object]", value))
    return value


def _thaw_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(k): _thaw_value(v) for k, v in cast("Mapping[object, object]", value).items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_value(item) for item in cast("Sequence[object]", value)]
    return value


def _asset_wire(value: object) -> dict[str, object]:
    from .video_codec import video_asset_wire

    return video_asset_wire(value)


def _is_asset_like(value: object) -> bool:
    return callable(getattr(value, "open", None)) and callable(getattr(value, "to_wire", None))


def _dtype_itemsize(storage_kind: str) -> int:
    if storage_kind not in _ARRAY_DTYPE_ITEMSIZES:
        raise ValueError(f"unsupported media storage_dtype: {storage_kind!r}")
    return _ARRAY_DTYPE_ITEMSIZES[storage_kind]


def storage_numpy_dtype(storage_kind: str) -> Any:
    np = _numpy()
    if storage_kind not in _STORAGE_TO_NUMPY_DTYPE:
        raise ValueError(f"unsupported media storage_dtype: {storage_kind!r}")
    return np.dtype(_STORAGE_TO_NUMPY_DTYPE[storage_kind])


_numpy_dtype = storage_numpy_dtype


def _normalize_storage_chunk(
    array: Any,
    *,
    is_mask: bool,
    polarity: str = "coverage",
) -> Any:
    """Convert compact storage frames to fresh float32 in [0, 1]."""
    np = _numpy()
    kind = storage_dtype(array)
    if kind == "fp32":
        return np.ascontiguousarray(array, dtype=np.float32)
    if kind == "bf16":
        result = (array[BFLOAT16_FIELD].astype(np.uint32) << 16).view(np.float32)
        return np.ascontiguousarray(result)
    result = np.asarray(array, dtype=np.float32)
    if kind == "uint8":
        result = result / 255.0
    elif kind == "uint16":
        result = result / 65535.0
    if is_mask and kind in ("uint8", "uint16") and polarity == "transparency":
        result = 1.0 - result
    return np.ascontiguousarray(result)


# ---------------------------------------------------------------------------
# Immutable source descriptors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoFileSource:
    """Immutable video-backed pixel source (content-addressed AssetRef or inline <= 256 KiB)."""

    source: object  # bytes | AssetRef-like | wire asset dict
    probe: Mapping[str, object]
    channel: str = "rgb"
    clip_start_frame: int = 0
    clip_frame_count: int | None = None
    source_indices: tuple[int, ...] | None = None
    residency_id: object = None

    def __post_init__(self) -> None:
        from .video_codec import validate_video_probe

        if self.channel not in _VIDEO_CHANNELS:
            raise ValueError(f"unsupported video channel layout: {self.channel!r}")
        src = self.source
        if isinstance(src, bytes):
            if len(src) > MEDIA_INLINE_LIMIT:
                raise ValueError(f"inline video source exceeds {MEDIA_INLINE_LIMIT} bytes")
        elif _is_asset_like(src):
            _asset_wire(src)
        elif isinstance(src, Mapping):
            wire = _asset_wire(dict(cast("Mapping[object, object]", src)))
            object.__setattr__(self, "source", MappingProxyType(wire))
        else:
            raise TypeError("VideoFileSource source must be bytes, AssetRef, or asset wire dict")

        validated_probe = validate_video_probe(_thaw_value(self.probe), components=False)
        width = cast(int, validated_probe["width"])
        height = cast(int, validated_probe["height"])
        rotation = int(cast(float, validated_probe.get("rotation", 0)))
        if rotation % 90 != 0:
            raise ValueError("video display rotation must be a multiple of 90 degrees")
        disp_w, disp_h = (height, width) if (rotation % 180) else (width, height)
        if disp_w < 1 or disp_w > MEDIA_MAX_DIMENSION or disp_h < 1 or disp_h > MEDIA_MAX_DIMENSION:
            raise ValueError("video dimensions exceed media limits")

        probe_count = validated_probe.get("frame_count")
        known_count = probe_count if type(probe_count) is int else None

        if type(self.clip_start_frame) is not int:
            raise ValueError("clip_start_frame must be an integer")
        if self.clip_start_frame < 0:
            raise ValueError("clip_start_frame must be nonnegative")
        if self.clip_frame_count is not None:
            if type(self.clip_frame_count) is not int:
                raise ValueError("clip_frame_count must be an integer")
            if self.clip_frame_count < 0 or self.clip_frame_count > MEDIA_MAX_BATCH:
                raise ValueError("clip_frame_count is out of bounds")
        if self.source_indices is not None:
            if len(self.source_indices) > MEDIA_MAX_BATCH:
                raise ValueError("source_indices exceeds MEDIA_MAX_BATCH")
            for idx in self.source_indices:
                if type(idx) is not int or idx < 0:
                    raise ValueError("source_indices entries must be nonnegative integers")
                if known_count is not None and idx >= known_count:
                    raise ValueError(
                        f"source_indices entry {idx} is out of bounds for frame_count {known_count}"
                    )
        elif known_count is not None:
            if self.clip_start_frame > known_count:
                raise ValueError(
                    f"clip_start_frame {self.clip_start_frame} exceeds frame_count {known_count}"
                )
            if (
                self.clip_frame_count is not None
                and self.clip_start_frame + self.clip_frame_count > known_count
            ):
                raise ValueError(
                    f"clip window [{self.clip_start_frame}, "
                    f"{self.clip_start_frame + self.clip_frame_count}) "
                    f"exceeds frame_count {known_count}"
                )

        object.__setattr__(self, "probe", _freeze_value(validated_probe))
        if self.residency_id is None:
            object.__setattr__(self, "residency_id", object())

    @property
    def source_kind(self) -> str:
        return "video"

    @property
    def display_width(self) -> int:
        rotation = int(cast(float, self.probe.get("rotation", 0)))
        w, h = cast(int, self.probe["width"]), cast(int, self.probe["height"])
        return h if (rotation % 180) else w

    @property
    def display_height(self) -> int:
        rotation = int(cast(float, self.probe.get("rotation", 0)))
        w, h = cast(int, self.probe["width"]), cast(int, self.probe["height"])
        return w if (rotation % 180) else h

    @property
    def channels(self) -> int:
        return _VIDEO_CHANNELS[self.channel]

    @property
    def batch_size(self) -> int | None:
        if self.source_indices is not None:
            return len(self.source_indices)
        if self.clip_frame_count is not None:
            return self.clip_frame_count
        raw = self.probe.get("frame_count")
        if raw is None:
            return None
        return max(0, cast(int, raw) - self.clip_start_frame)

    @property
    def storage_dtype(self) -> str:
        depth = int(cast(int, self.probe.get("bit_depth") or 8))
        return "uint16" if depth > 8 else "uint8"

    @property
    def is_inline(self) -> bool:
        return isinstance(self.source, bytes)

    @property
    def is_asset_backed(self) -> bool:
        return not isinstance(self.source, bytes)

    def asset_wire(self) -> dict[str, object] | None:
        if isinstance(self.source, bytes):
            return None
        return _asset_wire(self.source)

    def resident_ram_bytes(self) -> int:
        return len(self.source) if isinstance(self.source, bytes) else 0

    def bind(self, factory: Callable[[Mapping[str, object]], object]) -> VideoFileSource:
        if isinstance(self.source, bytes):
            return self
        if _is_asset_like(self.source) and getattr(self.source, "resolver", None) is not None:
            return self
        bound = factory(_asset_wire(self.source))
        return VideoFileSource(
            source=bound,
            probe=self.probe,
            channel=self.channel,
            clip_start_frame=self.clip_start_frame,
            clip_frame_count=self.clip_frame_count,
            source_indices=self.source_indices,
            residency_id=self.residency_id,
        )


@dataclass(frozen=True)
class ArrayPixelSource:
    """Immutable pixels in one or more .npy assets, an inline .npy, or raw bytes."""

    shape: tuple[int, ...]
    storage_dtype: str
    dtype: str
    asset: object | None = None
    inline_npy: bytes | None = None
    raw_bytes: bytes | None = None
    data_offset: int = 0
    fortran_order: bool = False
    residency_id: object = None
    content_digest: str | None = None
    shards: tuple[ArrayPixelSource, ...] = ()

    def __post_init__(self) -> None:
        present = sum(x is not None for x in (self.asset, self.inline_npy, self.raw_bytes)) + bool(
            self.shards
        )
        if present != 1:
            raise ValueError("ArrayPixelSource requires exactly one backing source")
        if len(self.shape) not in (3, 4):
            raise ValueError(
                f"ArrayPixelSource shape must be 3D (mask) or 4D (image), got {self.shape}"
            )
        for dim in self.shape:
            if type(dim) is not int or dim < 0:
                raise ValueError(f"invalid ArrayPixelSource dimension: {dim!r}")
        if self.shape[0] > MEDIA_MAX_BATCH:
            raise ValueError(f"batch {self.shape[0]} exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})")
        if (
            not 1 <= self.shape[1] <= MEDIA_MAX_DIMENSION
            or not 1 <= self.shape[2] <= MEDIA_MAX_DIMENSION
        ):
            raise ValueError(
                f"spatial dimensions ({self.shape[2]}x{self.shape[1]}) exceed MEDIA_MAX_DIMENSION"
            )
        if len(self.shape) == 4 and self.shape[3] not in (1, 2, 3, 4):
            raise ValueError(f"image channels must be in {{1, 2, 3, 4}}, got {self.shape[3]}")

        itemsize = _dtype_itemsize(self.storage_dtype)
        expected_nbytes = math.prod(self.shape) * itemsize
        if self.shards:
            if (
                self.fortran_order
                or self.data_offset
                or not 2 <= len(self.shards) <= MEDIA_MAX_ARRAY_SHARDS
                or len(self.shape) != 4
            ):
                raise ValueError("invalid array shard layout")
            stride = self.shards[0].batch_size
            remaining = self.batch_size
            for shard in self.shards:
                if (
                    shard.asset is None
                    or shard.fortran_order
                    or shard.batch_size < 1
                    or shard.shape != (min(stride, remaining), *self.shape[1:])
                    or shard.storage_dtype != self.storage_dtype
                    or shard.dtype != self.dtype
                ):
                    raise ValueError("inconsistent array shard")
                remaining -= shard.batch_size
            if remaining:
                raise ValueError("incomplete array shards")
        elif expected_nbytes > MEDIA_ARRAY_ASSET_LIMIT_BYTES:
            raise ValueError(
                f"array source payload ({expected_nbytes} bytes) exceeds limit "
                f"({MEDIA_ARRAY_ASSET_LIMIT_BYTES} bytes)"
            )
        if type(self.fortran_order) is not bool:
            raise ValueError("fortran_order must be a bool")

        if self.asset is not None:
            wire = _asset_wire(self.asset)
            if cast(int, wire["size"]) > MEDIA_ARRAY_ASSET_LIMIT_BYTES:
                raise ValueError("array asset exceeds size limit")
            if type(self.data_offset) is not int or self.data_offset < 16:
                raise ValueError("asset-backed ArrayPixelSource requires data_offset >= 16")
            if self.data_offset + expected_nbytes != cast(int, wire["size"]):
                raise ValueError(
                    "asset-backed ArrayPixelSource data_offset + payload size "
                    "does not match asset size"
                )
            if not _is_asset_like(self.asset):
                object.__setattr__(self, "asset", MappingProxyType(wire))
        elif self.inline_npy is not None:
            if type(self.inline_npy) is not bytes:
                raise TypeError("inline_npy must be bytes")
            if len(self.inline_npy) > MEDIA_INLINE_LIMIT:
                raise ValueError(f"inline_npy exceeds {MEDIA_INLINE_LIMIT} bytes")
            if type(self.data_offset) is not int or self.data_offset < 16:
                raise ValueError("inline ArrayPixelSource requires data_offset >= 16")
            if self.data_offset + expected_nbytes != len(self.inline_npy):
                raise ValueError(
                    "inline ArrayPixelSource data_offset + payload size "
                    "does not match inline_npy length"
                )
        elif self.raw_bytes is not None:
            if type(self.raw_bytes) is not bytes:
                raise TypeError("raw_bytes must be immutable bytes")
            if len(self.raw_bytes) != expected_nbytes:
                raise ValueError(
                    f"raw_bytes length ({len(self.raw_bytes)}) does not match "
                    f"expected payload size ({expected_nbytes})"
                )
            if self.fortran_order:
                raise ValueError("raw_bytes ArrayPixelSource must be C-contiguous")

        if self.residency_id is None:
            object.__setattr__(self, "residency_id", object())

    @classmethod
    def from_array(cls, obj: object, *, is_mask: bool, own: bool = False) -> ArrayPixelSource:
        del own  # Host backing is stored as immutable bytes so no caller/Torch view can mutate it.
        np = _numpy()
        raw = storage_array(obj)
        if is_mask:
            if raw.ndim == 2:
                raw = raw[None, :, :]
            if raw.ndim != 3:
                raise ValueError(f"MASK array must be 2D or 3D, got shape {tuple(raw.shape)}")
        else:
            if raw.ndim == 3:
                raw = raw[None, :, :, :]
            if raw.ndim != 4:
                raise ValueError(f"IMAGE array must be 3D or 4D, got shape {tuple(raw.shape)}")
        kind = storage_dtype(raw)
        _dtype_itemsize(kind)
        arr = np.ascontiguousarray(raw)
        dtype_name = "float32" if kind == "bf16" else str(arr.dtype)
        return cls(
            shape=tuple(int(n) for n in arr.shape),
            storage_dtype=kind,
            dtype=dtype_name,
            raw_bytes=arr.tobytes(),
            data_offset=0,
            fortran_order=False,
        )

    @property
    def array(self) -> Any:
        """Return a fresh caller-owned writable numpy copy, or None if not host-backed."""
        if self.raw_bytes is None:
            return None
        np = _numpy()
        dtype = _numpy_dtype(self.storage_dtype)
        return np.frombuffer(self.raw_bytes, dtype=dtype).reshape(self.shape).copy()

    @property
    def source_kind(self) -> str:
        return "array"

    @property
    def is_mask(self) -> bool:
        return len(self.shape) == 3

    @property
    def batch_size(self) -> int:
        return self.shape[0]

    @property
    def height(self) -> int:
        return self.shape[1]

    @property
    def width(self) -> int:
        return self.shape[2]

    @property
    def channels(self) -> int | None:
        return None if len(self.shape) == 3 else self.shape[3]

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * _dtype_itemsize(self.storage_dtype)

    @property
    def is_asset_backed(self) -> bool:
        return self.asset is not None or bool(self.shards)

    @property
    def is_inline(self) -> bool:
        return self.inline_npy is not None

    def asset_wire(self) -> dict[str, object] | None:
        if self.asset is None:
            return None
        return _asset_wire(self.asset)

    def resident_ram_bytes(self) -> int:
        if self.raw_bytes is not None:
            return len(self.raw_bytes)
        if self.inline_npy is not None:
            return len(self.inline_npy)
        return 0

    def locate(self, index: int) -> tuple[ArrayPixelSource, int]:
        if not self.shards:
            return self, index
        part, local = divmod(index, self.shards[0].batch_size)
        return self.shards[part], local

    def bind(self, factory: Callable[[Mapping[str, object]], object]) -> ArrayPixelSource:
        if self.shards:
            bound_shards = tuple(shard.bind(factory) for shard in self.shards)
            if all(a is b for a, b in zip(bound_shards, self.shards, strict=True)):
                return self
            return replace(self, shards=bound_shards)
        if self.asset is None:
            return self
        if _is_asset_like(self.asset) and getattr(self.asset, "resolver", None) is not None:
            return self
        bound = factory(_asset_wire(self.asset))
        return ArrayPixelSource(
            shape=self.shape,
            storage_dtype=self.storage_dtype,
            dtype=self.dtype,
            asset=bound,
            data_offset=self.data_offset,
            fortran_order=self.fortran_order,
            residency_id=self.residency_id,
            content_digest=self.content_digest,
        )


# ---------------------------------------------------------------------------
# Immutable EditedMedia / EditedImage / EditedMask values
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoRecipeSource:
    """An edited file-backed VIDEO; pixel reads use the optional VIDEO runtime."""

    video: Mapping[str, object]
    frame_count: int
    residency_id: object = None

    def __post_init__(self) -> None:
        from .video_codec import coerce_video
        from .video_edits import effective_video_facts

        value = coerce_video(_thaw_value(self.video))
        pending = [value]
        while pending:
            clip = pending.pop()
            if "source" not in clip:
                raise ValueError("video image recipes require file-backed sources")
            clip.pop("complete_audio", None)
            clip.pop("complete_audio_start", None)
            for edit in cast(list[Mapping[str, object]], clip["edits"]):
                if set(edit) - {
                    "crop",
                    "scale",
                    "resize",
                    "flip",
                    "rotate_90",
                    "trim",
                    "frames",
                    "concat",
                    "strict_duration",
                }:
                    raise ValueError("unsupported video image recipe edit")
                pending.extend(cast(list[dict[str, object]], edit.get("concat", [])))
        facts = effective_video_facts(value)
        if type(self.frame_count) is not int or not 1 <= self.frame_count <= MEDIA_MAX_BATCH:
            raise ValueError("video image source requires a bounded exact frame count")
        for name, limit in (
            ("height", MEDIA_MAX_DIMENSION),
            ("width", MEDIA_MAX_DIMENSION),
        ):
            number = facts[name]
            if type(number) is not int or not 1 <= number <= limit:
                raise ValueError(f"video image source requires a bounded known {name}")
        object.__setattr__(self, "video", _freeze_value(value))
        if self.residency_id is None:
            object.__setattr__(self, "residency_id", object())

    def plain_video(self) -> dict[str, object]:
        return cast(dict[str, object], _thaw_value(self.video))

    @property
    def shape(self) -> tuple[int, int, int, int]:
        from .video_edits import effective_video_facts

        facts = effective_video_facts(self.plain_video())
        return (
            self.frame_count,
            cast(int, facts["height"]),
            cast(int, facts["width"]),
            4 if cast(Mapping[str, object], self.video["probe"])["alpha"] else 3,
        )

    @property
    def batch_size(self) -> int:
        return self.shape[0]

    @property
    def height(self) -> int:
        return self.shape[1]

    @property
    def width(self) -> int:
        return self.shape[2]

    @property
    def channels(self) -> int:
        return self.shape[3]

    @property
    def is_mask(self) -> bool:
        return False

    @property
    def storage_dtype(self) -> str:
        return "fp32"

    @property
    def source_kind(self) -> str:
        return "video-recipe"

    @property
    def max_stage_frame_pixels(self) -> int:
        from .video_edits import effective_video_facts

        maximum = 0
        pending = [self.plain_video()]
        while pending:
            clip = pending.pop()
            edits = cast(list[Mapping[str, object]], clip["edits"])
            for stop in range(len(edits) + 1):
                facts = effective_video_facts({**clip, "edits": edits[:stop]})
                maximum = max(maximum, cast(int, facts["height"]) * cast(int, facts["width"]))
            for edit in edits:
                pending.extend(cast(list[dict[str, object]], edit.get("concat", [])))
        return maximum

    def resident_ram_bytes(self) -> int:
        from .video_codec import video_meta

        return cast(dict[str, int], video_meta(self.plain_video())["cost"])["ram"]

    def bind(self, factory: Callable[[Mapping[str, object]], object]) -> VideoRecipeSource:
        from .video_codec import VideoAssetSource, bind_video_sources

        return VideoRecipeSource(
            bind_video_sources(
                self.plain_video(),
                cast(Callable[[Mapping[str, object]], VideoAssetSource], factory),
            ),
            self.frame_count,
            self.residency_id,
        )


@dataclass(frozen=True)
class EditedMedia:
    """Immutable source + ordered edit list for IMAGE or MASK values."""

    source: VideoFileSource | ArrayPixelSource | VideoRecipeSource
    edits: tuple[Mapping[str, object], ...] = ()
    semantics: Mapping[str, object] = MappingProxyType({})
    _facts: Mapping[str, object] = MappingProxyType({})

    kind: str = ""  # Overridden on subclasses ("image" or "mask")

    def __post_init__(self) -> None:
        from .image_codec import canonical_media_semantics

        if self.kind not in ("image", "mask"):
            raise TypeError("use EditedImage or EditedMask instead of EditedMedia directly")
        is_mask = self.kind == "mask"
        if isinstance(self.source, VideoFileSource):
            if is_mask:
                raise ValueError("EditedMask cannot use VideoFileSource directly")
            src_batch = self.source.batch_size
            src_h = self.source.display_height
            src_w = self.source.display_width
            src_c: int | None = self.source.channels
            src_storage = self.source.storage_dtype
        else:
            if self.source.is_mask != is_mask:
                raise ValueError(
                    f"source shape {self.source.shape} does not match kind '{self.kind}'"
                )
            src_batch = self.source.batch_size
            src_h = self.source.height
            src_w = self.source.width
            src_c = self.source.channels
            src_storage = self.source.storage_dtype

        # Validate initial semantics against source shape (extracting mask interpretation).
        source_shape: tuple[int, ...] = (
            (src_batch or 0, src_h, src_w)
            if is_mask
            else (src_batch or 0, src_h, src_w, cast(int, src_c))
        )
        canonical_sem = canonical_media_semantics(self.semantics, source_shape)
        if is_mask and ("alpha" in canonical_sem or "color" in canonical_sem):
            raise ValueError("EditedMask cannot carry image semantics")
        if not is_mask and (
            "polarity" in canonical_sem
            or "semantic" in canonical_sem
            or "interpretation" in canonical_sem
        ):
            raise ValueError("EditedImage cannot carry mask semantics")

        init_interp = cast(str, canonical_sem.get("interpretation", "soft"))
        facts = effective_media_facts(
            batch=src_batch,
            height=src_h,
            width=src_w,
            channels=src_c,
            edits=self.edits,
            is_mask=is_mask,
            mask_interpretation=init_interp,
            storage_dtype=src_storage,
        )
        frozen_edits = tuple(
            cast("Mapping[str, object]", _freeze_value(e))
            for e in cast("tuple[Mapping[str, object], ...]", facts["canonical_edits"])
        )
        # Update effective mask interpretation if resize explicitly downgraded categorical -> soft.
        final_sem = dict(canonical_sem)
        if is_mask:
            eff_interp = cast(str, facts["mask_interpretation"])
            if eff_interp == "categorical":
                final_sem["interpretation"] = "categorical"
            else:
                final_sem.pop("interpretation", None)

        object.__setattr__(self, "edits", frozen_edits)
        object.__setattr__(
            self, "semantics", cast("Mapping[str, object]", _freeze_value(final_sem))
        )
        object.__setattr__(
            self,
            "_facts",
            MappingProxyType({k: v for k, v in facts.items() if k != "canonical_edits"}),
        )

    @property
    def shape(self) -> tuple[int | None, ...]:
        return cast("tuple[int | None, ...]", self._facts["shape"])

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def batch_size(self) -> int | None:
        return cast("int | None", self._facts["batch"])

    @property
    def height(self) -> int:
        return cast(int, self._facts["height"])

    @property
    def width(self) -> int:
        return cast(int, self._facts["width"])

    @property
    def channels(self) -> int | None:
        return cast("int | None", self._facts["channels"])

    @property
    def dtype(self) -> str:
        return "float32"

    @property
    def storage_dtype(self) -> str:
        return self.source.storage_dtype

    @property
    def effective_storage_dtype(self) -> str:
        return cast(str, self._facts["effective_storage_dtype"])

    @property
    def source_kind(self) -> str:
        return self.source.source_kind

    @property
    def mask_interpretation(self) -> str | None:
        return cast("str | None", self._facts["mask_interpretation"])

    @property
    def asset_refs(self) -> list[dict[str, object]]:
        if isinstance(self.source, VideoRecipeSource):
            from .video_codec import video_meta

            return cast(
                list[dict[str, object]], video_meta(self.source.plain_video())["asset_refs"]
            )
        if isinstance(self.source, ArrayPixelSource) and self.source.shards:
            return [_asset_wire(shard.asset) for shard in self.source.shards]
        wire = self.source.asset_wire()
        return [wire] if wire is not None else []

    @property
    def max_stage_frame_pixels(self) -> int:
        if isinstance(self.source, VideoRecipeSource):
            return max(
                self.source.max_stage_frame_pixels, cast(int, self._facts["max_stage_frame_pixels"])
            )
        return cast(int, self._facts["max_stage_frame_pixels"])

    @property
    def max_stage_frame_bytes(self) -> int:
        """Window bound for one source/intermediate frame, including normalized samples."""
        channels = 1 if self.kind == "mask" else cast(int, self.channels)
        return self.max_stage_frame_pixels * channels * max(4, _dtype_itemsize(self.storage_dtype))

    def recipe_ram_bytes(self) -> int:
        """Small host-memory overhead for the recipe wrapper itself."""
        return 256 + len(self.edits) * 96

    def residency_items(self, device: str) -> tuple[tuple[object, int], ...]:
        """Deduplicable RAM residency items: shared backing source + own recipe overhead."""
        if device != "ram":
            return ()
        items: list[tuple[object, int]] = [(id(self), self.recipe_ram_bytes())]
        source_ram = self.source.resident_ram_bytes()
        if source_ram > 0:
            items.append((("media_source", self.source.residency_id), source_ram))
        return tuple(items)

    def effective_facts(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "shape": self.shape,
            "batch": self.batch_size,
            "height": self.height,
            "width": self.width,
            "channels": self.channels,
            "dtype": self.dtype,
            "storage_dtype": self.storage_dtype,
            "effective_storage_dtype": self.effective_storage_dtype,
            "mask_interpretation": self.mask_interpretation,
            "source_kind": self.source_kind,
            "edit_count": len(self.edits),
            "recipe_version": MEDIA_RECIPE_VERSION,
            "interpreter_version": MEDIA_INTERPRETER_VERSION,
            "max_stage_frame_pixels": self._facts["max_stage_frame_pixels"],
        }

    def plain_edits(self) -> list[dict[str, object]]:
        return [cast("dict[str, object]", _thaw_value(edit)) for edit in self.edits]

    def plain_semantics(self) -> dict[str, object]:
        return cast("dict[str, object]", _thaw_value(self.semantics))

    def with_edit(self, edit: Mapping[str, object]) -> EditedMedia:
        if len(self.edits) + 1 > MEDIA_EDIT_LIMIT:
            raise ValueError(f"media edits exceed limit of {MEDIA_EDIT_LIMIT} operations")
        return type(self)(
            source=self.source,
            edits=(*self.edits, edit),
            semantics=self.semantics,
        )

    def with_edits(self, edits: Sequence[Mapping[str, object]]) -> EditedMedia:
        if len(self.edits) + len(edits) > MEDIA_EDIT_LIMIT:
            raise ValueError(f"media edits exceed limit of {MEDIA_EDIT_LIMIT} operations")
        return type(self)(
            source=self.source,
            edits=(*self.edits, *edits),
            semantics=self.semantics,
        )

    def with_semantics(self, semantics: Mapping[str, object]) -> EditedMedia:
        return type(self)(
            source=self.source,
            edits=self.edits,
            semantics=semantics,
        )

    def open_window(
        self, *, max_window_bytes: int = MEDIA_DEFAULT_WINDOW_BYTES
    ) -> MediaWindowReader:
        return MediaWindowReader(self, max_window_bytes=max_window_bytes)

    def read_window(
        self,
        start: int,
        count: int,
        *,
        normalize: bool = True,
        max_window_bytes: int = MEDIA_DEFAULT_WINDOW_BYTES,
    ) -> Any:
        with self.open_window(max_window_bytes=max_window_bytes) as reader:
            return reader.read(start, count, normalize=normalize)

    def materialize(
        self,
        *,
        normalize: bool = True,
        writable: bool = True,
        max_bytes: int = MEDIA_MATERIALIZE_LIMIT_BYTES,
    ) -> Any:
        return materialize_media(self, normalize=normalize, writable=writable, max_bytes=max_bytes)


@dataclass(frozen=True)
class EditedImage(EditedMedia):
    """Immutable IMAGE value carrying a source and ordered edit list."""

    kind: str = "image"

    def with_edit(self, edit: Mapping[str, object]) -> EditedImage:
        return cast(EditedImage, super().with_edit(edit))

    def with_edits(self, edits: Sequence[Mapping[str, object]]) -> EditedImage:
        return cast(EditedImage, super().with_edits(edits))

    def with_semantics(self, semantics: Mapping[str, object]) -> EditedImage:
        return cast(EditedImage, super().with_semantics(semantics))


@dataclass(frozen=True)
class EditedMask(EditedMedia):
    """Immutable MASK value carrying a source and ordered edit list."""

    kind: str = "mask"

    def with_edit(self, edit: Mapping[str, object]) -> EditedMask:
        return cast(EditedMask, super().with_edit(edit))

    def with_edits(self, edits: Sequence[Mapping[str, object]]) -> EditedMask:
        return cast(EditedMask, super().with_edits(edits))

    def with_semantics(self, semantics: Mapping[str, object]) -> EditedMask:
        return cast(EditedMask, super().with_semantics(semantics))


def is_edited_media(obj: object) -> bool:
    return isinstance(obj, EditedMedia)


def is_edited_image(obj: object) -> bool:
    return isinstance(obj, EditedImage)


def is_edited_mask(obj: object) -> bool:
    return isinstance(obj, EditedMask)


# ---------------------------------------------------------------------------
# Constructors and bridges
# ---------------------------------------------------------------------------


def edited_image_from_array(
    array: object,
    *,
    edits: Sequence[Mapping[str, object]] = (),
    semantics: Mapping[str, object] | None = None,
    own: bool = False,
) -> EditedImage:
    if isinstance(array, EditedImage):
        result = array.with_edits(edits) if edits else array
        return result.with_semantics(semantics) if semantics is not None else result
    if isinstance(array, EditedMask):
        raise TypeError("cannot wrap EditedMask as EditedImage")
    from .image_codec import media_semantics

    sem = dict(media_semantics(array)) if semantics is None else dict(semantics)
    source = ArrayPixelSource.from_array(array, is_mask=False, own=own)
    return EditedImage(source=source, edits=tuple(edits), semantics=sem)


def edited_mask_from_array(
    array: object,
    *,
    edits: Sequence[Mapping[str, object]] = (),
    semantics: Mapping[str, object] | None = None,
    interpretation: str | None = None,
    own: bool = False,
) -> EditedMask:
    if isinstance(array, EditedMask):
        result = array.with_edits(edits) if edits else array
        if semantics is not None or interpretation is not None:
            merged = dict(result.plain_semantics() if semantics is None else semantics)
            if interpretation is not None:
                if interpretation not in MASK_INTERPRETATIONS:
                    raise ValueError(f"invalid mask interpretation: {interpretation!r}")
                merged["interpretation"] = interpretation
            result = result.with_semantics(merged)
        return result
    if isinstance(array, EditedImage):
        raise TypeError("cannot wrap EditedImage as EditedMask")
    from .image_codec import media_semantics

    sem = dict(media_semantics(array)) if semantics is None else dict(semantics)
    if interpretation is not None:
        if interpretation not in MASK_INTERPRETATIONS:
            raise ValueError(f"invalid mask interpretation: {interpretation!r}")
        sem["interpretation"] = interpretation
    source = ArrayPixelSource.from_array(array, is_mask=True, own=own)
    return EditedMask(source=source, edits=tuple(edits), semantics=sem)


def edited_image_from_video(
    video: Mapping[str, object],
    *,
    edits: Sequence[Mapping[str, object]] = (),
    semantics: Mapping[str, object] | None = None,
    exact_frame_count: int | None = None,
) -> EditedImage:
    """Bridge a file-backed VIDEO v2 value into an EditedImage without decoding pixels."""
    from .video_codec import coerce_video
    from .video_edits import (
        crop_rectangle,
        frame_window,
        mapping,
        scale_geometry,
        seconds,
        trim_window,
    )

    coerced = coerce_video(video)
    if "timeline" in coerced or "components" in coerced:
        raise ValueError("edited_image_from_video requires a file-backed VIDEO v2 value")
    raw_source = coerced.get("source")
    if raw_source is None:
        raise ValueError("VIDEO value has no file-backed source")
    probe = mapping(coerced["probe"], "VIDEO probe")
    raw_count = probe.get("frame_count")
    if raw_count is None:
        raise ValueError("edited_image_from_video requires a probed frame_count")
    total_frames = cast(int, raw_count)
    if exact_frame_count is not None:
        if type(exact_frame_count) is not int or exact_frame_count < 1:
            raise ValueError("exact_frame_count must be a positive integer")
        total_frames = exact_frame_count
        # Source bounds must use the measured count even when the probe underestimated it.
        probe = {**probe, "frame_count": total_frames}
    fps_val = probe.get("fps")
    rate = seconds(fps_val, "probe fps") if fps_val is not None else None
    duration_val = probe.get("duration")
    cur_duration = seconds(duration_val, "probe duration") if duration_val is not None else None

    rotation = int(cast(float, probe.get("rotation", 0)))
    cur_w = cast(int, probe["width"])
    cur_h = cast(int, probe["height"])
    if rotation % 180:
        cur_w, cur_h = cur_h, cur_w

    cur_indices: list[int] | None = None
    cur_count = total_frames
    translated_edits: list[dict[str, object]] = []

    for raw_edit in cast("list[object]", coerced.get("edits", [])):
        edit = mapping(raw_edit, "VIDEO edit")
        if "concat" in edit:
            raise ValueError("edited_image_from_video does not support multi-clip concat VIDEO")
        if "crop" in edit:
            x, y, w, h = crop_rectangle(cur_w, cur_h, mapping(edit["crop"], "crop"))
            if (x, y, w, h) != (0, 0, cur_w, cur_h):
                translated_edits.append({"op": "crop", "x": x, "y": y, "width": w, "height": h})
                cur_w, cur_h = w, h
        elif "scale" in edit:
            params = mapping(edit["scale"], "scale")
            *_, out_w, out_h = scale_geometry(cur_w, cur_h, params)
            resize_op: dict[str, object] = {
                "op": "resize",
                "width": out_w,
                "height": out_h,
                "method": str(params.get("interpolation", "bilinear")),
                "kernel": "pyav",
                "antialias": False,
                "align_corners": None,
                "fit": str(params.get("fit", "stretch")),
            }
            if resize_op["fit"] == "pad" and "pad_color" in params:
                resize_op["pad_color"] = list(cast("Sequence[float]", params["pad_color"]))
            translated_edits.append(resize_op)
            cur_w, cur_h = out_w, out_h
        elif "resize" in edit:
            params = mapping(edit["resize"], "resize")
            translated_edits.append({"op": "resize", **params})
            cur_w, cur_h = cast(int, params["width"]), cast(int, params["height"])
        elif "flip" in edit:
            params = mapping(edit["flip"], "flip")
            translated_edits.append(
                {
                    "op": "flip",
                    "horizontal": bool(params.get("horizontal", False)),
                    "vertical": bool(params.get("vertical", False)),
                }
            )
        elif "rotate_90" in edit:
            params = mapping(edit["rotate_90"], "rotate_90")
            cw = cast(int, params["clockwise"])
            translated_edits.append({"op": "rotate_90", "clockwise": cw})
            if cw % 2 == 1:
                cur_w, cur_h = cur_h, cur_w
        elif "trim" in edit:
            if rate is None:
                raise ValueError("trimmed VIDEO requires known fps to map frame indices")
            params = mapping(edit["trim"], "trim")
            start_t, selected_t = trim_window(
                cur_duration,
                params.get("start_time", 0),
                params.get("duration", 0),
                edit.get("strict_duration", False),
            )
            if selected_t is None:
                raise ValueError("trimmed VIDEO requires known duration")
            base_indices = cur_indices if cur_indices is not None else list(range(cur_count))
            start_idx = max(0, min(len(base_indices), math.ceil(start_t * rate)))
            end_idx = max(
                start_idx, min(len(base_indices), math.ceil((start_t + selected_t) * rate))
            )
            cur_indices = base_indices[start_idx:end_idx]
            cur_count = len(cur_indices)
            cur_duration = selected_t
        elif "frames" in edit:
            if rate is None:
                raise ValueError("frame-selected VIDEO requires known fps")
            selected, rate, _, _ = frame_window(cur_count, rate, mapping(edit["frames"], "frames"))
            base_indices = cur_indices if cur_indices is not None else list(range(cur_count))
            cur_indices = [base_indices[i] for i in selected]
            cur_count = len(cur_indices)
            cur_duration = Fraction(cur_count) / rate

    has_alpha = bool(probe.get("alpha", False))
    channel = "rgba" if has_alpha else "rgb"
    src = VideoFileSource(
        source=raw_source,
        probe=probe,
        channel=channel,
        source_indices=tuple(cur_indices) if cur_indices is not None else None,
    )
    sem: dict[str, object] = {} if semantics is None else dict(semantics)
    if semantics is None:
        if "color" in probe and isinstance(probe["color"], Mapping):
            sem["color"] = dict(cast("Mapping[str, object]", probe["color"]))
        elif "primaries" in probe and "transfer" in probe:
            color: dict[str, object] = {
                "primaries": probe["primaries"],
                "transfer": probe["transfer"],
                "range": 2,
            }
            if probe.get("matrix") not in (None, 0, 2):
                color["matrix"] = probe["matrix"]
            if probe.get("bit_depth") is not None:
                color["bit_depth"] = probe["bit_depth"]
            sem["color"] = color
    return EditedImage(
        source=src,
        edits=(*translated_edits, *edits),
        semantics=sem,
    )


def append_media_edit(
    value: object,
    edit: Mapping[str, object],
    *,
    is_mask: bool | None = None,
) -> EditedMedia:
    """Append one edit to an EditedImage, EditedMask, or plain image/mask array."""
    if isinstance(value, EditedMedia):
        if is_mask is not None and (value.kind == "mask") != is_mask:
            raise TypeError(
                f"expected {'mask' if is_mask else 'image'}, got {type(value).__name__}"
            )
        return value.with_edit(edit)
    if is_mask is None:
        arr = storage_array(value)
        is_mask = arr.ndim in (2, 3) and not (arr.ndim == 3 and arr.shape[-1] in (1, 2, 3, 4))
    if is_mask:
        return edited_mask_from_array(value, edits=(edit,))
    return edited_image_from_array(value, edits=(edit,))


def append_media_edits(
    value: object,
    edits: Sequence[Mapping[str, object]],
    *,
    is_mask: bool | None = None,
) -> EditedMedia:
    """Append multiple edits to an EditedImage, EditedMask, or plain image/mask array."""
    if isinstance(value, EditedMedia):
        if is_mask is not None and (value.kind == "mask") != is_mask:
            raise TypeError(
                f"expected {'mask' if is_mask else 'image'}, got {type(value).__name__}"
            )
        return value.with_edits(edits)
    if is_mask is None:
        arr = storage_array(value)
        is_mask = arr.ndim in (2, 3) and not (arr.ndim == 3 and arr.shape[-1] in (1, 2, 3, 4))
    if is_mask:
        return edited_mask_from_array(value, edits=edits)
    return edited_image_from_array(value, edits=edits)


# ---------------------------------------------------------------------------
# Bounded window reader and chunked materializer
# ---------------------------------------------------------------------------


def _verify_npy_header(handle: Any, source: ArrayPixelSource) -> None:
    """Verify the real .npy file header matches the descriptor before seeking/reading."""
    np = _numpy()
    handle.seek(0)
    version = np.lib.format.read_magic(handle)
    read_header = getattr(np.lib.format, "_read_array_header", None)
    if read_header is None:
        read_header = importlib.import_module("numpy.lib._format_impl")._read_array_header
    shape, fortran, dtype = read_header(handle, version)
    offset = handle.tell()
    if dtype.hasobject:
        raise ValueError("object .npy arrays are not permitted")
    expected_dtype = _numpy_dtype(source.storage_dtype)
    if (
        tuple(shape) != source.shape
        or bool(fortran) != source.fortran_order
        or dtype != expected_dtype
        or offset != source.data_offset
    ):
        raise ValueError("asset-backed .npy header does not match recorded media source layout")


def _video_alpha_pixels(frame: Any) -> Any:
    """Alpha is full-range coverage; swscale bit-shift rescaling is not normalized coverage."""
    np = _numpy()
    component = next(c for c in frame.format.components if c.is_alpha)
    if frame.format.is_planar:
        plane = frame.planes[component.plane]
        dtype = (
            "<f4"
            if "f32" in frame.format.name
            else "<f2"
            if "f16" in frame.format.name
            else "u1"
            if component.bits <= 8
            else ">u2"
            if frame.format.name.endswith("be")
            else "<u2"
        )
        array = np.frombuffer(plane, dtype=dtype).reshape(plane.height, -1)[:, : frame.width]
        return array.astype(np.float32) / (1 if "f" in dtype else 2**component.bits - 1)
    array = frame.to_ndarray(format="rgba64le")
    return array[..., 3].astype(np.float32) / 65535


def _video_frame_to_pixels(frame: Any, depth: int, alpha: bool) -> Any:
    """Match dinkster_video_runtime._pixels color, depth, and alpha decoding."""
    np = _numpy()
    packed = "rgba64le" if alpha else "rgb48le"
    if depth > 8 and frame.format.name == packed:
        return frame.to_ndarray()
    if depth > 8 and frame.format.name in ("gbrp16le", "gbrp16be", "gbrap16le", "gbrap16be"):
        # Integer RGB loses low-order bits in FFmpeg's planar float conversion.
        return frame.to_ndarray(format=packed)
    byte_output = depth <= 8 and (frame.format.is_rgb or frame.color_range == 2)
    fmt = (
        ("rgba" if alpha else "rgb24") if byte_output else ("gbrapf32le" if alpha else "gbrpf32le")
    )
    converted = (
        frame
        if frame.format.name == fmt
        else frame.reformat(
            format=fmt,
            src_colorspace=frame.colorspace if frame.colorspace not in (0, 2) else 5,
            dst_colorspace=0,
            src_color_range=2 if frame.format.is_rgb else frame.color_range or 1,
            dst_color_range=2,
        )
    )
    pixels = converted.to_ndarray()
    if alpha:
        alpha_pixels = _video_alpha_pixels(frame)
        if byte_output:
            pixels[..., 3] = np.rint(alpha_pixels * 255).astype(np.uint8)
        else:
            pixels[..., 3] = alpha_pixels
    if byte_output:
        return pixels
    maximum = 255 if depth <= 8 else 65535
    return np.rint(np.clip(pixels, 0, 1) * maximum).astype(np.uint8 if depth <= 8 else np.uint16)


def _decode_video_frames_by_index(
    source: VideoFileSource,
    needed_raw_indices: set[int],
    *,
    cached_state: dict[str, Any],
    resizers: Sequence[FFmpegFrameResize] = (),
) -> dict[int, Any]:
    """Decode only the requested raw video frame indices, keeping memory bounded to the window."""
    if not needed_raw_indices:
        return {}
    np = _numpy()
    av = importlib.import_module("av")
    from .video_probe import open_video_source

    if not isinstance(source.source, bytes) and not _is_asset_like(source.source):
        wire = _asset_wire(source.source)
        raise ValueError(f"video source {wire['digest']} has no local asset binding")

    probe = source.probe
    depth = int(cast(int, probe.get("bit_depth") or 8))
    rotation = int(cast(float, probe.get("rotation", 0)))
    has_alpha = source.channel == "rgba"
    max_needed = max(needed_raw_indices)
    min_needed = min(needed_raw_indices)

    def _close_cached() -> None:
        container = cached_state.pop("container", None)
        handle_cm = cached_state.pop("handle_cm", None)
        cached_state.pop("iter", None)
        cached_state.pop("next_index", None)
        if container is not None:
            with contextlib.suppress(Exception):
                container.close()
        if handle_cm is not None:
            with contextlib.suppress(Exception):
                handle_cm.__exit__(None, None, None)

    # Reuse open forward stream if our cursor is already at or before min_needed.
    next_index = cast("int | None", cached_state.get("next_index"))
    if next_index is None or min_needed < next_index:
        _close_cached()
        handle_cm = open_video_source(cast(Any, source.source))
        handle = handle_cm.__enter__()
        try:
            container = av.open(handle)
            stream = container.streams.video[0]
            stream.codec_context.thread_count = min(max(2, os.cpu_count() or 4), 16)
            if (
                stream.codec_context.codec.canonical_name == "vp9"
                and stream.metadata.get("alpha_mode") == "1"
            ):

                def _vp9_iter(cont: Any, st: Any) -> Iterator[Any]:
                    dec = av.CodecContext.create("libvpx-vp9", "r")
                    dec.thread_count = min(max(2, os.cpu_count() or 4), 16)
                    dec.extradata = st.codec_context.extradata
                    for pkt in cont.demux(st):
                        if pkt.dts is not None:
                            yield from dec.decode(pkt)
                    yield from dec.decode(None)

                frame_iter = _vp9_iter(container, stream)
            else:
                frame_iter = iter(container.decode(stream))
        except BaseException:
            handle_cm.__exit__(None, None, None)
            raise
        cached_state["handle_cm"] = handle_cm
        cached_state["container"] = container
        cached_state["iter"] = frame_iter
        cached_state["next_index"] = 0

    frame_iter = cached_state["iter"]
    idx = cast(int, cached_state["next_index"])
    decoded: dict[int, Any] = {}
    while idx <= max_needed:
        try:
            frame = next(frame_iter)
        except StopIteration as exc:
            raise ValueError(
                f"video stream ended at frame {idx} before requested frame {max_needed}"
            ) from exc
        if idx in needed_raw_indices:
            if resizers:
                matrix = probe.get("matrix")
                if matrix not in (None, 2) and (
                    probe.get("video_codec") == "vp8" or frame.colorspace in (0, 2)
                ):
                    frame.colorspace = matrix
                if frame.color_range == 0 and probe.get("range"):
                    frame.color_range = probe["range"]
                for resizer in resizers:
                    frame = resizer.apply(frame)
                arr = frame.to_ndarray()[..., : 4 if has_alpha else 3].astype(np.float32) / 65535.0
            else:
                arr = _video_frame_to_pixels(frame, depth, has_alpha)
                if rotation:
                    arr = np.rot90(arr, rotation // 90)
            if source.channel == "gray":
                arr = arr[..., :1]
            decoded[idx] = np.ascontiguousarray(arr)
        idx += 1
        cached_state["next_index"] = idx
        if len(decoded) == len(needed_raw_indices):
            break
    return decoded


_Region = Callable[[int, int, int, int], Any]


def _view_region(read: _Region, edit: Mapping[str, object], h: int, w: int) -> _Region:
    """Map a rectangle back through a lossless edit, then orient just that rectangle."""
    if edit["op"] == "crop":
        x, y = cast(int, edit["x"]), cast(int, edit["y"])
        return lambda top, bottom, left, right: read(top + y, bottom + y, left + x, right + x)

    def region(top: int, bottom: int, left: int, right: int) -> Any:
        turns = edit.get("clockwise", 0)
        if turns in (1, 3):
            top, bottom, left, right = left, right, top, bottom
        if turns in (1, 2) or edit.get("vertical"):
            top, bottom = h - bottom, h - top
        if turns in (2, 3) or edit.get("horizontal"):
            left, right = w - right, w - left
        return apply_spatial_edits(read(top, bottom, left, right), (edit,))

    return region


def _resize_region(
    read: _Region, edit: Mapping[str, object], h: int, w: int, pixels: int, is_mask: bool
) -> _Region:
    """Run separable filters over complete lines to keep global sampling coordinates."""
    np = _numpy()
    width, height = cast(int, edit["width"]), cast(int, edit["height"])
    rows = pixels // max(w, width)
    columns = pixels // max(h, height)
    if not rows or not columns:
        raise ValueError("resize line exceeds pixel chunk budget")

    def resize_lines(lines: Any, length: int, *, vertical: bool) -> Any:
        if edit["method"] == "lanczos" and not is_mask and lines.shape[-1] in (2, 4):
            # Pillow keeps alpha premultiplied between its two Lanczos passes.
            pil = importlib.import_module("PIL.Image")
            mode = "LA" if lines.shape[-1] == 2 else "RGBA"
            premul = mode[:-1] + "a"
            samples = np.clip(lines[0] * 255, 0, 255).astype(np.uint8)
            image = pil.frombytes(
                premul if vertical else mode, (lines.shape[2], lines.shape[1]), samples.tobytes()
            )
            if not vertical:
                image = image.convert(premul)
            image = image.resize((length, lines.shape[1]), pil.Resampling.LANCZOS)
            if vertical:
                image = image.convert(mode)
            return np.asarray(image, dtype=np.float32)[None] / 255
        return apply_resize_array(
            lines, {**edit, "height": lines.shape[1], "width": length}, is_mask=is_mask
        )

    def region(top: int, bottom: int, left: int, right: int) -> Any:
        result = None
        for x in range(left, right, columns):
            stop = min(right, x + columns)
            band = None
            for y in range(0, h, rows):
                end = min(h, y + rows)
                horizontal = resize_lines(read(y, end, 0, w).copy(), width, vertical=False)
                if band is None:
                    band = np.empty((1, h, stop - x, *horizontal.shape[3:]), dtype=np.float32)
                band[:, y:end] = horizontal[:, :, x:stop]
                del horizontal
            assert band is not None
            # Torch antialiasing on a one-column tensor otherwise repeats the first row.
            vertical = resize_lines(band.swapaxes(1, 2), height, vertical=True).swapaxes(1, 2)
            if stop - x == right - left:
                return vertical[:, top:bottom]
            if result is None:
                result = np.empty(
                    (1, bottom - top, right - left, *vertical.shape[3:]), dtype=np.float32
                )
            result[:, :, x - left : stop - left] = vertical[:, top:bottom]
        return result

    return region


class MediaWindowReader:
    """Bounded-memory frame window reader for EditedImage, EditedMask, and dense arrays.

    Use as a context manager so any open asset or video container handle is closed
    deterministically on exit.
    """

    def __init__(
        self,
        value: object,
        *,
        max_window_bytes: int = MEDIA_DEFAULT_WINDOW_BYTES,
    ) -> None:
        if type(max_window_bytes) is not int:
            raise ValueError("max_window_bytes must be an integer")
        if max_window_bytes < 1 or max_window_bytes > MEDIA_MAX_WINDOW_BYTES:
            raise ValueError(f"max_window_bytes must be between 1 and {MEDIA_MAX_WINDOW_BYTES}")
        self._max_window_bytes = max_window_bytes
        self._closed = False
        self._npy_handle_cm: Any = None
        self._npy_handle: Any = None
        self._npy_source: ArrayPixelSource | None = None
        self._video_state: dict[str, Any] = {}
        self._video_resizers: list[FFmpegFrameResize] = []

        if isinstance(value, EditedMedia):
            self._value: EditedMedia | None = value
            self._plain_array: Any = None
            self._is_mask = value.kind == "mask"
            self._semantics = value.plain_semantics()
            self._shape = value.shape
            self._batch = value.batch_size
            self._height = value.height
            self._width = value.width
            self._channels = value.channels
            self._effective_storage = value.effective_storage_dtype
            self._source_storage = value.storage_dtype
            self._max_stage_frame_pixels = value.max_stage_frame_pixels
            self._spatial_edits = tuple(
                e for e in value.edits if e["op"] in ("crop", "flip", "rotate_90", "resize")
            )
            if isinstance(value.source, VideoFileSource):
                rotation = int(cast(float, value.source.probe.get("rotation", 0)))
                for edit in self._spatial_edits:
                    if edit["op"] != "resize" or edit.get("kernel") != "ffmpeg":
                        break
                    self._video_resizers.append(FFmpegFrameResize(edit, rotation=rotation))
                    rotation = 0
                self._spatial_edits = self._spatial_edits[len(self._video_resizers) :]
            self._has_torch_resize = any(
                e["op"] == "resize" and e.get("kernel", "torch") == "torch"
                for e in self._spatial_edits
            )
        else:
            from .image_codec import media_semantics

            arr = storage_array(value)
            self._value = None
            self._semantics = media_semantics(value)
            if arr.ndim == 2:
                self._plain_array = arr[None, :, :]
                self._is_mask = True
            elif arr.ndim == 3 and ("polarity" in self._semantics or "semantic" in self._semantics):
                self._plain_array = arr
                self._is_mask = True
            elif arr.ndim == 3:
                self._plain_array = arr[None, :, :, :]
                self._is_mask = False
            elif arr.ndim == 4:
                self._plain_array = arr
                self._is_mask = False
            else:
                raise ValueError(f"unsupported media array shape: {tuple(arr.shape)}")
            self._shape = tuple(int(n) for n in self._plain_array.shape)
            self._batch = self._shape[0]
            self._height = self._shape[1]
            self._width = self._shape[2]
            self._channels = None if self._is_mask else self._shape[3]
            self._source_storage = storage_dtype(self._plain_array)
            self._effective_storage = self._source_storage
            self._max_stage_frame_pixels = self._height * self._width
            self._spatial_edits = ()
            self._has_torch_resize = False

    @property
    def shape(self) -> tuple[int | None, ...]:
        return self._shape

    @property
    def batch_size(self) -> int | None:
        return self._batch

    @property
    def is_mask(self) -> bool:
        return self._is_mask

    @property
    def max_window_bytes(self) -> int:
        return self._max_window_bytes

    def __enter__(self) -> MediaWindowReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _close_npy(self) -> None:
        if self._npy_handle_cm is not None:
            with contextlib.suppress(Exception):
                self._npy_handle_cm.__exit__(None, None, None)
            self._npy_handle_cm = None
            self._npy_handle = None
            self._npy_source = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_npy()
        container = self._video_state.pop("container", None)
        handle_cm = self._video_state.pop("handle_cm", None)
        iterator = self._video_state.pop("recipe_iter", None)
        if iterator is not None:
            iterator.close()
        self._video_state.clear()
        if container is not None:
            with contextlib.suppress(Exception):
                container.close()
        if handle_cm is not None:
            with contextlib.suppress(Exception):
                handle_cm.__exit__(None, None, None)

    def _open_npy_asset(self, source: ArrayPixelSource) -> Any:
        if self._npy_source is source:
            return self._npy_handle
        self._close_npy()
        if not _is_asset_like(source.asset):
            wire = _asset_wire(source.asset)
            raise ValueError(f"array source {wire['digest']} has no local asset binding")
        handle_cm = cast(Any, source.asset).open()
        handle = handle_cm.__enter__()
        try:
            _verify_npy_header(handle, source)
        except BaseException:
            handle_cm.__exit__(None, None, None)
            raise
        self._npy_handle_cm = handle_cm
        self._npy_handle = handle
        self._npy_source = source
        return handle

    def _read_source_frames(self, unique_indices: list[int]) -> dict[int, Any]:
        """Load only ``unique_indices`` from the backing source (no spatial edits yet)."""
        np = _numpy()
        if self._value is None:
            return {idx: self._plain_array[idx] for idx in unique_indices}

        source = self._value.source
        if isinstance(source, VideoRecipeSource):
            from dinkster_video_runtime import iter_video_pixels

            next_index = self._video_state.get("next_index", 0)
            iterator = self._video_state.get("recipe_iter")
            if iterator is None or min(unique_indices) < next_index:
                if iterator is not None:
                    iterator.close()
                iterator = iter_video_pixels(source.plain_video())
                self._video_state["recipe_iter"] = iterator
                next_index = 0
            result: dict[int, Any] = {}
            wanted = set(unique_indices)
            while next_index <= max(unique_indices):
                try:
                    _, pixels = next(iterator)
                except StopIteration as exc:
                    raise ValueError(
                        "video selection ended before the requested image window"
                    ) from exc
                if next_index in wanted:
                    result[next_index] = pixels
                next_index += 1
                self._video_state["next_index"] = next_index
            return result
        if isinstance(source, VideoFileSource):
            raw_map: dict[int, int] = {}
            for idx in unique_indices:
                if source.source_indices is not None:
                    raw_idx = source.source_indices[idx]
                else:
                    raw_idx = source.clip_start_frame + idx
                raw_map[idx] = raw_idx
            decoded_raw = _decode_video_frames_by_index(
                source,
                set(raw_map.values()),
                cached_state=self._video_state,
                resizers=self._video_resizers,
            )
            return {idx: decoded_raw[raw_idx] for idx, raw_idx in raw_map.items()}

        # ArrayPixelSource
        if source.raw_bytes is not None:
            dtype = _numpy_dtype(source.storage_dtype)
            frame_shape = source.shape[1:]
            frame_elems = math.prod(frame_shape)
            frame_bytes = frame_elems * int(dtype.itemsize)
            return {
                idx: np.frombuffer(
                    source.raw_bytes,
                    dtype=dtype,
                    count=frame_elems,
                    offset=idx * frame_bytes,
                )
                .reshape(frame_shape)
                .copy()
                for idx in unique_indices
            }
        if source.inline_npy is not None:
            arr = np.load(io.BytesIO(source.inline_npy), allow_pickle=False)
            return {idx: arr[idx] for idx in unique_indices}

        # Asset-backed .npy: seek directly to each needed frame offset!
        dtype = _numpy_dtype(source.storage_dtype)
        frame_shape = source.shape[1:]
        frame_bytes = math.prod(frame_shape) * int(dtype.itemsize)
        if source.fortran_order:
            handle = self._open_npy_asset(source)
            total = source.nbytes
            if total > self._max_window_bytes:
                raise ValueError(
                    f"fortran-order .npy source ({total} bytes) exceeds max_window_bytes "
                    f"({self._max_window_bytes})"
                )
            handle.seek(0)
            arr = np.load(handle, allow_pickle=False)
            return {idx: np.ascontiguousarray(arr[idx]) for idx in unique_indices}

        frames: dict[int, Any] = {}
        for idx in sorted(unique_indices):
            shard, local = source.locate(idx)
            handle = self._open_npy_asset(shard)
            handle.seek(shard.data_offset + local * frame_bytes)
            raw = handle.read(frame_bytes)
            if len(raw) != frame_bytes:
                raise ValueError(
                    f"truncated .npy asset while reading frame {idx}: "
                    f"expected {frame_bytes} bytes, got {len(raw)}"
                )
            frames[idx] = np.frombuffer(raw, dtype=dtype).reshape(frame_shape).copy()
        return frames

    def _frame_output_bytes(self, *, normalize: bool) -> int:
        c = 1 if self._is_mask else cast(int, self._channels)
        itemsize = (
            4
            if (normalize or self._effective_storage == "fp32")
            else _dtype_itemsize(self._effective_storage)
        )
        return self._height * self._width * c * itemsize

    def _stage_frame_bytes(self, *, normalize: bool) -> int:
        c = 1 if self._is_mask else cast(int, self._channels)
        src_itemsize = _dtype_itemsize(self._source_storage)
        work_itemsize = (
            4
            if (normalize or self._has_torch_resize or self._effective_storage == "fp32")
            else src_itemsize
        )
        return self._max_stage_frame_pixels * c * max(src_itemsize, work_itemsize)

    def read(self, start: int, count: int, *, normalize: bool = True) -> Any:
        """Read output frames ``[start, start + count)`` as a fresh writable numpy array."""
        if self._closed:
            raise ValueError("MediaWindowReader is closed")
        if type(start) is not int or start < 0:
            raise ValueError("window start must be a nonnegative integer")
        if type(count) is not int or count < 0:
            raise ValueError("window count must be a nonnegative integer")
        if self._batch is None:
            raise ValueError("media value has unknown batch length")
        if start + count > self._batch:
            raise ValueError(
                f"window [{start}, {start + count}) exceeds batch length {self._batch}"
            )

        np = _numpy()
        from .image_codec import copy_media_semantics

        out_dtype = (
            np.float32
            if (normalize or self._effective_storage == "fp32")
            else _numpy_dtype(self._effective_storage)
        )
        out_shape = (
            (count, self._height, self._width)
            if self._is_mask
            else (count, self._height, self._width, cast(int, self._channels))
        )
        if count == 0:
            empty = np.empty(out_shape, dtype=out_dtype)
            return copy_media_semantics(self._value or self._plain_array, empty)

        out_bytes = count * self._frame_output_bytes(normalize=normalize)
        if out_bytes > self._max_window_bytes:
            raise ValueError(
                f"requested window ({out_bytes} bytes) exceeds "
                f"max_window_bytes ({self._max_window_bytes})"
            )
        stage_bytes = self._stage_frame_bytes(normalize=normalize)
        if stage_bytes > self._max_window_bytes:
            raise ValueError(
                f"single-frame working set ({stage_bytes} bytes) exceeds max_window_bytes "
                f"({self._max_window_bytes})"
            )

        if self._value is None:
            needed_order = list(range(start, start + count))
        else:
            src_batch = self._value.source.batch_size
            if src_batch is None:
                raise ValueError("media source has unknown batch length")
            needed_order = map_output_indices(src_batch, self._value.edits, start, count)

        unique_indices = sorted(set(needed_order))
        # Evaluate unique frames in bounded sub-chunks if needed to stay within max_window_bytes.
        sub_chunk = max(1, self._max_window_bytes // stage_bytes)
        polarity = cast(str, self._semantics.get("polarity", "coverage"))
        premultiplied = self._semantics.get("alpha") == "premultiplied"
        # Preserve native source precision (e.g. uint16 for PyAV resize) through spatial ops;
        # torch resize normalizes to float32 at its own kernel step. For masks with torch resize,
        # normalize first so mask polarity inversion precedes float32 interpolation.
        must_normalize_before_spatial = self._is_mask and self._has_torch_resize

        transformed: dict[int, Any] = {}
        for offset in range(0, len(unique_indices), sub_chunk):
            batch_indices = unique_indices[offset : offset + sub_chunk]
            raw_frames = self._read_source_frames(batch_indices)
            stacked = np.stack([raw_frames[idx] for idx in batch_indices], axis=0)
            if must_normalize_before_spatial:
                stacked = _normalize_storage_chunk(
                    stacked, is_mask=self._is_mask, polarity=polarity
                )
            if self._spatial_edits:
                stacked = apply_spatial_edits(
                    stacked,
                    self._spatial_edits,
                    is_mask=self._is_mask,
                    premultiplied=premultiplied,
                )
            if normalize and stacked.dtype != np.float32:
                stacked = _normalize_storage_chunk(
                    stacked, is_mask=self._is_mask, polarity=polarity
                )
            for pos, src_idx in enumerate(batch_indices):
                transformed[src_idx] = stacked[pos]

        result = np.empty(out_shape, dtype=out_dtype)
        for out_pos, src_idx in enumerate(needed_order):
            result[out_pos] = transformed[src_idx]
        assert result.flags.writeable
        if self._semantics:
            return copy_media_semantics(self._value or self._plain_array, result)
        return result

    def _array_region(self, source: ArrayPixelSource, index: int) -> _Region:
        np = _numpy()
        dtype = _numpy_dtype(source.storage_dtype)
        data = source.raw_bytes if source.raw_bytes is not None else source.inline_npy
        if data is not None:
            view = np.ndarray(
                source.shape,
                dtype,
                data,
                source.data_offset,
                order="F" if source.fortran_order else "C",
            )
            return lambda y, end, x, stop: view[index : index + 1, y:end, x:stop]

        source, index = source.locate(index)
        handle = self._open_npy_asset(source)
        stride = (source.channels or 1) * dtype.itemsize

        def samples(offset: int, size: int) -> Any:
            handle.seek(source.data_offset + offset)
            raw = handle.read(size)
            if len(raw) != size:
                raise ValueError(f"truncated .npy asset while reading frame {index}")
            return np.frombuffer(raw, dtype)

        def region(y: int, end: int, x: int, stop: int) -> Any:
            result = np.empty((1, end - y, stop - x, *source.shape[3:]), dtype=dtype)
            if source.fortran_order:
                channels = source.channels or 1
                planes = result.reshape(end - y, stop - x, channels)
                step = source.batch_size
                rows = max(1, self._max_window_bytes // (8 * step * dtype.itemsize))
                for c in range(channels):
                    for col in range(x, stop):
                        base = (c * source.width + col) * source.height
                        for row in range(y, end, rows):
                            last = min(end, row + rows)
                            offset = ((base + row) * step + index) * dtype.itemsize
                            size = ((last - row - 1) * step + 1) * dtype.itemsize
                            planes[row - y : last - y, col - x, c] = samples(offset, size)[::step]
                return result
            size = (stop - x) * stride
            for row in range(y, end):
                offset = ((index * source.height + row) * source.width + x) * stride
                result[0, row - y] = samples(offset, size).reshape(result.shape[2:])
            return result

        return region

    def iter_pixel_chunks(self) -> Iterator[Any]:
        """Yield normalized tiles for reductions. Tiles need not be in raster order."""
        if self._closed:
            raise ValueError("MediaWindowReader is closed")
        value = self._value
        source = value.source if value is not None else None
        # Video decoders and nonseparable kernels retain their whole-frame contract.
        if (source is not None and not isinstance(source, ArrayPixelSource)) or any(
            e["op"] == "resize"
            and (e["kernel"] != "torch" or e["fit"] != "stretch" or e["method"] == "bislerp")
            for e in self._spatial_edits
        ):
            yield from self.iter_chunks(chunk_frames=1)
            return

        assert self._batch is not None
        # Reserve room for storage, normalization, both filter passes and the yielded tile.
        # Nested filters can each retain a partial result and one column band.
        depth = sum(e["op"] == "resize" for e in self._spatial_edits)
        pixels = self._max_window_bytes // (
            (6 + 2 * depth) * (self._channels or 1) * max(4, _dtype_itemsize(self._source_storage))
        )
        if pixels < 1:
            raise ValueError("pixel exceeds chunk budget")
        polarity = cast(str, self._semantics.get("polarity", "coverage"))
        if source is None:
            columns = min(self._width, pixels)
            rows = pixels // columns
            for frame in self._plain_array:
                for y in range(0, self._height, rows):
                    for x in range(0, self._width, columns):
                        yield _normalize_storage_chunk(
                            frame[None, y : y + rows, x : x + columns],
                            is_mask=self._is_mask,
                            polarity=polarity,
                        )
            return

        assert value is not None
        for index in map_output_indices(source.batch_size, value.edits, 0, self._batch):
            raw = self._array_region(source, index)

            def read(y: int, end: int, x: int, stop: int, raw: _Region = raw) -> Any:
                return _normalize_storage_chunk(
                    raw(y, end, x, stop), is_mask=self._is_mask, polarity=polarity
                )

            h, w = source.height, source.width
            row_limit = pixels
            column_limit = w
            region: _Region = read
            for edit in self._spatial_edits:
                if edit["op"] == "resize":
                    region = _resize_region(region, edit, h, w, pixels, self._is_mask)
                    row_limit = cast(int, edit["height"])
                    column_limit = pixels // max(h, row_limit)
                else:
                    region = _view_region(region, edit, h, w)
                if edit["op"] in ("resize", "crop"):
                    h, w = cast(int, edit["height"]), cast(int, edit["width"])
                elif edit.get("clockwise") in (1, 3):
                    h, w = w, h
                    row_limit, column_limit = column_limit, row_limit
            columns = min(w, pixels, column_limit)
            rows = min(row_limit, pixels // columns)
            for y in range(0, h, rows):
                for x in range(0, w, columns):
                    yield region(y, min(h, y + rows), x, min(w, x + columns))

    def iter_chunks(
        self,
        *,
        chunk_frames: int | None = None,
        max_chunk_bytes: int | None = None,
        normalize: bool = True,
    ) -> Iterator[Any]:
        """Yield consecutive bounded chunks covering the entire batch."""
        if self._batch is None:
            raise ValueError("media value has unknown batch length")
        budget = (
            self._max_window_bytes
            if max_chunk_bytes is None
            else min(max_chunk_bytes, self._max_window_bytes)
        )
        frame_bytes = max(
            1,
            self._frame_output_bytes(normalize=normalize),
            self._stage_frame_bytes(normalize=normalize),
        )
        if frame_bytes > budget:
            raise ValueError(
                f"single frame ({frame_bytes} bytes) exceeds chunk budget ({budget} bytes)"
            )
        step = max(1, budget // frame_bytes)
        if chunk_frames is not None:
            if type(chunk_frames) is not int or chunk_frames < 1:
                raise ValueError("chunk_frames must be a positive integer")
            step = min(step, chunk_frames)
        for start in range(0, self._batch, step):
            count = min(step, self._batch - start)
            yield self.read(start, count, normalize=normalize)


def open_media_window(
    value: object,
    *,
    max_window_bytes: int = MEDIA_DEFAULT_WINDOW_BYTES,
) -> MediaWindowReader:
    return MediaWindowReader(value, max_window_bytes=max_window_bytes)


def materialize_media(
    value: object,
    *,
    normalize: bool = True,
    writable: bool = True,
    max_bytes: int = MEDIA_MATERIALIZE_LIMIT_BYTES,
    chunk_bytes: int = MEDIA_DEFAULT_WINDOW_BYTES,
) -> Any:
    """Materialize a whole EditedImage/EditedMask (or array) in bounded working chunks.

    Deliberate whole-batch consumers pay one output allocation while intermediate
    decode/edit stages remain bounded by ``chunk_bytes``. Always returns fresh
    caller-owned writable storage when ``writable=True``.
    """
    np = _numpy()
    from .image_codec import copy_media_semantics

    if not isinstance(value, EditedMedia):
        from .storage import image_input

        if normalize:
            result = np.asarray(image_input(value))
            if writable and (not result.flags.writeable or result is value):
                result = result.copy()
            return copy_media_semantics(value, result) if result is not value else result
        arr = storage_array(value)
        if writable:
            arr = np.ascontiguousarray(arr).copy()
        return copy_media_semantics(value, arr)

    if value.batch_size is None:
        raise ValueError("cannot materialize media with unknown batch length")
    batch = value.batch_size
    is_mask = value.kind == "mask"
    eff_storage = value.effective_storage_dtype
    out_dtype = np.float32 if (normalize or eff_storage == "fp32") else _numpy_dtype(eff_storage)
    out_shape = (
        (batch, value.height, value.width)
        if is_mask
        else (batch, value.height, value.width, cast(int, value.channels))
    )
    total_bytes = math.prod(out_shape) * int(np.dtype(out_dtype).itemsize)
    if total_bytes > max_bytes:
        raise ValueError(
            f"materialized media ({total_bytes} bytes) exceeds limit ({max_bytes} bytes)"
        )
    if batch == 0:
        empty = np.empty(out_shape, dtype=out_dtype)
        return copy_media_semantics(value, empty) if value.semantics else empty

    # Ensure reader window budget accommodates at least one frame up to MEDIA_MAX_WINDOW_BYTES.
    single_stage = value.max_stage_frame_bytes
    effective_window = min(MEDIA_MAX_WINDOW_BYTES, max(chunk_bytes, single_stage))
    if single_stage > MEDIA_MAX_WINDOW_BYTES:
        raise ValueError(
            f"single-frame working set ({single_stage} bytes) exceeds MEDIA_MAX_WINDOW_BYTES "
            f"({MEDIA_MAX_WINDOW_BYTES})"
        )

    output = np.empty(out_shape, dtype=out_dtype)
    cursor = 0
    with MediaWindowReader(value, max_window_bytes=effective_window) as reader:
        for chunk in reader.iter_chunks(normalize=normalize):
            n = int(chunk.shape[0])
            output[cursor : cursor + n] = chunk
            cursor += n
    assert output.flags.writeable
    return copy_media_semantics(value, output) if value.semantics else output
