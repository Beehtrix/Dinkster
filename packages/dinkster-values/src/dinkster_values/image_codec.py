"""The standard image-array codec: npy bytes across boundaries, PNG out.

Image tensors are the first value family whose payload must be USABLE on
both sides of an interpreter boundary: produced as torch tensors in a
foreign worker (the ComfyUI compat child), rendered as PNG bytes by the
engine process - which deliberately has no torch. The default codec cannot
serve that split (pickled torch tensors only unpickle where torch lives),
so this module fixes the byte contract to numpy's ``.npy`` format: dtype,
shape and raw data, readable wherever numpy is. Each side registers the
runtime form its process needs (torch tensor in the worker, numpy array in
the engine) over the SAME bytes; fingerprints hash the raw data, so cache
identity never depends on which form a process holds (hazard H4).

Image operations use numpy and raw pixel fingerprints use blake3 at call
time. Importing dinkster-values requires neither package.

Array layout contract: channels last, float values in [0, 1] -
``[H, W]``, ``[H, W, C]`` or batched ``[B, H, W, C]`` with C in {1, 2, 3, 4}.
The PNG renderer draws the selected batch element, defaulting to the first;
grids and filmstrips are presentation policy, a client concern.
Mask values reuse the array bytes with ``[H, W]`` or ``[B, H, W]`` layout
and a renderer that treats the first axis as the batch.
"""

from __future__ import annotations

import importlib
import io
import json
import math
import struct
import zlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from .limits import MEDIA_HEADER_LIMIT, MEDIA_INLINE_LIMIT, MEDIA_MAX_ARRAY_SHARDS
from .media_bytes import MediaBytes, MediaExtent, media_view
from .media_edits import (
    MASK_INTERPRETATIONS,
    MEDIA_DEFAULT_WINDOW_BYTES,
    MEDIA_INTERPRETER_VERSION,
    MEDIA_RECIPE_VERSION,
)
from .media_work import check_media_work
from .model import stable_hash
from .registry import BufferEncoding, InvalidRenditionRequest
from .resources import COST_META_KEY
from .storage import array_storage_meta, image_input, storage_array, storage_dtype

__all__ = [
    "IMAGE_BATCH_MERGER_ID",
    "IMAGE_COMPACT_MAGIC",
    "IMAGE_EDIT_MAGIC",
    "IMAGE_FILE_DECODER_ID",
    "MASK_EDIT_MAGIC",
    "PNG_CONTAINER_VERSION",
    "annotate_image",
    "annotate_mask",
    "copy_media_semantics",
    "decode_image_array",
    "decode_image_file",
    "decode_mask_array",
    "encode_canonical_png",
    "encode_image_array",
    "encode_image_array_compact",
    "image_array_fingerprint",
    "image_array_meta",
    "image_encoded_meta",
    "mask_array_meta",
    "media_semantics",
    "merge_image_batches",
    "prepare_image_array_encoding",
    "render_image_png",
    "render_mask_png",
    "validate_image_encoded",
]

PNG_CONTAINER_VERSION = "stored-v1"
IMAGE_COMPACT_MAGIC = b"DINKSTER-IMGZ\x01"
_COMPACT_MAX_BYTES = 1024 * 1024 * 1024
IMAGE_EDIT_MAGIC = b"DINKSTER-IMAGE\x02"
MASK_EDIT_MAGIC = b"DINKSTER-MASK\x02"
_IMAGE_EDIT_PREFIX = b"DINKSTER-IMAGE"
_MASK_EDIT_PREFIX = b"DINKSTER-MASK"


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover - both venvs ship numpy
        raise RuntimeError("the image-array codec needs numpy in this interpreter") from exc
    return numpy


def _as_array(obj: object) -> Any:
    """The portable storage form, without expanding reduced-precision values."""
    return storage_array(obj)


_MEDIA_MAGIC = b"DINKSTER-MEDIA\x01"
_MEDIA_LIMIT = 4096
_DEFAULT_COLOR: dict[str, object] = {"primaries": 1, "transfer": 13, "range": 2}


def image_color(value: object = None) -> dict[str, object]:
    """Validate FFmpeg color enums without converting pixels or rejecting reserved values."""
    if value is None:
        return dict(_DEFAULT_COLOR)
    if not isinstance(value, Mapping):
        raise ValueError("image color must be an object")
    color = dict(cast("Mapping[str, object]", value))
    if set(color) - {"primaries", "transfer", "range", "matrix", "bit_depth"}:
        raise ValueError("unknown image color field")
    if not {"primaries", "transfer", "range"} <= set(color):
        raise ValueError("image color requires primaries, transfer and range")
    for key, field in color.items():
        if type(field) is not int or field < 0:
            raise ValueError(f"invalid image color {key}")
    return color


def canonical_media_semantics(value: object, shape: tuple[int, ...]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("media semantics must be an object")
    metadata = dict(cast("Mapping[str, object]", value))
    if set(metadata) - {
        "alpha",
        "color",
        "polarity",
        "semantic",
        "interpretation",
        "preserve_precision",
    }:
        raise ValueError("unknown media semantic field")
    if "preserve_precision" in metadata and type(metadata["preserve_precision"]) is not bool:
        raise ValueError("preserve_precision must be a bool")
    alpha = metadata.get("alpha")
    if alpha is not None:
        if alpha not in ("straight", "premultiplied", "none"):
            raise ValueError("invalid alpha mode")
        present = len(shape) in (3, 4) and shape[-1] in (2, 4)
        if (alpha != "none") != present:
            raise ValueError("alpha mode does not match image channel count")
        if alpha != "premultiplied":
            metadata.pop("alpha")
        else:
            metadata["preserve_precision"] = True
    if "color" in metadata:
        color = image_color(metadata["color"])
        metadata["color"] = color
        if not (
            1 <= cast(int, color.get("bit_depth", 8)) <= 8
            and color["primaries"] == 1
            and color["transfer"] in (1, 13)
            and color["range"] == 2
            and color.get("matrix", 0) in (0, 1)
        ):
            metadata["preserve_precision"] = True
        if color == _DEFAULT_COLOR:
            metadata.pop("color")
    if "polarity" in metadata:
        if metadata["polarity"] not in ("coverage", "transparency"):
            raise ValueError("invalid mask polarity")
        if metadata["polarity"] == "coverage":
            metadata.pop("polarity")
    if "semantic" in metadata:
        if metadata["semantic"] not in ("alpha", "selection", "other"):
            raise ValueError("invalid mask semantic")
        if metadata["semantic"] == "selection":
            metadata.pop("semantic")
        else:
            metadata["preserve_precision"] = True
    if "interpretation" in metadata:
        if metadata["interpretation"] not in MASK_INTERPRETATIONS:
            raise ValueError("invalid mask interpretation")
        if metadata["interpretation"] == "soft":
            metadata.pop("interpretation")
    if ("polarity" in metadata or "semantic" in metadata or "interpretation" in metadata) and (
        "alpha" in metadata or "color" in metadata
    ):
        raise ValueError("image and mask semantics cannot be combined")
    return metadata


_canonical_semantics = canonical_media_semantics


def _shape(obj: object) -> tuple[int, ...]:
    shape = getattr(obj, "shape", None)
    if shape is None:
        return tuple(int(n) for n in _as_array(obj).shape)
    return tuple(0 if n is None else int(n) for n in shape)


def media_semantics(obj: object) -> dict[str, object]:
    """Explicit semantics of this object; array operations do not infer new claims."""
    from .image_edits import EditedMedia

    if isinstance(obj, EditedMedia):
        return obj.plain_semantics()
    metadata = _canonical_semantics(getattr(obj, "_dinkster_media", {}), _shape(obj))
    if storage_dtype(obj) in ("uint16", "float64"):
        metadata["preserve_precision"] = True
    return metadata


def _annotate(obj: object, metadata: Mapping[str, object]) -> Any:
    from .image_edits import EditedMedia

    canonical = _canonical_semantics(metadata, _shape(obj))
    if isinstance(obj, EditedMedia):
        return obj.with_semantics(canonical)
    if hasattr(obj, "detach"):
        # A new tensor view avoids changing annotations on an aliased input.
        result = cast("Any", obj).view_as(obj)
    else:
        from ._media_array import MediaArray

        result = _numpy().asarray(obj).view(MediaArray)
    result._dinkster_media = canonical
    return result


def annotate_image(
    obj: object,
    *,
    alpha: str | None = None,
    color: Mapping[str, object] | None = None,
    preserve_precision: bool | None = None,
) -> Any:
    metadata = media_semantics(obj)
    if alpha is not None:
        metadata["alpha"] = alpha
    if color is not None:
        metadata["color"] = dict(color)
    if preserve_precision is not None:
        metadata["preserve_precision"] = (
            metadata.get("preserve_precision") is True or preserve_precision
        )
    return _annotate(obj, metadata)


def annotate_mask(
    obj: object,
    *,
    polarity: str = "coverage",
    semantic: str = "selection",
    interpretation: str = "soft",
    preserve_precision: bool | None = None,
) -> Any:
    previous = media_semantics(obj)
    metadata: dict[str, object] = {
        "polarity": polarity,
        "semantic": semantic,
        "interpretation": interpretation,
    }
    if "preserve_precision" in previous:
        metadata["preserve_precision"] = previous["preserve_precision"]
    if preserve_precision is not None:
        metadata["preserve_precision"] = (
            metadata.get("preserve_precision") is True or preserve_precision
        )
    return _annotate(obj, metadata)


def copy_media_semantics(source: object, result: object) -> Any:
    metadata = media_semantics(source)
    shape = _shape(result)
    if len(shape) not in (3, 4) or shape[-1] not in (2, 4):
        metadata.pop("alpha", None)
    return _annotate(result, metadata) if metadata else result


def _semantic_bytes(obj: object) -> bytes:
    metadata = media_semantics(obj)
    if not metadata:
        return b""
    data = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > _MEDIA_LIMIT:
        raise ValueError("media semantics exceed the metadata budget")
    return data


def _media_trailer(obj: object) -> bytes:
    data = _semantic_bytes(obj)
    return _MEDIA_MAGIC + struct.pack("<I", len(data)) + data if data else b""


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant in media recipe: {token}")


def _is_v2_recipe_bytes(data: bytes | memoryview) -> bool:
    prefix = bytes(data[: len(IMAGE_EDIT_MAGIC)])
    return prefix.startswith(_IMAGE_EDIT_PREFIX) or prefix.startswith(_MASK_EDIT_PREFIX)


def _v2_magic_and_kind(data: MediaBytes) -> tuple[bytes, str]:
    prefix = bytes(data[: len(IMAGE_EDIT_MAGIC)])
    if prefix.startswith(IMAGE_EDIT_MAGIC):
        return IMAGE_EDIT_MAGIC, "image"
    if prefix.startswith(MASK_EDIT_MAGIC):
        return MASK_EDIT_MAGIC, "mask"
    raise ValueError("unsupported media recipe wire version")


def _encode_probe_value(value: object) -> object:
    from fractions import Fraction

    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, Mapping):
        return {
            str(k): _encode_probe_value(v)
            for k, v in cast("Mapping[object, object]", value).items()
        }
    if isinstance(value, (list, tuple)):
        return [_encode_probe_value(item) for item in cast("Sequence[object]", value)]
    return value


def _encode_probe_wire(probe: Mapping[str, object]) -> dict[str, object]:
    return cast("dict[str, object]", _encode_probe_value(probe))


def _decode_rational_field(val: object, field: str) -> object:
    from fractions import Fraction

    if val is None:
        return None
    if isinstance(val, list):
        pair = cast("list[object]", val)
        if len(pair) == 2:
            num, den = pair[0], pair[1]
            if type(num) is not int or type(den) is not int or den <= 0:
                raise ValueError(f"invalid rational probe field {field}")
            return Fraction(num, den)
        raise ValueError(f"invalid rational probe field {field}")
    if type(val) is int:
        return Fraction(val, 1)
    raise ValueError(f"invalid rational probe field {field}")


def _decode_probe_wire(raw: Mapping[str, object]) -> dict[str, object]:
    result = dict(raw)
    for key in ("duration", "fps", "start_time", "time_base"):
        if key in result:
            result[key] = _decode_rational_field(result[key], key)
    if "audio" in result:
        raw_audio = result["audio"]
        if not isinstance(raw_audio, list):
            raise ValueError("VIDEO audio probe must be a list")
        decoded_audio: list[dict[str, object]] = []
        for item in cast("list[object]", raw_audio):
            if not isinstance(item, Mapping):
                raise ValueError("VIDEO audio probe entry must be an object")
            stream = {str(k): v for k, v in cast("Mapping[object, object]", item).items()}
            for key in ("time_base", "start_time", "duration"):
                if key in stream:
                    stream[key] = _decode_rational_field(stream[key], f"audio.{key}")
            decoded_audio.append(stream)
        result["audio"] = decoded_audio
    return result


def _encode_edited_media(obj: Any) -> bytes:
    from .image_edits import ArrayPixelSource, EditedMedia, VideoFileSource, VideoRecipeSource

    assert isinstance(obj, EditedMedia)
    magic = MASK_EDIT_MAGIC if obj.kind == "mask" else IMAGE_EDIT_MAGIC
    source = obj.source
    tail = b""

    src_wire: dict[str, object]
    if isinstance(source, VideoRecipeSource):
        from .video_codec import encode_video

        src_wire = {"kind": "video-recipe", "frame_count": source.frame_count}
        tail = encode_video(source.plain_video())
    elif isinstance(source, VideoFileSource):
        src_wire = {
            "kind": "video",
            "probe": _encode_probe_wire(source.probe),
            "channel": source.channel,
        }
        if source.clip_start_frame:
            src_wire["clip_start_frame"] = source.clip_start_frame
        if source.clip_frame_count is not None:
            src_wire["clip_frame_count"] = source.clip_frame_count
        if source.source_indices is not None:
            src_wire["source_indices"] = list(source.source_indices)
        if isinstance(source.source, bytes):
            if len(source.source) > MEDIA_INLINE_LIMIT:
                raise ValueError(f"inline video source exceeds {MEDIA_INLINE_LIMIT} bytes")
            src_wire["inline_bytes"] = len(source.source)
            tail = source.source
        else:
            src_wire["asset"] = source.asset_wire()
    else:
        assert isinstance(source, ArrayPixelSource)
        src_wire = {
            "kind": "array",
            "shape": list(source.shape),
            "storage_dtype": source.storage_dtype,
            "dtype": source.dtype,
            "fortran_order": source.fortran_order,
        }
        if source.shards:
            src_wire["shards"] = [
                {
                    "asset": part.asset_wire(),
                    "frames": part.batch_size,
                    "data_offset": part.data_offset,
                }
                for part in source.shards
            ]
        elif source.asset is not None:
            src_wire["asset"] = source.asset_wire()
            src_wire["data_offset"] = source.data_offset
        elif source.inline_npy is not None:
            src_wire["inline_npy"] = len(source.inline_npy)
            src_wire["data_offset"] = source.data_offset
            tail = source.inline_npy
        else:
            if source.nbytes > MEDIA_INLINE_LIMIT:
                raise ValueError(
                    "large array-backed edited media must be published "
                    "to an AssetRef before encoding"
                )
            np = _numpy()
            from .image_edits import storage_numpy_dtype

            assert source.raw_bytes is not None
            arr_view = np.frombuffer(
                source.raw_bytes, dtype=storage_numpy_dtype(source.storage_dtype)
            ).reshape(source.shape)
            buf = io.BytesIO()
            np.save(buf, arr_view, allow_pickle=False)
            tail = buf.getvalue()
            if len(tail) > MEDIA_INLINE_LIMIT:
                raise ValueError(
                    "inline array-backed edited media exceeds "
                    "MEDIA_INLINE_LIMIT; publish to an AssetRef"
                )
            _, _, _, offset = _array_header(tail)
            src_wire["inline_npy"] = len(tail)
            src_wire["data_offset"] = offset

    header: dict[str, object] = {
        "version": MEDIA_RECIPE_VERSION,
        "kind": obj.kind,
        "interpreter_version": MEDIA_INTERPRETER_VERSION,
        "source": src_wire,
        "semantics": obj.plain_semantics(),
        "edits": obj.plain_edits(),
    }
    header_bytes = json.dumps(
        header, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if len(header_bytes) > MEDIA_HEADER_LIMIT:
        raise ValueError(f"media recipe header exceeds {MEDIA_HEADER_LIMIT} bytes")
    return magic + struct.pack("<I", len(header_bytes)) + header_bytes + tail


def _decode_edited_media(data: MediaBytes, *, expected_kind: str | None = None) -> Any:
    from .image_edits import (
        ArrayPixelSource,
        EditedImage,
        EditedMask,
        VideoFileSource,
        VideoRecipeSource,
        storage_numpy_dtype,
    )

    magic, magic_kind = _v2_magic_and_kind(data)
    if expected_kind is not None and magic_kind != expected_kind:
        raise ValueError(
            f"encoded media kind '{magic_kind}' does not match expected '{expected_kind}'"
        )
    header_prefix = len(magic) + 4
    if len(data) < header_prefix:
        raise ValueError("truncated media recipe header")
    header_len = struct.unpack("<I", bytes(data[len(magic) : header_prefix]))[0]
    if header_len > MEDIA_HEADER_LIMIT or header_prefix + header_len > len(data):
        raise ValueError("media recipe header length is out of bounds")
    try:
        raw_header = cast(
            object,
            json.loads(
                bytes(data[header_prefix : header_prefix + header_len]).decode("utf-8"),
                object_pairs_hook=_unique_pairs,
                parse_constant=_reject_nonfinite,
            ),
        )
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("invalid media recipe JSON") from exc
    if not isinstance(raw_header, dict):
        raise ValueError("media recipe header must be an object")
    header = cast("dict[str, object]", raw_header)
    required = {"version", "kind", "interpreter_version", "source", "semantics", "edits"}
    if set(header) != required:
        raise ValueError("media recipe header has missing or unknown fields")
    if type(header["version"]) is not int or header["version"] != MEDIA_RECIPE_VERSION:
        raise ValueError(f"unsupported media recipe version: {header['version']!r}")
    if (
        type(header["interpreter_version"]) is not int
        or header["interpreter_version"] != MEDIA_INTERPRETER_VERSION
    ):
        raise ValueError(
            f"unsupported media interpreter version: {header['interpreter_version']!r}"
        )
    if header["kind"] != magic_kind:
        raise ValueError("media recipe kind does not match wire magic")

    tail = media_view(data, header_prefix + header_len)
    raw_src = header["source"]
    if not isinstance(raw_src, dict):
        raise ValueError("media recipe source must be an object")
    src_obj = cast("dict[str, object]", raw_src)
    src_kind = src_obj.get("kind")
    source: VideoFileSource | ArrayPixelSource | VideoRecipeSource
    if src_kind == "video-recipe":
        from .video_codec import decode_video

        if set(src_obj) != {"kind", "frame_count"}:
            raise ValueError("video recipe source contains unknown fields")
        source = VideoRecipeSource(decode_video(tail), cast(int, src_obj["frame_count"]))
    elif src_kind == "video":
        allowed = {
            "kind",
            "asset",
            "inline_bytes",
            "probe",
            "channel",
            "clip_start_frame",
            "clip_frame_count",
            "source_indices",
        }
        if set(src_obj) - allowed:
            raise ValueError("video media source contains unknown fields")
        has_asset = "asset" in src_obj
        has_inline = "inline_bytes" in src_obj
        if has_asset == has_inline:
            raise ValueError("video media source requires exactly one of asset or inline_bytes")
        if has_inline:
            n = src_obj["inline_bytes"]
            if type(n) is not int or n < 0 or n > MEDIA_INLINE_LIMIT or len(tail) != n:
                raise ValueError("invalid inline video payload size")
            raw_source: object = bytes(tail)
        else:
            if tail:
                raise ValueError("asset-backed media recipe must not carry trailing bytes")
            raw_source = src_obj["asset"]
        raw_probe = src_obj.get("probe")
        if not isinstance(raw_probe, dict):
            raise ValueError("video media source requires probe object")
        raw_indices = src_obj.get("source_indices")
        if raw_indices is not None:
            if not isinstance(raw_indices, list):
                raise ValueError("source_indices must be a list")
            indices_list = cast("list[object]", raw_indices)
            if any(type(item) is not int for item in indices_list):
                raise ValueError("source_indices entries must be integers")
            indices_tuple: tuple[int, ...] | None = tuple(cast("list[int]", indices_list))
        else:
            indices_tuple = None
        source = VideoFileSource(
            source=raw_source,
            probe=_decode_probe_wire(cast("dict[str, object]", raw_probe)),
            channel=cast(str, src_obj.get("channel", "rgb")),
            clip_start_frame=cast(int, src_obj.get("clip_start_frame", 0)),
            clip_frame_count=cast("int | None", src_obj.get("clip_frame_count")),
            source_indices=indices_tuple,
        )
    elif src_kind == "array":
        allowed = {
            "kind",
            "asset",
            "shards",
            "inline_npy",
            "shape",
            "storage_dtype",
            "dtype",
            "data_offset",
            "fortran_order",
        }
        if set(src_obj) - allowed:
            raise ValueError("array media source contains unknown fields")
        has_asset = "asset" in src_obj
        has_inline = "inline_npy" in src_obj
        if has_asset + has_inline + ("shards" in src_obj) != 1:
            raise ValueError("array media source requires exactly one backing source")
        raw_shape = src_obj.get("shape")
        if not isinstance(raw_shape, list):
            raise ValueError("array media source requires shape list")
        shape_list = cast("list[object]", raw_shape)
        if any(type(item) is not int for item in shape_list):
            raise ValueError("array media source shape must contain integers")
        shape = tuple(cast("list[int]", shape_list))
        storage_kind = src_obj.get("storage_dtype")
        dtype_name = src_obj.get("dtype")
        data_offset = src_obj.get("data_offset", 0)
        fortran_order = src_obj.get("fortran_order")
        if not isinstance(storage_kind, str) or not isinstance(dtype_name, str):
            raise ValueError("array media source requires string storage_dtype and dtype")
        if type(fortran_order) is not bool or type(data_offset) is not int:
            raise ValueError("array media source requires bool fortran_order and int data_offset")
        if "shards" in src_obj:
            raw_shards = src_obj["shards"]
            if (
                tail
                or "data_offset" in src_obj
                or not isinstance(raw_shards, list)
                or not 2 <= len(cast(list[object], raw_shards)) <= MEDIA_MAX_ARRAY_SHARDS
                or len(shape) != 4
            ):
                raise ValueError("invalid array shard descriptor")
            shards: list[ArrayPixelSource] = []
            for entry in cast(list[object], raw_shards):
                if not isinstance(entry, dict) or cast(dict[str, object], entry).keys() != {
                    "asset",
                    "frames",
                    "data_offset",
                }:
                    raise ValueError("invalid array shard fields")
                part = cast(dict[str, Any], entry)
                shards.append(
                    ArrayPixelSource(
                        shape=(part["frames"], *shape[1:]),
                        storage_dtype=storage_kind,
                        dtype=dtype_name,
                        asset=part["asset"],
                        data_offset=part["data_offset"],
                    )
                )
            source = ArrayPixelSource(
                shape=shape,
                storage_dtype=storage_kind,
                dtype=dtype_name,
                fortran_order=fortran_order,
                shards=tuple(shards),
            )
        elif has_inline:
            n = src_obj["inline_npy"]
            if type(n) is not int or n < 16 or n > MEDIA_INLINE_LIMIT or len(tail) != n:
                raise ValueError("invalid inline_npy payload size")
            hdr_shape, hdr_fortran, hdr_dtype, hdr_offset = read_npy_header(bytes(tail[:10_032]))
            if (
                hdr_shape != shape
                or hdr_fortran != fortran_order
                or hdr_dtype != storage_numpy_dtype(storage_kind)
                or hdr_offset != data_offset
            ):
                raise ValueError("inline .npy header does not match array source descriptor")
            source = ArrayPixelSource(
                shape=shape,
                storage_dtype=storage_kind,
                dtype=dtype_name,
                inline_npy=bytes(tail),
                data_offset=data_offset,
                fortran_order=fortran_order,
            )
        else:
            if tail:
                raise ValueError("asset-backed media recipe must not carry trailing bytes")
            source = ArrayPixelSource(
                shape=shape,
                storage_dtype=storage_kind,
                dtype=dtype_name,
                asset=src_obj["asset"],
                data_offset=data_offset,
                fortran_order=fortran_order,
            )
    else:
        raise ValueError(f"unsupported media source kind: {src_kind!r}")

    raw_edits = header["edits"]
    raw_semantics = header["semantics"]
    if not isinstance(raw_edits, list) or not isinstance(raw_semantics, dict):
        raise ValueError("media recipe edits must be a list and semantics must be an object")
    edits = cast("list[Mapping[str, object]]", raw_edits)
    semantics = cast("dict[str, object]", raw_semantics)
    cls = EditedMask if magic_kind == "mask" else EditedImage
    return cls(source=source, edits=tuple(edits), semantics=semantics)


def encode_image_array(obj: object) -> bytes:
    """Image/mask array or EditedImage/EditedMask -> portable wire bytes."""
    from .image_edits import EditedMedia

    if isinstance(obj, EditedMedia):
        return _encode_edited_media(obj)
    np = _numpy()
    buffer = io.BytesIO()
    np.save(buffer, _as_array(obj), allow_pickle=False)  # pyright: ignore[reportUnknownMemberType]
    buffer.write(_media_trailer(obj))
    return buffer.getvalue()


def encode_image_array_compact(obj: object) -> bytes:
    """Compact network-profile wire bytes for IMAGE/MASK arrays (fast zlib level 1)."""
    from .image_edits import EditedMedia

    raw = encode_image_array(obj)
    # The receiver's inflate limit covers the NPY header and semantic trailer too.
    if isinstance(obj, EditedMedia) or not 4096 <= len(raw) <= _COMPACT_MAX_BYTES:
        return raw
    compressed = zlib.compress(raw, level=1)
    framed = IMAGE_COMPACT_MAGIC + struct.pack("<Q", len(raw)) + compressed
    return framed if len(framed) < len(raw) else raw


def _unwrap_compact_image_bytes(data: bytes | memoryview) -> bytes | memoryview:
    expected_len = compact_image_size(data)
    if expected_len is None:
        return data
    header_len = len(IMAGE_COMPACT_MAGIC) + 8
    decompressor = zlib.decompressobj()
    # flush() would inflate any remaining input without the output bound.
    out = decompressor.decompress(data[header_len:], max_length=expected_len + 1)
    if not decompressor.eof or decompressor.unused_data or len(out) != expected_len:
        raise ValueError("compact media payload length mismatch")
    return out


def compact_image_size(data: bytes | memoryview) -> int | None:
    """Validate the compact envelope without allocating its expanded payload."""
    if len(data) < len(IMAGE_COMPACT_MAGIC):
        return None
    prefix = bytes(data[: len(IMAGE_COMPACT_MAGIC)])
    if prefix != IMAGE_COMPACT_MAGIC:
        return None
    header_len = len(IMAGE_COMPACT_MAGIC) + 8
    if len(data) < header_len:
        raise ValueError("truncated compact media payload header")
    expected_len = struct.unpack("<Q", bytes(data[len(IMAGE_COMPACT_MAGIC) : header_len]))[0]
    if expected_len > _COMPACT_MAX_BYTES:
        raise ValueError("compact media payload exceeds decompression limit")
    return expected_len


class _HeaderCapture:
    def __init__(self) -> None:
        self.header: bytes | None = None

    def write(self, data: bytes) -> int:
        if self.header is not None:
            raise RuntimeError("numpy wrote an unexpected second npy header chunk")
        self.header = bytes(data)
        return len(data)


class _BufferSink:
    def __init__(self, buffer: memoryview) -> None:
        self.buffer = buffer
        self.position = 0

    def write(self, data: bytes) -> int:
        end = self.position + len(data)
        if end > self.buffer.nbytes:
            raise ValueError(f"image-array encoding exceeded its {self.buffer.nbytes}-byte buffer")
        self.buffer[self.position : end] = data
        self.position = end
        return len(data)


def prepare_image_array_encoding(obj: object) -> BufferEncoding:
    """Prepare the exact wire encoding for a direct caller-owned write."""
    from .image_edits import EditedMedia

    if isinstance(obj, EditedMedia):
        encoded = _encode_edited_media(obj)
        size = len(encoded)

        def write_v2(buffer: memoryview) -> int:
            if buffer.nbytes != size:
                raise ValueError(
                    f"media recipe encoding needs a {size}-byte buffer, got {buffer.nbytes}"
                )
            buffer[:] = encoded
            return size

        return BufferEncoding(size=size, write=write_v2)

    np = _numpy()
    array = _as_array(obj)
    if array.dtype.hasobject:
        raise ValueError("Object arrays cannot be saved when allow_pickle=False")
    dtype_class = cast("Any", type(array.dtype))
    if not getattr(dtype_class, "_legacy", True):
        raise ValueError("User-defined dtypes cannot be saved when allow_pickle=False")
    dtype = np.lib.format.drop_metadata(array.dtype)
    header_data = {
        "shape": array.shape,
        "fortran_order": bool(array.flags.f_contiguous and not array.flags.c_contiguous),
        "descr": np.lib.format.dtype_to_descr(dtype),
    }
    capture = _HeaderCapture()
    try:
        np.lib.format.write_array_header_1_0(capture, header_data)
    except ValueError:
        capture = _HeaderCapture()
        try:
            np.lib.format.write_array_header_2_0(capture, header_data)
        except UnicodeEncodeError:
            capture = _HeaderCapture()
            write_header = getattr(np.lib.format, "_write_array_header", None)
            if write_header is None:
                format_impl = importlib.import_module("numpy.lib._format_impl")
                write_header = cast("Any", format_impl)._write_array_header
            write_header(capture, header_data, (3, 0))
    if capture.header is None:  # pragma: no cover - numpy always writes a header first
        raise RuntimeError("numpy did not produce an npy header")
    header = capture.header
    trailer = _media_trailer(obj)
    size = len(header) + int(array.nbytes) + len(trailer)

    def write(buffer: memoryview) -> int:
        if buffer.nbytes != size:
            raise ValueError(
                f"image-array encoding needs a {size}-byte buffer, got {buffer.nbytes}"
            )
        sink = _BufferSink(buffer)
        np.lib.format.write_array(sink, array, allow_pickle=False)
        sink.write(trailer)
        return sink.position

    return BufferEncoding(size=size, write=write)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate media metadata key")
        result[key] = value
    return result


def read_npy_header(data: bytes | memoryview) -> tuple[tuple[int, ...], bool, Any, int]:
    np = _numpy()
    stream = io.BytesIO(data[:10_032])
    version = np.lib.format.read_magic(stream)
    read_header = getattr(np.lib.format, "_read_array_header", None)
    if read_header is None:
        read_header = importlib.import_module("numpy.lib._format_impl")._read_array_header
    shape, fortran, dtype = read_header(stream, version)
    if dtype.hasobject or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("invalid media array header")
    return tuple(shape), bool(fortran), dtype, stream.tell()


_array_header = read_npy_header


def _encoded_parts(
    data: bytes | memoryview,
) -> tuple[tuple[int, ...], bool, Any, int, dict[str, object]]:
    return read_image_array_parts(lambda start, size: data[start : start + size], len(data))


def read_image_array_parts(
    read: Callable[[int, int], bytes | memoryview], size: int
) -> tuple[tuple[int, ...], bool, Any, int, dict[str, object]]:
    """Validate array extents and semantics without materializing pixel storage."""
    shape, fortran, dtype, offset = _array_header(read(0, min(size, 10_032)))
    end = offset + math.prod(shape) * int(dtype.itemsize)
    if end > size:
        raise ValueError("media array dimensions exceed its payload")
    if size - end > _MEDIA_LIMIT + len(_MEDIA_MAGIC) + 4:
        raise ValueError("media metadata exceeds its budget")
    trailer = bytes(read(end, size - end))
    if not trailer:
        return shape, fortran, dtype, offset, {}
    header_size = len(_MEDIA_MAGIC) + 4
    if not trailer.startswith(_MEDIA_MAGIC) or len(trailer) < header_size:
        raise ValueError("invalid media metadata trailer")
    size = struct.unpack("<I", trailer[len(_MEDIA_MAGIC) : header_size])[0]
    if size > _MEDIA_LIMIT or len(trailer) != header_size + size:
        raise ValueError("invalid media metadata size")
    try:
        metadata = json.loads(trailer[header_size:], object_pairs_hook=_unique_pairs)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("invalid media metadata JSON") from exc
    return shape, fortran, dtype, offset, _canonical_semantics(metadata, shape)


def _decode_array(
    data: bytes | memoryview, *, expected_kind: str | None = None, borrow: bool = False
) -> object:
    raw = _unwrap_compact_image_bytes(data)
    if _is_v2_recipe_bytes(raw):
        return _decode_edited_media(raw, expected_kind=expected_kind)
    shape, fortran, dtype, offset, metadata = _encoded_parts(raw)
    np = _numpy()
    if borrow:
        array = np.ndarray(
            shape, dtype=dtype, buffer=raw, offset=offset, order="F" if fortran else "C"
        )
        array.flags.writeable = False
        return _annotate(array, metadata) if metadata else array
    array = np.empty(shape, dtype=dtype, order="F" if fortran else "C")
    # Copy in storage order, excluding the trailer. No array aliases the mapping.
    if array.nbytes:
        with memoryview(raw)[offset : offset + array.nbytes] as pixels:
            memoryview(array.ravel(order="K")).cast("B")[:] = pixels
    return _annotate(array, metadata) if metadata else array


def decode_image_array(data: bytes | memoryview) -> object:
    """Validate header and semantics before allocating the array or recipe."""
    return _decode_array(data)


def borrow_image_array(data: memoryview) -> object:
    """Validate without copying pixels; the caller must own the input lease."""
    return _decode_array(data, borrow=True)


def decode_mask_array(data: bytes | memoryview) -> object:
    """Validate and decode a MASK payload, enforcing mask kind on v2 recipes."""
    return _decode_array(data, expected_kind="mask")


def _edited_media_fingerprint(type_id: str, obj: Any) -> str:
    from .image_edits import ArrayPixelSource, VideoFileSource, VideoRecipeSource

    source = obj.source
    parts: list[bytes | memoryview] = [
        b"dinkster-media-v2",
        type_id.encode("utf-8"),
        obj.kind.encode("utf-8"),
        f"rv={MEDIA_RECIPE_VERSION};iv={MEDIA_INTERPRETER_VERSION}".encode(),
    ]
    if isinstance(source, VideoRecipeSource):
        from .video_codec import video_fingerprint

        parts.extend(
            (
                b"video-recipe",
                str(source.frame_count).encode(),
                video_fingerprint("VIDEO")(source.plain_video()).encode(),
            )
        )
    elif isinstance(source, VideoFileSource):
        parts.append(b"video")
        if isinstance(source.source, bytes):
            parts.append(stable_hash([source.source]).encode("utf-8"))
        else:
            wire = source.asset_wire()
            assert wire is not None
            parts.append(cast(str, wire["digest"]).encode("utf-8"))
        meta_json = json.dumps(
            {
                "probe": _encode_probe_wire(source.probe),
                "channel": source.channel,
                "clip_start_frame": source.clip_start_frame,
                "clip_frame_count": source.clip_frame_count,
                "source_indices": list(source.source_indices)
                if source.source_indices is not None
                else None,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        parts.append(meta_json)
    else:
        assert isinstance(source, ArrayPixelSource)
        parts.append(b"array")
        if source.shards:
            parts.append(_encode_edited_media(obj))
        elif source.asset is not None:
            wire = source.asset_wire()
            assert wire is not None
            parts.append(cast(str, wire["digest"]).encode("utf-8"))
            parts.append(
                json.dumps(
                    {
                        "shape": list(source.shape),
                        "storage_dtype": source.storage_dtype,
                        "dtype": source.dtype,
                        "data_offset": source.data_offset,
                        "fortran_order": source.fortran_order,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
        elif source.inline_npy is not None:
            parts.append(b"inline")
            parts.append(stable_hash([source.inline_npy]).encode("utf-8"))
            parts.append(
                json.dumps(
                    {
                        "shape": list(source.shape),
                        "storage_dtype": source.storage_dtype,
                        "dtype": source.dtype,
                        "data_offset": source.data_offset,
                        "fortran_order": source.fortran_order,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
        else:
            # Small in-memory arrays hash the exact inline .npy representation so
            # fingerprints are identical before and after wire round-trip.
            np = _numpy()
            from .image_edits import storage_numpy_dtype

            assert source.raw_bytes is not None
            arr = np.frombuffer(
                source.raw_bytes, dtype=storage_numpy_dtype(source.storage_dtype)
            ).reshape(source.shape)
            if source.nbytes <= MEDIA_INLINE_LIMIT:
                buf = io.BytesIO()
                np.save(buf, arr, allow_pickle=False)
                npy_bytes = buf.getvalue()
                if len(npy_bytes) <= MEDIA_INLINE_LIMIT:
                    _, _, _, offset = _array_header(npy_bytes)
                    parts.append(b"inline")
                    parts.append(stable_hash([npy_bytes]).encode("utf-8"))
                    parts.append(
                        json.dumps(
                            {
                                "shape": list(source.shape),
                                "storage_dtype": source.storage_dtype,
                                "dtype": source.dtype,
                                "data_offset": offset,
                                "fortran_order": source.fortran_order,
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    )
                else:
                    parts.append(b"mem")
                    parts.append(str(arr.dtype).encode("utf-8"))
                    parts.append(repr(arr.shape).encode("utf-8"))
                    parts.append(memoryview(arr).cast("B"))
            else:
                parts.append(b"mem")
                parts.append(str(arr.dtype).encode("utf-8"))
                parts.append(repr(arr.shape).encode("utf-8"))
                parts.append(memoryview(arr).cast("B"))

    recipe_json = json.dumps(
        {
            "semantics": obj.plain_semantics(),
            "edits": obj.plain_edits(),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    parts.append(recipe_json)
    return stable_hash(parts)


def image_array_fingerprint(type_id: str) -> Callable[[object], str]:
    """A FingerprintFn hashing dtype, shape and raw data (or v2 recipe) under ``type_id``.

    Faster than the default (no npy header round trip per wrap) and
    identical whichever runtime form (torch or numpy) the process holds."""

    def fingerprint(obj: object) -> str:
        from .image_edits import EditedMedia

        if isinstance(obj, EditedMedia):
            return _edited_media_fingerprint(type_id, obj)
        np = _numpy()
        array = np.ascontiguousarray(_as_array(obj))
        semantics = _semantic_bytes(obj)
        if not semantics:
            return _array_fingerprint(type_id, array)
        return stable_hash([_array_fingerprint(type_id, array).encode(), semantics])

    return fingerprint


def _array_fingerprint(type_id: str, array: Any) -> str:
    from blake3 import blake3

    pixels = memoryview(array).cast("B") if array.size else b""
    return stable_hash(
        [
            b"pixels:blake3",
            type_id.encode("utf-8"),
            str(array.dtype).encode("utf-8"),
            repr(array.shape).encode("utf-8"),
            blake3(pixels).digest(),
        ]
    )


def image_array_meta(obj: object) -> Mapping[str, object]:
    """Interrogable envelope meta: shape and dtype, so clients can show
    dimensions (and batch size) without touching the payload."""
    return _resident_array_meta(obj, mask=False)


def _edited_media_meta(obj: Any, *, mask: bool) -> dict[str, object]:
    if (obj.kind == "mask") != mask:
        raise ValueError(
            f"media kind '{obj.kind}' does not match expected {'mask' if mask else 'image'}"
        )
    sem = obj.plain_semantics()
    base = _array_meta(obj.shape, "float32", sem, mask=mask)
    if mask:
        base["interpretation"] = obj.mask_interpretation or "soft"
    base["storage_dtype"] = obj.storage_dtype
    base["value_range"] = [0.0, 1.0]
    base["codec_version"] = 2
    base["source_kind"] = obj.source_kind
    base["edit_count"] = len(obj.edits)
    base["asset_refs"] = obj.asset_refs
    base[COST_META_KEY] = {"ram": obj.recipe_ram_bytes() + obj.source.resident_ram_bytes()}
    return base


def _resident_array_meta(obj: object, *, mask: bool) -> dict[str, object]:
    from .image_edits import EditedMedia

    if isinstance(obj, EditedMedia):
        return _edited_media_meta(obj, mask=mask)
    array = cast("Any", obj) if hasattr(obj, "dtype") and hasattr(obj, "shape") else _as_array(obj)
    storage = array_storage_meta(array)
    dtype = (
        "float32" if storage["storage_dtype"] == "bf16" else str(array.dtype).removeprefix("torch.")
    )
    return {
        **_array_meta(tuple(int(n) for n in array.shape), dtype, media_semantics(obj), mask=mask),
        **storage,
    }


def _array_meta(
    shape: tuple[int | None, ...], dtype: str, semantics: Mapping[str, object], *, mask: bool
) -> dict[str, object]:
    precision = (
        {"preserve_precision": semantics["preserve_precision"]}
        if "preserve_precision" in semantics
        else {}
    )
    if mask:
        result: dict[str, object] = {
            **precision,
            "shape": shape,
            "dtype": dtype,
            "polarity": semantics.get("polarity", "coverage"),
            "semantic": semantics.get("semantic", "selection"),
        }
        if semantics.get("interpretation") == "categorical":
            result["interpretation"] = "categorical"
        return result
    channels = shape[-1] if len(shape) in (3, 4) else 1
    return {
        **precision,
        "shape": shape,
        "dtype": dtype,
        "channels": {
            "layout": {1: "gray", 2: "gray_alpha", 3: "rgb", 4: "rgba"}.get(
                cast(int, channels), "planes"
            ),
            "alpha": semantics.get("alpha", "straight") if channels in (2, 4) else "none",
        },
        "color": semantics.get("color", dict(_DEFAULT_COLOR)),
    }


def mask_array_meta(obj: object) -> Mapping[str, object]:
    return _resident_array_meta(obj, mask=True)


def image_encoded_meta(data: bytes | memoryview, *, mask: bool = False) -> dict[str, object]:
    data = _unwrap_compact_image_bytes(data)
    if _is_v2_recipe_bytes(data):
        edited = _decode_edited_media(data, expected_kind="mask" if mask else "image")
        meta = _edited_media_meta(edited, mask=mask)
        meta[COST_META_KEY] = {"ram": len(data)}
        return meta
    shape, _, dtype, _, semantics = _encoded_parts(data)
    return image_array_encoded_meta(shape, dtype, semantics, mask=mask)


def read_image_recipe(data: MediaExtent) -> tuple[object, dict[str, object]]:
    """Use the portable recipe validator on caller-owned bounded read extents."""
    edited = _decode_edited_media(data, expected_kind="image")
    metadata = _edited_media_meta(edited, mask=False)
    metadata[COST_META_KEY] = {"ram": len(data)}
    return edited, metadata


def image_array_encoded_meta(
    shape: tuple[int, ...], dtype: Any, semantics: Mapping[str, object], *, mask: bool = False
) -> dict[str, object]:
    """Describe validated storage identically for contiguous and bounded readers."""
    kind = storage_dtype(_numpy().empty(0, dtype=dtype))
    return {
        **_array_meta(shape, "float32" if kind == "bf16" else str(dtype), semantics, mask=mask),
        "storage_dtype": kind,
    }


def validate_image_encoded(
    data: bytes | memoryview,
    meta: Mapping[str, object],
    *,
    expected_kind: str | None = None,
) -> None:
    data = _unwrap_compact_image_bytes(data)
    is_mask = "polarity" in meta or "semantic" in meta or "interpretation" in meta
    if _is_v2_recipe_bytes(data):
        _, magic_kind = _v2_magic_and_kind(data)
        if expected_kind is not None and magic_kind != expected_kind:
            raise ValueError(f"expected encoded {expected_kind} recipe, got {magic_kind}")
        if meta:
            expected_mask = is_mask
            if (magic_kind == "mask") != expected_mask:
                if "channels" in meta or "color" in meta or is_mask:
                    raise ValueError("media metadata kind does not match encoded recipe kind")
            expected = image_encoded_meta(data, mask=magic_kind == "mask")
        else:
            expected = image_encoded_meta(data, mask=magic_kind == "mask")
        if meta.get("asset_refs", []) != expected.get("asset_refs", []):
            raise ValueError("media asset_refs metadata does not match recipe")
        for key, value in expected.items():
            if key in (COST_META_KEY, "asset_refs"):
                continue
            if key in meta and json.dumps(meta[key], sort_keys=True) != json.dumps(
                value, sort_keys=True
            ):
                raise ValueError(f"media {key} metadata does not match its payload")
        return
    expected = image_encoded_meta(
        data, mask=(expected_kind == "mask") if expected_kind else is_mask
    )
    if meta.get("asset_refs", []) != []:
        raise ValueError("inline media asset_refs must be empty")
    for key, value in expected.items():
        if key in meta and json.dumps(meta[key], sort_keys=True) != json.dumps(
            value, sort_keys=True
        ):
            raise ValueError(f"media {key} metadata does not match its payload")


IMAGE_FILE_DECODER_ID = "dinkster.image-file@3"
"""Stable identity of :func:`decode_image_file` for coerced-input cache
fingerprints (typed assets: identity = asset digest + provider identity).
Bump the ``@N`` suffix whenever the decode SEMANTICS change - same file
bytes producing a different array is a new provider identity."""

IMAGE_BATCH_MERGER_ID = "dinkster.image-batch-merge@2"
"""Stable identity of :func:`merge_image_batches`, same contract as the
decoder id: it joins merged-input cache fingerprints, so it only changes
when the merge semantics do."""


def _pillow() -> Any:
    try:
        import PIL.Image
        import PIL.ImageCms
        import PIL.ImageOps
    except ImportError as exc:
        raise RuntimeError(
            "decoding image files needs Pillow in this interpreter "
            "(the dinkster umbrella package declares it; dinkster-values itself "
            "stays dependency-free)"
        ) from exc
    assert PIL.Image and PIL.ImageCms and PIL.ImageOps  # submodules imported for the caller
    return PIL


def decode_image_file(asset: object) -> object:
    """One image-file asset -> a float32 RGB or RGBA batch in [0, 1].

    The ``asset<comfy.IMAGE>`` decode provider. ``asset`` is the base asset
    runtime object, duck-typed to its ``open()`` protocol so this module
    never imports dinkster-assets (which depends on this package).

    EXIF orientation is applied and colors are normalized to sRGB using a
    valid embedded ICC profile. Images without a usable profile are treated
    as sRGB. Source alpha is preserved as straight RGBA, including palette
    transparency; RGB sources never acquire a redundant alpha channel."""
    opener = getattr(asset, "open", None)
    if opener is None:
        raise TypeError(
            f"decode_image_file expects an asset with open(), got {type(asset).__name__}"
        )
    np = _numpy()
    pil = _pillow()
    from .image_limits import check_gif_decode_budget, check_image_decode_budget

    with opener() as handle:
        try:
            check_gif_decode_budget(handle)
            with pil.Image.open(handle) as image:
                check_image_decode_budget(*image.size)
                icc_profile = image.info.get("icc_profile")
                image = pil.ImageOps.exif_transpose(image)
                if image.mode.startswith("I;16"):
                    plane = np.asarray(image, dtype=np.uint16)
                    return np.repeat(plane[None, :, :, None], 3, axis=-1)
                alpha = (
                    image.convert("RGBA").getchannel("A")
                    if "A" in image.getbands() or "transparency" in image.info
                    else None
                )
                rgb = image.convert("RGB")
                if icc_profile:
                    try:
                        source = (
                            image
                            if image.mode in {"RGB", "RGBA", "RGBX", "CMYK", "LAB"}
                            else image.convert("RGB")
                        )
                        transformed = pil.ImageCms.profileToProfile(
                            source,
                            pil.ImageCms.ImageCmsProfile(io.BytesIO(icc_profile)),
                            pil.ImageCms.createProfile("sRGB"),
                            renderingIntent=pil.ImageCms.Intent.PERCEPTUAL,
                            outputMode="RGB",
                        )
                        if transformed is not None:
                            rgb = transformed
                    except (ImportError, pil.ImageCms.PyCMSError, OSError, TypeError, ValueError):
                        pass
                if alpha is not None:
                    rgb.putalpha(alpha)
        except Exception as exc:
            name = getattr(asset, "name", "") or "asset"
            raise ValueError(f"cannot decode '{name}' as an image: {exc}") from exc
    array = np.asarray(rgb, dtype=np.uint8)
    return array[None, :, :, :]


def _resize_bilinear_center(array: Any, height: int, width: int) -> Any:
    """[B, H, W, C] -> [B, height, width, C]: center-crop to the target
    aspect ratio, then bilinear-resample - numpy port of ComfyUI's
    ``common_upscale(..., "bilinear", "center")`` (torch interpolate with
    align_corners=False, edge-replicated samples)."""
    np = _numpy()
    old_height, old_width = int(array.shape[1]), int(array.shape[2])
    old_aspect = old_width / old_height
    new_aspect = width / height
    x = y = 0
    if old_aspect > new_aspect:
        x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
    elif old_aspect < new_aspect:
        y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
    cropped = array[:, y : old_height - y, x : old_width - x, :]
    in_height, in_width = int(cropped.shape[1]), int(cropped.shape[2])
    if (in_height, in_width) == (height, width):
        return cropped
    ys = (np.arange(height, dtype=np.float64) + 0.5) * (in_height / height) - 0.5
    xs = (np.arange(width, dtype=np.float64) + 0.5) * (in_width / width) - 0.5
    y0 = np.floor(ys)
    x0 = np.floor(xs)
    wy = (ys - y0).astype(np.float32)
    wx = (xs - x0).astype(np.float32)
    y0i = np.clip(y0, 0, in_height - 1).astype(np.int64)  # pyright: ignore[reportUnknownMemberType]
    y1i = np.clip(y0 + 1, 0, in_height - 1).astype(np.int64)  # pyright: ignore[reportUnknownMemberType]
    x0i = np.clip(x0, 0, in_width - 1).astype(np.int64)  # pyright: ignore[reportUnknownMemberType]
    x1i = np.clip(x0 + 1, 0, in_width - 1).astype(np.int64)  # pyright: ignore[reportUnknownMemberType]
    wy = wy[None, :, None, None]
    wx = wx[None, None, :, None]
    top = cropped[:, y0i][:, :, x0i] * (1 - wx) + cropped[:, y0i][:, :, x1i] * wx
    bottom = cropped[:, y1i][:, :, x0i] * (1 - wx) + cropped[:, y1i][:, :, x1i] * wx
    return top * (1 - wy) + bottom * wy


def merge_image_batches(batches: Sequence[object]) -> object:
    """Merge decoded image batches into ONE batched array (concat on B).

    The ``comfy.IMAGE`` batch-merge provider lets a multi-select asset
    widget feed a scalar image input as one batch. Shape policy is the
    parity floor, ComfyUI's ImageBatch: later images pad their channel
    count up to the widest seen (constant 1.0, ImageBatch's alpha fill)
    and resize to the FIRST image's height/width (bilinear, center crop).
    Order is selection order; merging zero batches is an error, one batch
    passes through."""
    if not batches:
        raise ValueError("cannot merge zero image batches")
    np = _numpy()
    arrays: list[Any] = []
    semantics = [media_semantics(item) for item in batches]
    colors = [cast("Mapping[str, object]", meta.get("color", _DEFAULT_COLOR)) for meta in semantics]
    color = dict(colors[0])
    for other in colors[1:]:
        if any(other[key] != color[key] for key in ("primaries", "transfer", "range")):
            raise ValueError("cannot merge image batches with different color semantics")
        for key in ("matrix", "bit_depth"):
            if color.get(key) != other.get(key):
                color.pop(key, None)
    premultiplied = all(meta.get("alpha") == "premultiplied" for meta in semantics)
    for item, meta in zip(batches, semantics, strict=True):
        array = np.asarray(image_input(_as_array(item)))
        if array.ndim == 3:
            array = array[None, :, :, :]
        if array.ndim != 4:
            raise ValueError(f"cannot merge image batch of shape {tuple(array.shape)}")
        if not premultiplied and meta.get("alpha") == "premultiplied":
            array = array.copy()
            alpha = array[..., -1:]
            array[..., :-1] = np.divide(
                array[..., :-1], alpha, out=np.zeros_like(array[..., :-1]), where=alpha != 0
            )
        arrays.append(array)
    if len(arrays) == 1:
        return copy_media_semantics(batches[0], arrays[0])
    channels = max(int(a.shape[3]) for a in arrays)
    height, width = int(arrays[0].shape[1]), int(arrays[0].shape[2])
    merged: list[Any] = []
    for array in arrays:
        if int(array.shape[3]) < channels:
            pad = np.ones((*array.shape[:3], channels - int(array.shape[3])), dtype=np.float32)
            array = np.concatenate((array, pad), axis=3)  # pyright: ignore[reportUnknownMemberType]
        if (int(array.shape[1]), int(array.shape[2])) != (height, width):
            array = _resize_bilinear_center(array, height, width)
        merged.append(array.astype(np.float32))
    result = np.concatenate(merged, axis=0)
    return annotate_image(
        result,
        alpha="premultiplied" if premultiplied else None,
        color=color,
        preserve_precision=True
        if any(meta.get("preserve_precision") is True for meta in semantics)
        else None,
    )


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def encode_canonical_png(pixels: bytes, *, width: int, height: int, color_type: int) -> bytes:
    """Encode packed 8-bit pixels in the canonical dependency-free PNG container."""
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if width < 1 or height < 1 or channels is None:
        raise ValueError("invalid canonical PNG dimensions or color type")
    row_size = width * channels
    if len(pixels) != row_size * height:
        raise ValueError("canonical PNG pixel payload has the wrong size")
    scanline_size = (row_size + 1) * height
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    output = io.BytesIO()
    output.write(b"\x89PNG\r\n\x1a\n")
    output.write(_png_chunk(b"IHDR", header))
    blocks = (scanline_size + 65_534) // 65_535
    output.write(struct.pack(">I", 2 + scanline_size + 5 * blocks + 4))
    output.write(b"IDAT")
    checksum = zlib.crc32(b"IDAT")

    def write(data: bytes | bytearray | memoryview) -> None:
        nonlocal checksum
        output.write(data)
        checksum = zlib.crc32(data, checksum)

    # Insert filter bytes within each bounded stored block, preserving canonical
    # boundaries without complete scanline, zlib and PNG-chunk intermediates.
    write(b"\x78\x01")
    view = memoryview(pixels)
    adler = 1
    for offset in range(0, scanline_size, 65_535):
        end = min(offset + 65_535, scanline_size)
        position = offset
        block = bytearray()
        while position < end:
            row, column = divmod(position, row_size + 1)
            if column == 0:
                block.append(0)
                position += 1
            else:
                count = min(end - position, row_size + 1 - column)
                start = row * row_size + column - 1
                block.extend(view[start : start + count])
                position += count
        length = end - offset
        write(struct.pack("<BHH", int(end == scanline_size), length, length ^ 0xFFFF))
        write(block)
        adler = zlib.adler32(block, adler)
    write(struct.pack(">I", adler))
    output.write(struct.pack(">I", checksum))
    output.write(_png_chunk(b"IEND", b""))
    return output.getvalue()


def normalize_image_png_request(
    parameters: Mapping[str, str], meta: Mapping[str, object]
) -> Mapping[str, str]:
    shape = meta.get("shape")
    if not isinstance(shape, (tuple, list)):
        raise InvalidRenditionRequest("image shape is unavailable for batch selection")
    shape = cast("Sequence[object]", shape)
    if len(shape) not in (2, 3, 4):
        raise InvalidRenditionRequest("image shape is unavailable for batch selection")
    batch = shape[0] if len(shape) == 4 else 1
    if type(batch) is not int or batch < 1:
        raise InvalidRenditionRequest("image batch must be nonempty")
    raw = parameters.get("batch", "0")
    if len(raw) > 20 or not raw.isascii() or not raw.isdecimal():
        raise InvalidRenditionRequest("batch must be an unsigned decimal integer")
    selected = int(raw)
    if selected >= batch:
        raise InvalidRenditionRequest(f"batch {selected} is out of range for batch size {batch}")
    return {"batch": str(selected)}


def render_image_png(obj: object, parameters: Mapping[str, str] | None = None) -> bytes:
    """Encode an image array ([0,1] floats; HxW, HxWxC or BxHxWxC with C in
    {1, 2, 3, 4}) as PNG bytes. Batched input defaults to its first element.

    Hand-rolled (zlib + struct) so the rendition costs no dependency
    beyond numpy: the browser-renderable form of an image is core
    contract (DESIGN 3.5), not an optional nicety."""
    from .image_edits import EditedMedia

    np = _numpy()
    if isinstance(obj, EditedMedia):
        if obj.batch_size is None or obj.batch_size < 1:
            raise ValueError("cannot render an empty image batch as PNG")
        index = int(parameters.get("batch", "0")) if parameters else 0
        window_bytes = max(MEDIA_DEFAULT_WINDOW_BYTES, obj.max_stage_frame_bytes)
        with obj.open_window(max_window_bytes=window_bytes) as reader:
            frame_batch = reader.read(index, 1, normalize=True)
        array = frame_batch[0]
    else:
        array = _as_array(obj)
        if array.ndim == 4:
            if array.shape[0] < 1:
                raise ValueError("cannot render an empty image batch as PNG")
            array = array[int(parameters.get("batch", "0")) if parameters else 0]
        array = np.asarray(image_input(array))
    if media_semantics(obj).get("alpha") == "premultiplied":
        array = array.copy()
        alpha = array[..., -1:]
        array[..., :-1] = np.divide(
            array[..., :-1], alpha, out=np.zeros_like(array[..., :-1]), where=alpha != 0
        )
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim == 2:
        color_type = 0  # grayscale
    elif array.ndim == 3 and array.shape[2] == 2:
        color_type = 4  # grayscale with alpha
    elif array.ndim == 3 and array.shape[2] == 3:
        color_type = 2  # RGB
    elif array.ndim == 3 and array.shape[2] == 4:
        color_type = 6  # RGBA
    else:
        raise ValueError(f"cannot render shape {array.shape} as PNG")
    height, width = array.shape[0], array.shape[1]
    if height < 1 or width < 1:
        raise ValueError(f"cannot render shape {array.shape} as PNG")
    pixels = np.empty(array.shape, dtype=np.uint8)
    rows = max(1, 256 * 1024 // array[0].nbytes)
    for start in range(0, height, rows):
        check_media_work()
        scaled = np.clip(array[start : start + rows], 0.0, 1.0)
        np.multiply(scaled, 255.0, out=scaled)
        np.rint(scaled, out=scaled)
        pixels[start : start + rows] = scaled
    return encode_canonical_png(pixels.tobytes(), width=width, height=height, color_type=color_type)


def normalize_mask_png_request(
    parameters: Mapping[str, str], meta: Mapping[str, object]
) -> Mapping[str, str]:
    shape = meta.get("shape")
    if not isinstance(shape, (tuple, list)):
        raise InvalidRenditionRequest("mask shape is unavailable for batch selection")
    shape = cast("Sequence[object]", shape)
    if len(shape) not in (2, 3):
        raise InvalidRenditionRequest("mask shape is unavailable for batch selection")
    batch = shape[0] if len(shape) == 3 else 1
    if type(batch) is not int or batch < 1:
        raise InvalidRenditionRequest("mask batch must be nonempty")
    raw = parameters.get("batch", "0")
    if len(raw) > 20 or not raw.isascii() or not raw.isdecimal():
        raise InvalidRenditionRequest("batch must be an unsigned decimal integer")
    selected = int(raw)
    if selected >= batch:
        raise InvalidRenditionRequest(f"batch {selected} is out of range for batch size {batch}")
    return {"batch": str(selected)}


def render_mask_png(obj: object, parameters: Mapping[str, str] | None = None) -> bytes:
    """Encode a mask array (HxW or BxHxW) as a grayscale PNG."""
    from .image_edits import EditedMedia

    if isinstance(obj, EditedMedia):
        if obj.batch_size is None or obj.batch_size < 1:
            raise ValueError("cannot render an empty mask batch as PNG")
        index = int(parameters.get("batch", "0")) if parameters else 0
        window_bytes = max(MEDIA_DEFAULT_WINDOW_BYTES, obj.max_stage_frame_bytes)
        with obj.open_window(max_window_bytes=window_bytes) as reader:
            frame_batch = reader.read(index, 1, normalize=True)
        return render_image_png(frame_batch[0])
    array = _as_array(image_input(obj))
    if array.ndim == 3:
        if array.shape[0] < 1:
            raise ValueError("cannot render an empty mask batch as PNG")
        index = int(parameters.get("batch", "0")) if parameters else 0
        array = array[index]
    if array.ndim != 2:
        raise ValueError(f"cannot render mask shape {array.shape} as PNG")
    return render_image_png(array)
