"""Deterministic structural codec for ordinary and multi-stream latents."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import math
import re
import struct
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from .model import stable_hash
from .registry import BufferEncoding
from .resources import COST_META_KEY

LATENT_CODEC_MAGIC = b"DINKSTER-LATENT\x00"
LATENT_CODEC_VERSION = 1
LATENT_CODEC_BINARY_VERSION = 2
_DTYPE_SIZES = {
    "bool": 1,
    "uint8": 1,
    "uint16": 2,
    "uint32": 4,
    "int8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
}


@dataclass(frozen=True)
class EncodedLatentTensor:
    dtype: str
    shape: tuple[int, ...]
    data: bytes


@dataclass(frozen=True)
class EncodedMultiStreamLatent:
    streams: tuple[tuple[str, object], ...]

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(role for role, _ in self.streams)


@dataclass(frozen=True)
class EncodedSparseSupport:
    coordinates: object
    batch_counts: tuple[int, ...]
    resolution: int
    origin: tuple[float, float, float]
    voxel_size: tuple[float, float, float]
    support_id: str


@dataclass(frozen=True)
class EncodedSparseLatent:
    support: object
    features: object


TensorDecoder = Callable[[EncodedLatentTensor], object]
MultiStreamFactory = Callable[[Sequence[tuple[str, object]]], object]
SparseSupportFactory = Callable[[EncodedSparseSupport], object]
SparseLatentFactory = Callable[[EncodedSparseLatent], object]

_SPARSE_SUPPORT_ID = re.compile(r"sha256:[0-9a-f]{64}")
_SPARSE_DIGEST_DOMAIN = b"dinkster.sparse-support.v1\0"
_INTEGER_FORMATS = {
    "uint8": "B",
    "int8": "b",
    "int16": "h",
    "int32": "i",
    "int64": "q",
}


@dataclass(frozen=True)
class _TensorView:
    dtype: str
    shape: tuple[int, ...]
    data: memoryview


def _tensor_view(value: object) -> EncodedLatentTensor | _TensorView | None:
    if isinstance(value, (EncodedLatentTensor, _TensorView)):
        return value
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        return None
    if hasattr(value, "detach"):
        tensor = cast("Any", value).detach().cpu().contiguous()
        dtype = str(tensor.dtype).removeprefix("torch.")
        # A writable pointer would split Torch copy-on-write storage. Keep any
        # contiguous temporary alive through the view's exporter, not just its address.
        pointer = getattr(tensor, "const_data_ptr", tensor.data_ptr)
        buffer = (ctypes.c_ubyte * (tensor.numel() * tensor.element_size())).from_address(pointer())
        buffer._owner = tensor
        data = memoryview(buffer).cast("B").toreadonly()
        return _TensorView(dtype, tuple(int(n) for n in tensor.shape), data)
    try:
        numpy = __import__("numpy")
        array = numpy.ascontiguousarray(value)
    except (ImportError, TypeError, ValueError):
        return None
    data = memoryview(array.reshape(-1)).cast("B")
    return _TensorView(str(array.dtype), tuple(int(n) for n in array.shape), data)


def tensor_record(value: object) -> EncodedLatentTensor | None:
    tensor = _tensor_view(value)
    if isinstance(tensor, _TensorView):
        return EncodedLatentTensor(tensor.dtype, tensor.shape, bytes(tensor.data))
    return tensor


def _multi_stream_pairs(value: object) -> tuple[tuple[str, object], ...] | None:
    if isinstance(value, EncodedMultiStreamLatent):
        return value.streams
    if type(value).__name__ != "MultiStreamLatent" or not hasattr(value, "streams"):
        return None
    streams = cast("Any", value).streams
    return tuple((stream.role, stream.payload) for stream in streams)


def _is_sparse_value(value: object, name: str) -> bool:
    value_type = type(value)
    return value_type.__module__ == "dinkster_inference_wire.sparse" and value_type.__name__ == name


def _validate_encoded_sparse_support(value: EncodedSparseSupport) -> None:
    if (
        type(value.batch_counts) is not tuple
        or not value.batch_counts
        or any(type(count) is not int or count < 1 for count in value.batch_counts)
        or type(value.resolution) is not int
        or value.resolution < 1
        or type(value.origin) is not tuple
        or len(value.origin) != 3
        or any(type(item) is not float or not math.isfinite(item) for item in value.origin)
        or type(value.voxel_size) is not tuple
        or len(value.voxel_size) != 3
        or any(
            type(item) is not float or not math.isfinite(item) or item <= 0.0
            for item in value.voxel_size
        )
        or type(value.support_id) is not str
        or _SPARSE_SUPPORT_ID.fullmatch(value.support_id) is None
    ):
        raise ValueError("latent frame contains invalid sparse support metadata")
    coordinates = value.coordinates
    if not isinstance(coordinates, (EncodedLatentTensor, _TensorView)):
        return
    if coordinates.dtype not in _INTEGER_FORMATS or coordinates.shape != (
        sum(value.batch_counts),
        4,
    ):
        raise ValueError("sparse support coordinates must be an integer (points, 4) tensor")
    row_format = struct.Struct("=4" + _INTEGER_FORMATS[coordinates.dtype])
    if len(coordinates.data) != row_format.size * coordinates.shape[0]:
        raise ValueError("invalid sparse support coordinate length")
    digest = hashlib.sha256()
    digest.update(_SPARSE_DIGEST_DOMAIN)
    digest.update(struct.pack("<Q", coordinates.shape[0]))
    offset = 0
    for batch, count in enumerate(value.batch_counts):
        for index in range(offset, offset + count):
            row = row_format.unpack_from(coordinates.data, index * row_format.size)
            digest.update(struct.pack("<4q", *row))
            if row[0] != batch:
                raise ValueError("sparse coordinate rows must be contiguous and match batch counts")
            if any(item < 0 or item >= value.resolution for item in row[1:]):
                raise ValueError(
                    "sparse spatial coordinates must be inside the declared resolution"
                )
        offset += count
    if value.support_id != "sha256:" + digest.hexdigest():
        raise ValueError("sparse support coordinate digest does not match its authenticated id")


def _validate_encoded_sparse_latent(value: EncodedSparseLatent) -> None:
    if not isinstance(value.support, EncodedSparseSupport):
        return
    features = value.features
    if not isinstance(features, (EncodedLatentTensor, _TensorView)):
        return
    if (
        features.dtype not in {"float16", "bfloat16", "float32", "float64"}
        or len(features.shape) != 2
        or features.shape[0] != sum(value.support.batch_counts)
        or features.shape[1] < 1
    ):
        raise ValueError("sparse latent features must be floating (points, channels) tensor")


def _sparse_support_record(value: object) -> EncodedSparseSupport | None:
    if isinstance(value, EncodedSparseSupport):
        return value
    if not _is_sparse_value(value, "SparseSupport"):
        return None
    support = cast("Any", value)
    record = EncodedSparseSupport(
        support.coordinates,
        tuple(support.batch_counts),
        support.resolution,
        tuple(support.origin),
        tuple(support.voxel_size),
        support.support_id,
    )
    return record


def _sparse_latent_record(value: object) -> EncodedSparseLatent | None:
    if isinstance(value, EncodedSparseLatent):
        return value
    if not _is_sparse_value(value, "SparseLatent"):
        return None
    latent = cast("Any", value)
    return EncodedSparseLatent(latent.support, latent.features)


def _encode_tree(value: object, blobs: list[bytes | memoryview]) -> object:
    sparse_latent = _sparse_latent_record(value)
    if sparse_latent is not None:
        return {
            "$": "sparse-latent",
            "features": _encode_tree(sparse_latent.features, blobs),
            "support": _encode_tree(sparse_latent.support, blobs),
        }
    sparse_support = _sparse_support_record(value)
    if sparse_support is not None:
        coordinates = _tensor_view(sparse_support.coordinates)
        if coordinates is None:
            raise TypeError("sparse support coordinates must be tensor-like")
        authenticated = EncodedSparseSupport(
            coordinates,
            sparse_support.batch_counts,
            sparse_support.resolution,
            sparse_support.origin,
            sparse_support.voxel_size,
            sparse_support.support_id,
        )
        _validate_encoded_sparse_support(authenticated)
        return {
            "$": "sparse-support",
            "batch_counts": _encode_tree(authenticated.batch_counts, blobs),
            "coordinates": _encode_tree(authenticated.coordinates, blobs),
            "origin": _encode_tree(authenticated.origin, blobs),
            "resolution": authenticated.resolution,
            "support_id": authenticated.support_id,
            "voxel_size": _encode_tree(authenticated.voxel_size, blobs),
        }
    tensor = _tensor_view(value)
    if tensor is not None:
        blob_index = len(blobs)
        blobs.append(tensor.data)
        return {
            "$": "tensor",
            "blob": blob_index,
            "byte_length": len(tensor.data),
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
        }
    pairs = _multi_stream_pairs(value)
    if pairs is not None:
        roles = tuple(role for role, _ in pairs)
        if not roles or len(set(roles)) != len(roles) or any(not role for role in roles):
            raise ValueError("multi-stream latent roles must be unique nonempty strings")
        return {
            "$": "multi",
            "streams": [[role, _encode_tree(payload, blobs)] for role, payload in pairs],
        }
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, tuple):
        return {
            "$": "tuple",
            "items": [_encode_tree(item, blobs) for item in cast("tuple[object, ...]", value)],
        }
    if isinstance(value, list):
        return [_encode_tree(item, blobs) for item in cast("list[object]", value)]
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        if any(type(key) is not str for key in mapping):
            raise TypeError("latent mapping keys must be strings")
        return {
            "$": "map",
            "items": {
                key: _encode_tree(mapping[key], blobs)
                for key in sorted(cast("Sequence[str]", tuple(mapping)))
            },
        }
    raise TypeError(f"unsupported latent metadata value: {type(value).__name__}")


def _prepare_latent_parts(value: object) -> tuple[bytes, list[bytes | memoryview]]:
    blobs: list[bytes | memoryview] = []
    header = json.dumps(
        _encode_tree(value, blobs),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    prefix = (
        LATENT_CODEC_MAGIC + bytes((LATENT_CODEC_BINARY_VERSION,)) + struct.pack(">I", len(header))
    )
    return prefix + header, blobs


def prepare_latent_encoding(value: object) -> BufferEncoding:
    head, views = _prepare_latent_parts(value)
    # The deferred writer can outlive the caller's stable read of live tensors.
    blobs = [bytes(view) for view in views]
    total = len(head) + sum(len(blob) for blob in blobs)

    def write(target: memoryview) -> int:
        offset = len(head)
        target[:offset] = head
        for blob in blobs:
            end = offset + len(blob)
            target[offset:end] = blob
            offset = end
        return offset

    return BufferEncoding(size=total, write=write)


def encode_latent(value: object) -> bytes:
    return encode_latent_for_cas(value, {})[0]


def encode_latent_for_cas(value: object, retained: Mapping[str, bytes]) -> tuple[bytes, str | None]:
    head, blobs = _prepare_latent_parts(value)
    if not blobs:
        return head, None
    if retained:
        # Match stable_hash([body]) without joining mutable tensor views. Only
        # the verified immutable snapshot can escape this synchronous read.
        digest = hashlib.blake2b(digest_size=20)
        digest.update((len(head) + sum(map(len, blobs))).to_bytes(8, "big"))
        digest.update(head)
        for blob in blobs:
            digest.update(blob)
        key = digest.hexdigest()
        if (body := retained.get(key)) is not None:
            return body, key
    return b"".join((head, *blobs)), None


@dataclass
class _BinaryStream:
    view: memoryview
    offset: int
    validation: ExitStack | None
    index: int = 0


def _decode_tree(
    value: object,
    tensor_decoder: TensorDecoder | None,
    multi_stream_factory: MultiStreamFactory | None,
    sparse_support_factory: SparseSupportFactory | None,
    sparse_latent_factory: SparseLatentFactory | None,
    binary_stream: _BinaryStream | None = None,
) -> object:
    def decode(item: object) -> object:
        return _decode_tree(
            item,
            tensor_decoder,
            multi_stream_factory,
            sparse_support_factory,
            sparse_latent_factory,
            binary_stream,
        )

    if isinstance(value, list):
        return [decode(item) for item in cast("list[object]", value)]
    if not isinstance(value, Mapping):
        if value is None or type(value) in (bool, int, float, str):
            return value
        raise ValueError("latent frame contains an unsupported primitive")
    mapping = cast("Mapping[str, object]", value)
    tag = mapping.get("$")
    if tag == "tensor":
        dtype = mapping.get("dtype")
        shape = mapping.get("shape")
        if type(dtype) is not str or not isinstance(shape, list):
            raise ValueError("latent frame contains an invalid tensor record")
        shape_items = cast("list[object]", shape)
        if any(type(n) is not int or n < 0 for n in shape_items):
            raise ValueError("latent frame contains an invalid tensor shape")
        shape_values = cast("list[int]", shape_items)
        item_size = _DTYPE_SIZES.get(dtype)
        if item_size is None:
            raise ValueError("latent frame tensor byte length does not match dtype and shape")
        expected_size = math.prod(shape_values) * item_size
        if binary_stream is not None:
            if set(mapping) != {"$", "blob", "byte_length", "dtype", "shape"}:
                raise ValueError("latent frame contains an invalid tensor record")
            blob_idx = mapping.get("blob")
            byte_len = mapping.get("byte_length")
            if (
                type(blob_idx) is not int
                or blob_idx != binary_stream.index
                or type(byte_len) is not int
                or byte_len < 0
            ):
                raise ValueError("latent frame contains an invalid tensor record")
            start = binary_stream.offset
            end = start + byte_len
            if end > len(binary_stream.view) or byte_len != expected_size:
                raise ValueError("latent frame tensor byte length does not match dtype and shape")
            binary_stream.offset = end
            binary_stream.index += 1
            if binary_stream.validation is not None:
                body = binary_stream.validation.enter_context(binary_stream.view[start:end])
                return _TensorView(dtype, tuple(shape_values), body)
            raw = bytes(binary_stream.view[start:end])
        else:
            if set(mapping) != {"$", "data", "dtype", "shape"}:
                raise ValueError("latent frame contains an invalid tensor record")
            data = mapping.get("data")
            if type(data) is not str:
                raise ValueError("latent frame contains an invalid tensor record")
            try:
                raw = base64.b64decode(data, validate=True)
            except ValueError as exc:
                raise ValueError("latent frame contains invalid tensor bytes") from exc
            if len(raw) != expected_size:
                raise ValueError("latent frame tensor byte length does not match dtype and shape")
        record = EncodedLatentTensor(dtype, tuple(shape_values), raw)
        return record if tensor_decoder is None else tensor_decoder(record)
    if tag == "sparse-support":
        expected = {
            "$",
            "batch_counts",
            "coordinates",
            "origin",
            "resolution",
            "support_id",
            "voxel_size",
        }
        if set(mapping) != expected:
            raise ValueError("latent frame contains an invalid sparse support")
        coordinates = decode(mapping["coordinates"])
        batch_counts = decode(mapping["batch_counts"])
        origin = decode(mapping["origin"])
        voxel_size = decode(mapping["voxel_size"])
        resolution = mapping["resolution"]
        support_id = mapping["support_id"]
        raw_batch_counts = (
            cast("tuple[object, ...]", batch_counts) if type(batch_counts) is tuple else ()
        )
        raw_origin = cast("tuple[object, ...]", origin) if type(origin) is tuple else ()
        raw_voxel_size = cast("tuple[object, ...]", voxel_size) if type(voxel_size) is tuple else ()
        if (
            not raw_batch_counts
            or any(type(count) is not int or count < 1 for count in raw_batch_counts)
            or type(resolution) is not int
            or resolution < 1
            or len(raw_origin) != 3
            or any(type(item) is not float for item in raw_origin)
            or len(raw_voxel_size) != 3
            or any(type(item) is not float or item <= 0.0 for item in raw_voxel_size)
            or type(support_id) is not str
        ):
            raise ValueError("latent frame contains invalid sparse support metadata")
        record = EncodedSparseSupport(
            coordinates,
            cast("tuple[int, ...]", raw_batch_counts),
            resolution,
            cast("tuple[float, float, float]", raw_origin),
            cast("tuple[float, float, float]", raw_voxel_size),
            support_id,
        )
        _validate_encoded_sparse_support(record)
        return record if sparse_support_factory is None else sparse_support_factory(record)
    if tag == "sparse-latent":
        if set(mapping) != {"$", "features", "support"}:
            raise ValueError("latent frame contains an invalid sparse latent")
        # The binary encoder emits features first. Also accept support-first frames
        # read by older decoders, still checking each index in sequence.
        features = mapping["features"]
        if (
            binary_stream is not None
            and isinstance(features, Mapping)
            and cast("Mapping[str, object]", features).get("blob") == binary_stream.index
        ):
            decoded_features = decode(mapping["features"])
            record = EncodedSparseLatent(decode(mapping["support"]), decoded_features)
        else:
            record = EncodedSparseLatent(decode(mapping["support"]), decode(mapping["features"]))
        _validate_encoded_sparse_latent(record)
        return record if sparse_latent_factory is None else sparse_latent_factory(record)
    if tag == "multi":
        if set(mapping) != {"$", "streams"}:
            raise ValueError("latent frame contains an invalid multi-stream record")
        streams = mapping.get("streams")
        if not isinstance(streams, list) or not streams:
            raise ValueError("latent frame contains invalid multi-stream topology")
        pairs: list[tuple[str, object]] = []
        for item in cast("list[object]", streams):
            if not isinstance(item, list):
                raise ValueError("latent frame contains an invalid stream record")
            stream_item = cast("list[object]", item)
            if len(stream_item) != 2 or type(stream_item[0]) is not str:
                raise ValueError("latent frame contains an invalid stream record")
            pairs.append(
                (
                    stream_item[0],
                    decode(stream_item[1]),
                )
            )
        roles = tuple(role for role, _ in pairs)
        if len(set(roles)) != len(roles) or any(not role for role in roles):
            raise ValueError("latent frame contains invalid stream roles")
        return (
            EncodedMultiStreamLatent(tuple(pairs))
            if multi_stream_factory is None
            else multi_stream_factory(pairs)
        )
    if tag == "tuple":
        if set(mapping) != {"$", "items"}:
            raise ValueError("latent frame contains an invalid tuple")
        items = mapping.get("items")
        if not isinstance(items, list):
            raise ValueError("latent frame contains an invalid tuple")
        return tuple(decode(item) for item in cast("list[object]", items))
    if tag == "map":
        if set(mapping) != {"$", "items"}:
            raise ValueError("latent frame contains an invalid mapping")
        encoded_items = mapping["items"]
        if isinstance(encoded_items, Mapping):
            items = tuple(cast("Mapping[object, object]", encoded_items).items())
        else:
            raise ValueError("latent frame contains an invalid mapping")
        if any(type(key) is not str for key, _ in items):
            raise ValueError("latent frame contains an invalid mapping key")
        keys = tuple(cast("str", key) for key, _ in items)
        if len(set(keys)) != len(keys):
            raise ValueError("latent frame contains duplicate mapping keys")
        return {cast("str", key): decode(item) for key, item in items}
    raise ValueError(f"latent frame contains unknown tag {tag!r}")


def decode_latent(
    data: bytes | memoryview,
    *,
    tensor_decoder: TensorDecoder | None = None,
    multi_stream_factory: MultiStreamFactory | None = None,
    sparse_support_factory: SparseSupportFactory | None = None,
    sparse_latent_factory: SparseLatentFactory | None = None,
    require_samples: bool = True,
) -> object:
    with memoryview(data) as view:
        return _read_latent(
            view,
            require_samples,
            tensor_decoder,
            multi_stream_factory,
            sparse_support_factory,
            sparse_latent_factory,
        )


def _read_latent(
    view: memoryview,
    require_samples: bool,
    tensor_decoder: TensorDecoder | None = None,
    multi_stream_factory: MultiStreamFactory | None = None,
    sparse_support_factory: SparseSupportFactory | None = None,
    sparse_latent_factory: SparseLatentFactory | None = None,
    validation: ExitStack | None = None,
) -> object:
    if not view.c_contiguous or view.ndim != 1 or view.itemsize != 1:
        raise ValueError("latent frame requires a contiguous byte buffer")
    prefix_length = len(LATENT_CODEC_MAGIC)
    if len(view) <= prefix_length or bytes(view[:prefix_length]) != LATENT_CODEC_MAGIC:
        raise ValueError("invalid latent codec framing")
    version = view[prefix_length]
    binary_stream: _BinaryStream | None = None
    if version == LATENT_CODEC_VERSION:
        try:
            tree = json.loads(bytes(view[prefix_length + 1 :]))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid latent codec payload") from exc
    elif version == LATENT_CODEC_BINARY_VERSION:
        if len(view) < prefix_length + 5:
            raise ValueError("invalid latent codec framing")
        (header_len,) = struct.unpack(">I", view[prefix_length + 1 : prefix_length + 5])
        header_end = prefix_length + 5 + header_len
        if header_end > len(view):
            raise ValueError("invalid latent codec payload")
        try:
            tree = json.loads(bytes(view[prefix_length + 5 : header_end]))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid latent codec payload") from exc
        binary_stream = _BinaryStream(view, header_end, validation)
    else:
        raise ValueError("unsupported latent codec version")
    value = _decode_tree(
        tree,
        tensor_decoder,
        multi_stream_factory,
        sparse_support_factory,
        sparse_latent_factory,
        binary_stream,
    )
    if binary_stream is not None and binary_stream.offset != len(view):
        raise ValueError("invalid latent codec payload")
    if not isinstance(value, Mapping) or (require_samples and value and "samples" not in value):
        raise ValueError("latent frame must contain a samples mapping entry")
    return cast("object", value)


def validate_latent_encoded(
    data: bytes | memoryview,
    meta: Mapping[str, object],
    *,
    require_samples: bool = True,
) -> None:
    del meta
    with memoryview(data) as view, ExitStack() as validation:
        _read_latent(view, require_samples, validation=validation)


def validate_latent_encoded_buffer(
    data: memoryview,
    meta: Mapping[str, object],
) -> None:
    validate_latent_encoded(data, meta)


def latent_meta(value: object) -> Mapping[str, object]:
    """Sample size and explicit kind/packing, without opening the payload."""
    if not isinstance(value, Mapping):
        return {}
    latent = cast("Mapping[str, object]", value)
    shape = getattr(latent.get("samples"), "shape", None)
    if shape is None:
        return {}
    meta: dict[str, object] = {"shape": [int(n) for n in shape]}
    if "description" in latent:
        meta["description"] = deepcopy(latent["description"])
    return meta


def _accumulate_latent_costs(value: object, costs: dict[str, int], seen: set[int]) -> int:
    if isinstance(value, EncodedLatentTensor):
        size = len(value.data)
        if size > 0:
            costs["ram"] = costs.get("ram", 0) + size
        return size
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        obj = cast("Any", value)
        if hasattr(obj, "numel") and hasattr(obj, "element_size"):
            size = int(obj.numel()) * int(obj.element_size())
        elif hasattr(obj, "nbytes"):
            size = int(obj.nbytes)
        else:
            size = 0
        if size > 0:
            device = str(getattr(obj, "device", "cpu"))
            bucket = "ram" if device == "cpu" else f"vram:{device}"
            costs[bucket] = costs.get(bucket, 0) + size
        return size
    pairs = _multi_stream_pairs(value)
    if pairs is not None:
        return sum(_accumulate_latent_costs(payload, costs, seen) for _, payload in pairs)
    sparse_latent = _sparse_latent_record(value)
    if sparse_latent is not None:
        support_bytes = _accumulate_latent_costs(sparse_latent.support, costs, seen)
        feature_bytes = _accumulate_latent_costs(sparse_latent.features, costs, seen)
        return support_bytes + feature_bytes
    sparse_support = _sparse_support_record(value)
    if sparse_support is not None:
        return _accumulate_latent_costs(sparse_support.coordinates, costs, seen)
    if isinstance(value, Mapping):
        return sum(
            _accumulate_latent_costs(item, costs, seen)
            for item in cast("Mapping[object, object]", value).values()
        )
    if isinstance(value, (list, tuple)):
        return sum(
            _accumulate_latent_costs(item, costs, seen) for item in cast("Sequence[object]", value)
        )
    return 0


def latent_storage_meta(value: object) -> Mapping[str, object]:
    """Registered LATENT metadata including device/host byte accounting without D2H copies."""
    meta = dict(latent_meta(value))
    costs: dict[str, int] = {}
    total = _accumulate_latent_costs(value, costs, set())
    if total > 0:
        meta["storage_bytes"] = total
        meta[COST_META_KEY] = costs
    if isinstance(value, Mapping):
        streams = _multi_stream_pairs(cast("Mapping[str, object]", value).get("samples"))
        if streams:
            meta["stream_shapes"] = {
                role: [int(n) for n in dims]
                for role, payload in streams
                if (dims := getattr(payload, "shape", None)) is not None
            }
    return meta


def latent_fingerprint(type_id: str) -> Callable[[object], str]:
    def fingerprint(value: object) -> str:
        head, blobs = _prepare_latent_parts(value)
        return stable_hash([type_id.encode("utf-8"), head, *blobs])

    return fingerprint


__all__ = [
    "EncodedLatentTensor",
    "EncodedMultiStreamLatent",
    "EncodedSparseLatent",
    "EncodedSparseSupport",
    "LATENT_CODEC_BINARY_VERSION",
    "LATENT_CODEC_MAGIC",
    "LATENT_CODEC_VERSION",
    "decode_latent",
    "encode_latent",
    "latent_fingerprint",
    "latent_meta",
    "latent_storage_meta",
    "prepare_latent_encoding",
    "validate_latent_encoded",
    "validate_latent_encoded_buffer",
]
