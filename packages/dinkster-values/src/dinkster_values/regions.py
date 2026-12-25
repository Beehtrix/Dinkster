"""Per-frame regions with optional soft or bit-packed full-frame masks."""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .builtin_types import REGION_TYPE
from .registry import TypeRegistry, TypeSpec

if TYPE_CHECKING:
    import numpy as np

_MAGIC = b"DINKSTER-REGIONS\x00"


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as exc:  # pragma: no cover - both venvs ship numpy
        raise RuntimeError("regions need numpy in this interpreter") from exc
    return numpy


@dataclass(frozen=True)
class Region:
    """An axis-aligned pixel rectangle in left/top/width/height form."""

    x: int | float
    y: int | float
    width: int | float
    height: int | float

    def __post_init__(self) -> None:
        values: tuple[object, ...] = (self.x, self.y, self.width, self.height)
        if any(type(value) not in (int, float) for value in values):
            raise TypeError("region coordinates must be numbers")
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("region coordinates must be finite")
        if self.width < 0 or self.height < 0:
            raise ValueError("region width and height must be non-negative")

    @property
    def right(self) -> int | float:
        return self.x + self.width

    @property
    def bottom(self) -> int | float:
        return self.y + self.height

    def to_record(self) -> dict[str, int | float]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


def _coerce_box(obj: object) -> Region:
    if isinstance(obj, Region):
        return obj
    if not isinstance(obj, Mapping):
        raise TypeError(f"a region box expects an object, got {type(obj).__name__}")
    record = cast("Mapping[str, object]", obj)
    if set(record) != {"x", "y", "width", "height"}:
        raise ValueError("a region box requires exactly x, y, width, and height")
    return Region(
        x=cast("int | float", record["x"]),
        y=cast("int | float", record["y"]),
        width=cast("int | float", record["width"]),
        height=cast("int | float", record["height"]),
    )


def _normalize_mask(mask: object) -> np.ndarray:
    np = _numpy()
    array = np.asarray(mask, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"region mask must have non-empty HW shape, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("region mask values must be finite")
    if float(array.min()) < 0.0 or float(array.max()) > 1.0:
        raise ValueError("region mask values must be within [0, 1]")
    # Immutable bytes prevent aliases and re-enabling writes through a base.
    return np.frombuffer(array.tobytes(order="C"), dtype=np.float32).reshape(array.shape)


@dataclass(frozen=True)
class PackedRegionMask:
    """SAM3's row-major, least-significant-bit-first binary mask storage."""

    data: bytes
    height: int
    width: int

    def __post_init__(self) -> None:
        if type(self.height) is not int or type(self.width) is not int:
            raise TypeError("mask dimensions must be integers")
        if self.height <= 0 or self.width <= 0 or self.width % 8:
            raise ValueError("packed mask dimensions must be positive and width divisible by 8")
        if type(self.data) is not bytes or len(self.data) != self.height * self.width // 8:
            raise ValueError("packed mask byte count does not match its dimensions")

    def unpack(self) -> Any:
        np = _numpy()
        return np.unpackbits(
            np.frombuffer(self.data, dtype=np.uint8).reshape(self.height, self.width // 8),
            axis=-1,
            bitorder="little",
        )


@dataclass(frozen=True, eq=False)
class RegionItem:
    """One area; its box is in image pixels and its mask covers the full image."""

    box: Region
    label: str | None = None
    score: float | None = None
    mask: Any = None
    track_id: int | str | None = None
    properties: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.box), Region):
            raise TypeError("a region's box must be a Region")
        if self.label is not None and (
            type(self.label) is not str or any("\ud800" <= c <= "\udfff" for c in self.label)
        ):
            raise ValueError("a region label must be Unicode text")
        if self.score is not None and (
            type(self.score) not in (int, float)
            or not math.isfinite(self.score)
            or not 0 <= self.score <= 1
        ):
            raise ValueError("a region score must be between zero and one")
        if self.track_id is not None and type(self.track_id) not in (int, str):
            raise TypeError("a region track id must be an integer or text")
        if isinstance(self.track_id, str) and any("\ud800" <= c <= "\udfff" for c in self.track_id):
            raise ValueError("a region track id must be Unicode text")
        if self.mask is not None and not isinstance(self.mask, PackedRegionMask):
            object.__setattr__(self, "mask", _normalize_mask(self.mask))
        properties: dict[str, object] = {}
        for name, value in self.properties.items():
            if type(name) is not str or any("\ud800" <= c <= "\udfff" for c in name):
                raise ValueError("a region property name must be Unicode text")
            values = (
                tuple(cast("list[object] | tuple[object, ...]", value))
                if type(value) in (list, tuple)
                else (value,)
            )
            for item in values:
                if type(item) not in (str, int, float, bool):
                    raise TypeError(
                        "region properties must be text, numbers, booleans or lists of them"
                    )
                if isinstance(item, float) and not math.isfinite(item):
                    raise ValueError("region property numbers must be finite")
                if isinstance(item, str) and any("\ud800" <= c <= "\udfff" for c in item):
                    raise ValueError("region property text must be Unicode text")
            properties[name] = tuple(values) if type(value) in (list, tuple) else value
        object.__setattr__(self, "properties", MappingProxyType(properties))

    def with_changes(
        self, *, properties: Mapping[str, object] | None = None, **changes: Any
    ) -> RegionItem:
        """Copy an area, preserving unknown properties and every unchanged part."""
        return replace(self, properties={**self.properties, **(properties or {})}, **changes)

    @classmethod
    def from_mask(
        cls,
        mask: Any,
        *,
        image_size: tuple[int, int] | None = None,
        label: str | None = None,
        score: float | None = None,
        track_id: int | str | None = None,
        properties: Mapping[str, object] | None = None,
    ) -> RegionItem:
        np = _numpy()
        pixels = mask.unpack() if isinstance(mask, PackedRegionMask) else np.asarray(mask)
        if pixels.ndim != 2 or min(pixels.shape) <= 0:
            raise ValueError("a region mask must be a non-empty two-dimensional array")
        height, width = image_size or pixels.shape
        ys, xs = np.nonzero(pixels > 0)
        if len(xs):
            x = math.floor(int(xs.min()) * width / pixels.shape[1])
            y = math.floor(int(ys.min()) * height / pixels.shape[0])
            right = math.ceil((int(xs.max()) + 1) * width / pixels.shape[1])
            bottom = math.ceil((int(ys.max()) + 1) * height / pixels.shape[0])
            box = Region(x, y, right - x, bottom - y)
        else:
            box = Region(0, 0, 0, 0)
        return cls(box, label, score, mask, track_id, properties or {})

    def to_mask(self, width: int, height: int) -> Any:
        """Full-frame coverage, preserving soft values when resizing an outline."""
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            raise ValueError("mask dimensions must be positive integers")
        np = _numpy()
        if self.mask is None:
            mask = np.zeros((height, width), dtype=np.float32)
            box = self.box
            if box.width > 0 and box.height > 0:
                left = math.floor(min(max(box.x, 0), width))
                top = math.floor(min(max(box.y, 0), height))
                right = math.ceil(min(max(box.right, 0), width))
                bottom = math.ceil(min(max(box.bottom, 0), height))
                mask[top:bottom, left:right] = 1
            return mask
        pixels = self.mask.unpack() if isinstance(self.mask, PackedRegionMask) else self.mask
        if pixels.shape == (height, width):
            return pixels.astype(np.float32, copy=True)
        source_height, source_width = pixels.shape
        ys = np.clip((np.arange(height) + 0.5) * source_height / height - 0.5, 0, source_height - 1)
        xs = np.clip((np.arange(width) + 0.5) * source_width / width - 0.5, 0, source_width - 1)
        y0, x0 = np.floor(ys).astype(np.int64), np.floor(xs).astype(np.int64)
        y1, x1 = np.minimum(y0 + 1, source_height - 1), np.minimum(x0 + 1, source_width - 1)
        wy, wx = (ys - y0).astype(np.float32)[:, None], (xs - x0).astype(np.float32)[None, :]
        top = pixels[y0[:, None], x0] * (1 - wx) + pixels[y0[:, None], x1] * wx
        bottom = pixels[y1[:, None], x0] * (1 - wx) + pixels[y1[:, None], x1] * wx
        return np.asarray(top * (1 - wy) + bottom * wy, dtype=np.float32)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RegionItem):
            return NotImplemented
        if (self.box, self.label, self.score, self.track_id, self.properties) != (
            other.box,
            other.label,
            other.score,
            other.track_id,
            other.properties,
        ):
            return False
        if isinstance(self.mask, PackedRegionMask) or isinstance(other.mask, PackedRegionMask):
            return (
                isinstance(self.mask, PackedRegionMask)
                and isinstance(other.mask, PackedRegionMask)
                and self.mask == other.mask
            )
        if self.mask is None or other.mask is None:
            return self.mask is None and other.mask is None
        return bool(_numpy().array_equal(self.mask, other.mask))


@dataclass(frozen=True)
class Regions:
    """Areas grouped by frame; a single frame broadcasts to a whole clip."""

    frames: tuple[tuple[RegionItem, ...], ...]
    image_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        frames = tuple(tuple(frame) for frame in self.frames)
        if any(
            not isinstance(cast(object, item), RegionItem) for frame in frames for item in frame
        ):
            raise TypeError("region frames must contain RegionItem values")
        object.__setattr__(self, "frames", frames)
        if self.image_size is not None:
            size = tuple(self.image_size)
            if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
                raise ValueError("region image size must be positive integer height and width")
            object.__setattr__(self, "image_size", size)

    def to_record(self) -> dict[str, object]:
        """An editable JSON value; mask bytes stay opaque to clients."""
        header, blobs = _regions_parts(self)
        masks = iter(blobs)
        for frame in cast("list[list[dict[str, Any]]]", header["frames"]):
            for item in frame:
                if item["mask"] is not None:
                    item["mask"]["data"] = base64.b64encode(next(masks)).decode("ascii")
        return header


def coerce_regions(value: object) -> Regions:
    if isinstance(value, Regions):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("REGION expects Regions or an editable regions object")
    # Copy before removing mask data, so admitting a literal never changes it.
    header: dict[str, Any] = json.loads(
        json.dumps(dict(cast("Mapping[str, object]", value)), allow_nan=False)
    )
    blobs: list[bytes] = []
    try:
        for frame in header["frames"]:
            for item in frame:
                mask = item["mask"]
                if mask is not None:
                    blob = base64.b64decode(mask.pop("data"), validate=True)
                    height, width = mask["shape"]
                    if type(height) is not int or type(width) is not int or min(height, width) <= 0:
                        raise ValueError("invalid REGION mask dimensions")
                    size = height * width // 8 if mask["kind"] == "packed" else height * width * 4
                    if len(blob) != size:
                        raise ValueError("REGION mask byte count does not match its dimensions")
                    blobs.append(blob)
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "ascii"
        )
        return decode_regions(
            b"".join((_MAGIC, len(encoded).to_bytes(4, "little"), encoded, *blobs))
        )
    except (AttributeError, TypeError, KeyError) as error:
        raise ValueError("invalid editable REGION value") from error


def encode_regions(value: object) -> bytes:
    if not isinstance(value, Regions):
        raise TypeError("REGION expects Regions")
    record, blobs = _regions_parts(value)
    header = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )
    return b"".join((_MAGIC, len(header).to_bytes(4, "little"), header, *blobs))


def _regions_parts(value: Regions) -> tuple[dict[str, object], list[bytes]]:
    blobs: list[bytes] = []
    frames: list[list[dict[str, object]]] = []
    for frame in value.frames:
        items: list[dict[str, object]] = []
        for item in frame:
            record: dict[str, object] = {
                "box": item.box.to_record(),
                "label": item.label,
                "score": item.score,
                "id": item.track_id,
                "mask": None,
                "properties": dict(item.properties),
            }
            if isinstance(item.mask, PackedRegionMask):
                mask = item.mask
                blobs.append(mask.data)
                record["mask"] = {"kind": "packed", "shape": [mask.height, mask.width]}
            elif item.mask is not None:
                blobs.append(item.mask.astype("<f4", copy=False).tobytes(order="C"))
                record["mask"] = {"kind": "soft", "shape": list(item.mask.shape)}
            items.append(record)
        frames.append(items)
    return {"frames": frames, "image_size": value.image_size}, blobs


def decode_regions(data: bytes) -> Regions:
    prefix = len(_MAGIC) + 4
    if not data.startswith(_MAGIC) or len(data) < prefix:
        raise ValueError("invalid REGION codec framing")
    end = prefix + int.from_bytes(data[prefix - 4 : prefix], "little")
    if end > len(data):
        raise ValueError("truncated REGION header")
    try:
        decoded: object = json.loads(data[prefix:end])
        if not isinstance(decoded, dict):
            raise ValueError("invalid REGION header")
        header = cast("dict[str, Any]", decoded)
        if set(header) != {"frames", "image_size"} or type(header["frames"]) is not list:
            raise ValueError("invalid REGION header")
        frames: list[tuple[RegionItem, ...]] = []
        for frame in cast("list[Any]", header["frames"]):
            if type(frame) is not list:
                raise ValueError("invalid REGION frame")
            items: list[RegionItem] = []
            for item in cast("list[Any]", frame):
                if type(item) is not dict:
                    raise ValueError("invalid REGION item")
                record = cast("dict[str, Any]", item)
                if set(record) - {"properties"} != {"box", "label", "score", "id", "mask"}:
                    raise ValueError("invalid REGION item")
                properties = record.get("properties", {})
                if type(properties) is not dict:
                    raise ValueError("invalid REGION properties")
                mask = None
                descriptor: Any = record["mask"]
                if descriptor is not None:
                    if type(descriptor) is not dict:
                        raise ValueError("invalid REGION mask descriptor")
                    descriptor = cast("dict[str, Any]", descriptor)
                    if set(descriptor) != {"kind", "shape"}:
                        raise ValueError("invalid REGION mask descriptor")
                    height, width = descriptor["shape"]
                    if type(height) is not int or type(width) is not int or min(height, width) <= 0:
                        raise ValueError("invalid REGION mask dimensions")
                    kind = descriptor["kind"]
                    if kind not in ("packed", "soft"):
                        raise ValueError("unknown REGION mask encoding")
                    size = height * width // 8 if kind == "packed" else height * width * 4
                    blob = data[end : end + size]
                    if len(blob) != size:
                        raise ValueError("truncated REGION mask")
                    end += size
                    if kind == "packed":
                        mask = PackedRegionMask(blob, height, width)
                    else:
                        np = _numpy()
                        mask = np.frombuffer(blob, dtype="<f4").reshape(height, width)
                items.append(
                    RegionItem(
                        _coerce_box(record["box"]),
                        record["label"],
                        record["score"],
                        mask,
                        record["id"],
                        cast("dict[str, object]", properties),
                    )
                )
            frames.append(tuple(items))
        if end != len(data):
            raise ValueError("trailing REGION bytes")
        return Regions(tuple(frames), header["image_size"])
    except (TypeError, KeyError, UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("invalid REGION payload") from error


def _validate_regions(data: bytes, _metadata: Mapping[str, object]) -> None:
    decode_regions(data)


def _regions_meta(value: object) -> Mapping[str, object]:
    regions = cast(Regions, value)
    fields: set[str] = set()
    count = 0
    for frame in regions.frames:
        count += len(frame)
        for item in frame:
            fields.update(item.properties)
            for name, part in (
                ("label", item.label),
                ("score", item.score),
                ("mask", item.mask),
                ("id", item.track_id),
            ):
                if part is not None:
                    fields.add(name)
    return {
        "region_count": count,
        "region_frames": len(regions.frames),
        "region_fields": sorted(fields),
    }


def register_region_type(registry: TypeRegistry) -> TypeSpec:
    if REGION_TYPE in registry:
        return registry.spec(REGION_TYPE)
    spec = registry.register(
        REGION_TYPE,
        encode=encode_regions,
        decode=decode_regions,
        coerce=coerce_regions,
        meta=_regions_meta,
        validate_encoded=_validate_regions,
        asset_references_complete=True,
    )
    registry.register_rendition(
        REGION_TYPE,
        "boxes",
        mime="application/json",
        render=lambda value: json.dumps(
            [[item.box.to_record() for item in frame] for frame in cast(Regions, value).frames],
            separators=(",", ":"),
        ).encode("ascii"),
    )
    registry.register_rendition(
        REGION_TYPE,
        "regions",
        mime="application/json",
        render=lambda value: json.dumps(
            cast(Regions, value).to_record(), separators=(",", ":"), allow_nan=False
        ).encode("ascii"),
    )
    return spec
