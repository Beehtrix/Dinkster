"""Ordered pixel positions per frame and their shared wire representation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from .builtin_types import POINTS_TYPE
from .image_codec import encode_canonical_png, normalize_image_png_request
from .registry import TypeRegistry


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    visible: bool = True

    def __post_init__(self) -> None:
        for name in ("x", "y"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"point {name} must be a finite number")
            object.__setattr__(self, name, float(value))
        if type(self.visible) is not bool:
            raise TypeError("point visible must be a boolean")

    def to_record(self) -> dict[str, object]:
        return {"x": self.x, "y": self.y, "visible": self.visible}


@dataclass(frozen=True)
class Points:
    """Positions in source pixels; a single frame can apply to every image."""

    width: int
    height: int
    frames: tuple[tuple[Point, ...], ...]

    def __post_init__(self) -> None:
        if type(self.width) is not int or type(self.height) is not int:
            raise TypeError("points frame dimensions must be integers")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("points frame dimensions must be positive")
        frames = tuple(tuple(frame) for frame in self.frames)
        if not frames:
            raise ValueError("points must contain at least one frame")
        if any(
            not isinstance(point, Point)
            for frame in frames
            for point in cast("tuple[object, ...]", frame)
        ):
            raise TypeError("points frames must contain Point values")
        object.__setattr__(self, "frames", frames)

    def scaled(self, width: int, height: int) -> Points:
        return Points(
            width,
            height,
            tuple(
                tuple(
                    Point(
                        point.x * width / self.width, point.y * height / self.height, point.visible
                    )
                    for point in frame
                )
                for frame in self.frames
            ),
        )

    def to_record(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "frames": [[point.to_record() for point in frame] for frame in self.frames],
        }


def coerce_points(value: object) -> Points:
    if isinstance(value, Points):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("points must be a Points value or an object")
    record = cast("Mapping[str, object]", value)
    raw_frames = record["frames"]
    if not isinstance(raw_frames, Sequence) or isinstance(raw_frames, (str, bytes)):
        raise TypeError("points frames must be an array")
    frames: list[tuple[Point, ...]] = []
    for raw_frame in cast("Sequence[object]", raw_frames):
        if not isinstance(raw_frame, Sequence) or isinstance(raw_frame, (str, bytes)):
            raise TypeError("points frame must be an array")
        frame: list[Point] = []
        for raw_point in cast("Sequence[object]", raw_frame):
            if not isinstance(raw_point, Mapping):
                raise TypeError("point must be an object")
            point = cast("Mapping[str, object]", raw_point)
            frame.append(
                Point(
                    cast("float", point["x"]),
                    cast("float", point["y"]),
                    cast("bool", point.get("visible", True)),
                )
            )
        frames.append(tuple(frame))
    return Points(cast("int", record["width"]), cast("int", record["height"]), tuple(frames))


def _encode_points(value: object) -> bytes:
    return json.dumps(
        coerce_points(value).to_record(), allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _decode_points(data: bytes) -> Points:
    return coerce_points(json.loads(data))


def _validate_points(data: bytes, _metadata: Mapping[str, object]) -> None:
    _decode_points(data)


def _points_meta(value: object) -> Mapping[str, object]:
    points = coerce_points(value)
    return {"width": points.width, "height": points.height, "frameCount": len(points.frames)}


def _normalize_points_png(
    parameters: Mapping[str, str], meta: Mapping[str, object]
) -> Mapping[str, str]:
    return normalize_image_png_request(
        parameters, {"shape": (meta["frameCount"], meta["height"], meta["width"], 3)}
    )


def _render_points_png(value: object, parameters: Mapping[str, str]) -> bytes:
    points = coerce_points(value)
    scale = min(1.0, 1024 / max(points.width, points.height))
    width = max(1, math.ceil(points.width * scale))
    height = max(1, math.ceil(points.height * scale))
    pixels = bytearray((32, 32, 32)) * (width * height)
    for point in points.frames[int(parameters["batch"])]:
        if not point.visible:
            continue
        x, y = round(point.x * scale), round(point.y * scale)
        for row in range(max(0, y - 4), min(height, y + 5)):
            for col in range(max(0, x - 4), min(width, x + 5)):
                distance = (row - y) ** 2 + (col - x) ** 2
                if distance <= 16:
                    offset = (row * width + col) * 3
                    pixels[offset : offset + 3] = b"\xff\xff\xff" if distance <= 9 else b"\0\0\0"
    return encode_canonical_png(bytes(pixels), width=width, height=height, color_type=2)


def register_points_type(registry: TypeRegistry) -> None:
    if POINTS_TYPE not in registry:
        registry.register(
            POINTS_TYPE,
            encode=_encode_points,
            decode=_decode_points,
            coerce=coerce_points,
            meta=_points_meta,
            validate_encoded=_validate_points,
            asset_references_complete=True,
        )
        registry.register_rendition(
            POINTS_TYPE,
            "png",
            mime="image/png",
            render=_render_points_png,
            version="1",
            parameters=("batch",),
            defaults={"batch": "0"},
            normalize=_normalize_points_png,
            limits={"maxEdge": 1024},
        )
        registry.register_rendition(
            POINTS_TYPE, "points", mime="application/json", render=_encode_points
        )
