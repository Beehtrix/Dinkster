"""Test pack nodes exercising recorded IMAGE and MASK edits across isolated workers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from dinkster_api.v1 import (
    IMAGE_TYPE,
    MASK_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    append_media_edit,
    crop_edit,
    edited_image_from_array,
    edited_mask_from_array,
    flip_edit,
    is_edited_image,
    is_edited_mask,
    register_image_value_type,
    register_mask_value_type,
    resolver_from_env,
    rotate_90_edit,
)
from dinkster_values import TypeRegistry

IMAGE = TypeExpr.concrete(IMAGE_TYPE)
MASK = TypeExpr.concrete(MASK_TYPE)
INT = TypeExpr.concrete("INT")
BOOL = TypeExpr.concrete("BOOLEAN")
STRING = TypeExpr.concrete("STRING")


def make_asymmetric_image_batch(
    batch: int = 5, height: int = 64, width: int = 80, channels: int = 3
) -> np.ndarray:
    """Deterministic asymmetric uint8 image batch > 256 KiB when 5x128x160x3."""
    b = np.arange(batch, dtype=np.uint32)[:, None, None, None]
    y = np.arange(height, dtype=np.uint32)[None, :, None, None]
    x = np.arange(width, dtype=np.uint32)[None, None, :, None]
    c = np.arange(channels, dtype=np.uint32)[None, None, None, :]
    return ((b * 53 + y * 7 + x * 3 + c * 71) % 256).astype(np.uint8)


def make_asymmetric_mask_batch(batch: int = 5, height: int = 64, width: int = 80) -> np.ndarray:
    """Deterministic asymmetric float32 soft mask batch."""
    b = np.arange(batch, dtype=np.float32)[:, None, None]
    y = np.arange(height, dtype=np.float32)[None, :, None]
    x = np.arange(width, dtype=np.float32)[None, None, :]
    return ((b * 19.0 + y * 5.0 + x * 2.0) % 251.0) / 250.0


class ProduceEditedImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.produce_image",
            body=(
                Input("batch", INT, default=5),
                Input("height", INT, default=128),
                Input("width", INT, default=160),
                Output("image", IMAGE),
            ),
        )

    @classmethod
    def execute(cls, batch: int = 5, height: int = 128, width: int = 160) -> Mapping[str, object]:
        pixels = make_asymmetric_image_batch(batch=batch, height=height, width=width)
        return {"image": edited_image_from_array(pixels, own=True)}


class ProduceEditedMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.produce_mask",
            body=(
                Input("batch", INT, default=5),
                Input("height", INT, default=128),
                Input("width", INT, default=160),
                Output("mask", MASK),
            ),
        )

    @classmethod
    def execute(cls, batch: int = 5, height: int = 128, width: int = 160) -> Mapping[str, object]:
        pixels = make_asymmetric_mask_batch(batch=batch, height=height, width=width)
        return {"mask": edited_mask_from_array(pixels, own=True)}


class CropEditedImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.crop_image",
            body=(
                Input("image", IMAGE, accepts_edits=True),
                Input("x", INT, default=0),
                Input("y", INT, default=0),
                Input("width", INT, default=64),
                Input("height", INT, default=64),
                Output("image", IMAGE),
            ),
        )

    @classmethod
    def execute(
        cls, image: object, x: int = 0, y: int = 0, width: int = 64, height: int = 64
    ) -> Mapping[str, object]:
        assert is_edited_image(image), f"expected EditedImage, got {type(image).__name__}"
        return {"image": append_media_edit(image, crop_edit(x, y, width, height))}


class FlipEditedImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.flip_image",
            body=(
                Input("image", IMAGE, accepts_edits=True),
                Input("horizontal", BOOL, default=True),
                Input("vertical", BOOL, default=False),
                Output("image", IMAGE),
            ),
        )

    @classmethod
    def execute(
        cls, image: object, horizontal: bool = True, vertical: bool = False
    ) -> Mapping[str, object]:
        assert is_edited_image(image), f"expected EditedImage, got {type(image).__name__}"
        return {
            "image": append_media_edit(image, flip_edit(horizontal=horizontal, vertical=vertical))
        }


class RotateEditedImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.rotate_image",
            body=(
                Input("image", IMAGE, accepts_edits=True),
                Input("clockwise", INT, default=1),
                Output("image", IMAGE),
            ),
        )

    @classmethod
    def execute(cls, image: object, clockwise: int = 1) -> Mapping[str, object]:
        assert is_edited_image(image), f"expected EditedImage, got {type(image).__name__}"
        return {"image": append_media_edit(image, rotate_90_edit(clockwise))}


class CropEditedMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.crop_mask",
            body=(
                Input("mask", MASK, accepts_edits=True),
                Input("x", INT, default=0),
                Input("y", INT, default=0),
                Input("width", INT, default=64),
                Input("height", INT, default=64),
                Output("mask", MASK),
            ),
        )

    @classmethod
    def execute(
        cls, mask: object, x: int = 0, y: int = 0, width: int = 64, height: int = 64
    ) -> Mapping[str, object]:
        assert is_edited_mask(mask), f"expected EditedMask, got {type(mask).__name__}"
        return {"mask": append_media_edit(mask, crop_edit(x, y, width, height), is_mask=True)}


def array_digest_summary(arr: np.ndarray) -> str:
    """Position-sensitive summary distinguishing flips, rotations, and value changes."""
    contiguous = np.ascontiguousarray(arr)
    digest = hashlib.blake2b(contiguous.tobytes(), digest_size=16).hexdigest()
    return f"{contiguous.dtype}:{tuple(contiguous.shape)}:{digest}"


class LegacyMutateImage(Node):
    """Ordinary pixel consumer (accepts_edits=False) that mutates its input in place."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.legacy_mutate_image",
            body=(Input("image", IMAGE), Output("summary", STRING)),
        )

    @classmethod
    def execute(cls, image: Any) -> Mapping[str, object]:
        assert not is_edited_image(image)
        arr = cast(np.ndarray, image)
        assert arr.dtype == np.float32
        assert arr.flags.writeable
        checksum = array_digest_summary(arr)
        # Mutate in place to verify caller-owned isolation.
        arr[:] = 0.0
        return {"summary": checksum}


class StorageOnlyImageConsumer(Node):
    """Storage consumer without accepts_edits: must receive writable compact array."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.storage_only_image",
            body=(Input("image", IMAGE, accepts_storage=True), Output("summary", STRING)),
        )

    @classmethod
    def execute(cls, image: Any) -> Mapping[str, object]:
        assert not is_edited_image(image)
        arr = cast(np.ndarray, image)
        assert arr.flags.writeable
        summary = array_digest_summary(arr)
        arr[:] = 0
        return {"summary": summary}


class LegacyReadMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rmedia.legacy_read_mask",
            body=(Input("mask", MASK), Output("summary", STRING)),
        )

    @classmethod
    def execute(cls, mask: Any) -> Mapping[str, object]:
        assert not is_edited_mask(mask)
        arr = cast(np.ndarray, mask)
        assert arr.dtype == np.float32
        assert arr.ndim == 3
        assert arr.flags.writeable
        checksum = array_digest_summary(arr)
        arr[:] = 0.0
        return {"summary": checksum}


NODES = (
    ProduceEditedImage,
    ProduceEditedMask,
    CropEditedImage,
    FlipEditedImage,
    RotateEditedImage,
    CropEditedMask,
    LegacyMutateImage,
    StorageOnlyImageConsumer,
    LegacyReadMask,
)


def register_types(registry: TypeRegistry) -> None:
    resolver = resolver_from_env()
    register_image_value_type(registry, IMAGE_TYPE, resolver)
    register_mask_value_type(registry, MASK_TYPE, resolver)
