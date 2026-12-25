from __future__ import annotations

import json
from typing import cast

import numpy as np
import pytest
from dinkster_api.v1 import (
    REGION_TYPE,
    PackedRegionMask,
    Region,
    RegionItem,
    Regions,
    TypeRegistry,
    register_region_type,
)


def _mask(height: int = 3, width: int = 4) -> np.ndarray:
    values = np.arange(height * width, dtype=np.float32)
    return (values / max(1.0, float(values.size - 1))).reshape(height, width)


def test_regions_survive_encoded_admission() -> None:
    from dinkster_assets import AssetRef, digest_bytes
    from dinkster_assets.value import value_asset_references
    from dinkster_values import default_encode
    from dinkster_workers.boundary import EncodedPayloadValidationError, ValueCodec

    registry = TypeRegistry()
    register_region_type(registry)
    reference = AssetRef(digest_bytes(b"source"), "source.bin", 6)
    colors = ["#123456", "#abcdef80"]
    original = RegionItem(
        Region(1, 0, 2, 1),
        "cat",
        0.9,
        PackedRegionMask(b"\x06", 1, 8),
        17,
        {"text": "hello", "colors": colors, "visible": True, "weight": 2.75},
    )
    updated = original.with_changes(label="face", properties={"text": "updated"})
    colors.clear()
    assert updated.label == "face"
    assert updated.box == original.box and updated.track_id == 17
    assert dict(updated.properties) == {
        "text": "updated",
        "colors": ("#123456", "#abcdef80"),
        "visible": True,
        "weight": 2.75,
    }
    assert original.properties["text"] == "hello"
    tracked = Regions(
        (
            (updated,),
            (
                RegionItem(Region(2, 0, 2, 1), "cat", 0.8, _mask(), 17),
                RegionItem(Region(0, 1, 1, 1), properties={"later": "second frame only"}),
            ),
        ),
        (3, 8),
    )
    wrapped = registry.wrap(REGION_TYPE, tracked)
    assert value_asset_references({"item": wrapped}, complete_registry=registry) == {}
    codec = ValueCodec(registry)
    blobs, segments = [], []
    wire, _ = codec.encode(wrapped, blobs, segments)
    blobs[cast(int, wire["metaBlob"])] = default_encode(
        {**wrapped.meta.entries, "asset_refs": [reference.to_wire()]}
    )
    received, _ = codec.decode(wire, blobs, [])
    assert received.resolve() == tracked
    assert received.fingerprint == wrapped.fingerprint
    assert cast(Regions, received.resolve()).frames[0][0].properties == updated.properties
    from dinkster_engine.engine import output_summary

    summary = output_summary({"regions": received}, registry)["regions"]
    assert summary["meta"] == {
        "region_count": 3,
        "region_frames": 2,
        "region_fields": [
            "colors",
            "id",
            "label",
            "later",
            "mask",
            "score",
            "text",
            "visible",
            "weight",
        ],
    }
    assert value_asset_references({"item": received}, complete_registry=registry) == {
        reference.digest: reference
    }
    payload = cast("dict[str, object]", wire["payload"])
    blobs[cast(int, payload["blob"])] = b"invalid spatial payload"
    with pytest.raises(EncodedPayloadValidationError):
        codec.decode(wire, blobs, [])


def test_editable_regions_preserve_masks_and_metadata() -> None:
    registry = TypeRegistry()
    register_region_type(registry)
    original = Regions(
        (
            (
                RegionItem(
                    Region(1, 2, 3, 4),
                    "sign",
                    0.75,
                    _mask(),
                    "track",
                    {"text": "hello", "colors": ["#abcdef"], "custom": True},
                ),
                RegionItem(Region(0, 0, 8, 1), mask=PackedRegionMask(b"\x81", 1, 8)),
            ),
        ),
        (9, 13),
    )
    wrapped = registry.wrap(REGION_TYPE, original)
    editable = json.loads(registry.render(wrapped, "regions").data)
    assert registry.wrap(REGION_TYPE, editable).resolve() == original
    assert registry.wrap(REGION_TYPE, editable).fingerprint == wrapped.fingerprint
    assert "data" in editable["frames"][0][0]["mask"]
    editable["frames"][0][0]["label"] = "renamed"
    renamed = cast(Regions, registry.wrap(REGION_TYPE, editable).resolve())
    assert renamed.frames[0][0] == original.frames[0][0].with_changes(label="renamed")
    editable["frames"][0][0]["box"]["x"] = 5
    editable["frames"][0][0]["mask"] = None
    moved = cast(Regions, registry.wrap(REGION_TYPE, editable).resolve())
    assert moved.frames[0][0] == original.frames[0][0].with_changes(
        box=Region(5, 2, 3, 4), label="renamed", mask=None
    )
    assert moved.frames[0][1] == original.frames[0][1]
    editable["frames"][0][1]["mask"]["data"] = "not-base64"
    with pytest.raises(ValueError):
        registry.wrap(REGION_TYPE, editable)
