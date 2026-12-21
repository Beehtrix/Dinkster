"""Wire v2, asset ownership, cache identity, residency, and cross-process tests (#2205)."""

from __future__ import annotations

import asyncio
import json
import shutil
import struct
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from dinkster_api.v1 import (
    IMAGE_EDIT_MAGIC,
    IMAGE_TYPE,
    MASK_EDIT_MAGIC,
    MASK_TYPE,
    ArrayPixelSource,
    EditedImage,
    EditedMask,
    Input,
    Node,
    NodeSchema,
    Output,
    SlotValue,
    TypeChoice,
    TypeExpr,
    Variant,
    bind_image_value,
    bind_mask_value,
    crop_edit,
    decode_image_array,
    decode_mask_array,
    edited_image_from_array,
    edited_mask_from_array,
    encode_image_array,
    flip_edit,
    image_array_fingerprint,
    image_array_meta,
    mask_array_meta,
    materialize_media,
    publish_array_source,
    register_image_value_type,
    register_mask_value_type,
    repeat_edit,
    resize_edit,
    reverse_edit,
    rotate_90_edit,
    select_range_edit,
    validate_image_encoded,
)
from dinkster_assets import AssetError, AssetRef, AssetVault
from dinkster_caches import BudgetedDiskCAS, DiskCacheStore, LayeredCache, MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link
from dinkster_memory import PressureSignal
from dinkster_protocol import CacheKey, Invocation
from dinkster_schema import elaborate, schema_from_wire, schema_to_wire
from dinkster_values import EncodedPayload, TypeRegistry, Value, register_core_types
from dinkster_values.media_edits import apply_media_edits_eager
from dinkster_workers import InProcessWorker, IsolatedWorker, RemoteWorker
from recorded_media_nodes import (
    NODES as RECORDED_MEDIA_NODES,
)
from recorded_media_nodes import (
    array_digest_summary,
    make_asymmetric_image_batch,
    make_asymmetric_mask_batch,
)
from test_remote import TOKEN, start_service, stop_service

from tests.async_scenarios import run_scenario

# ---------------------------------------------------------------------------
# 1. Wire v2 encoding, strict boundary validation, and version/kind rejection
# ---------------------------------------------------------------------------


def test_v2_wire_roundtrip_and_strict_validation(tmp_path: Path) -> None:
    # Inline (<= 256 KiB) image and mask round-trip.
    small_img = make_asymmetric_image_batch(batch=3, height=16, width=20)
    edited_img = edited_image_from_array(
        small_img, edits=[crop_edit(2, 2, 16, 12), flip_edit(horizontal=True)]
    )
    wire_img = encode_image_array(edited_img)
    assert wire_img.startswith(IMAGE_EDIT_MAGIC)
    validate_image_encoded(wire_img, image_array_meta(edited_img))
    decoded_img = decode_image_array(wire_img)
    assert isinstance(decoded_img, EditedImage)
    np.testing.assert_array_equal(materialize_media(decoded_img), materialize_media(edited_img))

    # Fingerprints match identically before and after encode/decode.
    fp_img = image_array_fingerprint(IMAGE_TYPE)
    assert fp_img(edited_img) == fp_img(decoded_img)

    # Inline mask round-trip with categorical interpretation.
    small_mask = np.array([[[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]]], dtype=np.float32)
    edited_mask = edited_mask_from_array(
        small_mask,
        edits=[flip_edit(vertical=True), rotate_90_edit(1)],
        interpretation="categorical",
    )
    wire_mask = encode_image_array(edited_mask)
    assert wire_mask.startswith(MASK_EDIT_MAGIC)
    validate_image_encoded(wire_mask, mask_array_meta(edited_mask))
    decoded_mask = decode_mask_array(wire_mask)
    assert isinstance(decoded_mask, EditedMask)
    assert decoded_mask.mask_interpretation == "categorical"
    np.testing.assert_array_equal(materialize_media(decoded_mask), materialize_media(edited_mask))

    fp_mask = image_array_fingerprint(MASK_TYPE)
    assert fp_mask(edited_mask) == fp_mask(decoded_mask)

    # Asset-backed (> 256 KiB) image encodes as a tiny descriptor referencing AssetRef.
    vault = AssetVault(tmp_path / "vault")
    large_img = make_asymmetric_image_batch(batch=5, height=128, width=160)  # ~307 KiB
    unpublished = edited_image_from_array(large_img, edits=[crop_edit(10, 10, 64, 64)])
    with pytest.raises(ValueError, match="published to an AssetRef"):
        encode_image_array(unpublished)

    published_src = publish_array_source(
        cast(ArrayPixelSource, unpublished.source), resolver=vault, vault=vault
    )
    published_img = EditedImage(source=published_src, edits=unpublished.edits)
    wire_large = encode_image_array(published_img)
    assert len(wire_large) < 2048  # tiny recipe descriptor!
    validate_image_encoded(wire_large, image_array_meta(published_img))
    rebound = cast(EditedImage, bind_image_value(decode_image_array(wire_large), resolver=vault))
    assert fp_img(published_img) == fp_img(rebound)
    np.testing.assert_array_equal(materialize_media(rebound), materialize_media(unpublished))

    # Reject unknown wire version bytes.
    bad_ver = b"DINKSTER-IMAGE\x03" + wire_img[len(IMAGE_EDIT_MAGIC) :]
    with pytest.raises(ValueError, match="unsupported media recipe wire version"):
        decode_image_array(bad_ver)
    with pytest.raises(ValueError, match="unsupported media recipe wire version"):
        validate_image_encoded(bad_ver, image_array_meta(edited_img))

    # Reject IMAGE/MASK kind mismatches.
    with pytest.raises(ValueError, match="does not match"):
        decode_mask_array(wire_img)
    with pytest.raises(ValueError, match="does not match"):
        validate_image_encoded(wire_img, mask_array_meta(edited_mask))
    with pytest.raises(ValueError, match="does not match"):
        validate_image_encoded(wire_mask, image_array_meta(edited_img))

    # Reject unknown or boolean recipe/interpreter version in JSON header.
    hdr_start = len(IMAGE_EDIT_MAGIC) + 4
    hdr_len = struct.unpack("<I", wire_large[len(IMAGE_EDIT_MAGIC) : hdr_start])[0]
    header = json.loads(wire_large[hdr_start : hdr_start + hdr_len])
    for field, bad_value in [
        ("version", 99),
        ("version", True),
        ("interpreter_version", 99),
        ("interpreter_version", True),
    ]:
        mutated = {**header, field: bad_value}
        raw_h = json.dumps(mutated, separators=(",", ":")).encode()
        bad_wire = IMAGE_EDIT_MAGIC + struct.pack("<I", len(raw_h)) + raw_h
        with pytest.raises(ValueError, match="unsupported media"):
            decode_image_array(bad_wire)

    # Reject host filesystem paths or unknown fields inside asset descriptor.
    bad_src = dict(header["source"])
    bad_src["asset"] = {**bad_src["asset"], "path": "/etc/passwd"}
    raw_h = json.dumps({**header, "source": bad_src}, separators=(",", ":")).encode()
    with pytest.raises(ValueError):
        decode_image_array(IMAGE_EDIT_MAGIC + struct.pack("<I", len(raw_h)) + raw_h)

    # Reject tampered data_offset / size mismatch before opening any file.
    bad_offset_src = {**header["source"], "data_offset": header["source"]["data_offset"] + 8}
    raw_h = json.dumps({**header, "source": bad_offset_src}, separators=(",", ":")).encode()
    with pytest.raises(ValueError, match="does not match asset size"):
        decode_image_array(IMAGE_EDIT_MAGIC + struct.pack("<I", len(raw_h)) + raw_h)

    # Reject tampered envelope metadata (shape / asset_refs).
    bad_meta = {**image_array_meta(published_img), "shape": (1, 1, 1, 3)}
    with pytest.raises(ValueError, match="shape metadata does not match"):
        validate_image_encoded(wire_large, bad_meta)
    bad_refs_meta = {**image_array_meta(published_img), "asset_refs": []}
    with pytest.raises(ValueError, match="asset_refs metadata does not match"):
        validate_image_encoded(wire_large, bad_refs_meta)


def test_fingerprint_discriminates_parameters_order_and_semantics() -> None:
    pixels = make_asymmetric_image_batch(batch=4, height=16, width=20)
    base = edited_image_from_array(pixels)
    fp = image_array_fingerprint(IMAGE_TYPE)

    variants = [
        base.with_edit(resize_edit(10, 8, method="bilinear", kernel="torch", antialias=False)),
        base.with_edit(resize_edit(10, 8, method="bilinear", kernel="torch", antialias=True)),
        base.with_edit(resize_edit(10, 8, method="bicubic", kernel="torch", antialias=False)),
        base.with_edit(resize_edit(10, 8, method="bilinear", kernel="pyav", antialias=False)),
        base.with_edit(resize_edit(10, 8, method="bilinear", kernel="torch", fit="crop")),
        base.with_edits(
            [crop_edit(0, 0, 12, 12), resize_edit(8, 8, method="bilinear", kernel="torch")]
        ),
        base.with_edits(
            [resize_edit(12, 12, method="bilinear", kernel="torch"), crop_edit(0, 0, 8, 8)]
        ),
        base.with_edit(repeat_edit(2, order="whole_batch")),
        base.with_edit(repeat_edit(2, order="each_frame")),
        base.with_edit(select_range_edit(0, 4, 2)),
        base.with_edit(reverse_edit()),
    ]
    hashes = [fp(v) for v in variants]
    assert len(set(hashes)) == len(hashes), "distinct recipes produced a fingerprint collision"


# ---------------------------------------------------------------------------
# 2. Schema accepts_edits wire round-trip and opt-in consumer boundary
# ---------------------------------------------------------------------------


def test_accepts_edits_schema_wire_and_boundary_isolation() -> None:
    schema = NodeSchema(
        "test.optin",
        body=(
            Input("default_in", TypeExpr.concrete(IMAGE_TYPE)),
            Input("storage_in", TypeExpr.concrete(IMAGE_TYPE), accepts_storage=True),
            Input("edits_in", TypeExpr.concrete(IMAGE_TYPE), accepts_edits=True),
            Output("out", TypeExpr.concrete("STRING")),
        ),
    )
    wire = schema_to_wire(schema)
    restored = schema_from_wire(wire)
    assert restored.input("default_in").accepts_edits is False  # type: ignore[union-attr]
    assert restored.input("storage_in").accepts_edits is False  # type: ignore[union-attr]
    assert restored.input("storage_in").accepts_storage is True  # type: ignore[union-attr]
    assert restored.input("edits_in").accepts_edits is True  # type: ignore[union-attr]

    # In-process branching graph: legacy node mutates input; sibling branches stay intact.
    pixels = make_asymmetric_image_batch(batch=3, height=12, width=16)
    edited = edited_image_from_array(pixels, edits=[flip_edit(horizontal=True)])
    observed: dict[str, object] = {}

    class LegacyMutator(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "t.mutate",
                body=(
                    Input("img", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("s", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, img: Any) -> dict[str, object]:
            assert isinstance(img, np.ndarray)
            assert img.dtype == np.float32 and img.flags.writeable
            observed["legacy_sum"] = float(img.sum())
            img[:] = 0.0
            return {"s": "mutated"}

    class StorageOnly(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "t.storage",
                body=(
                    Input("img", TypeExpr.concrete(IMAGE_TYPE), accepts_storage=True),
                    Output("s", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, img: Any) -> dict[str, object]:
            assert isinstance(img, np.ndarray)
            assert img.dtype == np.uint8 and img.flags.writeable
            observed["storage_sum"] = int(img.sum())
            img[:] = 0
            return {"s": "storage"}

    class EditsAware(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "t.edits",
                body=(
                    Input("img", TypeExpr.concrete(IMAGE_TYPE), accepts_edits=True),
                    Input("plain", TypeExpr.concrete(IMAGE_TYPE), accepts_edits=True),
                    Output("s", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, img: Any, plain: np.ndarray) -> dict[str, object]:
            assert isinstance(img, EditedImage)
            assert plain.dtype == np.float32 and plain.flags.writeable
            np.testing.assert_allclose(plain, pixels.astype(np.float32) / 255)
            observed["edits_sum"] = float(materialize_media(img).sum())
            return {"s": "edits"}

    registry = TypeRegistry()
    register_core_types(registry)
    register_image_value_type(registry, IMAGE_TYPE)
    worker = InProcessWorker(
        {"t.mutate": LegacyMutator, "t.storage": StorageOnly, "t.edits": EditsAware},
        registry,
    )
    wrapped = registry.wrap(IMAGE_TYPE, edited)
    decodes = 0

    def decode(data: bytes) -> object:
        nonlocal decodes
        decodes += 1
        return decode_image_array(data)

    plain = registry.wrap(IMAGE_TYPE, pixels)
    encoded = EncodedPayload(IMAGE_TYPE, encode_image_array(pixels), decode)

    async def scenario() -> None:
        for node_type in ("t.mutate", "t.storage", "t.edits"):
            inputs = {"img": wrapped}
            if node_type == "t.edits":
                inputs["plain"] = Value(IMAGE_TYPE, plain.fingerprint, plain.meta, encoded)
            res = await worker.invoke(
                Invocation(
                    invocation_id=node_type,
                    node_id=node_type,
                    node_type=node_type,
                    inputs=inputs,
                    effective_schema=worker.schemas[node_type],
                )
            )
            assert res.error is None, res.error

    run_scenario(scenario())
    assert decodes == 1
    expected_f32 = float(materialize_media(edited).sum())
    expected_u8 = int(np.flip(pixels, axis=2).sum())
    assert observed["legacy_sum"] == pytest.approx(expected_f32)
    assert observed["storage_sum"] == expected_u8
    assert observed["edits_sum"] == pytest.approx(expected_f32)


def test_type_choice_accepts_edits_wire_and_worker_boundary() -> None:
    schema = NodeSchema(
        "test.typechoice_optin",
        body=(
            TypeChoice(
                "edits_in",
                variants=(
                    Variant("image", TypeExpr.concrete(IMAGE_TYPE)),
                    Variant("mask", TypeExpr.concrete(MASK_TYPE)),
                ),
                accepts_edits=True,
            ),
            TypeChoice(
                "default_in",
                variants=(Variant("image", TypeExpr.concrete(IMAGE_TYPE)),),
            ),
            Output("out", TypeExpr.concrete("STRING")),
        ),
    )
    restored = schema_from_wire(schema_to_wire(schema))
    effective = elaborate(
        restored,
        {},
        slot_variants={"edits_in": "image", "default_in": "image"},
    )
    assert effective.input("edits_in").accepts_edits is True  # type: ignore[union-attr]
    assert effective.input("default_in").accepts_edits is False  # type: ignore[union-attr]

    pixels = make_asymmetric_image_batch(batch=2, height=8, width=10)
    edited = edited_image_from_array(pixels, edits=[flip_edit(horizontal=True)])
    seen: dict[str, object] = {}

    class TypeChoiceConsumer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return schema

        @classmethod
        def execute(cls, edits_in: SlotValue, default_in: SlotValue) -> dict[str, object]:
            assert edits_in.variant == "image"
            assert isinstance(edits_in.value, EditedImage)
            assert default_in.variant == "image"
            assert isinstance(default_in.value, np.ndarray)
            assert default_in.value.dtype == np.float32 and default_in.value.flags.writeable
            seen["default_sum"] = float(default_in.value.sum())
            default_in.value[:] = 0.0
            seen["edits_sum"] = float(materialize_media(edits_in.value).sum())
            return {"out": "ok"}

    registry = TypeRegistry()
    register_core_types(registry)
    register_image_value_type(registry, IMAGE_TYPE)
    worker = InProcessWorker({"test.typechoice_optin": TypeChoiceConsumer}, registry)
    wrapped = registry.wrap(IMAGE_TYPE, edited)

    async def scenario() -> None:
        res = await worker.invoke(
            Invocation(
                invocation_id="tc",
                node_id="tc",
                node_type="test.typechoice_optin",
                inputs={"edits_in": wrapped, "default_in": wrapped},
                effective_schema=effective,
            )
        )
        assert res.error is None, res.error

    run_scenario(scenario())
    expected = float(materialize_media(edited).sum())
    assert seen["default_sum"] == pytest.approx(expected)
    assert seen["edits_sum"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 3. Shared-source residency accounting in MemoryLRUCache
# ---------------------------------------------------------------------------


def test_memory_cache_deduplicates_shared_source_ram_and_tracks_asset_refs(
    tmp_path: Path,
) -> None:
    registry = TypeRegistry()
    register_image_value_type(registry, IMAGE_TYPE)

    # 3a. In-memory shared source across 8 derived edits counts backing source ONCE.
    arr = np.zeros((4, 128, 128, 3), dtype=np.float32)  # 786,432 bytes
    source_bytes = arr.nbytes
    base = edited_image_from_array(arr, own=True)
    derived = [base.with_edit(crop_edit(i, 0, 64, 64)) for i in range(8)]

    cache = MemoryLRUCache(max_entries=64, max_bytes=16 * 1024 * 1024)

    async def scenario_in_mem() -> None:
        for i, item in enumerate(derived):
            await cache.put(CacheKey(f"k{i}"), {"image": registry.wrap(IMAGE_TYPE, item)})
        fp = cache.footprint("ram")
        recipe_sum = sum(item.recipe_ram_bytes() for item in derived)
        assert fp == source_bytes + recipe_sum
        assert fp < 2 * source_bytes  # Never 8 * source_bytes!

        # Evicting 7 of 8 frees only recipe overhead; source stays resident until the 8th leaves.
        for _ in range(7):
            await cache.shed(PressureSignal("ram", 1))
        assert cache.footprint("ram") == source_bytes + derived[7].recipe_ram_bytes()

        await cache.shed(PressureSignal("ram", 1))
        assert cache.footprint("ram") == 0

    run_scenario(scenario_in_mem())

    # 3b. Asset-backed EditedImage charges only recipe bytes in RAM and retains asset_refs for GC.
    vault = AssetVault(tmp_path / "vault")
    pub_src = publish_array_source(cast(ArrayPixelSource, base.source), resolver=vault, vault=vault)
    pub_img = EditedImage(source=pub_src, edits=(flip_edit(horizontal=True),))
    asset_cache = MemoryLRUCache(max_entries=16, max_bytes=1024 * 1024)

    async def scenario_asset() -> None:
        await asset_cache.put(CacheKey("asset-k"), {"image": registry.wrap(IMAGE_TYPE, pub_img)})
        assert asset_cache.footprint("ram") == pub_img.recipe_ram_bytes()
        assert asset_cache.footprint("ram") < 1024
        async with asset_cache.hold_asset_references(registry) as refs:
            assert cast(AssetRef, pub_src.asset).digest in refs

    run_scenario(scenario_asset())


# ---------------------------------------------------------------------------
# 4. Isolated workers, branching, producer exit, disk replay, cancellation,
#    and missing-source errors
# ---------------------------------------------------------------------------


@pytest.fixture
def media_pack_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname = "rmedia"\npublisher = "dinkster"\nnamespaces = ["rmedia"]\n'
        '[pack.entry]\nnodes = "recorded_media_nodes:NODES"\n'
        'types = "recorded_media_nodes:register_types"\n'
    )
    return manifest


def test_isolated_worker_branches_producer_exit_eviction_and_disk_replay(
    media_pack_manifest: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine_vault = AssetVault(tmp_path / "engine-vault")
    library_vault = AssetVault(tmp_path / "library-vault")
    scratch_a = tmp_path / "scratch-a"
    scratch_b = tmp_path / "scratch-b"
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(library_vault.root))
    monkeypatch.setenv("DINKSTER_TEMPORARY_VAULT", str(engine_vault.root))

    registry = TypeRegistry()
    register_core_types(registry)
    register_image_value_type(registry, IMAGE_TYPE, engine_vault)
    register_mask_value_type(registry, MASK_TYPE, engine_vault)

    memory = MemoryLRUCache(max_entries=128, max_bytes=64 * 1024 * 1024)
    disk = DiskCacheStore(tmp_path / "disk-cache", registry)

    # Expected eager results for verification.
    raw_pixels = make_asymmetric_image_batch(batch=5, height=128, width=160)
    branch_flip_h = apply_media_edits_eager(
        raw_pixels, [crop_edit(10, 12, 64, 48), flip_edit(horizontal=True, vertical=False)]
    )
    branch_flip_v = apply_media_edits_eager(
        raw_pixels, [crop_edit(10, 12, 64, 48), flip_edit(horizontal=False, vertical=True)]
    )
    branch_rot = apply_media_edits_eager(raw_pixels, [crop_edit(10, 12, 64, 48), rotate_90_edit(1)])
    raw_mask = make_asymmetric_mask_batch(batch=5, height=128, width=160)
    cropped_mask = apply_media_edits_eager(raw_mask, [crop_edit(8, 8, 40, 32)], is_mask=True)

    def make_graph(flip_horizontal: bool, flip_vertical: bool) -> Graph:
        return Graph(
            nodes={
                "prod": GraphNode(
                    "rmedia.produce_image", {"batch": 5, "height": 128, "width": 160}
                ),
                "crop": GraphNode(
                    "rmedia.crop_image",
                    {"image": Link("prod", "image"), "x": 10, "y": 12, "width": 64, "height": 48},
                ),
                "b_flip": GraphNode(
                    "rmedia.flip_image",
                    {
                        "image": Link("crop", "image"),
                        "horizontal": flip_horizontal,
                        "vertical": flip_vertical,
                    },
                ),
                "b_rot": GraphNode(
                    "rmedia.rotate_image",
                    {"image": Link("crop", "image"), "clockwise": 1},
                ),
                "cons_flip": GraphNode(
                    "rmedia.legacy_mutate_image",
                    {"image": Link("b_flip", "image")},
                ),
                "cons_rot": GraphNode(
                    "rmedia.legacy_mutate_image",
                    {"image": Link("b_rot", "image")},
                ),
                "cons_storage": GraphNode(
                    "rmedia.storage_only_image",
                    {"image": Link("crop", "image")},
                ),
                "prod_m": GraphNode(
                    "rmedia.produce_mask", {"batch": 5, "height": 128, "width": 160}
                ),
                "crop_m": GraphNode(
                    "rmedia.crop_mask",
                    {"mask": Link("prod_m", "mask"), "x": 8, "y": 8, "width": 40, "height": 32},
                ),
                "cons_m": GraphNode(
                    "rmedia.legacy_read_mask",
                    {"mask": Link("crop_m", "mask")},
                ),
            }
        )

    schemas = {cls.define_schema().node_type: cls.define_schema() for cls in RECORDED_MEDIA_NODES}

    targets = (
        "prod",
        "crop",
        "b_flip",
        "b_rot",
        "cons_flip",
        "cons_rot",
        "cons_storage",
        "prod_m",
        "cons_m",
    )

    async def scenario() -> None:
        worker_a = IsolatedWorker(
            media_pack_manifest,
            registry,
            shm_threshold=64,
            extra_env={
                "PYTHONPATH": str(Path(__file__).parent),
                "DINKSTER_PACK_SCRATCH": str(scratch_a),
            },
        )
        await worker_a.start()
        try:
            layered_a = LayeredCache(memory, disk)
            engine = Engine(schemas=schemas, registry=registry, worker=worker_a, cache=layered_a)
            run1 = await engine.run(make_graph(True, False), targets)
            assert array_digest_summary(branch_flip_h) != array_digest_summary(branch_flip_v)
            assert run1.outputs["cons_flip"]["summary"].resolve() == array_digest_summary(
                branch_flip_h
            )
            assert run1.outputs["cons_rot"]["summary"].resolve() == array_digest_summary(branch_rot)
            expected_u8_crop = raw_pixels[:, 12:60, 10:74, :]
            assert run1.outputs["cons_storage"]["summary"].resolve() == array_digest_summary(
                expected_u8_crop
            )
            assert run1.outputs["cons_m"]["summary"].resolve() == array_digest_summary(cropped_mask)

            # Wire payloads for edit outputs are tiny v2 descriptors, NOT dense 300 KiB arrays!
            for nid, port in (
                ("prod", "image"),
                ("crop", "image"),
                ("b_flip", "image"),
                ("prod_m", "mask"),
            ):
                val: Value = run1.outputs[nid][port]
                assert val.meta.get("codec_version") == 2
                assert len(cast(list[object], val.meta.get("asset_refs"))) == 1
                assert isinstance(val.payload, EncodedPayload)
                assert val.payload.size < 2048

            # Only 2 backing .npy assets were published (1 image source + 1 mask source)!
            adopted_digests = set(engine_vault.digests())
            assert len(adopted_digests) == 2

            # Run 2: change ONLY the flip branch; prod, crop, b_rot, cons_rot, mask stay cached!
            run2 = await engine.run(make_graph(False, True), targets)
            assert "prod" in run2.cached
            assert "crop" in run2.cached
            assert "b_rot" in run2.cached
            assert "cons_rot" in run2.cached
            assert "cons_m" in run2.cached
            assert "b_flip" not in run2.cached
            assert run2.outputs["cons_flip"]["summary"].resolve() == array_digest_summary(
                branch_flip_v
            )
            assert run2.outputs["cons_rot"]["summary"].resolve() == array_digest_summary(branch_rot)
            # Still only 2 backing assets published.
            assert set(engine_vault.digests()) == adopted_digests
        finally:
            await worker_a.close()

        # Producer process has EXITED; now destroy its scratch directory too!
        if scratch_a.exists():
            shutil.rmtree(scratch_a)

        # Evict memory cache completely and verify DiskCacheStore retains asset_refs for GC!
        memory.clear()
        with disk.hold_asset_references() as disk_refs:
            assert adopted_digests <= disk_refs

        # Start a brand new isolated worker process and replay from DiskCacheStore + engine vault!
        worker_b = IsolatedWorker(
            media_pack_manifest,
            registry,
            shm_threshold=64,
            extra_env={
                "PYTHONPATH": str(Path(__file__).parent),
                "DINKSTER_PACK_SCRATCH": str(scratch_b),
            },
        )
        await worker_b.start()
        try:
            fresh_memory = MemoryLRUCache(max_entries=128, max_bytes=64 * 1024 * 1024)
            layered_b = LayeredCache(fresh_memory, disk)
            engine_b = Engine(schemas=schemas, registry=registry, worker=worker_b, cache=layered_b)

            # Replay run2 completely from disk cache (zero re-execution!).
            run3 = await engine_b.run(make_graph(False, True), targets)
            assert "prod" in run3.cached
            assert "crop" in run3.cached
            assert "cons_flip" in run3.cached
            assert run3.outputs["cons_flip"]["summary"].resolve() == array_digest_summary(
                branch_flip_v
            )

            # Run a NEW edit branch (flip both H+V) in worker_b using cached crop from worker_a!
            run4 = await engine_b.run(make_graph(True, True), targets)
            assert "prod" in run4.cached
            assert "crop" in run4.cached
            assert "b_flip" not in run4.cached
            expected_hv = apply_media_edits_eager(
                raw_pixels, [crop_edit(10, 12, 64, 48), flip_edit(horizontal=True, vertical=True)]
            )
            assert run4.outputs["cons_flip"]["summary"].resolve() == array_digest_summary(
                expected_hv
            )

            # In-flight cancellation: cancel only after an uncached isolated-worker invocation
            # has entered execution, and verify open readers + subsequent runs remain intact.
            invoked = asyncio.Event()
            release = asyncio.Event()
            orig_invoke = worker_b.invoke

            async def gated_invoke(invocation: Invocation, *args: Any, **kwargs: Any) -> Any:
                if invocation.node_id == "cons_flip":
                    invoked.set()
                    await release.wait()
                return await orig_invoke(invocation, *args, **kwargs)

            monkeypatch.setattr(worker_b, "invoke", gated_invoke)
            cancel_task = asyncio.create_task(engine_b.run(make_graph(False, False), targets))
            await asyncio.wait_for(invoked.wait(), timeout=15.0)
            cancel_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancel_task
            monkeypatch.setattr(worker_b, "invoke", orig_invoke)

            # Also verify a cancelled MediaWindowReader closes cleanly without harming siblings.
            crop_edited = cast(EditedImage, run4.outputs["crop"]["image"].resolve())
            with pytest.raises(asyncio.CancelledError):
                with crop_edited.open_window() as reader:
                    _ = reader.read(0, 1)
                    raise asyncio.CancelledError
            expected_unflipped = apply_media_edits_eager(
                raw_pixels,
                [crop_edit(10, 12, 64, 48), flip_edit(horizontal=False, vertical=False)],
            )
            run5 = await engine_b.run(make_graph(False, False), targets)
            assert run5.outputs["cons_flip"]["summary"].resolve() == array_digest_summary(
                expected_unflipped
            )
            np.testing.assert_array_equal(
                materialize_media(crop_edited),
                apply_media_edits_eager(raw_pixels, [crop_edit(10, 12, 64, 48)]),
            )
        finally:
            await worker_b.close()

    run_scenario(scenario())


def test_remote_worker_stages_edited_image_and_mask_across_boundary(
    media_pack_manifest: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine_vault = AssetVault(tmp_path / "engine-vault")
    library_vault = AssetVault(tmp_path / "library-vault")
    remote_vault = tmp_path / "remote-vault"
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(library_vault.root))
    monkeypatch.setenv("DINKSTER_TEMPORARY_VAULT", str(engine_vault.root))

    registry = TypeRegistry()
    register_core_types(registry)
    register_image_value_type(registry, IMAGE_TYPE, engine_vault)
    register_mask_value_type(registry, MASK_TYPE, engine_vault)
    transfer_store = BudgetedDiskCAS(tmp_path / "transfer-store")

    raw_pixels = make_asymmetric_image_batch(batch=5, height=128, width=160)
    expected = apply_media_edits_eager(
        raw_pixels,
        [crop_edit(10, 12, 64, 48), flip_edit(horizontal=True, vertical=False)],
    )
    raw_mask = make_asymmetric_mask_batch(batch=5, height=128, width=160)
    expected_mask = apply_media_edits_eager(raw_mask, [crop_edit(8, 8, 40, 32)], is_mask=True)

    schemas = {cls.define_schema().node_type: cls.define_schema() for cls in RECORDED_MEDIA_NODES}
    graph = Graph(
        nodes={
            "prod": GraphNode("rmedia.produce_image", {"batch": 5, "height": 128, "width": 160}),
            "crop": GraphNode(
                "rmedia.crop_image",
                {"image": Link("prod", "image"), "x": 10, "y": 12, "width": 64, "height": 48},
            ),
            "flip": GraphNode(
                "rmedia.flip_image",
                {"image": Link("crop", "image"), "horizontal": True, "vertical": False},
            ),
            "prod_m": GraphNode("rmedia.produce_mask", {"batch": 5, "height": 128, "width": 160}),
            "crop_m": GraphNode(
                "rmedia.crop_mask",
                {"mask": Link("prod_m", "mask"), "x": 8, "y": 8, "width": 40, "height": 32},
            ),
        }
    )

    async def scenario() -> None:
        proc, host, port = await start_service(
            media_pack_manifest,
            tmp_path,
            "--asset-vault",
            str(remote_vault),
            "--value-store",
            str(tmp_path / "daemon-store"),
        )
        worker = RemoteWorker(
            host,
            port,
            TOKEN,
            registry,
            name="rmedia-remote",
            value_store=transfer_store,
        )
        try:
            await worker.start()
            remote_cache = MemoryLRUCache(max_entries=64, max_bytes=32 * 1024 * 1024)
            engine = Engine(schemas=schemas, registry=registry, worker=worker, cache=remote_cache)
            res = await engine.run(graph, ("flip", "crop_m"))
            img_val = res.outputs["flip"]["image"]
            mask_val = res.outputs["crop_m"]["mask"]
            assert img_val.meta.get("codec_version") == 2
            assert mask_val.meta.get("codec_version") == 2
            assert isinstance(img_val.payload, EncodedPayload)
            assert isinstance(mask_val.payload, EncodedPayload)
            assert img_val.payload.size < 2048
            assert mask_val.payload.size < 2048
        finally:
            await worker.close()
            await stop_service(proc)

        # Remove remote worker vault and transient transfer store, then materialize locally!
        if remote_vault.exists():
            shutil.rmtree(remote_vault)
        shutil.rmtree(transfer_store.root)

        img_edited = img_val.resolve()
        mask_edited = mask_val.resolve()
        assert isinstance(img_edited, EditedImage)
        assert isinstance(mask_edited, EditedMask)
        np.testing.assert_array_equal(materialize_media(img_edited), expected)
        np.testing.assert_array_equal(materialize_media(mask_edited), expected_mask)

    run_scenario(scenario())


def test_missing_or_unbound_source_fails_loudly(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    empty_vault = AssetVault(tmp_path / "empty-vault")
    pixels = make_asymmetric_image_batch(batch=3, height=128, width=160)
    src = publish_array_source(
        ArrayPixelSource.from_array(pixels, is_mask=False, own=True),
        resolver=vault,
        vault=vault,
    )
    edited = EditedImage(source=src, edits=(crop_edit(0, 0, 32, 32),))
    wire = encode_image_array(edited)

    # Unbound decoded value cannot materialize without a resolver.
    unbound = cast(EditedImage, decode_image_array(wire))
    with pytest.raises(ValueError, match="no local asset binding"):
        materialize_media(unbound)

    # Bound to a vault missing the backing asset (e.g. failed remote staging) fails loudly.
    missing = cast(EditedImage, bind_image_value(unbound, resolver=empty_vault))
    with pytest.raises((AssetError, FileNotFoundError, OSError, ValueError)):
        materialize_media(missing)

    # Mask missing source fails loudly too.
    m_pixels = make_asymmetric_mask_batch(batch=3, height=128, width=160)
    m_src = publish_array_source(
        ArrayPixelSource.from_array(m_pixels, is_mask=True, own=True),
        resolver=vault,
        vault=vault,
    )
    m_edited = EditedMask(source=m_src, edits=(crop_edit(0, 0, 32, 32),))
    m_unbound = cast(EditedMask, decode_mask_array(encode_image_array(m_edited)))
    m_missing = cast(EditedMask, bind_mask_value(m_unbound, resolver=empty_vault))
    with pytest.raises((AssetError, FileNotFoundError, OSError, ValueError)):
        materialize_media(m_missing)
