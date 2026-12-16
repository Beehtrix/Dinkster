"""Deterministic ImageDocument rendering, cache provenance, and server contracts."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetError, AssetRef, AssetVault, LibraryStore, digest_bytes
from dinkster_image_document import (
    RENDERER_CONTRACT,
    decode_document,
    parse_selector,
    render_document,
)
from dinkster_server.auth import LOCAL_PRINCIPAL, PRINCIPAL_KEY
from dinkster_server.library import ServerLibrary, add_library_routes
from dinkster_server.preflight import asset_preflight
from dinkster_server.routes.assets import DigestParams, ImageScopeQuery, RenderBody
from PIL import Image

from tests.async_scenarios import run_scenario

MEDIA_TYPE = "application/vnd.dinkster.image-document+json"
IDENTITY = {"a": 1_000_000, "b": 0, "c": 0, "d": 1_000_000, "tx": 0, "ty": 0}


def _png(pixels: list[list[tuple[int, int, int, int]]]) -> bytes:
    output = BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8), "RGBA").save(output, "PNG")
    return output.getvalue()


def _resource(resource_id: str, data: bytes, width: int, height: int) -> dict[str, object]:
    return {
        "id": resource_id,
        "kind": "raster",
        "digest": digest_bytes(data),
        "byteSize": len(data),
        "mediaType": "image/png",
        "width": width,
        "height": height,
        "colorSpace": "srgb",
        "channelDepth": 8,
        "alphaMode": "straight",
    }


def _layer(
    layer_id: str,
    resource_id: str,
    width: int,
    height: int,
    *,
    blend: str = "normal",
    opacity: int = 65_535,
    transform: dict[str, int] | None = None,
    mask_ids: list[str] | None = None,
    clipping: str = "none",
) -> dict[str, object]:
    return {
        "id": layer_id,
        "kind": "raster",
        "name": layer_id,
        "visible": True,
        "opacity": opacity,
        "transform": transform or IDENTITY,
        "blendMode": blend,
        "clipping": clipping,
        "maskIds": mask_ids or [],
        "resourceId": resource_id,
        "sourceRect": {"x": 0, "y": 0, "width": width, "height": height},
    }


def _document(
    width: int,
    height: int,
    layers: dict[str, dict[str, object]],
    resources: dict[str, dict[str, object]],
    roots: list[str],
    *,
    masks: dict[str, dict[str, object]] | None = None,
    next_ordinal: int = 4,
) -> dict[str, object]:
    return {
        "format": "dinkster-image",
        "formatVersion": 2,
        "lineage": "render-test",
        "canvas": {
            "width": width,
            "height": height,
            "colorSpace": "srgb",
            "channelDepth": 8,
            "compositing": "premultiplied-alpha",
        },
        "allocation": {"nextOrdinal": next_ordinal},
        "rootLayerIds": roots,
        "layers": layers,
        "masks": masks or {},
        "resources": resources,
    }


def _canonical(document: dict[str, object]) -> bytes:
    return json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _decoded_png(data: bytes) -> np.ndarray:
    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("RGBA"))


def _render(document: dict[str, object], resources: dict[str, bytes], selector: str = "composite"):
    parsed = decode_document(_canonical(document))
    by_digest = {digest_bytes(data): data for data in resources.values()}
    return render_document(parsed, by_digest.__getitem__, parse_selector(selector))


def test_reference_render_is_byte_stable_and_identity_preserving() -> None:
    source = _png([[(255, 0, 0, 255), (0, 255, 0, 128)]])
    document = _document(
        2,
        1,
        {"l1": _layer("l1", "r0", 2, 1)},
        {"r0": _resource("r0", source, 2, 1)},
        ["l1"],
        next_ordinal=2,
    )
    first = _render(document, {"r0": source})
    second = _render(document, {"r0": source})
    assert first.png == second.png
    assert digest_bytes(first.png) == (
        "blake3:2a5bb8dce85d085838350fa7541ec9d1e0f582b06e92b8009a78a2e2eaa67f22"
    )
    assert _decoded_png(first.png).tolist() == [[[255, 0, 0, 255], [0, 255, 0, 128]]]


@pytest.mark.parametrize(
    ("blend", "expected"),
    [
        ("normal", (200, 100, 50, 255)),
        ("multiply", (78, 59, 39, 255)),
        ("screen", (222, 191, 211, 255)),
        ("overlay", (157, 127, 167, 255)),
        ("darken", (100, 100, 50, 255)),
        ("lighten", (200, 150, 200, 255)),
    ],
)
def test_reference_blend_modes(blend: str, expected: tuple[int, int, int, int]) -> None:
    backdrop = _png([[(100, 150, 200, 255)]])
    source = _png([[(200, 100, 50, 255)]])
    document = _document(
        1,
        1,
        {
            "l2": _layer("l2", "r0", 1, 1),
            "l3": _layer("l3", "r1", 1, 1, blend=blend),
        },
        {
            "r0": _resource("r0", backdrop, 1, 1),
            "r1": _resource("r1", source, 1, 1),
        },
        ["l2", "l3"],
    )
    rendered = _render(document, {"r0": backdrop, "r1": source})
    assert tuple(_decoded_png(rendered.png)[0, 0]) == expected


def test_masks_transforms_and_selectors_have_closed_semantics() -> None:
    source = _png([[(255, 0, 0, 255), (255, 0, 0, 255)]])
    mask_data = _png([[(0, 0, 0, 0), (255, 255, 255, 128)]])
    mask = {
        "id": "m3",
        "kind": "raster",
        "ownerLayerId": "l2",
        "enabled": True,
        "invert": False,
        "opacity": 65_535,
        "transform": IDENTITY,
        "combineMode": "multiply",
        "channel": "alpha",
        "resourceId": "r1",
        "sourceRect": {"x": 0, "y": 0, "width": 2, "height": 1},
    }
    document = _document(
        2,
        1,
        {"l2": _layer("l2", "r0", 2, 1, mask_ids=["m3"])},
        {
            "r0": _resource("r0", source, 2, 1),
            "r1": _resource("r1", mask_data, 2, 1),
        },
        ["l2"],
        masks={"m3": mask},
    )
    resources = {"r0": source, "r1": mask_data}
    composite = _render(document, resources)
    assert _decoded_png(composite.png).tolist() == [[[0, 0, 0, 0], [255, 0, 0, 128]]]
    selected = _render(document, resources, "mask:m3")
    assert _decoded_png(selected.png).tolist() == [[[0, 0, 0, 255], [128, 128, 128, 255]]]
    with pytest.raises(ValueError, match="selected layer"):
        _render(document, resources, "layer:missing")


def test_affine_translation_and_clipping_use_deterministic_pixel_centers() -> None:
    base = _png([[(255, 0, 0, 255), (0, 0, 0, 0)]])
    top = _png([[(0, 255, 0, 255), (0, 255, 0, 255)]])
    document = _document(
        2,
        1,
        {
            "l2": _layer(
                "l2",
                "r0",
                2,
                1,
                transform={**IDENTITY, "tx": 1_000_000},
            ),
            "l3": _layer("l3", "r1", 2, 1, clipping="clip-to-previous"),
        },
        {
            "r0": _resource("r0", base, 2, 1),
            "r1": _resource("r1", top, 2, 1),
        },
        ["l2", "l3"],
    )
    rendered = _render(document, {"r0": base, "r1": top})
    assert _decoded_png(rendered.png).tolist() == [[[0, 0, 0, 0], [0, 255, 0, 255]]]


def test_group_layers_render_children_before_applying_the_group_transform() -> None:
    source = _png([[(255, 0, 0, 255)]])
    group = {
        "id": "l2",
        "kind": "group",
        "name": "group",
        "visible": True,
        "opacity": 65_535,
        "transform": {**IDENTITY, "tx": 1_000_000},
        "blendMode": "normal",
        "clipping": "none",
        "maskIds": [],
        "childLayerIds": ["l1"],
    }
    document = _document(
        2,
        1,
        {"l1": _layer("l1", "r0", 1, 1), "l2": group},
        {"r0": _resource("r0", source, 1, 1)},
        ["l2"],
        next_ordinal=3,
    )
    rendered = _render(document, {"r0": source})
    assert _decoded_png(rendered.png).tolist() == [[[0, 0, 0, 0], [255, 0, 0, 255]]]


def test_sampling_coordinates_stay_64_bit_above_windows_int32_boundary() -> None:
    pixels = [[(index % 256, 0, 0, 255) for index in range(1_074)]]
    source = _png(pixels)
    document = _document(
        1_074,
        1,
        {"l1": _layer("l1", "r0", 1_074, 1)},
        {"r0": _resource("r0", source, 1_074, 1)},
        ["l1"],
        next_ordinal=2,
    )
    rendered = _render(document, {"r0": source})
    assert np.array_equal(_decoded_png(rendered.png), np.asarray(pixels, dtype=np.uint8))


def test_reference_profile_decodes_premultiplied_resource_files() -> None:
    source = _png([[(128, 0, 0, 128)]])
    resource = _resource("r0", source, 1, 1)
    resource["alphaMode"] = "premultiplied"
    document = _document(
        1,
        1,
        {"l1": _layer("l1", "r0", 1, 1)},
        {"r0": resource},
        ["l1"],
        next_ordinal=2,
    )
    rendered = _render(document, {"r0": source})
    assert _decoded_png(rendered.png).tolist() == [[[255, 0, 0, 128]]]


def test_reference_profile_rejects_canvas_work_and_resource_admission_excesses() -> None:
    source = _png([[(255, 0, 0, 255)]])
    resource = _resource("r0", source, 1, 1)
    oversized_canvas = _document(
        4_096,
        1_025,
        {"l1": _layer("l1", "r0", 1, 1)},
        {"r0": resource},
        ["l1"],
        next_ordinal=2,
    )
    with pytest.raises(ValueError, match="canvas exceeds"):
        _render(oversized_canvas, {"r0": source})

    layers = {f"l{ordinal}": _layer(f"l{ordinal}", "r0", 1, 1) for ordinal in range(1, 18)}
    oversized_work = _document(
        2_048,
        2_048,
        layers,
        {"r0": resource},
        list(layers),
        next_ordinal=18,
    )
    with pytest.raises(ValueError, match="work limit"):
        _render(oversized_work, {"r0": source})

    oversized_resource = _document(
        1,
        1,
        {"l1": _layer("l1", "r0", 1, 1)},
        {"r0": {**resource, "byteSize": 512 * 1024 * 1024}},
        ["l1"],
        next_ordinal=2,
    )
    with pytest.raises(ValueError, match="memory limit"):
        _render(oversized_resource, {"r0": source})


async def _client(tmp_path: Path) -> tuple[TestClient, ServerLibrary]:
    @web.middleware
    async def local_principal(request: web.Request, handler):  # type: ignore[no-untyped-def]
        request[PRINCIPAL_KEY] = LOCAL_PRINCIPAL
        return await handler(request)

    library = ServerLibrary(
        vault=AssetVault(tmp_path / "vault"),
        store=LibraryStore(tmp_path / "library.sqlite"),
    )
    app = web.Application(middlewares=[local_principal])
    add_library_routes(app, library)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, library


def test_render_endpoint_persists_output_and_provenance_cache(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await _client(tmp_path)
        source = _png([[(12, 34, 56, 255)]])
        try:
            upload = await client.post(
                "/api/assets/media?scope=local&kind=media/image&name=source.png",
                data=source,
                headers={"Content-Type": "image/png"},
            )
            source_digest = (await upload.json())["asset"]["digest"]
            document = _document(
                1,
                1,
                {"l1": _layer("l1", "r0", 1, 1)},
                {"r0": {**_resource("r0", source, 1, 1), "digest": source_digest}},
                ["l1"],
                next_ordinal=2,
            )
            body = _canonical(document)
            document_digest = digest_bytes(body)
            adopted = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert adopted.status == 201, await adopted.text()
            rendered = await client.post(
                f"/api/assets/{document_digest}/render?scope=local",
                json={"selector": "composite"},
            )
            assert rendered.status == 201, await rendered.text()
            first = await rendered.json()
            assert first["cached"] is False
            assert first["provenance"]["documentDigest"] == document_digest
            assert first["provenance"]["selector"] == "composite"
            assert first["provenance"]["rendererContract"] == RENDERER_CONTRACT
            output = await client.get(f"/api/assets/{first['asset']['digest']}")
            assert output.status == 200
            assert digest_bytes(await output.read()) == first["asset"]["digest"]
            with library.store.hold_asset_references() as roots:
                assert roots == {source_digest, document_digest, first["asset"]["digest"]}
            with sqlite3.connect(tmp_path / "library.sqlite") as connection:
                connection.execute("UPDATE asset_derivations SET asset_digests = NULL")
            with pytest.raises(AssetError, match="unavailable"):
                with library.store.hold_asset_references():
                    pytest.fail("a legacy cached render was assumed reference-free")
            repeated = await client.post(
                f"/api/assets/{document_digest}/render?scope=local",
                json={"selector": "composite"},
            )
            assert repeated.status == 200
            second = await repeated.json()
            assert second["cached"] is True
            assert second["asset"] == first["asset"]
            assert library.store.get_derivation(first["cacheKey"]) == first["provenance"]
            with library.store.hold_asset_references() as roots:
                assert roots == {source_digest, document_digest, first["asset"]["digest"]}
            other_upload = await client.post(
                "/api/assets/media?scope=other&kind=media/image&name=source.png",
                data=source,
                headers={"Content-Type": "image/png"},
            )
            assert other_upload.status == 201
            for headers in ({}, {"If-None-Match": f'"{document_digest}"'}):
                dependencies = await client.get(
                    f"/api/assets/{document_digest}/dependencies?scope=other", headers=headers
                )
                assert dependencies.status == 404
            wrong_scope = await client.post(
                f"/api/assets/{document_digest}/render?scope=other",
                json={"selector": "composite"},
            )
            assert wrong_scope.status == 404
            denied_output = await client.get(f"/api/assets/{first['asset']['digest']}?scope=other")
            assert denied_output.status == 404
            other_adoption = await client.post(
                "/api/assets/image-document?scope=other",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert other_adoption.status == 201
            dependencies = await client.get(
                f"/api/assets/{document_digest}/dependencies?scope=other"
            )
            assert dependencies.status == 200
            assert (await dependencies.json())["dependencies"] == (await other_adoption.json())[
                "dependencies"
            ]
            other_render = await client.post(
                f"/api/assets/{document_digest}/render?scope=other", json={}
            )
            assert other_render.status == 200
            assert (await other_render.json())["asset"] == first["asset"]
            granted_output = await client.get(f"/api/assets/{first['asset']['digest']}?scope=other")
            assert granted_output.status == 200
            assert digest_bytes(await granted_output.read()) == first["asset"]["digest"]
            with sqlite3.connect(tmp_path / "library.sqlite") as connection:
                connection.execute("UPDATE asset_derivations SET asset_digests = 'broken'")
            corrupt = await client.post(
                f"/api/assets/{document_digest}/render?scope=local", json={}
            )
            assert corrupt.status == 503
            library.vault.delete(document_digest)
            missing_parent = await client.get(
                f"/api/assets/{document_digest}/dependencies?scope=local",
                headers={"If-None-Match": f'"{document_digest}"'},
            )
            assert missing_parent.status == 404
            missing_render = await client.post(
                f"/api/assets/{document_digest}/render?scope=local", json={}
            )
            assert missing_render.status == 404
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("stage", ["render", "cached"])
@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
def test_http_render_retains_produced_vault_until_work_settles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, stage: str
) -> None:
    import threading
    from contextlib import closing

    from aiohttp import ClientConnectionError, ClientResponse
    from dinkster_assets.produced import ProducedAssetInventory
    from dinkster_assets.scratch import claim_inactive_produced_vault, hold_produced_vault
    from dinkster_image_document import InvalidDocument
    from dinkster_server import image_document as endpoint
    from dinkster_values import EncodedPayload, Value, ValueMeta
    from dinkster_workers.produced_assets import ProducedAssetAuthority

    async def scenario() -> None:
        entered, release = threading.Event(), threading.Event()
        finished = asyncio.Event()
        handlers: list[asyncio.Task[object]] = []
        original_handler = endpoint.handle_render

        async def handler(
            request: web.Request, params: DigestParams, query: ImageScopeQuery, body: RenderBody
        ) -> web.Response:
            task = asyncio.current_task()
            assert task is not None
            handlers.append(task)
            try:
                return await original_handler(request, params, query, body)
            finally:
                finished.set()

        def pause() -> None:
            entered.set()
            assert release.wait(10)
            if outcome == "error":
                raise InvalidDocument("render refused")

        def render(*args):  # type: ignore[no-untyped-def]
            if stage == "render":
                pause()
            return render_document(*args)

        monkeypatch.setattr(endpoint, "handle_render", handler)
        monkeypatch.setattr(endpoint, "render_document", render)
        client, library = await _client(tmp_path)
        response_task: asyncio.Task[ClientResponse] | None = None
        source = _png([[(17, 83, 190, 255)]])
        try:
            uploaded = await client.post(
                "/api/assets/media?scope=local&kind=media/image&name=source.png",
                data=source,
                headers={"Content-Type": "image/png"},
            )
            assert uploaded.status == 201
            document = _canonical(
                _document(
                    1,
                    1,
                    {"l1": _layer("l1", "r0", 1, 1)},
                    {"r0": _resource("r0", source, 1, 1)},
                    ["l1"],
                    next_ordinal=2,
                )
            )
            digest = digest_bytes(document)
            producer = AssetVault(tmp_path / "producer")
            with producer.writer(digest) as writer:
                writer.write(document)
                writer.commit()
            ref = AssetRef(digest, "document.json", len(document), media_type=MEDIA_TYPE)
            value = Value(
                "declared.document",
                digest,
                ValueMeta({"asset_refs": [ref.to_wire()]}),
                EncodedPayload("declared.document", b"opaque", None),
            )
            with closing(hold_produced_vault(library.vault.root)):
                ProducedAssetAuthority(library.vault, source=producer).capture({"out": value})
            assert ProducedAssetInventory(library.vault.root).entries()[0].digest == digest
            adopted = await client.post(
                "/api/assets/image-document?scope=local",
                data=document,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert adopted.status == 201
            if stage == "cached":
                warm = await client.post(f"/api/assets/{digest}/render?scope=local", json={})
                assert warm.status == 201
                finished.clear()
                handlers.clear()
                original_put = library.store.put_derivation

                def put_derivation(*args, **kwargs):  # type: ignore[no-untyped-def]
                    pause()
                    return original_put(*args, **kwargs)

                monkeypatch.setattr(library.store, "put_derivation", put_derivation)
            response_task = asyncio.create_task(
                client.post(f"/api/assets/{digest}/render?scope=local", json={})
            )
            assert await asyncio.to_thread(entered.wait, 10)
            with claim_inactive_produced_vault(library.vault.root) as inactive:
                assert not inactive
            if outcome == "cancel":
                for _ in range(2):
                    handlers[0].cancel()
                    checkpoint = asyncio.Event()
                    asyncio.get_running_loop().call_soon(checkpoint.set)
                    await checkpoint.wait()
                    assert not finished.is_set()
                    with claim_inactive_produced_vault(library.vault.root) as inactive:
                        assert not inactive
            release.set()
            await asyncio.wait_for(finished.wait(), 10)
            with claim_inactive_produced_vault(library.vault.root) as inactive:
                assert inactive
            if outcome == "cancel":
                with pytest.raises(ClientConnectionError):
                    await response_task
            else:
                response = await response_task
                expected = 201 if stage == "render" else 200
                assert response.status == (expected if outcome == "success" else 400)
                if outcome == "success":
                    result = await response.json()
                    output = await client.get(f"/api/assets/{result['asset']['digest']}")
                    with Image.open(BytesIO(await output.read())) as image:
                        assert image.convert("RGBA").getpixel((0, 0)) == (17, 83, 190, 255)
                    with library.store.hold_asset_references() as roots:
                        assert {digest, digest_bytes(source), result["asset"]["digest"]} <= roots
            document_path = library.vault.resolve(digest)
            assert document_path is not None and document_path.read_bytes() == document
        finally:
            release.set()
            if response_task is not None:
                await asyncio.gather(response_task, return_exceptions=True)
            await client.close()

    asyncio.run(scenario())


def test_preflight_expands_trusted_document_dependencies(tmp_path: Path) -> None:
    document_bytes = b"trusted document"
    document_digest = digest_bytes(document_bytes)
    child_digest = digest_bytes(b"missing raster")
    library = ServerLibrary(
        vault=AssetVault(tmp_path / "vault"),
        store=LibraryStore(tmp_path / "library.sqlite"),
    )
    try:
        with library.vault.writer(document_digest) as writer:
            writer.write(document_bytes)
            writer.commit()
        library.store.grant_asset("local", document_digest, document_bytes)
        library.store.put_dependencies(
            document_digest,
            [{"resourceId": "r0", "digest": child_digest}],
        )
        plan = asset_preflight(library, {document_digest: "Document"}, set(), {})
        assert [entry["digest"] for entry in plan] == [child_digest]
        assert plan[0]["name"] == "r0"
    finally:
        library.store.close()


def test_v2_render_api_and_flatten_are_pixel_identical(tmp_path: Path) -> None:
    from dinkster_image_document.document import append_raster, empty_document, flatten, raster_png

    async def scenario() -> None:
        client, _ = await _client(tmp_path)
        document = append_raster(
            empty_document(2, 1),
            raster_png(np.array([[[1, 0, 0, 1], [0, 1, 0, 0.5]]], dtype=np.float32)),
        )
        try:
            adopted = await client.post(
                "/api/assets/image-document?scope=local",
                data=document.data,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert adopted.status == 201, await adopted.text()
            rendered = await client.post(
                f"/api/assets/{digest_bytes(document.data)}/render?scope=local",
                json={"selector": "composite"},
            )
            assert rendered.status == 201, await rendered.text()
            result = await rendered.json()
            response = await client.get(f"/api/assets/{result['asset']['digest']}")
            assert response.status == 200
            data = await response.read()
            assert data == document.render().png
            with Image.open(BytesIO(data)) as image:
                pixels = np.asarray(image, dtype=np.float32)[None] / 255
            actual, transparency = flatten(document)
            np.testing.assert_array_equal(actual, pixels)
            np.testing.assert_array_equal(transparency, 1 - pixels[..., 3])
        finally:
            await client.close()

    run_scenario(scenario())
