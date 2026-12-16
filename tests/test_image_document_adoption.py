"""Trusted ImageDocument validation, CAS adoption, and dependency manifests."""

from __future__ import annotations

import asyncio
import json
import struct
import zlib
from contextlib import closing
from io import BytesIO
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import (
    AssetError,
    AssetVault,
    LibraryStore,
    digest_bytes,
    raster_image_facts,
)
from dinkster_server.auth import LOCAL_PRINCIPAL, PRINCIPAL_KEY, Principal
from dinkster_server.library import ServerLibrary, add_library_routes
from PIL import Image

from tests.async_scenarios import run_scenario

MEDIA_TYPE = "application/vnd.dinkster.image-document+json"


def _png(mode: str = "RGBA") -> bytes:
    output = BytesIO()
    color = (20, 40, 60, 128) if mode == "RGBA" else (20, 40, 60)
    Image.new(mode, (2, 1), color).save(output, "PNG")
    return output.getvalue()


def _corrupt_png_pixels(data: bytes) -> bytes:
    corrupted = bytearray(data)
    offset = 8
    while offset < len(corrupted):
        length = struct.unpack_from(">I", corrupted, offset)[0]
        kind_at = offset + 4
        payload_at = offset + 8
        if corrupted[kind_at : kind_at + 4] == b"IDAT":
            corrupted[payload_at + length - 1] ^= 1
            crc = zlib.crc32(corrupted[kind_at : payload_at + length])
            struct.pack_into(">I", corrupted, payload_at + length, crc)
            return bytes(corrupted)
        offset += 12 + length
    raise AssertionError("PNG fixture has no IDAT")


def _document(resource: bytes, digest: str) -> dict[str, object]:
    return {
        "format": "dinkster-image",
        "formatVersion": 2,
        "lineage": "lineage-1",
        "canvas": {
            "width": 2,
            "height": 1,
            "colorSpace": "srgb",
            "channelDepth": 8,
            "compositing": "premultiplied-alpha",
        },
        "allocation": {"nextOrdinal": 2},
        "rootLayerIds": ["l1"],
        "layers": {
            "l1": {
                "id": "l1",
                "kind": "raster",
                "name": "Pixels",
                "visible": True,
                "opacity": 65535,
                "transform": {"a": 1000000, "b": 0, "c": 0, "d": 1000000, "tx": 0, "ty": 0},
                "blendMode": "normal",
                "clipping": "none",
                "maskIds": [],
                "resourceId": "r0",
                "sourceRect": {"x": 0, "y": 0, "width": 2, "height": 1},
            }
        },
        "masks": {},
        "resources": {
            "r0": {
                "id": "r0",
                "kind": "raster",
                "digest": digest,
                "byteSize": len(resource),
                "mediaType": "image/png",
                "width": 2,
                "height": 1,
                "colorSpace": "srgb",
                "channelDepth": 8,
                "alphaMode": "straight",
            }
        },
    }


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


async def _client(
    tmp_path: Path,
    principal: Principal = LOCAL_PRINCIPAL,
    upload_limit: int = 16 * 1024 * 1024,
    temporary: AssetVault | None = None,
) -> tuple[TestClient, ServerLibrary]:
    @web.middleware
    async def local_principal(request: web.Request, handler):  # type: ignore[no-untyped-def]
        request[PRINCIPAL_KEY] = principal
        return await handler(request)

    library = ServerLibrary(
        vault=AssetVault(tmp_path / "vault"),
        store=LibraryStore(tmp_path / "library.sqlite"),
        upload_limit=upload_limit,
        preview_vaults=(temporary,) if temporary is not None else (),
    )
    app = web.Application(middlewares=[local_principal])
    add_library_routes(app, library)

    async def close_store(_app: web.Application) -> None:
        await asyncio.to_thread(library.store.close)

    app.on_cleanup.append(close_store)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, library


async def _hold_resource(client: TestClient, resource: bytes, scope: str = "local") -> str:
    response = await client.post(
        f"/api/assets/media?scope={scope}&kind=media/image&name=source.png",
        data=resource,
        headers={"Content-Type": "image/png"},
    )
    assert response.status == 201, await response.text()
    return (await response.json())["asset"]["digest"]


@pytest.mark.parametrize("temporary_source", [False, True])
def test_adoption_round_trip_is_idempotent_and_persistent(
    tmp_path: Path, temporary_source: bool
) -> None:
    async def scenario() -> None:
        temporary = AssetVault(tmp_path / "temporary")
        client, library = await _client(tmp_path, temporary=temporary)
        resource = _png()
        try:
            child_digest = await _hold_resource(client, resource)
            if temporary_source:
                with temporary.writer(child_digest) as writer:
                    writer.write(resource)
                    writer.commit()
                library.vault.delete(child_digest)
            body = _canonical(_document(resource, child_digest))
            parent_digest = digest_bytes(body)
            response = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE, "X-Dinkster-Digest": parent_digest},
            )
            assert response.status == 201, await response.text()
            adopted = await response.json()
            assert adopted["digest"] == parent_digest
            assert adopted["mediaType"] == MEDIA_TYPE
            assert adopted["byteSize"] == len(body)
            if temporary_source:
                temporary.delete(child_digest)
            saved_resource = await client.get(f"/api/assets/{child_digest}")
            assert saved_resource.status == 200
            assert await saved_resource.read() == resource
            assert adopted["dependencies"] == [
                {
                    "resourceId": "r0",
                    "digest": child_digest,
                    "byteSize": len(resource),
                    "mediaType": "image/png",
                    "width": 2,
                    "height": 1,
                    "colorSpace": "srgb",
                    "channelDepth": 8,
                    "alphaMode": "straight",
                }
            ]
            repeat = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert repeat.status == 200
            manifest = await client.get(f"/api/assets/{parent_digest}/dependencies")
            assert manifest.status == 200
            assert await manifest.json() == {
                "digest": parent_digest,
                "dependencies": adopted["dependencies"],
            }
            assert manifest.headers["ETag"] == f'"{parent_digest}"'
            cached = await client.get(
                f"/api/assets/{parent_digest}/dependencies",
                headers={"If-None-Match": f'"{parent_digest}"'},
            )
            assert cached.status == 304
            assert library.vault.resolve(parent_digest).read_bytes() == body  # type: ignore[union-attr]
        finally:
            await client.close()
        with closing(LibraryStore(tmp_path / "library.sqlite")) as reopened:
            assert reopened.get_dependencies(parent_digest) == adopted["dependencies"]
            grant = reopened.media_grant("local", parent_digest, "asset/file")
            assert grant is not None and grant.byte_size == len(body)
            assert reopened.media_grant("other", parent_digest, "asset/file") is None

    run_scenario(scenario())


@pytest.mark.parametrize("alpha_mode", ["premultiplied", "opaque"])
def test_adoption_preserves_declared_resource_alpha_interpretation(
    tmp_path: Path, alpha_mode: str
) -> None:
    async def scenario() -> None:
        client, _library = await _client(tmp_path)
        resource = _png()
        try:
            child_digest = await _hold_resource(client, resource)
            document = _document(resource, child_digest)
            document["resources"]["r0"]["alphaMode"] = alpha_mode  # type: ignore[index]
            response = await client.post(
                "/api/assets/image-document?scope=local",
                data=_canonical(document),
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert response.status == 201, await response.text()
            assert (await response.json())["dependencies"][0]["alphaMode"] == alpha_mode
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("mutate", "status"),
    [
        (lambda doc: doc.update(formatVersion=3), 400),
        (lambda doc: doc.update(formatVersion=True), 400),
        (lambda doc: doc.update(extra=True), 400),
        (lambda doc: doc["layers"]["l1"].update(kind="vector"), 400),  # type: ignore[index]
        (lambda doc: doc.update(rootLayerIds=["constructor"]), 400),
        (lambda doc: doc["resources"]["r0"].update(width=3), 409),  # type: ignore[index]
        (lambda doc: doc["resources"]["r0"].update(byteSize=1), 409),  # type: ignore[index]
        (
            lambda doc: doc["layers"]["l1"].update(  # type: ignore[index]
                sourceRect={"x": 1, "y": 0, "width": 2, "height": 1}
            ),
            400,
        ),
    ],
)
def test_invalid_documents_never_publish(
    tmp_path: Path,
    mutate,  # type: ignore[no-untyped-def]
    status: int,
) -> None:
    async def scenario() -> None:
        client, library = await _client(tmp_path)
        try:
            resource = _png()
            child_digest = await _hold_resource(client, resource)
            document = _document(resource, child_digest)
            mutate(document)
            body = _canonical(document)
            parent_digest = digest_bytes(body)
            response = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert response.status == status, await response.text()
            assert library.vault.resolve(parent_digest) is None
            assert library.store.get_dependencies(parent_digest) is None
        finally:
            await client.close()

    run_scenario(scenario())


def test_hostile_json_and_request_contract_are_rejected(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await _client(tmp_path)
        cases = [
            (
                "?scope=local",
                b'{"format":"dinkster-image","format":"dinkster-image"}',
                MEDIA_TYPE,
                400,
            ),
            ("?scope=local", b'{"format":"dinkster-image","formatVersion":NaN}', MEDIA_TYPE, 400),
            ("?scope=local", b'{"format":"dinkster-image"}', "application/json", 415),
            ("", b'{"format":"dinkster-image"}', MEDIA_TYPE, 400),
        ]
        try:
            for query, body, media_type, expected in cases:
                response = await client.post(
                    "/api/assets/image-document" + query,
                    data=body,
                    headers={"Content-Type": media_type},
                )
                assert response.status == expected
                assert set(await response.json()) == {"error"}
            noncanonical = json.dumps(_document(_png(), "blake3:" + "a" * 64)).encode()
            response = await client.post(
                "/api/assets/image-document?scope=local",
                data=noncanonical,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert response.status == 400
            assert library.vault.digests() == []
        finally:
            await client.close()

    run_scenario(scenario())


def test_missing_or_tampered_resources_are_not_adopted(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await _client(tmp_path)
        resource = _png()
        missing_digest = digest_bytes(resource)
        body = _canonical(_document(resource, missing_digest))
        try:
            missing = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert missing.status == 409
            assert (await missing.json())["error"][
                "code"
            ] == "asset.image_document.dependency_missing"
            await _hold_resource(client, resource)
            library.vault.resolve(missing_digest).write_bytes(b"tampered")  # type: ignore[union-attr]
            tampered = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert tampered.status == 409
            assert (await tampered.json())["error"][
                "code"
            ] == "asset.image_document.resource_integrity"
            assert library.vault.resolve(digest_bytes(body)) is None
        finally:
            await client.close()

    run_scenario(scenario())


def test_corrupt_raster_pixel_payload_is_not_adopted(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await _client(tmp_path)
        resource = _corrupt_png_pixels(_png())
        try:
            child_digest = await _hold_resource(client, resource)
            body = _canonical(_document(resource, child_digest))
            response = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert response.status == 409
            assert (await response.json())["error"][
                "code"
            ] == "asset.image_document.dependency_mismatch"
            assert library.vault.resolve(digest_bytes(body)) is None
        finally:
            await client.close()

    run_scenario(scenario())


def test_dependency_manifests_are_immutable_and_survive_reopen(tmp_path: Path) -> None:
    path = tmp_path / "library.sqlite"
    digest = "blake3:" + "a" * 64
    first = [{"resourceId": "r0", "digest": "blake3:" + "b" * 64}]
    second = [{"resourceId": "r0", "digest": "blake3:" + "c" * 64}]
    with closing(LibraryStore(path)) as store:
        assert store.put_dependencies(digest, first) is True
        assert store.put_dependencies(digest, first) is False
        with pytest.raises(AssetError, match="conflicts"):
            store.put_dependencies(digest, second)
    with closing(LibraryStore(path)) as reopened:
        assert reopened.get_dependencies(digest) == first


def test_raster_facts_cover_supported_containers_and_reject_unsupported_rasters() -> None:
    palette = Image.new("P", (2, 1))
    palette.putpalette([20, 40, 60] + [0] * 765)
    palette_output = BytesIO()
    palette.save(palette_output, "PNG", transparency=0)
    facts = raster_image_facts(palette_output.getvalue())
    assert (facts.media_type, facts.width, facts.height, facts.channel_depth, facts.alpha_mode) == (
        "image/png",
        2,
        1,
        8,
        "straight",
    )

    for image_format, mode, expected_type, expected_alpha in (
        ("JPEG", "RGB", "image/jpeg", "opaque"),
        ("WEBP", "RGB", "image/webp", "opaque"),
        ("WEBP", "RGBA", "image/webp", "straight"),
    ):
        output = BytesIO()
        Image.new(mode, (2, 1)).save(output, image_format)
        facts = raster_image_facts(output.getvalue())
        assert (
            facts.media_type,
            facts.width,
            facts.height,
            facts.channel_depth,
            facts.alpha_mode,
        ) == (
            expected_type,
            2,
            1,
            8,
            expected_alpha,
        )

    sixteen_bit_output = BytesIO()
    Image.new("I;16", (2, 1)).save(sixteen_bit_output, "PNG")
    with pytest.raises(AssetError, match="not 8-bit"):
        raster_image_facts(sixteen_bit_output.getvalue())

    animation_output = BytesIO()
    frames = [Image.new("RGBA", (2, 1), color) for color in ("red", "blue")]
    frames[0].save(
        animation_output,
        "PNG",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    with pytest.raises(AssetError, match="not a single raster"):
        raster_image_facts(animation_output.getvalue())


def test_actor_scoped_ids_and_raster_masks_are_adopted(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, _library = await _client(tmp_path)
        resource = _png()
        try:
            digest = await _hold_resource(client, resource)
            document = _document(resource, digest)
            layers = document["layers"]  # type: ignore[assignment]
            layer = layers.pop("l1")  # type: ignore[union-attr]
            layer["id"] = "l1-alice"  # type: ignore[index]
            layer["maskIds"] = ["m2"]  # type: ignore[index]
            layers["l1-alice"] = layer  # type: ignore[index]
            document["rootLayerIds"] = ["l1-alice"]
            document["allocation"] = {"nextOrdinal": 3, "actorCursors": {"alice": 2}}
            document["masks"] = {
                "m2": {
                    "id": "m2",
                    "kind": "raster",
                    "ownerLayerId": "l1-alice",
                    "enabled": True,
                    "invert": False,
                    "opacity": 65535,
                    "transform": {
                        "a": 1000000,
                        "b": 0,
                        "c": 0,
                        "d": 1000000,
                        "tx": 0,
                        "ty": 0,
                    },
                    "combineMode": "multiply",
                    "channel": "alpha",
                    "resourceId": "r0",
                    "sourceRect": {"x": 0, "y": 0, "width": 2, "height": 1},
                }
            }
            response = await client.post(
                "/api/assets/image-document?scope=local",
                data=_canonical(document),
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert response.status == 201, await response.text()
            assert len((await response.json())["dependencies"]) == 1
        finally:
            await client.close()

    run_scenario(scenario())


def test_storage_failure_leaves_retryable_bytes_without_an_adoption_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        client, library = await _client(tmp_path)
        resource = _png()
        try:
            digest = await _hold_resource(client, resource)
            body = _canonical(_document(resource, digest))
            parent_digest = digest_bytes(body)

            def fail_manifest(*_args: object) -> bool:
                raise AssetError("manifest unavailable")

            monkeypatch.setattr(library.store, "put_dependencies", fail_manifest)
            response = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert response.status == 503
            assert library.vault.resolve(parent_digest).read_bytes() == body  # type: ignore[union-attr]
            assert library.store.get_dependencies(parent_digest) is None
        finally:
            await client.close()

    run_scenario(scenario())


def test_concurrent_adoption_instances_commit_one_manifest_without_deleting_bytes(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        first, first_library = await _client(tmp_path)
        second, second_library = await _client(tmp_path)
        resource = _png()
        try:
            digest = await _hold_resource(first, resource)
            body = _canonical(_document(resource, digest))
            parent_digest = digest_bytes(body)
            responses = await asyncio.gather(
                first.post(
                    "/api/assets/image-document?scope=local",
                    data=body,
                    headers={"Content-Type": MEDIA_TYPE},
                ),
                second.post(
                    "/api/assets/image-document?scope=local",
                    data=body,
                    headers={"Content-Type": MEDIA_TYPE},
                ),
            )
            outcomes = [(response.status, await response.text()) for response in responses]
            assert all(status in {200, 201} for status, _body in outcomes), outcomes
            assert first_library.vault.resolve(parent_digest).read_bytes() == body  # type: ignore[union-attr]
            assert first_library.store.get_dependencies(parent_digest) is not None
            assert second_library.store.get_dependencies(parent_digest) is not None
        finally:
            await first.close()
            await second.close()

    run_scenario(scenario())


def test_image_library_records_require_typed_adoption(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, _library = await _client(tmp_path)
        resource = _png()
        try:
            child_digest = await _hold_resource(client, resource)
            body = _canonical(_document(resource, child_digest))
            parent_digest = digest_bytes(body)
            generic = await client.post("/api/assets", data=body)
            assert generic.status == 201
            record_body = {
                "scope": "local",
                "name": "Image",
                "digest": parent_digest,
                "mediaType": MEDIA_TYPE,
            }
            refused = await client.post("/api/library", json=record_body)
            assert refused.status == 409
            disguised = await client.post(
                "/api/library", json={**record_body, "mediaType": f" {MEDIA_TYPE.upper()} "}
            )
            assert disguised.status == 409
            parameterized = await client.post(
                "/api/library", json={**record_body, "mediaType": f"{MEDIA_TYPE};charset=utf-8"}
            )
            assert parameterized.status == 409
            generic_record = await client.post(
                "/api/library", json={**record_body, "mediaType": "application/json"}
            )
            assert generic_record.status == 201
            generic_wire = await generic_record.json()
            refused_update = await client.patch(
                f"/api/library/{generic_wire['id']}",
                json={
                    "scope": "local",
                    "revision": generic_wire["revision"],
                    "mediaType": MEDIA_TYPE,
                },
            )
            assert refused_update.status == 409

            adopted = await client.post(
                "/api/assets/image-document?scope=local",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert adopted.status == 201
            created = await client.post("/api/library", json=record_body)
            assert created.status == 201
            accepted_update = await client.patch(
                f"/api/library/{generic_wire['id']}",
                json={
                    "scope": "local",
                    "revision": generic_wire["revision"],
                    "mediaType": MEDIA_TYPE,
                },
            )
            assert accepted_update.status == 200
        finally:
            await client.close()

    run_scenario(scenario())


def test_adoption_requires_write_scope_and_scoped_resource_authority(tmp_path: Path) -> None:
    async def scenario() -> None:
        resource = _png()
        denied_client, _denied_library = await _client(
            tmp_path / "denied", Principal("reader", {"a": frozenset({"assets:read"})})
        )
        try:
            denied = await denied_client.post(
                "/api/assets/image-document?scope=a",
                data=b"{}",
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert denied.status == 403
        finally:
            await denied_client.close()

        client, library = await _client(tmp_path / "scoped")
        try:
            digest = await _hold_resource(client, resource, "a")
            body = _canonical(_document(resource, digest))
            cross_scope = await client.post(
                "/api/assets/image-document?scope=b",
                data=body,
                headers={"Content-Type": MEDIA_TYPE},
            )
            assert cross_scope.status == 409
            assert (await cross_scope.json())["error"][
                "code"
            ] == "asset.image_document.dependency_missing"
            assert library.vault.resolve(digest) is not None
            assert library.vault.resolve(digest_bytes(body)) is None
        finally:
            await client.close()

    run_scenario(scenario())
