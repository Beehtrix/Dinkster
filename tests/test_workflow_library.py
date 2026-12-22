"""Workflow persistence: client upload + scoped library.

Two layers, one boundary: immutable bytes in the vault (global dedup by
digest, backend validates bytes/size/digest only - never document
semantics, which are frontend-owned) and mutable SCOPED records naming
them. Every record operation takes an explicit scope from the first
slice; single-user mode is the reserved scope "local", never "scope
absent". Browse is query-first and cursor-paged with the cursor bound to
its query.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sqlite3
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import (
    AssetError,
    AssetRef,
    AssetVault,
    AssetWriter,
    LibraryRecord,
    LibraryStore,
    LocalAssetRef,
    MountDef,
    MountTable,
    digest_bytes,
)
from dinkster_caches import DiskCacheStore, MemoryLRUCache
from dinkster_engine import Engine, EventListener
from dinkster_protocol import (
    AssetFolderContext,
    Invocation,
    InvocationResult,
    OnInvocationEvent,
    SavedArtifact,
)
from dinkster_schema import (
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_server import ServerLibrary, create_app
from dinkster_server.auth import Principal, StaticBearerAuthenticator
from dinkster_server.library import LIBRARY_KEY, recover_asset_observations
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker
from PIL import Image

from tests.async_scenarios import run_scenario
from tests.project_routes import add_library_project_routes

WORKFLOW_MEDIA_TYPE = "application/x-dinkster-workflow+json"

STRING = TypeExpr.concrete("STRING")


class Echo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.echo",
            body=(Input("text", STRING), Output("out", STRING)),
        )

    @classmethod
    async def execute(cls, *, text: str) -> Mapping[str, object]:
        return cls.outputs(out=text)


NODES = (Echo,)
SCHEMAS = build_schemas(NODES)


def test_catalog_concurrent_initialization_keeps_stores_independent(tmp_path: Path) -> None:
    def create(index: int) -> None:
        store = LibraryStore(tmp_path / f"library-{index}.sqlite")
        try:
            store.create("local", str(index), digest_bytes(str(index).encode()), "text/plain")
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(create, range(8)))
    for index in range(8):
        store = LibraryStore(tmp_path / f"library-{index}.sqlite")
        try:
            assert [record.name for record in store.query("local")] == [str(index)]
        finally:
            store.close()


def make_engine(on_event: EventListener | None = None) -> Engine:
    registry = TypeRegistry()
    register_core_types(registry)
    return Engine(
        schemas=SCHEMAS,
        registry=registry,
        worker=InProcessWorker(build_node_types(NODES), registry),
        cache=MemoryLRUCache(),
        on_event=on_event,
    )


# -- LibraryStore -------------------------------------------------------------


DIGEST_A = digest_bytes(b'{"graphs": {}}')
DIGEST_B = digest_bytes(b'{"graphs": {"main": {}}}')


def make_store(tmp_path: Path) -> LibraryStore:
    return LibraryStore(tmp_path / "library.sqlite")


def test_store_scope_isolation(tmp_path: Path) -> None:
    """Bytes deduplicate globally, records never cross scopes: the same
    digest under two scopes is two records, and a wrong-scope lookup is a
    plain miss (never a hint the id exists elsewhere)."""
    store = make_store(tmp_path)
    mine = store.create("local", "mine", DIGEST_A, WORKFLOW_MEDIA_TYPE)
    store.create("other", "theirs", DIGEST_A, WORKFLOW_MEDIA_TYPE)
    assert store.get("other", mine.id) is None
    assert store.delete("other", mine.id) is False
    assert store.update("other", mine.id, 1, name="stolen") is None
    assert [r.name for r in store.query("local")] == ["mine"]
    assert [r.name for r in store.query("other")] == ["theirs"]
    # Scope is structurally required, never defaulted server-side.
    with pytest.raises(AssetError):
        store.create("", "x", DIGEST_A, WORKFLOW_MEDIA_TYPE)
    with pytest.raises(AssetError):
        store.query(" ")
    store.close()


def test_store_delete_keeps_other_records(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    a = store.create("local", "a", DIGEST_A, WORKFLOW_MEDIA_TYPE)
    b = store.create("local", "b", DIGEST_B, WORKFLOW_MEDIA_TYPE)
    assert store.delete("local", a.id) is True
    assert store.delete("local", a.id) is False
    assert store.get("local", b.id) == b
    store.close()


# -- HTTP surface -------------------------------------------------------------


async def make_client(tmp_path: Path, **library_overrides: object) -> TestClient:
    library = ServerLibrary(
        vault=AssetVault(tmp_path / "vault"),
        store=LibraryStore(tmp_path / "library.sqlite"),
        **library_overrides,  # type: ignore[arg-type]
    )
    app = create_app(make_engine, SCHEMAS, library=library)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def test_legacy_asset_access_requires_live_folder_or_independent_ingest(tmp_path: Path) -> None:
    data, uploaded, ambiguous = b"mounted", b"recorded upload", b"unattributed bytes"
    digest, upload_digest, ambiguous_digest = map(digest_bytes, (data, uploaded, ambiguous))
    folder = tmp_path / "folder"
    folder.mkdir()
    path = folder / "file.bin"
    path.write_bytes(data)
    table = MountTable(index_root=tmp_path / "indexes")
    table.add(MountDef("folder", folder))
    table.scan("folder")
    store_path = tmp_path / "catalog.sqlite"
    store = LibraryStore(store_path)
    vault = AssetVault(tmp_path / "vault")
    for content in (data, uploaded, ambiguous):
        store.grant_asset("local", digest_bytes(content), content)
        vault.publish_generated([content])
    store.record_asset(
        "local",
        AssetRef(upload_digest, "uploaded.bin", len(uploaded)),
        original_name="uploaded.bin",
        kind="asset/file",
        origin={"kind": "upload"},
    )
    # Reproduce pre-provenance grants, including an upload with retained ingest facts.
    with sqlite3.connect(store_path) as database:
        database.execute("DELETE FROM asset_grant_sources")

    async def scenario() -> None:
        library = ServerLibrary(
            vault, store, resolver=table, local_resolver=table, mount_access=table.asset_access
        )
        async with TestClient(
            TestServer(create_app(make_engine, SCHEMAS, library=library))
        ) as client:

            async def check(expected: str) -> None:
                response = await client.post(
                    "/api/assets/access",
                    json={"scope": "local", "digests": [digest, upload_digest, ambiguous_digest]},
                )
                assert response.status == 200
                assert [item["status"] for item in (await response.json())["assets"]] == [
                    expected,
                    "available",
                    "denied",
                ]

            await check("available")
            # Retained authority survives a failed scan, even when the index is discarded.
            path.unlink()
            folder.rmdir()
            with pytest.raises(AssetError):
                await asyncio.to_thread(table.scan, "folder")
            # The independently held vault bytes remain usable while authority survives.
            await check("available")
            table.remove("folder")
            await check("denied")
            # An old index under a recycled id is not authority for another root.
            other = tmp_path / "other"
            other.mkdir()
            table.add(MountDef("folder", other))
            table.restore_indexes()
            await check("denied")
        table.close()
        store.close()

    run_scenario(scenario())


@pytest.mark.parametrize("saved_cap", (None, 64, 16 * 1024**2, 32 * 1024**2))
def test_same_computer_upload_proof_preserves_remote_and_saved_caps(
    tmp_path: Path, saved_cap: int | None
) -> None:
    async def scenario() -> None:
        library = ServerLibrary(
            AssetVault(tmp_path / "vault"),
            LibraryStore(tmp_path / "library.sqlite"),
            upload_limits={} if saved_cap is None else {"generic": saved_cap},
        )
        origin = "https://editor.example"
        auth = StaticBearerAuthenticator(
            {
                "upload-owner": Principal(
                    "owner", {"local": frozenset({"assets:write", "assets:read"})}
                ),
                "other-session": Principal(
                    "owner",
                    {"local": frozenset({"assets:write", "assets:read"})},
                ),
                "read-only": Principal("reader", {"local": frozenset({"assets:read"})}),
            }
        )
        app = create_app(
            make_engine,
            SCHEMAS,
            library=library,
            trusted_upload_origins=lambda: (origin,),
            allow_origins=("https://cors-only.example",),
            authenticator=auth,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        session = {
            "X-Dinkster-Upload-Session": "a" * 64,
            "X-Dinkster-Upload-Origin": origin,
            "Authorization": "Bearer upload-owner",
        }
        body = b"x" * (16 * 1024**2 + 1)
        try:
            # Loopback peer, Origin and forwarding claims are not proof.
            claimed = {
                **session,
                "Origin": origin,
                "Sec-Fetch-Site": "same-origin",
                "X-Forwarded-For": "127.0.0.1",
                "Forwarded": "for=127.0.0.1",
                "X-Dinkster-Local-Upload": "local",
            }
            assert (await client.post("/api/assets", data=body, headers=claimed)).status == 413
            challenge_response = await client.post(
                "/api/assets/local-upload-challenge", headers=session, json={"origin": origin}
            )
            assert challenge_response.status == 200, await challenge_response.text()
            challenge = await challenge_response.json()
            async with ClientSession() as direct:
                for origins in (
                    [],
                    [("Origin", "null")],
                    [("Origin", "https://cors-only.example")],
                    [("Origin", origin), ("Origin", origin)],
                ):
                    denied = await direct.post(
                        f"http://127.0.0.1:{challenge['port']}/prove",
                        headers=origins,
                        json={"challenge": challenge["challenge"]},
                    )
                    assert denied.status == 403
                    assert (await denied.json())["error"] == "forbidden"
                proof_url = f"http://127.0.0.1:{challenge['port']}/prove"
                preflight = await direct.options(
                    proof_url,
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "Content-Type",
                    },
                )
                assert preflight.status == 204
                assert await preflight.read() == b""
                assert preflight.headers["Access-Control-Allow-Origin"] == origin
                assert preflight.headers["Access-Control-Allow-Private-Network"] == "true"
                for data, headers, status, code in (
                    (b"not JSON", {"Origin": "null"}, 403, "forbidden"),
                    (b"{}", {"Origin": origin}, 415, "unsupported-media-type"),
                    (
                        b"not JSON",
                        {"Origin": origin, "Content-Type": "application/json"},
                        400,
                        "invalid-request",
                    ),
                    (
                        b'{"challenge":false}',
                        {"Origin": origin, "Content-Type": "application/json"},
                        403,
                        "forbidden",
                    ),
                    (
                        b" " * 4097,
                        {"Origin": origin, "Content-Type": "application/json"},
                        413,
                        "request-entity-too-large",
                    ),
                ):
                    refusal = await direct.post(proof_url, data=data, headers=headers)
                    assert refusal.status == status
                    assert (await refusal.json())["error"] == code
                response = await direct.post(
                    f"http://127.0.0.1:{challenge['port']}/prove",
                    headers={"Origin": origin},
                    json={"challenge": challenge["challenge"]},
                )
                assert response.status == 200, await response.text()
                proof = await response.json()
            redemption = {"challenge": challenge["challenge"], "proof": proof["proof"]}
            response = await client.post(
                "/api/assets/local-upload-redeem", headers=session, json=redemption
            )
            assert response.status == 200, await response.text()
            lease = await response.json()
            local = {**session, "X-Dinkster-Local-Upload": lease["capability"]}
            assert (
                await client.post(
                    "/api/assets/local-upload-redeem", headers=session, json=redemption
                )
            ).status == 403
            policy = await (await client.get("/api/assets/upload-limits", headers=local)).json()
            assert policy == (
                {} if saved_cap is None else {"generic": min(saved_cap, 16 * 1024**2)}
            )
            response = await client.post("/api/assets", data=body, headers=local)
            assert response.status == (201 if saved_cap is None else 413)
            if saved_cap is None:
                digest = (await response.json())["digest"]
                assert (
                    await (await client.get(f"/api/assets/{digest}", headers=session)).read()
                    == body
                )
            for headers in (
                session,
                {**local, "X-Dinkster-Upload-Session": "b" * 64},
                {**local, "Authorization": "Bearer other-session"},
            ):
                assert (await client.post("/api/assets", data=body, headers=headers)).status == 413
            for credential, status in (("Bearer read-only", 403), ("Bearer invalid", 401)):
                denied = await client.post(
                    "/api/assets", data=body, headers={**local, "Authorization": credential}
                )
                assert denied.status == status
            evil = await client.post(
                "/api/assets/local-upload-challenge",
                headers=session,
                json={"origin": "https://untrusted.example"},
            )
            assert evil.status == 400
            assert (await client.post("/prove", headers=session, json=redemption)).status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_http_library_records_use_borrowed_helper_without_legacy_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        root = tmp_path / "library"
        with LibraryClient(root) as helper:
            helper.call("references.engine.attach", engine="12" * 16)
            store = LibraryStore(helper)
            library = ServerLibrary(AssetVault(tmp_path / "vault"), store)
            app = create_app(make_engine, SCHEMAS, library=library)
            add_project_routes(app, helper, engine_version="0.0.21")
            client = TestClient(TestServer(app))
            await client.start_server()
            try:
                body = b'{"graphs":{"main":{}}}'
                response = await client.post("/api/assets", data=body)
                assert response.status == 201, await response.text()
                digest = (await response.json())["digest"]
                response = await client.post(
                    "/api/library",
                    json={
                        "scope": "local",
                        "name": "Original",
                        "digest": digest,
                        "mediaType": WORKFLOW_MEDIA_TYPE,
                        "labels": None,
                    },
                )
                assert response.status == 400, await response.text()
                response = await client.post(
                    "/api/library",
                    json={
                        "scope": "local",
                        "name": "Original",
                        "digest": digest,
                        "mediaType": WORKFLOW_MEDIA_TYPE,
                    },
                )
                assert response.status == 201, await response.text()
                record = await response.json()
                response = await client.patch(
                    "/api/library/" + record["id"],
                    json={"scope": "local", "revision": record["revision"], "name": "Renamed"},
                )
                assert response.status == 200, await response.text()
                updated = await response.json()
                assert updated["name"] == "Renamed"
                # A taken name is 400, never the 409 clients read as a stale revision.
                fields = {"scope": "local", "digest": digest, "mediaType": WORKFLOW_MEDIA_TYPE}
                response = await client.post("/api/library", json={**fields, "name": "Renamed"})
                assert response.status == 400, await response.text()
                assert (await response.json())["error"] == "duplicate-workflow-name"
                response = await client.post("/api/library", json={**fields, "name": "Other"})
                other = await response.json()
                response = await client.patch(
                    "/api/library/" + other["id"],
                    json={"scope": "local", "revision": other["revision"], "name": "Renamed"},
                )
                assert response.status == 400, await response.text()
                assert (await response.json())["error"] == "duplicate-workflow-name"
                response = await client.post(
                    "/api/library", json={**fields, "name": "Elsewhere", "project": "Not An Id"}
                )
                assert response.status == 400, await response.text()
                assert (await response.json())["error"] == "invalid"
                response = await client.patch(
                    "/api/library/" + record["id"],
                    json={"scope": "local", "revision": record["revision"], "name": "Stale"},
                )
                assert response.status == 409, await response.text()
                assert (await response.json())["error"] == "stale"
                response = await client.get(
                    "/api/library", params={"scope": "local", "q": "renamed"}
                )
                assert response.status == 200, await response.text()
                assert (await response.json())["records"] == [updated]
                before = helper.call("changes")
                response = await client.get("/api/assets/catalog?scope=local")
                assert response.status == 200, await response.text()
                assert helper.call("changes") == before
                response = await client.get(f"/api/assets/{digest}")
                assert await response.read() == body
                original_get = store.get
                with LibraryClient(root) as other:

                    def edited_after_read(scope: str, record_id: str) -> LibraryRecord | None:
                        current = original_get(scope, record_id)
                        assert current is not None
                        other.call(
                            "records.patch",
                            scope=scope,
                            id=record_id,
                            revision=current.revision,
                            patch={"name": "Concurrent edit"},
                        )
                        return current

                    with monkeypatch.context() as race:
                        race.setattr(store, "get", edited_after_read)
                        response = await client.delete(
                            "/api/library/" + record["id"], params={"scope": "local"}
                        )
                        assert response.status == 409, await response.text()
                    retained = store.get("local", record["id"])
                    assert retained is not None and retained.name == "Concurrent edit"
                response = await client.delete(
                    "/api/library/" + record["id"], params={"scope": "local"}
                )
                assert response.status == 204, await response.text()
                assert store.get("local", record["id"]) is None
                response = await client.delete(
                    "/api/library/" + record["id"], params={"scope": "local"}
                )
                assert response.status == 404, await response.text()
            finally:
                await client.close()
                store.close()
            assert helper.call("projects.get", id="default")["project"] is not None
        assert not (root / "library.sqlite").exists()

    run_scenario(scenario())


def test_local_binding_http_reads_live_grants_without_content_identity(tmp_path: Path) -> None:
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    async def scenario() -> None:
        root = tmp_path / "models"
        root.mkdir()
        source = root / "scene.obj"
        payload = b"v 0 1 2\nv 3 4 5\n"
        source.write_bytes(payload)
        table = MountTable()
        table.add(MountDef("models", root, "read"), kind="media/model3d")
        ref = table.bind_name("scene.obj", "media/model3d")
        assert isinstance(ref, LocalAssetRef)
        library = ServerLibrary(
            AssetVault(tmp_path / "vault"), make_store(tmp_path), local_resolver=table
        )
        auth = StaticBearerAuthenticator(
            {
                "reader": Principal("reader", {"local": frozenset({"assets:read"})}),
                "foreign": Principal("foreign", {"other": frozenset({"assets:read"})}),
                "writer": Principal("writer", {"local": frozenset({"assets:write"})}),
            }
        )
        client = TestClient(
            TestServer(create_app(make_engine, SCHEMAS, library=library, authenticator=auth))
        )
        await client.start_server()
        url = f"/api/assets/local/{ref.binding}"
        reader = {"Authorization": "Bearer reader", "If-None-Match": "*"}
        try:
            assert (await client.get(url)).status == 401
            for token in ("foreign", "writer"):
                assert (
                    await client.get(url, headers={"Authorization": f"Bearer {token}"})
                ).status == 403
            assert (await client.get(url + "?scope=other", headers=reader)).status == 403
            assert (await client.get(url + "?path=scene.obj", headers=reader)).status == 400
            assert (
                await client.get(url + "?scope=local&scope=local", headers=reader)
            ).status == 400
            response = await client.get(url, headers=reader)
            assert response.status == 200
            assert await response.read() == payload
            assert response.headers["Cache-Control"] == "no-store"
            assert "ETag" not in response.headers
            assert table.resolve(digest_bytes(payload)) is None
            for unavailable in ("unknown-binding", "scene.obj"):
                response = await client.get(f"/api/assets/local/{unavailable}", headers=reader)
                assert response.status == 404
                assert str(root) not in await response.text()
                assert response.headers["Cache-Control"] == "no-store"
            replacement = root / "replacement.obj"
            replacement.write_bytes(b"v 9 8 7\n")
            replacement.replace(source)
            response = await client.get(url, headers=reader)
            assert response.status == 404
            assert str(root) not in await response.text()
            fresh = table.bind_name("scene.obj", "media/model3d")
            assert isinstance(fresh, LocalAssetRef)
            fresh_url = f"/api/assets/local/{fresh.binding}"
            assert await (await client.get(fresh_url, headers=reader)).read() == b"v 9 8 7\n"
            table.remove("models")
            response = await client.get(fresh_url, headers=reader)
            assert response.status == 404
            assert response.headers["Cache-Control"] == "no-store"
        finally:
            await client.close()

    run_scenario(scenario())


def test_catalog_asset_roots_include_other_scopes_and_reachable_dependencies(
    tmp_path: Path,
) -> None:
    store = make_store(tmp_path)
    observed = digest_bytes(b"kept output")
    orphan = digest_bytes(b"orphaned document")
    unrelated = digest_bytes(b"unreferenced dependency")
    try:
        store.create("private", "Document", DIGEST_A, WORKFLOW_MEDIA_TYPE)
        store.record_asset(
            "another",
            AssetRef(observed, "output.txt", 11),
            original_name="output.txt",
            kind="asset/file",
            origin={"kind": "produced", "job": "run", "node": "save"},
        )
        store.put_dependencies(DIGEST_A, [{"digest": DIGEST_B}])
        store.put_dependencies(DIGEST_B, [{"digest": DIGEST_A}])
        store.put_dependencies(orphan, [{"digest": unrelated}])
        with store.hold_asset_references() as roots:
            assert roots == {DIGEST_A, DIGEST_B, observed}
        with store.hold_asset_references(additional_roots=[orphan]) as roots:
            assert roots == {DIGEST_A, DIGEST_B, observed, orphan, unrelated}
        with sqlite3.connect(tmp_path / "library.sqlite") as connection:
            connection.execute(
                "UPDATE asset_dependencies SET manifest = 'broken' WHERE digest = ?", (DIGEST_A,)
            )
        with pytest.raises(AssetError):
            with store.hold_asset_references():
                pytest.fail("unreadable dependency state was ignored")
    finally:
        store.close()


def test_unsaved_publications_grant_only_the_producing_job_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_api.v1 import VIDEO_TYPE
    from dinkster_assets import register_video_value_type, resolver_from_env
    from dinkster_assets.value import ASSET_TYPE, register_asset_type
    from dinkster_server.auth import Principal, StaticBearerAuthenticator
    from dinkster_values import video_from_source
    from produced_video_nodes import ProduceVideo

    video = ProduceVideo.execute()["video"]
    assert isinstance(video, dict)
    encoded = video["source"]
    assert isinstance(encoded, bytes)
    vault = AssetVault(tmp_path / "vault")
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault.root))
    monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(scratch / "packs" / "producer"))
    published: list[str] = []
    productions: list[bytes] = []
    reads: list[tuple[bool, str]] = []
    library = ServerLibrary(vault, make_store(tmp_path), scratch_root=scratch)

    class RepeatVideo(ProduceVideo):
        @classmethod
        def execute(cls) -> Mapping[str, object]:
            productions.append(encoded)
            return cls.outputs(video=video_from_source(encoded))

    class ReadVideo(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.read_video",
                body=(Input("video", TypeExpr.concrete(VIDEO_TYPE)), Output("digest", STRING)),
            )

        @classmethod
        def execute(cls, *, video: object) -> Mapping[str, object]:
            from dinkster_values.video_codec import render_video_original

            digest = digest_bytes(render_video_original(video))
            reads.append((library.store.has_asset_grant("b", digest), digest))
            return cls.outputs(digest=digest)

    class ReferenceExisting(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.reference_existing",
                body=(Output("asset", TypeExpr.concrete(ASSET_TYPE)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            path = vault.resolve(published[0])
            assert path is not None
            return cls.outputs(asset=AssetRef(published[0], "claimed.mkv", path.stat().st_size))

    nodes = (RepeatVideo, ReferenceExisting, ReadVideo)
    schemas = build_schemas(nodes)

    def engine(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry)
        register_video_value_type(registry, VIDEO_TYPE, resolver_from_env())
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry, saved_preview_vault=vault),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        client = TestClient(
            TestServer(
                create_app(
                    engine,
                    schemas,
                    library=library,
                    authenticator=StaticBearerAuthenticator(
                        {
                            scope: Principal(
                                scope,
                                {scope: frozenset({"jobs:submit", "jobs:read", "assets:read"})},
                            )
                            for scope in ("a", "b")
                        }
                    ),
                )
            )
        )
        await client.start_server()
        try:
            for scope, job_id, node_type, cached in (
                ("a", "producer", "vproducer.make", True),
                ("a", "same-scope", "vproducer.make", True),
                ("b", "claim", "test.reference_existing", True),
                ("b", "cached", "vproducer.make", True),
                ("b", "fresh", "vproducer.make", False),
            ):
                headers = {"Authorization": f"Bearer {scope}"}
                graph_nodes = {"producer": {"nodeType": node_type, "inputs": {}}}
                if job_id == "cached":
                    graph_nodes["reader"] = {
                        "nodeType": "test.read_video",
                        "inputs": {"video": {"$link": {"node": "producer", "output": "video"}}},
                    }
                response = await client.post(
                    "/api/jobs",
                    headers=headers,
                    json={
                        "clientId": "client",
                        "jobId": job_id,
                        "cacheEnabled": cached,
                        "graph": {"nodes": graph_nodes},
                        "targets": ["reader" if job_id == "cached" else "producer"],
                    },
                )
                assert response.status == 202, await response.text()
                async with asyncio.timeout(10):
                    while True:
                        status = await (
                            await client.get(f"/api/jobs/client/{job_id}", headers=headers)
                        ).json()
                        if status["state"] in {"completed", "failed", "cancelled"}:
                            break
                        await asyncio.sleep(0)
                assert status["state"] == "completed", status
                if job_id == "cached":
                    assert reads == [(True, digest_bytes(encoded))]
                    assert len(productions) == 2
                elif job_id == "same-scope":
                    assert len(productions) == 1
                if job_id != "claim":
                    url = (
                        f"/api/values?clientId=client&jobId={job_id}&nodeId=producer"
                        "&outputId=video&rendition=default"
                    )
                    rendition = await client.get(
                        url,
                        headers=headers,
                    )
                    assert rendition.status == 200
                    assert await rendition.read() == encoded
                if not published:
                    published.extend(status["resultOffers"]["producer"]["video"]["digests"])
                    assert published == [digest_bytes(encoded)]
                digest = published[0]
                for reader in ("a", "b"):
                    response = await client.get(
                        f"/api/assets/{digest}",
                        headers={"Authorization": f"Bearer {reader}"},
                    )
                    allowed = reader == "a" or job_id in {"cached", "fresh"}
                    assert response.status == (200 if allowed else 404), (job_id, reader)
                    assert library.store.has_asset_grant(reader, digest) is allowed
                    if allowed:
                        assert await response.read() == encoded
                assert status["artifacts"] == []
            path = vault.resolve(published[0])
            assert path is not None
            path.unlink()
            response = await client.get(
                "/api/values?clientId=client&jobId=producer&nodeId=producer"
                "&outputId=video&rendition=default",
                headers={"Authorization": "Bearer a", "If-None-Match": "*"},
            )
            assert response.status == 404
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("nested", (False, True))
def test_job_result_offers_bind_persisted_roots_before_event_replay(
    tmp_path: Path, nested: bool
) -> None:
    from dinkster_api.v1 import Expansion, ExpansionBuilder
    from dinkster_assets.value import ASSET_TYPE, register_asset_type
    from dinkster_library import LibraryClient
    from dinkster_server import HistoryStore

    class ProduceAssets(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.assets",
                body=(
                    *tuple(
                        Output(name, TypeExpr.concrete(ASSET_TYPE)) for name in ("left", "right")
                    )
                    + (Output("bundle", TypeExpr.list_of(TypeExpr.concrete(ASSET_TYPE))),),
                ),
            )

        @classmethod
        async def execute(cls) -> Mapping[str, object]:
            return cls.outputs(
                left=AssetRef(DIGEST_A, "left", 14),
                right=AssetRef(DIGEST_B, "right", 26),
                bundle=[AssetRef(DIGEST_A, "left", 14), AssetRef(DIGEST_B, "right", 26)],
            )

    class ExpandAssets(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return replace(
                ProduceAssets.define_schema(), node_type="test.expand_assets", may_expand_graph=True
            )

        @classmethod
        async def execute(cls) -> Expansion:
            graph = ExpansionBuilder()
            child = graph.node("test.assets", "leaf")
            return graph.finalize(
                left=child.out("left"), right=child.out("right"), bundle=child.out("bundle")
            )

    class NestedAssets(ExpandAssets):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return replace(super().define_schema(), node_type="test.nested_assets")

        @classmethod
        async def execute(cls) -> Expansion:
            graph = ExpansionBuilder()
            child = graph.node("test.expand_assets", "inner")
            return graph.finalize(
                left=child.out("left"), right=child.out("right"), bundle=child.out("bundle")
            )

    nodes = (ProduceAssets, ExpandAssets, NestedAssets)
    schemas = build_schemas(nodes)

    def engine(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        vault = AssetVault(tmp_path / "vault")
        for digest, payload in (
            (DIGEST_A, b'{"graphs": {}}'),
            (DIGEST_B, b'{"graphs": {"main": {}}}'),
        ):
            with vault.writer(digest) as writer:
                writer.write(payload)
                writer.commit()
        library = ServerLibrary(vault, make_store(tmp_path))
        for digest in (DIGEST_A, DIGEST_B):
            path = vault.resolve(digest)
            assert path is not None
            library.store.grant_asset("local", digest, path)
        history = HistoryStore(helper, accepted_path=tmp_path / "engine" / "accepted.sqlite")
        client = TestClient(
            TestServer(create_app(engine, schemas, library=library, history=history))
        )
        await client.start_server()
        snapshots: dict[str, dict[str, object]] = {}
        try:
            tokens: list[str] = []
            for job_id in ("fresh", "cached"):
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "client",
                        "jobId": job_id,
                        "graph": {
                            "nodes": {
                                "producer": {
                                    "nodeType": "test.nested_assets" if nested else "test.assets",
                                    "inputs": {},
                                }
                            }
                        },
                        "targets": ["producer"],
                    },
                )
                assert response.status == 202
                async with asyncio.timeout(10):
                    while True:
                        status = await (await client.get(f"/api/jobs/client/{job_id}")).json()
                        if status["state"] in {"completed", "failed", "cancelled"}:
                            break
                        await asyncio.sleep(0)
                assert status["state"] == "completed", status
                runtime_nodes = (
                    {"producer", "producer.0.0.inner", "producer.0.0.inner.0.0.leaf"}
                    if nested
                    else {"producer"}
                )
                assert set(status["resultOffers"]) == runtime_nodes
                for node_id in runtime_nodes:
                    offered = status["resultOffers"][node_id]
                    assert set(offered) == {"left", "right", "bundle"}
                    for output_id, roots in (
                        ("left", [DIGEST_A]),
                        ("right", [DIGEST_B]),
                        ("bundle", sorted([DIGEST_A, DIGEST_B])),
                    ):
                        offer = offered[output_id]
                        assert offer == {
                            "token": offer["token"],
                            "scope": "local",
                            "jobRef": status["jobRef"],
                            "attemptId": 1,
                            "nodeId": node_id,
                            "outputId": output_id,
                            "publication": 1,
                            "digests": roots,
                            "complete": True,
                        }
                        persisted = library.store.result_asset_offer("local", offer["token"])
                        assert persisted is not None and persisted.to_wire() == offer
                        tokens.append(offer["token"])
                        source = await client.get(
                            f"/api/library/result-offers/{offer['token']}?scope=local"
                        )
                        assert source.status == 200
                        assert await source.json() == offer
                        if node_id != "producer":
                            continue
                        url = (
                            f"/api/values?clientId=client&jobId={job_id}"
                            f"&nodeId={node_id}&outputId={output_id}"
                        )
                        discovery = await client.get(url)
                        assert discovery.status == 200
                        assert discovery.headers["Cache-Control"] == "no-store"
                        assert (await discovery.json())["resultOffer"] == offer
                        if output_id == "bundle":
                            for element in ("0", "1"):
                                child = await (await client.get(url + f"&element={element}")).json()
                                assert child["resultOffer"] == offer
                                assert child["resultOffer"]["digests"] == sorted(
                                    [DIGEST_A, DIGEST_B]
                                )
                replay = await (
                    await client.get(f"/api/jobs/by-ref/{status['jobRef']}/events?after=0")
                ).json()
                result_events = [
                    event
                    for event in replay["events"]
                    if event["type"] in {"node_finished", "node_cached"}
                ]
                assert len(result_events) == len(runtime_nodes)
                assert {event["nodeId"] for event in result_events} == runtime_nodes
                for event in result_events:
                    assert event["resultOffers"] == status["resultOffers"][event["nodeId"]]
                    if not nested or event["nodeId"].endswith(".leaf"):
                        assert event["type"] == (
                            "node_finished" if job_id == "fresh" else "node_cached"
                        )
                terminal = [
                    event
                    for event in replay["events"]
                    if event["type"] == "job_state" and event["state"] == "completed"
                ]
                assert terminal[0]["resultOffers"] == status["resultOffers"]
                url = f"/api/library/terminal-results/{status['jobRef']}?scope=local"
                response = await client.get(url)
                assert response.status == 200
                assert response.headers["Cache-Control"] == "no-store"
                snapshot = await response.json()
                assert snapshot == {
                    "scope": "local",
                    "jobRef": status["jobRef"],
                    "attemptId": 1,
                    "state": "completed",
                    "identity": {
                        "clientId": "client",
                        "jobId": job_id,
                        "sourceDocument": "",
                        "principalId": "local",
                        "principalKind": "human",
                    },
                    "resultOffers": status["resultOffers"],
                    "artifacts": [],
                    "complete": True,
                }
                snapshots[url] = snapshot
                response = await client.delete(f"/api/history/{status['jobRef']}?scope=local")
                assert response.status == 204
            assert len(tokens) == len(set(tokens)) == (18 if nested else 6)
        finally:
            await client.close()

        library = ServerLibrary(AssetVault(tmp_path / "vault"), make_store(tmp_path))
        client = TestClient(TestServer(create_app(engine, schemas, library=library)))
        await client.start_server()
        try:
            assert (await client.get("/api/jobs/client/fresh")).status == 404
            for url, snapshot in snapshots.items():
                response = await client.get(url)
                assert response.status == 200
                assert await response.json() == snapshot
                assert (await client.get(url.replace("scope=local", "scope=other"))).status == 404
            missing = await client.get("/api/library/terminal-results/tokenless-legacy?scope=local")
            assert missing.status == 404
            assert await missing.json() == {
                "available": False,
                "reason": "publication-unavailable",
            }
        finally:
            await client.close()

    with LibraryClient(tmp_path / "library") as helper:
        asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["", "catalog", "revoked"])
@pytest.mark.parametrize("with_preview", [False, True])
def test_completed_artifacts_are_cataloged_in_the_submitted_project(
    tmp_path: Path, failure: str, with_preview: bool
) -> None:
    async def scenario() -> None:
        root = tmp_path / "output"
        root.mkdir()
        mounts = MountTable()
        mounts.add(MountDef("output", root, "readwrite"))
        mounts.scan("output")
        writer = AssetWriter(mounts)
        data = b"saved by the worker, not an input copy"
        preview_buffer = BytesIO()
        Image.new("RGB", (2, 3), (21, 43, 65)).save(preview_buffer, format="PNG")
        preview_data = preview_buffer.getvalue()
        preview_digest = digest_bytes(preview_data)
        vault = AssetVault(tmp_path / "vault")

        class SavingWorker(InProcessWorker):
            async def invoke(
                self, invocation: Invocation, on_event: OnInvocationEvent | None = None
            ) -> InvocationResult:
                result = await super().invoke(invocation, on_event)
                ref = writer.save_bytes(
                    {"mount": "output", "prefix": "result"},
                    data,
                    suffix=".txt",
                    media_type="video/mp4",
                )
                if failure == "revoked":
                    mounts.remove("output")
                preview = None
                if with_preview:
                    with vault.writer(preview_digest) as stream:
                        stream.write(preview_data)
                        stream.commit()
                    preview = SavedArtifact(
                        invocation.node_id,
                        preview_digest,
                        "preview.png",
                        len(preview_data),
                        "image/png",
                        f"previews/{preview_digest[7:]}/preview.png",
                    )
                return replace(
                    result,
                    artifacts=(
                        SavedArtifact(
                            invocation.node_id,
                            ref.digest,
                            ref.name,
                            ref.size,
                            ref.media_type,
                            ref.virtual_path,
                            preview,
                        ),
                    ),
                )

        def engine(on_event: EventListener) -> Engine:
            registry = TypeRegistry()
            register_core_types(registry)
            return Engine(
                schemas=SCHEMAS,
                registry=registry,
                worker=SavingWorker(build_node_types(NODES), registry),
                cache=MemoryLRUCache(),
                on_event=on_event,
            )

        database = tmp_path / "library.sqlite"
        library = ServerLibrary(
            vault=vault,
            store=LibraryStore(database),
            resolver=mounts,
            local_resolver=mounts,
            upload_writer=writer,
            project_folders_for=lambda project: AssetFolderContext(
                ("output",) if project == "film" else ()
            ),
        )
        if failure == "catalog":
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "CREATE TRIGGER fail_output BEFORE INSERT ON asset_observations "
                    "BEGIN SELECT RAISE(ABORT, 'catalog offline'); END"
                )
        offer: dict[str, object] | None = None
        client = TestClient(TestServer(create_app(engine, SCHEMAS, library=library)))
        await client.start_server()
        try:
            response = await client.post(
                "/api/jobs",
                json={
                    "clientId": "client",
                    "jobId": "save",
                    "project": "film",
                    "graph": {
                        "nodes": {"save": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                    },
                    "targets": ["save"],
                },
            )
            assert response.status == 202, await response.text()
            submitted = await response.json()
            async with asyncio.timeout(10):
                while True:
                    status = await (await client.get("/api/jobs/client/save")).json()
                    if status["state"] in {"completed", "failed", "cancelled"}:
                        break
                    await asyncio.sleep(0.005)
            assert status["state"] == ("failed" if failure else "completed"), status
            records = library.store.query_assets("local", project="film", origin="produced")
            assert len(records) == (0 if failure else 1 + int(with_preview))
            assert library.store.query_assets("local") == []
            assert library.store.query_assets("other", project="film") == []
            assert library.store.media_grant("local", digest_bytes(data), "media/video") is None
            if not failure:
                grant = library.store.media_grant("local", digest_bytes(data), "asset/file")
                assert grant is not None and grant.byte_size == len(data)
                assert library.store.media_grant("other", digest_bytes(data), "asset/file") is None
            assert library.vault.digests() == ([preview_digest] if with_preview else [])
            assert (root / "result_00001.txt").read_bytes() == data
            terminal_url = f"/api/library/terminal-results/{submitted['jobRef']}?scope=local"
            terminal_response = await client.get(terminal_url)
            assert terminal_response.status == 200
            terminal = await terminal_response.json()
            assert terminal["complete"] is (not failure)
            assert terminal["artifacts"] == (None if failure else status["artifactOffers"])
            if not failure:
                (record,) = library.store.query_assets(
                    "local", project="film", digest=digest_bytes(data)
                )[0]
                assert record.asset.digest == digest_bytes(data)
                assert record.asset.virtual_path == "mounts/output/result_00001.txt"
                assert dict(record.origin) == {
                    "kind": "produced",
                    "job": submitted["jobRef"],
                    "node": "save",
                }
                (offer,) = status["artifactOffers"]
                assert offer is not None
                expected_artifact = {
                    "nodeId": "save",
                    "digest": digest_bytes(data),
                    "name": "result_00001.txt",
                    "size": len(data),
                    "mediaType": "video/mp4",
                    "virtualPath": "mounts/output/result_00001.txt",
                    **(
                        {
                            "preview": {
                                "digest": preview_digest,
                                "name": "preview.png",
                                "size": len(preview_data),
                                "mediaType": "image/png",
                                "virtualPath": f"previews/{preview_digest[7:]}/preview.png",
                            }
                        }
                        if with_preview
                        else {}
                    ),
                }
                assert status["artifacts"] == [expected_artifact]
                assert offer == {
                    "token": offer["token"],
                    "scope": "local",
                    "jobRef": submitted["jobRef"],
                    "attemptId": 1,
                    "nodeId": "save",
                    "publication": 1,
                    "digests": sorted(
                        [digest_bytes(data), preview_digest]
                        if with_preview
                        else [digest_bytes(data)]
                    ),
                    "artifact": {**expected_artifact, "index": 0},
                    "complete": True,
                }
                assert "outputId" not in offer
                events = await (
                    await client.get(f"/api/jobs/by-ref/{submitted['jobRef']}/events?after=0")
                ).json()
                terminal_events = [
                    event
                    for event in events["events"]
                    if event["type"] == "job_state" and event["state"] == "completed"
                ]
                assert terminal_events[0]["artifactOffers"] == [offer]
        finally:
            await client.close()
        if failure == "catalog":
            with sqlite3.connect(database) as connection:
                connection.execute("DROP TRIGGER fail_output")
        restarted = await make_client(
            tmp_path,
            resolver=mounts,
            upload_writer=writer,
            project_folders_for=library.project_folders_for,
        )
        try:
            records = restarted.app[LIBRARY_KEY].store.query_assets("local", project="film")
            assert len(records) == (
                0 if failure == "revoked" else 1 + int(with_preview and not failure)
            )
            assert (await restarted.get("/api/jobs/client/save")).status == 404
            response = await restarted.get(terminal_url)
            assert response.status == 200 and await response.json() == terminal
            if not failure:
                assert offer is not None
                response = await restarted.get(
                    f"/api/library/result-offers/{offer['token']}?scope=local"
                )
                assert response.status == 200 and await response.json() == offer
            journals = list(library.vault.root.glob(".upload-observations/*.json"))
            assert len(journals) == (1 if failure == "revoked" else 0)
        finally:
            await restarted.close()

    run_scenario(scenario())


@pytest.mark.parametrize("disk_cache", [False, True])
def test_server_recomputes_cache_hits_with_missing_external_assets(
    tmp_path: Path, disk_cache: bool
) -> None:
    from dinkster_assets.value import ASSET_TYPE, register_asset_type

    payload = b"temporary cached asset"
    digest = digest_bytes(payload)

    class External(Node):
        calls = 0

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.cached_external",
                body=(Output("asset", TypeExpr.concrete(ASSET_TYPE)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            cls.calls += 1
            return cls.outputs(asset=AssetRef(digest, "temporary.bin", len(payload)))

    class Inline(Node):
        calls = 0

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.cached_inline",
                body=(Output("value", STRING),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            cls.calls += 1
            return cls.outputs(value="self-contained")

    nodes = (External, Inline)
    schemas = build_schemas(nodes)
    vault = AssetVault(tmp_path / "vault")
    with vault.writer(digest) as writer:
        writer.write(payload)
        writer.commit()

    def engine(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, vault)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=DiskCacheStore(tmp_path / "execution-cache", registry)
            if disk_cache
            else MemoryLRUCache(),
            on_event=on_event,
        )

    async def submit(client: TestClient, job_id: str, node_type: str) -> dict[str, object]:
        response = await client.post(
            "/api/jobs",
            json={
                "clientId": "cache",
                "jobId": job_id,
                "graph": {"nodes": {"node": {"nodeType": node_type, "inputs": {}}}},
                "targets": ["node"],
            },
        )
        assert response.status == 202
        while True:
            status = await (await client.get(f"/api/jobs/cache/{job_id}")).json()
            if status["state"] in {"completed", "failed", "cancelled"}:
                assert status["state"] == "completed", status
                return status
            await asyncio.sleep(0)

    async def scenario() -> None:
        library = ServerLibrary(vault, LibraryStore(tmp_path / "library.sqlite"))
        client = TestClient(TestServer(create_app(engine, schemas, library=library)))
        await client.start_server()
        try:
            await submit(client, "external-first", "test.cached_external")
            assert External.calls == 1
            await submit(client, "inline-first", "test.cached_inline")
            if disk_cache:
                await client.close()
                library = ServerLibrary(vault, LibraryStore(tmp_path / "library.sqlite"))
                client = TestClient(TestServer(create_app(engine, schemas, library=library)))
                await client.start_server()
            path = vault.resolve(digest)
            assert path is not None
            path.unlink()
            await submit(client, "external-second", "test.cached_external")
            assert External.calls == 2
            await submit(client, "inline-second", "test.cached_inline")
            assert Inline.calls == 1
        finally:
            await client.close()

    run_scenario(scenario())


def test_anonymous_vault_inventory_is_operator_only_and_does_not_grant_scope(
    tmp_path: Path,
) -> None:
    from dinkster_assets import MediaGrant
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    vault = AssetVault(tmp_path / "vault")
    anonymous = (b"first unknown bytes", b"second unknown content", b"third unknown")
    workflow = b'{"graphs": {"main": {}}}'
    observed = b"other project private content"
    corrupt = b"damaged anonymous content"
    for data in (*anonymous, workflow, observed, corrupt):
        with vault.writer(digest_bytes(data)) as writer:
            writer.write(data)
            writer.commit()
    path = vault.resolve(digest_bytes(corrupt))
    assert path is not None
    path.write_bytes(b"wrong bytes")
    store = LibraryStore(tmp_path / "library.sqlite")
    store.create("other", "Private workflow", digest_bytes(workflow), WORKFLOW_MEDIA_TYPE)
    store.record_asset(
        "other",
        AssetRef(digest_bytes(observed), "private.bin", len(observed)),
        original_name="private.bin",
        kind="asset/file",
        project="film",
        origin={"kind": "unknown"},
    )
    store.close()
    capabilities = {
        "local": frozenset({"assets:read", "settings:write"}),
        "other": frozenset({"assets:read"}),
    }
    authenticator = StaticBearerAuthenticator(
        {
            "operator": Principal("operator", capabilities),
            "reader": Principal("reader", {"local": frozenset({"assets:read"})}),
            "agent": Principal("agent", capabilities, kind="agent"),
            "delegated": Principal("delegated", capabilities, delegation_id="delegation"),
        }
    )

    async def scenario() -> None:
        for _ in range(2):
            library = ServerLibrary(vault=vault, store=LibraryStore(tmp_path / "library.sqlite"))
            app = create_app(make_engine, SCHEMAS, library=library, authenticator=authenticator)
            client = TestClient(TestServer(app))
            await client.start_server()
            image = BytesIO()
            Image.new("RGB", (3, 2), "green").save(image, format="PNG")
            image_bytes = image.getvalue()
            with vault.writer(digest_bytes(image_bytes)) as writer:
                writer.write(image_bytes)
                writer.commit()
            library.store.grant_media(
                MediaGrant(
                    "other",
                    digest_bytes(image_bytes),
                    "media/image",
                    "image/png",
                    "png",
                    len(image_bytes),
                ),
                image_bytes,
            )
            headers = {"Authorization": "Bearer operator"}
            params = {"source": "unrecorded", "scope": "local", "limit": "1"}
            try:
                for token in ("reader", "agent", "delegated"):
                    response = await client.get(
                        "/api/assets/catalog",
                        params=params,
                        headers={"Authorization": f"Bearer {token}"},
                    )
                    assert response.status == 403
                found = []
                cursor = None
                for _page in range(len(anonymous) + 1):
                    query = {**params, **({"cursor": cursor} if cursor else {})}
                    response = await client.get(
                        "/api/assets/catalog", params=query, headers=headers
                    )
                    assert response.status == 200
                    assert response.headers["Cache-Control"] == "no-store"
                    body = await response.json()
                    assert body["source"] == "unrecorded"
                    assert len(body["assets"]) == 1
                    item = body["assets"][0]
                    found.append(item["asset"]["digest"])
                    data = next(data for data in anonymous if digest_bytes(data) == found[-1])
                    assert item == {
                        "asset": AssetRef(found[-1], found[-1].split(":")[1], len(data)).to_wire(),
                        "aliases": [found[-1].split(":")[1]],
                        "observations": [],
                    }
                    assert str(tmp_path) not in json.dumps(body)
                    cursor = body.get("cursor")
                    if cursor is None:
                        break
                    for changed in ({"source": "scoped"}, {"q": "different"}):
                        response = await client.get(
                            "/api/assets/catalog",
                            params={**params, "cursor": cursor, **changed},
                            headers=headers,
                        )
                        assert response.status == 400
                assert cursor is None
                assert found == sorted((digest_bytes(data) for data in anonymous), reverse=True)
                response = await client.get(
                    "/api/assets/catalog", params={**params, "q": found[1]}, headers=headers
                )
                assert [item["asset"]["digest"] for item in (await response.json())["assets"]] == [
                    found[1]
                ]
                for changed in (
                    {"scope": "other"},
                    {"project": "film"},
                    {"since": "0"},
                    {"kind": "asset/file"},
                    {"origin": "unknown"},
                    {"source": "invalid"},
                ):
                    response = await client.get(
                        "/api/assets/catalog", params={**params, **changed}, headers=headers
                    )
                    assert response.status == 400
                response = await client.get("/api/assets/catalog?scope=local", headers=headers)
                assert (await response.json())["assets"] == []
                assert library.store.query("local") == []
                assert library.store.query_assets("local") == []
                for digest in found:
                    assert library.store.media_grant("local", digest, "media/image") is None
            finally:
                await client.close()

    run_scenario(scenario())


def test_upload_and_fetch_roundtrip(tmp_path: Path) -> None:
    """Upload returns the canonical digest (201 new, 200 already-held);
    fetch serves the bytes back under the immutable-cache contract."""

    async def scenario() -> None:
        client = await make_client(tmp_path)
        try:
            body = b'{"graphs": {"main": {"nodes": {}}}}'
            digest = digest_bytes(body)
            resp = await client.post(
                "/api/assets",
                data=body,
                headers={"Content-Type": WORKFLOW_MEDIA_TYPE},
            )
            assert resp.status == 201
            assert await resp.json() == {"digest": digest}
            # Idempotent: same bytes again is a cheap 200, same digest.
            resp = await client.post("/api/assets", data=body)
            assert resp.status == 200
            assert await resp.json() == {"digest": digest}

            resp = await client.get(f"/api/assets/{digest}")
            assert resp.status == 200
            assert await resp.read() == body
            assert resp.headers["ETag"] == f'"{digest}"'
            assert resp.headers["Cache-Control"] == "private, max-age=31536000, immutable"
            # Digest-immutable: If-None-Match short-circuits to 304.
            resp = await client.get(
                f"/api/assets/{digest}", headers={"If-None-Match": f'"{digest}"'}
            )
            assert resp.status == 304

            assert (await client.get(f"/api/assets/{DIGEST_B}")).status == 404
            assert (await client.get("/api/assets/sha256:abc")).status == 400
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("named", [False, True])
def test_media_upload_succeeds_when_another_instance_finishes_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    async def scenario() -> None:
        folder = tmp_path / "imports"
        folder.mkdir()
        mounts = MountTable()
        mounts.add(MountDef("imports", folder, "readwrite"))
        mounts.scan("imports")
        client = await make_client(
            tmp_path,
            resolver=mounts,
            upload_writer=AssetWriter(mounts) if named else None,
            project_folders_for=(lambda _project: AssetFolderContext(("imports",)))
            if named
            else None,
        )
        library = client.app[LIBRARY_KEY]
        peer = replace(library, store=LibraryStore(tmp_path / "library.sqlite"))
        record = library.store.record_asset

        def record_then_recover(*args: Any, **kwargs: Any) -> object:
            observation = record(*args, **kwargs)
            journal = peer.vault.root / ".upload-observations" / f"{observation.id}.json"
            assert journal.exists()
            recover_asset_observations(peer)
            assert not journal.exists()
            return observation

        try:
            monkeypatch.setattr(library.store, "record_asset", record_then_recover)
            image = BytesIO()
            Image.new("RGB", (3, 2), (21, 50, 100)).save(image, format="PNG")
            data = image.getvalue()
            response = await client.post(
                "/api/assets/media?scope=local&name=portrait.png&kind=media/image",
                data=data,
                headers={"Content-Type": "image/png"},
            )
            assert response.status == 201, await response.text()
            digest = digest_bytes(data)
            assert (await response.json())["asset"]["digest"] == digest
            (observation,) = peer.store.query_assets("local", digest=digest)[0]
            assert observation.asset.name == "portrait.png"
            path = folder / "portrait.png" if named else peer.vault.resolve(digest)
            assert path is not None and path.read_bytes() == data
        finally:
            peer.store.close()
            await client.close()

    run_scenario(scenario())


def test_named_model_upload_streams_to_folder_without_redirecting_workflows(tmp_path: Path) -> None:
    header = json.dumps(
        {"weights": {"dtype": "F32", "shape": [300_000], "data_offsets": [0, 1_200_000]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    data = len(header).to_bytes(8, "little") + header + bytes(1_200_000)

    async def scenario() -> None:
        root = tmp_path / "imports"
        root.mkdir()
        mounts = MountTable()
        mounts.add(MountDef("imports", root, "readwrite"))
        mounts.scan("imports")
        client = await make_client(
            tmp_path,
            resolver=mounts,
            upload_writer=AssetWriter(mounts),
            project_folders_for=lambda _project: AssetFolderContext(("imports",)),
        )
        try:
            # The same bytes added to a folder again reuse the copy already there.
            for folder, expected, status in (
                ("", "model.safetensors", 201),
                ("", "model.safetensors", 200),
                ("checkpoints", "checkpoints/model.safetensors", 201),
            ):

                async def chunks():
                    for start in range(0, len(data), 70_001):
                        yield data[start : start + 70_001]

                response = await client.post(
                    "/api/assets",
                    params={"scope": "local", "name": "model.safetensors", "folder": folder},
                    data=chunks(),
                    headers={"Content-Type": "application/octet-stream"},
                )
                assert response.status == status, await response.text()
                result = await response.json()
                assert result["digest"] == digest_bytes(data)
                assert result["asset"] == {
                    "digest": digest_bytes(data),
                    "name": Path(expected).name,
                    "size": len(data),
                    "mediaType": "application/octet-stream",
                    "virtualPath": "mounts/imports/" + expected,
                }
                assert (root / expected).read_bytes() == data
                response = await client.get("/api/assets/" + result["digest"])
                assert response.status == 200
                assert await response.read() == data
            library = client.app[LIBRARY_KEY]
            assert library.vault.digests() == []
            grant = library.store.media_grant("local", digest_bytes(data), "asset/file")
            assert grant is not None and grant.byte_size == len(data)
            assert library.store.media_grant("local", digest_bytes(data), "media/image") is None
            assert library.store.media_grant("local", digest_bytes(data), "media/video") is None
            assert not list(library.vault.root.glob(".media-upload-*"))
            workflow = b'{"graphs":{"main":{"nodes":{}}}}'
            response = await client.post(
                "/api/assets", data=workflow, headers={"Content-Type": WORKFLOW_MEDIA_TYPE}
            )
            assert response.status == 201
            assert await response.json() == {"digest": digest_bytes(workflow)}
            workflow_path = library.vault.resolve(digest_bytes(workflow))
            assert workflow_path is not None
            assert workflow_path.read_bytes() == workflow
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("published,changed", ((False, False), (True, False), (True, True)))
def test_upload_catalog_survives_process_exit_at_publication(
    tmp_path: Path, published: bool, changed: bool
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio, os, runpy, sys
from pathlib import Path
from io import BytesIO
from PIL import Image
from dinkster_assets import AssetWriter, MountDef, MountTable
from dinkster_protocol import AssetFolderContext

make_client = runpy.run_path('tests/test_workflow_library.py')['make_client']
root = Path(sys.argv[1])
folder = root / 'imports'
folder.mkdir()
mounts = MountTable()
mounts.add(MountDef('imports', folder, 'readwrite'))
mounts.scan('imports')
link = os.link
def interrupted(source, destination, **kwargs):
    if Path(destination).name == 'portrait.png':
        if sys.argv[2] == 'True':
            link(source, destination, **kwargs)
        os._exit(86)
    return link(source, destination, **kwargs)
os.link = interrupted
async def upload():
    client = await make_client(root, resolver=mounts, upload_writer=AssetWriter(mounts),
        project_folders_for=lambda project: AssetFolderContext(('imports',)))
    image = BytesIO()
    Image.new('RGB', (3, 2), (21, 50, 100)).save(image, format='PNG')
    await client.post('/api/assets/media?scope=local&name=portrait.png&kind=media/image',
        data=image.getvalue(), headers={'Content-Type': 'image/png'})
# This crash-injection child is bounded by subprocess.run(timeout=30) in its parent.
asyncio.run(upload())
""",
            str(tmp_path),
            str(published),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 86, result.stdout + result.stderr
    folder = tmp_path / "imports"
    assert (folder / "portrait.png").exists() == published
    if changed:
        (folder / "portrait.png").write_bytes(b"replaced after publication")

    async def scenario() -> None:
        mounts = MountTable()
        mounts.add(MountDef("imports", folder, "readwrite"))
        # Recover a published upload before the destination's first scan.
        client = await make_client(
            tmp_path,
            resolver=mounts,
            upload_writer=AssetWriter(mounts),
            project_folders_for=lambda _project: AssetFolderContext(("imports",)),
        )
        try:
            # Finish startup recovery before isolating the read-only catalog request.
            async with asyncio.timeout(10):
                while True:
                    status = await (await client.get("/api/library/storage")).json()
                    if status["lastPolicyCollection"] is not None:
                        break
                    await asyncio.sleep(0.01)
            # Isolate the catalog read from legitimate background recovery once
            # the mount is ready. The GET must not need the publication lock.
            async with client.app[LIBRARY_KEY].media_ingest_lock, asyncio.timeout(5):
                response = await client.get("/api/assets/catalog?scope=local")
                assert response.status == 200
                assert len((await response.json())["assets"]) == int(published and not changed)
                mounts.scan("imports")
                with sqlite3.connect(tmp_path / "library.sqlite") as connection:
                    before = tuple(connection.iterdump())
                response = await client.get("/api/assets/catalog?scope=local")
                assert response.status == 200
                assert len((await response.json())["assets"]) == int(published and not changed)
                with sqlite3.connect(tmp_path / "library.sqlite") as connection:
                    assert tuple(connection.iterdump()) == before

            response = await client.put("/api/library/storage/policy", json={"limitBytes": None})
            assert response.status == 200
            async with asyncio.timeout(10):
                while True:
                    status = await (await client.get("/api/library/storage")).json()
                    if status["lastPolicyCollection"] is not None:
                        break
                    await asyncio.sleep(0.01)
            response = await client.get("/api/assets/catalog?scope=local")
            assert response.status == 200
            assets = (await response.json())["assets"]
            image = BytesIO()
            Image.new("RGB", (3, 2), (21, 50, 100)).save(image, format="PNG")
            body = image.getvalue()
            recovered = published and not changed
            assert len(assets) == int(recovered)
            grant = client.app[LIBRARY_KEY].store.media_grant(
                "local", digest_bytes(body), "media/image"
            )
            assert (grant is not None) == recovered
            if recovered:
                assert assets[0]["asset"]["digest"] == digest_bytes(body)
                assert assets[0]["aliases"] == ["portrait.png"]
                assert len(assets[0]["observations"]) == 1
                response = await client.get("/api/assets/" + digest_bytes(body))
                assert response.status == 200 and await response.read() == body
                assert client.app[LIBRARY_KEY].vault.digests() == []
        finally:
            await client.close()

    run_scenario(scenario())


def test_asset_availability_is_read_only_and_checks_local_identity(tmp_path: Path) -> None:
    class FetchOnResolve:
        def resolve(self, _digest: str) -> Path | None:
            raise AssertionError("availability must not call the acquisition resolver")

    async def scenario() -> None:
        root = tmp_path / "source"
        root.mkdir()
        mounted_body = b"mounted original"
        mounted = root / "same-name.bin"
        mounted.write_bytes(mounted_body)
        mounts = MountTable()
        mounts.add(MountDef("source", root, "read"))
        mounts.scan("source")
        client = await make_client(tmp_path, resolver=FetchOnResolve(), local_resolver=mounts)
        vault_body = b"vault original"
        missing_body = b"same name is not identity"
        digests = [digest_bytes(body) for body in (mounted_body, missing_body, vault_body)]
        try:
            client.app[LIBRARY_KEY].store.grant_asset("local", digests[0], mounted)
            upload = await client.post("/api/assets", data=vault_body)
            assert upload.status == 201
            vault = client.app[LIBRARY_KEY].vault
            for step, expected in enumerate(
                (
                    ["available", "missing", "available"],
                    ["missing", "missing", "available"],
                    ["available", "missing", "available"],
                    ["missing", "missing", "missing"],
                )
            ):
                # Background publication may create leases; the read must not need its lock.
                async with client.app[LIBRARY_KEY].media_ingest_lock, asyncio.timeout(5):
                    before = sorted(
                        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*")
                    )
                    catalog_before = client.app[LIBRARY_KEY].store.query_assets("local")
                    response = await client.get(
                        "/api/assets/availability",
                        params=[
                            ("scope", "local"),
                            *[("digest", digest) for digest in digests],
                            ("digest", digests[0]),
                        ],
                    )
                    assert response.status == 200, await response.text()
                    assert response.headers["Cache-Control"] == "no-store"
                    result = await response.json()
                    assert result == {
                        "assets": [
                            {"digest": digest, "status": status}
                            for digest, status in zip(digests, expected, strict=True)
                        ]
                    }
                    assert str(tmp_path) not in json.dumps(result)
                    assert client.app[LIBRARY_KEY].store.query_assets("local") == catalog_before
                    assert (
                        sorted(
                            path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*")
                        )
                        == before
                    )
                if step == 0:
                    # Same filename, size and mtime still cannot substitute different bytes.
                    previous = mounted.stat()
                    replacement = root / "replacement.bin"
                    replacement.write_bytes(b"mounted replaced")
                    os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
                    replacement.replace(mounted)
                elif step == 1:
                    (root / "renamed.bin").write_bytes(mounted_body)
                    mounts.scan("source")
                elif step == 2:
                    mounts.remove("source")
                    assert not vault.has(digests[0]) and not vault.has(digests[1])
                    path = vault.resolve(digests[-1])
                    assert path is not None
                    path.write_bytes(b"vault replaced")

            for query in (
                [("scope", "local")],
                [("digest", "not-a-digest")],
                [("digest", digests[0]), ("acquireAssets", digests[0])],
                [("digest", digests[0]), ("scope", "local"), ("scope", "other")],
            ):
                response = await client.get("/api/assets/availability", params=query)
                assert response.status == 400
            assert not list(vault.root.glob(".ingest-*"))
            assert not (vault.root / ".upload-observations").exists()
        finally:
            await client.close()

    run_scenario(scenario())


def test_asset_catalog_persists_aliases_and_pages_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from dinkster_server import library as library_module

    async def scenario() -> None:
        root = tmp_path / "imports"
        root.mkdir()
        mounts = MountTable()
        mounts.add(MountDef("imports", root, "readwrite"))
        mounts.scan("imports")
        client = await make_client(
            tmp_path,
            resolver=mounts,
            upload_writer=AssetWriter(mounts),
            project_folders_for=lambda _project: AssetFolderContext(("imports",)),
        )
        bodies = (b"alpha", b"beta", b"alpha", b"gamma")
        names = ("first.bin", "second.bin", "alias.bin", "last.bin")
        try:
            for observed_at, name, body in zip(
                (100.0, 110.0, 120.0, 130.0), names, bodies, strict=True
            ):
                with monkeypatch.context() as patch:
                    patch.setattr(
                        library_module, "time", SimpleNamespace(time=lambda now=observed_at: now)
                    )
                    # The alias goes to its own folder: the same bytes added to
                    # one folder again reuse the copy already there.
                    response = await client.post(
                        "/api/assets",
                        params={
                            "scope": "local",
                            "name": name,
                            **({"folder": "copies"} if name == "alias.bin" else {}),
                        },
                        data=body,
                    )
                assert response.status == 201, await response.text()
            response = await client.get("/api/assets/catalog?scope=local")
            assert response.status == 200, await response.text()
            before = await response.json()
            assert [item["asset"]["digest"] for item in before["assets"]] == [
                digest_bytes(b"gamma"),
                digest_bytes(b"alpha"),
                digest_bytes(b"beta"),
            ]
            assert before["assets"][1]["aliases"] == ["first.bin", "alias.bin"]
            assert [item["origin"] for item in before["assets"][1]["observations"]] == [
                {"kind": "upload"},
                {"kind": "upload"},
            ]
            assert str(root) not in json.dumps(before)
            assert client.app[LIBRARY_KEY].vault.digests() == []
            assert client.app[LIBRARY_KEY].store.query("local") == []
        finally:
            await client.close()

        client = await make_client(
            tmp_path,
            resolver=mounts,
            upload_writer=AssetWriter(mounts),
            project_folders_for=lambda _project: AssetFolderContext(("imports",)),
        )
        try:
            assert await (await client.get("/api/assets/catalog?scope=local")).json() == before
            seen = []
            cursor = None
            for _page in range(3):
                params = {"scope": "local", "limit": "1"}
                if cursor:
                    params["cursor"] = cursor
                response = await client.get("/api/assets/catalog", params=params)
                assert response.status == 200
                page = await response.json()
                seen.extend(page["assets"])
                cursor = page.get("cursor")
                if _page == 0:
                    mismatch = await client.get(
                        "/api/assets/catalog", params={**params, "cursor": cursor, "q": "alias"}
                    )
                    assert mismatch.status == 400
            assert seen == before["assets"]
            assert cursor is None
            middle = before["assets"][1]["observations"][-1]["created"]
            for query, expected in (
                (
                    {"q": "ALIAS", "kind": "asset/file", "origin": "upload"},
                    [digest_bytes(b"alpha")],
                ),
                ({"since": str(middle), "until": str(middle)}, [digest_bytes(b"alpha")]),
                ({"kind": "media/image"}, []),
                ({"origin": "download"}, []),
                ({"project": "other"}, []),
                ({"scope": "other"}, []),
            ):
                response = await client.get(
                    "/api/assets/catalog", params={"scope": "local", **query}
                )
                assert response.status == 200
                assert [
                    item["asset"]["digest"] for item in (await response.json())["assets"]
                ] == expected
            for query in ({"since": "nan"}, {"until": "inf"}, {"since": "2", "until": "1"}):
                response = await client.get(
                    "/api/assets/catalog", params={"scope": "local", **query}
                )
                assert response.status == 400
            for body in (b"alpha", b"beta", b"gamma"):
                response = await client.get("/api/assets/" + digest_bytes(body))
                assert response.status == 200
                assert await response.read() == body
        finally:
            await client.close()

    run_scenario(scenario())


def test_chunked_upload_reads_complete_png_body(tmp_path: Path) -> None:
    """A request read may return one buffered chunk before EOF.

    Exercise the real chunked HTTP path with the first chunk matching the
    truncated live upload size. The response identity, vault readback, and
    image decoder must all see the complete request body.
    """
    pixels = random.Random(1322).randbytes(320 * 320 * 3)
    encoded = BytesIO()
    Image.frombytes("RGB", (320, 320), pixels).save(encoded, "PNG", compress_level=0)
    body = encoded.getvalue()
    assert 300_000 < len(body) < 320_000

    async def chunks():
        boundaries = (78_840, 143_000, 225_000, len(body))
        start = 0
        for end in boundaries:
            yield body[start:end]
            start = end
            await asyncio.sleep(0.01)

    async def scenario() -> None:
        client = await make_client(tmp_path)
        try:
            digest = digest_bytes(body)
            resp = await client.post(
                "/api/assets",
                data=chunks(),
                headers={"Content-Type": "image/png"},
            )
            assert resp.status == 201
            assert await resp.json() == {"digest": digest}

            resp = await client.get(f"/api/assets/{digest}")
            assert resp.status == 200
            received = await resp.read()
            assert len(received) == len(body)
            assert received == body
            with Image.open(BytesIO(received)) as decoded:
                decoded.load()
                assert decoded.size == (320, 320)
                assert decoded.mode == "RGB"
        finally:
            await client.close()

    run_scenario(scenario())


def test_asset_get_falls_through_to_resolver(tmp_path: Path) -> None:
    """A digest the vault does not hold streams from the fallback
    resolver (the filesystem-mounts seam) under the same digest-immutable
    contract - browsed mount files preview without a vault copy."""

    payload = b"mounted bytes " * 4096  # bigger than one would inline
    mounted = tmp_path / "mounted.bin"
    mounted.write_bytes(payload)
    digest = digest_bytes(payload)

    class OneFileResolver:
        def resolve(self, wanted: str) -> Path | None:
            return mounted if wanted == digest else None

    async def scenario() -> None:
        client = await make_client(tmp_path, resolver=OneFileResolver())
        try:
            client.app[LIBRARY_KEY].store.grant_asset("local", digest, mounted)
            resp = await client.get(f"/api/assets/{digest}")
            assert resp.status == 200
            assert await resp.read() == payload
            assert resp.headers["ETag"] == f'"{digest}"'
            assert resp.headers["Content-Length"] == str(len(payload))
            resp = await client.get(
                f"/api/assets/{digest}", headers={"If-None-Match": f'"{digest}"'}
            )
            assert resp.status == 304
            # Unknown everywhere is still a 404; a resolver hit whose file
            # vanished since resolve degrades to 404, never a 500.
            assert (await client.get(f"/api/assets/{DIGEST_B}")).status == 404
            mounted.unlink()
            resp = await client.get(f"/api/assets/{digest}")
            assert resp.status == 404
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("destination", ("anonymous", "named", "transfer"))
@pytest.mark.parametrize("limited", (False, True, None))
def test_upload_declared_digest_and_limits(
    tmp_path: Path, destination: str, limited: bool | None
) -> None:
    async def oversized_chunks():
        yield b"x" * 32
        await asyncio.sleep(0)
        yield b"x" * 65

    async def scenario() -> None:
        root = tmp_path / "imports"
        root.mkdir()
        mounts = MountTable()
        mounts.add(MountDef("imports", root, "readwrite"))
        mounts.scan("imports")
        client = await make_client(
            tmp_path,
            upload_limit=96,
            **(
                {}
                if limited is None
                else {"upload_limits": {"generic": 64, "media/image": 2**40} if limited else None}
            ),
            resolver=mounts,
            upload_writer=AssetWriter(mounts),
            project_folders_for=lambda _project: AssetFolderContext(("imports",)),
        )
        path = {
            "anonymous": "/api/assets",
            "named": "/api/assets?scope=local&name=source.bin",
            "transfer": "/api/assets/transfers?scope=local&name=source.bin",
        }[destination]
        headers = {"X-Dinkster-Source-Machine": "Sender"} if destination == "transfer" else {}
        try:
            guidance = await client.get("/api/assets/upload-limits")
            assert guidance.status == 200
            assert guidance.headers["Cache-Control"] == "no-store"
            expected_limits = {
                "generic": 96 if limited is None else 64,
                "media/image": 256 * 1024**2,
                "media/audio": 1024**3,
                "media/video": 1024**3,
                "media/model3d": 1024**3,
                "data/latent": 1024**3,
            }
            assert await guidance.json() == (None if limited is False else expected_limits)
            catalog = await (await client.get("/api/nodes")).json()
            assert catalog["dinkster"]["uploadLimits"] == (
                None if limited is False else expected_limits
            )
            body = b'{"graphs": {}}'
            resp = await client.post(
                path, data=body, headers={**headers, "X-Dinkster-Digest": DIGEST_B}
            )
            assert resp.status == (400 if destination == "anonymous" else 409)
            assert (await client.get(f"/api/assets/{digest_bytes(body)}")).status == 404
            if destination == "transfer":
                assert (await client.post(path, data=body, headers=headers)).status == 400
            headers["X-Dinkster-Digest"] = digest_bytes(body)
            resp = await client.post(path, data=body, headers=headers)
            assert resp.status == 201
            saved_files = sorted(entry.name for entry in root.iterdir())

            oversized = b"x" * 97
            headers["X-Dinkster-Digest"] = digest_bytes(oversized)
            for index, data in enumerate((oversized, oversized_chunks())):
                response = await client.post(path, data=data, headers=headers)
                expected = 413 if limited is not False else 201 if index == 0 else 200
                assert response.status == expected
            assert (await client.post(path, data=b"", headers=headers)).status == 400
            if destination == "named":
                assert (root / "source.bin").read_bytes() == body
                if limited is not False:
                    assert sorted(entry.name for entry in root.iterdir()) == saved_files
                else:
                    assert sorted(entry.read_bytes() for entry in root.glob("*.bin")) == [
                        oversized,
                        body,
                    ]
                assert client.app[LIBRARY_KEY].vault.digests() == []
            else:
                assert not (root / "source.bin").exists()
                expected_digests = [digest_bytes(body)]
                if limited is False:
                    expected_digests.append(digest_bytes(oversized))
                    fetched = await client.get(f"/api/assets/{digest_bytes(oversized)}")
                    assert await fetched.read() == oversized
                assert sorted(client.app[LIBRARY_KEY].vault.digests()) == sorted(expected_digests)
            assert not list(client.app[LIBRARY_KEY].vault.root.glob(".media-upload-*"))
            boundary = b"b" * 64
            accepted = await client.post("/api/assets", data=boundary)
            assert accepted.status == 201
            assert (await accepted.json())["digest"] == digest_bytes(boundary)
        finally:
            await client.close()

    run_scenario(scenario())


def test_project_node_catalog_defaults_to_installed_packs_and_preserves_explicit_selection(
    tmp_path: Path,
) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server import PackInfo
    from dinkster_server.auth import Principal, StaticBearerAuthenticator
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        schemas = {
            **SCHEMAS,
            "core.tool": NodeSchema("core.tool"),
            "other.tool": NodeSchema("other.tool"),
        }
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))
        app = create_app(
            make_engine,
            schemas,
            library=library,
            packs={"tools": PackInfo("Tools"), "other": PackInfo("Other", version="8.0")},
            node_packs={"test.echo": "tools", "other.tool": "other"},
            authenticator=StaticBearerAuthenticator(
                {
                    "writer": Principal(
                        "writer",
                        {"local": frozenset({"assets:read", "assets:write", "schemas:read"})},
                    ),
                    "reader": Principal("reader", {"local": frozenset({"assets:read"})}),
                }
            ),
        )
        add_project_routes(app, helper, engine_version="0.0.15")
        async with TestClient(
            TestServer(app), headers={"Authorization": "Bearer writer"}
        ) as client:
            await client.post("/api/projects", json={"id": "film"})
            writable = await (await client.get("/api/projects/film/needs")).json()
            assert writable["canWrite"] is True
            readonly = await (
                await client.get(
                    "/api/projects/film/needs", headers={"Authorization": "Bearer reader"}
                )
            ).json()
            assert readonly["canWrite"] is False
            assert readonly["hasInstalledNodes"] is True
            for project in ("default", "film"):
                fresh = await (await client.get(f"/api/nodes?project={project}")).json()
                assert set(fresh["nodes"]) == set(schemas)
                assert set(fresh["packs"]) == {"core", "tools", "other"}
            updated = await client.patch(
                "/api/projects/default",
                json={"revision": 1, "patch": {"packs": {"extra": ["wanted"]}}},
            )
            assert updated.status == 200, await updated.text()
            assert (await updated.json())["project"]["packs"]["allInstalled"] is True
            assert set(
                (await (await client.get("/api/projects/default/needs")).json())["extra"]
            ) == {"core", "tools", "other", "wanted"}
            assert set(
                (await (await client.get("/api/nodes?project=default")).json())["nodes"]
            ) == set(schemas)
            narrowed = await client.patch(
                "/api/projects/film",
                json={"revision": 1, "patch": {"packs": {"extra": [], "allInstalled": False}}},
            )
            assert narrowed.status == 200, await narrowed.text()
            document = {
                "format": "dinkster-workflow",
                "formatVersion": 1,
                "graphs": {"root": {"nodes": {"one": {"type": "test.echo"}}}},
                "environment": {
                    "nodes": {"test.echo": {"pack": "tools"}},
                    "packs": {"tools": {"version": "1.2.3"}, "other": {"version": "9.0"}},
                },
            }
            digest = (
                await (await client.post("/api/assets", data=json.dumps(document).encode())).json()
            )["digest"]
            saved = await client.post(
                "/api/library",
                json={
                    "scope": "local",
                    "name": "Film",
                    "digest": digest,
                    "mediaType": WORKFLOW_MEDIA_TYPE,
                    "project": "film",
                },
            )
            assert saved.status == 201, await saved.text()
            film = await (await client.get("/api/nodes?project=film")).json()
            assert set(film["nodes"]) == {"core.tool", "test.echo"}
            assert set(film["packs"]) == {"core", "tools"}
            default = await (await client.get("/api/nodes?project=default")).json()
            assert set(default["nodes"]) == set(schemas)
            assert set(default["packs"]) == {"core", "tools", "other"}
            assert len((await (await client.get("/api/nodes")).json())["nodes"]) == 3
            added = await client.patch(
                "/api/projects/film", json={"revision": 2, "patch": {"packs": {"extra": ["other"]}}}
            )
            assert added.status == 200, await added.text()
            assert set(
                (await (await client.get("/api/nodes?project=film")).json())["nodes"]
            ) == set(schemas)
            assert await (await client.get("/api/nodes?project=default")).json() == default
            removed = await client.patch(
                "/api/projects/film", json={"revision": 3, "patch": {"packs": {"extra": []}}}
            )
            assert removed.status == 200
            assert await (await client.get("/api/nodes?project=film")).json() == film
            document.pop("environment")
            replacement = (
                await (await client.post("/api/assets", data=json.dumps(document).encode())).json()
            )["digest"]
            record = await saved.json()
            library.store.update("local", record["id"], record["revision"], digest=replacement)
            unstamped = await (await client.get("/api/projects/film/needs")).json()
            assert [pack["pack"] for pack in unstamped["packs"]] == ["tools"]
            assert unstamped["packs"][0]["version"] is None
            assert unstamped["unknown"] == []
            assert await (await client.get("/api/nodes?project=film")).json() == film
            document = {
                "format": "dinkster-workflow",
                "formatVersion": 1,
                "graphs": {"root": {"nodes": {"one": {"type": "absent.tool"}}}},
                "environment": {
                    "nodes": {"absent.tool": {"pack": "absent"}},
                    "packs": {"absent": {"version": "2.0"}, "unused": {"version": "3.0"}},
                },
            }
            digest = (
                await (await client.post("/api/assets", data=json.dumps(document).encode())).json()
            )["digest"]
            missing_pack = await client.post(
                "/api/library",
                json={
                    "scope": "local",
                    "name": "Missing pack",
                    "digest": digest,
                    "mediaType": WORKFLOW_MEDIA_TYPE,
                    "project": "film",
                },
            )
            assert missing_pack.status == 201, await missing_pack.text()
            needs = await (await client.get("/api/projects/film/needs")).json()
            assert {(pack["pack"], pack["version"]) for pack in needs["packs"]} == {
                ("tools", None),
                ("absent", "2.0"),
            }
            assert needs["unknown"] == []
            assert needs["installed"] == [
                {"pack": "core", "version": None},
                {"pack": "other", "version": "8.0"},
                {"pack": "tools", "version": None},
            ]
            assert (await (await client.get("/api/projects/default/needs")).json())[
                "installed"
            ] == needs["installed"]
            assert await (await client.get("/api/nodes?project=film")).json() == film
            document["environment"]["packs"]["absent"]["version"] = 2
            invalid_digest = (
                await (await client.post("/api/assets", data=json.dumps(document).encode())).json()
            )["digest"]
            invalid_record = await missing_pack.json()
            library.store.update(
                "local", invalid_record["id"], invalid_record["revision"], digest=invalid_digest
            )
            invalid = await (await client.get("/api/projects/film/needs")).json()
            assert invalid["unknown"] == [{"scope": "local", "id": invalid_record["id"]}]
            assert [pack["pack"] for pack in invalid["packs"]] == ["tools"]
            assert (await client.get("/api/nodes?project=missing")).status == 404
            restored = await client.patch(
                "/api/projects/film",
                json={"revision": 4, "patch": {"packs": {"extra": [], "allInstalled": True}}},
            )
            assert restored.status == 200, await restored.text()
            assert set(
                (await (await client.get("/api/nodes?project=film")).json())["nodes"]
            ) == set(schemas)
        empty_library = ServerLibrary(
            AssetVault(tmp_path / "empty-vault"), LibraryStore(tmp_path / "empty.sqlite")
        )
        empty_app = create_app(
            make_engine, {}, library=empty_library, packs={"metadata": PackInfo("Metadata")}
        )
        add_library_project_routes(empty_app, tmp_path / "empty", engine_version="0.0.15")
        async with TestClient(TestServer(empty_app)) as client:
            empty = await (await client.get("/api/projects/default/needs")).json()
            assert empty["hasInstalledNodes"] is False
            assert empty["canWrite"] is True
        library.store.close()

    with LibraryClient(tmp_path / "library") as helper:
        run_scenario(scenario())


@pytest.mark.parametrize("indexed", [False, True])
def test_workflow_facts_keep_model_locations_without_forcing_hashing(
    tmp_path: Path, indexed: bool
) -> None:
    from dinkster_schema import AssetWidget
    from dinkster_server.workflow_facts import workflow_facts

    root = tmp_path / "models"
    root.mkdir()
    payload = b"a model with a known independent content identity"
    (root / "first.safetensors").write_bytes(payload)
    table = MountTable()
    table.add(MountDef("models", root, "read"), kind="model/checkpoint")
    if indexed:
        table.scan("models")
    library = ServerLibrary(AssetVault(tmp_path / "vault"), make_store(tmp_path), resolver=table)
    schema = NodeSchema(
        "loader", body=(Input("model", STRING, widget=AssetWidget(kind="model/checkpoint")),)
    )
    document = {
        "format": "dinkster-workflow",
        "formatVersion": 1,
        "graphs": {
            "nested": {
                "nodes": {
                    "load": {
                        "type": "loader",
                        "values": {
                            "model": ["first.safetensors", "missing.safetensors"],
                        },
                    }
                }
            }
        },
        "environment": {
            "nodes": {"loader": {"pack": "tools"}},
            "packs": {"tools": {"version": "1.2.3"}},
        },
        "view": {"image": "https://example.invalid/not-a-machine-path"},
    }
    try:
        encoded = json.dumps(document).encode()
        facts = workflow_facts(encoded, digest_bytes(encoded), {"loader": schema}, library)
        assert facts is not None
        assert facts["models"] == [
            {
                "location": '["nested", "load", "model", 0]',
                "name": "first.safetensors",
                "kind": "model/checkpoint",
                "digest": digest_bytes(payload) if indexed else None,
            },
            {
                "location": '["nested", "load", "model", 1]',
                "name": "missing.safetensors",
                "kind": "model/checkpoint",
                "digest": None,
            },
        ]
        assert facts["machinePaths"] is False
        assert isinstance(
            table.bind_name("first.safetensors", "model/checkpoint"),
            AssetRef if indexed else LocalAssetRef,
        )
        document["view"]["path"] = "C:\\models\\first.safetensors"
        encoded = json.dumps(document).encode()
        facts = workflow_facts(encoded, digest_bytes(encoded), {"loader": schema}, library)
        assert facts is not None
        assert facts["machinePaths"] is True
        assert workflow_facts(encoded, digest_bytes(encoded), {}, library) is None
    finally:
        library.store.close()


@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        (None, None),
        ({"environment": "main", "snapshot": "2"}, None),
        ({"environment": "a" * 32, "snapshot": "2"}, None),
        (
            {"environment": "a" * 32, "snapshot": "7", "identityVersion": 1},
            {"id": "a" * 32, "snapshot": "7"},
        ),
    ],
)
def test_active_environment_is_explicit_and_does_not_bind_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identity, expected
) -> None:

    if identity is None:
        monkeypatch.delenv("DINKSTER_ENGINE_IDENTITY", raising=False)
    else:
        monkeypatch.setenv("DINKSTER_ENGINE_IDENTITY", json.dumps(identity))

    async def scenario() -> None:
        library = ServerLibrary(
            AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library.sqlite")
        )
        app = create_app(make_engine, SCHEMAS, library=library)
        add_library_project_routes(app, tmp_path / "library", engine_version="0.0.17")
        async with TestClient(TestServer(app)) as client:
            before = await (await client.get("/api/projects")).json()
            response = await client.get("/api/environment")
            assert response.status == 200
            assert await response.json() == {"environment": expected}
            assert await (await client.get("/api/projects")).json() == before
            assert before["items"][0]["environment"] is None

    run_scenario(scenario())


@pytest.mark.parametrize("managed,selected", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("installation", [False, True, "other-library", "unknown"])
def test_project_runs_record_managed_snapshot_without_reassigning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    managed: bool,
    selected: bool,
    installation: bool | str,
) -> None:
    from datetime import UTC, datetime

    from dinkster_supervisor.environment_stores import (
        installation_environment_ids,
        register_installation,
    )

    old, new, foreign = (tmp_path / name for name in ("old", "new", "foreign"))
    store = tmp_path / "store"
    store.mkdir()
    for root, identity in ((old, "a" * 32), (new, "b" * 32), (foreign, "c" * 32)):
        root.mkdir()
        (root / "environment-id").write_text(identity)
        (root / "environment.json").write_text(json.dumps({"libraryRoot": str(tmp_path)}))
        (root / "store").write_text(str(store))
    (store / "projects.json").write_text(
        json.dumps(
            {
                "format": "dinkster.store/1",
                "projects": list(map(str, (old, new, foreign))),
            }
        )
    )
    if installation == "other-library":
        (old / "environment.json").write_text(
            json.dumps({"libraryRoot": str(tmp_path / "other-library")})
        )
    register_installation(
        store, tmp_path / "current", [new] if installation == "unknown" else [old, new]
    )
    # A pruned release still belongs to its installation; an independent one does not.
    for child in old.iterdir():
        child.unlink()
    old.rmdir()

    async def scenario() -> None:
        for index, (identifier, snapshot) in enumerate(
            (
                ("a" * 32, "2"),
                ("a" * 32, "9"),
                ("b" * 32, "2"),
                ("a" * 32, "9"),
                ("c" * 32, "2"),
                ("a" * 32, "9"),
            )
        ):
            monkeypatch.setenv(
                "DINKSTER_ENGINE_IDENTITY",
                json.dumps(
                    {
                        "environment": identifier,
                        "snapshot": snapshot,
                        **({"identityVersion": 1} if managed and index != 5 else {}),
                        **(
                            {"installationEnvironments": sorted(installation_environment_ids(new))}
                            if installation and identifier != "c" * 32
                            else {}
                        ),
                    }
                ),
            )
            app = create_app(make_engine, SCHEMAS)
            add_library_project_routes(app, tmp_path, engine_version="0.0.17")
            async with TestClient(TestServer(app)) as client:
                before = (await (await client.get("/api/projects/default")).json())["project"]
                if selected and index == 0:
                    selection = await client.patch(
                        "/api/projects/default",
                        json={
                            "revision": before["revision"],
                            "patch": {"environment": {"id": identifier}},
                        },
                    )
                    assert selection.status == 200, await selection.text()
                    before = (await selection.json())["project"]
                    assert before["environment"] == {
                        "id": identifier,
                        "lastSnapshot": None,
                        "lastRunAt": None,
                    }
                other = await client.post("/api/projects", json={"id": "other"})
                assert other.status == 200
                other_project = (await other.json())["project"]
                started = datetime.now(UTC)
                submitted = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "client",
                        "jobId": "run",
                        "project": "default",
                        "graph": {
                            "nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                        },
                        "targets": ["echo"],
                    },
                )
                assert submitted.status == 202, await submitted.text()
                async with asyncio.timeout(5):
                    while True:
                        job = await (await client.get("/api/jobs/client/run")).json()
                        if job["state"] in ("completed", "failed"):
                            break
                        await asyncio.sleep(0.01)
                after = (await (await client.get("/api/projects/default")).json())["project"]
                if managed and (index >= 4 or (index == 2 and installation is not True)):
                    assert job["state"] == "failed"
                    assert ("another installation" if index != 5 else "cannot identify") in (
                        job["error"]["message"]
                    )
                    if index != 5:
                        assert job["error"]["kind"] == "project-environment"
                        assert "Open it from Projects to run it there." in job["error"]["message"]
                    assert job["nodeStates"] == {}
                    assert "outputs" not in job
                    assert after == before
                else:
                    assert job["state"] == "completed", job
                    assert job["outputs"]["echo"]["out"]["value"] == "x"
                    if managed:
                        assert after["environment"]["id"] == identifier
                        assert after["environment"]["lastSnapshot"] == snapshot
                        assert (
                            started
                            <= datetime.fromisoformat(after["environment"]["lastRunAt"])
                            <= datetime.now(UTC)
                        )
                        assert after["revision"] == before["revision"] + 1
                    else:
                        assert after == before
                assert (await (await client.get("/api/projects/other")).json())["project"] == (
                    other_project
                )

    run_scenario(scenario())


@pytest.mark.parametrize("delete_files", [False, True])
def test_project_deletion_stops_runs_and_board_sessions_before_removing_records(
    tmp_path: Path,
    delete_files: bool,
) -> None:

    from dinkster.serve import _add_collaboration_routes

    async def scenario() -> None:
        started, cancelling, released = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def prepare(project: str) -> None:
            if project == "film":
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelling.set()
                    await released.wait()
                    raise

        app = create_app(make_engine, SCHEMAS, prepare_project_run=prepare)
        add_library_project_routes(app, tmp_path, engine_version="0.0.17")
        assert _add_collaboration_routes(app, tmp_path / "sessions.sqlite")
        async with TestClient(TestServer(app)) as client:
            for identifier in ("film", "other"):
                response = await client.post(
                    "/api/projects",
                    json={"id": identifier, "filesFolder": str(tmp_path / identifier)},
                )
                assert response.status == 200, await response.text()
                (tmp_path / identifier / "output" / "retained.txt").write_bytes(identifier.encode())
            body = {
                "clientId": "client",
                "jobId": "running",
                "project": "film",
                "graph": {"nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}},
                "targets": ["echo"],
            }
            assert (await client.post("/api/jobs", json=body)).status == 202
            await started.wait()
            assert (await client.post("/api/queue/pause")).status == 200
            for job, project in (("pending", "film"), ("kept", "other")):
                assert (
                    await client.post("/api/jobs", json=body | {"jobId": job, "project": project})
                ).status == 202
            preview = await (await client.get("/api/projects/film/removal")).json()
            assert preview["runs"] == 2
            deletion = {"revision": 1}
            if delete_files:
                deletion.update(
                    {
                        "deleteFolders": True,
                        **{
                            key: preview[key]
                            for key in ("folderRevision", "projectFoldersRevision")
                        },
                    }
                )
            deleting = asyncio.ensure_future(client.delete("/api/projects/film", json=deletion))
            try:
                await cancelling.wait()
                assert not deleting.done()
                assert (await client.post("/api/jobs", json=body | {"jobId": "late"})).status == 400
            finally:
                released.set()
            response = await deleting
            assert response.status == 200, await response.text()
            result = await response.json()
            assert result["deleted"] is True
            if delete_files:
                assert {row["id"] for row in result["folders"] if row["removed"]} == {
                    "film-input",
                    "film-output",
                }
                assert not (tmp_path / "film" / "input").exists()
                assert not (tmp_path / "film" / "output").exists()
            else:
                assert result == {"deleted": True}
                assert (tmp_path / "film" / "output" / "retained.txt").read_bytes() == b"film"
            assert (tmp_path / "other" / "output" / "retained.txt").read_bytes() == b"other"
            for job in ("running", "pending"):
                assert (await client.get(f"/api/jobs/client/{job}")).status == 404
            assert (await client.get("/api/jobs/client/kept")).status == 200
            assert await (await client.get("/api/projects/film")).json() == {"project": None}

    run_scenario(scenario())


def test_session_ops_judge_each_described_entry_by_its_own_limits() -> None:
    from dinkster_schema import Described, NumberWidget
    from dinkster_values.builtin_types import CORE_INT

    from dinkster.serve import _add_collaboration_routes

    number = Input("number", TypeExpr.concrete(CORE_INT), widget=NumberWidget(min=1, max=10))
    schema = NodeSchema("test.entries", body=(Described("entries", (number,), 4),))
    description = {
        "entries": [
            {"id": "a", "label": "A", "kind": "number"},
            {"id": "b", "label": "B", "kind": "number", "max": 1000},
        ]
    }
    values = {"entries": json.dumps(description), "entries.a": 5, "entries.b": 5}
    workflow = {
        "format": "dinkster-workflow",
        "formatVersion": 1,
        "graphs": {"root": {"nodes": {"n": {"id": "n", "type": "test.entries", "values": values}}}},
    }

    async def scenario() -> None:
        app = create_app(make_engine, {**SCHEMAS, "test.entries": schema})
        assert _add_collaboration_routes(app, None)
        async with TestClient(TestServer(app)) as client:
            response = await client.post(
                "/api/sessions", json={"scope": "local", "documentId": "w", "snapshot": workflow}
            )
            assert response.status == 201, await response.text()
            ops = f"/api/sessions/{(await response.json())['sessionId']}/ops"
            # The refused write orders nothing, so both build on revision 0.
            for key, expected in (("entries.a", 422), ("entries.b", 200)):
                field = ["graphs", "root", "nodes", "n", "values", key]
                op = {
                    "protocolVersion": 1,
                    "opId": key,
                    "actorId": "a1",
                    "baseRevision": 0,
                    "patch": [{"op": "replace", "path": field, "value": 999}],
                }
                response = await client.post(ops, json=op)
                assert response.status == expected, (key, await response.text())

    run_scenario(scenario())


def test_node_shapes_are_judged_as_the_editor_loads_them() -> None:
    from dinkster_server.workflow_facts import node_shape_refusal

    cases = json.loads(
        (Path(__file__).parent / "fixtures" / "workflow-node-shapes.json").read_text()
    )["cases"]
    for case in cases:
        document = {"graphs": {"g0": {"nodes": {case["key"]: case["node"]}}}}
        refusal = node_shape_refusal(None, document)
        assert (refusal is None) == case["accepted"], (case["name"], refusal)
    for document in ({}, {"graphs": 5}, {"graphs": {"g0": 5}}, {"graphs": {"g0": {}}}):
        assert node_shape_refusal(None, document) is not None, document
    # Only the nodes a write changes are judged.
    bad = {"id": "bad"}
    before = {
        "graphs": {"g0": {"nodes": {"bad": bad, "n": {"id": "n", "type": "t", "values": {}}}}}
    }
    after = {"graphs": {"g0": {"nodes": {"bad": bad, "n": {"id": "n", "type": "u", "values": {}}}}}}
    assert node_shape_refusal(before, after) is None
    assert node_shape_refusal(None, after) is not None


def test_sessions_refuse_a_node_the_editor_would_refuse_at_creation_and_in_ops() -> None:
    from dinkster.serve import _add_collaboration_routes

    def workflow(node: dict[str, object]) -> dict[str, object]:
        return {
            "format": "dinkster-workflow",
            "formatVersion": 1,
            "graphs": {"root": {"nodes": {"n": node}}},
        }

    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS)
        assert _add_collaboration_routes(app, None)
        async with TestClient(TestServer(app)) as client:
            typeless = await client.post(
                "/api/sessions",
                json={
                    "scope": "local",
                    "documentId": "w",
                    "snapshot": workflow({"id": "n", "values": {}}),
                },
            )
            assert typeless.status == 422, await typeless.text()
            body = await typeless.json()
            assert body["error"] == "node-shape-invalid"
            assert body["problems"] == [
                {
                    "graph": "root",
                    "node": "n",
                    "field": "type",
                    "message": "expected a non-empty string",
                }
            ]
            created = await client.post(
                "/api/sessions",
                json={
                    "scope": "local",
                    "documentId": "w",
                    "snapshot": workflow({"id": "n", "type": "t", "values": {}}),
                },
            )
            assert created.status == 201, await created.text()
            path = f"/api/sessions/{(await created.json())['sessionId']}"
            op = {
                "protocolVersion": 1,
                "opId": "typeless",
                "actorId": "a1",
                "baseRevision": 0,
                "patch": [
                    {
                        "op": "add",
                        "path": ["graphs", "root", "nodes", "m"],
                        "value": {"id": "m", "values": {}},
                    }
                ],
            }
            refused = await client.post(path + "/ops", json=op)
            assert refused.status == 422, await refused.text()
            assert (await refused.json())["error"] == "node-shape-invalid"
            op["opId"] = "typed"
            op["patch"][0]["value"] = {"id": "m", "type": "t", "values": {}}
            assert (await client.post(path + "/ops", json=op)).status == 200

    run_scenario(scenario())


def test_pending_project_deletion_never_removes_a_replacement(
    tmp_path: Path,
) -> None:
    from dinkster_library import LibraryClient

    async def scenario() -> None:
        preparing, cancelling, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def prepare(identifier: str) -> None:
            preparing.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelling.set()
                await release.wait()
                raise

        primary_app = create_app(make_engine, SCHEMAS, prepare_project_run=prepare)
        peer_app = create_app(make_engine, SCHEMAS)
        for app in (primary_app, peer_app):
            add_library_project_routes(app, tmp_path, engine_version="test")
        async with (
            TestClient(TestServer(primary_app)) as primary,
            TestClient(TestServer(peer_app)) as peer,
        ):
            old = (await (await primary.post("/api/projects", json={"id": "film"})).json())[
                "project"
            ]
            assert (
                await primary.post(
                    "/api/jobs",
                    json={
                        "clientId": "client",
                        "jobId": "old",
                        "project": "film",
                        "graph": {
                            "nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                        },
                        "targets": ["echo"],
                    },
                )
            ).status == 202
            async with asyncio.timeout(10):
                await preparing.wait()
                deleting = asyncio.ensure_future(
                    primary.delete("/api/projects/film", json={"revision": old["revision"]})
                )
                try:
                    await cancelling.wait()
                    assert not deleting.done()
                    assert (
                        await peer.delete("/api/projects/film", json={"revision": old["revision"]})
                    ).status == 200
                    replacement = (
                        await (await peer.post("/api/projects", json={"id": "film"})).json()
                    )["project"]
                    assert replacement["uid"] != old["uid"]
                    with LibraryClient(tmp_path) as helper:
                        workflow = helper.call(
                            "records.create",
                            scope="local",
                            project="film",
                            record={
                                "name": "Replacement workflow",
                                "digest": "blake3:" + "ab" * 32,
                                "mediaType": "application/x-dinkster-workflow+json",
                            },
                        )["record"]
                finally:
                    release.set()
                response = await deleting
                assert response.status == 404, await response.text()
            assert (await (await peer.get("/api/projects/film")).json())["project"] == replacement
            assert isinstance(workflow, dict)
            with LibraryClient(tmp_path) as helper:
                assert helper.call("records.get", scope="local", id=workflow["id"])["record"] == (
                    workflow
                )

    run_scenario(scenario())


def test_project_deletion_retires_other_engines_even_after_id_reuse(
    tmp_path: Path,
) -> None:

    def app():
        server = create_app(make_engine, SCHEMAS)
        add_library_project_routes(server, tmp_path / "library", engine_version="test")
        return server

    async def scenario() -> None:
        async with (
            TestClient(TestServer(app())) as primary,
            TestClient(TestServer(app())) as peer,
        ):
            for identifier in ("film", "other"):
                assert (await primary.post("/api/projects", json={"id": identifier})).status == 200
            assert (await peer.post("/api/queue/pause")).status == 200
            body = {
                "clientId": "client",
                "jobId": "old",
                "project": "film",
                "graph": {"nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}},
                "targets": ["echo"],
            }
            for identifier in ("film", "other"):
                assert (
                    await peer.post(
                        "/api/jobs", json=body | {"jobId": identifier, "project": identifier}
                    )
                ).status == 202
            assert (await primary.delete("/api/projects/film", json={"revision": 1})).status == 200
            assert (await primary.post("/api/projects", json={"id": "film"})).status == 200
            deadline = asyncio.get_running_loop().time() + 10
            while (await peer.get("/api/jobs/client/film")).status != 404:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.05)
            assert (await peer.get("/api/jobs/client/other")).status == 200
            assert (await peer.post("/api/jobs", json=body | {"jobId": "new"})).status == 202

    run_scenario(scenario())


@pytest.mark.parametrize("change", ["cancel", "delete", "environment"])
def test_queued_project_run_rechecks_association_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:

    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps({"environment": "a" * 32, "snapshot": "3", "identityVersion": 1}),
    )

    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS)
        add_library_project_routes(app, tmp_path, engine_version="0.0.17")
        async with TestClient(TestServer(app)) as client:
            project = (await (await client.post("/api/projects", json={"id": "film"})).json())[
                "project"
            ]
            assert (await client.post("/api/queue/pause")).status == 200
            submitted = await client.post(
                "/api/jobs",
                json={
                    "clientId": "client",
                    "jobId": "run",
                    "project": "film",
                    "graph": {
                        "nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                    },
                    "targets": ["echo"],
                },
            )
            assert submitted.status == 202
            assert (await (await client.get("/api/projects/film")).json())["project"] == project
            if change == "cancel":
                assert (await client.delete("/api/jobs/client/run")).status == 200
            elif change == "delete":
                deleted = await client.delete("/api/projects/film", json={"revision": 1})
                assert deleted.status == 200
                assert await deleted.json() == {"deleted": True}
                assert (await client.get("/api/jobs/client/run")).status == 404
                assert await (await client.get("/api/projects/film")).json() == {"project": None}
                assert (await client.post("/api/queue/resume")).status == 200
                return
            else:
                changed = await client.patch(
                    "/api/projects/film",
                    json={
                        "revision": 1,
                        "patch": {
                            "environment": {
                                "id": "b" * 32,
                                "lastSnapshot": "7",
                                "lastRunAt": "2026-11-01T00:00:00+00:00",
                            }
                        },
                    },
                )
                assert changed.status == 200
                project = (await changed.json())["project"]
            assert (await client.post("/api/queue/resume")).status == 200
            async with asyncio.timeout(5):
                while True:
                    job = await (await client.get("/api/jobs/client/run")).json()
                    if job["state"] in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.01)
            assert job["state"] == ("cancelled" if change == "cancel" else "failed")
            assert job["nodeStates"] == {}
            assert "outputs" not in job
            assert (await (await client.get("/api/projects/film")).json())["project"] == project

    run_scenario(scenario())


@pytest.mark.parametrize("stage", ["queued", "settling"])
def test_project_run_never_retargets_a_reused_project_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from dinkster_library import AsyncLibraryClient, LibraryClient

    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps({"environment": "a" * 32, "snapshot": "3", "identityVersion": 1}),
    )

    async def scenario() -> None:
        relay_waiting, release_relay = asyncio.Event(), asyncio.Event()
        settling, release_settlement = asyncio.Event(), asyncio.Event()
        original = AsyncLibraryClient.call
        armed = False

        async def delayed_call(
            helper: AsyncLibraryClient, operation: str, **arguments: object
        ) -> dict[str, object]:
            if armed and operation == "changes":
                relay_waiting.set()
                await release_relay.wait()
            if armed and stage == "settling" and operation == "projects.patch":
                settling.set()
                await release_settlement.wait()
            return await original(helper, operation, **arguments)

        monkeypatch.setattr(AsyncLibraryClient, "call", delayed_call)
        app = create_app(make_engine, SCHEMAS)
        add_library_project_routes(app, tmp_path, engine_version="test")
        async with TestClient(TestServer(app)) as client:
            old = (await (await client.post("/api/projects", json={"id": "film"})).json())[
                "project"
            ]
            assert (await client.post("/api/queue/pause")).status == 200
            assert (
                await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "client",
                        "jobId": "old",
                        "project": "film",
                        "graph": {
                            "nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                        },
                        "targets": ["echo"],
                    },
                )
            ).status == 202
            armed = True
            try:
                async with asyncio.timeout(5):
                    await relay_waiting.wait()
                    if stage == "settling":
                        assert (await client.post("/api/queue/resume")).status == 200
                        await settling.wait()
                    with LibraryClient(tmp_path) as peer:
                        peer.call("projects.delete", id="film", revision=old["revision"])
                        replacement = peer.call("projects.register", id="film")["project"]
                    assert isinstance(replacement, dict)
                    assert replacement["uid"] != old["uid"]
                    release_settlement.set()
                    if stage == "queued":
                        assert (await client.post("/api/queue/resume")).status == 200
                    while True:
                        job = await (await client.get("/api/jobs/client/old")).json()
                        if job["state"] in ("completed", "failed", "cancelled"):
                            break
                        await asyncio.sleep(0)
                assert job["state"] == ("failed" if stage == "queued" else "completed"), job
                if stage == "queued":
                    assert job["nodeStates"] == {}
                    assert "outputs" not in job
                else:
                    assert job["outputs"]["echo"]["out"]["value"] == "x"
                current = (await (await client.get("/api/projects/film")).json())["project"]
                assert current == replacement
            finally:
                release_settlement.set()
                release_relay.set()

    run_scenario(scenario())


def test_concurrent_project_runs_retry_compatible_revision_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import AsyncLibraryClient

    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps({"environment": "a" * 32, "snapshot": "3", "identityVersion": 1}),
    )

    async def scenario() -> None:
        barrier = asyncio.Barrier(2)
        writes = 0
        armed = False
        original = AsyncLibraryClient.call

        async def concurrent_write(
            helper: AsyncLibraryClient, operation: str, **arguments: object
        ) -> dict[str, object]:
            nonlocal writes
            if armed and operation == "projects.patch" and writes < 2:
                writes += 1
                await barrier.wait()
            return await original(helper, operation, **arguments)

        monkeypatch.setattr(AsyncLibraryClient, "call", concurrent_write)
        app = create_app(make_engine, SCHEMAS, max_running_jobs=2)
        add_library_project_routes(app, tmp_path, engine_version="0.0.17")
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/api/queue/pause")).status == 200
            for identifier in ("first", "second"):
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "client",
                        "jobId": identifier,
                        "graph": {
                            "nodes": {
                                "echo": {"nodeType": "test.echo", "inputs": {"text": identifier}}
                            }
                        },
                        "targets": ["echo"],
                    },
                )
                assert response.status == 202
            armed = True
            assert (await client.post("/api/queue/resume")).status == 200
            async with asyncio.timeout(5):
                for identifier in ("first", "second"):
                    while True:
                        job = await (await client.get(f"/api/jobs/client/{identifier}")).json()
                        if job["state"] in ("completed", "failed"):
                            break
                        await asyncio.sleep(0.01)
                    assert job["state"] == "completed", job
                    assert job["outputs"]["echo"]["out"]["value"] == identifier
            project = (await (await client.get("/api/projects/default")).json())["project"]
            assert project["environment"]["id"] == "a" * 32
            assert project["environment"]["lastSnapshot"] == "3"
            assert project["packs"] == {"extra": [], "allInstalled": True}

    run_scenario(scenario())


def test_cancelling_project_preparation_does_not_record_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import AsyncLibraryClient

    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps({"environment": "a" * 32, "snapshot": "3", "identityVersion": 1}),
    )

    async def scenario() -> None:
        preparing = asyncio.Event()
        release = asyncio.Event()
        original = AsyncLibraryClient.call
        armed = False

        async def delayed_read(
            helper: AsyncLibraryClient, operation: str, **arguments: object
        ) -> dict[str, object]:
            result = await original(helper, operation, **arguments)
            if armed and operation == "projects.get":
                preparing.set()
                await release.wait()
            return result

        monkeypatch.setattr(AsyncLibraryClient, "call", delayed_read)
        app = create_app(make_engine, SCHEMAS)
        add_library_project_routes(app, tmp_path, engine_version="0.0.17")
        async with TestClient(TestServer(app)) as client:
            before = await (await client.get("/api/projects/default")).json()
            assert (await client.post("/api/queue/pause")).status == 200
            submitted = await client.post(
                "/api/jobs",
                json={
                    "clientId": "client",
                    "jobId": "run",
                    "graph": {
                        "nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                    },
                    "targets": ["echo"],
                },
            )
            assert submitted.status == 202
            armed = True
            assert (await client.post("/api/queue/resume")).status == 200
            async with asyncio.timeout(5):
                await preparing.wait()
                assert (await client.delete("/api/jobs/client/run")).status == 200
                release.set()
                while True:
                    job = await (await client.get("/api/jobs/client/run")).json()
                    if job["state"] in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.01)
            assert job["state"] == "cancelled"
            assert job["nodeStates"] == {}
            assert "outputs" not in job
            assert await (await client.get("/api/projects/default")).json() == before

    run_scenario(scenario())


@pytest.mark.parametrize("operation", ["projects.get", "projects.patch"])
@pytest.mark.parametrize("shutdown", [False, True])
def test_project_run_settlement_survives_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, shutdown: bool
) -> None:
    from dinkster_library import AsyncLibraryClient

    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps({"environment": "a" * 32, "snapshot": "3", "identityVersion": 1}),
    )

    async def scenario() -> None:
        settling = asyncio.Event()
        release = asyncio.Event()
        original = AsyncLibraryClient.call
        armed = False
        reads = 0

        async def delayed_settlement(
            helper: AsyncLibraryClient, requested: str, **arguments: object
        ) -> dict[str, object]:
            nonlocal armed, reads
            if armed and requested == "projects.get":
                reads += 1
            if armed and requested == operation and (operation == "projects.patch" or reads == 2):
                armed = False
                settling.set()
                await release.wait()
            return await original(helper, requested, **arguments)

        monkeypatch.setattr(AsyncLibraryClient, "call", delayed_settlement)

        async def open_client() -> TestClient:
            library = ServerLibrary(AssetVault(tmp_path / "vault"), make_store(tmp_path))
            app = create_app(make_engine, SCHEMAS, library=library)
            add_library_project_routes(app, tmp_path / "helper", engine_version="0.0.17")
            client = TestClient(TestServer(app))
            await client.start_server()
            return client

        from dinkster_server.queue import JobQueue

        closing_queue = asyncio.Event()
        original_close = JobQueue.close

        async def close_queue(queue: JobQueue) -> None:
            closing_queue.set()
            await original_close(queue)

        monkeypatch.setattr(JobQueue, "close", close_queue)
        client = await open_client()
        closing: asyncio.Task[None] | None = None
        try:
            assert (await client.post("/api/queue/pause")).status == 200
            response = await client.post(
                "/api/jobs",
                json={
                    "clientId": "client",
                    "jobId": "run",
                    "graph": {
                        "nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                    },
                    "targets": ["echo"],
                },
            )
            assert response.status == 202
            submitted = await response.json()
            armed = True
            assert (await client.post("/api/queue/resume")).status == 200
            async with asyncio.timeout(5):
                await settling.wait()
                if shutdown:
                    closing = asyncio.create_task(client.close())
                    await closing_queue.wait()
                    assert not closing.done()
                else:
                    assert (await client.delete("/api/jobs/client/run")).status == 200
                    assert (await client.delete("/api/jobs/client/run")).status == 200
                    job = await (await client.get("/api/jobs/client/run")).json()
                    assert job["state"] == "running"
                release.set()
                if closing is not None:
                    await closing
                else:
                    while True:
                        job = await (await client.get("/api/jobs/client/run")).json()
                        if job["state"] in ("completed", "failed", "cancelled"):
                            break
                        await asyncio.sleep(0.01)
                    assert job["state"] == "completed", job
                    assert job["outputs"]["echo"]["out"]["value"] == "x"
        finally:
            release.set()
            if closing is not None:
                await closing
            await client.close()
        async with await open_client() as restarted:
            project = (await (await restarted.get("/api/projects/default")).json())["project"]
            assert project["environment"]["id"] == "a" * 32
            assert project["environment"]["lastSnapshot"] == "3"
            terminal = await restarted.get(
                f"/api/library/terminal-results/{submitted['jobRef']}?scope=local"
            )
            assert terminal.status == 200
            assert (await terminal.json())["complete"] is True

    run_scenario(scenario())


def test_project_http_routes_enforce_read_and_write_permissions(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.auth import Principal, StaticBearerAuthenticator
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))
        authenticator = StaticBearerAuthenticator(
            {
                "reader": Principal("reader", {"local": frozenset({"assets:read"})}),
                "writer": Principal(
                    "writer", {"local": frozenset({"assets:read", "assets:write"})}
                ),
                "unrelated": Principal("unrelated", {"local": frozenset({"jobs:read"})}),
            }
        )
        app = create_app(make_engine, SCHEMAS, library=library, authenticator=authenticator)
        add_project_routes(app, helper, engine_version="0.0.15")
        reader = {"Authorization": "Bearer reader"}
        writer = {"Authorization": "Bearer writer"}
        async with TestClient(TestServer(app)) as client:
            assert (await client.get("/api/projects")).status == 401
            assert (await client.get("/api/environment")).status == 401
            assert (
                await client.get("/api/environment", headers={"Authorization": "Bearer unrelated"})
            ).status == 403
            assert (await client.get("/api/environment", headers=reader)).status == 200
            assert (
                await client.get("/api/projects", headers={"Authorization": "Bearer unrelated"})
            ).status == 403
            denied = await client.post("/api/projects", headers=reader, json={"id": "film"})
            assert denied.status == 403
            missing = await (await client.get("/api/projects/film", headers=reader)).json()
            assert missing == {"project": None}
            registered = await client.post("/api/projects", headers=writer, json={"id": "film"})
            assert registered.status == 200
            project = (await registered.json())["project"]
            listed = await (await client.get("/api/projects", headers=reader)).json()
            assert project in listed["items"]
            for path in ("/api/projects", "/api/projects/film", "/api/environment"):
                head = await client.head(path, headers=reader)
                assert head.status == 200
                assert await head.read() == b""
                assert head.content_type == "application/json"
            assert await (await client.get("/api/projects/film", headers=reader)).json() == {
                "project": project
            }
            assert (await client.get("/api/projects/film/needs", headers=reader)).status == 200
            denied = await client.delete(
                "/api/projects/film", headers=writer, json={"revision": 1, "deleteFolders": True}
            )
            assert denied.status == 403
            for method, body in (
                ("PATCH", {"revision": 1, "patch": {"name": "Forbidden"}}),
                ("DELETE", {"revision": 1}),
            ):
                denied = await client.request(
                    method, "/api/projects/film", headers=reader, json=body
                )
                assert denied.status == 403
            assert await (await client.get("/api/projects/film", headers=reader)).json() == {
                "project": project
            }
            changed = await client.patch(
                "/api/projects/film",
                headers=writer,
                json={"revision": 1, "patch": {"name": "Film"}},
            )
            assert changed.status == 200
            assert (await changed.json())["project"]["name"] == "Film"
            deleted = await client.delete(
                "/api/projects/film", headers=writer, json={"revision": 2}
            )
            assert deleted.status == 200
            assert await deleted.json() == {"deleted": True}
            assert await (await client.get("/api/projects/film", headers=reader)).json() == {
                "project": None
            }
            assert (
                await client.post(
                    "/api/projects/film/restore", headers=writer, json={"revision": 3}
                )
            ).status == 404
            # A project may be called "restore"; its own routes still read, rename and delete it.
            named = await client.post("/api/projects", headers=writer, json={"id": "restore"})
            assert named.status == 200
            read = await client.get("/api/projects/restore", headers=reader)
            assert (await read.json())["project"]["id"] == "restore"
            removed = await client.delete(
                "/api/projects/restore", headers=writer, json={"revision": 1}
            )
            assert removed.status == 200
            assert await removed.json() == {"deleted": True}

    with LibraryClient(tmp_path) as helper:
        run_scenario(scenario())


def test_project_starting_workflow_opens_from_shared_library_after_restart(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    content = b'{\n "graphs": {"main": {"nodes": {}}}, "ext": {"note": "exact bytes"}\n}\n'
    unrelated = b'{"graphs":{"other":{}},"ext":{"note":"preserve me"}}'
    digest = digest_bytes(content)
    root = tmp_path / "library"

    async def scenario() -> None:
        before = None
        for restarted in (False, True):
            with LibraryClient(root) as helper:
                library = ServerLibrary(AssetVault(root / "vault"), LibraryStore(helper))
                app = create_app(make_engine, SCHEMAS, library=library)
                add_project_routes(app, helper, engine_version="0.0.20")
                async with TestClient(TestServer(app)) as client:
                    if not restarted:
                        assert (
                            await client.post("/api/projects", json={"id": "unrelated"})
                        ).status == 200
                        upload = await client.post("/api/assets", data=unrelated)
                        assert upload.status == 201
                        saved = await client.post(
                            "/api/library",
                            json={
                                "scope": "local",
                                "project": "unrelated",
                                "name": "Unrelated",
                                "digest": digest_bytes(unrelated),
                                "mediaType": WORKFLOW_MEDIA_TYPE,
                            },
                        )
                        assert saved.status == 201, await saved.text()
                        before = await (
                            await client.get("/api/library?scope=local&project=unrelated")
                        ).json()
                        created = await client.post(
                            "/api/projects",
                            json={
                                "id": "film",
                                "filesFolder": str(tmp_path / "film"),
                                "startWith": {
                                    "kind": "workflow",
                                    "name": "Scene",
                                    "content": content.decode(),
                                },
                            },
                        )
                        assert created.status == 200, await created.text()
                    listed = await client.get(
                        "/api/library?scope=local&project=film&label=workflow"
                    )
                    assert listed.status == 200, await listed.text()
                    records = (await listed.json())["records"]
                    assert [(r["name"], r["digest"]) for r in records] == [("Scene", digest)]
                    opened = await client.get(f"/api/library/{records[0]['id']}?scope=local")
                    assert opened.status == 200, await opened.text()
                    fetched = await client.get(f"/api/assets/{digest}?scope=local")
                    assert fetched.status == 200, await fetched.text()
                    assert await fetched.read() == content
                    assert (await client.get(f"/api/assets/{digest}?scope=other")).status == 404
                    assert (
                        await (
                            await client.get("/api/library?scope=local&project=unrelated")
                        ).json()
                        == before
                    )
                    assert (
                        await (await client.get(f"/api/assets/{digest_bytes(unrelated)}")).read()
                        == unrelated
                    )

    run_scenario(scenario())


@pytest.mark.parametrize("labels", [[], ["blueprint"]], ids=["workflow", "blueprint"])
def test_workflow_saved_into_a_project_through_a_shared_library_stays_in_it(
    tmp_path: Path, labels: list[str]
) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        root = tmp_path / "library"
        with LibraryClient(root) as helper:
            helper.call("references.engine.attach", engine="34" * 16)
            library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))
            app = create_app(make_engine, SCHEMAS, library=library)
            add_project_routes(app, helper, engine_version="0.0.15")
            async with TestClient(TestServer(app)) as client:
                assert (await client.post("/api/projects", json={"id": "film"})).status == 200
                digest = (
                    await (await client.post("/api/assets", data=b'{"graphs":{"main":{}}}')).json()
                )["digest"]
                saved = await client.post(
                    "/api/library",
                    json={
                        "scope": "local",
                        "name": "Grain",
                        "digest": digest,
                        "mediaType": WORKFLOW_MEDIA_TYPE,
                        "project": "film",
                        "labels": labels,
                    },
                )
                assert saved.status == 201, await saved.text()
                record = await saved.json()
                assert record["project"] == "film"
                assert set(labels).issubset(record["labels"])
                renamed = await client.patch(
                    f"/api/library/{record['id']}",
                    json={"scope": "local", "revision": record["revision"], "name": "Grain 2"},
                )
                assert renamed.status == 200, await renamed.text()
                assert (await renamed.json())["project"] == "film"
                refused = await client.post(
                    "/api/library",
                    json={
                        "scope": "local",
                        "name": "Unfiled",
                        "digest": digest,
                        "mediaType": WORKFLOW_MEDIA_TYPE,
                        "project": "missing",
                        "labels": labels,
                    },
                )
                assert refused.status == 400, await refused.text()
                listed = {
                    project: [
                        row["id"]
                        for row in (
                            await (
                                await client.get(
                                    "/api/library",
                                    params={"scope": "local", "project": project},
                                )
                            ).json()
                        )["records"]
                    ]
                    for project in ("film", "default")
                }
                assert listed == {"film": [record["id"]], "default": []}

    run_scenario(scenario())


def test_saved_workflow_updates_project_needs(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))
        app = create_app(make_engine, SCHEMAS, library=library)
        add_project_routes(app, helper, engine_version="0.0.15")
        document = {
            "format": "dinkster-workflow",
            "formatVersion": 1,
            "graphs": {"root": {"nodes": {"one": {"type": "test.echo", "values": {}}}}},
            "environment": {
                "nodes": {"test.echo": {"pack": "tools"}},
                "packs": {"tools": {"version": "1.2.3"}},
            },
        }
        async with TestClient(TestServer(app)) as client:
            digest = (
                await (await client.post("/api/assets", data=json.dumps(document).encode())).json()
            )["digest"]
            saved = await client.post(
                "/api/library",
                json={
                    "scope": "local",
                    "name": "Workflow",
                    "digest": digest,
                    "mediaType": WORKFLOW_MEDIA_TYPE,
                },
            )
            assert saved.status == 201, await saved.text()
            record = await saved.json()
            assert record["project"] == "default"
            needs = await (await client.get("/api/projects/default/needs")).json()
            assert needs == {
                "packs": [
                    {
                        "pack": "tools",
                        "version": "1.2.3",
                        "artifactDigest": None,
                        "source": None,
                        "publisher": None,
                    }
                ],
                "extra": ["core"],
                "unknown": [],
                "installed": [{"pack": "core", "version": None}],
                "hasInstalledNodes": True,
                "canWrite": True,
            }
            registered = await client.post("/api/projects", json={"id": "film"})
            assert registered.status == 200
            copied = await client.post(
                "/api/library",
                json={
                    "scope": "local",
                    "name": "Copy",
                    "digest": digest,
                    "mediaType": WORKFLOW_MEDIA_TYPE,
                    "project": "film",
                },
            )
            assert copied.status == 201, await copied.text()
            copied_record = await copied.json()
            assert copied_record["id"] != record["id"]
            assert copied_record["project"] == "film"
            assert (
                await (await client.get(f"/api/library/{copied_record['id']}?scope=local")).json()
                == copied_record
            )
            renamed = await client.patch(
                f"/api/library/{copied_record['id']}",
                json={"scope": " local ", "revision": copied_record["revision"], "name": "Renamed"},
            )
            assert renamed.status == 200, await renamed.text()
            copied_record = await renamed.json()
            assert copied_record["name"] == "Renamed" and copied_record["project"] == "film"
            assert await (await client.get("/api/library?scope=local&project=film")).json() == {
                "records": [copied_record]
            }
            assert await (await client.get("/api/library?scope=local&project=default")).json() == {
                "records": [record]
            }
            assert await (await client.get("/api/library?scope=remote&project=film")).json() == {
                "records": []
            }
            assert await (
                await client.get("/api/library?scope=local&project=film&mediaType=text/plain")
            ).json() == {"records": []}
            first_page = await (await client.get("/api/library?scope=local&limit=1")).json()
            assert first_page["records"] == [copied_record]
            second_page = await client.get(
                "/api/library", params={"scope": "local", "cursor": first_page["cursor"]}
            )
            assert await second_page.json() == {"records": [record]}
            for changed in (
                {"project": "film"},
                {"mediaType": WORKFLOW_MEDIA_TYPE},
                {"q": "Renamed"},
                {"scope": "remote"},
            ):
                invalid = await client.get(
                    "/api/library",
                    params={"scope": "local", "cursor": first_page["cursor"]} | changed,
                )
                assert invalid.status == 400, await invalid.text()
            assert await (await client.get("/api/projects/film/needs")).json() == needs
            refused = await client.patch(
                f"/api/library/{copied_record['id']}",
                json={
                    "scope": "local",
                    "revision": copied_record["revision"],
                    "project": "default",
                },
            )
            assert refused.status == 400
            refused = await client.post(
                "/api/library",
                json={
                    "scope": "local",
                    "name": "Bad",
                    "digest": digest,
                    "mediaType": WORKFLOW_MEDIA_TYPE,
                    "project": "missing",
                },
            )
            assert refused.status == 400
            assert len(library.store.query("local")) == 2
            replacement = await (
                await client.post("/api/assets", data=b"older engine document")
            ).json()
            library.store.update(
                "local", record["id"], record["revision"], digest=replacement["digest"]
            )
            needs = await (await client.get("/api/projects/default/needs")).json()
            assert needs == {
                "packs": [],
                "extra": ["core"],
                "unknown": [{"scope": "local", "id": record["id"]}],
                "installed": [{"pack": "core", "version": None}],
                "hasInstalledNodes": True,
                "canWrite": True,
            }
            for project in ("missing",):
                for path in ("/api/assets/catalog", "/api/assets/selections"):
                    denied = await client.get(path, params={"scope": "local", "project": project})
                    assert denied.status == 400, await denied.text()
                denied_upload = await client.post(
                    "/api/assets/media",
                    params={
                        "scope": "local",
                        "project": project,
                        "kind": "media/image",
                        "name": "photo.png",
                    },
                    data=b"not read",
                    headers={"Content-Type": "image/png"},
                )
                assert (
                    denied_upload.status == 400
                    and "project is unavailable" in await denied_upload.text()
                )
                denied_job = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "client",
                        "jobId": project,
                        "project": project,
                        "graph": {
                            "nodes": {"echo": {"nodeType": "test.echo", "inputs": {"text": "x"}}}
                        },
                        "targets": ["echo"],
                    },
                )
                assert (
                    denied_job.status == 400 and "project is unavailable" in await denied_job.text()
                )

    with LibraryClient(tmp_path / "library") as helper:
        run_scenario(scenario())


def test_library_crud_over_http(tmp_path: Path) -> None:
    async def scenario() -> None:
        client = await make_client(tmp_path)
        try:
            body = b'{"graphs": {}}'
            digest = (await (await client.post("/api/assets", data=body)).json())["digest"]

            # A record must point at bytes this instance holds: upload first.
            resp = await client.post(
                "/api/library",
                json={
                    "scope": "local",
                    "name": "dangling",
                    "digest": DIGEST_B,
                    "mediaType": WORKFLOW_MEDIA_TYPE,
                },
            )
            assert resp.status == 404

            resp = await client.post(
                "/api/library",
                json={
                    "scope": "local",
                    "name": "My Workflow",
                    "digest": digest,
                    "mediaType": WORKFLOW_MEDIA_TYPE,
                    "labels": ["wip"],
                },
            )
            assert resp.status == 201
            record = await resp.json()
            assert record["revision"] == 1
            assert record["labels"] == ["wip"]

            # Scoped read: right scope hits, wrong scope is a 404 miss.
            path = f"/api/library/{record['id']}"
            assert (await client.get(path + "?scope=local")).status == 200
            assert (await client.get(path + "?scope=other")).status == 404
            assert (await client.get(path)).status == 400  # scope required

            # PATCH: optimistic concurrency, unknown digests refused.
            resp = await client.patch(
                path,
                json={"scope": "local", "revision": 1, "name": "Renamed"},
            )
            assert resp.status == 200
            updated = await resp.json()
            assert updated["name"] == "Renamed"
            assert updated["revision"] == 2
            resp = await client.patch(path, json={"scope": "local", "revision": 1, "name": "stale"})
            assert resp.status == 409
            resp = await client.patch(
                path, json={"scope": "local", "revision": 2, "digest": DIGEST_B}
            )
            assert resp.status == 404  # no scoped grant

            # DELETE removes the record, never the bytes.
            assert (await client.delete(path + "?scope=other")).status == 404
            assert (await client.delete(path + "?scope=local")).status == 204
            assert (await client.get(path + "?scope=local")).status == 404
            assert (await client.get(f"/api/assets/{digest}")).status == 200
        finally:
            await client.close()

    run_scenario(scenario())


def test_library_browse_query_first_paging(tmp_path: Path) -> None:
    """The browse surface is query-first: cursors are bound to the query
    that produced them, changing the query invalidates the cursor loudly,
    and pages never repeat or skip."""
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        helper = LibraryClient(tmp_path)
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))
        app = create_app(make_engine, SCHEMAS, library=library)
        add_project_routes(app, helper, engine_version="0.0.21")
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            body = b'{"graphs": {}}'
            digest = (await (await client.post("/api/assets", data=body)).json())["digest"]
            for index in range(5):
                resp = await client.post(
                    "/api/library",
                    json={
                        "scope": "local",
                        "name": f"Workflow {index}",
                        "digest": digest,
                        "mediaType": WORKFLOW_MEDIA_TYPE,
                    },
                )
                assert resp.status == 201

            assert (await client.get("/api/library")).status == 400  # scope required

            resp = await client.get("/api/library?scope=local&limit=2")
            page = await resp.json()
            names = [r["name"] for r in page["records"]]
            assert len(names) == 2 and "cursor" in page

            resp = await client.get(f"/api/library?scope=local&limit=2&cursor={page['cursor']}")
            page2 = await resp.json()
            names += [r["name"] for r in page2["records"]]
            resp = await client.get(f"/api/library?scope=local&limit=2&cursor={page2['cursor']}")
            page3 = await resp.json()
            names += [r["name"] for r in page3["records"]]
            assert names == [f"Workflow {i}" for i in reversed(range(5))]
            assert "cursor" not in page3  # exhausted

            # The cursor binds its query: a different q/label/scope is 400.
            resp = await client.get(
                f"/api/library?scope=local&q=up&limit=2&cursor={page['cursor']}"
            )
            assert resp.status == 400
            resp = await client.get(f"/api/library?scope=other&limit=2&cursor={page['cursor']}")
            assert resp.status == 400
            assert (await client.get("/api/library?scope=local&cursor=garbage")).status == 400

            # Filters ride the same surface.
            resp = await client.get("/api/library?scope=local&q=workflow%203")
            found = await resp.json()
            assert [r["name"] for r in found["records"]] == ["Workflow 3"]
        finally:
            await client.close()
            helper.close()

    run_scenario(scenario())
