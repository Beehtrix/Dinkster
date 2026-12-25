from __future__ import annotations

import asyncio
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetVault, AssetWriter, LibraryStore, MountDef, MountTable, SaveTarget
from dinkster_graph import Graph
from dinkster_protocol import AssetFolderContext, SavedArtifact
from dinkster_server import Principal, ServerLibrary, StaticBearerAuthenticator
from dinkster_server.auth import PrincipalPermissionStore, install_auth
from dinkster_server.library import LIBRARY_KEY
from dinkster_server.output_trash import OutputTrash
from dinkster_server.queue import Job, JobKey
from dinkster_server.routes import assets, trash
from dinkster_store.http_endpoints import install_routes
from dinkster_workers.saved_artifacts import SavedArtifactAuthority
from PIL import Image

from tests.async_scenarios import run_scenario


def test_output_custody(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "output"
    root.mkdir()
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot)
    table.add(MountDef("output", root, "readwrite"))
    table.scan("output")
    writer = AssetWriter(table)
    vault = AssetVault(tmp_path / "vault")
    now = 1000.0
    storage = OutputTrash(tmp_path, lambda _project, mount: table.get(mount), table, lambda: now)
    library = ServerLibrary(
        vault,
        LibraryStore(tmp_path / "catalog.sqlite"),
        trash=storage,
        upload_writer=writer,
        local_resolver=table,
        resolver=table,
        project_folders_for=lambda _: AssetFolderContext(("output",), "output"),
    )
    job = Job(JobKey("client", "job"), Graph(nodes={}), (), 0, "run", "fp", project_uid="uid")

    def publish(data: bytes, encoded: bool = False, suffix: str = ".txt") -> SavedArtifact:
        if encoded:
            digest = vault.publish_generated([data])
            artifact = SavedArtifact(
                "save",
                digest,
                "clip.txt",
                len(data),
                "text/plain",
                f"previews/{digest[7:]}/clip.txt",
            )
        else:
            ref = writer.save_bytes(SaveTarget("output", "scene"), data, suffix=suffix)
            (artifact,) = SavedArtifactAuthority(snapshot).capture_mounted(
                (ref.to_wire(),), "save", 0
            )
        (saved,) = library.record_saved_artifacts(job, (artifact,))
        table.scan("output")
        return saved

    async def validate(_request: web.Request, project: str) -> str:
        return "uid" if project == "default" else "wrong"

    async def changed(mount: str | None) -> None:
        if mount:
            table.scan(mount)

    monkeypatch.setattr(trash, "validate_project", validate)
    app = web.Application()
    app[LIBRARY_KEY] = library
    app[trash.CHANGED] = changed
    caps = {"read", "write", "delete", "purge", "restore"}
    permissions = PrincipalPermissionStore()
    permissions.update("local", {"assetDelete": True, "assetPurge": True, "assetRestore": True})
    install_auth(
        app,
        StaticBearerAuthenticator(
            {
                key: Principal(
                    "other" if key == "other" else "local",
                    {
                        "local": frozenset(
                            {
                                "assets:" + action
                                for action in (
                                    caps if key in {"other", "owner", "agent"} else {"read", key}
                                )
                            }
                            | ({"settings:write"} if key == "owner" else set())
                        )
                    },
                    kind="agent" if key == "agent" else "human",
                )
                for key in {*caps, "other", "owner", "agent"}
            }
        ),
        permission_store=permissions,
    )
    install_routes(app, trash.routes)
    install_routes(app, assets.routes)

    async def scenario() -> None:
        nonlocal now
        async with TestClient(TestServer(app)) as client:

            async def call(
                action: str, token: str = "owner", status: int = 200, **fields: Any
            ) -> Any:
                auth = {"Authorization": f"Bearer {token}"}
                response = (
                    await client.post(
                        "/api/trash/" + action, json={"project": "default", **fields}, headers=auth
                    )
                    if action
                    else await client.get("/api/trash?project=default", headers=auth)
                )
                assert response.status == status, await response.text()
                return await response.json()

            async def selection(item: SavedArtifact) -> dict[str, Any]:
                args = dict(location=item.virtual_path, digest=item.digest)
                result = await call("inspect", location=item.virtual_path, digest=item.digest)
                return {**args, "id": result["item"]["id"], "confirmed": True}

            first = publish(b"ordinary")
            original = root / first.name
            args = await selection(first)
            await call("move", "write", 403, **args)
            await call("delete", "delete", 403, **args)
            await call("move", "other", 409, **args)
            await call("delete", "purge", 409, **{**args, "confirmed": False})
            assert original.read_bytes() == b"ordinary"
            moved = (await call("move", "delete", **{**args, "confirmed": False}))["item"]
            assert not original.exists() and not library.asset_available(first.digest)

            async def read_copy(
                item: dict[str, Any], expected: bytes | None, token: str = "owner"
            ) -> None:
                key = f"trash:default:{item['id']}"
                auth = {"Authorization": f"Bearer {token}"}
                response = await client.get(
                    f"/api/assets/{key}", headers={**auth, "Range": "bytes=1-3"}
                )
                assert response.status == (206 if expected else 404)
                assert response.headers["Cache-Control"] == "no-store"
                if expected:
                    assert await response.read() == expected
                else:
                    assert str(storage.private) not in await response.text()

            await read_copy(moved, b"rdi")
            await read_copy(moved, None, "read")
            await read_copy(moved, None, "other")
            assert not original.exists() and not library.asset_available(first.digest)
            assert moved["expires"] == now + 604800
            assert (await call("", "other"))["items"] == []
            await call("purge", "delete", 403, ids=[moved["id"]], confirmed=True)
            await call("restore", "delete", 403, id=moved["id"])
            original.write_bytes(b"new")
            await call("restore", "restore", 409, id=moved["id"])
            assert original.read_bytes() == b"new"
            original.unlink()
            await call("restore", "restore", id=moved["id"])
            await read_copy(moved, None)
            assert original.read_bytes() == b"ordinary" and library.asset_available(first.digest)
            await call("move", status=409, **args)
            args = await selection(first)
            swap = root / "swap"
            swap.write_bytes(original.read_bytes())
            os.replace(swap, original)
            await call("delete", "purge", 409, **args)
            assert original.read_bytes() == b"ordinary"
            upload = writer.save_bytes(SaveTarget("output", "upload"), b"ordinary", suffix=".txt")
            uploaded: dict[str, Any] = dict(location=upload.virtual_path, digest=upload.digest)
            assert (await call("inspect", "agent", **uploaded))["item"] is None
            inspected = (await call("inspect", **uploaded))["item"]
            await call("move", "agent", 409, **uploaded, id=inspected["id"], confirmed=False)
            await call("move", **uploaded, id=inspected["id"], confirmed=False)
            assert not (root / upload.name).exists() and original.read_bytes() == b"ordinary"
            assert (await call("", "agent"))["items"] == []
            await call("restore", id=inspected["id"])

            for name, mode in (
                ("imports", "readwrite"),
                ("linked", "readwrite"),
                ("readonly", "read"),
            ):
                folder = tmp_path / name
                folder.mkdir()
                manual = folder / "manual.txt"
                manual.write_bytes(b"ordinary")
                table.add(MountDef(name, folder, mode))
                table.scan(name)
                fields: dict[str, Any] = dict(
                    location=f"mounts/{name}/manual.txt", digest=first.digest
                )
                checked = await call("inspect", **fields)
                assert checked["removeOnly"] == (name != "imports")
                assert checked["configureFolder"] == (name == "linked")
                selected = dict(**fields, id=checked["item"]["id"])
                if name != "imports":
                    await call("delete", status=409, **selected, confirmed=True)
                    await call("folder", "agent", 403, **selected, physical=True)
                await call("move", **selected, confirmed=False)
                assert manual.exists() == (name != "imports")
                assert table.scan(name) == 0
                assert original.read_bytes() == b"ordinary"
                if name == "linked":
                    restarted = MountTable(tmp_path / "reopened.json")
                    restarted.add(MountDef(name, folder, mode))
                    OutputTrash(
                        tmp_path,
                        lambda _project, mount, mounts=restarted: mounts.get(mount),
                        restarted,
                    )
                    assert restarted.scan(name) == 0
                    restarted.close()
                await call("restore", id=selected["id"])
                assert manual.read_bytes() == b"ordinary" and table.scan(name) == 1
                if name == "linked":
                    await call("folder", **selected, physical=True)
                    await call("move", status=409, **selected, confirmed=False)
                    updated = await call("inspect", **fields)
                    assert not updated["removeOnly"]
                    identifier = updated["item"]["id"]
                    await call("move", **fields, id=identifier, confirmed=False)
                    assert not manual.exists()
                    await call("restore", id=identifier)
                    assert manual.read_bytes() == b"ordinary"
            await call("retention", "delete", 403, seconds=1)
            await call("retention", seconds=None)
            clip = publish(b"encoded", True)
            clip_args = await selection(clip)
            clip_args["confirmed"] = False
            saved = (await call("move", **clip_args))["item"]
            assert saved["expires"] is None
            await call("retention", seconds=5)
            last = publish(b"last")
            last_move = (await call("move", **await selection(last)))["item"]
            await call("purge", "purge", 400, ids=[saved["id"]], confirmed=False)
            await read_copy(saved, b"nco")
            await call("purge", "purge", ids=[saved["id"]], confirmed=True)
            await read_copy(saved, None)
            assert (await call(""))["items"] == [last_move]
            assert library.asset_available(clip.digest) and vault.has(clip.digest)
            assert not (storage.private / saved["id"]).exists()
            now += 5
            await read_copy(last_move, None)
            storage.maintain()
            assert not (storage.private / last_move["id"]).exists()
            assert not library.asset_available(last.digest) and not vault.has(last.digest)

            image = BytesIO()
            Image.new("RGB", (13, 7), "green").save(image, "PNG")
            copies = [publish(image.getvalue(), suffix=".png") for _ in range(2)]
            assert copies[0].digest == copies[1].digest and copies[0].name != copies[1].name
            keys = []
            for copy in copies:
                receipt = (await call("move", **await selection(copy)))["item"]
                assert receipt["mediaType"] == "image/png"
                keys.append(f"trash:default:{receipt['id']}")
            auth = {"Authorization": "Bearer owner"}
            assert not library.asset_available(copies[0].digest)
            for path in ("thumbnail", "metadata", "preview"):
                response = await client.get(f"/api/assets/{keys[0]}/{path}", headers=auth)
                assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
                assert str(storage.private).encode() not in await response.read()
            await call("purge", ids=[keys[0].split(":")[-1]], confirmed=True)
            access = await client.post(
                "/api/assets/access", headers=auth, json={"scope": "local", "digests": keys}
            )
            assert [row["status"] for row in (await access.json())["assets"]] == [
                "denied",
                "available",
            ]
            for key, status in zip(keys, (404, 200), strict=True):
                response = await client.get(f"/api/assets/{key}/thumbnail", headers=auth)
                assert response.status == status
            await call("restore", id=keys[1].split(":")[-1])
            assert (root / copies[1].name).read_bytes() == image.getvalue()

            from dinkster_server.video_stream import FRAGMENTED, VideoStream

            from tests.test_video_runtime import _source

            movie = publish(_source(), suffix=".mp4")
            receipt = (await call("move", **await selection(movie)))["item"]
            started, release = asyncio.Event(), asyncio.Event()
            produce = VideoStream.produce

            async def pending(stream: VideoStream, *args: Any) -> None:
                started.set()
                await release.wait()
                await produce(stream, *args)

            with monkeypatch.context() as patch:
                patch.setattr(VideoStream, "produce", pending)
                reader = asyncio.create_task(
                    client.get(
                        f"/api/assets/trash:default:{receipt['id']}/video",
                        params={"edits": '[{"trim":{"duration":1}}]'},
                        headers={**auth, "Accept": FRAGMENTED},
                    )
                )
                await asyncio.wait_for(started.wait(), 10)
                now = receipt["expires"]
                release.set()
                denied = await reader
                assert denied.status == 404 and b"ftyp" not in await denied.read()
            storage.maintain()

            interrupted = publish(b"recover")
            target = await selection(interrupted)
            with monkeypatch.context() as patch:

                def interrupt(*_args: object) -> None:
                    raise OSError("interrupted after rename")

                patch.setattr(storage, "_finish_move", interrupt)
                await call("move", status=409, **target)
            assert storage.maintain()
            (recovered,) = (await call(""))["items"]
            assert recovered["id"] == target["id"]
            await call("restore", id=recovered["id"])
            assert (root / interrupted.name).read_bytes() == b"recover"
            target = await selection(interrupted)
            alias = root / "second-name"
            alias.hardlink_to(root / interrupted.name)
            await call("delete", status=409, **target)
            assert alias.read_bytes() == (root / interrupted.name).read_bytes() == b"recover"

    try:
        run_scenario(scenario())
    finally:
        library.store.close()
        table.close()
