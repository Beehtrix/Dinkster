from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetVault, AssetWriter, LibraryStore, MountDef, MountTable, SaveTarget
from dinkster_graph import Graph
from dinkster_protocol import AssetFolderContext, SavedArtifact
from dinkster_server import Principal, ServerLibrary, StaticBearerAuthenticator
from dinkster_server.auth import install_auth
from dinkster_server.library import LIBRARY_KEY
from dinkster_server.output_trash import OutputTrash
from dinkster_server.queue import Job, JobKey
from dinkster_server.routes import trash
from dinkster_store.http_endpoints import install_routes
from dinkster_workers.saved_artifacts import SavedArtifactAuthority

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
    storage = OutputTrash(tmp_path, lambda _project, mount: table.writable_root(mount), lambda: now)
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

    def publish(data: bytes, encoded: bool = False) -> SavedArtifact:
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
            ref = writer.save_bytes(SaveTarget("output", "scene"), data, suffix=".txt")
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
                                for action in (caps if key in {"other", "owner"} else {"read", key})
                            }
                            | ({"settings:write"} if key == "owner" else set())
                        )
                    },
                )
                for key in {*caps, "other", "owner"}
            }
        ),
    )
    install_routes(app, trash.routes)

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
            await call("move", "delete", 409, **{**args, "confirmed": False})
            assert original.read_bytes() == b"ordinary"
            moved = (await call("move", "delete", **args))["item"]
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
            assert original.read_bytes() == b"ordinary" and library.asset_available(first.digest)
            await call("move", status=409, **args)
            args = await selection(first)
            swap = root / "swap"
            swap.write_bytes(original.read_bytes())
            os.replace(swap, original)
            await call("delete", "purge", 409, **args)
            assert original.read_bytes() == b"ordinary"
            upload = writer.save_bytes(SaveTarget("output", "upload"), b"ordinary", suffix=".txt")
            assert (await call("inspect", location=upload.virtual_path, digest=upload.digest))[
                "item"
            ] is None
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
            await call("purge", "purge", ids=[saved["id"]], confirmed=True)
            assert (await call(""))["items"] == [last_move]
            assert library.asset_available(clip.digest) and vault.has(clip.digest)
            assert not (storage.private / saved["id"]).exists()
            now += 5
            storage.maintain()
            assert not (storage.private / last_move["id"]).exists()
            assert not library.asset_available(last.digest) and not vault.has(last.digest)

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
