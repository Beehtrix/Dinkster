"""Filesystem mounts: N explicit directory grants, runtime-mutable.

The mount table replaces ComfyUI's single input/output directory with an
explicit, operator-granted set: real paths never enter workflows (files
catalog under ``mounts/<id>/...`` and travel as digests), the table is
LIVE (grant/revoke while running, mounts.toml is the durable record
underneath), and workers see changes through the published snapshot file
without a restart or a control-channel message.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import cast

import pytest
from aiohttp.test_utils import TestClient, TestServer
from dinkster_api.v1 import mount_roots_for_kind
from dinkster_assets import (
    AssetError,
    AssetVault,
    AssetWriter,
    LibraryStore,
    LocalAssetLibrary,
    MountConfiguration,
    MountDef,
    MountSnapshotResolver,
    MountSnapshotWriter,
    MountTable,
    digest_bytes,
    dump_mounts,
    load_mounts,
    load_output_mount,
    parse_mounts,
)
from dinkster_assets.integrity import digest_file_with_record as real_digest_file_with_record
from dinkster_assets.model import AssetRef, LocalAssetRef
from dinkster_assets.resolution import MountMaterialization, ResolutionStore
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EventListener
from dinkster_graph import Graph, GraphNode, graph_to_wire
from dinkster_library import LibraryClient
from dinkster_protocol import AssetFolderContext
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
from dinkster_values import INLINE_STRING_CAP, TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker, IsolatedWorker, load_manifest
from dinkster_workers.host import load_pack

from dinkster.mounts_api import MountService, add_mount_routes
from tests.async_scenarios import run_scenario
from tests.platform_support import symlink_or_skip

STRING = TypeExpr.concrete("STRING")


def test_engine_relative_selection_keeps_exact_root_and_project_authority(tmp_path: Path) -> None:
    from dinkster_values.asset_folders import use_asset_folders

    table = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "indexes")
    for name, data in (("first", b"first bytes"), ("second", b"different second bytes")):
        root = tmp_path / name
        root.mkdir()
        (root / "shared.bin").write_bytes(data)
        table.add(MountDef(name, root, kind="media/model3d"))
    root = tmp_path / "second"
    selected = table.bind_relative_file("media/model3d", root, "shared.bin")
    assert selected.read_bytes() == b"different second bytes"
    named = table.bind_name("shared.bin", "media/model3d")
    assert named is not None and named.read_bytes() == b"first bytes"
    for relative in ("../first/shared.bin", "/shared.bin", "./shared.bin", "C:/shared.bin"):
        with pytest.raises(AssetError, match="safe relative"):
            table.bind_relative_file("media/model3d", root, relative)
    with pytest.raises(AssetError, match="not granted"):
        table.bind_relative_file("media/image", root, "shared.bin")
    with use_asset_folders(AssetFolderContext(("first",))):
        with pytest.raises(AssetError, match="not granted"):
            table.bind_relative_file("media/model3d", root, "shared.bin")
    table.remove("second")
    with pytest.raises(AssetError, match="unavailable, revoked or changed"):
        selected.read_bytes()


def test_relative_selection_reuses_engine_grant_without_indexing(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes")
    table.add(MountDef("models", root, kind="media/model3d"))
    table.scan("models")
    (root / "sidecar.bin").write_bytes(b"first unindexed resource")
    granted = table.bind_name("sidecar.bin", "media/model3d")
    assert isinstance(granted, LocalAssetRef)
    worker = MountSnapshotResolver(snapshot)
    selected = worker.bind_relative_file("media/model3d", root, "sidecar.bin")
    assert isinstance(selected, LocalAssetRef)
    received = LocalAssetRef.from_wire(selected.to_wire(), table)
    assert received.read_bytes() == b"first unindexed resource"
    assert selected.binding == granted.binding
    (root / "sidecar.bin").write_bytes(b"a changed resource revision")
    with pytest.raises(AssetError, match="unavailable, revoked or changed"):
        received.read_bytes()
    replacement = table.bind_name("sidecar.bin", "media/model3d")
    assert isinstance(replacement, LocalAssetRef)
    selected = worker.bind_relative_file("media/model3d", root, "sidecar.bin")
    assert isinstance(selected, LocalAssetRef)
    received = LocalAssetRef.from_wire(selected.to_wire(), table)
    assert received.read_bytes() == b"a changed resource revision"
    assert selected.binding != granted.binding
    table.remove("models")
    with pytest.raises(AssetError, match="unavailable, revoked or changed"):
        received.read_bytes()
    with pytest.raises(AssetError, match="not granted"):
        worker.bind_relative_file("media/model3d", root, "sidecar.bin")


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


def seed(root: Path, files: Mapping[str, bytes]) -> None:
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


# --- config: parse / dump ----------------------------------------------------


# --- the live table ----------------------------------------------------------


def test_scan_catalogs_under_mount_namespace(tmp_path: Path) -> None:
    root = tmp_path / "granted"
    seed(root, {"a.png": b"aaa", "sub/b.png": b"bbb"})
    table = MountTable()
    table.add(MountDef(id="pics", path=root))
    assert table.pending() == ("pics",)

    assert table.scan("pics") == 2
    entries = table.entries("pics")
    assert [e.virtual_path for e in entries] == [
        "mounts/pics/a.png",
        "mounts/pics/sub/b.png",
    ]
    # Identity is content; the ref materializes to the real file.
    ref = table.ref("mounts/pics/a.png")
    assert ref.digest == digest_bytes(b"aaa")
    assert ref.local_path() == root / "a.png"
    assert table.resolve(ref.digest) == root / "a.png"
    # Folder navigation, one level at a time.
    listing = table.list_folder("pics")
    assert listing.folders == ("sub",)
    assert [e.name for e in listing.entries] == ["a.png"]

    (row,) = table.descriptors()
    assert row["id"] == "pics"
    assert row["state"] == "ready"
    assert row["entryCount"] == 2
    assert row["source"] == "config"
    assert row["path"] == str(root)
    assert row["priority"] == 0


def test_engine_mount_scans_share_helper_hashes_across_aliases_and_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_server.projects import add_project_routes

    models = tmp_path / "models"
    seed(
        models,
        {
            "model.bin": b"shared model payload",
            "earlier-copy.txt": b"selected without a folder scan",
        },
    )
    payload = models / "model.bin"
    opened = tmp_path / "payload-reads.txt"
    code = f"""
import io, os, runpy

class CountedReader:
    def __init__(self, source, name):
        self.source = source
        self.name = name
        self.recorded = False

    def __getattr__(self, name):
        return getattr(self.source, name)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.source.__exit__(*args)

    def read(self, *args):
        data = self.source.read(*args)
        if data and not self.recorded:
            with open({str(opened)!r}, "a") as output:
                output.write(os.path.basename(self.name) + "\\n")
            self.recorded = True
        return data

original_open = io.open

def counted_open(file, *args, **kwargs):
    source = original_open(file, *args, **kwargs)
    if isinstance(file, (str, os.PathLike)) and os.path.normcase(file) in (
        os.path.normcase({str(payload)!r}),
        os.path.normcase({str(models / "selected.txt")!r}),
    ) and "r" in source.mode:
        return CountedReader(source, file)
    return source

io.open = counted_open
runpy.run_module("dinkster_library", run_name="__main__")
"""
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    monkeypatch.setenv("DINKSTER_LIBRARY_COMMAND", json.dumps([sys.executable, "-c", code]))

    async def scenario() -> None:
        for name in ("first-library", "second-library"):
            library = tmp_path / name
            snapshot = library / "worker-state" / "mounts.json"
            table = MountTable(snapshot, index_root=snapshot.parent / "asset-indexes")
            for identifier in ("models-upscale", "models-upscaler"):
                table.add(MountDef(identifier, models))
            service = MountService(table, library / "mounts.toml")
            server_library = ServerLibrary(
                vault=AssetVault(library / "vault"),
                store=LibraryStore(library / "catalog.sqlite"),
                resolver=table,
            )
            app = create_app(make_engine, SCHEMAS, library=server_library)
            add_project_routes(app, library, engine_version="test")
            add_mount_routes(app, service)
            async with TestClient(TestServer(app)) as client:
                for identifier in ("models-upscale", "models-upscaler"):
                    await service.scan(app, identifier)
                    assert table.descriptors()[0]["state"] == "ready"
                    assert table.ref(f"mounts/{identifier}/model.bin").digest == digest_bytes(
                        b"shared model payload"
                    )
                if name == "first-library":
                    (models / "selected.txt").write_bytes(b"selected without a folder scan")
                for _ in range(2):
                    response = await client.post(
                        "/api/mounts/resolve-path",
                        json={
                            "path": str(models / "selected.txt"),
                            "project": "default",
                            "scope": "local",
                        },
                    )
                    assert response.status == 200
                    body = await response.json()
                    assert body["status"] == "resolved"
                    assert body["asset"]["digest"] == digest_bytes(
                        b"selected without a folder scan"
                    )
                    assert table.ref(body["asset"]["virtualPath"]).local_path() == (
                        models / "selected.txt"
                    )
                    response = await client.get("/api/assets/" + body["asset"]["digest"])
                    assert response.status == 200
                    assert await response.read() == b"selected without a folder scan"
                assert opened.read_text("utf-8").splitlines() == ["model.bin", "selected.txt"]
                await service.scan(app, "models-upscale")
                assert (
                    MountSnapshotResolver(snapshot).resolve(digest_bytes(b"shared model payload"))
                    == payload
                )
                rows = json.loads(snapshot.read_text("utf-8"))["mounts"]
                assert all(Path(row["index"]).is_relative_to(snapshot.parent) for row in rows)
            await service.close()
        assert opened.read_text("utf-8").splitlines() == ["model.bin", "selected.txt"]

    run_scenario(scenario())


@pytest.mark.parametrize("index_location", ("external", "default", "inside", "linked"))
@pytest.mark.parametrize("sidecar", ("absent", "covered", "pending"))
def test_read_grant_leaves_writable_root_unchanged(
    tmp_path: Path, index_location: str, sidecar: str
) -> None:
    from dinkster_assets.library import WRITES_SIDECAR_NAME

    root = tmp_path / "models"
    seed(root, {"weights.bin": b"original weights"})
    if sidecar != "absent":
        observed = (root / "weights.bin").stat()
        (root / WRITES_SIDECAR_NAME).write_text(
            json.dumps(
                {
                    "path": "weights.bin" if sidecar == "covered" else "pending.bin",
                    "digest": digest_bytes(b"original weights"),
                    "size": observed.st_size,
                    "mtimeNs": observed.st_mtime_ns,
                }
            )
            + "\n",
            "utf-8",
        )
    index_root = tmp_path / "indexes"
    if index_location == "inside":
        index_root = root / ".indexes"
    elif index_location == "linked":
        symlink_or_skip(index_root, root, target_is_directory=True)
    table = MountTable(index_root=None if index_location == "default" else index_root)
    table.add(MountDef("models", root, mode="read"))

    def snapshot() -> dict[str, tuple[int, int, bytes | None]]:
        return {
            path.relative_to(root).as_posix(): (
                path.stat().st_mtime_ns,
                path.stat().st_ctime_ns,
                path.read_bytes() if path.is_file() else None,
            )
            for path in (root, *root.rglob("*"))
        }

    before = snapshot()
    assert table.scan("models") == 1
    assert table.ref("mounts/models/weights.bin").read_bytes() == b"original weights"
    assert snapshot() == before
    table.refresh_publication("models")
    service = MountService(table, tmp_path / "mounts.toml")
    with LibraryClient(tmp_path / "library") as helper:
        assert (
            table.scan(
                "models",
                scan_index=lambda root, output, report: service._scan_index(
                    helper, root, output, report
                ),
            )
            == 1
        )
        selected = table.ref_path(
            root / "weights.bin",
            ("models",),
            index_file=lambda root, output, relative: service._scan_index(
                helper, root, output, relative=relative
            ),
        )
    assert selected is not None and selected.read_bytes() == b"original weights"
    writer = AssetWriter(table)
    with pytest.raises(AssetError, match="read-only"):
        writer.save_bytes({"mount": "models", "prefix": "nested/new"}, b"no write", suffix=".bin")
    with pytest.raises(AssetError, match="read-only"):
        writer.recover_named_asset(selected)
    assert snapshot() == before
    if index_location == "external":
        assert (index_root / "models.json").is_file()


def test_publication_before_scan_preserves_worker_index(tmp_path: Path) -> None:
    root = tmp_path / "models"
    seed(root, {"weights.bin": b"original weights"})
    snapshot = tmp_path / "worker-state" / "mounts.json"
    index_root = tmp_path / "indexes"
    table = MountTable(snapshot, index_root=index_root)
    table.add(MountDef(id="models", path=root))
    assert table.scan("models") == 1
    digest = digest_bytes(b"original weights")
    index = index_root / "models.json"
    warm = json.loads(index.read_text("utf-8"))

    restarted = MountTable(snapshot, index_root=index_root)
    restarted.add(MountDef(id="models", path=root))
    restarted.refresh_publication("models")

    assert restarted.entries("models") == ()
    assert json.loads(index.read_text("utf-8")) == warm
    worker = MountSnapshotResolver(snapshot)
    assert worker.resolve(digest) == root / "weights.bin"

    # Another scanner can publish while this engine retains its earlier catalog.
    (root / "new.bin").write_bytes(b"new weights")
    assert table.scan("models") == 2
    updated = index.read_bytes()
    restarted.refresh_publication("models")
    assert index.read_bytes() == updated
    assert MountSnapshotResolver(snapshot).resolve(digest_bytes(b"new weights")) == root / "new.bin"
    assert restarted.scan("models") == 2
    assert restarted.ref("mounts/models/weights.bin").read_bytes() == b"original weights"


def test_mount_retains_missing_identity_and_recovers_it_after_restart(tmp_path: Path) -> None:
    root = tmp_path / "models"
    seed(root, {"weights.bin": b"original weights"})
    index_root = tmp_path / "indexes"
    table = MountTable(index_root=index_root)
    table.add(MountDef(id="models", path=root))
    assert table.scan("models") == 1
    old = table.ref("mounts/models/weights.bin")
    (root / "weights.bin").unlink()
    assert table.scan("models") == 0
    assert table.entries("models") == ()
    (missing,) = table.missing_entries("models")
    assert missing.digest == old.digest
    assert missing.metadata["missing"] is True
    assert table.resolve(old.digest) is None
    assert table.descriptors()[0]["missingEntryCount"] == 1

    restored = MountTable(index_root=index_root)
    restored.add(MountDef(id="models", path=root))
    assert restored.scan("models") == 0
    assert restored.missing_entries("models") == (missing,)
    (root / "weights.bin").write_bytes(b"original weights")
    assert restored.scan("models") == 1
    assert restored.missing_entries("models") == ()
    assert restored.ref("mounts/models/weights.bin").digest == old.digest
    assert restored.descriptors()[0]["missingEntryCount"] == 0


def test_mount_splits_changed_content_without_reusing_old_identity(tmp_path: Path) -> None:
    root = tmp_path / "models"
    seed(root, {"weights.bin": b"first"})
    table = MountTable(index_root=tmp_path / "indexes")
    table.add(MountDef(id="models", path=root))
    table.scan("models")
    old = table.ref("mounts/models/weights.bin")
    (root / "weights.bin").write_bytes(b"second weights")
    table.scan("models")
    replacement = table.ref("mounts/models/weights.bin")
    assert replacement.digest == digest_bytes(b"second weights")
    assert replacement.digest != old.digest
    assert table.resolve(old.digest) is None
    assert [entry.digest for entry in table.missing_entries("models")] == [old.digest]
    table.scan("models")
    assert [entry.digest for entry in table.missing_entries("models")] == [old.digest]
    (root / "weights.bin").write_bytes(b"first")
    table.scan("models")
    assert table.ref("mounts/models/weights.bin").digest == old.digest
    assert [entry.digest for entry in table.missing_entries("models")] == [replacement.digest]


def test_snapshot_resolver_filters_kind_and_ranks_duplicate_digest_roots(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "mounts-snapshot.json"
    checkpoint_one = tmp_path / "checkpoints-one"
    checkpoint_two = tmp_path / "checkpoints-two"
    loras = tmp_path / "loras"
    payload = b"same model bytes"
    seed(checkpoint_one, {"first.safetensors": payload})
    seed(checkpoint_two, {"second.safetensors": payload})
    seed(loras, {"copy.safetensors": payload})
    digest = digest_bytes(payload)

    table = MountTable(snapshot)
    table.add(
        MountDef(id="checkpoint-one", path=checkpoint_one, priority=2),
        kind="model/checkpoint",
    )
    table.add(MountDef(id="loras", path=loras), kind="model/lora")
    table.scan("checkpoint-one")
    table.scan("loras")
    resolver = MountSnapshotResolver(snapshot)
    assert resolver.resolve_for_kind(digest, "model/checkpoint") == (
        checkpoint_one / "first.safetensors"
    )
    assert resolver.resolve_for_kind(digest, "model/lora") == (loras / "copy.safetensors")

    table.add(
        MountDef(id="checkpoint-two", path=checkpoint_two, priority=-1),
        kind="model/checkpoint",
    )
    table.scan("checkpoint-two")
    assert resolver.resolve_for_kind(digest, "model/checkpoint") == (
        checkpoint_two / "second.safetensors"
    )
    assert resolver.resolve_for_kind(digest, "model/lora") == (loras / "copy.safetensors")


def test_missing_directory_is_a_failed_row_not_a_crash(tmp_path: Path) -> None:
    table = MountTable()
    table.add(MountDef(id="gone", path=tmp_path / "unplugged"))
    with pytest.raises(AssetError):
        table.scan("gone")
    (row,) = table.descriptors()
    assert row["state"] == "failed"
    assert "unplugged" in str(row["error"])
    # A failed mount serves nothing but stays visible and re-scannable.
    assert table.entries("gone") == ()
    seed(tmp_path / "unplugged", {"late.txt": b"now it exists"})
    assert table.scan("gone") == 1
    (row,) = table.descriptors()
    assert row["state"] == "ready"


# --- the worker snapshot: runtime changes without a restart -------------------


def test_snapshot_resolver_follows_runtime_mount_changes(tmp_path: Path) -> None:
    snapshot = tmp_path / "mounts-snapshot.json"
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    seed(root_a, {"one.bin": b"content-one"})
    seed(root_b, {"two.bin": b"content-two"})
    digest_a = digest_bytes(b"content-one")
    digest_b = digest_bytes(b"content-two")

    table = MountTable(snapshot)
    resolver = MountSnapshotResolver(snapshot)
    # Before any scan there is no snapshot: resolves nothing, no error.
    assert resolver.resolve(digest_a) is None

    table.add(MountDef(id="a", path=root_a))
    table.scan("a")
    assert resolver.resolve(digest_a) == root_a / "one.bin"
    assert resolver.resolve(digest_b) is None

    # A mount granted AFTER the resolver was constructed becomes visible
    # to the same resolver instance: this is the live-worker story.
    table.add(MountDef(id="b", path=root_b))
    table.scan("b")
    assert resolver.resolve(digest_b) == root_b / "two.bin"

    # Revocation is equally live.
    table.remove("a")
    assert resolver.resolve(digest_a) is None
    assert resolver.resolve(digest_b) == root_b / "two.bin"


def test_mount_priority_orders_engine_and_worker_resolution_deterministically(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "mounts-snapshot.json"
    payload = b"identical content"
    roots = {
        "a-tie": tmp_path / "a-tie",
        "b-tie": tmp_path / "b-tie",
        "z-lower": tmp_path / "z-lower",
    }
    for mount_id, root in roots.items():
        seed(root, {f"{mount_id}.bin": payload})
    digest = digest_bytes(payload)
    mounts = (
        MountDef(id="b-tie", path=roots["b-tie"], priority=2),
        MountDef(id="z-lower", path=roots["z-lower"], priority=-1),
        MountDef(id="a-tie", path=roots["a-tie"], priority=2),
    )

    table = MountTable(snapshot)
    for mount in mounts:  # deliberately not priority or id order
        table.add(mount, kind="model/checkpoint")
    for mount_id in ("a-tie", "z-lower", "b-tie"):  # reverse scan order
        table.scan(mount_id)
    resolver = MountSnapshotResolver(snapshot)

    assert table.mounts_for_kind("model/checkpoint") == (
        "z-lower",
        "a-tie",
        "b-tie",
    )
    assert table.resolve(digest) == roots["z-lower"] / "z-lower.bin"
    assert resolver.resolve(digest) == roots["z-lower"] / "z-lower.bin"
    assert resolver.resolve_for_kind(digest, "model/checkpoint") == (
        roots["z-lower"] / "z-lower.bin"
    )
    assert [row["id"] for row in json.loads(snapshot.read_text())["mounts"]] == [
        "z-lower",
        "a-tie",
        "b-tie",
    ]
    assert [row["priority"] for row in json.loads(snapshot.read_text())["mounts"]] == [-1, 2, 2]

    table.remove("z-lower")
    assert table.resolve(digest) == roots["a-tie"] / "a-tie.bin"
    assert resolver.resolve(digest) == roots["a-tie"] / "a-tie.bin"

    # A restart from reversed config order and another scan order has the
    # same winner; neither TOML position nor insertion/scan order is authority.
    reversed_config = "\n".join(dump_mounts((mount,)).strip() for mount in reversed(mounts))
    restarted = MountTable(tmp_path / "restart-snapshot.json")
    for mount in parse_mounts(reversed_config):
        restarted.add(mount, kind="model/checkpoint")
    for mount in mounts:
        restarted.scan(mount.id)
    assert restarted.resolve(digest) == roots["z-lower"] / "z-lower.bin"
    assert (
        MountSnapshotResolver(tmp_path / "restart-snapshot.json").resolve(digest)
        == roots["z-lower"] / "z-lower.bin"
    )


def test_mount_roots_are_kind_scoped_ranked_and_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot.json"
    env = {"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    resolver = MountSnapshotResolver(snapshot)
    assert resolver.roots_for_kind("model/embedding") == ()
    assert mount_roots_for_kind("model/embedding", env=env) == ()
    table = MountTable(snapshot)
    roots = {name: tmp_path / name for name in ("b-tie", "a-tie", "z-first", "other")}
    for name, priority, kind in (
        ("b-tie", 3, "model/embedding"),
        ("other", -20, "model/checkpoint"),
        ("a-tie", 3, "model/embedding"),
        ("z-first", -2, "model/embedding"),
    ):
        roots[name].mkdir()
        table.add(MountDef(id=name, path=roots[name], priority=priority), kind=kind)
        table.scan(name)
    # Snapshot row order is not the authority: priority and id are.
    body = json.loads(snapshot.read_text())
    body["mounts"].reverse()
    snapshot.write_text(json.dumps(body))
    expected = (roots["z-first"], roots["a-tie"], roots["b-tie"])
    captured = resolver.roots_for_kind("model/embedding")
    assert captured == expected
    assert mount_roots_for_kind("model/embedding") == expected
    assert mount_roots_for_kind("model/checkpoint", env=env) == (roots["other"],)
    assert mount_roots_for_kind("model/embedding/child", env=env) == ()
    # Directory authority survives an unavailable file index.
    for row in body["mounts"]:
        Path(row["index"]).unlink()
    assert MountSnapshotResolver(snapshot).roots_for_kind("model/embedding") == expected
    table.remove("z-first")
    assert captured == expected
    assert resolver.roots_for_kind("model/embedding") == expected[1:]
    assert mount_roots_for_kind("model/embedding", env=env) == expected[1:]
    snapshot.unlink()
    assert resolver.roots_for_kind("model/embedding") == ()
    assert mount_roots_for_kind("model/embedding", env=env) == ()


@pytest.mark.parametrize("isolated", [False, True])
def test_public_mount_roots_in_ordinary_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated: bool
) -> None:
    late_text = "late embedding " * 24
    first_text = "preferred embedding " * 20
    mounts_root = tmp_path
    pack = tmp_path / "pack"
    pack.mkdir()
    manifest_path = pack / "dinkster-pack.toml"
    manifest_path.write_text(
        '[pack]\nname = "root-probe"\npublisher = "dinkster"\n'
        'namespaces = ["rootprobe"]\n[pack.entry]\nnodes = "root_probe:NODES"\n'
    )
    (pack / "root_probe.py").write_text(
        "import json\n"
        "from dinkster_api.v1 import Node, NodeSchema, Output, TypeExpr, mount_roots_for_kind\n"
        "class Probe(Node):\n"
        "    @classmethod\n"
        "    def define_schema(cls):\n"
        "        return NodeSchema(node_type='rootprobe.read',  "
        "body=(Output('roots', TypeExpr.concrete('STRING')),))\n"
        "    @classmethod\n"
        "    def execute(cls):\n"
        "        roots = mount_roots_for_kind('model/embedding')\n"
        "        return cls.outputs(roots=json.dumps([(str(root), "
        "(root / 'sentinel.txt').read_text()) for root in roots]))\n"
        "NODES = (Probe,)\n"
    )
    snapshot = tmp_path / "snapshot.json"
    table = MountTable(snapshot)
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        worker: InProcessWorker | IsolatedWorker
        if isolated:
            worker = IsolatedWorker(
                manifest_path, registry, extra_env={"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
            )
            await worker.start()
        else:
            worker, registry, _, _ = load_pack(
                load_manifest(manifest_path), import_from_pack_root=True, registry=registry
            )
        try:
            expected: list[list[str]] = []
            for name, priority, kind, text in (
                ("late", 4, "model/embedding", late_text),
                ("unrelated", -9, "model/checkpoint", "not an embedding"),
                ("first", -1, "model/embedding", first_text),
            ):
                seed(mounts_root / name, {"sentinel.txt": text.encode()})
                table.add(MountDef(id=name, path=mounts_root / name, priority=priority), kind=kind)
                table.scan(name)
                if kind == "model/embedding":
                    expected.insert(0, [str(mounts_root / name), text])
                engine = Engine(
                    schemas=dict(worker.schemas),
                    registry=registry,
                    worker=worker,
                    cache=MemoryLRUCache(),
                )
                result = await engine.run(
                    Graph(nodes={"read": GraphNode("rootprobe.read", {})}), ["read"]
                )
                actual = result.outputs["read"]["roots"].resolve()
                assert isinstance(actual, str)
                assert json.loads(actual) == expected
            graph = Graph(nodes={"read": GraphNode("rootprobe.read", {})})
            base = engine.pin_execution()
            contexts = (
                AssetFolderContext(("late", "first")),
                AssetFolderContext(("first", "late")),
                AssetFolderContext(()),
            )
            results = await asyncio.gather(
                *(
                    engine.run(graph, ["read"], execution=replace(base, asset_folders=context))
                    for context in contexts
                )
            )
            assert [
                json.loads(cast(str, result.outputs["read"]["roots"].resolve()))
                for result in results
            ] == [
                [
                    [str(mounts_root / "late"), late_text],
                    [str(mounts_root / "first"), first_text],
                ],
                [
                    [str(mounts_root / "first"), first_text],
                    [str(mounts_root / "late"), late_text],
                ],
                [],
            ]
            service = MountService(table, tmp_path / "mounts.toml", allow_changes=True)
            service.projects.update(
                "project-a", ["late", "first"], available=service.mount_ids(), output=None
            )
            service.projects.update(
                "project-b", ["first", "late"], available=service.mount_ids(), output=None
            )
            store = LibraryStore(tmp_path / "library.sqlite")
            library = ServerLibrary(
                AssetVault(tmp_path / "vault"),
                store,
                resolver=table,
                project_folders_for=service.project_context,
            )

            def serve_engine(on_event: EventListener | None = None) -> Engine:
                return Engine(
                    schemas=dict(worker.schemas),
                    registry=registry,
                    worker=worker,
                    cache=MemoryLRUCache(),
                    on_event=on_event,
                )

            app = create_app(
                serve_engine, dict(worker.schemas), library=library, max_running_jobs=2
            )
            client = TestClient(TestServer(app))
            await client.start_server()
            try:
                for project in ("project-a", "project-b"):
                    response = await client.post(
                        "/api/jobs",
                        json={
                            "clientId": "projects",
                            "jobId": project,
                            "project": project,
                            "graph": graph_to_wire(graph),
                            "targets": ["read"],
                        },
                    )
                    assert response.status == 202, await response.text()
                async with asyncio.timeout(10):
                    for project, roots in (("project-a", expected[::-1]), ("project-b", expected)):
                        assert len(json.dumps(roots)) > INLINE_STRING_CAP
                        while True:
                            status = await (
                                await client.get(f"/api/jobs/projects/{project}")
                            ).json()
                            assert status["state"] != "failed", status
                            if status["state"] == "completed":
                                descriptor = status["outputs"]["read"]["roots"]
                                assert descriptor["typeId"] == "STRING"
                                assert "value" not in descriptor
                                response = await client.get(
                                    "/api/values",
                                    params={
                                        "clientId": "projects",
                                        "jobId": project,
                                        "nodeId": "read",
                                        "outputId": "roots",
                                        "rendition": "text",
                                    },
                                )
                                assert response.status == 200, await response.text()
                                actual = json.loads(await response.text())
                                assert actual == roots
                                break
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "projects",
                        "jobId": "bad",
                        "project": "Bad Project",
                        "graph": graph_to_wire(graph),
                        "targets": ["read"],
                    },
                )
                assert response.status == 400
            finally:
                await client.close()
                store.close()
            # A project preference never grants a revoked root, even in a pinned run context.
            table.remove("late")
            result = await engine.run(
                graph,
                ["read"],
                execution=replace(base, asset_folders=contexts[0]),
                cache_enabled=False,
            )
            assert json.loads(cast(str, result.outputs["read"]["roots"].resolve())) == [
                [str(mounts_root / "first"), first_text]
            ]
        finally:
            await worker.close()

    run_scenario(scenario())


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("operation", ["add", "add-project", "remove", "output", "project"])
def test_failed_folder_persistence_preserves_live_and_saved_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restart: bool, operation: str
) -> None:
    import os

    config = tmp_path / "mounts.toml"
    snapshot = tmp_path / "snapshot.json"
    table = MountTable(snapshot, output_mount="first")
    for name in ("first", "second"):
        seed(tmp_path / name, {"file.bin": name.encode()})
        table.add(MountDef(name, tmp_path / name, "readwrite"))
        table.scan(name)
    service = MountService(table, config, allow_changes=True, restart_for_changes=restart)
    service.persist()
    before = config.read_bytes()
    snapshot_before = snapshot.read_bytes()
    replace = os.replace

    def fail_settings_replace(source: object, destination: object) -> None:
        target = tmp_path / (
            "project-folders.json" if operation in ("project", "add-project") else "mounts.toml"
        )
        if destination == target:
            raise OSError("settings volume is unavailable")
        replace(source, destination)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "replace", fail_settings_replace)

    async def scenario() -> None:
        client = await make_client(service)
        try:
            if operation in ("add", "add-project"):
                seed(tmp_path / "third", {"file.bin": b"third"})
                response = await client.post(
                    "/api/mounts",
                    json={"id": "third", "path": str(tmp_path / "third"), "mode": "readwrite"},
                )
            elif operation == "remove":
                response = await client.delete("/api/mounts/second")
            elif operation == "output":
                response = await client.put("/api/mounts/output", json={"id": "second"})
            else:
                response = await client.put(
                    "/api/mounts/projects/default",
                    json={"mounts": ["second"], "outputMount": "second"},
                )
            assert response.status == 500
            current = await (await client.get("/api/mounts")).json()
            assert [row["id"] for row in current["mounts"]] == ["first", "second"]
            assert current["outputMount"] == "first"
            assert current["restartRequired"] is False
            assert snapshot.read_bytes() == snapshot_before
            assert config.read_bytes() == before
            assert (await client.get("/api/mounts/second/entries")).status == 200
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())


# --- the API surface ----------------------------------------------------------


async def make_client(service: MountService) -> TestClient:
    app = create_app(make_engine, SCHEMAS)
    add_mount_routes(app, service)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


@pytest.mark.parametrize("machine_access", [False, True])
def test_storage_folder_deletion_requires_operator_and_unused_writable_grant(
    tmp_path: Path,
    machine_access: bool,
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    folder = tmp_path / "user-added"
    folder.mkdir()
    (folder / "inside.txt").write_bytes(b"remove only this")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept.txt").write_bytes(b"keep outside")
    symlink_or_skip(folder / "outside-link", outside, target_is_directory=True)

    async def scenario() -> None:
        with LibraryClient(tmp_path / "library") as helper:
            MountConfiguration.load(helper).save((MountDef("added", folder, "read"),))
            service = MountService(MountTable(), library=helper, allow_changes=not machine_access)
            app = create_app(
                make_engine,
                SCHEMAS,
                machine_access=MachineAccessPolicy() if machine_access else None,
                authenticator=StaticBearerAuthenticator(
                    {
                        "operator": Principal(
                            "operator",
                            {
                                "local": frozenset(
                                    {"assets:read", "assets:write"}
                                    | (set() if machine_access else {"settings:write"})
                                )
                            },
                        ),
                        "reader": Principal(
                            "reader", {"local": frozenset({"assets:read"})}, kind="agent"
                        ),
                    }
                ),
            )
            add_mount_routes(app, service)
            operator = {"Authorization": "Bearer operator"}
            url = "/api/mounts/added/removal"
            async with TestClient(TestServer(app)) as client:
                try:
                    assert (await client.get(url)).status == 401
                    assert (
                        await client.get(url, headers={"Authorization": "Bearer reader"})
                    ).status == 403
                    response = await client.get(url, headers=operator)
                    assert response.status == 200, await response.text()
                    preview = await response.json()
                    row = preview["folders"][0]
                    assert row["createdByProject"] is None and row["files"] == 2
                    body = {"revision": preview["revision"], "confirmation": "added"}
                    assert (await client.delete(url, headers=operator, json=body)).status == 403
                    helper.call(
                        "folders.grants.patch",
                        revision=body["revision"],
                        patch={"mounts": {"added": {"mode": "readwrite"}}},
                    )
                    assert (await client.delete(url, headers=operator, json=body)).status == 409
                    body["revision"] = helper.call("folders.removal.list")["revision"]
                    assert (
                        await client.delete(
                            url, headers=operator, json={"revision": body["revision"]}
                        )
                    ).status == 409
                    helper.call("projects.register", id="film")
                    membership = cast(
                        "dict[str, object]", helper.call("folders.projects.get")["folders"]
                    )
                    helper.call(
                        "folders.projects.patch",
                        revision=membership["revision"],
                        patch={"shared": [], "projects": {"film": ["added"]}},
                    )
                    assert (await client.delete(url, headers=operator, json=body)).status == 409
                    assert (folder / "inside.txt").read_bytes() == b"remove only this"
                    helper.call("projects.delete", id="film", revision=1)
                    response = await client.delete(url, headers=operator, json=body)
                    assert response.status == 403, await response.text()
                    assert "Dinkster did not make this folder" in (await response.json())["error"]
                    assert (folder / "inside.txt").read_bytes() == b"remove only this"
                    assert (outside / "kept.txt").read_bytes() == b"keep outside"
                    assert service.settings_table.get("added") is not None
                    response = await client.post(
                        url, headers=operator, json={"revision": body["revision"]}
                    )
                    assert response.status == 200, await response.text()
                    assert (folder / "inside.txt").read_bytes() == b"remove only this"
                    assert (outside / "kept.txt").read_bytes() == b"keep outside"
                    assert "added" not in {
                        row["id"]
                        for row in (
                            await (await client.get("/api/mounts/removal", headers=operator)).json()
                        )["folders"]
                    }
                finally:
                    await service.close()

    run_scenario(scenario())


def test_selection_options_api_uses_live_grants_without_exposing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot.json"
    root = tmp_path / "private-model-directory"
    seed(root, {"vendor/model/model_index.json": b"{}"})
    table = MountTable(snapshot)
    (mount,) = parse_mounts(
        dump_mounts((MountDef(id="diffusers", path=root, kind="model/diffusers"),))
    )
    table.add(mount)
    table.scan("diffusers")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    async def scenario() -> None:
        client = await make_client(MountService(table))
        try:
            response = await client.get("/api/assets/selections?kind=model/diffusers")
            assert response.status == 200
            assert await response.json() == {
                "kind": "model/diffusers",
                "options": [{"name": "vendor/model", "shape": "directory"}],
            }
            table.remove("diffusers")
            response = await client.get("/api/assets/selections?kind=model/diffusers")
            assert await response.json() == {"kind": "model/diffusers", "options": []}
            for kind in ("", "../private-model-directory", "model/checkpoint"):
                response = await client.get("/api/assets/selections", params={"kind": kind})
                assert response.status == 400
                assert await response.json() == {"error": "unsupported-selection-kind"}
        finally:
            await client.close()

    run_scenario(scenario())


async def wait_for_state(
    client: TestClient,
    mount_id: str,
    state: str,
    timeout: float = 5.0,
    *,
    project: str = "default",
) -> None:
    async with asyncio.timeout(timeout):
        while True:
            resp = await client.get("/api/mounts", params={"project": project})
            rows = (await resp.json())["mounts"]
            row = next((r for r in rows if r["id"] == mount_id), None)
            if row is not None and row["state"] == state:
                return
            await asyncio.sleep(0.02)


def test_mount_folder_sizes_count_hardlinks_without_removing_names(tmp_path: Path) -> None:
    root = tmp_path / "models"
    seed(root, {"checkpoints/one.bin": b"1234567", "loras/other.bin": b"abc"})
    (root / "checkpoints/alias.bin").hardlink_to(root / "checkpoints/one.bin")
    (root / "loras/shared.bin").hardlink_to(root / "checkpoints/one.bin")
    table = MountTable(tmp_path / "snapshot.json")
    for mount_id, path, kind in (
        ("models", root, ""),
        ("checkpoints", root / "checkpoints", "model/checkpoint"),
        ("loras", root / "loras", "model/lora"),
    ):
        table.add(MountDef(mount_id, path), kind=kind)
        table.scan(mount_id)

    async def scenario() -> None:
        client = await make_client(MountService(table))
        try:
            response = await client.get("/api/mounts")
            assert response.status == 200
            rows = {row["id"]: row for row in (await response.json())["mounts"]}
            assert rows["models"]["folderSize"]["bytes"] == 10
            assert rows["checkpoints"]["folderSize"]["bytes"] == 7
            assert rows["loras"]["folderSize"]["bytes"] == 10
            assert [
                rows[key]["folderSize"]["files"] for key in ("models", "checkpoints", "loras")
            ] == [4, 2, 2]
            shared = rows["checkpoints"]["folderSize"]["hardlinks"]
            assert len(shared) == 1 and list(shared.values()) == [7]
            assert rows["loras"]["folderSize"]["hardlinks"] == shared
            assert rows["models"]["folderSize"]["hardlinks"] == shared
            assert [rows[key]["entryCount"] for key in ("models", "checkpoints", "loras")] == [
                4,
                2,
                2,
            ]
            entries = await client.get("/api/mounts/checkpoints/entries")
            assert {row["name"] for row in (await entries.json())["entries"]} == {
                "one.bin",
                "alias.bin",
            }
        finally:
            await client.close()

    asyncio.run(scenario())


def test_mount_folder_sizes_observe_current_files_without_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    seed(root, {"one.bin": b"abc", "nested/two.bin": b"elevenbytes"})
    table = MountTable(tmp_path / "snapshot.json")
    table.add(MountDef("models", root))
    table.add(MountDef("alias", root))
    table.add(MountDef("pending", tmp_path / "pending"))
    table.scan("models")
    table.scan("alias")
    (root / ".hidden").write_bytes(b"ignored")
    (root / "partial.part").write_bytes(b"unfinished")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside the grant")
    symlink_or_skip(root / "outside.bin", outside)

    def no_hash(*args: object, **kwargs: object) -> None:
        pytest.fail("folder size observation must not hash file contents")

    monkeypatch.setattr("dinkster_assets.library.digest_file_with_record", no_hash)

    async def scenario() -> None:
        client = await make_client(MountService(table, allow_changes=True))

        async def sizes() -> dict[str, object]:
            response = await client.get("/api/mounts")
            assert response.status == 200
            return {row["id"]: row["folderSize"] for row in (await response.json())["mounts"]}

        try:
            observed = await sizes()
            available = observed["models"]
            assert isinstance(available, dict)
            assert available["status"] == "available"
            assert available["bytes"] == 14
            assert available["files"] == 2
            assert isinstance(available["folder"], str)
            assert str(root) not in available["folder"]
            assert observed["alias"] == available
            assert observed["pending"] == {"status": "unavailable"}
            (root / "one.bin").write_bytes(b"12345")
            (root / "added.bin").write_bytes(b"seven!!")
            assert (await sizes())["models"] == {**available, "bytes": 23, "files": 3}
            response = await client.put(
                "/api/mounts/projects/default", json={"mounts": ["models"], "outputMount": None}
            )
            assert response.status == 200
            response = await client.get("/api/mounts/locations")
            assert response.status == 200
            locations = {row["id"]: row for row in (await response.json())["mounts"]}
            assert locations["alias"]["folderSize"] == {**available, "bytes": 23, "files": 3}
            (root / "nested/two.bin").unlink()
            assert (await sizes())["models"] == {**available, "bytes": 12, "files": 2}
            response = await client.get("/api/mounts/locations")
            locations = {row["id"]: row for row in (await response.json())["mounts"]}
            assert locations["alias"]["folderSize"] == {**available, "bytes": 12, "files": 2}
            (root / "one.bin").unlink()
            (root / "added.bin").unlink()
            assert (await sizes())["models"] == {**available, "bytes": 0, "files": 0}
            private = tmp_path / "private"
            seed(private, {"secret.bin": b"private contents outside the grant"})
            nested = root / "nested"
            original_directory = nested.stat()
            scandir = os.scandir
            replaced = False

            def replace_directory(path: int | str | os.PathLike[str]):
                nonlocal replaced
                selected = (
                    os.path.samestat(original_directory, os.fstat(path))
                    if isinstance(path, int)
                    else Path(path) == nested
                )
                if selected and not replaced:
                    replaced = True
                    nested.rename(root / "retained")
                    nested.symlink_to(private, target_is_directory=True)
                return scandir(path)

            with monkeypatch.context() as race:
                race.setattr(os, "scandir", replace_directory)
                if scandir in os.supports_fd:
                    race.setattr(os, "supports_fd", os.supports_fd | {replace_directory})
                # Force a re-walk so the in-walk symlink race is exercised even
                # though warm GET /api/mounts serves cached folder sizes when
                # nothing on disk changed.
                table.invalidate_folder_sizes("models")
                assert (await sizes())["models"] == {"status": "unavailable"}
            root.rename(tmp_path / "removed")
            assert (await sizes())["models"] == {"status": "unavailable"}
        finally:
            await client.close()

    run_scenario(scenario())


def test_mounts_read_surface(tmp_path: Path) -> None:
    root = tmp_path / "granted"
    seed(
        root,
        {
            "cat.png": b"cat",
            "dog.png": b"dog",
            "notes/readme.txt": b"hello",
        },
    )
    table = MountTable(tmp_path / "snap.json")
    table.add(MountDef(id="pics", path=root))
    table.scan("pics")

    async def scenario() -> None:
        client = await make_client(MountService(table))
        resp = await client.get("/api/mounts")
        assert resp.status == 200
        listing = await resp.json()
        assert listing["mountChangesAllowed"] is False
        (row,) = listing["mounts"]
        assert (row["id"], row["state"], row["entryCount"]) == ("pics", "ready", 3)

        # Folder navigation.
        resp = await client.get("/api/mounts/pics/list")
        body = await resp.json()
        assert body["folders"] == ["notes"]
        assert [e["name"] for e in body["entries"]] == ["cat.png", "dog.png"]
        assert [e["kind"] for e in body["entries"]] == ["media/image", "media/image"]
        resp = await client.get("/api/mounts/pics/list", params={"path": "notes"})
        body = await resp.json()
        assert [e["virtualPath"] for e in body["entries"]] == ["mounts/pics/notes/readme.txt"]

        # Query-first paged browse: the cursor binds the query.
        resp = await client.get("/api/mounts/pics/entries", params={"limit": "2"})
        body = await resp.json()
        assert [e["name"] for e in body["entries"]] == ["cat.png", "dog.png"]
        cursor = body["cursor"]
        resp = await client.get("/api/mounts/pics/entries", params={"limit": "2", "cursor": cursor})
        body = await resp.json()
        assert [e["name"] for e in body["entries"]] == ["readme.txt"]
        assert "cursor" not in body

        resp = await client.get("/api/mounts/pics/entries", params={"q": "dog"})
        body = await resp.json()
        assert [e["name"] for e in body["entries"]] == ["dog.png"]
        # A cursor minted for one query refuses to page another.
        resp = await client.get("/api/mounts/pics/entries", params={"q": "dog", "cursor": cursor})
        assert resp.status == 400

        resp = await client.get("/api/mounts/nope/entries")
        assert resp.status == 404
        # Mutation without the opt-in refuses with a machine-readable key
        # a client can distinguish from "no such endpoint".
        resp = await client.post("/api/mounts", json={"id": "x", "path": str(tmp_path)})
        assert resp.status == 403
        assert (await resp.json())["error"] == "mount-changes-disabled"
        resp = await client.delete("/api/mounts/pics")
        assert resp.status == 403
        assert (await resp.json())["error"] == "mount-changes-disabled"
        await client.close()

    run_scenario(scenario())


def test_restart_keeps_verified_media_before_its_queued_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media"
    seed(media, {"kept.png": b"unchanged", "changed.png": b"before", "removed.png": b"removed"})
    models = tmp_path / "models"
    models.mkdir()
    indexes = tmp_path / "indexes"
    previous = MountTable(index_root=indexes)
    previous.add(MountDef("media", media))
    previous.scan("media")
    kept = digest_bytes(b"unchanged")
    changed = digest_bytes(b"before")
    removed = digest_bytes(b"removed")
    modified = (media / "changed.png").stat()
    (media / "changed.png").write_bytes(b"after!")
    os.utime(media / "changed.png", ns=(modified.st_atime_ns, modified.st_mtime_ns))
    (media / "removed.png").unlink()
    previous.close()

    table = MountTable(tmp_path / "mounts.json", index_root=indexes)
    table.add(MountDef("models", models))
    table.add(MountDef("media", media))
    service = MountService(table)

    async def scenario() -> None:
        client = await make_client(service)
        entered = asyncio.Event()
        release = asyncio.Event()
        scan = service.scan

        async def hold_first_scan(app, mount_id: str, *, pending_only: bool = False) -> None:
            if mount_id == "models":
                entered.set()
                await release.wait()
            await scan(app, mount_id, pending_only=pending_only)

        monkeypatch.setattr(service, "scan", hold_first_scan)
        startup = asyncio.create_task(service.scan_all(client.app))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            assert table.resolve(kept) == media / "kept.png"
            assert table.resolve(changed) is None
            assert table.resolve(removed) is None
            response = await client.get("/api/mounts/media/entries")
            assert response.status == 200
            assert [entry["name"] for entry in (await response.json())["entries"]] == ["kept.png"]
            assert "media" in table.pending()
        finally:
            release.set()
            await startup
            await service.close()
            await client.close()

    run_scenario(scenario())


def test_automatic_mount_scans_preserve_ready_catalog_until_explicit_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    seed(root, {"first.bin": b"first"})
    table = MountTable(tmp_path / "mounts.json")
    table.add(MountDef(id="models", path=root), source="shared-models")
    service = MountService(table, allow_changes=True)

    async def scenario() -> None:
        client = await make_client(service)
        try:
            async with service._scan_lock:
                startup = asyncio.create_task(service.scan_all(client.app))
                await asyncio.sleep(0)
                assert (await client.get("/api/mounts")).status == 200
                table.scan("models")
                seed(root, {"later.bin": b"later"})
            await startup
            await asyncio.gather(*tuple(service._tasks))
            response = await (await client.get("/api/mounts")).json()
            (row,) = response["mounts"]
            assert row["state"] == "ready"
            assert row["entryCount"] == 1

            scanned = asyncio.Event()
            release = asyncio.Event()
            scan = service.scan

            async def hold_completion(app, mount_id: str, *, pending_only: bool = False) -> None:
                await scan(app, mount_id, pending_only=pending_only)
                scanned.set()
                await release.wait()

            monkeypatch.setattr(service, "scan", hold_completion)
            assert (await client.post("/api/mounts/models/retry")).status == 202
            await scanned.wait()
            response = await (await client.get("/api/mounts")).json()
            (row,) = response["mounts"]
            assert row["state"] == "ready"
            assert row["entryCount"] == 2
            seed(root, {"last.bin": b"last"})
            # An acknowledged retry must reread even if the old scan is still returning.
            assert (await client.post("/api/mounts/models/retry")).status == 202
            release.set()
            await asyncio.gather(*tuple(service._tasks))
            response = await (await client.get("/api/mounts")).json()
            (row,) = response["mounts"]
            assert row["state"] == "ready"
            assert row["entryCount"] == 3
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())


def test_mounts_api_exposes_scan_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dinkster_library.reading import executing_workflow

    root = tmp_path / "models"
    seed(root, {"model.bin": b"model bytes"})
    table = MountTable(tmp_path / "library" / "mounts.json")
    table.add(MountDef(id="models", path=root))
    import dinkster_assets.library as library_module

    hashing = Event()
    release = Event()

    def held_digest(path: Path):
        hashing.set()
        assert release.wait(5)
        return real_digest_file_with_record(path)

    monkeypatch.setattr(library_module, "digest_file_with_record", held_digest)

    async def scenario() -> None:
        service = MountService(table)
        client = await make_client(service)
        ws = await client.ws_connect("/api/events?clientId=scan-progress")
        try:
            with executing_workflow():
                scan = asyncio.create_task(
                    service.scan(cast(TestServer, client.server).app, "models")
                )
                async with asyncio.timeout(5):
                    while True:
                        rows = (await (await client.get("/api/mounts")).json())["mounts"]
                        progress = rows[0].get("scanProgress", {})
                        if progress.get("waitingForRun") is True:
                            break
                        await asyncio.sleep(0.01)
                assert progress["filesDone"] == 0
                assert not hashing.is_set()
                async with asyncio.timeout(5):
                    while True:
                        event = await ws.receive_json()
                        if event.get("type") == "mounts_changed":
                            break
                assert event.get("progressOnly") is True
            assert await asyncio.to_thread(hashing.wait, 5)
            response = await client.get("/api/mounts")
            assert response.status == 200
            (row,) = (await response.json())["mounts"]
            assert row["state"] == "scanning"
            assert row["scanProgress"]["filesDone"] == 0
            assert row["scanProgress"]["filesTotal"] == 1
            assert row["scanProgress"]["bytesDone"] == 0
            assert row["scanProgress"]["bytesTotal"] == len(b"model bytes")
            assert row["scanProgress"]["elapsedSeconds"] >= 0
            assert not row["scanProgress"].get("waitingForRun", False)
            release.set()
            await scan
            async with asyncio.timeout(5):
                while True:
                    event = await ws.receive_json()
                    if event.get("type") == "mounts_changed" and not event.get("progressOnly"):
                        break
            (row,) = (await (await client.get("/api/mounts")).json())["mounts"]
            assert row["state"] == "ready"
            assert row["entryCount"] == 1
        finally:
            release.set()
            await ws.close()
            await client.close()

    run_scenario(scenario())


def test_mount_entries_emit_and_filter_semantic_model_kind(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    seed(
        root,
        {
            "a.safetensors": b"first",
            "b.safetensors": b"second",
            "notes.md": b"not model weights",
            "preview.png": b"a model preview",
        },
    )
    table = MountTable(tmp_path / "snap.json")
    mount_id = "comfy-model-checkpoints-1"
    table.add(
        MountDef(id=mount_id, path=root),
        source="derived",
        kind="model/checkpoint",
    )
    table.scan(mount_id)
    upscale = tmp_path / "upscale_models"
    seed(upscale, {"upscale.PTH": b"upscale weights"})
    table.add(MountDef("upscaler", upscale, kind="model/upscale"), kind="model/upscaler")
    table.scan("upscaler")
    table.write_snapshot()
    for kind in ("model/upscale", "model/upscaler"):
        assert table.roots_for_kind(kind) == (upscale,)
        worker = MountSnapshotResolver(tmp_path / "snap.json")
        assert worker.roots_for_kind(kind) == (upscale,)
        assert (
            worker.resolve_for_kind(digest_bytes(b"upscale weights"), kind)
            == upscale / "upscale.PTH"
        )
    seed(root, {"same.PTH": b"upscale weights", "nested/deep.safetensors": b"nested weights"})
    table.scan(mount_id)
    table.add(MountDef("nested", root / "nested", kind="model/diffusion"))
    table.scan("nested")
    for mount, kind in (("z-first", "model/vae"), ("a-second", "model/lora")):
        seed(tmp_path / mount, {"tie.safetensors": b"same sibling weights"})
        table.add(
            MountDef(mount, tmp_path / mount, kind=kind, priority=3 if mount == "z-first" else 4)
        )
        table.scan(mount)

    async def scenario() -> None:
        client = await make_client(MountService(table))
        response = await client.get(
            f"/api/mounts/{mount_id}/entries",
            params={"kind": "model/checkpoint", "limit": "1"},
        )
        assert response.status == 200
        body = await response.json()
        assert body["entries"][0]["kind"] == "model/checkpoint"
        assert "cursor" in body
        models = await client.get(
            f"/api/mounts/{mount_id}/entries", params={"kind": "model/checkpoint"}
        )
        assert [entry["name"] for entry in (await models.json())["entries"]] == [
            "a.safetensors",
            "b.safetensors",
        ]
        inventory = await client.get("/api/mounts/entries")
        entries = (await inventory.json())["entries"]
        for payload, expected_kind, paths in (
            (b"upscale weights", "model/upscaler", 2),
            (b"nested weights", "model/diffusion", 2),
            (b"same sibling weights", "model/vae", 2),
        ):
            found = [entry for entry in entries if entry["digest"] == digest_bytes(payload)]
            assert len(found) == paths
            assert {entry["kind"] for entry in found} == {expected_kind}
        # Filtering one source must not change its model's inventory classification.
        single = await client.get(f"/api/mounts/{mount_id}/entries", params={"q": "same.PTH"})
        assert (await single.json())["entries"][0]["kind"] == "model/upscaler"
        all_files = await client.get(f"/api/mounts/{mount_id}/entries")
        kinds = {entry["name"]: entry.get("kind") for entry in (await all_files.json())["entries"]}
        assert kinds["notes.md"] is None
        assert kinds["preview.png"] == "media/image"
        for kind in ("model/upscale", "model/upscaler"):
            response = await client.get("/api/mounts/upscaler/entries", params={"kind": kind})
            entries = (await response.json())["entries"]
            assert [(entry["name"], entry["kind"]) for entry in entries] == [
                ("upscale.PTH", "model/upscaler")
            ]

        mismatch = await client.get(
            f"/api/mounts/{mount_id}/entries",
            params={"kind": "model/lora", "cursor": body["cursor"]},
        )
        assert mismatch.status == 400
        assert await mismatch.json() == {"error": "cursor does not match this query"}

        empty = await client.get(
            f"/api/mounts/{mount_id}/entries",
            params={"kind": "model/lora"},
        )
        assert empty.status == 200
        assert (await empty.json())["entries"] == []

        invalid = await client.get(
            f"/api/mounts/{mount_id}/entries",
            params={"kind": "checkpoint"},
        )
        assert invalid.status == 400
        await client.close()

    run_scenario(scenario())


def _folder_paging_table(tmp_path: Path) -> MountTable:
    root = tmp_path / "granted"
    seed(
        root,
        {
            "alpha.txt": b"alpha",
            "root-dog.txt": b"root dog",
            "models/a-cat.safetensors": b"cat",
            "models/b-dog.safetensors": b"dog",
            "models/deep/c-dog.safetensors": b"deep dog",
            "models/deep/d-cat.safetensors": b"deep cat",
            "models/other/e-dog.safetensors": b"other dog",
            "notes/readme.txt": b"notes",
        },
    )
    table = MountTable(tmp_path / "snap.json")
    table.add(MountDef(id="mixed", path=root))
    table.scan("mixed")
    return table


@pytest.mark.parametrize(
    ("sort", "expected"),
    [
        ("newest", ["second/Zebra.png", "first/Zebra.png", "first/deep/apple.png"]),
        ("name", ["first/deep/apple.png", "first/Zebra.png", "second/Zebra.png"]),
        ("path", ["first/Zebra.png", "first/deep/apple.png", "second/Zebra.png"]),
    ],
)
def test_mount_entries_order_across_enabled_mounts(
    tmp_path: Path, sort: str, expected: list[str]
) -> None:
    import os

    table = MountTable(tmp_path / "snap.json", index_root=tmp_path / "indexes")
    files = {
        "first/Zebra.png": 1_700_000_100.25,
        "first/deep/apple.png": 1_700_000_100.25,
        "second/Zebra.png": 1_700_000_200.5,
        "second/notes.txt": 1_700_000_300.0,
        "disabled/hidden.png": 1_700_000_400.0,
    }
    for relative, modified in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
        os.utime(path, (modified, modified))
    for mount_id in ("first", "second", "disabled"):
        table.add(MountDef(mount_id, tmp_path / mount_id))
        table.scan(mount_id)
    service = MountService(table)
    service.projects.update(
        "default", ["first", "second"], available=service.mount_ids(), output=None
    )

    async def scenario() -> None:
        async with await make_client(service) as client:
            params = {"sort": sort, "kind": "media/image", "limit": "1"}
            rows = []
            cursor = None
            for _ in expected:
                response = await client.get(
                    "/api/mounts/entries",
                    params={**params, **({"cursor": cursor} if cursor else {})},
                )
                assert response.status == 200
                body = await response.json()
                assert body["total"] == 3
                rows.extend(body["entries"])
                cursor = body.get("cursor")
            assert cursor is None
            assert [row["virtualPath"] for row in rows] == [f"mounts/{p}" for p in expected]
            assert [row["modifiedAt"] for row in rows] == [files[p] for p in expected]

            response = await client.get("/api/mounts/entries", params={**params, "mount": "first"})
            body = await response.json()
            assert body["total"] == 2
            selected_rows = body["entries"]
            selected_cursor = body["cursor"]
            response = await client.get(
                "/api/mounts/entries",
                params={**params, "mount": "first", "cursor": selected_cursor},
            )
            body = await response.json()
            assert body["total"] == 2
            assert "cursor" not in body
            selected_rows.extend(body["entries"])
            assert [row["virtualPath"] for row in selected_rows] == [
                f"mounts/{p}" for p in expected if p.startswith("first/")
            ]
            for scope in ({}, {"mount": "second"}):
                response = await client.get(
                    "/api/mounts/entries",
                    params={**params, **scope, "cursor": selected_cursor},
                )
                assert response.status == 400
                assert await response.json() == {"error": "cursor does not match this query"}
            response = await client.get(
                "/api/mounts/entries",
                params={**params, "mount": ["second", "first", "first"], "limit": "10"},
            )
            body = await response.json()
            assert body["total"] == 3
            assert [row["virtualPath"] for row in body["entries"]] == [
                f"mounts/{p}" for p in expected
            ]
            for mount, status in (("disabled", 403), ("unknown", 404), ("", 400)):
                response = await client.get(
                    "/api/mounts/entries", params={"mount": ["first", mount]}
                )
                assert response.status == status
            response = await client.get("/api/mounts/first/entries", params={"mount": "second"})
            assert response.status == 400

            response = await client.get(
                "/api/mounts/first/entries",
                params={"sort": sort, "path": "deep", "q": "APPLE", "recursive": "false"},
            )
            body = await response.json()
            assert body["total"] == 1
            assert [row["name"] for row in body["entries"]] == ["apple.png"]
            response = await client.get(
                "/api/mounts/entries", params={**params, "recursive": "false"}
            )
            assert (await response.json())["total"] == 2
            response = await client.get("/api/mounts/disabled/entries", params=params)
            assert response.status == 403
            response = await client.get("/api/mounts/entries", params={"path": "deep"})
            assert response.status == 400
            response = await client.get("/api/mounts/entries", params={"sort": "invalid"})
            assert response.status == 400
            response = await client.get("/api/mounts/entries", params=params)
            cursor = (await response.json())["cursor"]
            service.projects.update(
                "default", ["first"], available=service.mount_ids(), output=None
            )
            response = await client.get("/api/mounts/entries", params={**params, "cursor": cursor})
            assert response.status == 400
            assert await response.json() == {"error": "cursor does not match this query"}
            response = await client.get(
                "/api/mounts/entries",
                params={**params, "mount": "first", "cursor": selected_cursor},
            )
            assert response.status == 400
            assert await response.json() == {"error": "cursor does not match this query"}

    run_scenario(scenario())


def test_mount_entries_recursive_subtree_pages_stay_scoped(tmp_path: Path) -> None:
    table = _folder_paging_table(tmp_path)

    async def scenario() -> None:
        client = await make_client(MountService(table))
        params = {"path": "models", "recursive": "true", "limit": "2"}
        resp = await client.get("/api/mounts/mixed/entries", params=params)
        first = await resp.json()
        assert [row["virtualPath"] for row in first["entries"]] == [
            "mounts/mixed/models/a-cat.safetensors",
            "mounts/mixed/models/b-dog.safetensors",
        ]
        resp = await client.get(
            "/api/mounts/mixed/entries",
            params={**params, "cursor": first["cursor"]},
        )
        second = await resp.json()
        assert [row["virtualPath"] for row in second["entries"]] == [
            "mounts/mixed/models/deep/c-dog.safetensors",
            "mounts/mixed/models/deep/d-cat.safetensors",
        ]
        resp = await client.get(
            "/api/mounts/mixed/entries",
            params={**params, "cursor": second["cursor"]},
        )
        third = await resp.json()
        assert [row["virtualPath"] for row in third["entries"]] == [
            "mounts/mixed/models/other/e-dog.safetensors"
        ]
        assert "cursor" not in third
        await client.close()

    run_scenario(scenario())


def test_mount_entries_immediate_children_include_first_page_folders(
    tmp_path: Path,
) -> None:
    table = _folder_paging_table(tmp_path)

    async def scenario() -> None:
        client = await make_client(MountService(table))
        list_resp = await client.get("/api/mounts/mixed/list", params={"path": "models"})
        listed = await list_resp.json()
        params = {"path": "models", "recursive": "false", "limit": "1"}
        resp = await client.get("/api/mounts/mixed/entries", params=params)
        first = await resp.json()
        assert first["folders"] == listed["folders"] == ["deep", "other"]
        assert first["folderCounts"] == {"deep": 2, "other": 1}
        assert [row["virtualPath"] for row in first["entries"]] == [
            "mounts/mixed/models/a-cat.safetensors"
        ]
        resp = await client.get(
            "/api/mounts/mixed/entries",
            params={**params, "cursor": first["cursor"]},
        )
        second = await resp.json()
        assert "folders" not in second
        assert "folderCounts" not in second
        assert [row["virtualPath"] for row in second["entries"]] == [
            "mounts/mixed/models/b-dog.safetensors"
        ]

        resp = await client.get("/api/mounts/mixed/entries", params={"recursive": "false"})
        root = await resp.json()
        assert root["folders"] == ["models", "notes"]
        assert root["folderCounts"] == {"models": 5, "notes": 1}
        assert [row["name"] for row in root["entries"]] == [
            "alpha.txt",
            "root-dog.txt",
        ]
        resp = await client.get(
            "/api/mounts/mixed/entries",
            params={"path": "models", "recursive": "false", "q": "cat"},
        )
        filtered = await resp.json()
        assert filtered["folderCounts"] == {"deep": 1, "other": 0}
        assert [row["name"] for row in filtered["entries"]] == ["a-cat.safetensors"]

        resp = await client.get("/api/mounts/mixed/entries", params={"recursive": "true"})
        assert "folders" not in await resp.json()
        resp = await client.get(
            "/api/mounts/mixed/entries",
            params={"recursive": "true", "limit": "1", "folders": "true"},
        )
        recursive = await resp.json()
        assert recursive["folders"] == ["models", "notes"]
        assert recursive["folderCounts"] == {"models": 5, "notes": 1}
        assert recursive["total"] == 8
        await client.close()

    run_scenario(scenario())


def test_mount_entries_search_names_matching_folders_at_any_depth(tmp_path: Path) -> None:
    table = _folder_paging_table(tmp_path)

    async def scenario() -> None:
        client = await make_client(MountService(table))
        resp = await client.get("/api/mounts/mixed/entries", params={"q": "e", "folders": "true"})
        body = await resp.json()
        # "deep" and "other" match by their own names; "models" and "notes" too.
        assert body["folders"] == ["models", "models/deep", "models/other", "notes"]
        assert body["folderCounts"]["models/deep"] == 2
        resp = await client.get(
            "/api/mounts/mixed/entries",
            params={"q": "deep", "recursive": "false", "folders": "true"},
        )
        assert (await resp.json())["folders"] == []
        resp = await client.get("/api/mounts/entries", params={"q": "other", "folders": "true"})
        across = await resp.json()
        assert across["folders"] == ["mixed/models/other"]
        assert across["folderCounts"] == {"mixed/models/other": 1}
        resp = await client.get("/api/mounts/entries", params={"folders": "true"})
        assert "folders" not in await resp.json()
        await client.close()

    run_scenario(scenario())


def test_image_folder_count_includes_image_written_after_empty_listing(tmp_path: Path) -> None:
    import io

    from PIL import Image

    root = tmp_path / "images"
    root.mkdir()
    table = MountTable(tmp_path / "mounts.json")
    table.add(MountDef("images", root, mode="readwrite"))
    table.scan("images")

    async def scenario() -> None:
        client = await make_client(MountService(table))
        try:
            params = {"kind": "media/image", "recursive": "false", "limit": "1"}
            empty = await (await client.get("/api/mounts/images/entries", params=params)).json()
            assert empty["total"] == 0
            mounts = await (await client.get("/api/mounts")).json()
            assert mounts["mounts"][0]["entryCount"] == 0
            assert mounts["mounts"][0]["kinds"] == []
            encoded = io.BytesIO()
            Image.new("RGBA", (3, 2), (19, 37, 89, 127)).save(encoded, "PNG")
            encoded.seek(0)
            AssetWriter(table).save_named_stream(
                {"mount": "images", "prefix": "alpha.png"},
                encoded,
                media_type="image/png",
                limit=len(encoded.getbuffer()),
            )
            mounts = await (await client.get("/api/mounts")).json()
            assert mounts["mounts"][0]["entryCount"] == 1
            assert mounts["mounts"][0]["kinds"] == ["media/image"]
            listed = await (await client.get("/api/mounts/images/entries", params=params)).json()
            assert listed["total"] == 1
            assert [entry["name"] for entry in listed["entries"]] == ["alpha.png"]
        finally:
            await client.close()

    run_scenario(scenario())


def test_generic_mount_entries_read_kinds_from_files_and_folders(tmp_path: Path) -> None:
    root = tmp_path / "library"
    seed(
        root,
        {
            "photo.png": b"png",
            "voice.wav": b"wav",
            "chair.glb": b"glb",
            "points.ply": b"ply",
            "notes.txt": b"one\ntwo\n",
            "saved.latent": b"latent",
            "checkpoints/sdxl/base.safetensors": b"checkpoint",
            "loras/style.safetensors": b"lora",
            "unet/flux.gguf": b"diffusion",
            "loose.ckpt": b"unknown",
            "upscale_models/x4.pth": b"upscaler",
            "decoder.safetensors": b"vae",
            "archive.zip": b"zip",
        },
    )
    seed(tmp_path / "vae", {"decoder.safetensors": b"vae"})
    table = MountTable(tmp_path / "snap.json")
    table.add(MountDef(id="library", path=root))
    table.add(MountDef(id="vae", path=tmp_path / "vae", kind="model/vae"))
    table.scan("library")
    table.scan("vae")

    async def scenario() -> None:
        client = await make_client(MountService(table))
        body = await (await client.get("/api/mounts/library/entries")).json()
        kinds = {row["name"]: row.get("kind") for row in body["entries"]}
        assert kinds == {
            "photo.png": "media/image",
            "voice.wav": "media/audio",
            "chair.glb": "media/model3d",
            "points.ply": "media/model3d",
            "notes.txt": "document/text",
            "saved.latent": "data/latent",
            "base.safetensors": "model/checkpoint",
            "style.safetensors": "model/lora",
            "flux.gguf": "model/diffusion",
            "loose.ckpt": "model/other",
            "x4.pth": "model/upscaler",
            # A plain copy of a file in a typed model folder reads that folder's kind.
            "decoder.safetensors": "model/vae",
            "archive.zip": None,
        }
        models = await (
            await client.get(
                "/api/mounts/library/entries", params={"kind": "model/lora", "folders": "true"}
            )
        ).json()
        assert [row["name"] for row in models["entries"]] == ["style.safetensors"]
        assert models["folderCounts"] == {
            "checkpoints": 0,
            "loras": 1,
            "unet": 0,
            "upscale_models": 0,
        }
        listed = await (await client.get("/api/mounts")).json()
        row = next(row for row in listed["mounts"] if row["id"] == "library")
        assert row["kinds"] == [
            "data/latent",
            "document/text",
            "media/audio",
            "media/image",
            "media/model3d",
            "model/checkpoint",
            "model/diffusion",
            "model/lora",
            "model/other",
            "model/upscaler",
            "model/vae",
        ]
        await client.close()

    run_scenario(scenario())


def test_mount_entries_query_composes_with_folder_scope(tmp_path: Path) -> None:
    table = _folder_paging_table(tmp_path)

    async def scenario() -> None:
        client = await make_client(MountService(table))
        resp = await client.get(
            "/api/mounts/mixed/entries",
            params={"path": "models/deep", "q": "dog"},
        )
        body = await resp.json()
        assert [row["virtualPath"] for row in body["entries"]] == [
            "mounts/mixed/models/deep/c-dog.safetensors"
        ]
        await client.close()

    run_scenario(scenario())


def test_mount_entries_cursor_binds_every_filter(tmp_path: Path) -> None:
    table = _folder_paging_table(tmp_path)

    async def scenario() -> None:
        client = await make_client(MountService(table))
        base = {
            "path": "models",
            "recursive": "true",
            "q": "safe",
            "limit": "1",
        }
        resp = await client.get("/api/mounts/mixed/entries", params=base)
        cursor = (await resp.json())["cursor"]
        mismatches = (
            {**base, "path": "models/deep", "cursor": cursor},
            {**base, "recursive": "false", "cursor": cursor},
            {**base, "q": "dog", "cursor": cursor},
            {**base, "sort": "newest", "cursor": cursor},
            {**base, "sort": "name", "cursor": cursor},
        )
        for params in mismatches:
            resp = await client.get("/api/mounts/mixed/entries", params=params)
            assert resp.status == 400
            assert await resp.json() == {"error": "cursor does not match this query"}
        resp = await client.get(
            "/api/mounts/mixed/entries", params={**base, "cursor": "not-a-cursor"}
        )
        assert resp.status == 400
        assert await resp.json() == {"error": "malformed cursor"}
        await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("machine_access", [False, True])
def test_mount_grant_and_revoke_at_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine_access: bool
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    config = tmp_path / "mounts.toml"
    snapshot = tmp_path / "snap.json"
    granted = tmp_path / "granted"
    seed(granted, {"nested/render.png": b"pixels"})
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    table = MountTable(snapshot)
    table.add(MountDef(id="comfy-input", path=tmp_path), source="derived")
    service = MountService(table, config, allow_changes=not machine_access)

    async def scenario() -> None:
        if machine_access:
            app = create_app(
                make_engine,
                SCHEMAS,
                machine_access=MachineAccessPolicy(),
                authenticator=StaticBearerAuthenticator(
                    {
                        "editor": Principal(
                            "editor",
                            {"local": frozenset({"assets:read", "assets:write", "jobs:read"})},
                        )
                    }
                ),
            )
            add_mount_routes(app, service)
            client = TestClient(TestServer(app), headers={"Authorization": "Bearer editor"})
            await client.start_server()
        else:
            client = await make_client(service)
        ws = await client.ws_connect("/api/events?clientId=c1")

        listing = await (await client.get("/api/mounts")).json()
        assert listing["mountChangesAllowed"] is True

        resp = await client.post(
            "/api/mounts",
            json={
                "id": "renders",
                "path": str(granted),
                "mode": "readwrite",
                "priority": -4,
                "kind": "directory/input",
            },
        )
        assert resp.status == 201
        created = await resp.json()
        assert (created["id"], created["source"]) == ("renders", "config")
        assert created["priority"] == -4
        assert created["kind"] == "directory/input"

        # The grant is durable immediately (mounts.toml), scanned behind
        # the response, and announced on the event stream.
        assert load_mounts(config) == (
            MountDef(
                id="renders", path=granted, mode="readwrite", priority=-4, kind="directory/input"
            ),
        )
        await wait_for_state(client, "renders", "ready")
        async with asyncio.timeout(5):
            while True:
                event = cast("dict[str, object]", await ws.receive_json())
                if event.get("type") == "mounts_changed":
                    break
        # The worker-facing snapshot now names the granted mount.
        snap = json.loads(snapshot.read_text("utf-8"))
        assert [m["id"] for m in snap["mounts"]] == ["renders"]
        assert [m["priority"] for m in snap["mounts"]] == [-4]
        options = await (await client.get("/api/assets/selections?kind=directory/input")).json()
        assert options["options"] == [{"name": "nested", "shape": "directory"}]

        # Refusals: duplicate id, malformed id/mode, missing directory.
        resp = await client.post("/api/mounts", json={"id": "renders", "path": str(granted)})
        assert resp.status == 409
        resp = await client.post("/api/mounts", json={"id": "Bad Id", "path": str(granted)})
        assert resp.status == 400
        resp = await client.post(
            "/api/mounts", json={"id": "x", "path": str(granted), "mode": "rw"}
        )
        assert resp.status == 400
        resp = await client.post("/api/mounts", json={"id": "x", "path": str(tmp_path / "absent")})
        assert resp.status == 400
        for mount_id, priority in (("bool-priority", True), ("str-priority", "1")):
            resp = await client.post(
                "/api/mounts",
                json={"id": mount_id, "path": str(granted), "priority": priority},
            )
            assert resp.status == 400
            assert "priority must be an integer" in (await resp.json())["error"]
        for kind in (True, 42, "model/*", "../input"):
            resp = await client.post(
                "/api/mounts", json={"id": "invalid-kind", "path": str(granted), "kind": kind}
            )
            assert resp.status == 400

        # Derived mounts are not deletable here; config mounts are.
        resp = await client.delete("/api/mounts/comfy-input")
        assert resp.status == 409
        resp = await client.delete("/api/mounts/renders")
        assert resp.status == 200
        assert load_mounts(config) == ()
        options = await (await client.get("/api/assets/selections?kind=directory/input")).json()
        assert options["options"] == []
        resp = await client.delete("/api/mounts/renders")
        assert resp.status == 404
        await ws.close()
        await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("restart", [False, True])
def test_helper_mount_routes_publish_grants_and_membership_atomically(
    tmp_path: Path, restart: bool
) -> None:
    from dinkster_library import LibraryClient

    class RacingClient(LibraryClient):
        race = False

        def call(self, operation: str, **arguments: object) -> dict[str, object]:
            if operation == "folders.patch" and self.race:
                self.race = False
                state = cast("dict[str, object]", peer.call("folders.projects.get")["folders"])
                peer.call(
                    "folders.projects.patch", revision=state["revision"], patch={"future": "peer"}
                )
            return super().call(operation, **arguments)

    root = tmp_path / "library"
    granted = tmp_path / "renders"
    seed(granted, {"image.png": b"pixels"})
    snapshot = tmp_path / "worker.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes")
    table.add(MountDef("input", tmp_path / "input"), source="derived")
    with RacingClient(root) as helper, LibraryClient(root) as peer:
        service = MountService(
            table, library=helper, allow_changes=True, restart_for_changes=restart
        )
        baseline = snapshot.read_bytes()

        async def scenario() -> None:
            client = await make_client(service)
            try:
                response = await client.post(
                    "/api/mounts", json={"id": "renders", "path": str(granted), "mode": "readwrite"}
                )
                assert response.status == 201
                state = peer.call("folders.get")
                grants = cast("dict[str, object]", state["grants"])
                projects = cast("dict[str, object]", state["projects"])
                values = cast("dict[str, object]", grants["values"])
                assert cast("dict[str, object]", values["mounts"])["renders"] == {
                    "path": str(granted),
                    "mode": "readwrite",
                    "priority": 0,
                    "kind": "",
                }
                assert cast("dict[str, object]", projects["values"])["projects"] == {
                    "default": ["renders"]
                }
                assert service.projects.ordered("other", service.mount_ids(settings=True)) == (
                    "input",
                )
                if restart:
                    assert table.get("renders") is None
                    assert snapshot.read_bytes() == baseline
                else:
                    await wait_for_state(client, "renders", "ready")
                    assert table.get("renders") is not None
                response = await client.put("/api/mounts/output", json={"id": "renders"})
                assert response.status == 200
                assert service.settings_table.output_mount == "renders"
                current = await (await client.get("/api/mounts")).json()
                assert current["outputMount"] == "renders"
                assert current["restartRequired"] is restart
                response = await client.put(
                    "/api/mounts/projects/default",
                    json={"mounts": ["input", "renders"], "outputMount": "renders"},
                )
                assert response.status == 200
                protected = peer.call("folders.get")
                response = await client.delete("/api/mounts/renders")
                assert response.status == 409
                assert peer.call("folders.get") == protected
                snapshot_before = snapshot.read_bytes()
                grants_before = peer.call("folders.grants.get")
                helper.race = True
                response = await client.post(
                    "/api/mounts", json={"id": "stale", "path": str(granted), "shared": True}
                )
                # Use a distinct path so the refusal exercises the late project CAS.
                assert response.status == 400
                other = tmp_path / "other"
                other.mkdir()
                helper.race = True
                response = await client.post(
                    "/api/mounts", json={"id": "stale", "path": str(other), "shared": True}
                )
                assert response.status == 409
                assert peer.call("folders.grants.get") == grants_before
                assert table.get("stale") is None
                assert service.settings_table.get("stale") is None
                assert snapshot.read_bytes() == snapshot_before
                current = await (await client.get("/api/mounts")).json()
                assert [row["id"] for row in current["mounts"]] == ["input", "renders"]
                projects = cast("dict[str, object]", peer.call("folders.projects.get")["folders"])
                assert cast("dict[str, object]", projects["values"])["future"] == "peer"
                response = await client.post(
                    "/api/mounts", json={"id": "stale", "path": str(other), "shared": True}
                )
                assert response.status == 201
                state = peer.call("folders.get")
                peer.call(
                    "folders.patch",
                    grants={
                        "revision": cast("dict[str, object]", state["grants"])["revision"],
                        "remove": [["mounts", "stale"]],
                    },
                    projects={"revision": cast("dict[str, object]", state["projects"])["revision"]},
                )
                current = await (await client.get("/api/mounts")).json()
                assert "stale" not in [row["id"] for row in current["mounts"]]
                assert service.settings_table.get("stale") is None
                if not restart:
                    assert table.get("stale") is None
                helper.close()
                response = await client.get("/api/mounts")
                assert response.status == 503
                assert "error" in await response.json()
            finally:
                await service.close()
                await client.close()

        run_scenario(scenario())
    assert not (root / "mounts.toml").exists()
    assert not (root / "project-folders.json").exists()


def test_helper_project_edit_after_shared_model_location_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import LibraryClient

    from dinkster.model_settings import ModelLocation, ModelSettings

    home = tmp_path / "account"
    home.mkdir()
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    output = tmp_path / "output"
    output.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    table = MountTable()
    table.add(MountDef("output", output, "readwrite"), source="derived")
    with LibraryClient(tmp_path / "library") as helper:
        helper.call(
            "folders.models.patch",
            revision=0,
            patch={"locations": {}, "order": [], "downloadLocation": None},
        )
        service = MountService(table, library=helper, shared_models=True, allow_changes=True)
        service.refresh_models()

        async def scenario() -> None:
            client = await make_client(service)
            try:
                ModelSettings(
                    (ModelLocation("shared", models, "read", kind="model/lora"),),
                    None,
                    library=helper,
                ).save(ModelSettings.load(helper).revision)
                response = await client.put(
                    "/api/mounts/projects/default",
                    json={"mounts": ["shared-lora", "output"], "outputMount": "output"},
                )
                assert response.status == 200, await response.text()
                body = await response.json()
                assert [row["id"] for row in body["mounts"]] == ["shared-lora", "output"]
                assert body["outputMount"] == "output"
                record = cast("dict[str, object]", helper.call("folders.projects.get")["folders"])
                values = cast("dict[str, object]", record["values"])
                assert cast("dict[str, object]", values["projects"])["default"] == [
                    "shared-lora",
                    "output",
                ]
                assert ModelSettings.load(helper).locations[0].path == models
            finally:
                await service.close()
                await client.close()

        run_scenario(scenario())


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_mount_access_updates_refuse_stale_and_selected_then_persist(
    tmp_path: Path, restart: bool, shared: bool
) -> None:
    config = tmp_path / "mounts.toml"
    mounts = tuple(MountDef(name, tmp_path / name, "readwrite") for name in ("first", "second"))
    config.write_text(dump_mounts(mounts, output_mount="first"))
    table = MountTable(output_mount="first", index_root=tmp_path / "indexes")
    for mount in mounts:
        mount.path.mkdir()
        table.add(mount)
        table.scan(mount.id)
    helper = LibraryClient(tmp_path / "library") if shared else None
    if helper is not None:
        MountConfiguration.load(helper).save(mounts, output_mount="first")
    service = MountService(
        table, config, allow_changes=True, restart_for_changes=restart, library=helper
    )

    async def scenario() -> None:
        client = await make_client(service)
        try:
            state = await (await client.get("/api/mounts")).json()
            revision = state["revision"]
            refused = await client.put(
                "/api/mounts/first/access", json={"mode": "read", "revision": revision}
            )
            assert refused.status == 409
            assert "replacement" in (await refused.json())["error"]
            response = await client.put(
                "/api/mounts/second/access", json={"mode": "read", "revision": revision}
            )
            assert response.status == 200, await response.text()
            changed = await response.json()
            assert {row["id"]: row["mode"] for row in changed["mounts"]} == {
                "first": "readwrite",
                "second": "read",
            }
            assert changed["revision"] != revision
            stale = await client.put(
                "/api/mounts/second/access", json={"mode": "readwrite", "revision": revision}
            )
            assert stale.status == 409
            persisted = (
                MountConfiguration.load(helper).mounts
                if helper is not None
                else load_mounts(config)
            )
            assert {mount.id: mount.mode for mount in persisted}["second"] == "read"
            restored_table = MountTable(output_mount="first")
            for mount in persisted:
                restored_table.add(mount)
            restored = MountService(restored_table, config, library=helper)
            restored_state = restored.project_response("default")
            restored_rows = cast(list[dict[str, object]], restored_state["mounts"])
            assert {row["id"]: row["mode"] for row in restored_rows} == {
                "first": "readwrite",
                "second": "read",
            }
            response = await client.put(
                "/api/mounts/second/access",
                json={"mode": "readwrite", "revision": changed["revision"]},
            )
            assert response.status == 200
            persisted = (
                MountConfiguration.load(helper).mounts
                if helper is not None
                else load_mounts(config)
            )
            assert {mount.id: mount.mode for mount in persisted} == {
                "first": "readwrite",
                "second": "readwrite",
            }
            revision = (await response.json())["revision"]
            peer_mounts = tuple(
                replace(mount, priority=37) if mount.id == "first" else mount for mount in persisted
            )
            if helper is not None:
                MountConfiguration.load(helper).save(peer_mounts, output_mount="first")
            else:
                config.write_text(dump_mounts(peer_mounts, output_mount="first"))
            refused = await client.put(
                "/api/mounts/second/access", json={"mode": "read", "revision": revision}
            )
            assert refused.status == 409
            persisted = (
                MountConfiguration.load(helper).mounts
                if helper is not None
                else load_mounts(config)
            )
            assert {mount.id: (mount.mode, mount.priority) for mount in persisted} == {
                "first": ("readwrite", 37),
                "second": ("readwrite", 0),
            }
            if helper is None:
                config.unlink()
                refused = await client.put(
                    "/api/mounts/second/access", json={"mode": "read", "revision": revision}
                )
                assert refused.status == 409
                assert not config.exists()
        finally:
            await service.close()
            await client.close()
            if helper is not None:
                helper.close()

    run_scenario(scenario())


@pytest.mark.parametrize("sandbox", (False, True))
def test_access_change_during_scan_keeps_catalog_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox: bool
) -> None:
    import dinkster_assets.library as library_module

    root = tmp_path / "input"
    seed(root, {"source.txt": b"retained contents"})
    service = MountService(
        MountTable(index_root=tmp_path / "indexes"),
        tmp_path / "mounts.toml",
        allow_changes=True,
        restart_for_changes=sandbox,
    )
    entered, release = Event(), Event()

    def held_digest(path: Path):
        entered.set()
        assert release.wait(10)
        return real_digest_file_with_record(path)

    monkeypatch.setattr(library_module, "digest_file_with_record", held_digest)

    async def scenario() -> None:
        client = await make_client(service)
        ws = await client.ws_connect("/api/events?clientId=scan-access")
        try:
            added = await client.post(
                "/api/mounts", json={"id": "input", "path": str(root), "mode": "readwrite"}
            )
            assert added.status == 201
            if sandbox:
                for mount_id in service.apply_pending_grants():
                    service.scan_soon(client.app, mount_id)
            assert await asyncio.to_thread(entered.wait, 10)
            state = await (await client.get("/api/mounts")).json()
            changed = await client.put(
                "/api/mounts/input/access", json={"mode": "read", "revision": state["revision"]}
            )
            assert changed.status == 200
            if sandbox:
                active = service.table.get("input")
                assert active is not None and active.mode == "readwrite"
                for mount_id in service.apply_pending_grants():
                    service.scan_soon(client.app, mount_id)
            release.set()
            async with asyncio.timeout(10):
                while True:
                    state = await (await client.get("/api/mounts")).json()
                    if state["mounts"][0]["state"] == "ready":
                        break
                    await ws.receive_json()
            assert state["mounts"][0]["mode"] == "read"
            assert service.table.ref("mounts/input/source.txt").read_bytes() == b"retained contents"
            with pytest.raises(AssetError, match="read-only"):
                service.table.writable_root("input")
        finally:
            release.set()
            await ws.close()
            await service.close()
            await client.close()

    run_scenario(scenario())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX directory permission fixture")
def test_unwritable_mount_refuses_add_and_keeps_existing_files_readable(tmp_path: Path) -> None:
    if sys.platform != "win32" and os.geteuid() == 0:
        pytest.skip("run as an unprivileged user to exercise actual write refusal")
    root = tmp_path / "readonly"
    root.mkdir()
    (root / "kept.txt").write_bytes(b"readable content")
    root.chmod(0o555)
    snapshot = tmp_path / "snapshot.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes", output_mount="existing")
    table.add(MountDef("existing", root, "readwrite"))
    table.scan("existing")
    service = MountService(table, tmp_path / "mounts.toml", allow_changes=True)

    async def scenario() -> None:
        client = await make_client(service)
        try:
            with pytest.raises(PermissionError):
                (root / "not-created.txt").write_bytes(b"denied")
            refused = await client.post(
                "/api/mounts", json={"id": "new", "path": str(root), "mode": "readwrite"}
            )
            assert refused.status == 400
            assert "Cannot save here" in (await refused.json())["error"]
            state = await (await client.get("/api/mounts")).json()
            assert [row["id"] for row in state["mounts"]] == ["existing"]
            assert state["mounts"][0]["state"] == "ready"
            assert "Permission denied" in state["mounts"][0]["saveError"]
            assert state["outputMount"] is None
            assert table.ref("mounts/existing/kept.txt").read_bytes() == b"readable content"
            for authority in (table, MountSnapshotWriter(snapshot)):
                with pytest.raises(AssetError, match="Cannot save here"):
                    authority.writable_root("existing")
            refused = await client.put("/api/mounts/output", json={"id": "existing"})
            assert refused.status == 400
            root.chmod(0o755)
            table.scan("existing")
            recovered = await (await client.get("/api/mounts")).json()
            assert "saveError" not in recovered["mounts"][0]
            assert recovered["outputMount"] == "existing"
            assert MountSnapshotWriter(snapshot).writable_root("existing") == root
        finally:
            root.chmod(0o755)
            await service.close()
            await client.close()

    run_scenario(scenario())


def test_output_mount_selection_is_persisted_and_published(tmp_path: Path) -> None:
    config = tmp_path / "mounts.toml"
    snapshot = tmp_path / "snapshot.json"
    output = tmp_path / "output"
    renders = tmp_path / "renders"
    output.mkdir()
    renders.mkdir()
    table = MountTable(snapshot, output_mount="output")
    table.add(MountDef("output", output, "readwrite"), source="config")
    table.add(MountDef("renders", renders, "readwrite"), source="config")
    table.scan("output")
    table.scan("renders")
    service = MountService(table, config, allow_changes=True)
    service.persist()

    async def scenario() -> None:
        client = await make_client(service)
        response = await client.put("/api/mounts/output", json={"id": "renders"})
        assert response.status == 200
        assert await response.json() == {
            "outputMount": "renders",
            "restartRequired": False,
            "pendingRemovals": [],
        }
        listing = await (await client.get("/api/mounts")).json()
        assert listing["outputMount"] == "renders"
        await client.close()

    run_scenario(scenario())
    assert load_output_mount(config) == "renders"
    assert json.loads(snapshot.read_text("utf-8"))["outputMount"] == "renders"


def test_mount_service_keeps_configured_resolution_scopes_in_sync(tmp_path: Path) -> None:
    root = tmp_path / "models"
    seed(root, {"old.bin": b"old"})
    table = MountTable()
    table.add(MountDef(id="models", path=root, priority=3), source="config")
    table.scan("models")
    store = ResolutionStore(tmp_path / "resolution.sqlite")
    stale = MountMaterialization(
        "scope-a",
        "stale",
        0,
        "",
        AssetRef(
            digest_bytes(b"stale"),
            "stale.bin",
            5,
            virtual_path="mounts/stale/stale.bin",
        ),
    )
    store.replace_mount_snapshot(("scope-a",), (stale,))
    service = MountService(table, allow_changes=True)
    service.attach_resolution_store(store, ("scope-a", "scope-b"))
    assert [row.mount_id for row in store.snapshot("scope-a").mounts] == ["models"]
    assert store.snapshot("scope-b").mounts[0].ref.digest == digest_bytes(b"old")

    async def scenario() -> None:
        client = await make_client(service)
        try:
            (root / "old.bin").unlink()
            seed(root, {"new.bin": b"new"})
            await service.scan(cast(TestServer, client.server).app, "models")
            assert [row.ref.name for row in store.snapshot("scope-a").mounts] == ["new.bin"]

            for path in root.iterdir():
                path.unlink()
            root.rmdir()
            await service.scan(cast(TestServer, client.server).app, "models")
            assert store.snapshot("scope-a").mounts == ()
            assert store.snapshot("scope-b").mounts == ()

            response = await client.delete("/api/mounts/models")
            assert response.status == 200
            assert store.snapshot("scope-a").mounts == ()
        finally:
            await client.close()

    run_scenario(scenario())
    store.close()


def test_mount_revoke_persists_even_when_catalog_refresh_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "mounts.toml"
    table = MountTable()
    table.add(MountDef(id="models", path=tmp_path / "models"), source="config")
    service = MountService(table, config, allow_changes=True)
    service.persist()
    store = ResolutionStore(tmp_path / "resolution.sqlite")
    service.attach_resolution_store(store, ("scope-a",))

    def fail_refresh(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(store, "replace_mount_snapshot", fail_refresh)

    async def scenario() -> None:
        client = await make_client(service)
        try:
            response = await client.delete("/api/mounts/models")
            assert response.status == 500
            assert load_mounts(config) == ()
            assert table.get("models") is None
        finally:
            await client.close()

    run_scenario(scenario())
    store.close()


@pytest.mark.network("pypi.org", "files.pythonhosted.org")
def test_project_folder_preferences_remain_readable_by_0_0_14(tmp_path: Path) -> None:
    import importlib.util
    import subprocess

    from dinkster_assets import MountsError

    from dinkster.project_folders import HiddenModelPreference, ProjectFolders

    legacy = tmp_path / "legacy"
    subprocess.run(
        ["uv", "pip", "install", "--target", str(legacy), "--no-deps", "dinkster==0.0.14"],
        check=True,
        capture_output=True,
        timeout=120,
    )
    spec = importlib.util.spec_from_file_location(
        "legacy_project_folders", legacy / "dinkster/project_folders.py"
    )
    assert spec is not None and spec.loader is not None
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    path = tmp_path / "project-folders.json"
    folders = ProjectFolders(path)
    folders.initialize(("shared", "other"))
    folders.update("first", ["other", "shared"], available=("shared", "other"), output="other")
    folders.update("second", ["shared"], available=("shared", "other"), output="shared")

    def assert_preferences() -> None:
        restored = reader.ProjectFolders(path)
        assert restored.ordered("first", ("shared", "other")) == ("other", "shared")
        assert restored.output("first", None) == "other"
        assert restored.ordered("second", ("shared", "other")) == ("shared",)
        assert restored.output("second", None) == "shared"

    assert_preferences()
    for hidden in ({}, {"first": [], "second": []}):
        saved = json.loads(path.read_text())
        saved["hiddenModels"] = hidden
        path.write_text(json.dumps(saved))
        folders = ProjectFolders(path)
        assert_preferences()
    preference = HiddenModelPreference(
        "selected.safetensors", "model/checkpoint", ("blake3:" + "a" * 64,)
    )
    folders.set_model_hidden("first", preference, True)
    folders = ProjectFolders(path)
    assert folders.hidden_models("first") == preference.identities
    assert folders.hidden_models("second") == ()
    with pytest.raises(MountsError, match="invalid project folders document"):
        reader.ProjectFolders(path)
    folders.set_model_hidden("first", preference, False)
    assert_preferences()


def test_project_folders_persist_order_membership_and_derived_exclusions(tmp_path: Path) -> None:
    config = tmp_path / "mounts.toml"
    table = MountTable()
    table.add(MountDef("derived", tmp_path / "derived"), source="derived")
    service = MountService(table, config, allow_changes=True)
    for name in ("first", "second", "common"):
        seed(tmp_path / name, {"same.bin": name.encode()})

    async def scenario() -> None:
        client = await make_client(service)
        try:
            for name in ("first", "second", "common"):
                response = await client.post(
                    "/api/mounts",
                    json={
                        "id": name,
                        "path": str(tmp_path / name),
                        "project": "project-a",
                        "shared": name == "common",
                        "mode": "readwrite",
                        "kind": "model/vae",
                    },
                )
                assert response.status == 201
                await wait_for_state(client, name, "ready", project="project-a")
            response = await client.get("/api/mounts?project=project-b")
            assert [row["id"] for row in (await response.json())["mounts"]] == ["derived", "common"]
            for project, order in (
                ("project-a", ["second", "first", "common"]),
                ("project-b", ["common", "first"]),
            ):
                response = await client.put(
                    f"/api/mounts/projects/{project}",
                    json={
                        "mounts": order,
                        "outputMount": "common",
                    },
                )
                assert response.status == 200
                assert [row["id"] for row in (await response.json())["mounts"]] == order
            assert (await client.delete("/api/mounts/common")).status == 409
            assert table.get("derived") is not None
            assert all(mount.id != "derived" for mount in load_mounts(config))
            saved = config.with_name("project-folders.json").read_bytes()
            for mounts in ([], ["first"], ["common", "first"]):
                response = await client.put(
                    "/api/mounts/projects/project-b",
                    json={"mounts": mounts, "outputMount": None},
                )
                assert response.status == 409
                assert config.with_name("project-folders.json").read_bytes() == saved
                current = await (await client.get("/api/mounts?project=project-b")).json()
                assert current["outputMount"] == "common"
                assert current["activeOutputMount"] == "common"
                assert [row["id"] for row in current["mounts"]] == ["common", "first"]
            response = await client.put(
                "/api/mounts/projects/project-b",
                json={"mounts": ["first"], "outputMount": "first"},
            )
            assert response.status == 200
            assert (await response.json())["outputMount"] == "first"
            response = await client.put(
                "/api/mounts/projects/without-output",
                json={"mounts": [], "outputMount": None},
            )
            assert response.status == 200
            assert (await response.json())["outputMount"] is None
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())
    restarted_table = MountTable()
    for mount in load_mounts(config):
        restarted_table.add(mount)
    restarted_table.add(MountDef("derived", tmp_path / "derived"), source="derived")
    restarted = MountService(restarted_table, config, allow_changes=True)
    project_a = cast(list[dict[str, object]], restarted.project_response("project-a")["mounts"])
    assert [row["id"] for row in project_a] == [
        "second",
        "first",
        "common",
    ]
    project_b = restarted.project_response("project-b")
    assert [row["id"] for row in cast(list[dict[str, object]], project_b["mounts"])] == ["first"]
    assert project_b["outputMount"] == "first"
    assert restarted.project_response("project-a")["outputMount"] == "common"
    assert restarted.project_response("without-output")["mounts"] == []
    assert restarted.project_response("without-output")["outputMount"] is None
    new_project = cast(list[dict[str, object]], restarted.project_response("new-project")["mounts"])
    assert [row["id"] for row in new_project] == [
        "derived",
        "common",
    ]
    assert [mount.priority for mount in load_mounts(config)] == [0, 0, 0]
    for name in ("first", "second", "common"):
        assert (tmp_path / name / "same.bin").read_bytes() == name.encode()


def test_project_name_order_never_substitutes_for_digest_identity(tmp_path: Path) -> None:
    from dinkster_assets import resolve_asset_selection
    from dinkster_values.asset_folders import use_asset_folders

    snapshot = tmp_path / "snapshot.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes")
    for name, data in (("first", b"first model"), ("second", b"different model")):
        seed(tmp_path / name, {"same.safetensors": data})
        table.add(
            MountDef(
                name, tmp_path / name, kind="model/vae", priority=-8 if name == "second" else 2
            )
        )
        table.scan(name)
    service = MountService(table, tmp_path / "mounts.toml", allow_changes=True)
    assert service.project_context("new-project").mounts == ("second", "first")
    first = table.ref("mounts/first/same.safetensors")
    resolver = MountSnapshotResolver(snapshot)
    for order, expected in (
        (("second", "first"), b"different model"),
        (("first", "second"), b"first model"),
    ):
        with use_asset_folders(AssetFolderContext(order)):
            ref = table.bind_name("same.safetensors", "model/vae")
            assert isinstance(ref, AssetRef)
            assert ref.digest == digest_bytes(expected)
            assert table.resolve(first.digest) == tmp_path / "first" / "same.safetensors"
            assert resolver.resolve(first.digest) == tmp_path / "first" / "same.safetensors"
    with use_asset_folders(AssetFolderContext(())):
        assert table.bind_name("same.safetensors", "model/vae") is None
        assert resolver.resolve(first.digest) == tmp_path / "first" / "same.safetensors"
        assert (
            resolve_asset_selection(
                "model/vae", first, env={"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
            )
            is first
        )
    assert not (tmp_path / "vault").exists()
    assert not (tmp_path / "produced-assets").exists()


def test_project_asset_routes_require_live_library_projects(
    tmp_path: Path, shared_model_folders: dict[str, Path]
) -> None:
    from dinkster_server.projects import add_project_routes

    from dinkster.guess_api import add_guess_routes
    from dinkster.workflow_requirements_api import add_workflow_requirement_routes

    root = tmp_path / "input"
    seed(root, {"source.txt": b"source"})
    table = MountTable(index_root=tmp_path / "indexes")
    table.add(MountDef("input", root))
    table.scan("input")
    service = MountService(table, tmp_path / "mounts.toml", allow_changes=True, shared_models=True)
    document = {
        "format": "dinkster-workflow",
        "formatVersion": 1,
        "graphs": {"root": {"nodes": {}}},
    }

    async def scenario() -> None:
        library = ServerLibrary(
            AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library.sqlite")
        )
        app = create_app(make_engine, SCHEMAS, library=library)
        add_project_routes(app, tmp_path, engine_version="test")
        add_mount_routes(app, service)
        add_guess_routes(app)
        add_workflow_requirement_routes(app, manifests=lambda: {}, engine_variant="linux-cpu")
        async with TestClient(TestServer(app)) as client:
            registered = await client.post("/api/projects", json={"id": "film"})
            assert registered.status == 200
            settings = await (await client.get("/api/models/settings")).json()
            for project, available in (("film", True), ("missing", False)):
                requests = (
                    ("GET", f"/api/mounts?project={project}", None),
                    ("GET", f"/api/mounts/locations?project={project}", None),
                    ("GET", f"/api/mounts/input/list?project={project}", None),
                    ("GET", f"/api/mounts/input/entries?project={project}", None),
                    ("GET", f"/api/mounts/entries?project={project}", None),
                    (
                        "POST",
                        "/api/mounts/resolve-path",
                        {"path": str(root / "source.txt"), "scope": "local", "project": project},
                    ),
                    (
                        "PUT",
                        f"/api/mounts/projects/{project}",
                        {"mounts": ["input"], "outputMount": None},
                    ),
                    ("GET", f"/api/models/settings?project={project}", None),
                    (
                        "PUT",
                        f"/api/models/settings?project={project}",
                        {"settings": settings["settings"], "revision": settings["revision"]},
                    ),
                    (
                        "PUT",
                        f"/api/models/locations/shared/projects/{project}",
                        {"enabled": True},
                    ),
                    ("POST", "/api/assets/guess", {"names": ["source.txt"], "project": project}),
                    ("POST", "/api/workflows/plan", {"workflows": [document], "project": project}),
                )
                for method, path, body in requests:
                    response = await client.request(method, path, json=body)
                    assert response.status == (200 if available else 400), (
                        method,
                        path,
                        await response.text(),
                    )
                    if not available:
                        assert "project is unavailable" in await response.text()
                if not available:
                    for method, path, body in (
                        (
                            "POST",
                            "/api/mounts",
                            {"id": "extra", "path": str(root), "project": project},
                        ),
                        ("PUT", f"/api/models/hidden/{project}", {}),
                        ("DELETE", f"/api/models/hidden/{project}", {"identity": "unknown"}),
                    ):
                        response = await client.request(method, path, json=body)
                        assert response.status == 400, await response.text()
                        assert "project is unavailable" in await response.text()
            assert table.get("extra") is None
            assert (root / "source.txt").read_bytes() == b"source"

    run_scenario(scenario())


def test_mount_paths_and_cached_controls_use_separate_machine_permissions(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from dinkster_server.auth import Principal

    root = tmp_path / "private-location"
    seed(root, {"a.txt": b"content"})
    table = MountTable(tmp_path / "snapshot.json")
    table.add(MountDef("files", root))
    table.scan("files")

    async def scenario() -> None:
        helper = LibraryClient(tmp_path / "library")
        MountConfiguration.load(helper).save((MountDef("files", root),))
        service = MountService(table, library=helper, allow_changes=True)
        signer = Ed25519PrivateKey.generate()
        app = create_app(make_engine, SCHEMAS, forwarded_by=signer.public_key().public_bytes_raw())
        add_mount_routes(app, service)
        try:
            async with TestClient(TestServer(app)) as client:
                for permissions, legacy_operator in (
                    ({"see-machine-details", "manage-storage"}, True),
                    (set(), True),
                    ({"see-machine-details"}, False),
                    ({"manage-storage"}, True),
                    (set(), True),
                    ({"see-machine-details", "manage-storage"}, False),
                ):
                    grants = {"assets:read", "assets:write"}
                    if legacy_operator:
                        grants.add("settings:write")
                    principal = Principal(
                        "person",
                        {"local": frozenset(grants)},
                        machine_permissions=frozenset(permissions),
                    )
                    if "manage-storage" not in permissions:
                        for method, path in (
                            ("POST", "/api/mounts"),
                            ("DELETE", "/api/mounts/files"),
                            ("PUT", "/api/mounts/output"),
                            ("PUT", "/api/mounts/projects/default"),
                            ("PUT", "/api/mounts/files/access"),
                            ("POST", "/api/mounts/import-file"),
                            ("GET", "/api/mounts/removal"),
                            ("GET", "/api/mounts/files/removal"),
                            ("POST", "/api/mounts/files/removal"),
                            ("DELETE", "/api/mounts/files/removal"),
                        ):
                            response = await client.request(
                                method,
                                path,
                                headers={
                                    CALLER_HEADER: sign_caller(
                                        signer,
                                        principal,
                                        method=method,
                                        target=path,
                                        local_to_machine=False,
                                        machine_access_enabled=True,
                                    )
                                },
                            )
                            assert response.status == 403
                            assert (await response.json())["permission"] == "manage-storage"
                            assert table.get("files") is not None
                            assert (root / "a.txt").read_bytes() == b"content"
                    for method, path, body in (
                        ("GET", "/api/mounts", None),
                        ("GET", "/api/mounts/locations", None),
                        ("POST", "/api/mounts/locations", {"digests": [], "scope": "local"}),
                    ):
                        headers = {
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method=method,
                                target=path,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        }
                        response = await client.request(method, path, json=body, headers=headers)
                        details = "see-machine-details" in permissions
                        if path == "/api/mounts":
                            assert response.status == 200
                            listing = await response.json()
                            assert listing["mountChangesAllowed"] == (
                                "manage-storage" in permissions
                            )
                            files = next(row for row in listing["mounts"] if row["id"] == "files")
                            assert files.get("path") == (str(root) if details else None)
                        else:
                            assert response.status == (
                                200 if details or "manage-storage" in permissions else 403
                            )
                            if details and method == "GET":
                                files = next(
                                    row
                                    for row in (await response.json())["mounts"]
                                    if row["id"] == "files"
                                )
                                assert files["path"] == str(root)
                    if "manage-storage" in permissions:
                        for path in ("/api/mounts/removal", "/api/mounts/files/removal"):
                            response = await client.get(
                                path,
                                headers={
                                    CALLER_HEADER: sign_caller(
                                        signer,
                                        principal,
                                        method="GET",
                                        target=path,
                                        local_to_machine=False,
                                        machine_access_enabled=True,
                                    )
                                },
                            )
                            assert response.status == 200, await response.text()
                            preview = await response.json()
                            folder = next(row for row in preview["folders"] if row["id"] == "files")
                            assert folder["name"] == "files"
                            assert folder.get("path") == (str(root) if details else None)
                            if not details:
                                assert all("path" not in row for row in preview["folders"])
                                assert str(root) not in await response.text()
                        mount_id = f"added-{len(table.descriptors())}"
                        path = "/api/mounts"
                        headers = {
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method="POST",
                                target=path,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        }
                        missing = tmp_path / "private-missing-folder"
                        response = await client.post(
                            path, json={"id": mount_id, "path": str(missing)}, headers=headers
                        )
                        assert response.status == 400
                        assert (str(missing) in await response.text()) is details
                        added_root = tmp_path / mount_id
                        seed(added_root, {"b.txt": b"added content"})
                        response = await client.post(
                            path, json={"id": mount_id, "path": str(added_root)}, headers=headers
                        )
                        assert response.status == 201, await response.text()
                        added = await response.json()
                        assert added["id"] == mount_id
                        assert added.get("path") == (str(added_root) if details else None)
                        assert table.get(mount_id) == MountDef(mount_id, added_root)
                        for mode in ("read", "readwrite"):
                            path = f"/api/mounts/{mount_id}/access"
                            response = await client.put(
                                path,
                                json={"mode": mode, "revision": service.mount_revision()},
                                headers={
                                    CALLER_HEADER: sign_caller(
                                        signer,
                                        principal,
                                        method="PUT",
                                        target=path,
                                        local_to_machine=False,
                                        machine_access_enabled=True,
                                    )
                                },
                            )
                            assert response.status == 200, await response.text()
                            result = await response.json()
                            assert all(
                                row.get("path")
                                == (
                                    str(root if row["id"] == "files" else tmp_path / row["id"])
                                    if details
                                    else None
                                )
                                for row in result["mounts"]
                            )
                            assert table.get(mount_id) == MountDef(mount_id, added_root, mode=mode)
        finally:
            await service.close()
            helper.close()

    run_scenario(scenario())


@pytest.mark.parametrize("permission", ["manage-storage", "see-machine-details", None])
def test_storage_reads_separate_names_from_native_paths(
    tmp_path: Path, shared_model_folders: dict[str, Path], permission: str | None
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from dinkster_server.auth import Principal

    root = tmp_path / "renders"
    seed(root, {"first.bin": b"first"})
    shared_model_folders["shared-lora"].mkdir(parents=True)
    model_root = shared_model_folders["shared-lora"].parent
    table = MountTable()
    table.add(MountDef("renders", root, "readwrite", kind="directory/output"))
    table.scan("renders")
    service = MountService(table, shared_models=True)
    store = LibraryStore(tmp_path / "catalog.sqlite")
    vault = AssetVault(tmp_path / "vault")
    asset = table.ref("mounts/renders/first.bin")
    store.record_asset(
        "local", asset, original_name=asset.name, kind="asset/file", origin={"kind": "upload"}
    )
    with vault.writer(asset.digest) as writer:
        writer.write(b"first")
        writer.commit()

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        library = ServerLibrary(vault=vault, store=store, local_resolver=table)
        app = create_app(
            make_engine,
            SCHEMAS,
            library=library,
            forwarded_by=signer.public_key().public_bytes_raw(),
        )
        add_mount_routes(app, service)
        principal = Principal(
            "reader",
            {"local": frozenset({"assets:read"} if permission else {"settings:read"})},
            machine_permissions=frozenset({permission} if permission else ()),
        )
        try:
            async with TestClient(TestServer(app)) as client:
                for method, path, body in (
                    ("GET", "/api/models/settings", None),
                    ("GET", "/api/mounts/locations", None),
                    ("GET", f"/api/mounts/locations?scope=local&digest={asset.digest}", None),
                    (
                        "POST",
                        "/api/mounts/locations",
                        {"scope": "local", "digests": [asset.digest]},
                    ),
                ):
                    response = await client.request(
                        method,
                        path,
                        json=body,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method=method,
                                target=path,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    assert response.status == (200 if permission else 403), await response.text()
                    if permission is None:
                        continue
                    result = await response.json()
                    assert response.headers["Cache-Control"] == "no-store"
                    details = permission == "see-machine-details"
                    if path == "/api/models/settings":
                        for rows in (result["settings"]["locations"], result["locations"]):
                            assert rows[0]["folderName"] == model_root.name
                            assert rows[0].get("path") == (str(model_root) if details else None)
                    elif path == "/api/mounts/locations" and method == "GET":
                        for rows in (result["mounts"], result["activeMounts"]):
                            folder = next(row for row in rows if row["id"] == "renders")
                            assert folder["name"] == "renders"
                            assert folder["kind"] == "directory/output"
                            assert folder["state"] == "ready"
                            assert folder.get("path") == (str(root) if details else None)
                        assert result.get("vault") == (
                            str(vault.root.resolve()) if details else None
                        )
                    else:
                        locations = result.get(
                            "locations", result.get("locationsByDigest", {}).get(asset.digest)
                        )
                        assert [row["storage"] for row in locations] == ["vault", "mount"]
                        assert locations[1]["virtualPath"] == asset.virtual_path
                        assert locations[1].get("path") == (
                            str(root / "first.bin") if details else None
                        )
                    if not details:
                        encoded = json.dumps(result)
                        assert '"path":' not in encoded and '"vault":' not in encoded
                        assert str(tmp_path) not in encoded
        finally:
            await service.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "child_name", ["portrait-models", "portrait:models"] if os.name != "nt" else ["portrait-models"]
)
def test_model_settings_use_independent_machine_grants(
    tmp_path: Path, shared_model_folders: dict[str, Path], child_name: str
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from dinkster_server.auth import Principal

    from dinkster.model_settings import ModelSettings

    model_root = shared_model_folders["shared-lora"].parent
    shared_model_folders["shared-lora"].mkdir(parents=True)
    service = MountService(MountTable(tmp_path / "snapshot.json"), shared_models=True)

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        library = ServerLibrary(
            AssetVault(tmp_path / "vault"),
            LibraryStore(tmp_path / "library.sqlite"),
            project_folders_for=service.project_context,
            submission_assets_for=service.submission_assets,
        )
        app = create_app(
            make_engine,
            SCHEMAS,
            library=library,
            forwarded_by=signer.public_key().public_bytes_raw(),
        )
        add_mount_routes(app, service)
        try:
            async with TestClient(TestServer(app)) as client:
                for details in (True, False):
                    principal = Principal(
                        "reader",
                        {
                            "local": frozenset(
                                {"assets:read"} if details else {"settings:read", "settings:write"}
                            )
                        },
                        machine_permissions=frozenset({"see-machine-details"} if details else ()),
                    )
                    path = "/api/models/settings"
                    response = await client.get(
                        path,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method="GET",
                                target=path,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    assert response.status == (200 if details else 403)
                    if details:
                        document = await response.json()
                        assert document["settings"]["locations"][0]["path"] == str(model_root)
                        assert document["settings"]["downloadLocation"] == "shared"
                    else:
                        assert str(model_root) not in await response.text()
                    path = (
                        "/api/models/locations/shared/children?revision="
                        + ModelSettings.load().revision
                    )
                    response = await client.get(
                        path,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method="GET",
                                target=path,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    assert response.status == (200 if details else 403)
                    if details:
                        document = await response.json()
                        assert document["location"] == "shared"
                        assert [row["name"] for row in document["children"]["entries"]] == sorted(
                            folder.name for folder in shared_model_folders.values()
                        )
                for storage, details in (
                    (False, False),
                    (False, True),
                    (True, False),
                    (True, True),
                ):
                    principal = Principal(
                        "editor",
                        {"local": frozenset({"settings:write"} if not storage else ())},
                        machine_permissions=frozenset(
                            ({"manage-storage"} if storage else set())
                            | ({"see-machine-details"} if details else set())
                        ),
                    )
                    before = ModelSettings.load()
                    for method, path, body in (
                        (
                            "PUT",
                            "/api/models/settings",
                            {
                                "settings": {**before.to_wire(), "readFoldersWhileRunning": True},
                                "revision": before.revision,
                            },
                        ),
                        ("POST", "/api/models/inspect", {"path": str(model_root)}),
                        (
                            "PUT",
                            "/api/models/locations/shared/projects/default",
                            {"enabled": True},
                        ),
                    ):
                        response = await client.request(
                            method,
                            path,
                            json=body,
                            headers={
                                CALLER_HEADER: sign_caller(
                                    signer,
                                    principal,
                                    method=method,
                                    target=path,
                                    local_to_machine=False,
                                    machine_access_enabled=True,
                                )
                            },
                        )
                        assert response.status == (200 if storage else 403)
                        if storage:
                            result = await response.json()
                            if method == "PUT":
                                assert result["changesAllowed"] is True
                                assert result["settings"]["readFoldersWhileRunning"] is True
                                for rows in (result["settings"]["locations"], result["locations"]):
                                    assert rows[0]["folderName"] == model_root.name
                                    if details:
                                        assert rows[0]["path"] == str(model_root)
                                    else:
                                        assert "path" not in rows[0]
                            else:
                                assert result["folderName"] == model_root.name
                                if details:
                                    assert result["path"] == str(model_root)
                                else:
                                    assert "path" not in result
                            if not details:
                                assert str(model_root) not in json.dumps(result)
                        else:
                            assert ModelSettings.load().revision == before.revision
                    assert ModelSettings.load().read_folders_while_running is storage
                before = ModelSettings.load()
                references = before.to_wire()
                for row in cast("list[dict[str, object]]", references["locations"]):
                    row.pop("path")
                    row["folderName"] = "Display label is not a location"
                    row["visibility"] = "opt-in"
                path = "/api/models/settings"
                headers = {
                    CALLER_HEADER: sign_caller(
                        signer,
                        Principal("editor", {}, machine_permissions=frozenset({"manage-storage"})),
                        method="PUT",
                        target=path,
                        local_to_machine=False,
                        machine_access_enabled=True,
                    )
                }
                response = await client.put(
                    path,
                    json={"settings": references, "revision": before.revision},
                    headers=headers,
                )
                assert response.status == 200, await response.text()
                result = await response.json()
                assert result["settings"]["locations"][0]["folderName"] == model_root.name
                assert result["locations"][0]["folderName"] == model_root.name
                assert ModelSettings.load().locations[0].path == model_root
                assert ModelSettings.load().locations[0].visibility == "opt-in"
                response = await client.put(
                    path,
                    json={"settings": references, "revision": before.revision},
                    headers=headers,
                )
                assert response.status == 409, await response.text()
                saved = ModelSettings.load()
                cast("list[dict[str, object]]", references["locations"])[0]["id"] = "unknown"
                response = await client.put(
                    path,
                    json={"settings": references, "revision": saved.revision},
                    headers=headers,
                )
                assert response.status == 400, await response.text()
                assert ModelSettings.load().revision == saved.revision
                child_root = model_root / child_name
                child_root.mkdir()
                child_settings = saved.to_wire()
                child_rows = cast("list[dict[str, object]]", child_settings["locations"])
                child: dict[str, object] = {
                    "id": "portraits",
                    "mode": "read",
                    "visibility": "opt-in",
                    "kind": "model/lora",
                    "relativeTo": {"location": saved.locations[0].id, "name": child_root.name},
                }
                child_rows.append(child)
                for reference in (
                    {"location": "missing", "name": child_root.name},
                    {"location": saved.locations[0].id, "name": "../outside"},
                    {"location": saved.locations[0].id, "name": ".."},
                    {
                        "location": saved.locations[0].id,
                        "name": "C:outside" if os.name == "nt" else "/outside",
                    },
                    {"location": saved.locations[0].id, "name": "nested\\outside"},
                ):
                    response = await client.put(
                        path,
                        json={
                            "settings": {
                                **child_settings,
                                "locations": [*child_rows[:-1], {**child, "relativeTo": reference}],
                            },
                            "revision": saved.revision,
                        },
                        headers=headers,
                    )
                    assert response.status == 400, await response.text()
                    assert ModelSettings.load().revision == saved.revision
                response = await client.put(
                    path,
                    json={"settings": child_settings, "revision": saved.revision},
                    headers=headers,
                )
                assert response.status == 200, await response.text()
                result = await response.json()
                assert result["settings"]["locations"][-1]["relativeTo"] == child["relativeTo"]
                assert result["locations"][-1]["folderMounts"] == (
                    ["portraits-lora", "shared-portrait-models"]
                    if child_name == "portrait-models"
                    else ["portraits-lora"]
                )
                assert ModelSettings.load().locations[-1].path == child_root
                response = await client.put(
                    path,
                    json={"settings": child_settings, "revision": saved.revision},
                    headers=headers,
                )
                assert response.status == 409, await response.text()
                saved = ModelSettings.load()
                child_root.rmdir()
                response = await client.put(
                    path,
                    json={"settings": saved.to_wire(), "revision": saved.revision},
                    headers=headers,
                )
                assert response.status == 200, await response.text()
                result = await response.json()
                assert result["locations"][-1]["readError"] == "Folder could not be read."
                assert str(model_root) not in json.dumps(result)
                saved = ModelSettings.load()
                settings_file = ModelSettings.path()
                saved_document = settings_file.read_bytes()
                settings_file.unlink()
                settings_file.mkdir()
                try:
                    for details in (True, False, True):
                        permissions = {"manage-storage"}
                        if details:
                            permissions.add("see-machine-details")
                        path = "/api/models/settings"
                        response = await client.put(
                            path,
                            json={"settings": saved.to_wire(), "revision": saved.revision},
                            headers={
                                CALLER_HEADER: sign_caller(
                                    signer,
                                    Principal(
                                        "editor", {}, machine_permissions=frozenset(permissions)
                                    ),
                                    method="PUT",
                                    target=path,
                                    local_to_machine=False,
                                    machine_access_enabled=True,
                                )
                            },
                        )
                        assert response.status == 400, await response.text()
                        failure = await response.json()
                        if details:
                            assert str(settings_file) in failure["error"]
                        else:
                            assert str(tmp_path) not in json.dumps(failure)
                            assert failure["error"] == "Model settings operation failed."
                        principal = Principal(
                            "runner",
                            {"local": frozenset({"assets:read", "jobs:submit"})},
                            machine_permissions=frozenset({"see-machine-details"})
                            if details
                            else frozenset(),
                        )
                        for method, route, body in (
                            ("GET", "/api/assets/selections?kind=model/vae", None),
                            (
                                "POST",
                                "/api/jobs",
                                {
                                    "clientId": "folders",
                                    "jobId": "unavailable",
                                    "graph": graph_to_wire(
                                        Graph(nodes={"echo": GraphNode("test.echo", {"text": "x"})})
                                    ),
                                    "targets": ["echo"],
                                },
                            ),
                        ):
                            response = await client.request(
                                method,
                                route,
                                json=body,
                                headers={
                                    CALLER_HEADER: sign_caller(
                                        signer,
                                        principal,
                                        method=method,
                                        target=route,
                                        local_to_machine=False,
                                        machine_access_enabled=True,
                                    )
                                },
                            )
                            assert response.status == 400, await response.text()
                            failure = await response.json()
                            assert (str(settings_file) in failure["error"]) is details
                            if not details:
                                assert str(tmp_path) not in json.dumps(failure)
                                assert failure["error"] == "Project folders could not be read."
                finally:
                    settings_file.rmdir()
                    settings_file.write_bytes(saved_document)
                route = "/api/assets/selections?kind=model/diffusers"
                response = await client.get(
                    route,
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            Principal("runner", {"local": frozenset({"assets:read"})}),
                            method="GET",
                            target=route,
                            local_to_machine=False,
                            machine_access_enabled=True,
                        )
                    },
                )
                assert response.status == 200, await response.text()
                assert (await response.json())["options"] == []
        finally:
            await service.close()

    run_scenario(scenario())


def test_project_folder_paths_and_mutations_require_operator(tmp_path: Path) -> None:
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    table = MountTable()
    table.add(MountDef("private-location", tmp_path / "private-location"))
    service = MountService(table, allow_changes=True)
    authenticator = StaticBearerAuthenticator(
        {
            "asset-editor-token": Principal(
                "editor", {"local": frozenset({"assets:read", "assets:write"})}
            ),
            "agent-token": Principal(
                "agent",
                {
                    "local": frozenset(
                        {
                            "assets:read",
                            "assets:write",
                            "settings:write",
                        }
                    )
                },
                kind="agent",
            ),
        }
    )

    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator)
        add_mount_routes(app, service)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for token in ("asset-editor-token", "agent-token"):
                headers = {"Authorization": f"Bearer {token}"}
                for path in ("/api/mounts", "/api/mounts?project=default"):
                    response = await client.get(path, headers=headers)
                    assert response.status == 200
                    assert str(tmp_path) not in await response.text()
                for method, path, body in (
                    ("GET", "/api/mounts/locations", None),
                    ("POST", "/api/mounts/locations", {"digests": []}),
                    ("GET", "/api/models/settings", None),
                    ("PUT", "/api/models/settings", {}),
                    ("PUT", "/api/models/locations/models/projects/default", {"enabled": True}),
                    (
                        "POST",
                        "/api/mounts/resolve-path",
                        {"path": str(tmp_path), "project": "default", "scope": "local"},
                    ),
                    ("POST", "/api/mounts", {"id": "new", "path": str(tmp_path)}),
                    ("PUT", "/api/mounts/projects/default", {"mounts": [], "outputMount": None}),
                    ("DELETE", "/api/mounts/private-location", None),
                    ("POST", "/api/mounts/private-location/retry", None),
                ):
                    response = await client.request(method, path, json=body, headers=headers)
                    assert response.status == 403
                    assert str(tmp_path) not in await response.text()
            assert table.get("private-location") is not None
        finally:
            await client.close()

    run_scenario(scenario())


def test_operator_default_import_destination_matches_upload_and_survives_revocation(
    tmp_path: Path,
) -> None:
    table = MountTable(output_mount="renders")
    (tmp_path / "actual-imports").mkdir()
    (tmp_path / "output").mkdir()
    table.add(MountDef("incoming", tmp_path / "actual-imports", "readwrite"))
    table.add(MountDef("renders", tmp_path / "output", "readwrite"))
    table.scan("incoming")
    table.scan("renders")
    service = MountService(table, allow_changes=True)

    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=LibraryStore(tmp_path / "catalog.sqlite"),
            local_resolver=table,
            project_folders_for=service.project_context,
            upload_writer=AssetWriter(table),
            import_mount="incoming",
        )
        app = create_app(make_engine, SCHEMAS, library=library)
        add_mount_routes(app, service)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/api/mounts/locations")
            assert response.status == 200
            body = await response.json()
            assert body["importMount"] == "incoming"
            row = next(row for row in body["activeMounts"] if row["id"] == body["importMount"])
            assert row["path"] == str(tmp_path / "actual-imports")
            assert table.output_mount == "renders"
            response = await client.post(
                "/api/assets",
                params={"scope": "local", "name": "original.txt"},
                data=b"named default import",
            )
            assert response.status == 201
            assert (await response.json())["asset"]["virtualPath"] == "mounts/incoming/original.txt"
            assert (
                tmp_path / "actual-imports" / "original.txt"
            ).read_bytes() == b"named default import"
            assert not (tmp_path / "output" / "original.txt").exists()
            assert (await client.delete("/api/mounts/incoming")).status == 200
            body = await (await client.get("/api/mounts/locations")).json()
            assert body["importMount"] == "incoming"
            assert all(row["id"] != "incoming" for row in body["activeMounts"])
            response = await client.post(
                "/api/assets",
                params={"scope": "local", "name": "must-not-fallback.txt"},
                data=b"refused",
            )
            assert response.status == 403
            assert not (tmp_path / "output" / "must-not-fallback.txt").exists()
        finally:
            await client.close()

    run_scenario(scenario())


def test_project_input_choices_route_uploads_and_survive_restart(tmp_path: Path) -> None:
    from dinkster_assets import MountConfiguration
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    root = tmp_path / "library"
    mounts = tuple(
        MountDef(name, tmp_path / name, "read" if name == "reference" else "readwrite")
        for name in ("imports", "renders", "reference")
    )
    for mount in mounts:
        mount.path.mkdir()

    async def scenario() -> None:
        for restarted in (False, True):
            with LibraryClient(root) as helper:
                if not restarted:
                    MountConfiguration.load(helper).save(mounts, output_mount="renders")
                table = MountTable()
                service = MountService(table, library=helper, allow_changes=True)
                for mount in mounts:
                    table.scan(mount.id)
                library = ServerLibrary(
                    vault=AssetVault(root / "vault"),
                    store=LibraryStore(helper),
                    local_resolver=table,
                    project_folders_for=service.project_context,
                    upload_writer=AssetWriter(table),
                    import_mount=lambda project, folders=service.projects: (
                        folders.input(project, "imports") or "imports"
                    ),
                )
                app = create_app(make_engine, SCHEMAS, library=library)
                add_project_routes(app, helper, engine_version="0.0.18")
                add_mount_routes(app, service)
                async with TestClient(TestServer(app)) as client:
                    if not restarted:
                        for project in ("film", "portrait"):
                            response = await client.post(
                                "/api/projects",
                                json={"id": project, "filesFolder": str(tmp_path / project)},
                            )
                            assert response.status == 200, await response.text()
                            await wait_for_state(
                                client, f"{project}-input", "ready", project=project
                            )
                            response = await client.post(
                                "/api/assets",
                                params={"scope": "local", "project": project, "name": "first.txt"},
                                data=b"first " + project.encode(),
                            )
                            assert response.status == 201, await response.text()
                            assert (
                                tmp_path / project / "input" / "first.txt"
                            ).read_bytes() == b"first " + project.encode()
                            response = await client.put(
                                f"/api/mounts/projects/{project}",
                                json={
                                    "mounts": [f"{project}-input", "renders"],
                                    "outputMount": "renders",
                                    "inputMount": f"{project}-input",
                                },
                            )
                            assert response.status == 200, await response.text()
                            response = await client.put(
                                f"/api/mounts/projects/{project}",
                                json={
                                    "mounts": ["renders", f"{project}-input"],
                                    "outputMount": "renders",
                                },
                            )
                            assert response.status == 200, await response.text()
                            response = await client.put(
                                f"/api/mounts/projects/{project}",
                                json={"mounts": ["renders"], "outputMount": "renders"},
                            )
                            assert response.status == 400, await response.text()
                            response = await client.post(
                                "/api/assets",
                                params={"scope": "local", "project": project, "name": "source.txt"},
                                data=project.encode(),
                            )
                            assert response.status == 201, await response.text()
                            assert (
                                tmp_path / project / "input" / "source.txt"
                            ).read_bytes() == project.encode()
                        for destination in ("reference", "unknown", "portrait-input"):
                            response = await client.put(
                                "/api/mounts/projects/film",
                                json={
                                    "mounts": ["film-input", "renders", "reference"],
                                    "outputMount": "renders",
                                    "inputMount": destination,
                                },
                            )
                            assert response.status == 400, await response.text()
                    else:
                        for project in ("film", "portrait"):
                            await wait_for_state(
                                client, f"{project}-input", "ready", project=project
                            )
                            locations = await (
                                await client.get(
                                    "/api/mounts/locations", params={"project": project}
                                )
                            ).json()
                            assert locations["importMount"] == f"{project}-input"
                            settings = await (
                                await client.get("/api/mounts", params={"project": project})
                            ).json()
                            assert settings["importMount"] == f"{project}-input"
                        response = await client.put(
                            "/api/mounts/projects/portrait",
                            json={
                                "mounts": ["film-input", "renders"],
                                "outputMount": "renders",
                                "inputMount": "film-input",
                            },
                        )
                        assert response.status == 200, await response.text()
                        response = await client.post(
                            "/api/assets",
                            params={"scope": "local", "project": "portrait", "name": "source.txt"},
                            data=b"portrait",
                        )
                        assert response.status == 201, await response.text()
                        assert (
                            tmp_path / "film" / "input" / "source_00001.txt"
                        ).read_bytes() == b"portrait"
                        assert (tmp_path / "film" / "input" / "source.txt").read_bytes() == b"film"
                        assert (await client.delete("/api/mounts/film-input")).status == 200
                        response = await client.post(
                            "/api/assets",
                            params={"scope": "local", "project": "portrait", "name": "refused.txt"},
                            data=b"refused",
                        )
                        assert response.status == 403, await response.text()
                        assert not (tmp_path / "imports" / "refused.txt").exists()
                        assert not (tmp_path / "renders" / "refused.txt").exists()
                await service.close()

    run_scenario(scenario())


@pytest.mark.parametrize("limited", (False, True))
@pytest.mark.parametrize("streaming", (False, True))
def test_native_file_import_copies_with_upload_policy_and_operator_authority(
    tmp_path: Path, limited: bool, streaming: bool
) -> None:
    import io

    import numpy as np
    from dinkster_assets import LATENT_MEDIA_TYPE
    from dinkster_server.auth import Principal, StaticBearerAuthenticator
    from PIL import Image
    from safetensors.numpy import save

    source = tmp_path / "outside-mounts.bin"
    data = b"native source\n" * 700_000
    source.write_bytes(data)
    encoded = io.BytesIO()
    Image.new("RGB", (3, 2), (19, 37, 89)).save(encoded, "PNG")
    image = encoded.getvalue()
    image_source = tmp_path / "outside-mounts.png"
    image_source.write_bytes(image)
    latent = save({"latent_tensor": np.array([1.25], dtype=np.float32)})
    latent_source = tmp_path / "outside-mounts.latent"
    latent_source.write_bytes(latent)
    small = bytes(range(63))
    small_source = tmp_path / "below-limit.bin"
    small_source.write_bytes(small)
    imports = tmp_path / "imports"
    imports.mkdir()
    table = MountTable(index_root=tmp_path / "indexes")
    table.add(MountDef("imports", imports, "readwrite"))
    table.scan("imports")
    service = MountService(table, allow_changes=True)
    store = LibraryStore(tmp_path / "catalog.sqlite")

    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=store,
            local_resolver=table,
            project_folders_for=service.project_context,
            upload_writer=AssetWriter(table),
            upload_limits={
                "generic": 64,
                "media/image": len(image) - 1,
                "data/latent": len(latent) - 1,
            }
            if limited
            else None,
        )
        app = create_app(
            make_engine,
            SCHEMAS,
            library=library,
            authenticator=StaticBearerAuthenticator(
                {
                    "operator": Principal(
                        "operator",
                        {"local": frozenset({"settings:write", "assets:write", "assets:read"})},
                    ),
                    "writer": Principal("writer", {"local": frozenset({"assets:write"})}),
                }
            ),
        )
        add_mount_routes(app, service)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for native, body, media_type, kind in (
                (source, data, "application/octet-stream", None),
                (small_source, small, "application/octet-stream", None),
                (image_source, image, "image/png", "media/image"),
                (latent_source, latent, LATENT_MEDIA_TYPE, "data/latent"),
            ):
                params = {"scope": "local", "name": native.name}
                if kind is not None:
                    params["kind"] = kind
                payload = {"path": str(native), "mediaType": media_type}
                url = "/api/mounts/import-file"
                response = await client.post(
                    url, params=params, json=payload, headers={"Authorization": "Bearer writer"}
                )
                assert response.status == 403
                service.allow_changes = False
                locations = await client.get(
                    "/api/mounts/locations", headers={"Authorization": "Bearer operator"}
                )
                assert locations.status == 200, await locations.text()
                assert (await locations.json())["importProgress"] is False
                response = await client.post(
                    url, params=params, json=payload, headers={"Authorization": "Bearer operator"}
                )
                assert response.status == 403
                service.allow_changes = True
                locations = await client.get(
                    "/api/mounts/locations", headers={"Authorization": "Bearer operator"}
                )
                assert locations.status == 200, await locations.text()
                assert (await locations.json())["importProgress"] is True
                response = await client.post(
                    url,
                    params=params,
                    json=payload,
                    headers={
                        "Authorization": "Bearer operator",
                        **({"Accept": "application/x-ndjson"} if streaming else {}),
                    },
                )
                if limited and native != small_source:
                    if streaming:
                        assert response.status == 200, await response.text()
                        events = [json.loads(line) for line in (await response.text()).splitlines()]
                        assert events[-1]["type"] == "result"
                        assert events[-1]["status"] == 413
                    else:
                        assert response.status == 413, await response.text()
                    assert not (imports / native.name).exists()
                    assert library.vault.resolve(digest_bytes(body)) is None
                    assert native.read_bytes() == body
                    continue
                assert response.status == (200 if streaming else 201), await response.text()
                assert str(tmp_path) not in await response.text()
                if streaming:
                    events = [json.loads(line) for line in (await response.text()).splitlines()]
                    assert events[-1]["type"] == "result"
                    assert events[-1]["status"] == 201
                    result = events[-1]["body"]
                    copying = [
                        event["received"] for event in events[:-1] if event["phase"] == "copying"
                    ]
                    assert copying[0] == 0 and copying[-1] == len(body)
                    assert copying == sorted(copying)
                    assert all(event["total"] == len(body) for event in events[:-1])
                    assert events[-2]["phase"] == "publishing"
                else:
                    result = await response.json()
                assert result["asset"] == {
                    "digest": digest_bytes(body),
                    "name": native.name,
                    "size": len(body),
                    "mediaType": media_type,
                    "virtualPath": "" if kind == "data/latent" else f"mounts/imports/{native.name}",
                }
                if kind == "data/latent":
                    stored = library.vault.resolve(digest_bytes(body))
                    assert stored is not None and stored.read_bytes() == body
                else:
                    assert (imports / native.name).read_bytes() == body
                if kind is not None:
                    assert store.media_grant("local", digest_bytes(body), kind) is not None
                assert native.read_bytes() == body
            if streaming:
                response = await client.post(
                    "/api/mounts/import-file",
                    params={"scope": "local", "name": "invalid.bin", "unknown": "value"},
                    json={"path": str(small_source), "mediaType": "application/octet-stream"},
                    headers={"Authorization": "Bearer operator", "Accept": "application/x-ndjson"},
                )
                events = [json.loads(line) for line in (await response.text()).splitlines()]
                assert response.status == 200
                assert len(events) == 1 and events[0]["type"] == "result"
                assert events[0]["status"] == 400
                assert not (imports / "invalid.bin").exists()
            response = await client.post(
                "/api/mounts/import-file",
                params={"scope": "local", "name": "not-a-file.bin"},
                json={"path": str(tmp_path), "mediaType": "application/octet-stream"},
                headers={"Authorization": "Bearer operator"},
            )
            assert response.status == 400
            assert str(tmp_path) not in await response.text()
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("latent", (False, True))
def test_native_import_disconnect_before_publication_leaves_no_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, latent: bool
) -> None:
    import numpy as np
    from aiohttp import web
    from aiohttp.web_protocol import RequestHandler
    from safetensors.numpy import save

    data = (
        save({"latent_tensor": np.array([2.5], dtype=np.float32)}) if latent else b"uncopied file"
    )
    source = tmp_path / "source.bin"
    source.write_bytes(data)
    imports = tmp_path / "imports"
    imports.mkdir()
    staging = tmp_path / "staging"
    staging.mkdir()
    table = MountTable(index_root=tmp_path / "indexes")
    table.add(MountDef("imports", imports, "readwrite"))
    table.scan("imports")
    service = MountService(table, allow_changes=True)
    store = LibraryStore(tmp_path / "catalog.sqlite")

    async def scenario() -> None:
        disconnected = asyncio.Event()
        completed = asyncio.Event()
        connection_lost = RequestHandler.connection_lost

        def closed(handler: RequestHandler, exc: Exception | None) -> None:
            connection_lost(handler, exc)
            disconnected.set()

        monkeypatch.setattr(RequestHandler, "connection_lost", closed)

        @web.middleware
        async def completion(
            request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
        ) -> web.StreamResponse:
            try:
                return await handler(request)
            finally:
                completed.set()

        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=store,
            local_resolver=table,
            project_folders_for=service.project_context,
            upload_writer=AssetWriter(table),
            upload_limits=None,
            upload_staging_root=staging,
        )
        app = create_app(make_engine, SCHEMAS, library=library)
        app.middlewares.append(completion)
        add_mount_routes(app, service)
        async with TestClient(TestServer(app)) as client:
            assert client.server.runner is not None and client.server.runner.server is not None
            # Exercise disconnect detection without the test server cancelling the handler.
            client.server.runner.server.handler_cancellation = False
            existing_files = set(imports.iterdir())
            await library.media_ingest_lock.acquire()
            try:
                response = await client.post(
                    "/api/mounts/import-file",
                    params={
                        "scope": "local",
                        "name": "stopped.bin",
                        **({"kind": "data/latent"} if latent else {}),
                    },
                    json={"path": str(source), "mediaType": "application/octet-stream"},
                    headers={"Accept": "application/x-ndjson"},
                )
                async with asyncio.timeout(5):
                    while True:
                        line = await response.content.readline()
                        assert line
                        event = json.loads(line)
                        if event["type"] == "progress" and event["received"] == len(data):
                            break
                response.close()
                await asyncio.wait_for(disconnected.wait(), timeout=5)
            finally:
                library.media_ingest_lock.release()
            await asyncio.wait_for(completed.wait(), timeout=5)
            assert list(staging.iterdir()) == []
            assert set(imports.iterdir()) == existing_files
            assert store.query_assets("local", limit=10) == []
            assert library.vault.resolve(digest_bytes(data)) is None
            assert source.read_bytes() == data
            response = await client.post(
                "/api/mounts/import-file",
                params={"scope": "local", "name": "kept.bin"},
                json={"path": str(source), "mediaType": "application/octet-stream"},
            )
            assert response.status == 201, await response.text()
            assert (imports / "kept.bin").read_bytes() == data

    run_scenario(scenario())


def test_operator_asset_locations_verify_scoped_project_content(tmp_path: Path) -> None:
    table = MountTable()
    seed(tmp_path / "imports", {"first.bin": b"first", "other.bin": b"other"})
    table.add(MountDef("imports", tmp_path / "imports", "readwrite"))
    table.scan("imports")
    service = MountService(table, allow_changes=True)
    store = LibraryStore(tmp_path / "catalog.sqlite")
    vault = AssetVault(tmp_path / "vault")
    first = table.ref("mounts/imports/first.bin")
    other = table.ref("mounts/imports/other.bin")
    for ref in (first, other):
        store.record_asset(
            "local", ref, original_name=ref.name, kind="asset/file", origin={"kind": "upload"}
        )
    with vault.writer(first.digest) as writer:
        writer.write(b"first")
        writer.commit()

    async def scenario() -> None:
        library = ServerLibrary(
            vault=vault,
            store=store,
            local_resolver=table,
            project_folders_for=service.project_context,
            upload_writer=AssetWriter(table),
        )
        app = create_app(make_engine, SCHEMAS, library=library)
        add_mount_routes(app, service)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:

            async def locations(**params: str) -> dict[str, object]:
                response = await client.get("/api/mounts/locations", params=params)
                assert response.status == 200
                assert response.headers["Cache-Control"] == "no-store"
                return await response.json()

            response = await client.post(
                "/api/assets",
                params={"scope": "local", "name": "just-uploaded.bin"},
                data=b"newly published bytes",
            )
            assert response.status == 201
            uploaded = await response.json()
            body = await locations(scope="local", digest=uploaded["digest"])
            assert "mounts" not in body
            assert "activeMounts" not in body
            assert body["locations"] == [
                {
                    "storage": "mount",
                    "mount": "imports",
                    "virtualPath": "mounts/imports/just-uploaded.bin",
                    "path": str(tmp_path / "imports" / "just-uploaded.bin"),
                }
            ]

            batch_response = await client.post(
                "/api/mounts/locations",
                json={
                    "scope": "local",
                    "project": "default",
                    "digests": [uploaded["digest"], first.digest, uploaded["digest"]],
                },
            )
            assert batch_response.status == 200
            assert batch_response.headers["Cache-Control"] == "no-store"
            batch_body = await batch_response.json()
            assert set(batch_body) == {"locationsByDigest"}
            assert batch_body["locationsByDigest"][uploaded["digest"]] == body["locations"]
            assert batch_body["locationsByDigest"][first.digest] == [
                {"storage": "vault", "path": str(vault.resolve(first.digest))},
                {
                    "storage": "mount",
                    "mount": "imports",
                    "virtualPath": first.virtual_path,
                    "path": str(tmp_path / "imports" / "first.bin"),
                },
            ]
            for bad_payload in (
                {"digests": "not-a-list"},
                {"digests": ["bad"]},
                {"digests": [], "extra": True},
            ):
                bad_batch = await client.post("/api/mounts/locations", json=bad_payload)
                assert bad_batch.status == 400
            bad_query_batch = await client.post(
                "/api/mounts/locations", params={"digest": first.digest}, json={"digests": []}
            )
            assert bad_query_batch.status == 400

            body = await locations(scope="local", digest=first.digest)
            assert body["vault"] == str(vault.root)
            assert body["locations"] == [
                {"storage": "vault", "path": str(vault.resolve(first.digest))},
                {
                    "storage": "mount",
                    "mount": "imports",
                    "virtualPath": first.virtual_path,
                    "path": str(tmp_path / "imports" / "first.bin"),
                },
            ]
            seed(tmp_path / "imports", {"alias.bin": b"first"})
            table.scan("imports")
            alias = table.ref("mounts/imports/alias.bin")
            store.record_asset(
                "local",
                alias,
                original_name=alias.name,
                kind="asset/file",
                origin={"kind": "upload"},
            )
            alias_location = {
                "storage": "mount",
                "mount": "imports",
                "virtualPath": alias.virtual_path,
                "path": str(tmp_path / "imports" / "alias.bin"),
            }
            body = await locations(digest=first.digest)
            assert body["locations"] == [
                {"storage": "vault", "path": str(vault.resolve(first.digest))},
                {
                    "storage": "mount",
                    "mount": "imports",
                    "virtualPath": first.virtual_path,
                    "path": str(tmp_path / "imports" / "first.bin"),
                },
                alias_location,
            ]
            service.projects.update("default", [], available=("imports",), output=None)
            assert (await locations(digest=first.digest))["locations"] == [
                {"storage": "vault", "path": str(vault.resolve(first.digest))}
            ]
            service.projects.update("default", ["imports"], available=("imports",), output=None)
            (tmp_path / "imports" / "alias.bin").unlink()
            table.scan("imports")
            assert (await locations(scope="elsewhere", digest=first.digest))["locations"] == []
            assert (await locations(project="other", digest=first.digest))["locations"] == []
            ordinary = await client.get("/api/assets/catalog", params={"scope": "local"})
            assert str(tmp_path) not in await ordinary.text()
            (tmp_path / "imports" / "first.bin").write_bytes(b"wrong")
            table.scan("imports")
            body = await locations(digest=first.digest)
            assert body["locations"] == [
                {"storage": "vault", "path": str(vault.resolve(first.digest))}
            ]
            path = vault.resolve(first.digest)
            assert path is not None
            path.write_bytes(b"wrong")
            assert (await locations(digest=first.digest))["locations"] == []
            table.remove("imports")
            assert (await locations(digest=other.digest))["locations"] == []
            for params in ({"digest": "bad"}, {"unknown": "field"}):
                response = await client.get("/api/mounts/locations", params=params)
                assert response.status == 400
        finally:
            await client.close()

    try:
        run_scenario(scenario())
    finally:
        store.close()


@pytest.mark.parametrize("boundary", ("snapshot", "verification"))
@pytest.mark.parametrize("change", ("revoke", "replace", "exclude", "content", "escape"))
def test_asset_locations_refuse_changed_files_and_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str, change: str
) -> None:
    import dinkster_assets.library as library_module

    import dinkster.mounts_api as mounts_api_module

    root = tmp_path / "input"
    seed(root, {"source.bin": b"source"})
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"source")
    table = MountTable()
    table.add(MountDef("input", root))
    table.scan("input")
    service = MountService(table)
    store = LibraryStore(tmp_path / "catalog.sqlite")
    ref = table.ref("mounts/input/source.bin")
    store.record_asset(
        "local", ref, original_name=ref.name, kind="asset/file", origin={"kind": "upload"}
    )
    entered, release = Event(), Event()
    module = library_module if boundary == "snapshot" else mounts_api_module
    name = "load_write_records" if boundary == "snapshot" else "verified_local_path"
    original = getattr(module, name)

    def held(*args):
        entered.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(module, name, held)

    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"), store=store, local_resolver=table
        )
        app = create_app(make_engine, SCHEMAS, library=library)
        add_mount_routes(app, service)
        client = TestClient(TestServer(app))
        await client.start_server()
        pending = asyncio.ensure_future(
            client.get("/api/mounts/locations", params={"digest": ref.digest})
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            if change in ("revoke", "replace"):
                table.remove("input")
                if change == "replace":
                    table.add(MountDef("input", root))
            elif change == "exclude":
                service.projects.update("default", [], available=("input",), output=None)
            elif change == "content":
                (root / "source.bin").write_bytes(b"changed")
            else:
                (root / "source.bin").unlink()
                symlink_or_skip(root / "source.bin", outside)
            release.set()
            response = await pending
            assert response.status == 200
            assert (await response.json())["locations"] == []
        finally:
            release.set()
            await pending
            await client.close()

    try:
        run_scenario(scenario())
    finally:
        store.close()


def test_sandbox_folder_edits_preserve_live_grants_until_applied(tmp_path: Path) -> None:
    config = tmp_path / "mounts.toml"
    snapshot = tmp_path / "snapshot.json"
    for name in ("old", "next", "kept"):
        seed(tmp_path / name, {"file.bin": name.encode()})
    table = MountTable(snapshot, output_mount="old")
    table.add(MountDef("old", tmp_path / "old", "readwrite"))
    table.scan("old")
    table.add(MountDef("kept", tmp_path / "kept"), source="derived")
    table.scan("kept")
    old_digest = table.ref("mounts/old/file.bin").digest
    original_snapshot = snapshot.read_bytes()
    service = MountService(table, config, allow_changes=True, restart_for_changes=True)
    service.persist()

    async def scenario() -> None:
        client = await make_client(service)
        try:
            response = await client.post(
                "/api/mounts",
                json={
                    "id": "next",
                    "path": str(tmp_path / "next"),
                    "mode": "readwrite",
                    "kind": "media/model3d",
                },
            )
            assert response.status == 201
            added = await response.json()
            assert added["state"] == "restart-required"
            assert added["restartRequired"] is True
            assert (await client.get("/api/mounts/next/list")).status == 404
            (tmp_path / "next" / "pending.bin").write_bytes(b"pending submission")
            selected = service.settings_table.bind_name("pending.bin", "media/model3d")
            assert isinstance(selected, LocalAssetRef)
            assert selected.read_bytes() == b"pending submission"
            table.import_local_bindings(service.settings_table)
            assert table.resolve_local(selected.binding) is None
            submitting_resolver, _ = service.submission_assets("default")
            response = await client.put(
                "/api/mounts/projects/default",
                json={"mounts": ["next"], "outputMount": None},
            )
            assert response.status == 409
            assert snapshot.read_bytes() == original_snapshot
            assert (await client.delete("/api/mounts/old")).status == 409
            assert (await client.put("/api/mounts/output", json={"id": "next"})).status == 200
            response = await client.delete("/api/mounts/old")
            assert response.status == 200
            removed = await response.json()
            assert removed["restartRequired"] is True
            assert removed["pendingRemovals"] == ["old"]
            (tmp_path / "next" / "late.bin").write_bytes(b"overlapping submission")
            overlapping = submitting_resolver.bind_name("late.bin", "media/model3d")
            assert isinstance(overlapping, LocalAssetRef)
            assert (
                replace(overlapping, resolver=service.settings_table).read_bytes()
                == b"overlapping submission"
            )
            assert (
                replace(selected, resolver=service.settings_table).read_bytes()
                == b"pending submission"
            )
            assert table.resolve_local(selected.binding) is None
            listing = await (await client.get("/api/mounts")).json()
            assert listing["outputMount"] == "next"
            assert listing["activeOutputMount"] == "old"
            locations = await (await client.get("/api/mounts/locations")).json()
            assert {row["id"] for row in locations["mounts"]} == {"kept", "next"}
            assert {(row["id"], row["path"]) for row in locations["activeMounts"]} == {
                ("old", str(tmp_path / "old")),
                ("kept", str(tmp_path / "kept")),
            }
            response = await client.post(
                "/api/mounts", json={"id": "old", "path": str(tmp_path / "next")}
            )
            assert response.status == 409
            assert table.output_mount == "old"
            assert (
                MountSnapshotResolver(snapshot).resolve(old_digest) == tmp_path / "old" / "file.bin"
            )
            assert snapshot.read_bytes() == original_snapshot
            assert service.apply_pending_grants() == ("next",)
            assert table.get("old") is None
            assert table.output_mount == "next"
            (tmp_path / "next" / "after-apply.bin").write_bytes(b"submission after replacement")
            after_apply = submitting_resolver.bind_name("after-apply.bin", "media/model3d")
            assert isinstance(after_apply, LocalAssetRef)
            table.import_local_bindings(service.settings_table)
            resolver = MountSnapshotResolver(snapshot)
            assert resolver.resolve(old_digest) is None
            assert replace(selected, resolver=resolver).read_bytes() == b"pending submission"
            assert replace(overlapping, resolver=resolver).read_bytes() == b"overlapping submission"
            assert (
                replace(after_apply, resolver=resolver).read_bytes()
                == b"submission after replacement"
            )
            assert table.ref("mounts/kept/file.bin").read_bytes() == b"kept"
            assert resolver.resolve(digest_bytes(b"kept")) == tmp_path / "kept" / "file.bin"
            table.scan("next")
            assert table.ref("mounts/next/file.bin").digest == digest_bytes(b"next")
            assert MountSnapshotResolver(snapshot).resolve(digest_bytes(b"next")) == (
                tmp_path / "next" / "file.bin"
            )
            assert service.pending_changes() == {"restartRequired": False, "pendingRemovals": []}
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())
    assert [mount.id for mount in load_mounts(config)] == ["next"]
    assert (tmp_path / "old" / "file.bin").read_bytes() == b"old"


@pytest.mark.parametrize(
    "access_level", (None, "locked", "this-computer-only", "signed-in-people", "open")
)
def test_offline_folder_retry_retains_location_and_digest(
    tmp_path: Path, access_level: str | None
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    root = tmp_path / "mounted-network-share" / "Project A"
    detached = tmp_path / "detached-share"
    seed(root, {"source.bin": b"network source"})
    table = MountTable(tmp_path / "snapshot.json", index_root=tmp_path / "indexes")
    table.add(MountDef("network", root, kind="model/vae"))
    table.scan("network")
    digest = table.ref("mounts/network/source.bin").digest
    root.rename(detached)
    service = MountService(table, tmp_path / "mounts.toml", allow_changes=access_level is None)
    service.persist()

    async def scenario() -> None:
        if access_level is None:
            client = await make_client(service)
        else:
            app = create_app(
                make_engine,
                SCHEMAS,
                machine_access=MachineAccessPolicy(access_level),
                authenticator=StaticBearerAuthenticator(
                    {
                        "editor": Principal(
                            "editor",
                            {"local": frozenset({"assets:read", "assets:write"})},
                            kind="agent",
                        ),
                        "reader": Principal(
                            "reader", {"local": frozenset({"assets:read"})}, kind="agent"
                        ),
                    }
                ),
            )
            add_mount_routes(app, service)
            client = TestClient(TestServer(app), headers={"Authorization": "Bearer editor"})
            await client.start_server()
        try:
            if access_level is not None:
                response = await client.post(
                    "/api/mounts/network/retry", headers={"Authorization": "Bearer reader"}
                )
                assert response.status == 403
            response = await client.post("/api/mounts/network/retry")
            assert response.status == 202
            await wait_for_state(client, "network", "failed")
            response = await client.get("/api/mounts")
            (row,) = (await response.json())["mounts"]
            assert row.get("path") == (str(root) if access_level is None else None)
            assert row["state"] == "failed"
            assert not root.exists()
            assert table.resolve(digest) is None
            detached.rename(root)
            assert (await client.post("/api/mounts/network/retry")).status == 202
            await wait_for_state(client, "network", "ready")
            response = await client.get("/api/mounts/network/entries")
            (entry,) = (await response.json())["entries"]
            assert entry["digest"] == digest
            assert entry["virtualPath"] == "mounts/network/source.bin"
            assert (root / "source.bin").read_bytes() == b"network source"
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("helper", (False, True))
def test_resolve_path_catalogs_exact_current_bytes_without_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: bool
) -> None:
    import os

    from dinkster_server.projects import add_project_routes

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))

    root = tmp_path / "read-only-input"
    seed(root, {"indexed.txt": b"old bytes", "sibling.bin": b"keep sibling"})
    table = MountTable(tmp_path / "snapshot.json", index_root=tmp_path / "indexes")
    table.add(MountDef("input", root))
    table.scan("input")
    service = MountService(table, tmp_path / "mounts.toml")
    original_stat = (root / "indexed.txt").stat()
    (root / "indexed.txt").write_bytes(b"new bytes")
    os.utime(root / "indexed.txt", ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    seed(root, {"new.txt": b"uncataloged", "empty.txt": b""})
    original_names = {path.name for path in root.iterdir()}

    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS)
        if helper:
            add_project_routes(app, tmp_path / "library", engine_version="test")
        add_mount_routes(app, service)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/api/mounts/locations")
            assert (await response.json())["resolvePath"] is True
            for name, data in (
                ("indexed.txt", b"new bytes"),
                ("new.txt", b"uncataloged"),
                ("empty.txt", b""),
            ):
                before = (root / name).stat()
                response = await client.post(
                    "/api/mounts/resolve-path",
                    json={"path": str(root / name), "project": "default", "scope": "local"},
                )
                assert response.status == 200
                assert response.headers["Cache-Control"] == "no-store"
                assert await response.json() == {
                    "status": "resolved",
                    "asset": {
                        "digest": digest_bytes(data),
                        "name": name,
                        "size": len(data),
                        "mediaType": "text/plain",
                        "virtualPath": f"mounts/input/{name}",
                    },
                }
                assert str(root) not in await response.text()
                after = (root / name).stat()
                assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
                    before.st_ino,
                    before.st_size,
                    before.st_mtime_ns,
                )
                assert (root / name).read_bytes() == data
            assert {path.name for path in root.iterdir()} == original_names
            assert not (tmp_path / "vault").exists()
            assert not (tmp_path / "imports").exists()
            restored = MountSnapshotResolver(tmp_path / "snapshot.json")
            assert restored.resolve(digest_bytes(b"uncataloged")) == root / "new.txt"
            assert table.ref("mounts/input/sibling.bin").digest == digest_bytes(b"keep sibling")
            response = await client.get("/api/mounts/input/entries")
            assert {row["digest"] for row in (await response.json())["entries"]} == {
                digest_bytes(data) for data in (b"new bytes", b"keep sibling", b"uncataloged", b"")
            }
            if helper:
                index = tmp_path / "indexes" / "input.json"
                index.unlink()
                index.mkdir()
                response = await client.post(
                    "/api/mounts/resolve-path",
                    json={"path": str(root / "new.txt"), "project": "default", "scope": "local"},
                )
                assert response.status == 500
                assert await response.json() == {"error": "mount-resolution-failed"}
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "access_level", (None, "locked", "this-computer-only", "signed-in-people", "open")
)
def test_resolve_path_refusals_validation_and_scope(
    tmp_path: Path, access_level: str | None
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    root = tmp_path / "input"
    seed(root, {"source.txt": b"source"})
    seed(tmp_path / "outside", {"secret.txt": b"secret"})
    seed(root, {"partial.tmp": b"not complete", ".private.txt": b"hidden"})
    symlink_or_skip(root / "escape.txt", tmp_path / "outside" / "secret.txt")
    table = MountTable(index_root=tmp_path / "indexes")
    table.add(MountDef("input", root))
    table.scan("input")
    service = MountService(table)
    service.projects.update("excluded", [], available=("input",), output=None)

    async def scenario() -> None:
        app = create_app(
            make_engine,
            SCHEMAS,
            machine_access=MachineAccessPolicy(access_level) if access_level is not None else None,
            authenticator=StaticBearerAuthenticator(
                {
                    "operator": Principal(
                        "operator",
                        {
                            "local": frozenset(
                                {"assets:read", "settings:write"}
                                if access_level is None
                                else {"assets:read"}
                            )
                        },
                    )
                }
            ),
        )
        add_mount_routes(app, service)
        client = TestClient(TestServer(app), headers={"Authorization": "Bearer operator"})
        await client.start_server()
        try:
            valid = {"path": str(root / "source.txt"), "project": "default", "scope": "local"}
            revision = table.catalog_version
            response = await client.post("/api/mounts/resolve-path", json=valid)
            if access_level == "locked":
                assert response.status == 403
                assert table.catalog_version == revision
                assert (root / "source.txt").read_bytes() == b"source"
                return
            assert response.status == 200
            assert (await response.json())["asset"]["digest"] == digest_bytes(b"source")
            for path, project in (
                (root, "default"),
                (root / "missing.txt", "default"),
                (tmp_path / "outside" / "secret.txt", "default"),
                (root / "escape.txt", "default"),
                (root / "source.txt", "excluded"),
                (root / "partial.tmp", "default"),
                (root / ".private.txt", "default"),
            ):
                response = await client.post(
                    "/api/mounts/resolve-path",
                    json={"path": str(path), "project": project, "scope": "local"},
                )
                assert response.status == 200
                assert await response.json() == {"status": "refused", "reason": "not-resolvable"}
            for malformed in (
                {},
                [],
                {**valid, "extra": True},
                {**valid, "path": "relative.txt"},
                {**valid, "path": ""},
                {**valid, "path": "\0"},
                {**valid, "path": 42},
                {**valid, "project": "Bad Project"},
                {**valid, "scope": " "},
            ):
                response = await client.post("/api/mounts/resolve-path", json=malformed)
                assert response.status == 400
                assert await response.json() == {"error": "invalid-path-request"}
                assert str(tmp_path) not in await response.text()
            foreign_path = (
                "C:\\outside\\file.txt" if Path("/").is_absolute() else "/outside/file.txt"
            )
            response = await client.post(
                "/api/mounts/resolve-path", json={**valid, "path": foreign_path}
            )
            assert response.status == 200
            assert await response.json() == {"status": "refused", "reason": "not-resolvable"}
            response = await client.post("/api/mounts/resolve-path?extra=yes", json=valid)
            assert response.status == 400
            response = await client.post("/api/mounts/resolve-path", data="not json")
            assert response.status == 400
            response = await client.post(
                "/api/mounts/resolve-path", json={**valid, "scope": "ungranted"}
            )
            assert response.status == 403
            table.remove("input")
            response = await client.post("/api/mounts/resolve-path", json=valid)
            assert await response.json() == {"status": "refused", "reason": "not-resolvable"}
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("change", ("revoke", "exclude", "replace", "persistence"))
def test_resolve_path_rechecks_live_authority_and_reports_storage_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    import dinkster_assets.library as library_module

    root = tmp_path / "input"
    seed(root, {"source.txt": b"source"})
    table = MountTable(index_root=tmp_path / "indexes")
    table.add(MountDef("input", root))
    table.scan("input")
    service = MountService(table)
    entered, release = Event(), Event()

    def digest(path: Path):
        entered.set()
        assert release.wait(10)
        return real_digest_file_with_record(path)

    monkeypatch.setattr(library_module, "digest_file_with_record", digest)
    if change == "persistence":
        monkeypatch.setattr(LocalAssetLibrary, "_save_index", lambda *_: False)

    async def scenario() -> None:
        client = await make_client(service)
        pending = asyncio.ensure_future(
            client.post(
                "/api/mounts/resolve-path",
                json={"path": str(root / "source.txt"), "project": "default", "scope": "local"},
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            if change in ("revoke", "replace"):
                table.remove("input")
                if change == "replace":
                    table.add(MountDef("input", root))
            elif change == "exclude":
                service.projects.update("default", [], available=("input",), output=None)
            release.set()
            response = await pending
            assert response.status == (500 if change == "persistence" else 200)
            assert await response.json() == (
                {"error": "mount-resolution-failed"}
                if change == "persistence"
                else {"status": "refused", "reason": "not-resolvable"}
            )
            assert str(tmp_path) not in await response.text()
        finally:
            release.set()
            await pending
            await client.close()

    run_scenario(scenario())


def test_mounts_list_warm_cache_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    seed(root, {"a.safetensors": b"alpha", "nested/b.safetensors": b"bravo"})
    table = MountTable(tmp_path / "snapshot.json")
    table.add(MountDef("models", root, kind="model/diffusion"))
    table.scan("models")

    async def scenario() -> None:
        service = MountService(table, allow_changes=True)
        client = await make_client(service)
        try:
            first = await client.get("/api/mounts")
            assert first.status == 200
            first_body = await first.json()
            assert first_body["mounts"][0]["folderSize"]["files"] == 2
            assert first_body["mounts"][0]["kinds"] == ["model/diffusion"]

            scandir_calls = 0
            real_scandir = os.scandir

            def counting_scandir(path: int | str | os.PathLike[str]):
                nonlocal scandir_calls
                scandir_calls += 1
                return real_scandir(path)

            with monkeypatch.context() as patched:
                patched.setattr(os, "scandir", counting_scandir)
                if real_scandir in os.supports_fd:
                    patched.setattr(os, "supports_fd", os.supports_fd | {counting_scandir})
                warm = await client.get("/api/mounts")
                assert warm.status == 200
                assert await warm.json() == first_body
                if sys.platform == "linux":
                    assert scandir_calls == 0

            (root / "nested" / "c.safetensors").write_bytes(b"charlie")
            after_write = await client.get("/api/mounts")
            assert after_write.status == 200
            after_body = await after_write.json()
            assert after_body["mounts"][0]["folderSize"]["files"] == 3
            assert after_body["mounts"][0]["folderSize"]["bytes"] == 17

            other = tmp_path / "other"
            seed(other, {"photo.png": b"png"})
            added = await client.post("/api/mounts", json={"id": "other", "path": str(other)})
            assert added.status == 201
            after_add = await (await client.get("/api/mounts")).json()
            assert {row["id"] for row in after_add["mounts"]} == {"models", "other"}
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())


def test_project_folder_names_follow_renames_without_changing_mounts(tmp_path: Path) -> None:
    async def scenario() -> None:
        with LibraryClient(tmp_path / "library") as helper:
            legacy_id = "p-952187ef-32b1-4fad-85aa-0eb7f32d530e-input"
            legacy_path = tmp_path / "mp4-drop-check-2031" / "input"
            legacy_path.mkdir(parents=True)
            MountConfiguration.load(helper).save(
                (
                    MountDef("film-output", tmp_path / "other"),
                    MountDef(legacy_id, legacy_path),
                )
            )
            parent = tmp_path / "film"
            (parent / "input").mkdir(parents=True)
            helper.call("projects.register", id="film", name="KiryuAnims", filesFolder=str(parent))
            service = MountService(MountTable(), library=helper, allow_changes=True)
            client = await make_client(service)
            try:
                first = await (await client.get("/api/mounts?project=film")).json()
                rows = {row["id"]: row for row in first["mounts"]}
                assert rows["film-output-2"]["name"] == "KiryuAnims output"
                assert rows["film-input"]["name"] == "KiryuAnims input"
                assert "name" not in rows["film-output"]
                helper.call("projects.patch", id="film", revision=1, patch={"name": "Night shots"})
                renamed = await (await client.get("/api/mounts?project=film")).json()
                changed = {row["id"]: row for row in renamed["mounts"]}
                assert changed["film-output-2"]["name"] == "Night shots output"
                assert changed["film-input"]["name"] == "Night shots input"
                assert changed.keys() == rows.keys()
                assert renamed["outputMount"] == first["outputMount"] == "film-output-2"
                assert renamed["inputMount"] == first["inputMount"] == "film-input"
                assert service.table.get("film-output-2") == MountDef(
                    "film-output-2", parent / "output", "readwrite"
                )
                assert service.table.get("film-input") == MountDef(
                    "film-input", parent / "input", "readwrite"
                )
                preview = helper.call("projects.removal", id="film")
                folders = cast("list[dict[str, object]]", preview["folders"])
                assert {row["name"] for row in folders} == {
                    "Night shots input",
                    "Night shots output",
                }
                helper.call("projects.delete", id="film", revision=2)
                anonymous = tmp_path / "p-9f6ea9ef-237c-4c89-a41e-b5ef3fc028d6"
                helper.call(
                    "projects.register", id="deleted", name="Old name", filesFolder=str(anonymous)
                )
                helper.call("projects.delete", id="deleted", revision=1)
                orphaned = await (await client.get("/api/mounts/removal")).json()
                orphan_rows = {row["id"]: row for row in orphaned["folders"]}
                assert orphan_rows["film-input"].get("name") == "film input"
                assert orphan_rows["film-output-2"].get("name") == "film output"
                assert orphan_rows["deleted-input"].get("name") == "Deleted project input"
                assert orphan_rows["deleted-output"].get("name") == "Deleted project output"
                assert orphan_rows[legacy_id].get("name") == "mp4-drop-check-2031 input"
                assert orphan_rows["film-output"]["name"] == "film-output"
                for mount in ("film-input", "film-output-2", "deleted-input", "deleted-output"):
                    assert orphan_rows[mount]["usedBy"] == []
                assert orphan_rows[legacy_id]["createdByProject"] is None
                assert service.table.get("film-input") == MountDef(
                    "film-input", parent / "input", "readwrite"
                )
            finally:
                await service.close()
                await client.close()

    run_scenario(scenario())


def test_mount_entries_kind_prefix_filter(tmp_path: Path) -> None:
    diff_root = tmp_path / "diffusion"
    lora_root = tmp_path / "loras"
    img_root = tmp_path / "images"
    seed(diff_root, {"base.safetensors": b"d"})
    seed(lora_root, {"style.safetensors": b"l"})
    seed(img_root, {"photo.png": b"\x89PNG\r\n\x1a\n"})
    table = MountTable(tmp_path / "snapshot.json")
    table.add(MountDef("diffusion", diff_root, kind="model/diffusion"))
    table.add(MountDef("loras", lora_root, kind="model/lora"))
    table.add(MountDef("images", img_root))
    table.scan("diffusion")
    table.scan("loras")
    table.scan("images")

    async def scenario() -> None:
        service = MountService(table)
        client = await make_client(service)
        try:
            page1 = await client.get(
                "/api/mounts/entries", params={"kind": "model/*", "limit": "1"}
            )
            assert page1.status == 200
            body1 = await page1.json()
            assert body1["total"] == 2
            assert len(body1["entries"]) == 1
            assert "cursor" in body1

            page2 = await client.get(
                "/api/mounts/entries",
                params={"kind": "model/*", "limit": "1", "cursor": body1["cursor"]},
            )
            assert page2.status == 200
            body2 = await page2.json()
            assert body2["total"] == 2
            seen = {row["virtualPath"] for row in body1["entries"] + body2["entries"]}
            assert seen == {
                "mounts/diffusion/base.safetensors",
                "mounts/loras/style.safetensors",
            }

            mismatch = await client.get(
                "/api/mounts/entries",
                params={"kind": "model/diffusion", "limit": "1", "cursor": body1["cursor"]},
            )
            assert mismatch.status == 400

            for bad_kind in ("/*", "model/*/extra", "MODEL/*"):
                bad = await client.get("/api/mounts/entries", params={"kind": bad_kind})
                assert bad.status == 400
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())


def test_entries_cursor_stays_compact_across_many_mounts(tmp_path: Path) -> None:
    """Cursor binds the mount set by digest so pagination works past HTTP line limits."""
    table = MountTable(tmp_path / "snapshot.json")
    for idx in range(120):
        root = tmp_path / f"m-{idx:03d}"
        seed(root, {f"model_{idx:03d}.safetensors": f"payload-{idx}".encode()})
        table.add(MountDef(f"mount-library-folder-{idx:03d}", root, kind="model/lora"))
        table.scan(f"mount-library-folder-{idx:03d}")

    async def scenario() -> None:
        service = MountService(table)
        client = await make_client(service)
        try:
            page1 = await client.get(
                "/api/mounts/entries", params={"kind": "model/*", "limit": "50"}
            )
            assert page1.status == 200
            body1 = await page1.json()
            assert body1["total"] == 120
            assert len(body1["entries"]) == 50
            cursor = body1["cursor"]
            assert len(cursor) < 1024

            page2 = await client.get(
                "/api/mounts/entries",
                params={"kind": "model/*", "limit": "50", "cursor": cursor},
            )
            assert page2.status == 200
            body2 = await page2.json()
            assert len(body2["entries"]) == 50
            assert len(body2["cursor"]) < 1024

            page3 = await client.get(
                "/api/mounts/entries",
                params={"kind": "model/*", "limit": "50", "cursor": body2["cursor"]},
            )
            assert page3.status == 200
            body3 = await page3.json()
            assert len(body3["entries"]) == 20
            assert "cursor" not in body3
            all_paths = {
                row["virtualPath"] for row in body1["entries"] + body2["entries"] + body3["entries"]
            }
            assert len(all_paths) == 120
        finally:
            await service.close()
            await client.close()

    run_scenario(scenario())
