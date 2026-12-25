"""Source-named selections use only live, exact-kind directory grants."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from dinkster_api.v1 import (
    AssetError,
    AssetRef,
    LocalAssetRef,
    asset_selection_names,
    resolve_asset_selection,
)
from dinkster_assets import digest_bytes

from tests.platform_support import symlink_or_skip


@pytest.mark.parametrize("indexed", [False, True])
def test_hidden_vae_picker_and_worker_refuse_only_selected_project(
    tmp_path: Path, indexed: bool
) -> None:
    from dinkster_assets import MountDef, MountSnapshotResolver, MountTable
    from dinkster_assets.model import ModelHidden, model_visibility_ids
    from dinkster_values.asset_folders import AssetFolderContext, use_asset_folders

    root = tmp_path / "vae"
    root.mkdir()
    selected = root / "hidden.safetensors"
    selected.write_bytes(b"hidden VAE")
    (root / "same.safetensors").write_bytes(b"hidden VAE")
    (root / "visible.safetensors").write_bytes(b"visible VAE")
    snapshot = tmp_path / "snapshot.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes")
    table.add(MountDef("vae", root, kind="model/vae"))
    if indexed:
        table.scan("vae")
    ref = table.bind_name(selected.name, "model/vae")
    assert isinstance(ref, AssetRef if indexed else LocalAssetRef)
    assert ref is not None
    context = AssetFolderContext(
        ("vae",),
        hidden_models=model_visibility_ids(
            selected, ref.digest if isinstance(ref, AssetRef) else ""
        ),
    )
    table.scan("vae")
    env = {"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
    with use_asset_folders(context):
        expected = (
            ("visible.safetensors", "pixel_space")
            if indexed
            else ("same.safetensors", "visible.safetensors", "pixel_space")
        )
        assert asset_selection_names("model/vae", env=env) == expected
        with pytest.raises(ModelHidden):
            resolve_asset_selection("model/vae", selected.name, env=env)
        worker = MountSnapshotResolver(snapshot)
        with pytest.raises(ModelHidden):
            worker.bind_relative_file("model/vae", root, selected.name)
        from dinkster_assets.fetch import ChainResolver

        explicit = AssetRef(
            digest_bytes(b"hidden VAE"),
            selected.name,
            len(b"hidden VAE"),
            virtual_path="mounts/vae/hidden.safetensors",
            resolver=ChainResolver(worker),
        )
        with pytest.raises(ModelHidden):
            explicit.read_bytes()
        if not indexed:
            visible = worker.bind_relative_file("model/vae", root, "same.safetensors")
            assert visible.read_bytes() == b"hidden VAE"
    with use_asset_folders(AssetFolderContext(())):
        with pytest.raises(AssetError, match="not granted"):
            worker.bind_relative_file("model/vae", root, "same.safetensors")
    with use_asset_folders(AssetFolderContext(("vae",))):
        assert selected.name in asset_selection_names("model/vae", env=env)
        assert ref.read_bytes() == b"hidden VAE"


def test_indexed_embedding_names_follow_directory_grants_and_containment(tmp_path: Path) -> None:
    from dinkster_assets import MountDef, MountTable
    from dinkster_assets.integrity import digest_file_with_record
    from dinkster_assets.model import model_visibility_ids
    from dinkster_assets.mounts import ModelFileSelection
    from dinkster_values.asset_folders import AssetFolderContext, use_asset_folders

    first, second = tmp_path / "first", tmp_path / "second"
    inside = seed(first, "nested/a.pt", b"inside")
    seed(first, "same.safetensors", b"first")
    seed(second, "b.bin", b"second")
    seed(second, "same.safetensors", b"duplicate name")
    seed(first, "readme.txt")
    other = seed(tmp_path / "other", "not-an-embedding.pt")
    outside = seed(tmp_path, "outside.pt", b"outside")
    symlink_or_skip(first / "escape.pt", outside)
    symlink_or_skip(first / "internal.pt", inside)
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes")
    for mount_id, root, kind, priority in (
        ("first", first, "model/embedding", 5),
        ("second", second, "model/embedding", 0),
        ("other", other.parent, "model/checkpoint", 0),
    ):
        table.add(MountDef(mount_id, root, kind=kind, priority=priority))
        table.scan(mount_id)
    digest, verification = digest_file_with_record(outside)
    assert verification is not None
    table.set_model_file_selections(
        (
            ModelFileSelection(
                "first",
                first,
                "model/embedding",
                tmp_path,
                "outside.pt",
                AssetRef(
                    digest,
                    "alias-only.pt",
                    outside.stat().st_size,
                    virtual_path="model-files/first/outside.pt",
                ),
                verification,
                ("another-alias.pt",),
            ),
        )
    )
    env = {"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
    assert asset_selection_names("model/embedding", env=env) == (
        "b.bin",
        "same.safetensors",
        "internal.pt",
        "nested/a.pt",
    )
    with use_asset_folders(AssetFolderContext(("first", "second"))):
        assert asset_selection_names("model/embedding", env=env) == (
            "internal.pt",
            "nested/a.pt",
            "same.safetensors",
            "b.bin",
        )
    with use_asset_folders(AssetFolderContext(("first",))):
        assert asset_selection_names("model/embedding", env=env) == (
            "internal.pt",
            "nested/a.pt",
            "same.safetensors",
        )
    ref = table.ref("mounts/first/nested/a.pt")
    with use_asset_folders(
        AssetFolderContext(
            ("first",),
            hidden_models=model_visibility_ids(inside, ref.digest),
        )
    ):
        assert asset_selection_names("model/embedding", env=env) == ("same.safetensors",)
    inside.unlink()
    inside.symlink_to(outside)
    with use_asset_folders(AssetFolderContext(("first",))):
        assert asset_selection_names("model/embedding", env=env) == ("same.safetensors",)
    table.remove("first")
    with use_asset_folders(AssetFolderContext(("first",))):
        assert asset_selection_names("model/embedding", env=env) == ()


def test_cold_embedding_names_read_only_the_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster_assets import MountDef, MountTable, integrity

    root = tmp_path / "embeddings"
    seed(root, "nested/known.pt")
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes")
    table.add(MountDef("embeddings", root, kind="model/embedding"))
    table.scan("embeddings")
    seed(root, "not-indexed.pt")

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("cold completion read walked directories or hashed file contents")

    monkeypatch.setattr(Path, "rglob", forbidden)
    monkeypatch.setattr(os, "walk", forbidden)
    monkeypatch.setattr(os, "scandir", forbidden)
    monkeypatch.setattr(integrity, "new_hasher", forbidden)
    env = {"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
    assert asset_selection_names("model/embedding", env=env) == ("nested/known.pt",)
    assert asset_selection_names("model/embedding", env={}) == ()
    data = json.loads(snapshot.read_text())
    Path(data["mounts"][0]["index"]).unlink()
    assert asset_selection_names("model/embedding", env=env) == ()


def grants(tmp_path: Path, *rows: tuple[str, Path]) -> dict[str, str]:
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [
                    {
                        "id": f"grant-{i}",
                        "kind": kind,
                        "root": str(root),
                        "index": str(root / "missing-index.json"),
                        "priority": i,
                    }
                    for i, (kind, root) in enumerate(rows)
                ]
            }
        )
    )
    return {"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}


def seed(root: Path, name: str, data: bytes = b"fixture") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("change", ("replace", "revoke"))
def test_indexed_selection_uses_existing_identity_and_live_authority(
    tmp_path: Path, change: str
) -> None:
    from dinkster_assets import MountDef, MountTable

    root = tmp_path / "vae"
    path = seed(root, "nested/tiny.safetensors", b"first-value")
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot)
    table.add(MountDef(id="vae", path=root), kind="model/vae")
    table.scan("vae")
    env = {"DINKSTER_MOUNTS_SNAPSHOT": str(snapshot)}
    selected = resolve_asset_selection("model/vae", "nested/tiny.safetensors", env=env)
    assert isinstance(selected, AssetRef)
    assert selected.digest == digest_bytes(b"first-value")
    assert selected.virtual_path == "mounts/vae/nested/tiny.safetensors"
    assert selected.read_bytes() == b"first-value"
    if change == "replace":
        stat = path.stat()
        path.unlink()
        path.write_bytes(b"other-value")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    else:
        table.remove("vae")
    with pytest.raises(AssetError):
        selected.read_bytes()


def test_vae_pairs_stay_in_one_root_and_file_refs_revalidate_grants(tmp_path: Path) -> None:
    first, second, vaes = tmp_path / "first", tmp_path / "second", tmp_path / "vaes"
    seed(first, "taesd_encoder.safetensors", b"encoder")
    seed(second, "taesd_decoder.safetensors", b"decoder")
    seed(first, "taef2_encoder.safetensors")
    seed(first, "taef2_decoder.safetensors")
    seed(first, "taehv.safetensors")
    seed(first, "nested/taesdxl_encoder.safetensors")
    seed(first, "nested/taesdxl_decoder.safetensors")
    seed(vaes, "nested/real.safetensors")
    env = grants(
        tmp_path, ("model/vae-approx", first), ("model/vae-approx", second), ("model/vae", vaes)
    )
    assert asset_selection_names("model/vae", env=env) == (
        "nested/real.safetensors",
        "taehv.safetensors",
        "taef2",
        "pixel_space",
    )
    assert resolve_asset_selection("model/vae", "pixel_space", env=env) is None
    with pytest.raises(AssetError):
        resolve_asset_selection("model/vae", "taesd", env=env)
    seed(first, "taesd_decoder.safetensors", b"first-decoder")
    pair = resolve_asset_selection("model/vae", "taesd", env=env)
    assert isinstance(pair, tuple)
    assert all(isinstance(member, LocalAssetRef) for member in pair)
    assert [member.read_bytes() for member in pair] == [b"encoder", b"first-decoder"]
    file = resolve_asset_selection("model/vae", "nested/real.safetensors", env=env)
    assert isinstance(file, LocalAssetRef)
    assert file.local_path() == vaes / "nested/real.safetensors"
    grants(tmp_path, ("model/checkpoint", first))
    for ref in (*pair, file):
        with pytest.raises(AssetError):
            ref.local_path()
    assert asset_selection_names("model/vae", env=env) == ("pixel_space",)


def test_video_vae_names_follow_exact_source_category_routing(tmp_path: Path) -> None:
    ordinary, approx, fallback = tmp_path / "vae", tmp_path / "approx", tmp_path / "fallback"
    seed(ordinary, "taehv.safetensors", b"ordinary collision")
    seed(approx, "taehv.safetensors", b"preferred video")
    seed(fallback, "taehv.safetensors", b"fallback video")
    seed(approx, "taehv_custom.safetensors", b"prefix only")
    env = grants(
        tmp_path,
        ("model/vae", ordinary),
        ("model/vae-approx", approx),
        ("model/vae-approx", fallback),
    )
    selected = resolve_asset_selection("model/vae", "taehv.safetensors", env=env)
    assert isinstance(selected, LocalAssetRef)
    assert selected.read_bytes() == b"preferred video"
    assert "taehv_custom.safetensors" in asset_selection_names("model/vae", env=env)
    with pytest.raises(AssetError, match="not granted"):
        resolve_asset_selection("model/vae", "taehv_custom.safetensors", env=env)
    seed(ordinary, "taehv_custom.safetensors", b"ordinary prefix")
    selected = resolve_asset_selection("model/vae", "taehv_custom.safetensors", env=env)
    assert isinstance(selected, LocalAssetRef)
    assert selected.read_bytes() == b"ordinary prefix"
    grants(tmp_path, ("model/vae", ordinary))
    with pytest.raises(AssetError, match="not granted"):
        resolve_asset_selection("model/vae", "taehv.safetensors", env=env)


@pytest.mark.parametrize("name", ["../outside", "/outside", "C:/outside", "a\\b", "a/../b", "a//b"])
def test_unsafe_selection_names_never_open_files(tmp_path: Path, name: str) -> None:
    env = grants(tmp_path, ("model/diffusers", tmp_path))
    with pytest.raises(AssetError):
        resolve_asset_selection("model/diffusers", name, env=env)


def test_no_filesystem_or_library_fallback_and_changed_bytes_fail_closed(tmp_path: Path) -> None:
    path = seed(tmp_path / "vae", "real.safetensors", b"first")
    env = {"DINKSTER_ASSET_ROOT": str(path.parent), "DINKSTER_ASSET_VAULT": str(path.parent)}
    assert asset_selection_names("model/vae", env=env) == ("pixel_space",)
    assert asset_selection_names("directory/input", env=env) == ()
    with pytest.raises(AssetError):
        asset_selection_names("model/checkpoint", env=env)
    env = grants(tmp_path, ("model/vae", path.parent))
    ref = resolve_asset_selection("model/vae", path.name, env=env)
    assert isinstance(ref, LocalAssetRef)
    path.write_bytes(b"other")
    with pytest.raises(AssetError):
        ref.read_bytes()


@pytest.mark.skipif(os.name != "nt", reason="Windows native file sharing")
def test_local_selection_refuses_active_writers_and_excludes_writes_until_close(
    tmp_path: Path,
) -> None:
    path = seed(tmp_path / "vae", "real.safetensors", b"first")
    env = grants(tmp_path, ("model/vae", path.parent))
    selected = resolve_asset_selection("model/vae", path.name, env=env)
    assert isinstance(selected, LocalAssetRef)
    with path.open("r+b") as writer:
        stat = path.stat()
        for data in (b"other", b"third"):
            writer.seek(0)
            writer.write(data)
            writer.flush()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            with pytest.raises(AssetError, match="file is open for writing") as binding_error:
                resolve_asset_selection("model/vae", path.name, env=env)
            assert path.name in str(binding_error.value)
            assert "close" in str(binding_error.value)
            with pytest.raises(AssetError, match="file is open for writing") as read_error:
                selected.read_bytes()
            assert path.name in str(read_error.value)
    current = resolve_asset_selection("model/vae", path.name, env=env)
    assert isinstance(current, LocalAssetRef)
    with current.open() as reader:
        with pytest.raises(OSError):
            with path.open("r+b"):
                pass
        with pytest.raises(OSError):
            path.rename(path.with_suffix(".moved"))
        with pytest.raises(OSError):
            path.unlink()
        assert reader.read() == b"third"
    path.write_bytes(b"after")
    with pytest.raises(AssetError):
        current.read_bytes()
    moved = path.rename(path.with_suffix(".moved"))
    moved.unlink()


@pytest.mark.skipif(os.name != "nt", reason="Windows native file revisions")
def test_same_stat_rewrite_invalidates_local_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import model, mounts

    path = seed(tmp_path / "vae", "real.safetensors", b"first")
    stat = path.stat()
    signature = model.local_file_signature
    monkeypatch.setattr(
        model, "local_file_signature", lambda _stat, source: signature(stat, source)
    )
    monkeypatch.setattr(mounts, "local_file_signature", model.local_file_signature)
    env = grants(tmp_path, ("model/vae", path.parent))
    ref = resolve_asset_selection("model/vae", path.name, env=env)
    assert isinstance(ref, LocalAssetRef)
    assert ref.read_bytes() == b"first"
    path.write_bytes(b"other")
    with pytest.raises(AssetError):
        ref.read_bytes()


@pytest.mark.parametrize("verified", [False, True])
def test_existing_file_refs_keep_verification_and_require_live_exact_grants(
    tmp_path: Path, verified: bool
) -> None:
    path = seed(tmp_path / "vae", "real.safetensors", b"weights")
    env = grants(tmp_path, ("model/vae", path.parent))
    local = resolve_asset_selection("model/vae", path.name, env=env)
    assert isinstance(local, LocalAssetRef)

    class Resolver:
        def resolve(self, digest: str) -> Path | None:
            return path if digest == digest_bytes(b"weights") else None

    ref = (
        AssetRef(digest_bytes(b"weights"), path.name, 7, resolver=Resolver()) if verified else local
    )
    assert resolve_asset_selection("model/vae", ref, env=env) is ref
    assert ref.read_bytes() == b"weights"
    assert ("digest" in ref.to_wire()) is verified
    with pytest.raises(AssetError):
        resolve_asset_selection("model/diffusers", ref, env=env)
    shadow = seed(tmp_path / "higher-priority", path.name, b"other-weights")
    grants(tmp_path, ("model/vae", shadow.parent), ("model/vae", path.parent))
    assert resolve_asset_selection("model/vae", ref, env=env) is ref
    grants(tmp_path, ("model/checkpoint", path.parent))
    with pytest.raises(AssetError):
        resolve_asset_selection("model/vae", ref, env=env)


def test_directory_selection_rejects_links_outside_subtree_and_cycles(tmp_path: Path) -> None:
    root, outside = tmp_path / "grant", tmp_path / "outside"
    seed(root, "model/model_index.json")
    seed(root, "sibling/weights.bin")
    seed(outside, "model_index.json")
    symlink_or_skip(root / "escape", outside, target_is_directory=True)
    env = grants(tmp_path, ("model/diffusers", root))
    assert "escape" not in asset_selection_names("model/diffusers", env=env)
    symlink_or_skip(root / "model" / "weights.bin", root / "sibling/weights.bin")
    with pytest.raises(AssetError):
        resolve_asset_selection("model/diffusers", "model", env=env)
    (root / "model" / "weights.bin").unlink()
    symlink_or_skip(root / "model" / "cycle", root / "model", target_is_directory=True)
    with pytest.raises(AssetError):
        resolve_asset_selection("model/diffusers", "model", env=env)
