"""Discovery and acquisition consume the publishers' existing manifest formats."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import zipfile
from datetime import UTC, datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from platform import machine
from types import SimpleNamespace
from typing import cast

import pytest
import zstandard
from dinkster_registry import LockedPack, Lockfile, build_artifact
from dinkster_store import object_path, pack_archive_path
from dinkster_supervisor import environment_artifacts
from dinkster_supervisor.environment_artifacts import (
    acquire,
    acquire_pack_locks,
    acquire_sources,
    discover,
    runtime_inputs,
)
from dinkster_supervisor.environment_channels import write_channel
from dinkster_supervisor.environment_custom import custom_selection
from dinkster_supervisor.environment_downloads import DownloadError
from dinkster_supervisor.environment_state import EnvironmentError, content_digest
from test_environment_generations import _standalone_tree

from dinkster.generation_packs import stage_generation_packs
from tests.fixtures.environments.build import channel_json as _channel_json
from tests.fixtures.environments.build import read_channel

pytestmark = pytest.mark.usefixtures("signed_channels")


def _json(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def _artifact(name: str, data: bytes, *, key: str = "name") -> dict:
    return {key: name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _wheel_payload(name: str, version: str, requirement: str) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(
            f"{name}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            f"Requires-Dist: {requirement}\n",
        )
    return output.getvalue()


def _mirror(
    root: Path,
    *,
    protocol: int = 11,
    engine_protocol: int = 11,
    base_protocols: list[int] | None = None,
    damaged_archive: bool = False,
    variant: str = "fixture-cpu",
    target: tuple[str, str] | None = None,
    source_wheel: bool = False,
) -> tuple[dict, dict, dict]:
    root.mkdir(parents=True)
    system, arch = target or (
        "windows" if os.name == "nt" else "macos" if sys.platform == "darwin" else "linux",
        {"amd64": "x86_64", "aarch64": "arm64"}.get(machine().lower(), machine().lower()),
    )
    python = "python/python.exe" if system == "windows" else "python/bin/python3"
    base_wheel = b"base wheel bytes; execution is covered by generation tests"
    wheel = {
        **_artifact("fixture_base-1.0-py3-none-any.whl", base_wheel, key="filename"),
        "name": "fixture-base",
        "version": "1.0",
        "lockedVersion": "1.0",
        "index": "https://pypi.org/simple",
        "url": "https://example.org/fixture_base-1.0-py3-none-any.whl",
        "verification": "lock",
    }
    if source_wheel:
        wheel["url"] = "https://example.org/fixture_base-1.0.tar.gz"
        wheel["source"] = {
            **_artifact("fixture_base-1.0.tar.gz", b"source archive", key="filename"),
            "url": wheel["url"],
            "build-constraints": ["setuptools==82.0.0"],
            "environment": {"SOURCE_DATE_EPOCH": "315532800"},
        }
    interpreter = {
        **_artifact("interpreter.tar.gz", b"unused source archive", key="filename"),
        "release": "fixture",
        "url": "https://example.org/interpreter.tar.gz",
        "executable": python,
    }
    base = {
        "format": "dinkster.base/1",
        "variant": variant,
        "platform": {"os": system, "arch": arch},
        "python": "3.14.10",
        "interpreter": interpreter,
        "wheels": [wheel],
        "replaces": ["fixture-base", "nvidia-cublas"],
        "workerProtocol": protocol,
        "nvidia": None,
        "archive": {"format": "tar+zstd"},
    }
    base_id = hashlib.sha256(_json(base)).hexdigest()
    tree = root / "fixture-tree"
    _standalone_tree(tree / "python")
    (tree / "wheels").mkdir()
    (tree / "wheels" / wheel["filename"]).write_bytes(b"wrong" if damaged_archive else base_wheel)
    compressed = io.BytesIO()
    with zstandard.ZstdCompressor().stream_writer(compressed, closefd=False) as encoded:
        with tarfile.open(fileobj=encoded, mode="w|", dereference=False) as archive:
            archive.add(tree / "python", "python")
            archive.add(tree / "wheels", "wheels")
    data = compressed.getvalue()
    shutil.rmtree(tree)
    base_path = root / f"base/{variant}/{base_id}"
    base_path.mkdir(parents=True)
    parts = (data[: len(data) // 2], data[len(data) // 2 :])
    base["archive"]["parts"] = []
    for index, part in enumerate(parts, 1):
        name = f"base.tar.zst.{index:03}"
        (base_path / name).write_bytes(part)
        base["archive"]["parts"].append(_artifact(name, part, key="filename"))
    base["id"], base["signature"] = "sha256:" + base_id, None
    (base_path / "manifest.json").write_bytes(_json(base) + b"\n")
    engine_wheel = b"engine wheel bytes"
    constraints = (
        "fixture-base==1.0 --hash=sha256:" + "a" * 64 + "\n"
        "nvidia-cublas==13.0 --hash=sha256:" + "c" * 64 + "\n"
        "fixture-engine==2.0 --hash=sha256:" + hashlib.sha256(engine_wheel).hexdigest() + "\n"
    ).encode("ascii")
    engine = {
        "format": "dinkster.engine/1",
        "repository": "Kosinkadink/Dinkster",
        "tag": "main-" + "d" * 40,
        "commit": "d" * 40,
        "version": "0.4.0.dev1",
        "workerProtocol": engine_protocol,
        **({"baseWorkerProtocols": base_protocols} if base_protocols is not None else {}),
        "artifacts": [
            _artifact("constraints.txt", constraints),
            _artifact("fixture_engine-2.0-py3-none-any.whl", engine_wheel),
        ],
    }
    engine_data = _json(engine) + b"\n"
    release = hashlib.sha256(engine_data).hexdigest()
    engine_path = root / f"engine/{release}"
    engine_path.mkdir(parents=True)
    (engine_path / "release-manifest.json").write_bytes(engine_data)
    (engine_path / "constraints.txt").write_bytes(constraints)
    (engine_path / "fixture_engine-2.0-py3-none-any.whl").write_bytes(engine_wheel)
    channel = {
        "format": "dinkster.channel/1",
        "engine": {
            "version": engine["version"],
            "release": "sha256:" + release,
            "locations": [{"type": "mirror", "path": f"engine/{release}/release-manifest.json"}],
        },
        "base": {
            variant: {
                "id": base["id"],
                "locations": [
                    {"type": "mirror", "path": f"base/{variant}/{base_id}/manifest.json"}
                ],
            }
        },
        "minimumDesktopVersion": "0.2.0",
        "signature": None,
    }
    (root / "channels").mkdir()
    for name in ("stable", "nightly"):
        (root / f"channels/{name}.json").write_bytes(_channel_json(channel, name))
    channel.pop("signature")
    return base, engine, channel


def _release_sources(
    mirror: Path, *, dependency_locks: dict[str, bytes] | None = None
) -> tuple[Path, dict[str, bytes]]:
    channel_path = mirror / "channels/nightly.json"
    channel = read_channel(channel_path)
    previous = mirror / "engine" / channel["engine"]["release"][7:]
    engine = json.loads((previous / "release-manifest.json").read_bytes())
    entries, payloads = [], {}
    for name in ("first-pack", "second-pack"):
        source = mirror / name
        source.mkdir()
        (source / "dinkster-pack.toml").write_text(
            f'[pack]\nname = "{name}"\npublisher = "dinkster"\n'
            f'namespaces = ["{name}"]\n[pack.entry]\nnodes = "nodes:NODES"\n'
        )
        (source / "nodes.py").write_text(f'VALUE = "{name}"\n')
        archive = mirror / f"{name}-1.0.zip"
        identity = build_artifact(source, archive)
        entries.append(LockedPack(name, "1.0", identity, "dinkster", (name,)))
        payloads[archive.name] = archive.read_bytes()
    payloads["official-packs.lock"] = (Lockfile.of(entries).record_json() + "\n").encode()
    payloads.update(dependency_locks or {})
    engine["artifacts"].extend(_artifact(name, data) for name, data in payloads.items())
    data = _json(engine) + b"\n"
    identity = hashlib.sha256(data).hexdigest()
    release = mirror / "engine" / identity
    shutil.copytree(previous, release)
    (release / "release-manifest.json").write_bytes(data)
    for name, payload in payloads.items():
        (release / name).write_bytes(payload)
    channel["engine"]["release"] = "sha256:" + identity
    channel["engine"]["locations"] = [
        {"type": "mirror", "path": f"engine/{identity}/release-manifest.json"}
    ]
    channel_path.write_bytes(_channel_json(channel))
    return release, payloads


def test_acquires_only_selected_variant_dependency_locks(tmp_path: Path):
    from dinkster_workers.pack_lock import PackLock

    mirror, store = tmp_path / "mirror", tmp_path / "store"
    _mirror(mirror)
    payloads = {}
    for pack, variant in (
        ("first-pack", "fixture-cpu"),
        ("second-pack", "fixture-cpu"),
        ("first-pack", "win-cpu"),
    ):
        path = tmp_path / f"{pack}-0.4.0.dev1-{variant}.pack-lock.json"
        PackLock(pack, variant, ">=3.12", (), (), ()).write(path)
        payloads[path.name] = path.read_bytes()
    release, _ = _release_sources(mirror, dependency_locks=payloads)
    (release / "first-pack-0.4.0.dev1-win-cpu.pack-lock.json").write_bytes(b"unselected corruption")
    catalog = discover((str(mirror),), "nightly")
    acquired = acquire_pack_locks(catalog, "fixture-cpu", store)
    assert {path.name for path in acquired} == {
        "first-pack-0.4.0.dev1-fixture-cpu.pack-lock.json",
        "second-pack-0.4.0.dev1-fixture-cpu.pack-lock.json",
    }
    for path in acquired:
        assert path.read_bytes() == payloads[path.name]
        assert PackLock.read(path).packages == ()
    assert not list(store.rglob("*win-cpu.pack-lock.json"))
    acquired[0].write_bytes(b"damaged cache")
    acquire_pack_locks(catalog, "fixture-cpu", store)
    assert acquired[0].read_bytes() == payloads[acquired[0].name]
    (release / acquired[0].name).write_bytes(b"damaged selected release")
    with pytest.raises(DownloadError):
        acquire_pack_locks(catalog, "fixture-cpu", tmp_path / "fresh-store")


def test_acquires_release_sources_into_the_existing_artifact_identity_cache(tmp_path: Path):
    acquired_date = datetime.now(UTC).date().isoformat()
    mirror, store = tmp_path / "mirror", tmp_path / "store"
    _mirror(mirror)
    release, payloads = _release_sources(mirror)
    catalog = discover((str(mirror),), "nightly")
    with pytest.raises(EnvironmentError, match="intact cached release source"):
        acquire_sources(catalog, store, download=False)
    assert not store.exists()
    acquired = acquire_sources(catalog, store)
    assert acquired is not None
    lock, artifacts = acquired
    assert lock.read_bytes() == payloads["official-packs.lock"]
    entries = Lockfile.from_record_json(lock.read_text()).packs
    assert len(entries) == 2
    assert acquire_sources(catalog, store, download=False) == acquired
    for entry in entries:
        cached = pack_archive_path(artifacts, entry.artifact_digest)
        assert cached == artifacts / entry.pack / f"{acquired_date}-1.0" / "pack.zip"
        assert cached.read_bytes() == payloads[f"{entry.pack}-1.0.zip"]
        cached.write_bytes(b"damaged cache")
    with pytest.raises(EnvironmentError, match="intact cached release source"):
        acquire_sources(catalog, store, download=False)
    for entry in entries:
        cached = pack_archive_path(artifacts, entry.artifact_digest)
        assert cached.read_bytes() == b"damaged cache"
    acquire_sources(catalog, store)
    for entry in entries:
        cached = pack_archive_path(artifacts, entry.artifact_digest)
        assert cached.read_bytes() == payloads[f"{entry.pack}-1.0.zip"]
    target = tmp_path / "target"
    target.mkdir()
    stage_generation_packs(
        target,
        Lockfile.from_record_json(lock.read_text()),
        {entry.pack: pack_archive_path(artifacts, entry.artifact_digest) for entry in entries},
    )
    assert (target / "dinkster.lock").read_bytes() == payloads["official-packs.lock"]
    for entry in entries:
        assert (
            target / "pack-sources" / entry.pack / "nodes.py"
        ).read_text() == f'VALUE = "{entry.pack}"\n'
    (release / "first-pack-1.0.zip").write_bytes(b"damaged release")
    with pytest.raises(DownloadError, match="could not be downloaded"):
        acquire_sources(catalog, tmp_path / "fresh-store")
    assert not list((tmp_path / "fresh-store").rglob("*.zip"))


@pytest.mark.parametrize("channel_name", ["stable", "nightly"])
def test_signed_discovery_authenticates_mirrors_and_preserves_original_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, channel_name: str
):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_supervisor import environment_channel_signatures as signatures

    mirror, store = tmp_path / "mirror", tmp_path / "store"
    _, engine, document = _mirror(mirror)
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes_raw()
    keys = {"sha256:" + hashlib.sha256(public).hexdigest(): public}
    monkeypatch.setattr(signatures, "CHANNEL_KEYS", keys)
    path = mirror / f"channels/{channel_name}.json"
    envelope = signatures.sign_channel(document, channel_name, key)
    path.write_bytes(envelope)
    origin = "https://independent-mirror.example"
    read = environment_artifacts.read_metadata

    def independent(root: str, name: str) -> bytes:
        if root == origin or root.startswith(origin + "/"):
            root = str(mirror) + root[len(origin) :]
        return read(root, name)

    with monkeypatch.context() as patch:
        patch.setattr(environment_artifacts, "read_metadata", independent)
        catalog = discover((origin,), channel_name)
        assert catalog.engine == engine
        assert catalog.channel_envelope == envelope
        assert catalog.engine_sources[0].startswith(origin + "/engine/")
        for invalid in (
            _json(document),
            envelope.replace(
                b'"minimumDesktopVersion":"0.2.0"', b'"minimumDesktopVersion":"9.0.0"'
            ),
            signatures.sign_channel(document, channel_name, Ed25519PrivateKey.generate()),
            signatures.sign_channel(
                document, "stable" if channel_name == "nightly" else "nightly", key
            ),
        ):
            assert invalid != envelope
            path.write_bytes(invalid)
            with pytest.raises(EnvironmentError, match="no mirror"):
                discover((origin,), channel_name)

    path.write_bytes(envelope)
    catalog = discover((str(mirror),), channel_name)
    # Selection documents may change; only the original producer statement is cached.
    catalog.document["minimumDesktopVersion"] = "99.0.0"
    acquire(catalog, "fixture-cpu", store)
    [cached] = (store / "metadata" / "channels").rglob(f"{channel_name}.json")
    assert cached.read_bytes() == envelope
    offline = discover((str(mirror),), channel_name, store=store, offline=True)
    assert offline.cached_channel
    assert offline.channel_envelope == envelope
    assert offline.document["minimumDesktopVersion"] == "0.2.0"
    assert offline.engine == engine
    cached.write_bytes(_json(offline.document))
    with pytest.raises(EnvironmentError, match="offline channel metadata"):
        discover((str(mirror),), channel_name, store=store, offline=True)


@pytest.mark.parametrize("channel_name", ["stable", "nightly"])
def test_discovers_intact_manifests_without_creating_cache_then_acquires_exact_bytes(
    tmp_path: Path,
    channel_name: str,
):
    mirror, store = tmp_path / "mirror", tmp_path / "data"
    base, engine, channel = _mirror(mirror)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    with pytest.raises(EnvironmentError, match="channel must be stable or nightly"):
        discover((str(mirror),), "main")
    catalog = discover((str(mirror),), channel_name)
    assert catalog.document == dict(channel, channel=channel_name)
    assert catalog.engine == engine
    assert catalog.variants() == [
        {
            "variant": "fixture-cpu",
            "base": base["id"],
            "manifest": base,
            "downloadBytes": sum(row["size"] for row in base["archive"]["parts"]),
        }
    ]
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before
    constraints = acquire(catalog, "fixture-cpu", store)
    assert "nvidia-cublas" not in constraints.read_text()
    assert (
        f"fixture-base==1.0 --hash=sha256:{base['wheels'][0]['sha256']}" in constraints.read_text()
    )
    acquired = sorted(store.glob("wheels/*/*.whl"))
    assert sorted(path.read_bytes() for path in acquired) == sorted(
        [b"base wheel bytes; execution is covered by generation tests", b"engine wheel bytes"]
    )
    for path in acquired:
        assert path.parent.name == path.stem
        assert object_path(store / "wheels", content_digest(path)) == path.parent
    retained = (
        object_path(store / "engines", channel["engine"]["release"]) / "release-manifest.json"
    )
    assert retained.read_bytes() == _json(engine) + b"\n"


@pytest.mark.parametrize("api", [1, 2, 4, 5])
def test_frontend_only_channel_update_keeps_engine_and_checks_api_before_acquisition(
    tmp_path: Path, api: int
):
    mirror, store = tmp_path / "mirror", tmp_path / "store"
    _, engine, channel = _mirror(mirror)

    def frontend(version: str, minimum: int, maximum: int) -> dict:
        manifest = {
            "format": "dinkster.frontend/1",
            "repository": "Kosinkadink/Dinkster-Frontend",
            "version": version,
            "engineApi": {"min": minimum, "max": maximum},
        }
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("dinkster_frontend/manifest.json", json.dumps(manifest))
            archive.writestr("dinkster_frontend/static/index.html", version)
        payload = output.getvalue()
        filename = f"dinkster_frontend-{version}-py3-none-any.whl"
        row = {
            **manifest,
            "url": f"https://files.pythonhosted.org/packages/{filename}",
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        cached = object_path(store / "wheels", "sha256:" + row["sha256"]) / filename
        cached.parent.mkdir(parents=True)
        cached.write_bytes(payload)
        return row

    original, updated = frontend("0.1.0", 1, 5), frontend("0.2.0.dev423", 2, 4)
    old_release = mirror / "engine" / channel["engine"]["release"][7:]
    engine.update(schemaApi=api, frontend=original)
    data = _json(engine) + b"\n"
    identity = hashlib.sha256(data).hexdigest()
    release = mirror / "engine" / identity
    shutil.copytree(old_release, release)
    (release / "release-manifest.json").write_bytes(data)
    channel["engine"]["release"] = "sha256:" + identity
    channel["engine"]["locations"][0]["path"] = f"engine/{identity}/release-manifest.json"
    path = mirror / "channels/nightly.json"
    path.write_bytes(_channel_json(channel))
    initial = discover((str(mirror),), "nightly")
    initial_constraints = acquire(initial, "fixture-cpu", store)
    requirements = initial_constraints.read_text()
    assert f"dinkster-frontend==0.1.0 --hash=sha256:{original['sha256']}" in requirements
    channel["frontend"] = updated
    path.write_bytes(_channel_json(channel))
    before = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    if api in {1, 5}:
        with pytest.raises(EnvironmentError, match="supports engine schema API 2 through 4"):
            discover((str(mirror),), "nightly")
        assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == before
        return
    selected = discover((str(mirror),), "nightly")
    assert selected.engine_bytes == initial.engine_bytes
    assert selected.channel.engine_release == initial.channel.engine_release
    requirements = acquire(selected, "fixture-cpu", store).read_text()
    assert initial_constraints.read_bytes() == before[initial_constraints]
    assert f"dinkster-frontend==0.2.0.dev423 --hash=sha256:{updated['sha256']}" in requirements
    assert "dinkster-frontend==0.1.0" not in requirements
    inputs = runtime_inputs(selected, "fixture-cpu", store)
    assert any(
        Path(cast("str", p["path"])).name == "dinkster_frontend-0.2.0.dev423-py3-none-any.whl"
        for p in inputs
    )
    assert not any(
        Path(cast("str", p["path"])).name == "dinkster_frontend-0.1.0-py3-none-any.whl"
        for p in inputs
    )


def test_discovery_reuses_verified_acquisition_metadata_without_network_or_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    mirror, store = tmp_path / "mirror", tmp_path / "store"
    base, engine, channel = _mirror(mirror)
    catalog = discover((str(mirror),), "nightly")
    constraints = acquire(catalog, "fixture-cpu", store).read_bytes()
    mirror.rename(tmp_path / "disconnected")
    before = {
        path.relative_to(store): path.read_bytes() for path in store.rglob("*") if path.is_file()
    }
    with monkeypatch.context() as patch:
        read = environment_artifacts.read_metadata

        def cache_only(root: str, path: str) -> bytes:
            assert Path(root).is_relative_to(store / "metadata")
            return read(root, path)

        patch.setattr(environment_artifacts, "read_metadata", cache_only)
        offline = discover((str(mirror),), "nightly", store=store, offline=True)
        assert offline.document == dict(channel, channel="nightly")
        assert offline.engine == engine
        assert offline.bases == {"fixture-cpu": base}
    cached = discover((str(mirror),), "nightly", store=store)
    assert cached.document == dict(channel, channel="nightly")
    assert cached.engine == engine
    assert cached.bases == {"fixture-cpu": base}
    assert cached.cached_channel
    assert cached.engine_sources == catalog.engine_sources
    assert cached.base_sources == catalog.base_sources
    assert {
        path.relative_to(store): path.read_bytes() for path in store.rglob("*") if path.is_file()
    } == before
    assert acquire(cached, "fixture-cpu", store).read_bytes() == constraints
    with pytest.raises(EnvironmentError, match="no mirror"):
        discover((str(tmp_path / "different-mirror"),), "nightly", store=store)
    (store / "metadata" / f"{base['id'][7:]}.json").write_text("{}")
    with pytest.raises(EnvironmentError, match="intact expected artifact manifest"):
        discover((str(mirror),), "nightly", store=store)
    (store / "metadata" / f"{channel['engine']['release'][7:]}.json").unlink()
    before = {
        path.relative_to(store): path.read_bytes() for path in store.rglob("*") if path.is_file()
    }
    with monkeypatch.context() as patch:
        patch.setattr(environment_artifacts, "read_metadata", cache_only)
        with pytest.raises(EnvironmentError) as refused:
            discover((str(mirror),), "nightly", store=store, offline=True)
    assert channel["engine"]["release"] in str(refused.value)
    assert base["id"] in str(refused.value)
    assert {
        path.relative_to(store): path.read_bytes() for path in store.rglob("*") if path.is_file()
    } == before


@pytest.mark.parametrize("cache", ["empty", "warm", "corrupt", "archive-only"])
def test_offline_runtime_acquisition_reports_all_missing_inputs_without_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: str
):
    from dinkster_supervisor import environment_downloads

    mirror, store = tmp_path / "mirror", tmp_path / "store"
    base, engine, _ = _mirror(mirror)
    catalog = discover((str(mirror),), "nightly")
    if cache != "empty":
        acquire(catalog, "fixture-cpu", store)
    if cache == "corrupt":
        base_wheel = (
            object_path(store / "bases", base["id"]) / "wheels" / base["wheels"][0]["filename"]
        )
        engine_wheel = (
            object_path(store / "wheels", "sha256:" + engine["artifacts"][1]["sha256"])
            / engine["artifacts"][1]["name"]
        )
        base_wheel.write_bytes(b"damaged base")
        engine_wheel.write_bytes(b"damaged engine")
    elif cache == "archive-only":
        shutil.rmtree(object_path(store / "bases", base["id"]))

    def forbidden(*args, **kwargs):
        raise AssertionError("offline runtime acquisition must not contact a remote source")

    monkeypatch.setattr(environment_downloads, "build_opener", forbidden)
    monkeypatch.setattr(environment_artifacts, "dependency_source", forbidden)
    mirror.rename(tmp_path / "disconnected")
    before = {path: path.read_bytes() if path.is_file() else None for path in store.rglob("*")}
    inputs = runtime_inputs(catalog, "fixture-cpu", store)
    assert {
        path: path.read_bytes() if path.is_file() else None for path in store.rglob("*")
    } == before
    if cache in {"warm", "archive-only"}:
        assert all(row["cached"] for row in inputs)
        constraints = acquire(catalog, "fixture-cpu", store, offline=True)
        assert "fixture-engine==2.0" in constraints.read_text()
        assert "fixture-base==1.0" in constraints.read_text()
        assert (
            object_path(store / "bases", base["id"]) / "wheels" / base["wheels"][0]["filename"]
        ).is_file()
    else:
        with pytest.raises(
            EnvironmentError, match="offline runtime inputs missing or corrupt"
        ) as error:
            acquire(catalog, "fixture-cpu", store, offline=True)
        expected = (
            (
                "base.tar.zst.001",
                "base.tar.zst.002",
                "constraints.txt",
                "fixture_engine-2.0-py3-none-any.whl",
            )
            if cache == "empty"
            else ("fixture_base-1.0-py3-none-any.whl", "fixture_engine-2.0-py3-none-any.whl")
        )
        assert all(name in str(error.value) for name in expected)
        assert {
            path: path.read_bytes() if path.is_file() else None for path in store.rglob("*")
        } == before
        if cache == "empty":
            assert not store.exists()


def test_acquisition_retains_published_base_metadata_without_replacing_custom_provenance(
    tmp_path: Path,
):
    mirror, store = tmp_path / "mirror", tmp_path / "store"
    base, _, _ = _mirror(mirror)
    base.update(
        label="2026-11-01-py3.14.10-torch2.14.1",
        builtAt="2026-11-01T00:00:00Z",
        torchVersion="2.14.1",
        torchIndex="https://pypi.org/simple",
        lockSource={
            "repository": "https://github.com/Kosinkadink/Dinkster-Environments",
            "commit": "f" * 40,
        },
    )
    (mirror / "base/fixture-cpu" / base["id"][7:] / "manifest.json").write_bytes(_json(base))
    catalog = discover((str(mirror),), "nightly")
    acquire(catalog, "fixture-cpu", store)
    retained = object_path(store / "bases", base["id"]) / "manifest.json"
    assert retained.parent == store / "bases/fixture-cpu/2026-11-01-py3.14.10-torchnone"
    assert json.loads(retained.read_bytes()) == base
    custom = _json({**base, "source": "user-defined", "build": {"sourceDigest": "a" * 64}})
    retained.write_bytes(custom)
    acquire(catalog, "fixture-cpu", store)
    assert retained.read_bytes() == custom
    retained.unlink()
    wheel = retained.parent / "wheels" / base["wheels"][0]["filename"]
    wheel.write_bytes(b"damaged cached base")
    with pytest.raises(EnvironmentError, match="extracted base wheel differs"):
        acquire(catalog, "fixture-cpu", store)
    assert not retained.exists()
    assert all(base["label"] not in part for path in store.rglob("*") for part in path.parts)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_acquisition_retains_original_discovery_bytes_without_refetch(
    tmp_path: Path, encoding: str
):
    mirror, store = tmp_path / "mirror", tmp_path / "store"
    _, engine, channel = _mirror(mirror)
    previous = mirror / "engine" / channel["engine"]["release"][7:]
    del engine["tag"]
    engine["label"] = "2026-11-01-0.4.0.dev1"
    data = (json.dumps(engine, indent=3) + "\r\n").encode(encoding)
    identity = hashlib.sha256(data).hexdigest()
    release = mirror / "engine" / f"{engine['label']}-{identity[:8]}"
    shutil.copytree(previous, release)
    manifest = release / "release-manifest.json"
    manifest.write_bytes(data)
    channel["engine"]["release"] = "sha256:" + identity
    channel["engine"]["locations"] = [
        {"type": "mirror", "path": f"engine/{release.name}/release-manifest.json"}
    ]
    (mirror / "channels/nightly.json").write_bytes(_channel_json(channel))
    catalog = discover((str(mirror),), "nightly")
    assert not store.exists()
    manifest.write_bytes(b"changed after discovery")
    acquire(catalog, "fixture-cpu", store)
    retained = object_path(store / "engines", "sha256:" + identity) / "release-manifest.json"
    assert retained.read_bytes() == data
    assert hashlib.sha256(retained.read_bytes()).hexdigest() == identity
    assert retained.parent == store / "engines" / engine["label"]
    retained.write_bytes(b"corrupt cache")
    acquire(catalog, "fixture-cpu", store)
    assert retained.read_bytes() == data


@pytest.mark.parametrize(
    "replacement", ["engine", "incompatible-engine", "base", "incompatible-base"]
)
def test_explicit_inference_retains_selected_wheels_for_exact_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, replacement: str
):
    """An explicit selection runs the chosen code and recovers without its old pin or index."""
    from dinkster_supervisor.environment_generations import prepare_engine_interpreter
    from dinkster_supervisor.environment_restore_plan import missing_inputs
    from dinkster_supervisor.environment_state import interpreter

    from tests.fixtures.environments.build import build, canonical_json, wheel

    fixture = build(tmp_path / "fixture", "fixture-cpu", 58990)
    mirror, store, packages = Path(fixture["mirror"]), tmp_path / "store", tmp_path / "index"
    packages.mkdir()
    selected = wheel(
        packages, "dinkster_inference", "0.2.0", 83, requirements=("fixture-helper==1.0",)
    )
    helper = wheel(packages, "fixture_helper", "1.0", 47)
    for name, path in (("dinkster-inference", selected), ("fixture-helper", helper)):
        project = packages / name
        project.mkdir()
        (project / "index.html").write_text(f'<a href="../{path.name}">selected</a>')
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(packages))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        index = f"http://127.0.0.1:{server.server_port}"
        catalog = discover((str(mirror),), "nightly")
        base, engine = cast("dict", catalog.bases["fixture-cpu"]), cast("dict", catalog.engine)
        channel = cast("dict", catalog.document)
        previous_engine = mirror / channel["engine"]["locations"][0]["path"]
        engine_wheel = wheel(
            previous_engine.parent,
            "fixture_engine",
            "1.0",
            41,
            engine=True,
            requirements=("dinkster-inference==0.1.1",),
        )
        engine["artifacts"][1] = _artifact(engine_wheel.name, engine_wheel.read_bytes())
        fields = ("name", "version", "filename", "size", "sha256", "index", "url")
        old = {
            "name": "dinkster-inference",
            "version": "0.1.1",
            "filename": "dinkster_inference-0.1.1-py3-none-any.whl",
            "sha256": "a" * 64,
            "size": 1,
            "index": index,
            "url": index + "/dinkster_inference-0.1.1-py3-none-any.whl",
        }
        engine["dependencies"] = {
            "fixture-cpu": {
                "base": base["id"],
                "wheels": [{key: base["wheels"][0][key] for key in fields}, old],
            }
        }
        data = _json(engine)
        identity = "sha256:" + hashlib.sha256(data).hexdigest()
        previous = mirror / channel["engine"]["locations"][0]["path"]
        release = mirror / "engine" / identity[7:]
        shutil.copytree(previous.parent, release)
        channel["engine"]["release"] = identity
        channel["engine"]["locations"] = [
            {"type": "mirror", "path": f"engine/{identity[7:]}/release-manifest.json"}
        ]
        (mirror / "channels/nightly.json").write_bytes(_channel_json(channel))
        (release / "release-manifest.json").write_bytes(data)
        catalog = discover((str(mirror),), "nightly")
        inference: dict[str, object] = {
            "version": "0.2.0",
            "requested": "0.2.0.dev3",
            "sourceCommit": "b" * 40,
        }
        constraints = acquire(
            catalog, "fixture-cpu", store, package_index=index, inference=inference
        )
        original = constraints.read_bytes()
        assert b"dinkster-inference==0.2.0" in original and b"0.1.1" not in original
        assert any(
            row["name"] == "dinkster-inference"
            for row in cast("list[dict[str, object]]", inference["wheels"])
        )
        assert catalog.channel.engine_release == identity
        python = prepare_engine_interpreter(
            tmp_path / "generation", store=store, base=base["id"], constraints=constraints
        )
        assert (
            subprocess.check_output(
                [
                    str(python),
                    "-I",
                    "-c",
                    "import dinkster_inference, fixture_helper; "
                    "print(dinkster_inference.VALUE, fixture_helper.VALUE)",
                ],
                text=True,
            ).strip()
            == "83 47"
        )
        snapshot = {
            "source": "published",
            "engine": {"release": identity},
            "base": {"id": base["id"], "variant": "fixture-cpu"},
            "metadata": {
                "engine-manifest.json": data.decode(),
                "base-manifest.json": json.dumps(base),
                "constraints.txt": original.decode(),
                "artifact-sources.json": json.dumps(
                    {
                        "engine": list(catalog.engine_sources),
                        "base": list(catalog.base_sources["fixture-cpu"]),
                        "channel": channel,
                        "inference": inference,
                    }
                ),
            },
        }
        assert missing_inputs(snapshot, store) == []
        from dinkster_registry import Lockfile
        from dinkster_supervisor import environment, environment_inference
        from test_environment_runtime import free_port

        root = tmp_path / "managed-project"
        source_lock, archives = tmp_path / "sources.json", tmp_path / "archives"
        source_lock.write_text(Lockfile.of(()).record_json())
        archives.mkdir()
        for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
            monkeypatch.setenv(variable, str(tmp_path / "user-data"))
        monkeypatch.setattr(
            environment_inference,
            "resolve_inference",
            lambda *args: {
                "version": "0.2.0",
                "requested": "0.2.0.dev3",
                "notice": "selected 0.2.0",
            },
        )

        def run(*arguments: str) -> dict:
            code = environment.run(
                environment.argument_parser().parse_args(
                    ["--root", str(root), *arguments, "--json"]
                )
            )
            result = json.loads(capsys.readouterr().out)
            assert code == 0, result
            return result

        try:
            for operation in ("setup", "update"):
                flags = ["--port", str(free_port())] if operation == "setup" else []
                run(
                    operation,
                    "--yes",
                    "--mirror",
                    str(mirror),
                    "--channel",
                    "nightly",
                    "--variant",
                    "fixture-cpu",
                    "--data",
                    str(store),
                    "--package-index",
                    index,
                    "--inference",
                    "0.2.0.dev3",
                    "--catalog-lock",
                    str(source_lock),
                    "--artifacts",
                    str(archives),
                    *flags,
                )
            retained = root / "builds/1/artifact-sources.json"
            retained_bytes = retained.read_bytes()
            provenance = json.loads(retained_bytes)
            assert provenance["inference"]["version"] == "0.2.0"
            assert (root / "builds/2/constraints.txt").read_bytes() == original
            server.shutdown()
            recovered = acquire(catalog, "fixture-cpu", store, offline=True, inference=inference)
            assert recovered.read_bytes() == original
            restored = run("restore", "1", "--yes")
            assert restored["exact"] is True
            restored_root = root / "builds" / str(restored["current"])
            assert (restored_root / "constraints.txt").read_bytes() == original
            assert (restored_root / "artifact-sources.json").read_bytes() == retained_bytes
            if replacement in {"engine", "incompatible-engine"}:
                alternative = json.loads(data)
                alternative["version"] = "2.0"
                if replacement == "incompatible-engine":
                    changed_helper = wheel(packages, "fixture_helper", "2.0", 131)
                    alternative["dependencies"]["fixture-cpu"]["wheels"].append(
                        {
                            "name": "fixture-helper",
                            "version": "2.0",
                            "filename": changed_helper.name,
                            "sha256": hashlib.sha256(changed_helper.read_bytes()).hexdigest(),
                            "size": changed_helper.stat().st_size,
                            "index": index,
                            "url": index + "/" + changed_helper.name,
                        }
                    )
                alternative_wheel = wheel(
                    packages,
                    "fixture_engine",
                    "2.0",
                    101,
                    engine=True,
                    requirements=("dinkster-inference==0.1.1",)
                    + (("fixture-helper==2.0",) if replacement == "incompatible-engine" else ()),
                )
                alternative["artifacts"][1] = _artifact(
                    alternative_wheel.name, alternative_wheel.read_bytes()
                )
                alternative_data = _json(alternative)
                alternative_id = hashlib.sha256(alternative_data).hexdigest()
                destination = mirror / "engine" / alternative_id
                shutil.copytree(release, destination)
                shutil.copyfile(alternative_wheel, destination / alternative_wheel.name)
                (destination / "release-manifest.json").write_bytes(alternative_data)
                channel["engine"].update(
                    version="2.0",
                    release="sha256:" + alternative_id,
                    locations=[
                        {
                            "type": "mirror",
                            "path": f"engine/{alternative_id}/release-manifest.json",
                        }
                    ],
                )
                engine_row = engine["artifacts"][1]
                (release / engine_row["name"]).unlink()
                (
                    object_path(store / "wheels", "sha256:" + engine_row["sha256"])
                    / engine_row["name"]
                ).unlink()
            else:
                alternative = json.loads(json.dumps(base))
                alternative["interpreter"]["release"] = "replacement"
                if replacement == "incompatible-base":
                    alternative["wheels"][0]["sha256"] = "f" * 64
                identity_fields = {
                    key: value
                    for key, value in alternative.items()
                    if key not in {"id", "signature"}
                }
                identity_fields["archive"] = {"format": "tar+zstd"}
                alternative_id = hashlib.sha256(canonical_json(identity_fields)).hexdigest()
                alternative["id"] = "sha256:" + alternative_id
                published = mirror / channel["base"]["fixture-cpu"]["locations"][0]["path"]
                destination = published.parent.parent / alternative_id
                shutil.copytree(published.parent, destination)
                (destination / "manifest.json").write_bytes(_json(alternative))
                channel["base"]["fixture-cpu"] = {
                    "id": alternative["id"],
                    "locations": [
                        {
                            "type": "mirror",
                            "path": f"base/fixture-cpu/{alternative_id}/manifest.json",
                        }
                    ],
                }
                shutil.rmtree(published.parent)
                shutil.rmtree(object_path(store / "bases", base["id"]))
                shutil.rmtree(object_path(store / "downloads", base["id"]))
            (mirror / "channels/nightly.json").write_bytes(_channel_json(channel))
            proposed = run("restore", "1", "--plan")
            alternatives = proposed["restorePlan"]["alternatives"]
            if replacement in {"incompatible-base", "incompatible-engine"}:
                assert alternatives == []
            else:
                assert len(alternatives) == 1, proposed
                chosen = alternatives[0]
                chosen_metadata = chosen["snapshot"]["metadata"]
                assert "dinkster-inference==0.2.0" in chosen_metadata["constraints.txt"]
                assert "dinkster-inference==0.1.1" not in chosen_metadata["constraints.txt"]
                receipt = json.loads(chosen_metadata["installed-wheels.json"])["wheels"]
                assert (
                    next(row for row in receipt if row["filename"] == selected.name)["registry"]
                    == index
                )
                assert (
                    json.loads(chosen_metadata["artifact-sources.json"])["inference"]["version"]
                    == "0.2.0"
                )
                rebuilt = run("restore", "1", "--approve", chosen["approval"])
                rebuilt_root = root / "builds" / str(rebuilt["current"])
                assert (rebuilt_root / "constraints.txt").read_text() == chosen_metadata[
                    "constraints.txt"
                ]
                assert (
                    subprocess.check_output(
                        [
                            str(interpreter(rebuilt_root)),
                            "-I",
                            "-c",
                            "import dinkster_inference, fixture_helper; "
                            "print(dinkster_inference.VALUE, fixture_helper.VALUE)",
                        ],
                        text=True,
                    ).strip()
                    == "83 47"
                )
        finally:
            run("stop", "--yes")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("source", ["origin", "index"])
@pytest.mark.parametrize(
    "failure", [None, "hash", "size", "missing", "base-hash", "base-source", "dependency"]
)
def test_locked_dependencies_use_exact_remote_bytes_and_reuse_the_shared_store(
    tmp_path: Path, source: str, failure: str | None
):
    mirror, store, packages = tmp_path / "release", tmp_path / "store", tmp_path / "packages"
    base, engine, channel = _mirror(
        mirror, source_wheel=source == "origin" or failure == "base-source"
    )
    packages.mkdir()
    filename = "third_party-7.2-py3-none-any.whl"
    payload = _wheel_payload(
        "third_party", "7.2", "fixture-base>=2" if failure == "dependency" else "fixture-base<2"
    )
    (packages / filename).write_bytes(payload)
    index = packages / "simple/third-party"
    index.mkdir(parents=True)
    (index / "index.html").write_text(
        f'<a href="../../{filename}#sha256=untrusted-index-hash">locked</a>'
        '<a href="../../third_party-9.0.tar.gz">source must not be used</a>'
    )
    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(packages)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        origin = f"http://127.0.0.1:{server.server_port}"
        release = mirror / "engine" / channel["engine"]["release"][7:]
        engine_filename = "fixture_engine-2.0-py3-none-any.whl"
        engine_payload = _wheel_payload("fixture_engine", "2.0", "fixture-base>=1")
        (release / engine_filename).write_bytes(engine_payload)
        environment_artifacts.artifact_rows(engine["artifacts"], "name")[1].update(
            _artifact(engine_filename, engine_payload)
        )
        fields = ("name", "version", "filename", "size", "sha256", "index", "url")
        base_row = {key: base["wheels"][0][key] for key in fields}
        if "source" in base["wheels"][0]:
            base_row["source"] = base["wheels"][0]["source"]
        dependency = {
            **_artifact(filename, payload, key="filename"),
            "name": "third-party",
            "version": "7.2",
            "index": origin + "/simple",
            "url": (origin if source == "origin" else "https://unreachable.invalid")
            + "/"
            + filename,
        }
        if failure == "base-hash":
            base_row["sha256"] = "a" * 64
        elif failure == "base-source":
            base_row["source"] = {**base_row["source"], "sha256": "b" * 64}
        engine["dependencies"] = {
            "fixture-cpu": {"base": base["id"], "wheels": [base_row, dependency]}
        }
        data = _json(engine)
        (release / "release-manifest.json").write_bytes(data)
        identity = hashlib.sha256(data).hexdigest()
        release.rename(release.with_name(identity))
        channel["engine"]["release"] = "sha256:" + identity
        channel["engine"]["locations"] = [
            {"type": "mirror", "path": f"engine/{identity}/release-manifest.json"}
        ]
        (mirror / "channels/nightly.json").write_bytes(_channel_json(channel))
        catalog = discover((str(mirror),), "nightly")
        package_index = origin + "/simple" if source == "index" else None
        if failure is None:
            inspected = runtime_inputs(catalog, "fixture-cpu", store)
            assert not store.exists()
            assert requests == []
            assert sum(cast("int", row["size"]) for row in inspected) == (
                sum(row["size"] for row in base["archive"]["parts"])
                + sum(row["size"] for row in engine["artifacts"])
                + len(payload)
            )
            with pytest.raises(EnvironmentError) as refused:
                acquire(catalog, "fixture-cpu", store, package_index=package_index, offline=True)
            assert filename in str(refused.value)
            assert "base.tar.zst.001" in str(refused.value)
            assert "fixture_engine-2.0-py3-none-any.whl" in str(refused.value)
            assert not store.exists()
            assert requests == []
        if failure == "hash":
            (packages / filename).write_bytes(b"X" * len(payload))
        elif failure == "size":
            (packages / filename).write_bytes(payload + b"extra")
        elif failure == "missing":
            (packages / filename).unlink()
        if failure is not None:
            with pytest.raises(
                (DownloadError, EnvironmentError),
                match="third-party requires fixture-base>=2; base provides fixture-base 1.0"
                if failure == "dependency"
                else None,
            ):
                acquire(catalog, "fixture-cpu", store, package_index=package_index)
            assert (
                object_path(store / "wheels", "sha256:" + dependency["sha256"]) / filename
            ).exists() == (failure == "dependency")
            assert not list(store.glob("engines/*/constraints-fixture-cpu.txt"))
            assert not any(".tar.gz" in path for path in requests)
            if failure in {"base-hash", "base-source"}:
                assert not store.exists()
            return
        constraints = acquire(catalog, "fixture-cpu", store, package_index=package_index)
        assert (
            object_path(store / "wheels", "sha256:" + dependency["sha256"]) / filename
        ).read_bytes() == payload
        assert set(constraints.read_text().splitlines()) == {
            "fixture-engine==2.0 --hash=sha256:" + hashlib.sha256(engine_payload).hexdigest(),
            "third-party==7.2 --hash=sha256:" + hashlib.sha256(payload).hexdigest(),
            "fixture-base==1.0 --hash=sha256:" + base_row["sha256"],
        }
        requested = list(requests)
        (packages / filename).unlink()
        (index / "index.html").unlink()
        assert (
            acquire(catalog, "fixture-cpu", store, package_index=package_index, offline=True)
            == constraints
        )
        assert requests == requested
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    ("target", "host", "architecture", "accepted"),
    [
        (("macos", "arm64"), "darwin", "arm64", True),
        (("macos", "arm64"), "darwin", "aarch64", True),
        (("macos", "arm64"), "darwin", "x86_64", False),
        (("macos", "arm64"), "win32", "AMD64", False),
        (("macos", "arm64"), "win32", "ARM64", False),
        (("macos", "arm64"), "linux", "x86_64", False),
        (("macos", "arm64"), "linux", "aarch64", False),
        (("macos", "x86_64"), "darwin", "arm64", False),
        (("windows", "x86_64"), "darwin", "arm64", False),
        (("linux", "x86_64"), "darwin", "arm64", False),
    ],
)
def test_acquisition_requires_manifest_os_and_architecture_to_match_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: tuple[str, str],
    host: str,
    architecture: str,
    accepted: bool,
):
    mirror, store = tmp_path / "mirror", tmp_path / "store"
    base, _, _ = _mirror(
        mirror, variant="mac-arm64" if target[0] == "macos" else "fixture-cpu", target=target
    )
    catalog = discover((str(mirror),), "nightly")
    monkeypatch.setattr(environment_artifacts, "sys", SimpleNamespace(platform=host))
    monkeypatch.setattr(environment_artifacts, "machine", lambda: architecture)
    variant = next(iter(catalog.bases))
    if not accepted:
        with pytest.raises(EnvironmentError, match="operating system|architecture"):
            acquire(catalog, variant, store)
        assert not store.exists()
        return
    # Exercise host admission without trying to execute a foreign interpreter on the test host.
    cached_wheels = store / "bases" / base["id"][7:] / "wheels"
    cached_wheels.mkdir(parents=True)
    (cached_wheels / base["wheels"][0]["filename"]).write_bytes(
        b"base wheel bytes; execution is covered by generation tests"
    )
    constraints = acquire(catalog, variant, store)
    assert "fixture-base==1.0 --hash=sha256:" in constraints.read_text()
    assert "nvidia-cublas" not in constraints.read_text()
    assert next(store.glob("wheels/*/fixture_base*.whl")).read_bytes() == (
        b"base wheel bytes; execution is covered by generation tests"
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_engine_pypi_wheels_are_acquired_by_manifest_hash_without_a_release_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bool
):
    mirror, store = tmp_path / "mirror", tmp_path / "store"
    _, engine, channel = _mirror(mirror)
    release = mirror / "engine" / channel["engine"]["release"][7:]
    [wheel] = release.glob("*.whl")
    published = tmp_path / "pypi"
    published.mkdir()
    (published / wheel.name).write_bytes(
        b"X" * wheel.stat().st_size if corrupt else wheel.read_bytes()
    )
    wheel.unlink()
    [row] = [row for row in engine["artifacts"] if row["name"].endswith(".whl")]
    row["url"] = f"https://files.pythonhosted.org/packages/fixture/{wheel.name}"
    data = _json(engine)
    identity = hashlib.sha256(data).hexdigest()
    (release / "release-manifest.json").write_bytes(data)
    release.rename(release.with_name(identity))
    channel["engine"]["release"] = "sha256:" + identity
    channel["engine"]["locations"] = [
        {"type": "mirror", "path": f"engine/{identity}/release-manifest.json"}
    ]
    (mirror / "channels/nightly.json").write_bytes(_channel_json(channel))
    catalog = discover((str(mirror),), "nightly")
    fetch = environment_artifacts.fetch_artifact

    def local_transport(sources, *args, **kwargs):
        sources = tuple(
            str(published) if source.startswith("https://files.pythonhosted.org/") else source
            for source in sources
        )
        return fetch(sources, *args, **kwargs)

    monkeypatch.setattr(environment_artifacts, "fetch_artifact", local_transport)
    if corrupt:
        with pytest.raises(DownloadError):
            acquire(catalog, "fixture-cpu", store)
        assert not list(store.glob("wheels/*/fixture_engine*.whl"))
    else:
        constraints = acquire(catalog, "fixture-cpu", store)
        assert "fixture-engine==2.0 --hash=sha256:" + row["sha256"] in constraints.read_text()
        assert (
            next(store.glob("wheels/*/fixture_engine*.whl")).read_bytes() == b"engine wheel bytes"
        )
        (published / wheel.name).unlink()
        assert acquire(catalog, "fixture-cpu", store, offline=True) == constraints


def test_corrupt_manifest_and_wheel_fall_back_across_configured_mirrors(tmp_path: Path):
    first, second = tmp_path / "first", tmp_path / "second"
    _, engine, channel = _mirror(first)
    _mirror(second)
    # Reuse the exact same base archive/manifest since archive part identity is not deterministic.
    import shutil

    shutil.rmtree(second)
    shutil.copytree(first, second)
    release = channel["engine"]["release"][7:]
    (first / f"engine/{release}/release-manifest.json").write_bytes(b"corrupt")
    (first / f"engine/{release}/fixture_engine-2.0-py3-none-any.whl").write_bytes(b"short")
    catalog = discover((str(first), str(second)), "nightly")
    assert catalog.engine == engine
    acquire(catalog, "fixture-cpu", tmp_path / "store")
    assert (
        next((tmp_path / "store/wheels").glob("*/fixture_engine*.whl")).read_bytes()
        == b"engine wheel bytes"
    )
    retained = (
        object_path(tmp_path / "store/engines", "sha256:" + release) / "release-manifest.json"
    )
    assert (
        retained.read_bytes() == (second / f"engine/{release}/release-manifest.json").read_bytes()
    )


def test_engine_manifest_rejects_even_identical_duplicate_artifacts(tmp_path: Path):
    _, engine, _ = _mirror(tmp_path / "mirror")
    engine["artifacts"].append(dict(engine["artifacts"][1]))
    data = _json(engine)
    expected = "sha256:" + hashlib.sha256(data).hexdigest()
    with pytest.raises(EnvironmentError, match="distinct portable basenames"):
        environment_artifacts.validate_manifest(data, expected, None)


@pytest.mark.parametrize(
    ("base_protocol", "accepted", "available"),
    [(14, None, False), (14, [14, 15], True), (15, [14, 15], True), (16, [14, 15], False)],
)
def test_refuses_protocol_mismatch_before_creating_a_store(
    tmp_path: Path, base_protocol: int, accepted: list[int] | None, available: bool
):
    base, _, _ = _mirror(
        tmp_path / "mirror", protocol=base_protocol, engine_protocol=15, base_protocols=accepted
    )
    if available:
        catalog = discover((str(tmp_path / "mirror"),), "nightly")
        store = tmp_path / "store"
        acquire(catalog, "fixture-cpu", store)
        assert (object_path(store / "bases", base["id"]) / "manifest.json").is_file()
        assert catalog.engine["workerProtocol"] == 15
        assert catalog.bases["fixture-cpu"]["workerProtocol"] == base_protocol
    else:
        with pytest.raises(EnvironmentError, match="workerProtocol mismatch"):
            discover((str(tmp_path / "mirror"),), "nightly")


def test_unsigned_external_channel_is_refused_before_manifest_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    reads = []

    def unsigned(mirror, path):
        reads.append(path)
        assert path == "channels/stable.json"
        return _json({"format": "dinkster.channel/1", "channel": "stable"})

    monkeypatch.setattr("dinkster_supervisor.environment_artifacts.read_metadata", unsigned)
    with pytest.raises(EnvironmentError, match="valid trusted channel"):
        discover(("https://not-dinkster.example",), "stable")
    assert reads == ["channels/stable.json"]


def test_part_hashes_do_not_substitute_for_verifying_extracted_wheel_hashes(tmp_path: Path):
    base, _, _ = _mirror(tmp_path / "mirror", damaged_archive=True)
    catalog = discover((str(tmp_path / "mirror"),), "nightly")
    store = tmp_path / "store"
    with pytest.raises(EnvironmentError, match="extracted base wheel differs"):
        acquire(catalog, "fixture-cpu", store)
    assert not object_path(store / "bases", base["id"]).exists()
    assert not list(store.glob("wheels/*/*.whl"))


@pytest.mark.parametrize("labelled", [False, True])
@pytest.mark.parametrize("older_base", [False, True])
def test_channel_builder_round_trips_both_channels_without_changing_publisher_inputs(
    tmp_path: Path,
    labelled: bool,
    older_base: bool,
):
    mirror = tmp_path / "mirror"
    base, engine, channel = _mirror(
        mirror,
        variant="linux-cpu",
        protocol=14 if older_base else 15,
        engine_protocol=15,
        base_protocols=[14, 15],
    )
    second = tmp_path / "second"
    extra, _, _ = _mirror(second, variant="win-cpu", protocol=15)
    shutil.copytree(second / "base/win-cpu", mirror / "base/win-cpu")
    release = mirror / "engine" / channel["engine"]["release"][7:]
    bases = [
        mirror / "base" / variant / manifest["id"][7:] / "manifest.json"
        for variant, manifest in (("linux-cpu", base), ("win-cpu", extra))
    ]
    if labelled:
        engine.pop("tag")
        engine.update(label="2026-10-31-0.4.0.dev1", builtAt="2026-10-31T12:00:00Z")
        data = _json(engine) + b"\n"
        (release / "release-manifest.json").write_bytes(data)
        name = f"{engine['label']}-{hashlib.sha256(data).hexdigest()[:8]}"
        target = release.with_name(name)
        release.rename(target)
        release = target
    before = {
        path: path.read_bytes()
        for tree in (mirror / "engine", mirror / "base")
        for path in tree.rglob("*")
        if path.is_file()
    }
    expected_id = (
        "sha256:" + hashlib.sha256((release / "release-manifest.json").read_bytes()).hexdigest()
    )
    for name in ("nightly", "stable"):
        command = [
            sys.executable,
            "-m",
            "dinkster_supervisor.environment_channels",
            "--release",
            str(release),
            "--channel",
            name,
            "--output-root",
            str(mirror),
            "--minimum-desktop-version",
            "0.7.2",
        ]
        for path in reversed(bases):
            command.extend(["--base-manifest", str(path)])
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        generated = json.loads((mirror / "channels" / f"{name}.json").read_bytes())
        assert generated["engine"]["release"] == expected_id
        assert generated["engine"]["tag"] == (
            (f"v{engine['version']}" if name == "stable" else f"main-{release.name}")
            if labelled
            else engine["tag"]
        )
        assert generated["minimumDesktopVersion"] == "0.7.2"
        (mirror / "channels" / f"{name}.json").write_bytes(_channel_json(generated, name))
        selected = discover((str(mirror),), name)
        assert selected.engine == engine
        assert selected.bases == {"linux-cpu": base, "win-cpu": extra}
        assert selected.channel.base_for("linux-cpu") == base["id"]
        assert selected.channel.base_for("win-cpu") == extra["id"]
        assert {path: path.read_bytes() for path in before} == before
    if not labelled:
        nightly = read_channel(mirror / "channels/nightly.json")
        stable = read_channel(mirror / "channels/stable.json")
        assert dict(nightly, channel="stable") == stable


@pytest.mark.parametrize("event", ["push", "workflow_dispatch"])
@pytest.mark.parametrize(
    "previous_day",
    [
        "same",
        "future",
        "yesterday",
        "missing",
        "behind",
        "diverged",
        "not-main",
        "readback-mismatch",
        "unsigned",
        "tampered",
    ],
)
def test_nightly_publication_advances_only_once_per_utc_day_unless_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous_day: str, event: str
):
    from datetime import timedelta

    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

    from scripts import publish_environment_channel as publisher
    from tests.fixtures.environments.build import KEY

    monkeypatch.setenv(
        "DINKSTER_CHANNEL_SIGNING_KEY",
        KEY.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode("ascii"),
    )
    mirror = tmp_path / "mirror"
    base, engine, channel = _mirror(mirror)
    release = mirror / "engine" / channel["engine"]["release"][7:]
    base_path = mirror / "base/fixture-cpu" / base["id"][7:] / "manifest.json"
    previous_engine = dict(engine, commit="e" * 40)
    previous_data = _json(previous_engine)
    previous_id = hashlib.sha256(previous_data).hexdigest()
    previous_path = mirror / f"engine/{previous_id}/release-manifest.json"
    previous_path.parent.mkdir()
    previous_path.write_bytes(previous_data)
    channel["engine"]["release"] = "sha256:" + previous_id
    channel["engine"]["locations"][0]["path"] = f"engine/{previous_id}/release-manifest.json"
    today = datetime.now(UTC).date()
    if previous_day != "missing":
        offset = {"same": 0, "future": 1}.get(previous_day, -1)
        channel["nightlyDate"] = (today + timedelta(days=offset)).isoformat()
    channel_path = mirror / "channels/nightly.json"
    channel_path.write_bytes(_channel_json(channel))
    if previous_day == "unsigned":
        channel_path.write_bytes(_json(dict(channel, signature=None)))
    elif previous_day == "tampered":
        channel_path.write_bytes(channel_path.read_bytes().replace(b'"0.2.0"', b'"0.2.1"'))
    before = channel_path.read_bytes()
    for name, value in {
        "GITHUB_REPOSITORY": "Kosinkadink/Dinkster",
        "GITHUB_EVENT_NAME": event,
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": engine["commit"] if event == "push" else "f" * 40,
        "DINKSTER_RELEASE_COMMIT": engine["commit"],
        "GITHUB_TOKEN": "test-only",
        "R2_ACCESS_KEY_ID": "test-only",
        "R2_SECRET_ACCESS_KEY": "test-only",
        "R2_ACCOUNT_ID": "test-only",
        "R2_BUCKET": "test-only",
        "R2_PUBLIC_BASE_URL": str(mirror),
    }.items():
        monkeypatch.setenv(name, value)
    old_channel = mirror / "channels/main.json"
    old_channel.write_bytes(before)
    stable = mirror / "channels/stable.json"
    stable.write_bytes(b"untouched stable")

    class Store:
        def delete_object(self, *, Bucket, Key):
            (mirror / Key).unlink(missing_ok=True)

    monkeypatch.setattr(publisher, "object_store", Store)
    monkeypatch.setattr(publisher, "mirror_engine", lambda *args: None)

    def response(request, **kwargs):
        if isinstance(request, str):
            return io.BytesIO((release / "release-manifest.json").read_bytes())
        if request.full_url.endswith(f"{engine['commit']}...main"):
            return io.BytesIO(
                _json({"status": "diverged" if previous_day == "not-main" else "ahead"})
            )
        if request.full_url.endswith(f"{engine['commit']}...{engine['commit']}"):
            return io.BytesIO(b'{"status":"identical"}')
        assert request.full_url.endswith(f"{previous_engine['commit']}...{engine['commit']}")
        status = previous_day if previous_day in {"behind", "diverged"} else "ahead"
        return io.BytesIO(_json({"status": status}))

    def upload(client, source, key, **kwargs):
        assert key == "channels/nightly.json"
        (mirror / key).write_bytes(
            before if previous_day == "readback-mismatch" else source.read_bytes()
        )

    monkeypatch.setattr(publisher, "urlopen", response)
    monkeypatch.setattr(publisher, "upload", upload)
    if previous_day == "not-main" and event == "workflow_dispatch":
        with pytest.raises(ValueError, match="requires a landed main commit"):
            publisher.publish(release, [base_path], "nightly", "0.2.0")
        assert channel_path.read_bytes() == before
        return
    if previous_day in {"unsigned", "tampered"}:
        with pytest.raises(EnvironmentError):
            publisher.publish(release, [base_path], "nightly", "0.2.0")
        assert channel_path.read_bytes() == before
        assert old_channel.read_bytes() == before
        return
    if previous_day == "readback-mismatch":
        with pytest.raises(ValueError, match="public channel differs after publication"):
            publisher.publish(release, [base_path], "nightly", "0.2.0")
        assert old_channel.read_bytes() == before
        return
    publisher.publish(release, [base_path], "nightly", "0.2.0")
    after = read_channel(channel_path)
    if previous_day in {"behind", "diverged"}:
        assert channel_path.read_bytes() == before
        return
    if previous_day == "future" or (previous_day == "same" and event == "push"):
        assert channel_path.read_bytes() == before
    else:
        assert (
            cast("dict[str, object]", after["engine"])["release"]
            == "sha256:"
            + hashlib.sha256((release / "release-manifest.json").read_bytes()).hexdigest()
        )
        assert after["nightlyDate"] == today.isoformat()
    selected_bytes = channel_path.read_bytes()
    publisher.publish(release, [base_path], "nightly", "0.2.0")
    assert channel_path.read_bytes() == selected_bytes
    assert old_channel.read_bytes() == before
    assert stable.read_bytes() == b"untouched stable"


@pytest.mark.parametrize(
    "state",
    [
        "legacy",
        "missing",
        "signed",
        "delete-failure",
        "unknown-key",
        "tampered",
        "unsigned-stable",
        "readback",
    ],
)
def test_stable_initializes_nightly_without_trusting_unsigned_selections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
):
    from email.message import Message
    from urllib.error import HTTPError

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
    from dinkster_supervisor.environment_channel_signatures import sign_channel, verify_channel

    from scripts import publish_environment_channel as publisher
    from tests.fixtures.environments.build import KEY

    mirror = tmp_path / "mirror"
    _, _, selection = _mirror(mirror)
    stable = tmp_path / "stable.json"
    stable_payload = dict(selection, minimumDesktopVersion="0.7.1", extension="stable authority")
    stable.write_bytes(_channel_json(stable_payload, "stable"))
    nightly = mirror / "channels/nightly.json"
    # A legacy mirror's fields must never survive initialization.
    previous: dict[str, object] = dict(
        selection, minimumDesktopVersion="99.0.0", extension="untrusted mirror"
    )
    nightly.write_bytes(_json(dict(previous, signature=None)))
    if state == "signed":
        nightly.write_bytes(_channel_json(previous))
    elif state == "unknown-key":
        nightly.write_bytes(sign_channel(previous, "nightly", Ed25519PrivateKey.generate()))
    elif state == "tampered":
        nightly.write_bytes(_channel_json(previous).replace(b"99.0.0", b"98.0.0"))
    elif state == "unsigned-stable":
        stable.write_bytes(_json(stable_payload))
    elif state == "missing":
        nightly.unlink()
    before = nightly.read_bytes() if nightly.exists() else None
    old = mirror / "channels/main.json"
    old.write_bytes(b"legacy alias")
    monkeypatch.setenv("R2_BUCKET", "fixture")
    monkeypatch.setenv(
        "DINKSTER_CHANNEL_SIGNING_KEY",
        KEY.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode("ascii"),
    )
    read = publisher.read_metadata

    def read_metadata(root, name):
        if name == "channels/nightly.json" and not nightly.exists():
            raise DownloadError("missing") from HTTPError(
                str(nightly), 404, "missing", Message(), None
            )
        return read(root, name)

    def upload(client, source, key, **kwargs):
        if state != "readback":
            (mirror / key).write_bytes(source.read_bytes())

    class Store:
        fail = state == "delete-failure"

        def delete_object(self, *, Bucket, Key):
            if self.fail:
                self.fail = False
                raise OSError("alias deletion interrupted")
            (mirror / Key).unlink(missing_ok=True)

    monkeypatch.setattr(publisher, "read_metadata", read_metadata)
    monkeypatch.setattr(publisher, "upload", upload)
    if state in {"unknown-key", "tampered", "unsigned-stable", "readback"}:
        with pytest.raises((EnvironmentError, ValueError)):
            publisher.initialize_nightly(Store(), stable, str(mirror))
        assert nightly.read_bytes() == before
        assert old.read_bytes() == b"legacy alias"
        return
    client = Store()
    if state == "delete-failure":
        with pytest.raises(OSError, match="alias deletion interrupted"):
            publisher.initialize_nightly(client, stable, str(mirror))
        signed_before_retry = nightly.read_bytes()
        assert old.exists()
        publisher.initialize_nightly(client, stable, str(mirror))
        assert nightly.read_bytes() == signed_before_retry
        assert not old.exists()
        return
    publisher.initialize_nightly(client, stable, str(mirror))
    if state == "signed":
        assert nightly.read_bytes() == before
        assert not old.exists()
    else:
        result = verify_channel(nightly.read_bytes(), "nightly")
        assert result == dict(stable_payload, channel="nightly")
        assert not old.exists()
        assert verify_channel(stable.read_bytes(), "stable") == dict(
            stable_payload, channel="stable"
        )
        initialized = nightly.read_bytes()
        publisher.initialize_nightly(Store(), stable, str(mirror))
        assert nightly.read_bytes() == initialized


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("constraints", "artifact constraints.txt differs"),
        ("wheel", "artifact fixture_engine.* differs"),
        ("base-id", "base manifest digest mismatch"),
        ("protocol", "workerProtocol mismatch"),
        ("version", "disagrees with engine lock"),
        ("duplicate", "duplicate selected base variant"),
        ("alias", "alias tags"),
        ("empty", "at least one base"),
    ],
)
def test_channel_builder_refuses_invalid_inputs_without_replacing_channels(
    tmp_path: Path, damage: str, reason: str
):
    mirror = tmp_path / "mirror"
    base, engine, channel = _mirror(mirror)
    release = mirror / "engine" / channel["engine"]["release"][7:]
    base_path = mirror / "base/fixture-cpu" / base["id"][7:] / "manifest.json"
    selected = [base_path]
    if damage == "constraints":
        (release / "constraints.txt").write_bytes(b"tampered constraints")
    elif damage == "wheel":
        wheel = release / "fixture_engine-2.0-py3-none-any.whl"
        wheel.write_bytes(b"x" * wheel.stat().st_size)
    elif damage == "base-id":
        base["python"] = "3.14.99"
        base_path.write_bytes(_json(base))
    elif damage == "protocol":
        engine["workerProtocol"] += 1
        (release / "release-manifest.json").write_bytes(_json(engine))
    elif damage == "version":
        constraints = (
            (release / "constraints.txt")
            .read_bytes()
            .replace(b"fixture-base==1.0", b"fixture-base==9.0")
        )
        (release / "constraints.txt").write_bytes(constraints)
        engine["artifacts"][0] = _artifact("constraints.txt", constraints)
        (release / "release-manifest.json").write_bytes(_json(engine))
    elif damage == "duplicate":
        selected.append(base_path)
    elif damage == "alias":
        engine["tag"] = "latest"
        (release / "release-manifest.json").write_bytes(_json(engine))
    else:
        selected.clear()
    before = {path: path.read_bytes() for path in (mirror / "channels").iterdir()}
    for output in (mirror, tmp_path / "absent"):
        with pytest.raises(EnvironmentError, match=reason):
            write_channel(
                release,
                selected,
                channel="nightly",
                output_root=output,
                minimum_desktop_version="0.2.0",
            )
        assert {path: path.read_bytes() for path in before} == before
        assert not (tmp_path / "absent").exists()


def test_custom_rebuild_preserves_recoverable_archive_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from dinkster_supervisor import environment_custom

    mirror, store = tmp_path / "mirror", tmp_path / "store"
    template, _, _ = _mirror(mirror)
    sources = (str(mirror / "base" / template["variant"] / template["id"][7:]),)
    definition = tmp_path / "variants.toml"
    definition.write_text(
        '[variants.studio-cuda]\ntorch = "2.14.1"\n'
        'torch-index = "https://download.pytorch.org/whl/cu130"\n'
    )
    selection = custom_selection(definition, "studio-cuda", template)
    assert selection is not None
    store.mkdir()

    def resolve(command: list[str], *, cwd: Path) -> str:
        (cwd / "uv.lock").write_text(
            '[[package]]\nname = "fixture-base"\nversion = "1.0"\n'
            '[package.source]\nregistry = "https://pypi.org/simple"\n'
        )
        (cwd / "pylock.toml").write_text("packages = []\n")
        return ""

    monkeypatch.setattr(environment_custom, "run_local_command", resolve)
    monkeypatch.setattr(
        environment_custom,
        "retain_wheels",
        lambda *_: json.loads(json.dumps(template["wheels"])),
    )
    first = environment_custom.build_custom_base(selection, template, sources, store)
    retained = object_path(store / "downloads", first["id"])
    original = {path.name: path.read_bytes() for path in retained.iterdir()}
    assert environment_custom.build_custom_base(selection, template, sources, store) == first
    assert {path.name: path.read_bytes() for path in retained.iterdir()} == original

    download_only = tmp_path / "download-only"
    shutil.copytree(store / "downloads", download_only / "downloads")
    assert (
        environment_custom.build_custom_base(selection, template, sources, download_only) == first
    )
    assert {
        path.name: path.read_bytes()
        for path in object_path(download_only / "downloads", first["id"]).iterdir()
    } == original
    recovered = environment_artifacts.acquire_base(first, (str(retained),), tmp_path / "recovered")
    for wheel in first["wheels"]:
        assert (
            hashlib.sha256((recovered / "wheels" / wheel["filename"]).read_bytes()).hexdigest()
            == (wheel["sha256"])
        )
