from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from aiohttp.test_utils import TestClient, TestServer
from dinkster_supervisor import home_setup
from dinkster_supervisor.environment_state import content_digest, write_document
from dinkster_supervisor.home import Home, create_home_app
from test_environment_collection import cleanup_project as cleanup_project
from test_environment_runtime import free_port

from tests.async_scenarios import run_scenario
from tests.fixtures.environments.build import KEYS, build, wheel


@pytest.mark.skipif(sys.platform == "win32", reason="Uses POSIX directory read permissions")
def test_setup_filesystem_error_requires_machine_details(tmp_path: Path) -> None:
    import os

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import Principal, install_auth
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from yarl import URL

    if sys.platform != "win32" and os.geteuid() == 0:
        pytest.skip("Root bypasses directory read permissions")
    root = tmp_path / "private-installation"
    root.mkdir()
    root.chmod(0)
    (tmp_path / "current").write_text("1\n")
    (tmp_path / "history").write_text("not a directory")

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        home = Home(installations=lambda: frozenset({tmp_path, root}))
        app = create_home_app(home, frontend=None)
        install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
        target = URL("/supervisor/setup").with_query(root=str(root)).raw_path_qs
        async with TestClient(TestServer(app)) as client:
            for details in (True, False, True):
                permissions = {"manage-software", "manage-storage"}
                if details:
                    permissions.add("see-machine-details")
                principal = Principal("person", {}, machine_permissions=frozenset(permissions))
                response = await client.get(
                    target,
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            principal,
                            method="GET",
                            target=target,
                            local_to_machine=False,
                            machine_access_enabled=True,
                        )
                    },
                )
                assert response.status == 400, await response.text()
                body = await response.json()
                assert body["error"] == "invalid-setup"
                if details:
                    assert str(root) in body["message"]
                else:
                    assert body["message"] == "Installation operation failed."
                    assert str(root) not in json.dumps(body)
                for operation in ("update", "restore", "check", "cleanup"):
                    target = (
                        URL(f"/supervisor/installations/{operation}")
                        .with_query(
                            {
                                "root": str(tmp_path),
                                **({"entry": "1"} if operation == "restore" else {}),
                            }
                        )
                        .raw_path_qs
                    )
                    response = await client.get(
                        target,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method="GET",
                                target=target,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    if operation in {"check", "cleanup"}:
                        assert response.status == 200, await response.text()
                        maintenance = (await response.json())["plan"]
                        if details:
                            assert maintenance["root"] == str(tmp_path)
                        else:
                            assert "root" not in maintenance
                            assert str(tmp_path) not in json.dumps(maintenance)
                        continue
                    assert response.status == 503, await response.text()
                    failure = await response.json()
                    assert failure["error"] == f"{operation}-unavailable"
                    if details:
                        assert str(tmp_path) in failure["message"]
                    else:
                        assert failure["message"] == "Installation operation failed."
                        assert str(tmp_path) not in json.dumps(failure)
                target = URL("/supervisor/setup").with_query(root=str(root)).raw_path_qs
                plan_id = None
                for endpoint in (
                    "/supervisor/installations/development/plan",
                    "/supervisor/installations/development",
                ):
                    submitted = await client.post(
                        endpoint,
                        json={"planId": plan_id}
                        if plan_id is not None
                        else {
                            "root": str(tmp_path),
                            "engine": {"kind": "folder", "location": str(root)},
                            "packs": [],
                            "editor": {"kind": "released"},
                        },
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method="POST",
                                target=endpoint,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    assert submitted.status == (200 if plan_id is None else 409)
                    payload = await submitted.json()
                    plan = payload["plan"] if plan_id is None else payload
                    if plan_id is None:
                        plan_id = plan["id"]
                    refusal = plan["refusals"]["engine.location"]
                    assert refusal["code"] == "invalid-source"
                    if details:
                        assert str(root) in refusal["detail"]
                    else:
                        assert refusal["detail"] == "Installation operation failed."
                        assert str(root) not in json.dumps(plan["refusals"])
                        assert str(tmp_path) not in json.dumps(payload)
                endpoint = "/supervisor/installations/move/plan"
                destination = tmp_path / "destination"
                response = await client.post(
                    endpoint,
                    json={"root": str(tmp_path), "destination": str(destination)},
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            principal,
                            method="POST",
                            target=endpoint,
                            local_to_machine=False,
                            machine_access_enabled=True,
                        )
                    },
                )
                assert response.status == 200, await response.text()
                moved = (await response.json())["plan"]
                if details:
                    assert moved["root"] == str(tmp_path)
                    assert moved["destination"] == str(destination)
                else:
                    assert "root" not in moved and "destination" not in moved
                    assert str(tmp_path) not in json.dumps(moved)

    try:
        run_scenario(scenario())
    finally:
        root.chmod(0o700)


@pytest.mark.parametrize(
    "case",
    [
        "older",
        "leftovers",
        "model",
        "mount",
        "linked",
        "record",
        "shared",
        "shared-reference",
        "shared-source",
        "late-model",
        "late-peer",
        "wal",
        "wal-preferences",
        "unknown",
        "cancel",
        "interrupted",
        "recovery-user",
    ],
)
def test_home_removal_guards_and_preserves_user_files(
    cleanup_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    import os
    import shutil
    import sqlite3

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import Principal, install_auth
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from dinkster_supervisor import environment_removal
    from dinkster_supervisor.environment_stores import installation_name, registry_path, volume

    def directory_link(link: Path, target: Path) -> None:
        if os.name == "nt":
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True,
                check=True,
            )
        else:
            link.symlink_to(target, target_is_directory=True)

    root = cleanup_project
    store = tmp_path / "store"
    store.mkdir()
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "account-data"))
    monkeypatch.setenv("DINKSTER_HOME", str(root / "account"))
    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    (root / "store").write_text(str(store))
    write_document(root / "environment.json", {"libraryRoot": str(root / "library")})
    write_document(store / "projects.json", {"format": "dinkster.store/1", "projects": [str(root)]})
    write_document(
        registry_path(), {"format": "dinkster.stores/1", "volumes": {volume(root): str(store)}}
    )
    protected = root / "workflows/sentinel"
    boundary = threading.Event()
    release = threading.Event()
    peer = tmp_path / "peer"
    original_delete = environment_removal.shutil.rmtree
    database: sqlite3.Connection | None = None
    if case in {"wal", "wal-preferences"}:
        (root / "library").mkdir()
        database = sqlite3.connect(root / "library/records.sqlite")
        database.execute("PRAGMA journal_mode=WAL")
        database.execute("CREATE TABLE settings_records (document TEXT NOT NULL)")
        database.commit()
        if case == "wal":
            database.close()
            database = None
        else:
            database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            database.execute(
                "INSERT INTO settings_records VALUES (?)",
                (json.dumps({"path": str(root / "builds/3/models")}),),
            )
            database.commit()
    if case in {"shared", "shared-reference", "shared-source", "late-peer"}:
        shutil.copytree(root, peer)
        write_document(
            peer / "environment.json",
            {"libraryRoot": str(peer / "library")},
        )
        installation_name(peer, name="Other installation")
        write_document(
            store / "projects.json",
            {"format": "dinkster.store/1", "projects": [str(root), str(peer)]},
        )
        (store / "shared-wheel").write_bytes(b"shared software")
        if case == "shared-reference":
            shutil.rmtree(peer / "builds/3/python")
            directory_link(peer / "builds/3/python", root / "builds/3/python")
        if case == "shared-source":
            write_document(
                peer / "builds/3/development-sources.json",
                {"sources": [{"path": str(root / "builds/3/python"), "live": True}]},
            )
    elif case == "unknown":
        monkeypatch.setattr(environment_removal, "_tree_size", lambda _: None)
    elif case == "cancel":
        observed = environment_removal.preparation_progress

        def pause(stage: str, completed: int = 0, total: int = 0) -> None:
            if stage == "preparing-removal" and completed == 1:
                boundary.set()
                assert release.wait(20), "HTTP cancellation did not release removal"
            observed(stage, completed, total)

        monkeypatch.setattr(environment_removal, "preparation_progress", pause)
    elif case in {"interrupted", "recovery-user"}:

        def fail_delete(path: Path, *args: Any, **kwargs: Any) -> None:
            if ".removal" in path.parts:
                raise OSError("injected deletion interruption")
            original_delete(path, *args, **kwargs)

        monkeypatch.setattr(environment_removal.shutil, "rmtree", fail_delete)
    if case in {"late-model", "late-peer"}:
        observed = environment_removal.preparation_progress

        def add_reference(stage: str, completed: int = 0, total: int = 0) -> None:
            if stage == "preparing-removal" and completed == total:
                if case == "late-model":
                    write_document(
                        root / "account/model-settings.json",
                        {"version": 1, "locations": [{"path": str(root / "builds/3/models")}]},
                    )
                else:
                    directory_link(peer / "builds/3/shared-python", root / "builds/3/python")
            observed(stage, completed, total)

        monkeypatch.setattr(environment_removal, "preparation_progress", add_reference)
    if case == "model":
        write_document(
            root / "account/model-settings.json",
            {
                "version": 1,
                "locations": [
                    {"id": "models", "path": str(root / "builds/3/models"), "mode": "readwrite"}
                ],
                "downloadLocation": "models",
            },
        )
    elif case == "mount":
        (root / "library").mkdir()
        (root / "library/mounts.toml").write_text(
            f'[mounts.output]\npath={json.dumps(str(root / "builds/3/output"))}\nmode="readwrite"\n'
        )
    elif case == "linked":
        (root / "builds/3").rename(root / "saved-build")
        directory_link(root / "builds/3", root / "saved-build")
    elif case == "record":
        value = json.loads((root / "builds/3/build.json").read_text())
        value["files"]["../outside"] = "sha256:" + "0" * 64
        write_document(root / "builds/3/build.json", value)

    async def scenario() -> None:
        home = Home(default_root=root)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            response = await client.get("/supervisor/installations")
            assert response.status == 200, await response.text()
            rows = (await response.json())["installations"]
            locator = next(row["locator"] for row in rows if row["root"] == str(root))
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            listing = set(root.rglob("*"))
            response = await client.post(
                "/supervisor/installations/remove/plan", json={"locator": locator}
            )
            assert response.status == 200, await response.text()
            plan = (await response.json())["plan"]
            assert {p: p.read_bytes() for p in before} == before
            assert set(root.rglob("*")) == listing
            if case == "shared-reference":
                signer = Ed25519PrivateKey.generate()
                app = create_home_app(Home(default_root=root), frontend=None)
                install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
                async with TestClient(TestServer(app)) as remote:
                    for details in (False, True, False):
                        target = "/supervisor/installations/remove/plan"
                        permissions = {"manage-software"}
                        if details:
                            permissions.add("see-machine-details")
                        response = await remote.post(
                            target,
                            json={"locator": locator},
                            headers={
                                CALLER_HEADER: sign_caller(
                                    signer,
                                    Principal(
                                        "person", {}, machine_permissions=frozenset(permissions)
                                    ),
                                    method="POST",
                                    target=target,
                                    local_to_machine=False,
                                    machine_access_enabled=True,
                                )
                            },
                        )
                        assert response.status == 200, await response.text()
                        public = (await response.json())["plan"]
                        assert public["sizeBytes"] == plan["sizeBytes"]
                        if details:
                            assert public["folder"]["path"] == str(root)
                            assert (
                                public["retainedSharedSoftware"] == plan["retainedSharedSoftware"]
                            )
                        else:
                            assert str(tmp_path) not in json.dumps(public)
                            assert public["folder"]["folderName"] == root.name
                            peers = [
                                row["installations"][0] for row in public["retainedSharedSoftware"]
                            ]
                            assert {peer["name"] for peer in peers} == {"Other installation"}
                            assert len({peer["locator"] for peer in peers}) == 1
                            assert all("root" not in peer for peer in peers)
            if case in {"shared", "shared-reference", "shared-source", "late-peer"}:
                assert plan["retainedSharedSoftware"][0]["installations"] == [
                    {"root": str(peer), "name": "Other installation"}
                ]
            if case in {"shared-reference", "shared-source"}:
                assert {
                    "path": str(root / "builds/3"),
                    "reason": "installation-reference",
                    "installations": [{"root": str(peer), "name": "Other installation"}],
                } in plan["retainedSharedSoftware"]
                assert str(root / "builds/3") not in {
                    row["path"] for row in plan["deletedManagedSoftware"]
                }
            if case == "unknown":
                assert plan["sizeBytes"] is None
            response = await client.post(
                "/supervisor/installations/remove", json={"planId": plan["id"]}
            )
            if case in {"model", "mount", "linked", "record", "wal-preferences"}:
                assert response.status == 409, await response.text()
                expected = (
                    "user-location-inside-software"
                    if case in {"model", "mount", "wal-preferences"}
                    else "linked-path"
                    if case == "linked"
                    else "invalid-record"
                )
                assert (await response.json())["refusal"]["code"] == expected
                assert {p: p.read_bytes() for p in before} == before
                return
            assert plan["refusal"] is None
            assert any(row["path"] == str(root / "workflows") for row in plan["retainedUserFiles"])
            assert response.status == 202, await response.text()
            job = await response.json()
            assert home.setup._task is not None
            if case == "cancel":
                try:
                    assert await asyncio.to_thread(boundary.wait, 20)
                    with pytest.raises(ValueError, match="being removed"):
                        await home.open(root, "main")
                    cancelled = await client.delete(f"/supervisor/installations/jobs/{job['id']}")
                    assert cancelled.status == 202
                finally:
                    release.set()
            await asyncio.wait_for(home.setup._task, timeout=60)
            result = await (await client.get(f"/supervisor/installations/jobs/{job['id']}")).json()
            if case in {"late-model", "late-peer"}:
                assert result["state"] == "failed", result
                assert result["error"]["code"] == (
                    "user-location-inside-software"
                    if case == "late-model"
                    else "peer-reference-unreadable"
                    if os.name == "nt"
                    else "removal-needs-repair"
                )
                assert {p: p.read_bytes() for p in before} == before
                assert str(root) in json.loads((store / "projects.json").read_text())["projects"]
                assert json.loads((root / "removal.json").read_text())["stage"] == "rolled-back"
                return
            if case == "cancel":
                assert result["state"] == "cancelled", result
                assert {p: p.read_bytes() for p in before} == before
                assert str(root) in json.loads((store / "projects.json").read_text())["projects"]
                return
            if case in {"interrupted", "recovery-user"}:
                assert result["state"] == "failed", result
                assert str(root) in json.loads((store / "projects.json").read_text())["projects"]
                assert json.loads((root / "removal.json").read_text())["stage"] == "deleting"
                if case == "recovery-user":
                    configured = root / ".removal/builds-3/models"
                    configured.mkdir()
                    (configured / "sentinel").write_bytes(b"user model")
                    write_document(
                        root / "account/model-settings.json",
                        {"version": 1, "locations": [{"path": str(configured)}]},
                    )
                monkeypatch.setattr(environment_removal.shutil, "rmtree", original_delete)
                retry = (
                    await (
                        await client.post(
                            "/supervisor/installations/remove/plan", json={"root": str(root)}
                        )
                    ).json()
                )["plan"]
                if case == "recovery-user":
                    assert retry["refusal"]["code"] == "user-location-inside-software"
                    assert (
                        root / ".removal/builds-3/models/sentinel"
                    ).read_bytes() == b"user model"
                    assert (
                        str(root) in json.loads((store / "projects.json").read_text())["projects"]
                    )
                    return
                assert retry["refusal"] is None, retry
                response = await client.post(
                    "/supervisor/installations/remove", json={"planId": retry["id"]}
                )
                assert response.status == 202, await response.text()
                assert home.setup._task is not None
                await home.setup._task
                result = await home.setup.get((await response.json())["id"])
            assert result["state"] == "completed", result
            assert (root / "builds/3").exists() == (case in {"shared-reference", "shared-source"})
            assert protected.read_text() == "workflows"
            assert str(root) not in json.loads((store / "projects.json").read_text())["projects"]
            assert root.exists()
            assert cast("dict[str, object]", result["result"])["retainedUserFiles"]
            if case in {"shared", "shared-reference", "shared-source"}:
                assert (store / "shared-wheel").read_bytes() == b"shared software"
                assert (peer / "builds/3/python/module.py").read_bytes() == b"ANSWER = 42\n"
            if case == "shared-reference":
                signer = Ed25519PrivateKey.generate()
                app = create_home_app(home, frontend=None)
                install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
                async with TestClient(TestServer(app)) as remote:
                    for details in (False, True, False):
                        target = f"/supervisor/installations/jobs/{job['id']}"
                        permissions = {"manage-software"}
                        if details:
                            permissions.add("see-machine-details")
                        response = await remote.delete(
                            target,
                            headers={
                                CALLER_HEADER: sign_caller(
                                    signer,
                                    Principal(
                                        "person", {}, machine_permissions=frozenset(permissions)
                                    ),
                                    method="DELETE",
                                    target=target,
                                    local_to_machine=False,
                                    machine_access_enabled=True,
                                )
                            },
                        )
                        assert response.status == 200, await response.text()
                        public = await response.json()
                        assert public["state"] == "completed"
                        assert public["result"]["status"] == "applied"
                        if details:
                            assert public["result"] == result["result"]
                        else:
                            assert str(tmp_path) not in json.dumps(public)
                            assert "workflows" in {
                                row["folderName"] for row in public["result"]["retainedUserFiles"]
                            }

    try:
        run_scenario(scenario())
    finally:
        if database is not None:
            database.close()


@pytest.mark.parametrize("stop_refused", [False, True])
def test_home_removal_stops_real_engines_before_deleting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_refused: bool
) -> None:
    from dinkster_supervisor import environment_removal
    from dinkster_supervisor.environment_runtime import engine_status, start_engine, stop_engine
    from dinkster_supervisor.environment_state import EnvironmentError
    from dinkster_supervisor.environment_stores import registry_path, volume
    from test_environment_transactions import _target

    root = tmp_path / "installation"
    store = tmp_path / "store"
    store.mkdir()
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    _target(root, 1)
    write_document(root / "environment.json", {"libraryRoot": str(root / "library")})
    (root / "store").write_text(str(store))
    write_document(store / "projects.json", {"format": "dinkster.store/1", "projects": [str(root)]})
    write_document(
        registry_path(), {"format": "dinkster.stores/1", "volumes": {volume(root): str(store)}}
    )
    start_engine(root, 1, "main", free_port())
    if stop_refused:

        def refuse(*args: Any, **kwargs: Any) -> None:
            raise EnvironmentError("Engine refuses shutdown")

        monkeypatch.setattr(environment_removal, "stop_engine", refuse)
    deleted = environment_removal.shutil.rmtree

    def ensure_stopped(path: Path, *args: Any, **kwargs: Any) -> None:
        if ".removal" in path.parts:
            assert all(row["state"] == "stopped" for row in engine_status(root))
        deleted(path, *args, **kwargs)

    monkeypatch.setattr(environment_removal.shutil, "rmtree", ensure_stopped)

    async def scenario() -> None:
        home = Home(default_root=root)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            await home.open(root, "main")
            plan = (
                await (
                    await client.post(
                        "/supervisor/installations/remove/plan", json={"root": str(root)}
                    )
                ).json()
            )["plan"]
            assert plan["refusal"] is None, plan
            response = await client.post(
                "/supervisor/installations/remove", json={"planId": plan["id"]}
            )
            assert response.status == 202, await response.text()
            assert home.setup._task is not None
            await home.setup._task
            result = await (
                await client.get(f"/supervisor/installations/jobs/{(await response.json())['id']}")
            ).json()
            if stop_refused:
                assert result["error"]["code"] == "stop-refused", result
                assert (root / "builds/1/python").is_dir()
                assert str(root) in json.loads((store / "projects.json").read_text())["projects"]
            else:
                assert result["state"] == "completed", result
                assert not (root / "builds/1").exists()
                assert all(row["state"] == "stopped" for row in engine_status(root))
                assert home.target is None

    try:
        run_scenario(scenario())
    finally:
        stop_engine(root, "main", generation=1)


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize(
    "failure",
    [
        "none",
        "refresh",
        "precommit",
        "source-cleanup",
        "source-cleanup-before",
        "source-cleanup-partial",
    ],
)
def test_home_move_checks_rechecks_cancels_and_moves_real_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from dinkster_supervisor import environment_move
    from dinkster_supervisor.environment_runtime import engine_status, stop_engine
    from dinkster_supervisor.environment_state import Generation, read_current

    fixture = build(tmp_path / "fixture", "fixture-cpu", free_port())
    monkeypatch.setattr(home_setup, "RELEASE_MIRROR", fixture["mirror"])
    monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "library"))
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    root = tmp_path / "installation"
    destination = tmp_path / "moved"
    launch = asyncio.create_subprocess_exec
    cancel = True

    async def process(executable: str, *arguments: str, **kwargs: Any):
        if arguments[:3] == ("-I", "-m", "dinkster_supervisor.environment"):
            script = (
                "from dinkster_supervisor import environment, environment_channel_signatures; "
                f"environment_channel_signatures.CHANNEL_KEYS = {KEYS!r}\n"
            )
            if failure.startswith("source-cleanup"):
                script += f"cleanup_failure = {failure!r}\n"
                script += """
from pathlib import Path
from dinkster_supervisor import environment_move
clean_source = environment_move._clean_source
def cleanup(path, journal):
    if cleanup_failure == 'source-cleanup':
        clean_source(path, journal)
    elif cleanup_failure == 'source-cleanup-partial':
        (Path(journal.relocation['sourceRoot']) / 'current').unlink()
    raise OSError('Source cleanup unavailable')
environment_move._clean_source = cleanup
"""
            if failure == "precommit":
                script += """
from dinkster_supervisor import environment_move
prepare = environment_move._prepare
def prepare_move(plan, path, journal):
    prepare(plan, path, journal)
    raise OSError('Move preparation unavailable')
environment_move._prepare = prepare_move
"""
            if cancel and "move" in arguments and "--yes" in arguments:
                script += """
import sys, time
from pathlib import Path
from dinkster_supervisor import environment_move
observe = environment_move.preparation_progress
def progress(stage, completed=0, total=0):
    if stage == 'moving' and completed == 1:
        marker = Path(sys.argv[sys.argv.index('--progress') + 1])
        marker.with_suffix('.boundary').touch()
        deadline = time.monotonic() + 30
        while not marker.with_name(marker.name + '.cancel').exists():
            if time.monotonic() > deadline:
                raise ValueError('test did not cancel move')
            time.sleep(0.01)
    observe(stage, completed, total)
environment_move.preparation_progress = progress
"""
            arguments = ("-I", "-c", script + "environment.main()", *arguments[3:])
        return await launch(executable, *arguments, **kwargs)

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", process)
    moved = Home._moved

    async def refresh(home: Home, source: Path, target: Path) -> None:
        await moved(home, source, target)
        if failure == "refresh" and source != target:
            raise OSError("Home refresh unavailable")

    monkeypatch.setattr(Home, "_moved", refresh)

    async def scenario() -> None:
        nonlocal cancel
        installed = await home_setup.environment_command(
            root,
            "setup",
            "--variant",
            "fixture-cpu",
            "--data",
            str(tmp_path / "store"),
            "--port",
            str(free_port()),
            "--yes",
        )
        assert installed["current"] == 1
        home = Home(default_root=root, watch_interval=0.01)
        path = "/supervisor/installations/move"
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            assert (await (await client.get("/supervisor/setup/active")).json()) == {
                "activeJob": None
            }
            await home.open(root, "main")
            for _ in range(600):
                if home.link.state == "ready":
                    break
                await asyncio.sleep(0.05)
            assert home.link.state == "ready", home.link.detail
            installations = (await (await client.get("/supervisor/installations")).json())[
                "installations"
            ]
            locator = next(row["locator"] for row in installations if row["root"] == str(root))
            protected = {p: p.read_bytes() for p in (root / "builds").rglob("*") if p.is_file()}
            for target, code in (
                ("", "empty-destination"),
                (str(tmp_path), "destination-exists"),
                (str(root / "child"), "inside-installation"),
                (str(tmp_path / "missing/child"), "parent-missing"),
                ("relative", "other"),
            ):
                response = await client.post(
                    path + "/plan", json={"root": str(root), "destination": target}
                )
                assert response.status == 200, await response.text()
                plan = (await response.json())["plan"]
                assert plan["refusal"]["code"] == code
                response = await client.post(path, json={"planId": plan["id"]})
                assert response.status == 409
                refused = await response.json()
                assert refused["error"] == refused["refusal"]["code"] == code
            with monkeypatch.context() as patch:
                patch.setattr(
                    environment_move.shutil, "disk_usage", lambda _: SimpleNamespace(free=0)
                )
                plan = (
                    await (
                        await client.post(
                            path + "/plan",
                            json={"root": str(root), "destination": str(destination)},
                        )
                    ).json()
                )["plan"]
                assert (
                    plan["refusal"]["code"] == "insufficient-space"
                    and plan["refusal"]["neededBytes"] > 0
                )
                response = await client.post(path, json={"planId": plan["id"]})
                assert response.status == 409
                repeated = (await response.json())["refusal"]
                assert repeated["code"] == "insufficient-space" and repeated["neededBytes"] > 0
            assert {p: p.read_bytes() for p in protected} == protected
            appeared = tmp_path / "appeared"
            plan = (
                await (
                    await client.post(
                        path + "/plan", json={"root": str(root), "destination": str(appeared)}
                    )
                ).json()
            )["plan"]
            assert plan["refusal"] is None
            appeared.mkdir()
            response = await client.post(path, json={"planId": plan["id"]})
            assert (
                response.status == 409
                and (await response.json())["refusal"]["code"] == "destination-exists"
            )
            for expected in ("cancelled", "failed" if failure == "precommit" else "completed"):
                plan = (
                    await (
                        await client.post(
                            path + "/plan",
                            json={"root": str(root), "destination": str(destination)},
                        )
                    ).json()
                )["plan"]
                assert plan["refusal"] is None, plan
                response = await client.post(path, json={"planId": plan["id"]})
                assert response.status == 202, await response.text()
                job = await response.json()
                assert job["locator"] == locator and job["folderName"] == "installation"
                job_path = "/supervisor/installations/jobs/" + job["id"]
                progress = home_setup.dinkster_home() / "setup-jobs" / (job["id"] + ".json")
                requested = False
                for _ in range(600):
                    job = await (await client.get(job_path)).json()
                    if (
                        expected == "cancelled"
                        and not requested
                        and progress.with_suffix(".boundary").exists()
                    ):
                        active = await (await client.get("/supervisor/setup/active")).json()
                        assert active["activeJob"]["id"] == job["id"]
                        assert active["activeJob"]["root"] == str(root)
                        assert active["activeJob"]["locator"] == locator
                        assert (await client.delete(job_path)).status == 202
                        requested = True
                    if job["state"] not in {"running", "cancelling"}:
                        break
                    await asyncio.sleep(0.05)
                assert job["state"] == expected, job
                selected = destination if expected == "completed" else root
                assert read_current(selected) == 1
                assert (
                    Generation.read(selected / "builds/1/build.json").drift(selected / "builds/1")
                    == ()
                )
                assert any(row["state"] == "ready" for row in engine_status(selected))
                assert home.target is not None and home.target.root == selected
                assert all(target.root == selected for target in home.opened)
                if expected != "completed":
                    assert read_current(destination) is None
                    assert job["installation"] is None
                    assert requested if cancel else job["error"]["code"] == "move-failed"
                else:
                    assert job["installation"]["root"] == str(destination)
                    assert job["root"] == str(root)
                    installations = (await (await client.get("/supervisor/installations")).json())[
                        "installations"
                    ]
                    moved_locator = next(
                        row["locator"] for row in installations if row["root"] == str(destination)
                    )
                    assert job["installation"]["locator"] == moved_locator
                    assert job["installation"]["folderName"] == "moved"
                    assert environment_move.moved_to(root) == destination
                    assert read_current(root) == (1 if failure == "source-cleanup-before" else None)
                    with pytest.raises(ValueError, match="moved to"):
                        await home_setup.environment_command(root, "status")
                    if failure != "none":
                        assert job["error"]["code"] == "move-cleanup-failed"
                        assert job["error"]["detail"] == (
                            "Home refresh unavailable"
                            if failure == "refresh"
                            else "Source cleanup unavailable"
                        )
                    else:
                        assert job["error"] is None
                cancel = False

    try:
        run_scenario(scenario())
    finally:
        stop_engine(destination if (destination / "current").exists() else root, "main")


@pytest.fixture
def development_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from dinkster_workers.boundary import PROTOCOL_VERSION

    source, index = tmp_path / "source", tmp_path / "index"
    source.mkdir()
    index.mkdir()
    wheel(index, "fixture_base", "1.0", 37)
    engine = wheel(index, "fixture_engine", "1.0", 41, engine=True)
    with zipfile.ZipFile(engine) as archive:
        for name in archive.namelist():
            if name.startswith("dinkster/"):
                archive.extract(name, source)

    def project(path: Path, name: str, extra: str = "") -> None:
        package = path / name.replace("-", "_")
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("")
        (path / "pyproject.toml").write_text(
            f'[project]\nname="{name}"\nversion="1.0"\nrequires-python=">=3.12"\n'
            + extra
            + '\n[build-system]\nrequires=["hatchling"]\nbuild-backend="hatchling.build"\n'
        )

    project(
        source,
        "dinkster",
        '[dependency-groups]\nengine-base=["fixture-base==1.0"]\n'
        '[tool.uv.workspace]\nmembers=["packages/*"]\n'
        '[tool.dinkster]\nengine-capabilities=["bound-endpoint/1","build-metadata/1"]\n'
        '[tool.hatch.build.targets.wheel.force-include]\n"runtime.pth"="runtime.pth"\n',
    )
    # Reuse installed worker dependencies without copying their payloads into every snapshot.
    (source / "runtime.pth").write_text(
        "\n".join(str(Path(path).resolve()) for path in sys.path if path) + "\n"
    )
    for name in ("dinkster-api", "dinkster-engine", "dinkster-supervisor", "dinkster-workers"):
        project(source / "packages" / name, name)
    boundary = source / "packages/dinkster-workers/src/dinkster_workers/boundary.py"
    boundary.parent.mkdir(parents=True)
    boundary.write_text(f"PROTOCOL_VERSION = {PROTOCOL_VERSION}\n")
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(index))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    subprocess.run(["uv", "lock", "--offline"], cwd=source, check=True, capture_output=True)
    lock = source / "uv.lock"
    text = lock.read_text()
    for path in index.glob("*.whl"):
        text = text.replace(
            f'path = "{path.as_posix()}"',
            f'path = "{path.as_posix()}", hash = "{content_digest(path)}"',
        )
    lock.write_text(text)
    return source


@pytest.mark.parametrize("cancel", [False, True])
def test_home_development_build_records_history_and_restores_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, development_checkout: Path, cancel: bool
) -> None:
    from dinkster_supervisor.environment_local import DEFAULT_VARIANTS
    from dinkster_supervisor.environment_runtime import engine_status, stop_engine
    from dinkster_supervisor.environment_state import Generation, read_current

    variant = {"win32": "win-cpu", "darwin": "mac-arm64"}.get(sys.platform, "linux-cpu")
    monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "library"))
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    root = tmp_path / "installation"
    source = development_checkout
    editor = tmp_path / "editor"
    editor.mkdir()
    (editor / "index.html").write_text("<main>Selected source editor</main>")
    variants = tmp_path / "variants.toml"
    # Exercise the shared build and activation without unrelated engine dependencies.
    variants.write_text(
        "\n".join(
            'packages = ["fixture-base"]' if line.startswith("packages =") else line
            for line in DEFAULT_VARIANTS.read_text().splitlines()
        )
        + "\n"
    )
    launch = asyncio.create_subprocess_exec

    async def process(executable: str, *arguments: str, **kwargs: Any):
        if (
            arguments[:3] == ("-I", "-m", "dinkster_supervisor.environment")
            and "develop" in arguments
        ):
            arguments = (*arguments, "--variants", str(variants), "--python", sys.executable)
        if (
            cancel
            and arguments[:3] == ("-I", "-m", "dinkster_supervisor.environment")
            and "develop" in arguments
            and "--yes" in arguments
            and "--progress" in arguments
        ):
            arguments = (
                "-I",
                "-c",
                """
import sys, time
from pathlib import Path
from dinkster_supervisor import environment
observe = environment.preparation_progress
def progress(stage, completed=0, total=0):
    if stage == 'starting-engine':
        marker = Path(sys.argv[sys.argv.index('--progress') + 1])
        marker.with_suffix('.boundary').touch()
        deadline = time.monotonic() + 30
        while not marker.with_name(marker.name + '.cancel').exists():
            if time.monotonic() > deadline:
                raise ValueError('test did not cancel development build')
            time.sleep(0.01)
    observe(stage, completed, total)
environment.preparation_progress = progress
environment.main()
""",
                *arguments[3:],
            )
        return await launch(executable, *arguments, **kwargs)

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", process)

    async def scenario() -> None:
        assert (
            await home_setup.environment_command(
                root,
                "develop",
                "--source",
                str(source),
                "--variant",
                variant,
                "--data",
                str(tmp_path / "store"),
                "--port",
                str(free_port()),
                "--name",
                "Feature branch",
                "--yes",
            )
        )["current"] == 1
        history_before = {p.name: p.read_bytes() for p in (root / "history").iterdir()}
        serve = source / "dinkster/serve.py"
        serve.write_text(
            serve.read_text().replace(
                'body = {"ok": True}', 'body = {"ok": True, "source": "selected checkout"}'
            )
        )
        home = Home()
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            path = "/supervisor/installations/development"
            response = await client.post(
                path + "/plan",
                json={
                    "root": str(root),
                    "engine": {"kind": "folder", "location": str(source)},
                    "editor": {"kind": "folder", "location": str(editor)},
                    "name": "Source build",
                },
            )
            assert response.status == 200, await response.text()
            plan = (await response.json())["plan"]
            assert not plan["refusals"] and plan["refusal"] is None, plan
            (editor / "index.html").write_text("<main>Changed after review</main>")
            response = await client.post(path, json={"planId": plan["id"]})
            assert (
                response.status == 409
                and (await response.json())["refusal"]["code"] == "plan-changed"
            )
            (editor / "index.html").write_text("<main>Selected source editor</main>")
            response = await client.post(path, json={"planId": plan["id"]})
            assert response.status == 202, await response.text()
            job = await response.json()
            progress = home_setup.dinkster_home() / "setup-jobs" / (job["id"] + ".json")
            requested = False
            for _ in range(2400):
                job = await (await client.get("/supervisor/installations/jobs/" + job["id"])).json()
                if cancel and not requested and progress.with_suffix(".boundary").exists():
                    response = await client.delete("/supervisor/installations/jobs/" + job["id"])
                    assert response.status == 202
                    requested = True
                if job["state"] not in {"running", "cancelling"}:
                    break
                await asyncio.sleep(0.05)
            if cancel:
                assert requested and job["state"] == "cancelled", job
                assert job["installation"] is None and read_current(root) == 1
                assert Generation.read(root / "builds/1/build.json").drift(root / "builds/1") == ()
                assert any(row["state"] == "ready" for row in engine_status(root))
                assert {
                    p.name: p.read_bytes() for p in (root / "history").iterdir()
                } == history_before
                assert not progress.exists()
                assert not progress.with_name(progress.name + ".cancel").exists()
                return
            assert job["state"] == "completed", json.dumps(job)
            installations = await (await client.get("/supervisor/installations")).json()
            assert [(row["root"], row.get("name")) for row in installations["installations"]] == [
                (str(root), "Source build")
            ]
            engine_url = str(
                next(row for row in engine_status(root) if row["name"] == "main")["url"]
            )
            response = await client.session.get(engine_url + "/")
            assert response.status == 200
            assert await response.text() == "<main>Selected source editor</main>"
            response = await client.session.get(engine_url + "/api/health")
            assert (await response.json())["source"] == "selected checkout"
            history = await (
                await client.get("/supervisor/installations/history", params={"root": str(root)})
            ).json()
            entries = history["history"]
            assert entries[-1]["buildKind"] == "development", entries[-1]
            metadata = entries[-1]["snapshot"]["metadata"]
            assert json.loads(metadata["development-sources.json"])["frontendRoot"] == str(editor)
            assert (root / "builds/1/build.json").is_file()
            response = await client.get(
                "/supervisor/installations/restore", params={"root": str(root), "entry": "1"}
            )
            restore = (await response.json())["plan"]
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from dinkster_security.auth import Principal, install_auth
            from dinkster_security.forwarding import CALLER_HEADER, sign_caller
            from yarl import URL

            signer = Ed25519PrivateKey.generate()
            app = create_home_app(Home(default_root=root), frontend=None)
            install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
            target = (
                URL("/supervisor/installations/restore")
                .with_query(root=str(root), entry="1")
                .raw_path_qs
            )
            async with TestClient(TestServer(app)) as remote:
                for details in (False, True, False):
                    permissions = {"manage-software"}
                    if details:
                        permissions.add("see-machine-details")
                    response = await remote.get(
                        target,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                Principal("person", {}, machine_permissions=frozenset(permissions)),
                                method="GET",
                                target=target,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    assert response.status == 200, await response.text()
                    public = (await response.json())["plan"]
                    assert public["exact"] is True
                    snapshot = public["alternatives"][0]["snapshot"]
                    assert snapshot["engine"]["version"] == "1.0"
                    if details:
                        assert public["root"] == str(root)
                        assert snapshot == restore["alternatives"][0]["snapshot"]
                    else:
                        assert str(tmp_path) not in json.dumps(public)
                        assert public["folderName"] == root.name
                        assert "development-sources.json" not in snapshot["metadata"]
                        assert json.loads(snapshot["metadata"]["base-manifest.json"])["python"]
                        assert "dinkster_engine-1.0-py3-none-any.whl" in {
                            row["filename"]
                            for row in json.loads(snapshot["metadata"]["installed-wheels.json"])[
                                "wheels"
                            ]
                        }
            response = await client.post(
                "/supervisor/installations/restore",
                json={"planId": restore["alternatives"][0]["planId"]},
            )
            assert response.status == 202, await response.text()
            job = await response.json()
            for _ in range(600):
                job = await (await client.get("/supervisor/installations/jobs/" + job["id"])).json()
                if job["state"] not in {"running", "cancelling"}:
                    break
                await asyncio.sleep(0.05)
            assert job["state"] == "completed", job
            current = (root / "current").read_text().strip()
            assert current == "3"
            installations = await (await client.get("/supervisor/installations")).json()
            assert [(row["root"], row.get("name")) for row in installations["installations"]] == [
                (str(root), "Source build")
            ]
            restored = json.loads(
                (root / "builds" / current / "development-sources.json").read_text()
            )
            assert "frontendRoot" not in restored
            engine_url = str(
                next(row for row in engine_status(root) if row["name"] == "main")["url"]
            )
            response = await client.session.get(engine_url + "/api/generation")
            assert (await response.json())["generation"] == str(root / "builds" / current)
            response = await client.session.get(engine_url + "/api/health")
            assert "source" not in await response.json()
            assert (await client.session.get(engine_url + "/")).status == 404

    try:
        run_scenario(scenario())
    finally:
        stop_engine(root, "main")


def test_home_source_field_refusals_and_destination_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_server
) -> None:
    from dinkster_supervisor import home_sources

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({tmp_path}))
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            response = await client.post(
                "/supervisor/installations/development/plan",
                json={
                    "root": str(tmp_path),
                    "engine": {"kind": "folder", "location": ""},
                    "packs": [{"kind": "folder", "location": str(tmp_path / "missing")}],
                    "editor": {"kind": "dev", "location": "https://example.com"},
                },
            )
            assert response.status == 200, await response.text()
            plan = (await response.json())["plan"]
            assert {field: row["code"] for field, row in plan["refusals"].items()} == {
                "engine.location": "empty-source",
                "packs.0.location": "invalid-source",
                "editor.location": "remote-dev-server",
            }
            response = await client.post(
                "/supervisor/installations/development", json={"planId": plan["id"]}
            )
            assert (
                response.status == 409 and (await response.json())["refusals"] == plan["refusals"]
            )
            for engine, packs, editor, expected in (
                (
                    {"kind": "git", "location": "https://example.com/repo.git", "version": ""},
                    [{"kind": "git", "location": "https://example.com/pack.git", "live": True}],
                    {"kind": "dev", "location": "not an origin"},
                    {"engine.version", "packs.0.live", "editor.location"},
                ),
                (None, [None], {"kind": "unknown"}, {"engine", "packs.0", "editor"}),
                (
                    {"kind": "git", "location": git_server["url"], "version": "absent"},
                    [],
                    {"kind": "released"},
                    {"engine.version"},
                ),
                (
                    {"kind": "git", "location": git_server["url"], "version": "bad\nref"},
                    [],
                    {"kind": "released"},
                    {"engine.version"},
                ),
                (
                    {"kind": "git", "location": git_server["url"], "version": "0" * 40},
                    [],
                    {"kind": "released"},
                    {"engine.version"},
                ),
                (
                    {"kind": "git", "location": git_server["url"], "version": "main"},
                    [],
                    {"kind": "released"},
                    {"engine.location"},
                ),
                (
                    {
                        "kind": "git",
                        "location": git_server["url"] + "#subdirectory=missing",
                        "version": "main",
                    },
                    [],
                    {"kind": "released"},
                    {"engine.location"},
                ),
            ):
                response = await client.post(
                    "/supervisor/installations/development/plan",
                    json={
                        "root": str(tmp_path),
                        "engine": engine,
                        "packs": packs,
                        "editor": editor,
                    },
                )
                assert response.status == 200, await response.text()
                refusals = (await response.json())["plan"]["refusals"]
                assert set(refusals) == expected
                assert all(row["code"] == "invalid-source" for row in refusals.values())
            monkeypatch.setattr(
                home_sources.shutil,
                "disk_usage",
                lambda folder: SimpleNamespace(free=12345 if folder == tmp_path else 0),
            )
            path = "/supervisor/installations/space"
            response = await client.get(
                path, params={"destination": str(tmp_path / "not/yet/created")}
            )
            assert (await response.json())["freeBytes"] == 12345

            def unknown(_: Path) -> None:
                raise OSError("unknown disk")

            monkeypatch.setattr(home_sources.shutil, "disk_usage", unknown)
            response = await client.get(path, params={"destination": str(tmp_path)})
            assert (await response.json())["freeBytes"] is None

    run_scenario(scenario())


@pytest.mark.parametrize("request_kind", ["plan", "cancelled-plan", "start"])
def test_home_shutdown_reaps_pending_setup_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request_kind: str
) -> None:
    launch = asyncio.create_subprocess_exec
    children: list[asyncio.subprocess.Process] = []
    ready = asyncio.Event()
    calls = 0

    async def stalled(*_args: object, **kwargs: Any) -> asyncio.subprocess.Process:
        nonlocal calls
        calls += 1
        if request_kind == "start" and calls == 1:
            return await launch(sys.executable, "-I", "-c", "print('{}')", **kwargs)
        child = await launch(
            sys.executable,
            "-I",
            "-c",
            "import sys, threading; sys.stdout.buffer.write(b'ready\\n'); "
            "sys.stdout.buffer.flush(); threading.Event().wait()",
            **kwargs,
        )
        children.append(child)
        assert child.stdout is not None
        assert await child.stdout.readline() == b"ready\n"
        ready.set()
        return child

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", stalled)
    monkeypatch.setattr(
        home_setup,
        "setup_facts",
        lambda root, channel, _variant: {
            "root": str(root),
            "channel": channel,
            "engineRelease": "engine",
            "baseId": "base",
            "variant": "linux-cpu",
            "refusal": None,
            "gpus": [],
        },
    )
    monkeypatch.setattr(home_setup, "library_refusal", lambda _root: None)

    async def scenario() -> None:
        home = Home()
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            if request_kind == "start":
                response = await client.get(
                    "/supervisor/setup", params={"root": str(tmp_path / "new")}
                )
                plan = (await response.json())["plan"]
                request = asyncio.ensure_future(
                    client.post("/supervisor/setup", json={"planId": plan["id"]})
                )
            else:
                request = asyncio.ensure_future(
                    home.setup.plan(tmp_path / "new", "nightly", None)
                    if request_kind == "cancelled-plan"
                    else client.get("/supervisor/setup", params={"root": str(tmp_path / "new")})
                )
            closing = None
            try:
                await asyncio.wait_for(ready.wait(), timeout=30)
                if request_kind == "cancelled-plan":
                    request.cancel()
                closing = asyncio.ensure_future(client.post("/supervisor/shutdown"))
                response = await asyncio.wait_for(asyncio.shield(closing), timeout=30)
                assert response.status == 200
                assert (await response.json())["status"] == "stopped"
                assert len(children) == 1 and children[0].returncode is not None
                assert home.setup.active_job is None
                response = await client.get(
                    "/supervisor/setup", params={"root": str(tmp_path / "later")}
                )
                assert response.status == 400
                assert (await response.json())["error"] == "home-stopping"
                assert len(children) == 1
            finally:
                for child in children:
                    if child.returncode is None:
                        child.kill()
                    await child.wait()
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
                if closing is not None:
                    await closing

    run_scenario(scenario())


def test_home_git_refs_timeout_terminates_child(monkeypatch: pytest.MonkeyPatch) -> None:
    from dinkster_supervisor import home_sources

    launch = asyncio.create_subprocess_exec
    children: list[asyncio.subprocess.Process] = []

    async def stalled(*_args: object, **kwargs: Any):
        process = await launch(sys.executable, "-I", "-c", "import time; time.sleep(60)", **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(home_sources.asyncio, "create_subprocess_exec", stalled)
    monkeypatch.setattr(home_sources, "GIT_REFS_TIMEOUT", 0.1)

    async def scenario() -> None:
        async with TestClient(TestServer(create_home_app(Home(), frontend=None))) as client:
            path = "/supervisor/installations/git-refs"
            response = await client.get(path, params={"address": "not git"})
            assert (await response.json())["refusal"][
                "code"
            ] == "not-git-address" and children == []
            response = await client.get(path, params={"address": "https://example.com/repo.git"})
            assert (await response.json())["refusal"] == {"code": "timeout"}
            assert len(children) == 1 and children[0].returncode is not None

    run_scenario(scenario())


def test_home_git_refs_preserves_symbolic_default_branch(
    git_server, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pygit2

    repository = pygit2.Repository(git_server["root"] / "source.git")
    repository.references.create("refs/heads/aaa-same-commit", git_server["commits"]["main"])
    repository.free()
    launch = asyncio.create_subprocess_exec

    async def trusted(executable: str, *arguments: str, **kwargs: Any):
        certificate = str(git_server["root"] / "certificate.pem")
        if sys.platform != "win32" and arguments[:2] == ("-I", "-c"):
            arguments = (
                "-I",
                "-c",
                f"import pygit2; pygit2.settings.ssl_cert_file={certificate!r}; " + arguments[2],
                *arguments[3:],
            )
        return await launch(executable, *arguments, **kwargs)

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", trusted)

    async def scenario() -> None:
        async with TestClient(TestServer(create_home_app(Home(), frontend=None))) as client:
            response = await client.get(
                "/supervisor/installations/git-refs", params={"address": git_server["url"]}
            )
            observed = await response.json()
            assert observed["refusal"] is None, observed
            assert observed["defaultBranch"] == "main"
            assert "aaa-same-commit" in observed["branches"] and "main" in observed["branches"]
            assert "release" in observed["tags"]

    run_scenario(scenario())


def test_retained_setup_job_discovery_does_not_wait_for_planning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocked_plan(
            self: home_setup.SetupJobs,
            root: Path | None,
            channel: str,
            variant: str | None,
            name: str | None = None,
            *,
            plan_id: str | None = None,
        ) -> dict[str, object]:
            entered.set()
            await release.wait()
            return {"refusal": None}

        monkeypatch.setattr(home_setup.SetupJobs, "plan", blocked_plan)
        home = Home(installations=frozenset)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            planning = asyncio.ensure_future(client.get("/supervisor/setup"))
            try:
                await entered.wait()
                response = await client.get("/supervisor/setup/active")
                assert response.status == 200
                assert await response.json() == {"activeJob": None}
                assert not planning.done()
            finally:
                release.set()
                response = await planning
                assert response.status == 200

    run_scenario(scenario())


@pytest.mark.parametrize(
    "outcome", ["complete", "disabled", "deferred", "cancelled", "late", "error"]
)
def test_installation_cleanup_keeps_cli_outcome_and_transaction_cancellation(
    cleanup_project: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    root = cleanup_project
    if outcome == "disabled":
        write_document(root / "cleanup.json", {"format": "dinkster.cleanup/1", "automatic": False})
    elif outcome == "deferred":
        binding = root / "runtime/2/old.json"
        binding.parent.mkdir(parents=True)
        binding.write_text("invalid runtime binding")
    elif outcome == "error":
        (root / "current").write_text("invalid current")
    protected = {
        path: path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
        and not any(path.is_relative_to(root / "builds" / str(number)) for number in (2, 7))
    }
    launch = asyncio.create_subprocess_exec
    commands: list[tuple[str, ...]] = []
    registered = True

    async def process(executable: str, *arguments: str, **kwargs: Any):
        commands.append(arguments)
        if outcome in {"cancelled", "late"}:
            boundary = (
                "quarantining-old-versions" if outcome == "cancelled" else "deleting-old-versions"
            )
            completed = 1 if outcome == "cancelled" else 0
            script = f"""
import sys, time
from pathlib import Path
from dinkster_supervisor import environment, environment_collection
observe = environment_collection.preparation_progress
def progress(stage, completed=0, total=0):
    if stage == {boundary!r} and completed == {completed}:
        marker = Path(sys.argv[sys.argv.index('--progress') + 1])
        marker.with_suffix('.boundary').touch()
        deadline = time.monotonic() + 30
        while not marker.with_name(marker.name + '.cancel').exists():
            if time.monotonic() > deadline:
                raise ValueError('test did not cancel cleanup')
            time.sleep(0.01)
    observe(stage, completed, total)
environment_collection.preparation_progress = progress
environment.main()
"""
            arguments = ("-I", "-c", script, *arguments[3:])
        return await launch(executable, *arguments, **kwargs)

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", process)

    async def scenario() -> None:
        nonlocal registered
        home = Home(installations=lambda: frozenset({root}) if registered else frozenset())
        path = "/supervisor/installations/cleanup"
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            before_link = home.link.status_wire()
            for params, expected in (
                ({"root": "relative"}, 400),
                ({"root": str(root.parent / "unknown")}, 404),
                ({"root": str(root), "automatic": "off"}, 400),
                ({"root": str(root), "host": "wsl"}, 400),
            ):
                assert (await client.get(path, params=params)).status == expected
            response = await client.get(path, params={"root": str(root)})
            assert response.status == 200, await response.text()
            plan = (await response.json())["plan"]
            assert commands == []
            assert {p: p.read_bytes() for p in protected} == protected
            registered = False
            assert (await client.post(path, json={"planId": plan["id"]})).status == 409
            registered = True
            for other in (
                "/supervisor/setup",
                "/supervisor/installations/check",
                "/supervisor/installations/update",
            ):
                assert (await client.post(other, json={"planId": plan["id"]})).status == 404
            for extra in ({"root": str(root)}, {"automatic": False}, {"argv": ["gc"]}):
                assert (await client.post(path, json={"planId": plan["id"], **extra})).status == 400
            response = await client.post(path, json={"planId": plan["id"]})
            assert response.status == 202, await response.text()
            job = await response.json()
            job_path = "/supervisor/installations/jobs/" + job["id"]
            progress = home_setup.dinkster_home() / "setup-jobs" / (job["id"] + ".json")
            cancelled = False
            for _ in range(600):
                job = await (await client.get(job_path)).json()
                if (
                    outcome in {"cancelled", "late"}
                    and not cancelled
                    and progress.with_suffix(".boundary").exists()
                ):
                    assert job["progress"]["stage"] in {
                        "quarantining-old-versions",
                        "committing-cleanup",
                    }
                    assert (await client.post(path, json={"planId": plan["id"]})).status == 409
                    assert (await client.delete(job_path)).status == 202
                    cancelled = True
                if job["state"] not in {"running", "cancelling"}:
                    break
                await asyncio.sleep(0.05)
            if outcome == "cancelled":
                assert cancelled and job["state"] == "cancelled", job
            elif outcome == "error":
                assert job["state"] == "failed" and "current" in job["error"]["message"], job
            else:
                assert job["state"] == "completed", job
                assert job["result"]["status"] == ("complete" if outcome == "late" else outcome), (
                    job
                )
                if outcome == "late":
                    assert cancelled
            assert (
                not progress.exists() and not progress.with_name(progress.name + ".cancel").exists()
            )
            for number in (2, 7):
                retained = outcome in {"disabled", "cancelled", "error"} or (
                    outcome == "deferred" and number == 2
                )
                assert (root / "builds" / str(number)).exists() == retained
            assert {p: p.read_bytes() for p in protected} == protected
            assert home.target is None and home.link.status_wire() == before_link
            if outcome == "cancelled":
                monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", launch)
                response = await client.post(path, json={"planId": plan["id"]})
                assert response.status == 202
                retry = await response.json()
                for _ in range(600):
                    retry = await (
                        await client.get("/supervisor/installations/jobs/" + retry["id"])
                    ).json()
                    if retry["state"] not in {"running", "cancelling"}:
                        break
                    await asyncio.sleep(0.05)
                assert retry["state"] == "completed" and retry["result"]["status"] == "complete", (
                    retry
                )
                assert sorted(p.name for p in (root / "builds").iterdir()) == ["1", "3"]

    run_scenario(scenario())


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize("opened", [False, True])
def test_installation_check_reports_drift_and_cancels_without_changing_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opened: bool
) -> None:
    from dinkster_supervisor.environment_runtime import engine_status, stop_engine

    fixture = build(tmp_path / "fixture", "fixture-cpu", free_port())
    monkeypatch.setattr(home_setup, "RELEASE_MIRROR", fixture["mirror"])
    monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "library"))
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    root = tmp_path / "installation"
    cancel = False
    registered = True
    launch = asyncio.create_subprocess_exec

    async def signed_process(executable: str, *arguments: str, **kwargs: Any):
        if arguments[:3] == ("-I", "-m", "dinkster_supervisor.environment"):
            script = (
                "from dinkster_supervisor import environment, environment_channel_signatures; "
                f"environment_channel_signatures.CHANNEL_KEYS = {KEYS!r}\n"
            )
            if cancel and "doctor" in arguments:
                script += """
import sys, time
from pathlib import Path
from dinkster_supervisor import environment_state
observe = environment_state.preparation_progress
def progress(stage, completed=0, total=0):
    observe(stage, completed, total)
    if stage == 'checking-unexpected-files':
        marker = Path(sys.argv[sys.argv.index('--progress') + 1])
        marker.with_suffix('.boundary').touch()
        deadline = time.monotonic() + 30
        while not marker.with_name(marker.name + '.cancel').exists():
            if time.monotonic() > deadline:
                raise ValueError('test did not cancel the check')
            time.sleep(0.01)
        observe(stage, completed, total)
environment_state.preparation_progress = progress
"""
            arguments = ("-I", "-c", script + "environment.main()", *arguments[3:])
        return await launch(executable, *arguments, **kwargs)

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", signed_process)

    async def scenario() -> None:
        nonlocal cancel, registered
        installed = await home_setup.environment_command(
            root,
            "setup",
            "--channel",
            "nightly",
            "--variant",
            "fixture-cpu",
            "--data",
            str(tmp_path / "store"),
            "--port",
            str(free_port()),
            "--yes",
        )
        assert installed["current"] == 1
        await asyncio.to_thread(stop_engine, root, "main")
        home = Home(installations=lambda: frozenset({root}) if registered else frozenset())
        path = "/supervisor/installations/check"
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            if opened:
                await home.open(root, "main")
                for _ in range(600):
                    if home.link.state == "ready":
                        break
                    await asyncio.sleep(0.05)
                assert home.link.state == "ready", home.link.detail
            before = {
                name: (root / name).read_bytes()
                for name in ("current", "environment.json", "builds/1/build.json")
            }
            before_engines = engine_status(root)
            before_link = home.link.status_wire()
            before_target = home.target
            changed = root / "builds/1/constraints.txt"
            original = changed.read_bytes()
            for params, status in (
                ({"root": "relative"}, 400),
                ({"root": str(tmp_path / "unknown")}, 404),
                ({"root": str(root), "host": "wsl"}, 400),
            ):
                assert (await client.get(path, params=params)).status == status
            response = await client.get(path, params={"root": str(root)})
            assert response.status == 200, await response.text()
            plan_id = (await response.json())["plan"]["id"]
            registered = False
            assert (await client.post(path, json={"planId": plan_id})).status == 409
            registered = True
            for other in (
                "/supervisor/setup",
                "/supervisor/installations/update",
                "/supervisor/installations/restore",
            ):
                assert (await client.post(other, json={"planId": plan_id})).status == 404
            assert (
                await client.post(path, json={"planId": plan_id, "root": str(root)})
            ).status == 400
            for expected in ("clean", "drift", "cancelled", "clean", "error"):
                cancel = expected == "cancelled"
                changed.write_bytes(original + b"\n" if expected == "drift" else original)
                if expected == "error":
                    (root / "current").write_text("invalid\n")
                response = await client.post(path, json={"planId": plan_id})
                assert response.status == 202, await response.text()
                job = await response.json()
                job_path = "/supervisor/installations/jobs/" + job["id"]
                progress = home_setup.dinkster_home() / "setup-jobs" / (job["id"] + ".json")
                requested = False
                for _ in range(600):
                    job = await (await client.get(job_path)).json()
                    if (
                        cancel
                        and not requested
                        and progress.with_suffix(".boundary").exists()
                        and job["progress"] is not None
                        and job["progress"]["stage"] == "checking-unexpected-files"
                    ):
                        assert job["progress"]["stage"] == "checking-unexpected-files"
                        assert (await client.post(path, json={"planId": plan_id})).status == 409
                        assert (
                            await client.post("/supervisor/setup", json={"planId": plan_id})
                        ).status == 409
                        assert (await client.delete(job_path)).status == 202
                        requested = True
                    if job["state"] not in {"running", "cancelling"}:
                        break
                    await asyncio.sleep(0.05)
                if expected == "cancelled":
                    assert requested and job["state"] == "cancelled", job
                elif expected == "error":
                    assert job["state"] == "failed" and "current" in job["error"]["message"], job
                    (root / "current").write_bytes(before["current"])
                else:
                    assert job["state"] == "completed" and job["result"]["status"] == expected, job
                    assert job["result"]["changes"] == (
                        ["modified: constraints.txt"] if expected == "drift" else []
                    )
                assert (
                    not progress.exists()
                    and not progress.with_name(progress.name + ".cancel").exists()
                )
                assert {name: (root / name).read_bytes() for name in before} == before
                assert changed.read_bytes() == (
                    original + b"\n" if expected == "drift" else original
                )
                assert engine_status(root) == before_engines
                assert home.link.status_wire() == before_link and home.target == before_target

    try:
        run_scenario(scenario())
    finally:
        stop_engine(root, "main")


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("operation", ["update", "restore"])
def test_installation_job_binds_review_and_cancels_real_cli_without_opening_stopped_installation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opened: bool, operation: str
) -> None:
    from dinkster_supervisor.environment_runtime import (
        engine_assignments,
        engine_status,
        stop_engine,
    )

    fixture = build(tmp_path / "fixture", "fixture-cpu", free_port())
    monkeypatch.setattr(home_setup, "RELEASE_MIRROR", fixture["mirror"])
    monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "library"))
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    root = tmp_path / "installation"
    cancel = True
    change_before_launch = False
    launch = asyncio.create_subprocess_exec

    async def signed_process(executable: str, *arguments: str, **kwargs: Any):
        if change_before_launch and operation in arguments and "--yes" in arguments:
            settings_path = root / "environment.json"
            changed = json.loads(settings_path.read_text())
            changed["responseCompression"] = True
            write_document(settings_path, changed)
        if arguments[:3] == ("-I", "-m", "dinkster_supervisor.environment"):
            script = (
                "from dinkster_supervisor import environment, environment_channel_signatures; "
                f"environment_channel_signatures.CHANNEL_KEYS = {KEYS!r}\n"
            )
            if cancel and operation in arguments and "--yes" in arguments:
                module = "environment_restore" if operation == "restore" else "environment"
                script += f"from dinkster_supervisor import {module} as observed\n"
                script += """
import sys, time
from pathlib import Path
observe = observed.preparation_progress
def progress(stage, completed=0, total=0):
    if stage == 'starting-engine':
        marker = Path(sys.argv[sys.argv.index('--progress') + 1])
        marker.with_suffix('.boundary').touch()
        deadline = time.monotonic() + 30
        while not marker.with_name(marker.name + '.cancel').exists():
            if time.monotonic() > deadline:
                raise ValueError('test did not cancel at activation boundary')
            time.sleep(0.01)
    observe(stage, completed, total)
observed.preparation_progress = progress
"""
            arguments = ("-I", "-c", script + "environment.main()", *arguments[3:])
        return await launch(executable, *arguments, **kwargs)

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", signed_process)

    async def scenario() -> None:
        nonlocal cancel, change_before_launch
        installed = await home_setup.environment_command(
            root,
            "setup",
            "--channel",
            "nightly",
            "--variant",
            "fixture-cpu",
            "--data",
            str(tmp_path / "store"),
            "--port",
            str(free_port()),
            "--yes",
        )
        assert installed["current"] == 1
        channel = Path(fixture["mirror"]) / "channels/nightly.json"
        original_channel = channel.read_bytes()
        channel.write_bytes(Path(fixture["updatedChannel"]).read_bytes())
        if operation == "restore":
            assert (await home_setup.environment_command(root, "update", "--yes"))["current"] == 2
        await asyncio.to_thread(stop_engine, root, "main")
        current = 2 if operation == "restore" else 1
        settings = (root / "environment.json").read_bytes()
        previous = (root / "builds" / str(current) / "build.json").read_bytes()
        home = Home(watch_interval=0.01)
        path = "/supervisor/installations/" + operation
        params = {"root": str(root), **({"entry": "1"} if operation == "restore" else {})}
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            if opened:
                await home.open(root, "main")
                for _ in range(600):
                    if home.link.state == "ready":
                        break
                    await asyncio.sleep(0.05)
                assert home.link.state == "ready", home.link.detail
            for invalid_params, expected in (
                ({"root": str(tmp_path / "unknown")}, 404),
                ({"root": "relative"}, 400),
                ({"root": str(root), "command": "stop"}, 400),
            ):
                assert (await client.get(path, params=invalid_params)).status == expected
            if operation == "restore":
                for entry in ("", "0", "-1", "unknown"):
                    assert (
                        await client.get(path, params={"root": str(root), "entry": entry})
                    ).status == 400
            response = await client.get(path, params=params)
            assert response.status == 200, await response.text()
            plan = (await response.json())["plan"]
            if operation == "restore":
                assert plan["observed"]["current"] == current and plan["exact"] is True
                plan_id = plan["alternatives"][0]["planId"]
            else:
                assert plan["current"] == 1 and plan["version"] == "2.0"
                plan_id = plan["id"]
            assert (root / "environment.json").read_bytes() == settings
            assert (root / "builds" / str(current) / "build.json").read_bytes() == previous
            expected_state = "ready" if opened else "stopped"
            before_engines = engine_status(root)
            assert len(before_engines) == 1 and before_engines[0]["state"] == expected_state
            before_assignments = engine_assignments(root, current)
            if operation == "update":
                channel.write_bytes(original_channel)
                stale = await client.post(path, json={"planId": plan_id})
                assert stale.status == 409 and (await stale.json())["error"] == "plan-changed"
                channel.write_bytes(Path(fixture["updatedChannel"]).read_bytes())
            changed = json.loads(settings)
            changed["responseCompression"] = True
            write_document(root / "environment.json", changed)
            stale = await client.post(path, json={"planId": plan_id})
            assert stale.status == 409 and (await stale.json())["error"] == "plan-changed"
            (root / "environment.json").write_bytes(settings)
            assert (await client.post("/supervisor/setup", json={"planId": plan_id})).status == 404
            other_operation = "restore" if operation == "update" else "update"
            assert (
                await client.post(
                    "/supervisor/installations/" + other_operation, json={"planId": plan_id}
                )
            ).status == 404
            assert (
                await client.post(path, json={"planId": plan_id, "root": str(root)})
            ).status == 400
            change_before_launch = True
            response = await client.post(path, json={"planId": plan_id})
            assert response.status == 202, await response.text()
            raced = await response.json()
            race_path = "/supervisor/installations/jobs/" + raced["id"]
            for _ in range(600):
                raced = await (await client.get(race_path)).json()
                if raced["state"] not in {"running", "cancelling"}:
                    break
                await asyncio.sleep(0.05)
            assert raced["state"] == "failed", raced
            expected_error = "approval is stale" if operation == "restore" else "review a new plan"
            assert expected_error in raced["error"]["message"], raced
            assert (root / "current").read_text() == f"{current}\n"
            (root / "environment.json").write_bytes(settings)
            change_before_launch = False
            for cancelling in (True, False):
                cancel = cancelling
                response = await client.post(path, json={"planId": plan_id})
                assert response.status == 202, await response.text()
                job = await response.json()
                job_path = "/supervisor/installations/jobs/" + job["id"]
                progress = home_setup.dinkster_home() / "setup-jobs" / (job["id"] + ".json")
                requested = False
                for _ in range(600):
                    job = await (await client.get(job_path)).json()
                    if cancelling and not requested and progress.with_suffix(".boundary").exists():
                        assert job["progress"] is not None
                        for start_path in (path, "/supervisor/setup"):
                            assert (
                                await client.post(start_path, json={"planId": plan_id})
                            ).status == 409
                        assert (await client.delete(job_path)).status == 202
                        requested = True
                    if job["state"] not in {"running", "cancelling"}:
                        break
                    await asyncio.sleep(0.05)
                assert job["state"] == ("cancelled" if cancelling else "completed"), job
                assert (
                    not progress.exists()
                    and not progress.with_name(progress.name + ".cancel").exists()
                )
                if opened:
                    for _ in range(600):
                        if home.link.state == "ready":
                            break
                        await asyncio.sleep(0.05)
                    assert home.link.state == "ready", home.link.detail
                    assert home.target is not None and home.target.root == root
                else:
                    assert home.target is None
                if cancelling:
                    assert requested and (root / "current").read_text() == f"{current}\n"
                    assert (root / "environment.json").read_bytes() == settings
                    assert (root / "builds" / str(current) / "build.json").read_bytes() == previous
                    assert not (root / "builds" / str(current + 1)).exists()
                else:
                    assert (root / "current").read_text() == f"{current + 1}\n"
                    assert json.loads(
                        (root / "builds" / str(current + 1) / "build.json").read_text()
                    )["engine"]["version"] == ("1.0" if operation == "restore" else "2.0")
                engines = engine_status(root)
                assert len(engines) == 1 and engines[0]["state"] == expected_state
                assignments = engine_assignments(root, current if cancelling else current + 1)
                assert [
                    {key: value for key, value in row.items() if key != "port"}
                    for row in assignments
                ] == [
                    {key: value for key, value in row.items() if key != "port"}
                    for row in before_assignments
                ]
                if cancelling or not opened:
                    assert assignments[0]["port"] == before_assignments[0]["port"]
            stale = await client.post(path, json={"planId": plan_id})
            assert stale.status == 409 and (await stale.json())["error"] == "plan-changed"

    try:
        run_scenario(scenario())
    finally:
        stop_engine(root, "main")


@pytest.mark.parametrize(
    "outcome", ["completed", "cancelled", "opening-failed", "metadata-changed", "authority-revoked"]
)
def test_setup_job_is_shared_between_screens_and_finishes_cleanup_before_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    root = tmp_path / "installation"
    cancel = outcome == "cancelled"

    def facts(root: Path, channel: str, variant: str | None) -> dict[str, object]:
        return {
            "root": str(root),
            "channel": channel,
            "variant": "linux-cpu",
            "buildLabel": "CPU only",
            "engineRelease": "sha256:" + "a" * 64,
            "baseId": "sha256:" + "b" * 64,
            "detectedCards": [],
            "choices": [{"variant": "linux-cpu", "label": "CPU only"}],
            "gpus": [],
            "downloadBytes": None,
            "runtimeDownloadBytes": None,
            "freeBytes": 10000,
            "refusal": None,
        }

    monkeypatch.setattr(home_setup, "setup_facts", facts)

    async def scenario() -> None:
        started, finish, cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()
        planning, release_plan = asyncio.Event(), asyncio.Event()
        hold_plan = False
        opened: list[Path] = []
        metadata_identity = "a" * 64

        async def completed(root: Path) -> None:
            if outcome == "opening-failed":
                raise LookupError("installation registration is unavailable")
            opened.append(root)

        async def command(root: Path, *arguments: str) -> dict[str, object]:
            if "--plan" in arguments:
                if hold_plan:
                    planning.set()
                    await release_plan.wait()
                return {
                    "runtimeDownloadBytes": 4096,
                    "status": "planned",
                    "downloadEstimate": {
                        "kind": "upper-bound",
                        "bytes": 8273,
                        "reason": "Runtime and all locked alternatives.",
                    },
                    "packEstimateIdentity": metadata_identity,
                }
            progress = Path(arguments[arguments.index("--progress") + 1])
            write_document(progress, {"stage": "downloading", "completed": 17, "total": 83})
            started.set()
            await finish.wait()
            if cancel:
                assert progress.with_name(progress.name + ".cancel").exists()
                await cleanup.wait()
                return {"status": "cancelled"}
            return {"status": "applied"}

        monkeypatch.setattr(home_setup, "environment_command", command)
        home = Home(installations=frozenset)
        home.setup = home_setup.SetupJobs(completed)
        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        app = create_home_app(
            home,
            frontend=None,
            machine_access=policy if outcome == "authority-revoked" else None,
        )
        async with TestClient(TestServer(app)) as client:
            plan = await (await client.get("/supervisor/setup", params={"root": str(root)})).json()
            assert plan["plan"]["downloadBytes"] is None
            assert plan["plan"]["runtimeDownloadBytes"] == 4096
            assert plan["plan"]["downloadEstimate"] == {
                "kind": "upper-bound",
                "bytes": 8273,
                "reason": "Runtime and all locked alternatives.",
            }
            if outcome == "metadata-changed":
                metadata_identity = "b" * 64
                response = await client.post(
                    "/supervisor/setup", json={"planId": plan["plan"]["id"]}
                )
                assert response.status == 409
                assert (await response.json())["error"] == "plan-changed"
                assert not started.is_set() and not opened and not root.exists()
                return
            headers: dict[str, str] = {}
            if outcome == "authority-revoked":
                key_id, token = policy.create_key("setup-request")
                hold_plan = True
                pending = asyncio.ensure_future(
                    client.post(
                        "/supervisor/setup",
                        json={"planId": plan["plan"]["id"]},
                        headers={"Authorization": f"Bearer {token}"},
                    )
                )
                try:
                    await asyncio.wait_for(planning.wait(), timeout=5)
                    policy.revoke_key(key_id)
                    release_plan.set()
                    refused = await asyncio.wait_for(pending, timeout=5)
                    if refused.status != 403:
                        finish.set()
                    assert refused.status == 403, await refused.text()
                    assert await (await client.get("/supervisor/setup/active")).json() == {
                        "activeJob": None
                    }
                    assert not started.is_set() and not opened and not root.exists()
                finally:
                    release_plan.set()
                    await asyncio.gather(pending, return_exceptions=True)
                hold_plan = False
                _, replacement = policy.create_key("setup-request")
                headers = {"Authorization": f"Bearer {replacement}"}
            responses = await asyncio.gather(
                client.post(
                    "/supervisor/setup", json={"planId": plan["plan"]["id"]}, headers=headers
                ),
                client.post(
                    "/supervisor/setup", json={"planId": plan["plan"]["id"]}, headers=headers
                ),
            )
            assert sorted(response.status for response in responses) == [202, 409]
            response = next(response for response in responses if response.status == 202)
            job = await response.json()
            assert job["host"] == {"kind": "local"}
            await started.wait()
            path = "/supervisor/setup/" + job["id"]
            if outcome == "completed":
                reading, release = threading.Event(), threading.Event()
                original_read = home_setup.read_document

                def held_read(progress: Path) -> dict[str, object]:
                    reading.set()
                    if not release.wait(timeout=30):
                        raise AssertionError("Progress reading blocked the Home event loop")
                    return original_read(progress)

                with monkeypatch.context() as held:
                    held.setattr(home_setup, "read_document", held_read)
                    pending = asyncio.create_task(client.get(path))
                    try:
                        assert await asyncio.to_thread(reading.wait, 30)
                        status = await client.get("/supervisor/status")
                        assert status.status == 200
                        release.set()
                        assert (await pending).status == 200
                    except BaseException:
                        finish.set()
                        cleanup.set()
                        raise
                    finally:
                        release.set()
            assert (await (await client.get(path)).json())["progress"] == {
                "stage": "downloading",
                "completed": 17,
                "total": 83,
                "unit": "bytes",
            }
            active = await (await client.get("/supervisor/setup/active")).json()
            assert active["activeJob"] == await (await client.get(path)).json()
            assert active["activeJob"]["state"] == "running"
            reloaded = await (
                await client.get("/supervisor/setup", params={"root": str(root)})
            ).json()
            assert reloaded["activeJob"]["id"] == job["id"]
            busy = await client.post("/supervisor/setup", json={"planId": plan["plan"]["id"]})
            assert busy.status == 409 and (await busy.json())["error"] == "setup-active"
            if cancel:
                response = await client.delete(path)
                assert response.status == 202 and (await response.json())["state"] == "cancelling"
                active = await (await client.get("/supervisor/setup/active")).json()
                assert active["activeJob"]["id"] == job["id"]
                assert active["activeJob"]["state"] == "cancelling"
                finish.set()
                await asyncio.sleep(0)
                assert (await (await client.get(path)).json())["state"] == "cancelling"
                joining = await (
                    await client.get("/supervisor/setup", params={"root": str(root)})
                ).json()
                assert joining["activeJob"]["state"] == "cancelling"
                assert joining["plan"]["runtimeDownloadBytes"] == 4096
                assert joining["plan"]["downloadEstimate"] == plan["plan"]["downloadEstimate"]
                assert joining["plan"]["refusal"] is None
                assert opened == []
                cleanup.set()
            else:
                finish.set()
            final = await (await client.get(path)).json()
            for _ in range(100):
                final = await (await client.get(path)).json()
                if final["state"] in {"completed", "cancelled", "failed"}:
                    break
                await asyncio.sleep(0.01)
            expected = "completed" if outcome == "authority-revoked" else outcome
            assert final["state"] == ("failed" if expected == "opening-failed" else expected), final
            assert final["installation"] == (
                {
                    "root": str(root),
                    "locator": final["locator"],
                    "folderName": root.name,
                    "engine": "main",
                }
                if expected == "completed"
                else None
            )
            if outcome == "opening-failed":
                assert final["error"] == {
                    "code": "setup-failed",
                    "message": "installation registration is unavailable",
                }
            assert opened == ([root] if expected == "completed" else [])
            assert await (await client.get("/supervisor/setup/active")).json() == {
                "activeJob": final
            }
            assert (await client.delete(path)).status == 200
            if outcome == "completed":
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
                from dinkster_security.auth import Principal, install_auth
                from dinkster_security.forwarding import CALLER_HEADER, sign_caller
                from yarl import URL

                signer = Ed25519PrivateKey.generate()
                protected = create_home_app(home, frontend=None)
                install_auth(protected, forwarded_by=signer.public_key().public_bytes_raw())
                async with TestClient(TestServer(protected)) as remote:
                    for details in (False, True, False):
                        principal = Principal(
                            "person",
                            {},
                            machine_permissions=frozenset(
                                {"manage-software", "see-machine-details"}
                                if details
                                else {"manage-software"}
                            ),
                        )
                        response = await remote.delete(
                            path,
                            headers={
                                CALLER_HEADER: sign_caller(
                                    signer,
                                    principal,
                                    method="DELETE",
                                    target=path,
                                    local_to_machine=False,
                                    machine_access_enabled=True,
                                ),
                            },
                        )
                        assert response.status == 200, await response.text()
                        public = await response.json()
                        assert public["locator"] == final["locator"]
                        assert public["folderName"] == "installation"
                        assert public["installation"]["locator"] == final["installation"]["locator"]
                        if details:
                            assert public["root"] == public["installation"]["root"] == str(root)
                        else:
                            assert str(tmp_path) not in json.dumps(public)
                            assert "root" not in public and "root" not in public["installation"]
                        reviewed_id = ""
                        for reference in ("root", "planId"):
                            target = (
                                URL("/supervisor/setup")
                                .with_query(
                                    {reference: str(root) if reference == "root" else reviewed_id}
                                )
                                .raw_path_qs
                            )
                            response = await remote.get(
                                target,
                                headers={
                                    CALLER_HEADER: sign_caller(
                                        signer,
                                        principal,
                                        method="GET",
                                        target=target,
                                        local_to_machine=False,
                                        machine_access_enabled=True,
                                    )
                                },
                            )
                            assert response.status == 200, await response.text()
                            reviewed = (await response.json())["plan"]
                            reviewed_id = reviewed["id"]
                            assert reviewed["folderName"] == "installation"
                            assert reviewed["host"] == {"kind": "local"}
                            if details:
                                assert reviewed["root"] == str(root)
                            else:
                                assert "root" not in reviewed
                                assert str(tmp_path) not in json.dumps(reviewed)

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("torch", "library"),
    [
        ("2.14.1+cu132", {"name": "CUDA", "version": "13.2"}),
        ("2.9.1+cu126", {"name": "CUDA", "version": "12.6"}),
        ("2.14.0+rocm10.2.0", {"name": "ROCm", "version": "10.2.0"}),
        ("2.14.1+xpu", {"name": "Intel oneAPI", "version": "2026.1.0"}),
        ("2.14.1+cpu", None),
        ("2.14.1", None),
        (None, None),
    ],
)
def test_setup_details_follow_the_selected_build_not_the_planning_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    torch: str | None,
    library: dict[str, str] | None,
) -> None:
    from dinkster_supervisor import environment_hardware

    monkeypatch.setattr(environment_hardware, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(environment_hardware.platform, "machine", lambda: "x86_64")
    common = {"platform": {"os": "linux", "arch": "x86_64"}, "nvidia": None}
    catalog = SimpleNamespace(
        bases={
            "first": {
                **common,
                "python": "3.14.10",
                "wheels": [{"name": "torch", "version": "2.8.0+cpu"}],
            },
            "second": {
                **common,
                "python": "3.13.8",
                "wheels": [
                    {"name": "torch", "version": torch},
                    {"name": "intel-sycl-rt", "version": "2026.1.0"},
                ]
                if torch
                else [],
            },
        },
        channel=SimpleNamespace(engine_release="release", base_for=lambda variant: variant),
        engine={"version": "0.0.19.dev123"},
    )
    monkeypatch.setattr(home_setup, "discover", lambda *args: catalog)
    monkeypatch.setattr(home_setup, "detect_graphics_cards", list)
    monkeypatch.setattr(home_setup, "library_engine", lambda _: None)

    async def command(root: Path, *arguments: str) -> dict[str, object]:
        assert "--plan" in arguments and "--yes" not in arguments
        return {"runtimeDownloadBytes": 123}

    monkeypatch.setattr(home_setup, "environment_command", command)

    async def scenario() -> None:
        home = Home(installations=frozenset)
        root = tmp_path / "prospective"
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            first = await client.get(
                "/supervisor/setup",
                params={"root": str(root), "variant": "first", "name": "Studio"},
            )
            assert first.status == 200
            original = (await first.json())["plan"]
            assert original["buildDetails"] == {
                "python": "3.14.10",
                "pytorch": "2.8.0+cpu",
                "graphicsLibrary": None,
                "dinkster": "0.0.19.dev123",
            }
            second = await client.get(
                "/supervisor/setup", params={"planId": original["id"], "variant": "second"}
            )
            assert second.status == 200
            replanned = (await second.json())["plan"]
            assert replanned["root"] == str(root)
            assert replanned["host"] == {"kind": "local"}
            assert replanned["folderName"] == "prospective" and replanned["name"] == "Studio"
            assert replanned["buildDetails"] == (
                {
                    "python": "3.13.8",
                    "pytorch": torch,
                    "graphicsLibrary": library,
                    "dinkster": "0.0.19.dev123",
                }
                if torch
                else None
            )
            for params in (
                {"planId": original["id"], "root": str(tmp_path / "wrong-destination")},
                {"planId": "not-a-plan"},
            ):
                refused = await client.get("/supervisor/setup", params=params)
                assert refused.status == 400, await refused.text()
        assert not root.exists()

    run_scenario(scenario())


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize(
    ("cancel", "occupied"),
    [(None, False), (None, True), ("checking-setup", False), ("starting-engine", False)],
)
def test_setup_route_runs_real_cli_completion_or_cancellation_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: str | None, occupied: bool
) -> None:
    from dinkster_supervisor.environment_runtime import engine_status, stop_engine
    from dinkster_supervisor.environment_state import shared_library
    from dinkster_supervisor.home import known_installations

    fixture = build(tmp_path / "fixture", "fixture-cpu", free_port())
    monkeypatch.setattr(home_setup, "RELEASE_MIRROR", fixture["mirror"])
    monkeypatch.setattr(home_setup, "detect_graphics_cards", list)
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    launch = asyncio.create_subprocess_exec

    async def signed_process(
        executable: str, *arguments: str, **kwargs: Any
    ) -> asyncio.subprocess.Process:
        if arguments[:3] == ("-I", "-m", "dinkster_supervisor.environment"):
            script = (
                "from dinkster_supervisor import environment, environment_channel_signatures; "
                f"environment_channel_signatures.CHANNEL_KEYS = {KEYS!r}\n"
            )
            if "--yes" in arguments:
                script += """
from dinkster_library._migration import record_backup
from dinkster_supervisor import environment_transactions
from dinkster_supervisor.environment_state import dinkster_home, shared_library
start_engine = environment_transactions.start_engine
def migrate_and_start(root, *args, **kwargs):
    with record_backup(shared_library(), dinkster_home()):
        pass
    return start_engine(root, *args, **kwargs)
environment_transactions.start_engine = migrate_and_start
"""
            if cancel and "--yes" in arguments:
                script += (
                    f"cancel_stage = {cancel!r}\n"
                    + """
import sys
import time
from pathlib import Path
observe = environment.preparation_progress
def progress(stage, completed=0, total=0):
    if stage == cancel_stage and Path(sys.argv[sys.argv.index('--root') + 1]).exists():
        marker = Path(sys.argv[sys.argv.index('--progress') + 1])
        marker.with_suffix('.boundary').touch()
        deadline = time.monotonic() + 30
        while not marker.with_name(marker.name + '.cancel').exists():
            if time.monotonic() > deadline:
                raise ValueError('test did not request cancellation at engine boundary')
            time.sleep(0.01)
    observe(stage, completed, total)
environment.preparation_progress = progress
"""
                )
            arguments = (
                "-I",
                "-c",
                script + "environment.main()",
                *arguments[3:],
            )
        return await launch(executable, *arguments, **kwargs)

    monkeypatch.setattr(home_setup.asyncio, "create_subprocess_exec", signed_process)
    root = tmp_path / "installation"
    competitor = socket.socket()
    if sys.platform == "win32":
        competitor.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    command = home_setup.environment_command

    async def competing_command(root: Path, *arguments: str) -> dict[str, object]:
        if "--yes" in arguments:
            port = int(arguments[arguments.index("--port") + 1])
            competitor.bind(("127.0.0.1", port))
            competitor.listen()
        return await command(root, *arguments)

    if occupied:
        monkeypatch.setattr(home_setup, "environment_command", competing_command)

    async def scenario() -> None:
        nonlocal cancel
        home = Home(watch_interval=0.01)
        app = create_home_app(home, frontend=None, library=shared_library())
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/api/projects", json={"id": "film", "name": "Film"})
            assert created.status == 200
            response = await client.get(
                "/supervisor/setup", params={"root": str(root), "name": "Feature branch"}
            )
            assert response.status == 200, await response.text()
            plan = (await response.json())["plan"]
            assert plan["refusal"] is None and plan["variant"] == "fixture-cpu"
            assert plan["buildReason"] == "Does not use the graphics card and is much slower."
            assert plan["choices"] == [
                {
                    "variant": "fixture-cpu",
                    "vendor": None,
                    "label": "fixture-cpu",
                    "reason": plan["buildReason"],
                    "gpus": [],
                }
            ]
            assert plan["runtimeDownloadBytes"] > 0 and plan["downloadBytes"] is None
            assert not root.exists()
            response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
            assert response.status == 202, await response.text()
            job = await response.json()
            path = "/supervisor/setup/" + job["id"]
            boundary = home_setup.dinkster_home() / "setup-jobs" / (job["id"] + ".boundary")
            requested_cancel = False
            for _ in range(600):
                job = await (await client.get(path)).json()
                if cancel and not requested_cancel and boundary.exists():
                    assert (await client.get("/api/projects/film")).status == 503
                    joining = await (
                        await client.get("/supervisor/setup", params={"root": str(root)})
                    ).json()
                    assert joining["activeJob"]["id"] == job["id"]
                    for key in (
                        "variant",
                        "buildLabel",
                        "buildReason",
                        "choices",
                        "detectedCards",
                        "gpus",
                        "engineRelease",
                        "baseId",
                        "downloadBytes",
                        "runtimeDownloadBytes",
                        "downloadEstimate",
                        "refusal",
                    ):
                        assert joining["plan"][key] == plan[key], key
                    unrelated = tmp_path / "unrelated"
                    unrelated.mkdir()
                    (unrelated / "keep.txt").write_text("not setup state")
                    for params in (
                        {"root": str(root), "variant": "different-build"},
                        {"root": str(root), "channel": "stable"},
                        {"root": str(unrelated)},
                    ):
                        other = await (await client.get("/supervisor/setup", params=params)).json()
                        assert other["plan"]["refusal"]["code"] == "invalid-root"
                    assert (unrelated / "keep.txt").read_text() == "not setup state"
                    refused = await client.post(
                        "/supervisor/setup", json={"planId": joining["plan"]["id"]}
                    )
                    assert refused.status == 409
                    assert (await refused.json())["error"] == "setup-active"
                    response = await client.delete(path)
                    assert response.status == 202
                    assert (await response.json())["state"] == "cancelling"
                    requested_cancel = True
                if job["state"] not in {"running", "cancelling"}:
                    break
                await asyncio.sleep(0.05)
            if cancel:
                assert requested_cancel and job["state"] == "cancelled", job
                assert job["installation"] is None
                assert root not in known_installations()
                assert not (root / "current").exists()
                assert not (root / "environment.json").exists()
                assert not (root / "builds/1").exists()
                assert home.target is None
                project = await client.get("/api/projects/film")
                assert project.status == 200
                assert (await project.json())["project"]["name"] == "Film"
                journals = {path: path.read_bytes() for path in (root / "journal").glob("*")}
                retry = await client.get("/supervisor/setup", params={"root": str(root)})
                assert retry.status == 200
                assert (await retry.json())["plan"]["refusal"] is None
                kept = root / "keep.txt"
                kept.write_text("not setup metadata")
                response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
                assert response.status == 409
                assert (await response.json())["error"] == "invalid-root"
                assert kept.read_text() == "not setup metadata"
                kept.unlink()
                lock = root / ".lock"
                original_lock = lock.read_bytes()
                lock.write_bytes(b"changed after cancellation")
                response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
                assert response.status == 409
                assert (await response.json())["error"] == "invalid-root"
                lock.write_bytes(original_lock)
                outside = tmp_path / "outside.txt"
                outside.write_text("untouched")
                builds = root / "builds"
                had_builds = builds.exists()
                builds.mkdir(exist_ok=True)
                linked = builds / "escape"
                linked.symlink_to(outside)
                response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
                assert response.status == 409
                assert (await response.json())["error"] == "invalid-root"
                assert outside.read_text() == "untouched"
                linked.unlink()
                if not had_builds:
                    builds.rmdir()
                for journal, original in journals.items():
                    journal.write_text('{"format":"invalid"}')
                    response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
                    assert response.status == 409
                    assert (await response.json())["error"] == "invalid-root"
                    journal.write_bytes(original)
                for attempt in range(2):
                    if attempt == 1:
                        cancel = None
                    reviewed = await (
                        await client.get("/supervisor/setup", params={"root": str(root)})
                    ).json()
                    assert reviewed["plan"]["refusal"] is None
                    response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
                    assert response.status == 202, await response.text()
                    job = await response.json()
                    path = "/supervisor/setup/" + job["id"]
                    boundary = home_setup.dinkster_home() / "setup-jobs" / (job["id"] + ".boundary")
                    requested_cancel = False
                    for _ in range(600):
                        job = await (await client.get(path)).json()
                        if cancel and not requested_cancel and boundary.exists():
                            joined = await (
                                await client.get("/supervisor/setup", params={"root": str(root)})
                            ).json()
                            assert joined["activeJob"]["id"] == job["id"]
                            for key in (
                                "variant",
                                "buildLabel",
                                "choices",
                                "gpus",
                                "engineRelease",
                                "baseId",
                                "runtimeDownloadBytes",
                                "downloadEstimate",
                                "refusal",
                            ):
                                assert joined["plan"][key] == reviewed["plan"][key], key
                            response = await client.delete(path)
                            assert response.status == 202
                            requested_cancel = True
                        if job["state"] not in {"running", "cancelling"}:
                            break
                        await asyncio.sleep(0.05)
                    if cancel:
                        assert requested_cancel and job["state"] == "cancelled", job
                        assert job["installation"] is None and root not in known_installations()
                assert all(path.read_bytes() == content for path, content in journals.items())
            assert job["state"] == "completed", job.get("error")
            installations = await (await client.get("/supervisor/installations")).json()
            assert job["installation"] == {
                "root": str(root),
                "locator": installations["installations"][0]["locator"],
                "folderName": root.name,
                "engine": "main",
            }
            assert job["locator"] == job["installation"]["locator"]
            assert [(row["root"], row.get("name")) for row in installations["installations"]] == [
                (str(root), "Feature branch")
            ]
            status = await (await client.get("/supervisor/status")).json()
            assert status["open"]["name"] == "Feature branch"
            assert root in known_installations()
            assert (root / "current").read_text().strip() == "1"
            assert home.target is not None and home.target.root == root
            assert engine_status(root)[0]["state"] == "ready"
            ended = await (await client.get("/supervisor/setup", params={"root": str(root)})).json()
            assert ended["plan"]["refusal"]["code"] == "invalid-root"
            other = tmp_path / "another-installation"
            response = await client.get("/supervisor/setup", params={"root": str(other)})
            assert response.status == 200
            refused = await response.json()
            refused_plan = refused["plan"]
            assert refused_plan["refusal"]["code"] == "library-held"
            assert refused_plan["variant"] == "fixture-cpu"
            assert refused_plan["buildLabel"] == "fixture-cpu"
            assert refused_plan["runtimeDownloadBytes"] >= 0
            assert refused_plan["downloadBytes"] is None
            assert refused_plan["freeBytes"] > 0
            assert refused["activeJob"]["id"] == job["id"]
            assert refused["activeJob"]["state"] == "completed"
            assert not other.exists()
            assert engine_status(root)[0]["state"] == "ready"
            if occupied:
                assert engine_status(root)[0]["url"] != (
                    f"http://127.0.0.1:{competitor.getsockname()[1]}"
                )
            await home.shutdown()
            assert engine_status(root)[0]["state"] == "stopped"
            if occupied:
                competitor.setblocking(False)
                with pytest.raises(BlockingIOError):
                    competitor.accept()

    try:
        run_scenario(scenario())
    finally:
        try:
            if (root / "current").exists():
                stop_engine(root, "main")
        finally:
            competitor.close()


@pytest.mark.usefixtures("signed_channels")
@pytest.mark.parametrize("unavailable", [None, "build", "hardware", "download"])
def test_held_library_preserves_read_only_facts_and_refuses_start_without_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unavailable: str | None
) -> None:
    from test_environment_artifacts import _mirror

    mirror = tmp_path / "mirror"
    _mirror(mirror)
    monkeypatch.setattr(home_setup, "RELEASE_MIRROR", str(mirror))
    monkeypatch.setattr(
        home_setup, "detect_graphics_cards", lambda: None if unavailable == "hardware" else []
    )
    monkeypatch.setattr(home_setup, "library_engine", lambda _: "other installation/main")

    def no_build(*args: object, **kwargs: object) -> None:
        raise ValueError("metadata unavailable")

    async def metadata(root: Path, *arguments: str) -> dict[str, object]:
        assert "--plan" in arguments and "--yes" not in arguments
        if unavailable == "download":
            raise home_setup.SetupRefused("setup-failed", "download metadata unavailable")
        return {
            "runtimeDownloadBytes": 431,
            "downloadEstimate": {"kind": "upper-bound", "bytes": 827, "reason": "Bound."},
            "packEstimateIdentity": "a" * 64,
        }

    if unavailable == "build":
        monkeypatch.setattr(home_setup, "discover", no_build)
    monkeypatch.setattr(home_setup, "environment_command", metadata)

    async def scenario() -> None:
        home = Home(installations=frozenset)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            response = await client.get("/supervisor/setup", params={"root": str(tmp_path / "new")})
            assert response.status == 200
            plan = (await response.json())["plan"]
            assert plan["refusal"]["code"] == "library-held"
            assert plan["root"] == str(tmp_path / "new") and plan["freeBytes"] > 0
            assert plan["downloadBytes"] is None
            if unavailable in {"build", "hardware"}:
                assert plan["variant"] is None and plan["buildLabel"] is None
                assert plan["detectedCards"] is None and plan["choices"] is None
            else:
                assert plan["variant"] == "fixture-cpu" and plan["buildLabel"] == "fixture-cpu"
                assert plan["detectedCards"] == [] and plan["choices"]
                assert plan["engineRelease"] and plan["baseId"]
            if unavailable:
                assert plan["runtimeDownloadBytes"] is None and plan["downloadEstimate"] is None
            else:
                assert plan["runtimeDownloadBytes"] == 431
                assert plan["downloadEstimate"] == {
                    "kind": "upper-bound",
                    "bytes": 827,
                    "reason": "Bound.",
                }
            assert "Stop that engine" in plan["refusal"]["message"]
            refused = await client.post("/supervisor/setup", json={"planId": plan["id"]})
            assert refused.status == 409 and (await refused.json())["error"] == "library-held"
            for method, path in (
                ("GET", "/supervisor/setup"),
                ("GET", "/supervisor/setup/active"),
                ("POST", "/supervisor/setup"),
                ("DELETE", "/supervisor/setup/job"),
            ):
                assert (
                    await client.request(
                        method, path, headers={"Origin": "https://untrusted.example"}
                    )
                ).status == 403
                assert (
                    await client.request(method, path, headers={"Host": "untrusted.example"})
                ).status == 421
            assert not (tmp_path / "new").exists()
            assert (await client.get("/supervisor/setup/missing")).status == 404
            assert (
                await client.post("/supervisor/setup", json={"planId": "missing"})
            ).status == 404
            assert (
                await client.post("/supervisor/setup", json={"root": "/unreviewed"})
            ).status == 400

    run_scenario(scenario())


def test_repairable_card_requires_a_build_choice_before_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_supervisor import environment_hardware

    monkeypatch.setattr(environment_hardware, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(environment_hardware.platform, "machine", lambda: "x86_64")
    cpu = {"platform": {"os": "linux", "arch": "x86_64"}, "nvidia": None}
    gpu = {
        **cpu,
        "nvidia": {
            "minimumDriver": "580",
            "minimumComputeCapability": "7.5",
            "maximumExclusiveComputeCapability": None,
        },
    }
    monkeypatch.setattr(
        home_setup,
        "discover",
        lambda *args: SimpleNamespace(
            bases={"linux-cpu": cpu, "linux-nvidia": gpu},
            channel=SimpleNamespace(engine_release="release", base_for=lambda _: "base"),
        ),
    )
    monkeypatch.setattr(
        home_setup,
        "detect_graphics_cards",
        lambda: [
            {
                "id": "0",
                "name": "NVIDIA card",
                "driver": "570",
                "computeCapability": "8.6",
                "memoryMiB": 8192,
            }
        ],
    )
    estimates = []

    async def command(root: Path, *arguments: str) -> dict[str, object]:
        assert "--plan" in arguments and "--variant" in arguments
        assert arguments[arguments.index("--variant") + 1] == "linux-cpu"
        estimates.append(root)
        return {"runtimeDownloadBytes": 123}

    monkeypatch.setattr(home_setup, "environment_command", command)
    root = tmp_path / "prospective"

    async def scenario() -> None:
        home = Home(installations=frozenset)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            response = await client.get("/supervisor/setup", params={"root": str(root)})
            plan = (await response.json())["plan"]
            assert plan["variant"] is None and plan["refusal"] is None
            assert plan["buildLabel"] is None and plan["engineRelease"] is None
            assert [choice["variant"] for choice in plan["choices"]] == ["linux-cpu"]
            assert plan["unusableCards"][0]["reason"] == "driver-too-old"
            assert estimates == []
            response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
            assert response.status == 409
            assert (await response.json())["error"] == "build-not-chosen"
            assert estimates == []
            response = await client.get(
                "/supervisor/setup", params={"root": str(root), "variant": "linux-cpu"}
            )
            chosen = (await response.json())["plan"]
            assert chosen["variant"] == "linux-cpu" and chosen["gpus"] == []
            assert chosen["refusal"] is None
            assert chosen["unusableCards"] == plan["unusableCards"]
            assert chosen["runtimeDownloadBytes"] == 123
            assert estimates == [root]
        assert not root.exists()

    run_scenario(scenario())


@pytest.mark.parametrize("refusal", ["invalid-root", "build-unavailable", "hardware-unavailable"])
def test_unavailable_build_and_invalid_folder_have_distinct_refusals_not_empty_hardware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    root = tmp_path / "installation"
    if refusal == "invalid-root":
        root.mkdir()
        (root / "keep.txt").write_text("keep")

    def unavailable(*args: object, **kwargs: object) -> object:
        if refusal == "invalid-root":
            pytest.fail("invalid folder must be refused before build resolution")
        if refusal == "hardware-unavailable":
            return SimpleNamespace(bases={})
        raise ValueError("no mirror supplied a valid trusted channel")

    monkeypatch.setattr(home_setup, "discover", unavailable)
    monkeypatch.setattr(home_setup, "detect_graphics_cards", lambda: None)

    async def scenario() -> None:
        home = Home(installations=frozenset)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            response = await client.get("/supervisor/setup", params={"root": str(root)})
            assert response.status == 200
            result = await response.json()
            plan = result["plan"]
            assert plan["refusal"]["code"] == refusal
            assert plan["refusal"]["message"]
            assert plan["buildReason"] is None
            assert plan["detectedCards"] is None and plan["choices"] is None
            assert plan["runtimeDownloadBytes"] is None and plan["downloadBytes"] is None
            assert plan["freeBytes"] >= 0
            assert result["activeJob"] is None
            response = await client.post("/supervisor/setup", json={"planId": plan["id"]})
            assert response.status == 409
            assert (await response.json())["error"] == plan["refusal"]["code"]
        if refusal == "invalid-root":
            assert (root / "keep.txt").read_text() == "keep"
        else:
            assert not root.exists()

    run_scenario(scenario())
