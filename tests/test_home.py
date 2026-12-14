"""dinkster-home: the always-on process serves the frontend with no engine and
passes everything else to the open installation's engine.

Engines are stand-in apps answering like a managed supervisor; the last test
opens a real managed snapshot through ``dinkster-env start``.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import aiohttp
import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_server import create_app
from dinkster_supervisor.home import ENGINE_CHANGED, Home, OpenTarget, create_home_app
from test_server import SCHEMAS
from test_server import make_engine as make_execution_engine

from tests.async_scenarios import run_scenario
from tests.platform_support import symlink_or_skip


def make_frontend(root: Path) -> Path:
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<!doctype html><title>Dinkster</title>")
    (root / "assets" / "index-abc.js").write_text("export const built = true\n", newline="\n")
    return root


def test_home_installation_errors_require_machine_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import Principal, install_auth
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from yarl import URL

    private = tmp_path / "private-home"
    private.mkdir()
    (private / "installation-names.json").mkdir()
    (tmp_path / "pack-sandbox.json").mkdir()
    (tmp_path / "current").mkdir()
    data = tmp_path / "private-data"
    (data / "dinkster" / "stores.json").mkdir(parents=True)
    monkeypatch.setenv("DINKSTER_HOME", str(private))
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    monkeypatch.setenv("LOCALAPPDATA", str(data))

    async def scenario() -> None:
        async def unavailable_opener(folder: Path) -> None:
            folder.read_bytes()

        stopping = Home(installations=lambda: frozenset({tmp_path}))
        stopping.target = OpenTarget(tmp_path, "main")
        signer = Ed25519PrivateKey.generate()
        for method, target, fields, home, code, hidden in (
            (
                "POST",
                "/supervisor/engine/stop",
                {},
                stopping,
                "stop-failed",
                tmp_path,
            ),
            (
                "POST",
                "/supervisor/installations/folder",
                {"root": str(tmp_path)},
                Home(installations=lambda: frozenset({tmp_path})),
                "folder-unavailable",
                tmp_path,
            ),
            (
                "PUT",
                "/supervisor/installations/name",
                {"root": str(tmp_path), "name": "Film"},
                Home(installations=lambda: frozenset({tmp_path})),
                "name-unavailable",
                private,
            ),
            (
                "PUT",
                "/supervisor/installations/sandbox",
                {"root": str(tmp_path), "sandboxPacks": True},
                Home(installations=lambda: frozenset({tmp_path})),
                "invalid-request",
                tmp_path,
            ),
            (
                "PUT",
                "/supervisor/installations/name",
                {"root": str(tmp_path), "name": "Film"},
                Home(),
                "installations-unavailable",
                data,
            ),
            (
                "GET",
                URL("/supervisor/installations/update").with_query(root=str(tmp_path)).raw_path_qs,
                {},
                Home(),
                "installations-unavailable",
                data,
            ),
            (
                "POST",
                "/supervisor/engine",
                {"root": str(tmp_path)},
                Home(),
                "installations-unavailable",
                data,
            ),
            (
                "POST",
                "/supervisor/engine/restart",
                {},
                Home(),
                "installations-unavailable",
                data,
            ),
        ):
            app = create_home_app(home, frontend=None, open_folder=unavailable_opener)
            install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
            async with TestClient(TestServer(app)) as client:
                for details in (True, False, True):
                    permissions = {"manage-software", "manage-storage", "control-engine"}
                    if details:
                        permissions.add("see-machine-details")
                    response = await client.request(
                        method,
                        target,
                        json=fields,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                Principal("person", {}, machine_permissions=frozenset(permissions)),
                                method=method,
                                target=target,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    expected_status = {
                        "invalid-request": 400,
                        "stop-failed": 500,
                    }.get(code, 503)
                    assert response.status == expected_status, await response.text()
                    body = await response.json()
                    assert body["error"] == code
                    if details:
                        assert str(hidden) in body["message"]
                    else:
                        assert body["message"] == "Installation operation failed."
                        assert str(tmp_path) not in json.dumps(body)

    run_scenario(scenario())


@pytest.mark.parametrize("project", [False, True])
def test_opening_folder_does_not_grant_path_visibility(tmp_path: Path, project: bool) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_library import LibraryClient
    from dinkster_security.auth import Principal, install_auth
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    library = tmp_path / "library" if project else None
    if library is not None:
        with LibraryClient(library) as helper:
            helper.call("projects.register", id="film")
            helper.call(
                "folders.grants.patch",
                revision=0,
                patch={
                    "mounts": {
                        "output": {
                            "path": str(tmp_path),
                            "mode": "readwrite",
                            "priority": 0,
                            "kind": "image/output",
                        }
                    }
                },
            )

    async def scenario() -> None:
        opened: list[Path] = []

        async def opener(folder: Path) -> None:
            opened.append(folder)

        signer = Ed25519PrivateKey.generate()
        app = create_home_app(
            Home(installations=lambda: frozenset({tmp_path})),
            frontend=None,
            open_folder=opener,
            library=library,
        )
        install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
        target = (
            "/supervisor/projects/film/folder" if project else "/supervisor/installations/folder"
        )
        async with TestClient(TestServer(app)) as client:
            for permissions, expected_status in (
                ({"see-machine-details"}, 403),
                ({"manage-storage", "see-machine-details"}, 200),
                ({"manage-storage"}, 200),
                ({"manage-storage", "see-machine-details"}, 200),
            ):
                before = len(opened)
                response = await client.post(
                    target,
                    json={"root": str(tmp_path)},
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            Principal("person", {}, machine_permissions=frozenset(permissions)),
                            method="POST",
                            target=target,
                            local_to_machine=False,
                            machine_access_enabled=True,
                        )
                    },
                )
                assert response.status == expected_status
                body = await response.json()
                if expected_status == 403:
                    assert len(opened) == before
                else:
                    assert opened[before:] == [tmp_path]
                    assert body == (
                        {"folder": str(tmp_path)} if "see-machine-details" in permissions else {}
                    )

    run_scenario(scenario())


@pytest.mark.parametrize("action", ["stop", "restart", "shutdown"])
def test_home_control_does_not_grant_machine_details(tmp_path: Path, action: str) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import Principal, install_auth
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        engine = TestServer(make_engine("main", supervisor={"state": "ready", "restarts": 0}))
        await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine.make_url("")).rstrip("/")

        def stop(target: OpenTarget) -> None:
            if action == "shutdown":
                raise OSError(f"Cleanup failed at {target.root}")

        def headers(method: str, path: str, details: bool) -> dict[str, str]:
            permissions = {"control-engine"}
            if details:
                permissions.add("see-machine-details")
            return {
                CALLER_HEADER: sign_caller(
                    signer,
                    Principal("person", {}, machine_permissions=frozenset(permissions)),
                    method=method,
                    target=path,
                    local_to_machine=False,
                    machine_access_enabled=True,
                )
            }

        home = Home(installations=lambda: frozenset({tmp_path}), start=start, stop=stop)
        app = create_home_app(home, frontend=None)
        install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
        path = "/supervisor/shutdown" if action == "shutdown" else f"/supervisor/engine/{action}"
        async with (
            engine,
            TestClient(
                TestServer(app), headers=headers("GET", "/supervisor/status", True)
            ) as client,
        ):
            for details in (True, False, True):
                await home.open(tmp_path, "main")
                await wait_for(client, lambda status: status["state"] == "ready")
                response = await client.post(path, headers=headers("POST", path, details))
                assert response.status == 200
                body = await response.json()
                assert (str(tmp_path) in json.dumps(body)) is details
                if action == "shutdown":
                    assert body["status"] == "partial"
                    assert len(body["failed"]) == 1

    run_scenario(scenario())


def test_library_response_rechecks_path_visibility_after_reading_body(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient
    from dinkster_security.machine_access import MachineAccessPolicy

    library = tmp_path / "library"
    with LibraryClient(library) as helper:
        helper.call("projects.register", id="film")
        helper.call(
            "folders.grants.patch",
            revision=0,
            patch={
                "mounts": {
                    "output": {
                        "path": str(tmp_path),
                        "mode": "readwrite",
                        "priority": 0,
                        "kind": "image/output",
                    }
                }
            },
        )

    async def scenario() -> None:
        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        body_started, release_body = asyncio.Event(), asyncio.Event()

        @web.middleware
        async def observe_body(request: web.Request, handler: Any) -> web.StreamResponse:
            if request.method == "PATCH":
                asyncio.get_running_loop().call_soon(body_started.set)
            return await handler(request)

        app = create_home_app(
            Home(installations=frozenset), frontend=None, library=library, machine_access=policy
        )
        app.middlewares.append(observe_body)
        async with TestClient(TestServer(app)) as client:
            visible = await (await client.get("/api/projects/film")).json()
            assert str(tmp_path) in json.dumps(visible)

            async def delayed_body() -> AsyncIterator[bytes]:
                body = json.dumps(
                    {"revision": visible["project"]["revision"], "patch": {"name": "Renamed"}}
                ).encode()
                yield body[:1]
                await release_body.wait()
                yield body[1:]

            key_id, token = policy.create_key("library-request")
            pending = asyncio.ensure_future(
                client.patch(
                    "/api/projects/film",
                    data=delayed_body(),
                    headers={"Authorization": f"Bearer {token}"},
                )
            )
            try:
                await asyncio.wait_for(body_started.wait(), timeout=5)
                policy.revoke_key(key_id)
                release_body.set()
                response = await asyncio.wait_for(pending, timeout=5)
                assert response.status == 200, await response.text()
                body = await response.json()
                assert body["project"]["name"] == "Renamed"
                assert "filesFolder" not in body["project"] and "folder" not in body["project"]
                assert str(tmp_path) not in json.dumps(body)
                visible = await (await client.get("/api/projects/film")).json()
                assert str(tmp_path) in json.dumps(visible)
            finally:
                release_body.set()
                await asyncio.gather(pending, return_exceptions=True)

    run_scenario(scenario())


@pytest.mark.parametrize("level", ["locked", "this-computer-only", "signed-in-people", "open"])
def test_home_machine_policy_guards_folder_actions(tmp_path: Path, level: str) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    settings = tmp_path / "machine.sqlite3"
    MachineAccessPolicy.from_settings(settings, level=level)

    async def scenario() -> None:
        policy = MachineAccessPolicy.from_settings(settings)
        body_started, release_body = asyncio.Event(), asyncio.Event()
        opened: list[Path] = []

        async def opener(folder: Path) -> None:
            opened.append(folder)

        @web.middleware
        async def observe_body(request: web.Request, handler: Any) -> web.StreamResponse:
            if request.headers.get("X-Test-Pause") == "1":
                asyncio.get_running_loop().call_soon(body_started.set)
            return await handler(request)

        async def delayed_body(value: dict[str, str]) -> AsyncIterator[bytes]:
            body = json.dumps(value).encode()
            yield body[:1]
            await release_body.wait()
            yield body[1:]

        app = create_home_app(
            Home(installations=lambda: frozenset({tmp_path})),
            frontend=None,
            machine_access=policy,
            open_folder=opener,
        )
        app.middlewares.append(observe_body)
        async with TestClient(TestServer(app)) as client:
            response = await client.post(
                "/supervisor/folders/create", json={"parent": str(tmp_path), "name": "created"}
            )
            if level == "locked":
                assert response.status == 403
                assert await response.json() == {
                    "error": "machine-permission-required",
                    "permission": "manage-storage",
                }
                assert not (tmp_path / "created").exists()
            else:
                assert response.status == 201
                assert (tmp_path / "created").is_dir()
                listing = await client.get("/supervisor/folders", params={"path": str(tmp_path)})
                assert listing.status == 200
                assert (await listing.json())["folders"] == [
                    {"name": "created", "path": str(tmp_path / "created")}
                ]
                for target, body, success in (
                    (
                        "/supervisor/folders/create",
                        {"parent": str(tmp_path), "name": "revoked"},
                        201,
                    ),
                    ("/supervisor/installations/folder", {"root": str(tmp_path)}, 200),
                ):
                    body_started.clear()
                    release_body.clear()
                    key_id, token = policy.create_key("folder-request")
                    pending = asyncio.ensure_future(
                        client.post(
                            target,
                            data=delayed_body(body),
                            headers={"Authorization": f"Bearer {token}", "X-Test-Pause": "1"},
                        )
                    )
                    try:
                        await asyncio.wait_for(body_started.wait(), timeout=5)
                        policy.revoke_key(key_id)
                        release_body.set()
                        refused = await asyncio.wait_for(pending, timeout=5)
                        assert refused.status == 403, await refused.text()
                        assert not (tmp_path / "revoked").exists()
                        assert not opened
                    finally:
                        release_body.set()
                        await asyncio.gather(pending, return_exceptions=True)
                    _, replacement = policy.create_key("folder-request")
                    allowed = await client.post(
                        target,
                        json={**body, "name": "replacement"} if success == 201 else body,
                        headers={"Authorization": f"Bearer {replacement}"},
                    )
                    assert allowed.status == success, await allowed.text()
                    if success == 201:
                        assert (tmp_path / "replacement").is_dir()
                    else:
                        assert opened == [tmp_path]

    run_scenario(scenario())


def test_home_folder_navigation_and_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = tmp_path / "home"
    selected.mkdir()
    for name in ("Zulu", "Alpha"):
        (selected / name).mkdir()
    (selected / "file").write_text("not a folder")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: selected))

    async def scenario() -> None:
        @web.middleware
        async def peer(request: web.Request, handler: Any) -> web.StreamResponse:
            remote = request.headers.get("X-Test-Peer")
            return await handler(request.clone(remote=remote) if remote else request)

        app = create_home_app(Home(installations=frozenset), frontend=None)
        app.middlewares.insert(0, peer)
        async with TestClient(TestServer(app)) as client:
            listing = {
                "path": str(selected),
                "parent": str(tmp_path),
                "folders": [
                    {"name": name, "path": str(selected / name)} for name in ("Alpha", "Zulu")
                ],
            }
            for params in (
                {},
                {"path": ""},
                {"path": str(selected / "lost" / "child"), "nearest": "true"},
            ):
                response = await client.get("/supervisor/folders", params=params)
                assert response.status == 200
                assert await response.json() == listing
            response = await client.get("/supervisor/folders", headers={"X-Test-Peer": "::1"})
            assert (response.status, await response.json()) == (200, listing)
            for path, code, error in (
                (str(selected / "missing"), 404, "not-found"),
                (str(selected / "file"), 403, "cannot-open"),
                ("relative", 403, "cannot-open"),
                (str(selected) + "\0", 403, "cannot-open"),
            ):
                response = await client.get("/supervisor/folders", params={"path": path})
                assert (response.status, await response.json()) == (code, {"error": error})
            response = await client.get(
                "/supervisor/folders", params={"path": str(selected / "file"), "nearest": "true"}
            )
            assert (response.status, await response.json()) == (403, {"error": "cannot-open"})
            response = await client.get(
                "/supervisor/folders", params={"path": str(selected / "Alpha")}
            )
            assert await response.json() == {
                "path": str(selected / "Alpha"),
                "parent": str(selected),
                "folders": [],
            }
            root = Path(selected.anchor)
            response = await client.get("/supervisor/folders", params={"path": str(root)})
            assert (await response.json())["parent"] is None
            response = await client.post(
                "/supervisor/folders/create", json={"parent": str(selected), "name": "New folder"}
            )
            assert (response.status, await response.json()) == (
                201,
                {"path": str(selected / "New folder")},
            )
            assert (selected / "New folder").is_dir()
            before = sorted(selected.iterdir())
            for name in (
                "",
                "  ",
                ".",
                "..",
                "../escape",
                "a/b",
                "a\\b",
                "/absolute",
                "C:drive",
                "bad\0name",
                "New folder",
                "file",
            ):
                response = await client.post(
                    "/supervisor/folders/create", json={"parent": str(selected), "name": name}
                )
                assert (response.status, await response.json()) == (409, {"error": "cannot-create"})
                assert sorted(selected.iterdir()) == before
            for parent in ("relative", str(selected / "missing"), str(selected / "file")):
                response = await client.post(
                    "/supervisor/folders/create", json={"parent": parent, "name": "child"}
                )
                assert (response.status, await response.json()) == (409, {"error": "cannot-create"})

    run_scenario(scenario())


def test_home_folder_routes_refuse_nonlocal_peers_before_filesystem_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*args: object, **kwargs: object) -> Any:
        raise AssertionError("nonlocal request touched the filesystem")

    async def scenario() -> None:
        @web.middleware
        async def peer(request: web.Request, handler: Any) -> web.StreamResponse:
            remote = request.headers["X-Test-Peer"]
            cloned = request.clone(remote=remote)
            if remote == "missing":
                # clone(remote=None) retains the transport's real loopback address.
                cloned._cache["remote"] = None
            return await handler(cloned)

        app = create_home_app(Home(installations=frozenset), frontend=None)
        app.middlewares.insert(0, peer)
        async with TestClient(TestServer(app)) as client:
            with monkeypatch.context() as patch:
                patch.setattr(Path, "home", unexpected)
                patch.setattr(Path, "resolve", unexpected)
                patch.setattr(Path, "mkdir", unexpected)
                for remote in ("192.0.2.7", "missing", "invalid"):
                    headers = {
                        "X-Test-Peer": remote,
                        "X-Forwarded-For": "127.0.0.1",
                        "Forwarded": "for=127.0.0.1",
                    }
                    response = await client.get("/supervisor/folders/places", headers=headers)
                    assert (response.status, await response.json()) == (200, {"places": []})
                    response = await client.get(
                        "/supervisor/folders", params={"path": str(tmp_path)}, headers=headers
                    )
                    assert (response.status, await response.json()) == (
                        403,
                        {"error": "cannot-open"},
                    )
                    response = await client.post(
                        "/supervisor/folders/create", data="not json", headers=headers
                    )
                    assert (response.status, await response.json()) == (
                        403,
                        {"error": "cannot-create"},
                    )
                    response = await client.post(
                        "/supervisor/folders/create",
                        json={"parent": str(tmp_path), "name": "forbidden"},
                        headers=headers,
                    )
                    assert (response.status, await response.json()) == (
                        403,
                        {"error": "cannot-create"},
                    )
        assert list(tmp_path.iterdir()) == []

    run_scenario(scenario())


def test_home_folders_return_canonical_paths_for_directory_links(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "child").mkdir()
    alias = tmp_path / "alias"
    symlink_or_skip(alias, target, target_is_directory=True)

    async def scenario() -> None:
        app = create_home_app(Home(installations=frozenset), frontend=None)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/supervisor/folders", params={"path": str(alias)})
            assert (response.status, await response.json()) == (
                200,
                {
                    "path": str(target.resolve()),
                    "parent": str(tmp_path.resolve()),
                    "folders": [{"name": "child", "path": str((target / "child").resolve())}],
                },
            )
            response = await client.post(
                "/supervisor/folders/create", json={"parent": str(alias), "name": "new"}
            )
            assert (response.status, await response.json()) == (
                201,
                {"path": str((target / "new").resolve())},
            )
            response = await client.get("/supervisor/folders", params={"path": str(tmp_path)})
            folders = (await response.json())["folders"]
            assert folders[0] == {"name": "alias", "path": str(target.resolve())}

    run_scenario(scenario())


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_home_folder_places_discover_disks_and_preserve_unknown_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    from dinkster_supervisor import home_folders, home_sources

    home, disk, pseudo = (tmp_path / name for name in ("home", "disk space", "pseudo"))
    for path in (home, disk, pseudo):
        path.mkdir()
    file = tmp_path / "file"
    file.write_text("not a disk")
    roots = [home, disk, disk / ".." / disk.name, file]
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(home_folders, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        home_folders, "os", SimpleNamespace(listdrives=lambda: [str(p) for p in roots])
    )
    read_text, iterdir = Path.read_text, Path.iterdir

    def mounts(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == Path("/proc/self/mountinfo"):
            rows = []
            for index, root in enumerate([*roots, pseudo]):
                escaped = str(root).replace(" ", "\\040")
                source, kind = ("tmpfs", "tmpfs") if root == pseudo else ("/dev/sda1", "ext4")
                if root == disk:
                    source, kind = "tank/data", "zfs"
                rows.append(f"{index} 0 8:1 / {escaped} rw - {kind} {source} rw")
            return "\n".join(rows)
        return read_text(path, *args, **kwargs)

    def volumes(path: Path) -> Any:
        return iter([*roots, pseudo]) if path == Path("/Volumes") else iterdir(path)

    def room(path: Any) -> Any:
        if Path(path) == disk:
            raise PermissionError
        return SimpleNamespace(free=1234567)

    monkeypatch.setattr(Path, "read_text", mounts)
    monkeypatch.setattr(Path, "iterdir", volumes)
    monkeypatch.setattr(Path, "is_mount", lambda path: path in roots)
    monkeypatch.setattr(home_sources.shutil, "disk_usage", room)

    async def scenario() -> None:
        app = create_home_app(Home(installations=frozenset), frontend=None)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/supervisor/folders/places")
            assert response.status == 200
            expected = [{"kind": "home", "name": "Home", "path": str(home), "freeBytes": 1234567}]
            if platform != "win32":
                root = Path("/").resolve()
                expected.append(
                    {
                        "kind": "disk",
                        "name": str(Path("/")),
                        "path": str(root),
                        "freeBytes": 1234567,
                    }
                )
            expected.append(
                {"kind": "disk", "name": "disk space", "path": str(disk), "freeBytes": None}
            )
            assert await response.json() == {"places": expected}

    run_scenario(scenario())


def test_home_folder_permission_errors_are_safe_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    denied = tmp_path / "denied"
    denied.mkdir()
    iterdir, mkdir = Path.iterdir, Path.mkdir

    def listing(path: Path) -> Any:
        if path == denied:
            raise PermissionError("private diagnostic")
        return iterdir(path)

    def create(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.parent == denied:
            raise PermissionError("private diagnostic")
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", listing)
    monkeypatch.setattr(Path, "mkdir", create)

    async def scenario() -> None:
        app = create_home_app(Home(installations=frozenset), frontend=None)
        async with TestClient(TestServer(app)) as client:
            response = await client.get(
                "/supervisor/folders", params={"path": str(denied), "nearest": "true"}
            )
            assert (response.status, await response.json()) == (403, {"error": "cannot-open"})
            response = await client.post(
                "/supervisor/folders/create", json={"parent": str(denied), "name": "child"}
            )
            assert (response.status, await response.json()) == (409, {"error": "cannot-create"})
            assert not (denied / "child").exists()

    run_scenario(scenario())


def make_engine(
    name: str, seen: list[dict[str, str]] | None = None, supervisor: dict | None = None
) -> web.Application:
    """A stand-in for an engine's managed supervisor and the engine behind it."""
    app = web.Application()
    state = supervisor if supervisor is not None else {"state": "ready", "restarts": 0}

    async def status(request: web.Request) -> web.Response:
        body = {"protocol": 1, "state": state["state"]}
        if "detail" in state:
            body["detail"] = state["detail"]
        if "reason" in state:
            body["reason"] = state["reason"]
        return web.json_response(body)

    async def restart(request: web.Request) -> web.Response:
        state.update(state="ready", restarts=state["restarts"] + 1)
        state.pop("detail", None)
        return web.json_response({"protocol": 1, "state": "ready"})

    async def nodes(request: web.Request) -> web.Response:
        return web.json_response({"engine": name})

    async def asset(request: web.Request) -> web.Response:
        return web.json_response({"engine": name, "asset": request.match_info["digest"]})

    async def change(request: web.Request) -> web.Response:
        if seen is not None:
            seen.append({"origin": request.headers.get("Origin", "")})
        return web.json_response({"engine": name, "body": await request.json()})

    async def events(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(f"hello from {name}")
        async for _message in ws:
            pass
        return ws

    app.router.add_get("/supervisor/status", status)
    app.router.add_post("/supervisor/engine/restart", restart)
    app.router.add_get("/api/nodes", nodes)
    app.router.add_get("/assets/{digest}", asset)
    app.router.add_post("/api/change", change)
    app.router.add_get("/api/events", events)
    return app


async def wait_for(
    client: TestClient, predicate: Callable[[dict], bool], path: str = "/supervisor/status"
) -> dict:
    status: dict = {}
    for _ in range(200):
        status = await (await client.get(path)).json()
        if predicate(status):
            return status
        await asyncio.sleep(0.02)
    raise AssertionError(f"status never matched: {status}")


def test_frontend_and_status_answer_with_no_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home_folder = tmp_path / "configured-home"
    monkeypatch.setenv("DINKSTER_HOME", str(home_folder))

    async def scenario() -> None:
        frontend = make_frontend(tmp_path / "frontend")
        (tmp_path / "secret.txt").write_text("outside")
        for name, body in (
            ("large.js", b"j" * 1024),
            ("large.svg", b"s" * 1024),
            ("small.css", b"c" * 1023),
            ("font.woff2", b"w" * 1024),
        ):
            (frontend / "assets" / name).write_bytes(body)
        home = Home(installations=frozenset)
        client = TestClient(TestServer(create_home_app(home, frontend=frontend)))
        await client.start_server()
        try:
            page = await client.get("/")
            assert page.status == 200 and "<title>Dinkster</title>" in await page.text()
            script = await client.get("/assets/index-abc.js")
            assert script.status == 200
            assert script.headers["Content-Type"].startswith("text/javascript")
            assert await script.text() == "export const built = true\n"
            for name, expected, compressed in (
                ("large.js", b"j" * 1024, True),
                ("large.svg", b"s" * 1024, True),
                ("small.css", b"c" * 1023, False),
                ("font.woff2", b"w" * 1024, False),
            ):
                for method in ("GET", "HEAD"):
                    response = await client.request(
                        method,
                        "/assets/" + name,
                        headers={"Accept-Encoding": "gzip"},
                        auto_decompress=False,
                    )
                    assert response.status == 200
                    assert (response.headers.get("Content-Encoding") == "gzip") == compressed
                    body = await response.read()
                    assert (
                        body if method == "HEAD" or not compressed else gzip.decompress(body)
                    ) == (b"" if method == "HEAD" else expected)
            assert (await client.get("/assets/..%2F..%2Fsecret.txt")).status == 503

            status = await (await client.get("/supervisor/status")).json()
            assert status["protocol"] == 1 and status["role"] == "home"
            assert status["state"] == "stopped" and "open" not in status
            assert status["execution"] is None
            assert (await (await client.get("/supervisor/status?project=default")).json())[
                "execution"
            ] is None
            assert status["installations"] == 0
            assert status["projectsFolder"] == str(home_folder / "projects")
            assert not (home_folder / "projects").exists()

            refused = await client.get("/api/nodes")
            assert refused.status == 503
            assert (await refused.json())["error"] == "engine-not-ready"
            with pytest.raises(aiohttp.WSServerHandshakeError) as handshake:
                await client.ws_connect("/api/events")
            assert handshake.value.status == 503
        finally:
            await client.close()

    run_scenario(scenario())


def test_overlapping_home_readers_share_discovery_but_later_reads_are_fresh(
    tmp_path: Path,
) -> None:
    import threading

    async def scenario() -> None:
        entered, release = threading.Event(), threading.Event()
        roots = frozenset({tmp_path / "first"})
        calls = 0
        broken = False

        def discover() -> frozenset[Path]:
            nonlocal calls
            calls += 1
            entered.set()
            if not release.wait(10):
                raise AssertionError("discovery was not released")
            if broken:
                raise ValueError("registry unavailable")
            return roots

        home = Home(installations=discover)
        first = asyncio.create_task(home.installations())
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            second = asyncio.create_task(home.installations())
            third = asyncio.create_task(home.installation_count())
            # Run both readers up to their first await before releasing discovery.
            await asyncio.sleep(0)
            assert calls == 1
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        finally:
            release.set()
        assert await asyncio.wait_for(second, 10) == roots
        assert await asyncio.wait_for(third, 10) == 1
        assert calls == 1

        roots = frozenset({tmp_path / "second", tmp_path / "third"})
        assert await home.installations() == roots
        assert calls == 2
        broken = True
        with pytest.raises(ValueError, match="registry unavailable"):
            await home.installations()
        broken = False
        roots = frozenset()
        assert await home.installations() == roots
        assert calls == 4

    run_scenario(scenario())


def test_home_status_answers_when_the_wsl_transport_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_supervisor.home_context import WslContext

    context = WslContext("Dinkster-Desktop-0123456789ab", "/home/dinkster/tools/python3")
    monkeypatch.setattr(
        WslContext, "command", lambda *_: [str(tmp_path / "missing-wsl-executable")]
    )

    def installations() -> frozenset[Path]:
        context.call(context.windows_path("/"), "installations")
        raise AssertionError("The missing executable cannot return an installation list")

    async def scenario() -> None:
        home = Home(installations=installations)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            response = await client.get("/supervisor/status")
            assert response.status == 200
            status = await response.json()
            assert status["role"] == "home" and status["state"] == "stopped"
            assert "installations" not in status

    run_scenario(scenario())


@pytest.mark.parametrize("guest_instance", ["windows-listener", "different-guest-instance"])
def test_wsl_home_requires_the_guest_instance_at_its_windows_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guest_instance: str
) -> None:
    from dinkster_supervisor import environment_runtime as runtime
    from dinkster_supervisor import home as module
    from dinkster_supervisor.home_context import WslContext
    from dinkster_supervisor.supervisor import EngineLink, create_supervisor_app

    async def scenario() -> None:
        root = tmp_path / "guest-installation"
        server = TestServer(
            create_supervisor_app(EngineLink(state="ready"), instance="windows-listener")
        )
        async with TestClient(server):
            url = str(server.make_url("")).rstrip("/")
            context = WslContext("Dinkster-Desktop-0123456789ab", "/home/dinkster/tools/python3")
            monkeypatch.setattr(module, "installation_context", lambda _: context)
            monkeypatch.setattr(runtime, "installation_context", lambda _: context)
            monkeypatch.setattr(
                WslContext,
                "call",
                lambda _self, _root, operation, *_: (
                    [{"name": "main", "state": "ready"}]
                    if operation == "status"
                    else {"url": url, "instance": guest_instance, "state": "ready"}
                ),
            )

            async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
                return url

            home = Home(
                installations=lambda: frozenset({root.resolve()}),
                start=start,
                control=runtime.control_engine,
                watch_interval=0.02,
            )
            async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
                assert (
                    await client.post("/supervisor/engine", json={"root": str(root)})
                ).status == 200
                status = await wait_for(client, lambda s: s["state"] in {"ready", "failed"})
                if guest_instance == "windows-listener":
                    assert status["state"] == "ready"
                    await server.close()
                    await wait_for(client, lambda s: s["state"] == "failed")
                    assert (
                        await client.post("/api/projects", json={"id": "private"})
                    ).status == 503
                else:
                    assert status["state"] == "failed"
                    assert "Windows address" in status["detail"]
                    assert (
                        await client.post("/api/projects", json={"id": "private"})
                    ).status == 503

    run_scenario(scenario())


@pytest.mark.parametrize("withdrawal", ["key", "selection"])
def test_engine_selection_rechecks_authority_after_registry_lookup(
    tmp_path: Path, withdrawal: str
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        discovered, release = asyncio.Event(), threading.Event()
        hold_discovery = False
        roots = (tmp_path / "first", tmp_path / "second")

        def installations() -> frozenset[Path]:
            nonlocal hold_discovery
            if hold_discovery:
                hold_discovery = False
                loop.call_soon_threadsafe(discovered.set)
                if not release.wait(timeout=5):
                    raise AssertionError("Registry lookup was not released")
            return frozenset(roots)

        engines = {root: TestServer(make_engine(root.name)) for root in roots}
        for server in engines.values():
            await server.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engines[target.root].make_url("")).rstrip("/")

        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        home = Home(installations=installations, start=start, stop=lambda _: None)
        client = TestClient(TestServer(create_home_app(home, frontend=None, machine_access=policy)))
        await client.start_server()
        pending = None
        try:
            assert (
                await client.post("/supervisor/engine", json={"root": str(roots[0])})
            ).status == 200
            await wait_for(client, lambda status: status["state"] == "ready")
            key_id, token = policy.create_key("select-installation")
            hold_discovery = True
            pending = asyncio.ensure_future(
                client.post(
                    "/supervisor/engine",
                    json={"root": str(roots[1])},
                    headers={"Authorization": f"Bearer {token}"},
                )
            )
            await asyncio.wait_for(discovered.wait(), timeout=5)
            if withdrawal == "key":
                policy.revoke_key(key_id)
            else:
                assert (
                    await client.post("/supervisor/engine", json={"root": str(roots[0])})
                ).status == 200
                await wait_for(client, lambda status: status["state"] == "ready")
            release.set()
            refused = await asyncio.wait_for(pending, timeout=5)
            assert refused.status == (403 if withdrawal == "key" else 409), await refused.text()
            assert await (await client.get("/api/nodes")).json() == {"engine": "first"}
            _, replacement = policy.create_key("select-installation")
            allowed = await client.post(
                "/supervisor/engine",
                json={"root": str(roots[1])},
                headers={"Authorization": f"Bearer {replacement}"},
            )
            assert allowed.status == 200, await allowed.text()
            await wait_for(client, lambda status: status["state"] == "ready")
            assert await (await client.get("/api/nodes")).json() == {"engine": "second"}
        finally:
            release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await client.close()
            for server in engines.values():
                await server.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "action,paused",
    [
        ("stop", "queue"),
        ("restart", "queue"),
        ("shutdown", "queue"),
        ("stop", "effect"),
        ("shutdown", "effect"),
    ],
)
def test_queued_engine_control_rechecks_authority(tmp_path: Path, action: str, paused: str) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    path = "/supervisor/shutdown" if action == "shutdown" else f"/supervisor/engine/{action}"

    async def scenario() -> None:
        changing, release, admitted = asyncio.Event(), asyncio.Event(), asyncio.Event()
        hold_change = False
        stopped: list[OpenTarget] = []
        supervisor = {"state": "ready", "restarts": 0}
        engine = TestServer(make_engine("main", supervisor=supervisor))
        await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine.make_url("")).rstrip("/")

        async def changed() -> None:
            if hold_change:
                changing.set()
                await release.wait()

        @web.middleware
        async def observe_control(request: web.Request, handler: Any) -> web.StreamResponse:
            if request.path == path:
                asyncio.get_running_loop().call_soon(admitted.set)
            return await handler(request)

        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        home = Home(installations=lambda: frozenset({tmp_path}), start=start, stop=stopped.append)
        home.on_change(changed)
        app = create_home_app(home, frontend=None, machine_access=policy)
        app.middlewares.append(observe_control)
        client = TestClient(TestServer(app))
        await client.start_server()
        opening = stopping = None
        try:
            assert (
                await client.post("/supervisor/engine", json={"root": str(tmp_path)})
            ).status == 200
            await wait_for(client, lambda status: status["state"] == "ready")
            hold_change = True
            if paused == "queue":
                opening = asyncio.ensure_future(
                    client.post("/supervisor/engine", json={"root": str(tmp_path)})
                )
                await asyncio.wait_for(changing.wait(), timeout=5)
            key_id, token = policy.create_key("stop-engine")
            stopping = asyncio.ensure_future(
                client.post(path, headers={"Authorization": f"Bearer {token}"})
            )
            await asyncio.wait_for(admitted.wait(), timeout=5)
            if paused == "effect":
                await asyncio.wait_for(changing.wait(), timeout=5)
            policy.revoke_key(key_id)
            release.set()
            if opening is not None:
                assert (await asyncio.wait_for(opening, timeout=5)).status == 200
            refused = await asyncio.wait_for(stopping, timeout=5)
            assert refused.status == 403, await refused.text()
            assert not stopped and supervisor["restarts"] == 0
            if paused == "queue":
                await wait_for(client, lambda status: status["state"] == "ready")
                assert await (await client.get("/api/nodes")).json() == {"engine": "main"}
            _, replacement = policy.create_key("stop-engine")
            allowed = await client.post(path, headers={"Authorization": f"Bearer {replacement}"})
            assert allowed.status == 200, await allowed.text()
            if action != "restart":
                assert (await allowed.json())[
                    "status" if action == "shutdown" else "state"
                ] == "stopped"
                assert stopped == [OpenTarget(tmp_path, "main")]
            else:
                await wait_for(client, lambda status: status["state"] == "ready")
                assert supervisor["restarts"] == 1
        finally:
            release.set()
            await asyncio.gather(
                *(task for task in (opening, stopping) if task is not None), return_exceptions=True
            )
            await client.close()
            await engine.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "method,path,pause_response",
    [
        ("GET", "/api/nodes", False),
        ("POST", "/supervisor/engine/stop", False),
        ("GET", "/supervisor/status", True),
    ],
)
def test_request_cannot_follow_an_installation_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, path: str, pause_response: bool
) -> None:
    from dinkster_security.auth import LOCAL_PRINCIPAL, Principal
    from dinkster_security.machine_access import MachineAccessPolicy
    from dinkster_supervisor import home as module

    async def scenario() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        handle_status = module._handle_status

        async def paused_status(request: web.Request) -> web.Response:
            if pause_response and request.headers.get("Authorization") == "Bearer paused":
                started.set()
                await release.wait()
            return await handle_status(request)

        monkeypatch.setattr(module, "_handle_status", paused_status)

        class PausingAuthenticator:
            async def authenticate(self, token: str) -> Principal | None:
                if token == "paused" and not pause_response:
                    started.set()
                    await release.wait()
                return LOCAL_PRINCIPAL if token in {"owner", "paused"} else None

        roots = (tmp_path / "first", tmp_path / "second")
        engines = {root: TestServer(make_engine(root.name)) for root in roots}
        for server in engines.values():
            await server.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            url = str(engines[target.root].make_url("")).rstrip("/")
            found(url)
            return url

        home = Home(installations=lambda: frozenset(roots), start=start, watch_interval=0.02)
        client = TestClient(
            TestServer(
                create_home_app(
                    home,
                    frontend=None,
                    authenticator=PausingAuthenticator(),
                    machine_access=MachineAccessPolicy(),
                )
            ),
            headers={"Authorization": "Bearer owner"},
        )
        pending = None
        await client.start_server()
        try:
            assert (
                await client.post("/supervisor/engine", json={"root": str(roots[0])})
            ).status == 200
            await wait_for(client, lambda status: status["state"] == "ready")
            assert await (await client.get("/api/nodes")).json() == {"engine": "first"}
            pending = asyncio.ensure_future(
                client.request(method, path, headers={"Authorization": "Bearer paused"})
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            assert (
                await client.post("/supervisor/engine", json={"root": str(roots[1])})
            ).status == 200
            await wait_for(client, lambda status: status["state"] == "ready")
            release.set()
            response = await asyncio.wait_for(pending, timeout=5)
            assert response.status == 409, await response.text()
            assert await response.json() == {"error": "engine-selection-changed"}
            assert await (await client.get("/api/nodes")).json() == {"engine": "second"}
        finally:
            release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await client.close()
            for server in engines.values():
                await server.close()

    run_scenario(scenario())


def test_open_engine_receives_the_api_and_events_until_another_opens(tmp_path: Path) -> None:
    async def scenario() -> None:
        frontend = make_frontend(tmp_path / "frontend")
        first_root, second_root = tmp_path / "first", tmp_path / "second"
        seen: list[dict[str, str]] = []
        handshake_started, release_handshake = asyncio.Event(), asyncio.Event()
        body_started, release_body = asyncio.Event(), asyncio.Event()

        @web.middleware
        async def observe_body(request: web.Request, handler: Any) -> web.StreamResponse:
            if request.query.get("pause_body") == "1":
                asyncio.get_running_loop().call_soon(body_started.set)
            return await handler(request)

        async def delayed_body() -> AsyncIterator[bytes]:
            yield b"first"
            await release_body.wait()
            yield b"second"

        @web.middleware
        async def pause_handshake(request: web.Request, handler: Any) -> web.StreamResponse:
            if request.path == "/api/events" and request.query.get("pause") == "1":
                handshake_started.set()
                await release_handshake.wait()
            return await handler(request)

        first_app = make_engine("first", seen)
        first_app.middlewares.append(pause_handshake)
        engines = {
            first_root: TestServer(first_app),
            second_root: TestServer(make_engine("second")),
        }
        for server in engines.values():
            await server.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            url = str(engines[target.root].make_url("")).rstrip("/")
            found(url)
            return url

        home = Home(
            installations=lambda: frozenset(path.resolve() for path in engines),
            start=start,
            watch_interval=0.02,
        )
        app = create_home_app(home, frontend=frontend)
        app.middlewares.append(observe_body)
        client = TestClient(TestServer(app))
        pending_socket = None
        pending_http = None
        await client.start_server()
        try:
            unknown = await client.post("/supervisor/engine", json={"root": str(tmp_path / "x")})
            assert unknown.status == 404
            assert (await (await client.get("/supervisor/status")).json())["state"] == "stopped"

            opened = await client.post("/supervisor/engine", json={"root": str(first_root)})
            assert opened.status == 200
            status = await wait_for(client, lambda s: s["state"] == "ready")
            assert status["open"]["root"] == str(first_root.resolve())
            assert status["open"]["engine"] == "main"
            unverified = (await (await client.get("/supervisor/status?project=default")).json())[
                "execution"
            ]
            assert unverified["host"] == {"kind": "unknown", "distribution": None}
            assert unverified["filesystem"] is None
            assert await (await client.get("/api/nodes")).json() == {"engine": "first"}
            # A built frontend file wins over an engine path of the same shape.
            assert await (await client.get("/assets/index-abc.js")).text() == (
                "export const built = true\n"
            )
            assert await (await client.get("/assets/0123abcd")).json() == {
                "engine": "first",
                "asset": "0123abcd",
            }

            own = str(client.make_url("")).rstrip("/")
            changed = await client.post("/api/change", json={"a": 1}, headers={"Origin": own})
            assert await changed.json() == {"engine": "first", "body": {"a": 1}}
            assert seen == [{"origin": str(engines[first_root].make_url("")).rstrip("/")}]
            hostile = await client.post(
                "/api/change", json={}, headers={"Origin": "https://evil.example"}
            )
            assert hostile.status == 403 and len(seen) == 1

            socket = await client.ws_connect("/api/events")
            assert (await socket.receive(timeout=5)).data == "hello from first"
            pending_socket = asyncio.ensure_future(client.ws_connect("/api/events?pause=1"))
            await asyncio.wait_for(handshake_started.wait(), timeout=5)
            pending_http = asyncio.ensure_future(
                client.get("/api/nodes?pause_body=1", data=delayed_body())
            )
            await asyncio.wait_for(body_started.wait(), timeout=5)

            await client.post("/supervisor/engine", json={"root": str(second_root)})
            closed = await socket.receive(timeout=5)
            assert closed.type == WSMsgType.CLOSE and closed.data == ENGINE_CHANGED
            status = await wait_for(client, lambda s: s["state"] == "ready")
            assert status["open"]["root"] == str(second_root.resolve())
            release_body.set()
            try:
                resumed_http = await asyncio.wait_for(pending_http, timeout=5)
            except aiohttp.ClientError:
                pass
            else:
                assert await resumed_http.json() == {"engine": "second"}
            release_handshake.set()
            try:
                resumed = await asyncio.wait_for(pending_socket, timeout=5)
            except aiohttp.ClientError:
                pass
            else:
                # A client may retry the disconnected handshake on the new selection.
                assert (await resumed.receive(timeout=5)).data == "hello from second"
                await resumed.close()
            assert await (await client.get("/api/nodes")).json() == {"engine": "second"}
            socket = await client.ws_connect("/api/events")
            assert (await socket.receive(timeout=5)).data == "hello from second"
            await socket.close()
        finally:
            release_handshake.set()
            release_body.set()
            if pending_http is not None:
                await asyncio.gather(pending_http, return_exceptions=True)
            if pending_socket is not None:
                await asyncio.gather(pending_socket, return_exceptions=True)
            await client.close()
            for server in engines.values():
                await server.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "system,release,expected_platform,mechanism",
    [
        ("Linux", "6.8.0", "linux", "bubblewrap"),
        ("Windows", "10", "windows", "windows-process-container"),
        ("Linux", "6.6.87.2-microsoft-standard-WSL2", "linux-wsl", "bubblewrap"),
        ("Darwin", "24.0.0", "macos", "seatbelt"),
    ],
)
def test_installation_readiness_reports_selected_worker_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    release: str,
    expected_platform: str,
    mechanism: str,
) -> None:
    from dinkster_supervisor import environment_runtime, environment_sandbox, home, home_context
    from dinkster_supervisor.environment_state import interpreter
    from test_environment_runtime import make_generation

    root = tmp_path / "installation"
    make_generation(root)
    site = Path(
        subprocess.check_output(
            [
                str(interpreter(root / "builds/1")),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    # Only the platform boundary is substituted in the selected interpreter.
    (site / "worker-platform.pth").write_text(
        f"import platform; platform.system = lambda: {system!r}; "
        f"platform.release = lambda: {release!r}\n"
    )
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("DINKSTER_MXC_EXECUTABLE", raising=False)

    if expected_platform == "linux-wsl":

        class GuestContext(home_context.WslContext):
            def call(self, root: Path, operation: str, *arguments: object) -> object:
                # In-process WSL transport; guest dispatch and worker subprocess stay real.
                with monkeypatch.context() as guest:
                    guest.setattr(environment_runtime, "installation_context", lambda _: None)
                    guest.setattr(environment_sandbox, "installation_context", lambda _: None)
                    return home_context._dispatch(root, operation, list(arguments))

        context = GuestContext("Dinkster-Desktop-test", sys.executable)
        monkeypatch.setattr(home, "installation_context", lambda _: context)
        monkeypatch.setattr(environment_runtime, "installation_context", lambda _: context)
        monkeypatch.setattr(environment_sandbox, "installation_context", lambda _: context)
        monkeypatch.setattr(home, "known_installations", lambda: frozenset({root.resolve()}))

    async def scenario() -> None:
        app = create_home_app(
            Home(installations=lambda: frozenset({root.resolve()})), frontend=None
        )
        async with TestClient(TestServer(app)) as client:
            response = await client.get(
                "/supervisor/installations/sandbox/readiness", params={"root": str(root)}
            )
            assert response.status == 200
            report = await response.json()
            assert report["platform"] == expected_platform
            assert report["mechanism"] == mechanism
            assert report["status"] == "ok"
            if expected_platform != "macos":
                assert report["available"] is False
            assert report["sandboxPacks"] is False
            assert report["detail"]
            (root / "builds/1/build.json").write_text("unreadable")
            failure = await (
                await client.get(
                    "/supervisor/installations/sandbox/readiness", params={"root": str(root)}
                )
            ).json()
            assert failure["status"] == "failed"
            assert failure["platform"] == failure["mechanism"] == "unknown"
            assert failure["available"] is False
            (root / "current").unlink()
            missing = await (
                await client.get(
                    "/supervisor/installations/sandbox/readiness", params={"root": str(root)}
                )
            ).json()
            assert missing["status"] == "unknown"
            assert missing["platform"] == missing["mechanism"] == "unknown"
            assert missing["available"] is False

    run_scenario(scenario())


def test_installation_readiness_does_not_infer_platform_when_build_is_unreadable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "installation"
    (root / "builds/1").mkdir(parents=True)
    (root / "current").write_text("1\n")
    (root / "builds/1/build.json").write_text("unreadable")

    async def scenario() -> None:
        app = create_home_app(
            Home(installations=lambda: frozenset({root.resolve()})), frontend=None
        )
        async with TestClient(TestServer(app)) as client:
            response = await client.get(
                "/supervisor/installations/sandbox/readiness", params={"root": str(root)}
            )
            assert response.status == 200
            report = await response.json()
            assert report["status"] == "failed"
            assert report["platform"] == report["mechanism"] == "unknown"
            assert report["available"] is False
            assert "Update or repair" in report["detail"]

    run_scenario(scenario())


def test_saved_sandbox_refusal_reaches_public_status_without_relabelling_other_failures(
    tmp_path: Path,
) -> None:
    from dinkster_supervisor.environment_runtime import engine_status
    from dinkster_supervisor.environment_state import interpreter
    from test_environment_runtime import free_port, make_generation

    root = tmp_path / "installation"
    make_generation(root)
    settings = {
        "format": "dinkster.project/1",
        "channel": "nightly",
        "variant": "linux-cpu",
        "port": free_port(),
        "mirrors": [],
    }
    (root / "environment.json").write_text(json.dumps(settings))
    (root / "pack-sandbox.json").write_text(
        json.dumps({"sandboxPacks": True, "added": {}, "removed": {}})
    )

    site = Path(
        subprocess.check_output(
            [
                str(interpreter(root / "builds/1")),
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    workers = site / "dinkster_workers"
    workers.mkdir()
    (workers / "__init__.py").write_text("")
    (workers / "doctor.py").write_text(
        "import json; print(json.dumps({'format': 'dinkster.sandbox-readiness/1', "
        "'available': False, 'detail': 'bubblewrap is missing'}))\n"
    )

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({root.resolve()}), watch_interval=0.02)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
            await client.post("/supervisor/engine", json={"root": str(root), "engine": "main"})
            status = await wait_for(client, lambda s: s["state"] == "failed")
            assert status["reason"] == {
                "code": "sandbox-unavailable",
                "detail": "bubblewrap is missing",
            }
            assert engine_status(root) == ()
            settings["channel"] = "invalid"
            (root / "environment.json").write_text(json.dumps(settings))
            assert (await client.post("/supervisor/engine/restart")).status == 200
            status = await wait_for(client, lambda s: s["state"] == "failed")
            assert status["detail"] == "environment channel must be stable or nightly"
            assert status["reason"] == {"code": "startup-failed"}

    run_scenario(scenario())


def test_failed_start_is_reported_and_restart_opens_it_again(tmp_path: Path) -> None:
    async def scenario() -> None:
        root = tmp_path / "installation"
        supervisor: dict = {"state": "ready", "restarts": 0}
        engine = TestServer(make_engine("main", supervisor=supervisor))
        await engine.start_server()
        attempts: list[OpenTarget] = []

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            attempts.append(target)
            if len(attempts) == 1:
                raise RuntimeError("engine main failed before becoming ready")
            return str(engine.make_url("")).rstrip("/")

        home = Home(
            installations=lambda: frozenset({root.resolve()}), start=start, watch_interval=0.02
        )
        client = TestClient(TestServer(create_home_app(home, frontend=None)))
        await client.start_server()
        try:
            await client.post("/supervisor/engine", json={"root": str(root), "engine": "main"})
            status = await wait_for(client, lambda s: s["state"] == "failed")
            assert status["detail"] == "engine main failed before becoming ready"
            assert status["reason"] == {"code": "startup-failed"}
            assert status["open"]["root"] == str(root.resolve())
            assert (await (await client.get("/api/nodes")).json())["state"] == "failed"

            assert (await client.post("/supervisor/engine/restart")).status == 200
            await wait_for(client, lambda s: s["state"] == "ready")
            assert await (await client.get("/api/nodes")).json() == {"engine": "main"}

            # An engine that fails under its live supervisor restarts there, not anew.
            supervisor.update(
                state="failed",
                detail="engine exited (exit code 9)",
                reason={"code": "engine-exited"},
            )
            status = await wait_for(client, lambda s: s["state"] == "failed")
            assert status["detail"] == "engine exited (exit code 9)"
            assert status["reason"] == {"code": "engine-exited"}
            assert (await client.post("/supervisor/engine/restart")).status == 200
            status = await wait_for(client, lambda s: s["state"] == "ready")
            assert "reason" not in status
            assert supervisor["restarts"] == 1 and len(attempts) == 2

            await engine.close()
            status = await wait_for(client, lambda s: s["state"] == "failed")
            assert status["detail"] == "the engine stopped answering"
            assert status["reason"] == {"code": "engine-unresponsive"}
            assert (await client.get("/api/nodes")).status == 503
        finally:
            await client.close()
            await engine.close()

    run_scenario(scenario())


def test_an_engine_stopped_elsewhere_reads_stopped_once_its_record_says_so(tmp_path: Path) -> None:
    async def scenario() -> None:
        root = tmp_path / "installation"
        engine = TestServer(make_engine("main"))
        await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine.make_url("")).rstrip("/")

        # The engine's listener closes before its record says stopped.
        checks: list[bool] = []

        def stopped(target: OpenTarget) -> bool:
            checks.append(len(checks) >= 2)
            return checks[-1]

        home = Home(
            installations=lambda: frozenset({root.resolve()}),
            start=start,
            stopped=stopped,
            watch_interval=0.02,
        )
        client = TestClient(TestServer(create_home_app(home, frontend=None)))
        await client.start_server()
        try:
            await client.post("/supervisor/engine", json={"root": str(root)})
            await wait_for(client, lambda s: s["state"] == "ready")
            await engine.close()
            status = await wait_for(client, lambda s: s["state"] == "stopped")
            assert "detail" not in status and checks == [False, False, True]
        finally:
            await client.close()

    run_scenario(scenario())


def test_start_with_nothing_open_opens_the_default_installation_or_says_why(
    tmp_path: Path,
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    async def scenario() -> None:
        default, other, third = (tmp_path / name for name in ("project", "other", "third"))
        known: set[Path] = set()
        loop = asyncio.get_running_loop()
        discovered, release = asyncio.Event(), threading.Event()
        hold_discovery = False

        def installations() -> frozenset[Path]:
            nonlocal hold_discovery
            if hold_discovery:
                hold_discovery = False
                loop.call_soon_threadsafe(discovered.set)
                if not release.wait(timeout=5):
                    raise AssertionError("Registry lookup was not released")
            return frozenset(known)

        engine = TestServer(make_engine("main"))
        await engine.start_server()
        opened: list[Path] = []

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            opened.append(target.root)
            return str(engine.make_url("")).rstrip("/")

        home = Home(
            installations=installations,
            start=start,
            watch_interval=0.02,
            default_root=default,
        )
        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        client = TestClient(TestServer(create_home_app(home, frontend=None, machine_access=policy)))
        await client.start_server()
        pending = None

        async def refusal() -> str:
            response = await client.post("/supervisor/engine/restart")
            assert response.status == 409
            return (await response.json())["message"]

        try:
            assert await refusal() == "No installation is set up on this machine."
            known.update({other.resolve(), third.resolve()})
            assert (await (await client.get("/supervisor/status")).json())["installations"] == 2
            assert "none is the default" in await refusal()
            assert opened == []

            known.add(default.resolve())
            key_id, token = policy.create_key("start-engine")
            hold_discovery = True
            pending = asyncio.ensure_future(
                client.post(
                    "/supervisor/engine/restart", headers={"Authorization": f"Bearer {token}"}
                )
            )
            await asyncio.wait_for(discovered.wait(), timeout=5)
            policy.revoke_key(key_id)
            release.set()
            refused = await asyncio.wait_for(pending, timeout=5)
            assert refused.status == 403, await refused.text()
            assert opened == []
            idle = await (await client.get("/supervisor/status")).json()
            assert idle["state"] == "stopped" and "open" not in idle
            _, replacement = policy.create_key("start-engine")
            allowed = await client.post(
                "/supervisor/engine/restart", headers={"Authorization": f"Bearer {replacement}"}
            )
            assert allowed.status == 200, await allowed.text()
            status = await wait_for(client, lambda s: s["state"] == "ready")
            assert status["open"]["root"] == str(default.resolve())
            assert status["open"]["engine"] == "main"
            assert status["installations"] == 3

            # With the default gone and one installation left, that one opens.
            fresh = Home(
                installations=lambda: frozenset({third.resolve()}),
                start=start,
                default_root=default,
            )
            await fresh.restart()
            assert fresh.target == OpenTarget(third.resolve(), "main")
            await fresh.close()
        finally:
            release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await client.close()
            await engine.close()

    run_scenario(scenario())


@pytest.mark.parametrize("revoke_between_stops", [False, True])
def test_shutdown_stops_every_engine_it_opened_then_exits(
    tmp_path: Path, revoke_between_stops: bool
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    async def scenario() -> None:
        first, second = (tmp_path / name for name in ("first", "second"))
        engines = {first.resolve(): TestServer(make_engine("first"))}
        engines[second.resolve()] = TestServer(make_engine("second"))
        for engine in engines.values():
            await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engines[target.root].make_url("")).rstrip("/")

        stops: list[OpenTarget] = []
        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        key_id, token = policy.create_key("shutdown")

        def stop(target: OpenTarget) -> None:
            stops.append(target)
            if revoke_between_stops:
                policy.revoke_key(key_id)
            if target.root == second.resolve():
                raise RuntimeError("engine second did not stop")

        exits: list[str] = []
        home = Home(
            installations=lambda: frozenset(engines), start=start, stop=stop, watch_interval=0.02
        )
        client = TestClient(
            TestServer(
                create_home_app(
                    home, frontend=None, exit=lambda: exits.append("exit"), machine_access=policy
                )
            )
        )
        await client.start_server()
        try:
            for root in (first, second, first):
                await client.post("/supervisor/engine", json={"root": str(root)})
                await wait_for(client, lambda s: s["state"] == "ready")
            assert exits == []
            async with client.ws_connect("/api/events") as ws:
                assert (await ws.receive()).data == "hello from first"
                response = await client.post(
                    "/supervisor/shutdown", headers={"Authorization": f"Bearer {token}"}
                )
                assert (await ws.receive()).type in {WSMsgType.CLOSE, WSMsgType.CLOSED}
            if revoke_between_stops:
                assert response.status == 403, await response.text()
                assert [target.root for target in stops] == [first.resolve()]
                assert exits == []
                return
            assert response.status == 200
            assert await response.json() == {
                "status": "partial",
                "stopped": [{"root": str(first.resolve()), "engine": "main"}],
                "failed": [
                    {
                        "root": str(second.resolve()),
                        "engine": "main",
                        "message": "engine second did not stop",
                    }
                ],
            }
            # Each opened engine is stopped once, however often it was opened.
            assert [target.root for target in stops] == [first.resolve(), second.resolve()]
            await asyncio.sleep(0)
            assert exits == ["exit"]
            assert (await client.get("/api/nodes")).status == 503
        finally:
            await client.close()
            for engine in engines.values():
                await engine.close()

    run_scenario(scenario())


def test_shutdown_leaves_a_replacement_supervisor_running(tmp_path: Path) -> None:
    from dinkster_supervisor.environment_runtime import (
        control_engine,
        engine_status,
        start_engine,
        stop_engine,
    )
    from test_environment_runtime import free_port, make_generation

    roots = [tmp_path / name for name in ("first", "second")]
    for root in roots:
        make_generation(root)

    async def scenario() -> None:
        home = Home(control=control_engine)
        home.opened = [OpenTarget(root, "main") for root in roots]
        home.target = home.opened[0]

        async def replace_second() -> None:
            await asyncio.to_thread(stop_engine, roots[1], "main")
            await asyncio.to_thread(start_engine, roots[1], 1, "main", free_port())

        home.on_change(replace_second)
        try:
            stopped, failed = await home.shutdown()
            assert stopped == [home.opened[0]]
            assert set(failed) == {home.opened[1]}
            assert "identity changed" in failed[home.opened[1]]
            assert (await asyncio.to_thread(engine_status, roots[0]))[0]["state"] == "stopped"
            assert (await asyncio.to_thread(engine_status, roots[1]))[0]["state"] == "ready"
        finally:
            await home.close()

    try:
        for root in roots:
            start_engine(root, 1, "main", free_port())
        run_scenario(scenario())
    finally:
        for root in roots:
            stop_engine(root, "main")


def helper_holds(lock: Path) -> bool:
    """Whether a running library helper holds native lifetime ownership."""
    from filelock import FileLock, Timeout

    probe = FileLock(lock, preserve_lock_file=True)
    try:
        probe.acquire(timeout=0)
    except Timeout:
        return True
    probe.release()
    return False


def observation(
    project: str, digest: str, created: float, origin: str = "produced"
) -> dict[str, object]:
    """A library asset observation of one image in a project."""
    return {
        "id": digest[-32:],
        "project": project,
        "originalName": f"{project}-{created:g}.png",
        "kind": "image/output",
        "origin": {"kind": "produced", "job": "j", "node": "n"}
        if origin == "produced"
        else {"kind": origin},
        "created": created,
        "asset": {
            "digest": digest,
            "name": f"{project}-{created:g}.png",
            "size": 3,
            "mediaType": "image/png",
        },
    }


def test_a_deleted_project_and_its_contents_stay_unavailable_without_an_engine(
    tmp_path: Path,
) -> None:
    from dinkster_library import LibraryClient

    library = tmp_path / "library"
    workflow = "application/x-dinkster-workflow+json"

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset())
        client = TestClient(TestServer(create_home_app(home, frontend=None, library=library)))
        await client.start_server()
        try:
            assert (await client.post("/api/projects", json={"id": "film"})).status == 200
            with LibraryClient(library) as helper:
                saved = cast(
                    "dict[str, object]",
                    helper.call(
                        "records.create",
                        scope="local",
                        project="film",
                        record={
                            "name": "Grain",
                            "digest": "blake3:" + "4" * 64,
                            "mediaType": workflow,
                        },
                    )["record"],
                )
                helper.call(
                    "assets.record",
                    scope="local",
                    observation=observation("film", "blake3:" + "5" * 64, 10.0),
                )
            query = {"scope": "local", "project": "film", "mediaType": workflow}

            async def contents() -> tuple[int, object, int, object]:
                records = await client.get("/api/library", params=query)
                outputs = await client.get("/api/projects/film/outputs")
                return (
                    records.status,
                    await records.json(),
                    outputs.status,
                    await outputs.json(),
                )

            before = await contents()
            assert [
                row["id"]
                for row in cast("dict[str, list[dict[str, object]]]", before[1])["records"]
            ] == [saved["id"]]
            assert before[0] == before[2] == 200

            deleted = await client.delete("/api/projects/film", json={"revision": 1})
            assert await deleted.json() == {"deleted": True}
            gone = await contents()
            assert gone[0] == 400 and gone[2] == 404
            listed = await (await client.get("/api/projects")).json()
            assert [item["id"] for item in listed["items"]] == ["default"]
            every = await (await client.get("/api/projects?includeDeleted=true")).json()
            assert {item["id"]: item["deleted"] for item in every["items"]} == {
                "default": False,
            }
        finally:
            await client.close()

    run_scenario(scenario())


def test_projects_and_outputs_answer_from_the_library_until_an_engine_is_ready(
    tmp_path: Path,
) -> None:
    from dinkster_library import LibraryClient

    library = tmp_path / "library"
    produced = observation

    async def scenario() -> None:
        root = tmp_path / "installation"
        root.mkdir()
        selected_library = root / "dinkster-library"
        with LibraryClient(selected_library) as helper:
            helper.call("projects.register", id="selected-film", name="Selected film")
        seen: list[dict[str, str]] = []
        engine = TestServer(make_engine("main", seen))
        await engine.start_server()

        held: list[bool] = []

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            held.append(helper_holds(library / "records-lifetime.lock"))
            return str(engine.make_url("")).rstrip("/")

        home = Home(
            installations=lambda: frozenset({root.resolve()}), start=start, stop=lambda _: None
        )
        client = TestClient(TestServer(create_home_app(home, frontend=None, library=library)))
        await client.start_server()
        try:
            created = await client.post("/api/projects", json={"id": "film", "name": "Film"})
            assert created.status == 200
            film = (await created.json())["project"]
            assert film["id"] == "film" and film["name"] == "Film" and film["revision"] == 1
            await client.post("/api/projects", json={"id": "music"})

            listed = await (await client.get("/api/projects")).json()
            assert [item["id"] for item in listed["items"]] == ["default", "film", "music"]

            # Rename, with the engine's revision check and status codes.
            renamed = await client.patch(
                "/api/projects/film", json={"revision": 1, "patch": {"name": "Short film"}}
            )
            assert renamed.status == 200
            assert (await renamed.json())["project"]["name"] == "Short film"
            stale = await client.patch(
                "/api/projects/film", json={"revision": 1, "patch": {"name": "Again"}}
            )
            assert stale.status == 409
            assert (await client.get("/api/projects/absent/outputs")).status == 404
            needs = await client.get("/api/projects/film/needs")
            assert needs.status == 200 and "installed" not in await needs.json()
            deleted = await client.delete("/api/projects/music", json={"revision": 1})
            assert deleted.status == 200 and await deleted.json() == {"deleted": True}
            listed = await (await client.get("/api/projects")).json()
            assert [item["id"] for item in listed["items"]] == ["default", "film"]

            # Latest outputs of one project, newest first, and not another's.
            with LibraryClient(library) as helper:
                helper.call("projects.register", id="other")
                for project, digest, at in (
                    ("film", "blake3:" + "1" * 64, 10.0),
                    ("film", "blake3:" + "2" * 64, 30.0),
                    ("other", "blake3:" + "3" * 64, 20.0),
                ):
                    helper.call(
                        "assets.record", scope="local", observation=produced(project, digest, at)
                    )
            outputs = await (await client.get("/api/projects/film/outputs")).json()
            assert [row["asset"]["digest"] for row in outputs["assets"]] == [
                "blake3:" + "2" * 64,
                "blake3:" + "1" * 64,
            ]
            workflows = await client.get(
                "/api/library",
                params={
                    "scope": "local",
                    "project": "film",
                    "mediaType": "application/x-dinkster-workflow+json",
                },
            )
            assert workflows.status == 200 and (await workflows.json())["records"] == []

            # Once an engine is ready the same routes are the engine's.
            await client.post("/supervisor/engine", json={"root": str(root)})
            await wait_for(client, lambda s: s["state"] == "ready")
            changed = await client.post("/api/change", json={"x": 1})
            assert (await changed.json())["engine"] == "main"
            assert (await client.get("/api/projects")).status == 404
            assert held == [False]
            await home.stop_open()
            selected = await (await client.get("/api/projects/selected-film")).json()
            assert selected["project"]["name"] == "Selected film"
            assert await (await client.get("/api/projects/film")).json() == {"project": None}
        finally:
            await client.close()
            await engine.close()

    run_scenario(scenario())


def test_the_engine_and_the_process_answer_a_projects_outputs_alike(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    library = tmp_path / "library"
    library.mkdir()
    with LibraryClient(library) as helper:
        helper.call("projects.register", id="film")
        helper.call("projects.register", id="other")
        for project, digest, at, origin in (
            ("film", "blake3:" + "1" * 64, 10.0, "produced"),
            ("film", "blake3:" + "2" * 64, 40.0, "upload"),
            ("film", "blake3:" + "3" * 64, 30.0, "produced"),
            ("film", "blake3:" + "4" * 64, 20.0, "produced"),
            ("other", "blake3:" + "5" * 64, 50.0, "produced"),
        ):
            helper.call(
                "assets.record", scope="local", observation=observation(project, digest, at, origin)
            )

    async def scenario() -> None:
        engine_app = create_app(make_execution_engine, SCHEMAS)
        add_project_routes(engine_app, library, engine_version="0.0.17")
        home = Home(installations=frozenset)
        home_app = create_home_app(home, frontend=None, library=library)
        async with (
            TestClient(TestServer(engine_app)) as engine,
            TestClient(TestServer(home_app)) as process,
        ):
            answers = []
            for client in (engine, process):
                answer = {}
                for path in (
                    "/api/projects/film/outputs",
                    "/api/projects/film/outputs?limit=1",
                    "/api/projects/film/outputs?limit=x",
                    "/api/projects/absent/outputs",
                ):
                    response = await client.get(path)
                    answer[path] = (response.status, await response.json())
                answers.append(answer)
            engine_answer, process_answer = answers
            assert process_answer == engine_answer
            status, outputs = engine_answer["/api/projects/film/outputs"]
            assert status == 200
            # What the project's runs produced, newest first: not the upload, not another project's.
            assert [row["asset"]["digest"] for row in outputs["assets"]] == [
                "blake3:" + "3" * 64,
                "blake3:" + "4" * 64,
                "blake3:" + "1" * 64,
            ]
            status, first = engine_answer["/api/projects/film/outputs?limit=1"]
            assert [row["asset"]["digest"] for row in first["assets"]] == ["blake3:" + "3" * 64]
            assert engine_answer["/api/projects/film/outputs?limit=x"][0] == 400
            assert engine_answer["/api/projects/absent/outputs"][0] == 404

    run_scenario(scenario())


@pytest.mark.parametrize("previous", [False, True])
@pytest.mark.parametrize("action", ["engine/stop", "shutdown"])
def test_stopping_home_cannot_leave_an_owned_start_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: bool, action: str
) -> None:
    from dinkster_supervisor.environment_collection import generation_maintenance_directory
    from dinkster_supervisor.environment_runtime import engine_status, start_engine, stop_engine
    from dinkster_supervisor.environment_state import writer_lock
    from test_environment_runtime import free_port, make_generation

    root = tmp_path / "installation"
    make_generation(root, fake_serve=False)
    (root / "builds/1/dinkster.lock").write_text('{"format":"dinkster.lock/1","packs":[]}\n')
    (root / "environment.json").write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "channel": "nightly",
                "variant": "linux-cpu",
                "port": free_port(),
                "mirrors": [],
                "libraryRoot": str(root / "library"),
            }
        )
    )
    home_folder = tmp_path / "home"
    home_folder.mkdir()
    (home_folder / "model-settings.json").write_text('{"version":1,"locations":[]}')
    monkeypatch.setenv("DINKSTER_HOME", str(home_folder))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    async def scenario() -> None:
        spawned = asyncio.Event()
        children: list[asyncio.subprocess.Process] = []
        spawn = asyncio.create_subprocess_exec

        async def observe_spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            child = await spawn(*args, **kwargs)
            if "dinkster_supervisor.environment" in args:
                children.append(child)
                spawned.set()
            return child

        monkeypatch.setattr(asyncio, "create_subprocess_exec", observe_spawn)
        if previous:
            await asyncio.to_thread(start_engine, root, 1, "main", free_port())
            await asyncio.to_thread(stop_engine, root, "main")
        home = Home(installations=lambda: frozenset({root}), watch_interval=0.05)
        try:
            async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
                # The real CLI cannot write a new runtime record until maintenance ends.
                with writer_lock(generation_maintenance_directory(root), operation="maintenance"):
                    response = await client.post("/supervisor/engine", json={"root": str(root)})
                    assert response.status == 200, await response.text()
                    await asyncio.wait_for(spawned.wait(), timeout=30)
                    before = await asyncio.to_thread(engine_status, root)
                    assert [row["state"] for row in before] == (["stopped"] if previous else [])
                    response = await client.post(f"/supervisor/{action}")
                    assert response.status == 200, await response.text()
                    answer = await response.json()
                    assert answer["state" if action == "engine/stop" else "status"] == "stopped"
                await asyncio.wait_for(children[0].wait(), timeout=120)
                after = await asyncio.to_thread(engine_status, root)
                assert [row["state"] for row in after] == (["stopped"] if previous else [])

                # A deliberate stop must not prevent a later start of the same installation.
                spawned.clear()
                response = await client.post("/supervisor/engine/restart")
                assert response.status == 200, await response.text()
                # CLI completion, not startup speed, establishes when Home can be ready.
                await spawned.wait()
                await children[-1].wait()
                await wait_for(client, lambda status: status["state"] == "ready")
                assert (await client.post("/supervisor/shutdown")).status == 200
                assert [row["state"] for row in await asyncio.to_thread(engine_status, root)] == [
                    "stopped"
                ]
        finally:
            for child in children:
                if child.returncode is None:
                    child.terminate()
                    await child.wait()
            await asyncio.to_thread(stop_engine, root, "main")

    run_scenario(scenario())


def test_installation_rename_updates_home_labels_and_refuses_invalid_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    root, other = tmp_path / "installation", tmp_path / "other"
    root.mkdir()
    other.mkdir()

    async def scenario() -> None:
        engine = TestServer(make_engine("main"))
        await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine.make_url("")).rstrip("/")

        home = Home(
            installations=lambda: frozenset((root, other)), start=start, stop=lambda _: None
        )
        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        body_started, release_body = asyncio.Event(), asyncio.Event()

        @web.middleware
        async def observe_body(request: web.Request, handler: Any) -> web.StreamResponse:
            if request.headers.get("X-Test-Pause") == "1":
                asyncio.get_running_loop().call_soon(body_started.set)
            return await handler(request)

        async def delayed_body() -> AsyncIterator[bytes]:
            body = json.dumps({"root": str(root), "name": "Revoked rename"}).encode()
            yield body[:1]
            await release_body.wait()
            yield body[1:]

        app = create_home_app(home, frontend=None, machine_access=policy)
        app.middlewares.append(observe_body)
        async with engine, TestClient(TestServer(app)) as client:
            rows = (await (await client.get("/supervisor/installations")).json())["installations"]
            locators = {row["root"]: row["locator"] for row in rows}
            assert len(set(locators.values())) == 2
            assert all(
                len(value) == 32 and set(value) <= set("0123456789abcdef")
                for value in locators.values()
            )
            assert (
                await client.post("/supervisor/engine", json={"locator": locators[str(root)]})
            ).status == 200
            await wait_for(client, lambda status: status["state"] == "ready")
            for target in (root, other):
                response = await client.put(
                    "/supervisor/installations/name",
                    json={"locator": locators[str(target)], "name": "  Short film  "},
                )
                assert response.status == 200, await response.text()
                assert (await response.json())["name"] == "Short film"
            for name in ("", "  ", "bad\nname", "bad\x7fname", None, 5):
                refused = await client.put(
                    "/supervisor/installations/name", json={"root": str(root), "name": name}
                )
                assert refused.status == 400, await refused.text()
                assert (await refused.json())["error"] == "invalid-name"
            unknown = await client.put(
                "/supervisor/installations/name",
                json={"root": str(tmp_path / "unknown"), "name": "No"},
            )
            assert unknown.status == 404
            rows = (await (await client.get("/supervisor/installations")).json())["installations"]
            assert {row["root"]: row["name"] for row in rows} == {
                str(root): "Short film",
                str(other): "Short film",
            }
            for fields, expected in (
                ({"locator": "f" * 32}, 404),
                ({"locator": str(root)}, 400),
                ({"root": str(root), "locator": locators[str(other)]}, 400),
            ):
                response = await client.put(
                    "/supervisor/installations/name", json={**fields, "name": "Wrong target"}
                )
                assert response.status == expected, await response.text()
            response = await client.get(
                "/supervisor/installations/sandbox", params={"locator": locators[str(other)]}
            )
            assert response.status == 200, await response.text()
            assert (await response.json())["root"] == str(other)
            status = await (await client.get("/supervisor/status")).json()
            assert status["open"]["name"] == "Short film"
            assert status["open"]["locator"] == locators[str(root)]
            assert status["state"] == "ready"
            key_id, token = policy.create_key("rename-request")
            pending = asyncio.ensure_future(
                client.put(
                    "/supervisor/installations/name",
                    data=delayed_body(),
                    headers={"Authorization": f"Bearer {token}", "X-Test-Pause": "1"},
                )
            )
            try:
                await asyncio.wait_for(body_started.wait(), timeout=5)
                policy.revoke_key(key_id)
                release_body.set()
                refused = await asyncio.wait_for(pending, timeout=5)
                assert refused.status == 403, await refused.text()
                status = await (await client.get("/supervisor/status")).json()
                assert status["open"]["name"] == "Short film"
            finally:
                release_body.set()
                await asyncio.gather(pending, return_exceptions=True)
            _, replacement = policy.create_key("rename-request")
            allowed = await client.put(
                "/supervisor/installations/name",
                json={"root": str(root), "name": "Final film"},
                headers={"Authorization": f"Bearer {replacement}"},
            )
            assert allowed.status == 200, await allowed.text()
            status = await (await client.get("/supervisor/status")).json()
            assert status["open"]["name"] == "Final film"
            assert (await client.post("/supervisor/engine/stop")).status == 200
        fresh = Home(installations=lambda: frozenset((root, other)))
        async with TestClient(TestServer(create_home_app(fresh, frontend=None))) as client:
            rows = (await (await client.get("/supervisor/installations")).json())["installations"]
            assert {row["root"]: row["locator"] for row in rows} == locators
            response = await client.put(
                "/supervisor/installations/name",
                json={"locator": locators[str(other)], "name": "After Home restart"},
            )
            assert response.status == 200, await response.text()
            assert (await response.json())["root"] == str(other)
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from dinkster_security.auth import Principal, install_auth
        from dinkster_security.forwarding import CALLER_HEADER, sign_caller

        signer = Ed25519PrivateKey.generate()
        protected = create_home_app(Home(installations=lambda: frozenset({other})), frontend=None)
        install_auth(protected, forwarded_by=signer.public_key().public_bytes_raw())
        async with TestClient(TestServer(protected)) as remote:
            target = "/supervisor/installations/name"
            for details in (False, True, False):
                response = await remote.put(
                    target,
                    json={"locator": locators[str(other)], "name": "Shared film"},
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            Principal(
                                "person",
                                {},
                                machine_permissions=frozenset(
                                    {"manage-software", "see-machine-details"}
                                    if details
                                    else {"manage-software"}
                                ),
                            ),
                            method="PUT",
                            target=target,
                            local_to_machine=False,
                            machine_access_enabled=True,
                        )
                    },
                )
                assert response.status == 200, await response.text()
                renamed = await response.json()
                assert renamed["name"] == "Shared film"
                if details:
                    assert renamed["root"] == str(other)
                else:
                    assert str(tmp_path) not in json.dumps(renamed)
                    assert "root" not in renamed
                    assert renamed["locator"] == locators[str(other)]
                    assert renamed["folderName"] == "other"

    run_scenario(scenario())


@pytest.mark.parametrize("rolled_back", [False, True])
def test_retained_release_is_not_an_installation_after_update_or_existing_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rolled_back: bool
) -> None:
    from test_environment_cli import _run

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    store = tmp_path / "store"
    store.mkdir()
    old, new, independent = (tmp_path / name for name in ("older", "newer", "independent"))
    for root in (old, new, independent):
        root.mkdir()
        (root / "environment.json").write_text('{"format": "dinkster.project/1"}')
        (root / "store").write_text(str(store))
    projects = {"format": "dinkster.store/1", "projects": [str(old), str(new), str(independent)]}
    (store / "projects.json").write_text(json.dumps(projects))
    user_data = tmp_path / "user-data"
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(user_data))
    registry = user_data / "dinkster/stores.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"format": "dinkster.stores/1", "volumes": {"1": str(store)}}))
    pointer = tmp_path / "current"
    active = old if rolled_back else new
    symlink_or_skip(pointer, active, target_is_directory=True)
    # The supported release-owner operation migrates unmarked stores using the
    # current pointer, even when rollback selected the older build.
    code, registered = _run(
        active,
        "installation",
        "--current",
        str(pointer),
        "--name",
        "Feature branch",
        "--retain",
        str(old),
        "--retain",
        str(new),
        "--yes",
    )
    assert code == 0, registered

    async def scenario() -> None:
        engine = TestServer(make_engine("main"))
        await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine.make_url("")).rstrip("/")

        home = Home(start=start, stop=lambda _: None)
        locators: dict[str, str] = {}
        async with (
            engine,
            TestClient(TestServer(create_home_app(home, frontend=None))) as client,
        ):

            async def listed() -> dict[str, str | None]:
                response = await client.get("/supervisor/installations")
                assert response.status == 200, await response.text()
                rows = (await response.json())["installations"]
                assert next(row for row in rows if row["root"] != str(independent))[
                    "installationId"
                ] == str(pointer)
                for row in rows:
                    identity = row.get("installationId", row["root"])
                    assert locators.setdefault(identity, row["locator"]) == row["locator"]
                return {row["root"]: row.get("name") for row in rows}

            assert await listed() == {str(active): "Feature branch", str(independent): None}
            assert (
                await client.post("/supervisor/engine", json={"root": str(active)})
            ).status == 200
            await wait_for(client, lambda status: status["state"] == "ready")
            assert (await client.post("/supervisor/engine/stop")).status == 200
            denied = await client.post(
                "/supervisor/engine", json={"root": str(new if rolled_back else old)}
            )
            assert denied.status == 404
            replacement = tmp_path / "current.new"
            symlink_or_skip(replacement, new if rolled_back else old, target_is_directory=True)
            replacement.replace(pointer)
            changed = new if rolled_back else old
            code, registered = await asyncio.to_thread(
                _run,
                changed,
                "installation",
                "--current",
                str(pointer),
                "--retain",
                str(active),
                "--yes",
            )
            assert code == 0, registered
            assert await listed() == {str(changed): "Feature branch", str(independent): None}
            response = await client.get(
                "/supervisor/installations/sandbox", params={"locator": locators[str(pointer)]}
            )
            assert response.status == 200, await response.text()
            assert (await response.json())["root"] == str(changed)
            status = await (await client.get("/supervisor/status")).json()
            assert status["open"] == {
                "root": str(active),
                "engine": "main",
                "locator": locators[str(pointer)],
                "installationId": str(pointer),
                "name": "Feature branch",
            }
            replacement = tmp_path / "current.previous"
            symlink_or_skip(replacement, active, target_is_directory=True)
            replacement.replace(pointer)
            assert await listed() == {str(active): "Feature branch", str(independent): None}
            assert json.loads((store / "projects.json").read_text()) == projects
            assert (old / "environment.json").is_file() and (new / "environment.json").is_file()

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("assigned", "private_entry"), [(False, False), (True, False), (True, True)]
)
def test_open_starts_a_managed_snapshot_registered_in_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assigned: bool, private_entry: bool
) -> None:
    import base64

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import ENTRY_PUBLIC_KEY_ENV
    from dinkster_supervisor import home as home_module
    from dinkster_supervisor.environment_runtime import (
        control_engine,
        engine_status,
        start_engine,
        stop_engine,
    )
    from dinkster_supervisor.environment_state import EnvironmentError
    from test_environment_runtime import free_port, make_generation

    entry = Ed25519PrivateKey.generate() if private_entry else None
    if entry is not None:
        monkeypatch.setenv(
            ENTRY_PUBLIC_KEY_ENV, base64.b64encode(entry.public_key().public_bytes_raw()).decode()
        )
    root = tmp_path / "installation"
    make_generation(root)
    (root / "current").write_text("1\n")
    (root / "environment.json").write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "channel": "nightly",
                "variant": "linux-cpu",
                "port": free_port(),
                "mirrors": [str(root / "mirror")],
            }
        )
    )
    store = tmp_path / "store"
    store.mkdir()
    (store / "projects.json").write_text(
        json.dumps({"format": "dinkster.store/1", "projects": [str(root)]})
    )
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    (tmp_path / "user-data/dinkster").mkdir(parents=True)
    (tmp_path / "user-data/dinkster/stores.json").write_text(
        json.dumps({"format": "dinkster.stores/1", "volumes": {"1": str(store)}})
    )

    async def scenario() -> None:
        exits: list[None] = []
        release_start = asyncio.Event()
        launcher_finished = asyncio.Event()
        observed_health = asyncio.Event()
        progress_from_health = home_module.progress_from_health

        def progress(health: object) -> dict[str, object] | None:
            if launcher_finished.is_set():
                observed_health.set()
            return progress_from_health(health)

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            url = await home_module.start_managed_engine(target, found)
            launcher_finished.set()
            await release_start.wait()
            return url

        monkeypatch.setattr(home_module, "progress_from_health", progress)
        app = create_home_app(
            Home(start=start, control=control_engine, watch_interval=0.05),
            frontend=None,
            exit=lambda: exits.append(None),
            forward_to=entry,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            if assigned:
                await asyncio.to_thread(start_engine, root, 1, "main", free_port(), ("GPU-aB12",))
            opened = await client.post("/supervisor/engine", json={"root": str(root)})
            assert opened.status == 200, await opened.text()
            # Hold launcher completion across a real supervisor health observation.
            await observed_health.wait()
            status: dict = await (await client.get("/supervisor/status")).json()
            assert status["state"] == "starting", status
            release_start.set()
            for _ in range(600):
                status = await (await client.get("/supervisor/status")).json()
                if status["state"] != "starting":
                    break
                await asyncio.sleep(0.05)
            assert status["state"] == "ready", status
            generation = await (await client.get("/api/generation")).json()
            assert generation == {"generation": str(root / "builds/1")}
            rows = await asyncio.to_thread(engine_status, root)
            assert rows[0]["gpus"] == (["GPU-aB12"] if assigned else [])

            before_restart = await asyncio.to_thread(control_engine, root, "main", "status")
            security = await asyncio.to_thread(
                control_engine, root, "main", "security", cast(str, before_restart["instance"])
            )
            assert security["forwardedBy"] == (
                base64.b64encode(entry.public_key().public_bytes_raw()).decode() if entry else None
            )
            from dinkster_security.machine_access import MachineAccessPolicy

            policy = MachineAccessPolicy(path=Path(cast(str, security["machineAccessPath"])))
            key_id, secret = policy.create_key("home-adoption")
            headers = {"Authorization": f"Bearer {secret}"}
            if private_entry:
                response = await client.get("/supervisor/status", headers=headers)
                assert response.status == 200
                response = await client.get("/api/principals", headers=headers)
                assert response.status == 200
                person = next(row for row in await response.json() if row["self"])
                assert person["principalId"] == "home-adoption"
                response = await client.put(
                    "/api/principals/home-adoption/permissions",
                    json={"execute": False},
                    headers=headers,
                )
                assert response.status == 200
                response = await client.get("/api/principals", headers=headers)
                person = next(row for row in await response.json() if row["self"])
                assert person["categories"]["execute"] is False
                policy.revoke_key(key_id)
                response = await client.get("/supervisor/status", headers=headers)
                assert response.status == 401
            else:
                async with aiohttp.ClientSession() as direct:
                    endpoint = str(rows[0]["url"]) + "/supervisor/status"
                    async with direct.get(endpoint, headers=headers) as response:
                        assert response.status == 200
                        assert (await response.json())["instance"] == before_restart["instance"]
                    policy.revoke_key(key_id)
                    async with direct.get(endpoint, headers=headers) as response:
                        assert response.status == 401
            with pytest.raises(EnvironmentError, match="requires a verified"):
                await asyncio.to_thread(control_engine, root, "main", "security")
            from dinkster_security.forwarding import CALLER_HEADER, sign_caller
            from dinkster_security.principals import Principal

            home_key = entry or Ed25519PrivateKey.generate()
            public_key = base64.b64encode(home_key.public_key().public_bytes_raw()).decode()
            binding: dict[str, object] = {}
            for _ in range(2):
                binding = await asyncio.to_thread(
                    control_engine,
                    root,
                    "main",
                    "bind-entry",
                    cast(str, before_restart["instance"]),
                    entry_public_key=public_key,
                )
                assert binding["trustedEntry"] == public_key
            if not assigned or private_entry:
                arguments: dict[str, object] = {
                    "method": "GET",
                    "path": "/api/settings",
                    "requestId": "home-native-admission",
                    "authorization": None,
                    "cookie": None,
                    "ticket": None,
                    "localToMachine": False,
                    "originAllowed": True,
                    "agent": False,
                    "websocket": False,
                }
                callers: list[dict[str, object]] = []
                for local in (False, True):
                    caller = await asyncio.to_thread(
                        control_engine,
                        root,
                        "main",
                        "resolve-caller",
                        cast(str, before_restart["instance"]),
                        entry_public_key=public_key,
                        generation=cast(int, binding["generation"]),
                        authority_host=cast(str, binding["authorityHost"]),
                        arguments=arguments | {"localToMachine": local},
                    )
                    callers.append(caller)
                    permissions = cast(dict, caller["principal"])["machine_permissions"]
                    assert ("manage-storage" in permissions) is local
                for caller in callers:
                    await asyncio.to_thread(
                        control_engine,
                        root,
                        "main",
                        "release-caller",
                        cast(str, before_restart["instance"]),
                        entry_public_key=public_key,
                        generation=cast(int, binding["generation"]),
                        authority_host=cast(str, binding["authorityHost"]),
                        arguments={"handle": caller["handle"]},
                    )
            foreign_key = Ed25519PrivateKey.generate()
            for rejected in (
                "invalid",
                base64.b64encode(foreign_key.public_key().public_bytes_raw()).decode(),
            ):
                with pytest.raises(EnvironmentError):
                    await asyncio.to_thread(
                        control_engine,
                        root,
                        "main",
                        "bind-entry",
                        cast(str, before_restart["instance"]),
                        entry_public_key=rejected,
                    )
            async with aiohttp.ClientSession() as direct:
                endpoint = str(rows[0]["url"]) + "/supervisor/status"
                for signer, permissions, expected in (
                    (home_key, frozenset(), 403),
                    (home_key, frozenset({"see-machine-details"}), 200),
                    (foreign_key, frozenset({"see-machine-details"}), 403),
                ):
                    assertion = sign_caller(
                        signer,
                        Principal("home-caller", {}, machine_permissions=permissions),
                        method="GET",
                        target="/supervisor/status",
                        local_to_machine=False,
                        machine_access_enabled=True,
                    )
                    async with direct.get(endpoint, headers={CALLER_HEADER: assertion}) as response:
                        assert response.status == expected
                async with direct.get(endpoint) as response:
                    assert response.status == (403 if private_entry else 200)
            assert (await client.post("/supervisor/engine/restart")).status == 200
            await wait_for(client, lambda s: s["state"] == "ready")
            after_restart = await asyncio.to_thread(control_engine, root, "main", "status")
            assert after_restart["supervisor"] == before_restart["supervisor"]
            assert (
                cast(dict, after_restart["engine"])["instance"]
                != cast(dict, before_restart["engine"])["instance"]
            )
            assert await (await client.get("/api/generation")).json() == generation
            if private_entry:
                async with aiohttp.ClientSession() as direct:
                    assert (
                        await direct.get(str(rows[0]["url"]) + "/supervisor/status")
                    ).status == 403
            else:
                assert (await client.post("/supervisor/engine/stop")).status == 200
                assert (await asyncio.to_thread(engine_status, root))[0]["state"] == "stopped"
                assert (await client.post("/supervisor/engine/restart")).status == 200
                await wait_for(client, lambda s: s["state"] == "ready")

            # A deliberate stop of the open engine reads as stopped, not as a failure.
            await asyncio.to_thread(stop_engine, root, "main")
            status = await wait_for(client, lambda s: s["state"] == "stopped")
            assert "detail" not in status, status
            assert status["open"]["root"] == str(root.resolve())
            assert status["open"]["engine"] == "main"

            await home_module.start_managed_engine(OpenTarget(root, "main"), lambda _: None)
            replacement = await asyncio.to_thread(control_engine, root, "main", "status")
            assert replacement["instance"] != after_restart["instance"]
            for operation in ("restart", "stop", "security", "bind-entry"):
                with pytest.raises(EnvironmentError, match="identity changed"):
                    await asyncio.to_thread(
                        control_engine,
                        root,
                        "main",
                        operation,
                        cast(str, after_restart["instance"]),
                        entry_public_key=public_key if operation == "bind-entry" else None,
                    )
            unchanged = await asyncio.to_thread(control_engine, root, "main", "status")
            assert (
                cast(dict, unchanged["engine"])["instance"]
                == cast(dict, replacement["engine"])["instance"]
            )

            # Shutdown stops what this process opened, even an engine it restarted.
            assert (await client.post("/supervisor/engine/restart")).status == 200
            await wait_for(client, lambda s: s["state"] == "ready")
            answer = await (await client.post("/supervisor/shutdown")).json()
            assert answer == {
                "status": "stopped",
                "stopped": [{"root": str(root.resolve()), "engine": "main"}],
                "failed": [],
            }
            await asyncio.sleep(0)
            assert exits == [None]
            rows = await asyncio.to_thread(engine_status, root)
            assert [row["state"] for row in rows if row["name"] == "main"] == ["stopped"]
        finally:
            await client.close()

    try:
        run_scenario(scenario())
    finally:
        stop_engine(root, "main")


def test_execution_binding_tracks_managed_target_and_host_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from dinkster_library import LibraryClient
    from dinkster_supervisor import environment_runtime
    from dinkster_supervisor import home as home_module
    from dinkster_supervisor.environment_runtime import start_engine, stop_engine
    from test_environment_runtime import free_port, make_generation

    settings = tmp_path / "settings"
    settings.mkdir()
    (settings / "model-settings.json").write_text('{"version":1,"locations":[]}')
    monkeypatch.setenv("DINKSTER_HOME", str(settings))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        make_generation(root, fake_serve=False)
        (root / "builds/1/dinkster.lock").write_text('{"format":"dinkster.lock/1","packs":[]}\n')
        (root / "environment.json").write_text(
            json.dumps(
                {
                    "format": "dinkster.project/1",
                    "channel": "nightly",
                    "variant": "linux-cpu",
                    "mirrors": [],
                    "port": free_port(),
                    "libraryRoot": str(root / "library"),
                }
            )
        )
        with LibraryClient(root / "library") as helper:
            helper.call("projects.register", id="film", name=root.name)

    async def scenario() -> None:
        started = asyncio.Event()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            completed = started
            try:
                return await home_module.start_managed_engine(target, found)
            finally:
                completed.set()

        home = Home(installations=lambda: frozenset(roots), start=start, watch_interval=0.05)
        async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:

            async def restarted_binding(previous: dict, child: dict) -> dict:
                # Restart acknowledges spawning, not health. The scenario deadline
                # bounds startup; binding assertions apply to its completed result.
                while True:
                    async with aiohttp.ClientSession() as session:
                        supervisor = await (
                            await session.get(
                                previous["execution"]["engine"]["url"] + "/supervisor/status"
                            )
                        ).json()
                    assert supervisor["engine"] == child, "another engine-child restart"
                    assert supervisor["instance"] == previous["execution"]["engine"]["instance"]
                    status = await (await client.get("/supervisor/status?project=film")).json()
                    assert status["state"] in {"starting", "ready"}, status
                    if status["execution"] and status["execution"]["filesystem"]:
                        assert status["homeId"] == previous["homeId"]
                        assert status["open"] == previous["open"]
                        for field in ("project", "host", "installation", "engine"):
                            assert status["execution"][field] == previous["execution"][field]
                        return status
                    await asyncio.sleep(0.02)

            async def opened(root: Path, engine: str = "main") -> dict:
                nonlocal started
                started = asyncio.Event()
                response = await client.post(
                    "/supervisor/engine", json={"root": str(root), "engine": engine}
                )
                assert response.status == 200
                await started.wait()
                status = await wait_for(client, lambda s: s["state"] != "starting")
                assert status["state"] == "ready", status
                return await (await client.get("/supervisor/status?project=film")).json()

            first = await opened(roots[0])
            execution = first["execution"]
            assert execution["project"] == {"id": "film", "revision": 1}
            assert execution["installation"] == {
                "id": (roots[0] / "environment-id").read_text().strip(),
                "root": str(roots[0]),
            }
            assert execution["engine"]["name"] == "main"
            assert execution["engine"]["generation"] == 1
            assert execution["host"] == {"kind": "native", "distribution": None}
            assert (await (await client.get("/supervisor/status?project=film")).json())[
                "execution"
            ] == execution
            for query in (
                "",
                "?project=missing",
                "?project=..%2Ffilm",
                "?project=film&project=film",
            ):
                assert (await (await client.get("/supervisor/status" + query)).json())[
                    "execution"
                ] is None

            second = await opened(roots[1])
            assert second["execution"]["installation"] != execution["installation"]
            again = await opened(roots[0])
            assert again["execution"]["engine"] == execution["engine"]
            assert again["execution"]["filesystem"] != execution["filesystem"]
            assert (await client.post("/supervisor/engine/stop")).status == 200
            await asyncio.to_thread(start_engine, roots[0], 1, "alternate", free_port())
            other_engine = await opened(roots[0], "alternate")
            assert other_engine["execution"]["engine"]["name"] == "alternate"
            assert other_engine["execution"]["filesystem"] != again["execution"]["filesystem"]

            async with aiohttp.ClientSession() as session:
                response = await session.post(
                    other_engine["execution"]["engine"]["url"] + "/supervisor/engine/restart"
                )
                assert response.status == 200
                child = (await response.json())["engine"]
            external_restart = await restarted_binding(other_engine, child)
            assert external_restart["execution"]["engine"] == other_engine["execution"]["engine"]
            assert (
                external_restart["execution"]["filesystem"]
                != other_engine["execution"]["filesystem"]
            )
            assert (await client.post("/supervisor/engine/restart")).status == 200
            async with aiohttp.ClientSession() as session:
                child = (
                    await (
                        await session.get(
                            external_restart["execution"]["engine"]["url"] + "/supervisor/status"
                        )
                    ).json()
                )["engine"]
            restarted = await restarted_binding(external_restart, child)
            assert (
                restarted["execution"]["filesystem"] != external_restart["execution"]["filesystem"]
            )
            with LibraryClient(roots[0] / "library") as helper:
                helper.call("projects.patch", id="film", revision=1, patch={"name": "Revised film"})
            revised = await (await client.get("/supervisor/status?project=film")).json()
            assert revised["execution"]["project"] == {"id": "film", "revision": 2}
            assert revised["execution"]["filesystem"] != restarted["execution"]["filesystem"]
            with LibraryClient(roots[0] / "library") as helper:
                helper.call(
                    "projects.patch", id="film", revision=2, patch={"environment": {"id": "b" * 32}}
                )
            assert (await (await client.get("/supervisor/status?project=film")).json())[
                "execution"
            ] is None
            with LibraryClient(roots[0] / "library") as helper:
                helper.call("projects.patch", id="film", revision=3, patch={"environment": None})
            settings_path = roots[0] / "environment.json"
            saved = settings_path.read_text()
            settings_path.write_text(
                json.dumps({**json.loads(saved), "libraryRoot": str(roots[1] / "library")})
            )
            assert (await (await client.get("/supervisor/status?project=film")).json())[
                "execution"
            ]["filesystem"] is None
            settings_path.write_text(saved)

            original_provenance = environment_runtime.engine_provenance
            entered, release = threading.Event(), threading.Event()

            def delayed(root: Path, engine: str) -> dict[str, object] | None:
                result = original_provenance(root, engine)
                entered.set()
                assert release.wait(10), "status provenance was never released"
                return result

            with monkeypatch.context() as patch:
                patch.setattr(environment_runtime, "engine_provenance", delayed)
                pending = asyncio.create_task(client.get("/supervisor/status?project=film"))
                try:
                    assert await asyncio.to_thread(entered.wait, 10)
                    assert (
                        await client.post("/supervisor/engine", json={"root": str(roots[1])})
                    ).status == 200
                finally:
                    release.set()
                assert (await (await pending).json())["execution"] is None
            current = await opened(roots[0], "alternate")
            replacement = Home(installations=lambda: frozenset(roots), watch_interval=0.05)
            async with TestClient(
                TestServer(create_home_app(replacement, frontend=None))
            ) as other_home:
                assert (
                    await other_home.post(
                        "/supervisor/engine", json={"root": str(roots[0]), "engine": "alternate"}
                    )
                ).status == 200
                new_home = await wait_for(
                    other_home,
                    lambda s: bool(s["execution"] and s["execution"]["filesystem"]),
                    "/supervisor/status?project=film",
                )
                assert new_home["homeId"] != current["homeId"]
                assert new_home["execution"]["engine"] == current["execution"]["engine"]
                assert new_home["execution"]["filesystem"] != current["execution"]["filesystem"]

            async with aiohttp.ClientSession() as upstream:

                async def forward(request: web.Request) -> web.Response:
                    async with upstream.get(
                        current["execution"]["engine"]["url"] + request.path_qs
                    ) as response:
                        return web.json_response(await response.json(), status=response.status)

                forwarded = web.Application()
                forwarded.router.add_get("/{path:.*}", forward)
                async with TestServer(forwarded) as proxy:

                    async def foreign_start(
                        target: OpenTarget, found: Callable[[str], None]
                    ) -> str:
                        return str(proxy.make_url("")).rstrip("/")

                    foreign = Home(installations=lambda: frozenset(roots), start=foreign_start)
                    async with TestClient(
                        TestServer(create_home_app(foreign, frontend=None))
                    ) as foreign_home:
                        assert (
                            await foreign_home.post(
                                "/supervisor/engine",
                                json={"root": str(roots[0]), "engine": "alternate"},
                            )
                        ).status == 200
                        refused = await wait_for(
                            foreign_home,
                            lambda s: s["state"] == "ready",
                            "/supervisor/status?project=film",
                        )
                        assert refused["execution"]["host"]["kind"] == "unknown"
                        assert refused["execution"]["filesystem"] is None

            if home_module.sys.platform == "linux":
                monkeypatch.setattr(home_module.platform, "release", lambda: "6.6-microsoft-WSL2")
                original_read = Path.read_text
                distribution = "Dinkster-Desktop-0123456789ab"

                def read(path: Path, *args: Any, **kwargs: Any) -> str:
                    if str(path) == "/etc/dinkster-desktop-owner":
                        return distribution
                    return original_read(path, *args, **kwargs)

                monkeypatch.setattr(Path, "read_text", read)
                wsl = await (await client.get("/supervisor/status?project=film")).json()
                assert wsl["execution"]["host"] == {"kind": "wsl2", "distribution": distribution}
                distribution = "Dinkster-Desktop-abcdef012345"
                changed = await (await client.get("/supervisor/status?project=film")).json()
                assert changed["execution"]["host"]["distribution"] == distribution
                assert changed["execution"]["filesystem"] != wsl["execution"]["filesystem"]
                distribution = "unowned-distribution"
                unknown = await (await client.get("/supervisor/status?project=film")).json()
                assert unknown["execution"]["host"]["kind"] == "unknown"
                assert unknown["execution"]["filesystem"] is None
            with LibraryClient(roots[0] / "library") as helper:
                helper.call("projects.delete", id="film", revision=4)
            assert (await (await client.get("/supervisor/status?project=film")).json())[
                "execution"
            ] is None
            assert (await client.post("/supervisor/engine/stop")).status == 200
            assert (await (await client.get("/supervisor/status?project=film")).json())[
                "execution"
            ] is None
            await home.shutdown()

    try:
        run_scenario(scenario())
    finally:
        for root in roots:
            for engine in ("main", "alternate"):
                stop_engine(root, engine)


def test_native_path_post_refuses_changed_execution_before_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_supervisor import environment_runtime

    async def scenario() -> None:
        roots = [tmp_path / "first", tmp_path / "second"]
        received: list[tuple[int, bytes]] = []
        checking, release = asyncio.Event(), asyncio.Event()
        hold = False
        verified = True
        servers: list[TestServer] = []
        for index in range(2):
            app = make_engine(str(index))

            async def project(request: web.Request) -> web.Response:
                if hold:
                    checking.set()
                    await release.wait()
                return web.json_response(
                    {"project": {"id": "film", "revision": 1, "deleted": False}}
                )

            async def resolve(request: web.Request, recipient: int = index) -> web.Response:
                assert request.headers["Origin"] == str(servers[recipient].make_url("").origin())
                assert "X-Dinkster-Execution" not in request.headers
                received.append((recipient, await request.read()))
                return web.json_response({"recipient": recipient})

            app.router.add_get("/api/projects/film", project)
            app.router.add_post("/api/mounts/resolve-path", resolve)
            server = TestServer(app)
            await server.start_server()
            servers.append(server)

        def provenance(root: Path, name: str) -> dict[str, object] | None:
            if not verified:
                return None
            index = roots.index(root)
            return {
                "installation": {"id": str(index), "root": str(root)},
                "engine": {
                    "name": name,
                    "generation": 1,
                    "instance": str(index),
                    "url": str(servers[index].make_url("")).rstrip("/"),
                },
                "library": {"path": str(root / "library"), "device": 1, "inode": index},
                "processInstance": str(index),
            }

        monkeypatch.setattr(environment_runtime, "engine_provenance", provenance)

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(servers[roots.index(target.root)].make_url("")).rstrip("/")

        home = Home(installations=lambda: frozenset(roots), start=start, watch_interval=0.02)
        try:
            async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:

                async def opened(index: int) -> dict:
                    response = await client.post(
                        "/supervisor/engine", json={"root": str(roots[index])}
                    )
                    assert response.status == 200
                    await wait_for(client, lambda s: s["state"] == "ready")
                    return await (await client.get("/supervisor/status?project=film")).json()

                first = await opened(0)
                execution = first["execution"]
                assert execution["filesystem"]["binding"]
                body = {"path": "/private/native/selected.txt", "project": "film", "scope": "local"}
                origin = str(client.make_url("").origin())
                headers = {"X-Dinkster-Execution": json.dumps(execution), "Origin": origin}
                path = "/api/mounts/resolve-path"
                response = await client.post(path, json=body, headers=headers)
                assert response.status == 200
                assert await response.json() == {"recipient": 0}
                assert [(index, json.loads(data)) for index, data in received] == [(0, body)]
                received.clear()

                await opened(1)
                response = await client.post(path, json=body, headers=headers)
                assert response.status == 409
                assert (await response.json())["error"] == "execution-binding-mismatch"
                assert received == []
                await opened(0)
                response = await client.post(path, json=body, headers=headers)
                assert response.status == 409
                assert received == []

                current = await (await client.get("/supervisor/status?project=film")).json()
                headers = {
                    "X-Dinkster-Execution": json.dumps(current["execution"]),
                    "Origin": origin,
                }
                hold = True
                pending = asyncio.create_task(client.post(path, json=body, headers=headers))
                await checking.wait()
                response = await client.post("/supervisor/engine", json={"root": str(roots[1])})
                assert response.status == 200
                release.set()
                response = await pending
                assert response.status == 409
                assert (await response.json())["error"] == "execution-binding-mismatch"
                assert received == []

                hold = False
                current = await opened(1)
                headers = {
                    "X-Dinkster-Execution": json.dumps(current["execution"]),
                    "Origin": origin,
                }
                response = await client.post(path, json=body, headers=headers)
                assert response.status == 200
                assert await response.json() == {"recipient": 1}
                assert [(index, json.loads(data)) for index, data in received] == [(1, body)]
                received.clear()
                verified = False
                response = await client.post(path, json=body, headers=headers)
                assert response.status == 409
                assert (await response.json())["error"] == "execution-binding-mismatch"
                assert received == []

                for supplied in (
                    {},
                    {"X-Dinkster-Execution": "not json"},
                    {"X-Dinkster-Execution": "{}"},
                ):
                    response = await client.post(path, json=body, headers=supplied)
                    assert response.status == 400
                    assert received == []
        finally:
            for server in servers:
                await server.close()

    run_scenario(scenario())


def test_projects_page_data_answers_from_the_library_with_no_engine(tmp_path: Path) -> None:
    import io

    from dinkster_assets import AssetVault, LibraryStore
    from dinkster_library import LibraryClient
    from dinkster_library.asset_identity import digest_bytes
    from dinkster_server import ServerLibrary
    from dinkster_server.projects import add_project_routes
    from PIL import Image

    library = tmp_path / "library"
    library.mkdir()

    def store(data: bytes) -> str:
        digest = digest_bytes(data)
        held = library / "vault" / digest[7:9] / digest[7:]
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_bytes(data)
        return digest

    def image(size: tuple[int, int], frames: tuple[str, ...] = ("red",)) -> bytes:
        pictures = [Image.new("RGB", size, color) for color in frames]
        out = io.BytesIO()
        pictures[0].save(
            out, "GIF" if len(frames) > 1 else "PNG", save_all=True, append_images=pictures[1:]
        )
        return out.getvalue()

    def size_of(digest: str) -> int:
        return (library / "vault" / digest[7:9] / digest[7:]).stat().st_size

    wide = store(image((1000, 400)))
    small = store(image((100, 60)))
    animated = store(image((64, 32), ("red", "blue")))
    clip = store(b"\x00\x00\x00\x18ftypmp42 not an image")
    upload = store(image((40, 40)))
    elsewhere = store(image((30, 30), ("green",)))
    known = store(b'{"nodes": {"a": 1}}')
    changed = store(b'{"nodes": {"b": 2}}')
    model = store(b"model weights")
    pack = {"pack": "dinkster.example", "version": "1.0.0"}
    with LibraryClient(library) as helper:
        for project in ("film", "other", "gone"):
            helper.call("projects.register", id=project)
        for project, digest, at, origin in (
            ("film", wide, 10.0, "produced"),
            ("film", small, 20.0, "produced"),
            ("film", animated, 30.0, "produced"),
            ("film", clip, 40.0, "produced"),
            ("film", upload, 50.0, "upload"),
            ("film", small, 60.0, "upload"),
            ("gone", elsewhere, 70.0, "produced"),
        ):
            seen = observation(project, digest, at, origin)
            seen["id"] = f"{int(at):032x}"
            seen["asset"] = {**cast(dict, seen["asset"]), "size": size_of(digest)}
            helper.call("assets.record", scope="local", observation=seen)
        for project, digest, facts in (("film", known, True), ("film", changed, False)):
            record = cast(
                dict[str, Any],
                helper.call(
                    "records.create",
                    scope="local",
                    project=project,
                    record={
                        "name": digest[-6:],
                        "digest": digest,
                        "mediaType": "application/x-dinkster-workflow+json",
                    },
                )["record"],
            )
            helper.call(
                "workflows.record",
                scope="local",
                id=record["id"],
                revision=0,
                project=project,
                # A workflow saved with no facts for its document is unknown.
                **(
                    {
                        "facts": {
                            "digest": digest,
                            "packs": [pack],
                            "models": [],
                            "machinePaths": False,
                        }
                    }
                    if facts
                    else {}
                ),
            )
        gone = cast(dict[str, Any], helper.call("projects.get", id="gone")["project"])
        helper.call("projects.delete", id="gone", revision=gone["revision"])
    sizes = {
        digest: size_of(digest) for digest in (wide, small, animated, clip, upload, known, changed)
    }

    async def scenario() -> None:
        held = {digest: library / "vault" / digest[7:9] / digest[7:] for digest in sizes}
        engine_library = ServerLibrary(
            AssetVault(library / "vault"), LibraryStore(tmp_path / "engine-library.sqlite")
        )
        for digest, path in held.items():
            engine_library.store.grant_asset("local", digest, path)
        engine_app = create_app(
            make_execution_engine,
            SCHEMAS,
            library=engine_library,
        )
        add_project_routes(engine_app, library, engine_version="0.0.18")
        home_app = create_home_app(Home(installations=frozenset), frontend=None, library=library)
        async with (
            TestClient(TestServer(engine_app)) as engine,
            TestClient(TestServer(home_app)) as process,
        ):
            # Each content film's outputs, imports and workflows refer to counts once;
            # four outputs, not its uploads, another project's output or a model.
            for client in (engine, process):
                usage = await client.get("/api/projects/film/usage")
                assert await usage.json() == {
                    "outputs": 4,
                    "bytes": sum(sizes.values()),
                }
                assert (await client.get("/api/projects/gone/usage")).status == 404

            previews: dict[str, tuple[int, bytes]] = {}
            for client in (engine, process):
                for digest in (wide, small, animated, clip):
                    response = await client.get(f"/api/assets/{digest}/preview")
                    body = await response.read() if response.status == 200 else b""
                    if client is engine:
                        previews[digest] = (response.status, body)
                    else:
                        assert (response.status, body) == previews[digest]
            for digest, size in ((wide, (512, 205)), (small, (100, 60)), (animated, (64, 32))):
                status, body = previews[digest]
                assert status == 200
                with Image.open(io.BytesIO(body)) as picture:
                    assert (picture.format, picture.size) == ("WEBP", size)
                    red = cast(tuple[int, int, int], picture.convert("RGB").getpixel((5, 5)))
                    assert red[0] > 200  # the first frame
            assert previews[clip][0] == 404

            # The process serves only a listed project's outputs and saved workflows.
            for digest in (upload, elsewhere, model):
                assert (await process.get(f"/api/assets/{digest}/preview")).status == 404
                denied = await process.get(
                    f"/api/assets/{digest}/thumbnail", headers={"If-None-Match": "*"}
                )
                assert denied.status == 404
            document = await process.get(f"/api/assets/{known}")
            assert document.status == 200
            assert document.content_type == "application/x-dinkster-workflow+json"
            assert await document.read() == b'{"nodes": {"a": 1}}'
            for digest in (wide, model):
                assert (await process.get(f"/api/assets/{digest}")).status == 404
            cached = await process.get(
                f"/api/assets/{known}", headers={"If-None-Match": f'"{known}"'}
            )
            assert cached.status == 304

            # Recording an opening keeps the project's revision, so a rename read
            # before it still applies; only when it was last opened changes.
            before = (await (await process.get("/api/projects/film")).json())["project"]
            assert before["lastOpenedAt"] is None
            openings = []
            for client in (process, engine):
                opened = await client.post("/api/projects/film/opened")
                assert opened.status == 200
                openings.append((await opened.json())["project"])
            assert [item["revision"] for item in openings] == [before["revision"]] * 2
            assert openings[0]["lastOpenedAt"] <= openings[1]["lastOpenedAt"]
            assert {key: value for key, value in openings[1].items() if key != "lastOpenedAt"} == {
                key: value for key, value in before.items() if key != "lastOpenedAt"
            }
            renamed = await process.patch(
                "/api/projects/film",
                json={"revision": before["revision"], "patch": {"name": "Film, cut"}},
            )
            assert renamed.status == 200
            assert (await renamed.json())["project"]["lastOpenedAt"] == openings[1]["lastOpenedAt"]
            for client in (engine, process):
                listed = {
                    item["id"]: item["lastOpenedAt"]
                    for item in (await (await client.get("/api/projects")).json())["items"]
                }
                assert listed == {
                    "default": None,
                    "film": openings[1]["lastOpenedAt"],
                    "other": None,
                }
                assert (await client.post("/api/projects/gone/opened")).status == 404

            needs = await process.get("/api/projects/film/needs")
            answer = await needs.json()
            assert answer["packs"] == [pack] and "installed" not in answer
            assert len(answer["unknown"]) == 1
            assert (await process.get("/api/projects/gone/needs")).status == 404

            # A missing or unreadable preview leaves the output list available.
            held[wide].unlink()
            held[small].write_bytes(b"unreadable image")
            for client in (engine, process):
                for digest, status in ((wide, 404), (small, 409)):
                    assert (await client.get(f"/api/assets/{digest}/preview")).status == status
                outputs = await client.get("/api/projects/film/outputs?limit=6")
                assert outputs.status == 200
                assert len((await outputs.json())["assets"]) == 4

            # Action names are also valid project ids.
            for identifier in ("opened", "usage"):
                assert (await process.post("/api/projects", json={"id": identifier})).status == 200
                for client in (engine, process):
                    project = (await (await client.get(f"/api/projects/{identifier}")).json())[
                        "project"
                    ]
                    assert project["id"] == identifier and project["lastOpenedAt"] is None
                removed = await engine.delete(f"/api/projects/{identifier}", json={"revision": 1})
                assert removed.status == 200
                assert await removed.json() == {"deleted": True}

    run_scenario(scenario())


def test_home_creates_empty_workflow_and_copied_projects_without_an_engine(tmp_path: Path) -> None:
    from dinkster_assets import MountTable
    from dinkster_library import LibraryClient
    from dinkster_library.asset_identity import digest_bytes

    from dinkster.mounts_api import MountService

    library = tmp_path / "library"
    workflow = json.dumps(
        {
            "format": "dinkster-workflow",
            "formatVersion": 1,
            "lineage": "source-lineage",
            "root": "root",
            "graphs": {
                "root": {
                    "id": "root",
                    "name": "Root",
                    "nodes": {},
                    "links": {},
                    "nets": {},
                    "reroutes": {},
                    "nextOrdinal": 0,
                }
            },
            "view": {"graphs": {}},
            "ext": {"keep": "source", "notes": "x" * (1024 * 1024)},
        }
    )
    digest = digest_bytes(workflow.encode())

    async def scenario() -> None:
        home = Home(installations=frozenset)
        app = create_home_app(home, frontend=None, library=library)
        async with TestClient(TestServer(app)) as process:
            empty = await process.post(
                "/api/projects",
                json={"id": "empty", "name": "Empty", "filesFolder": str(tmp_path / "empty")},
            )
            assert empty.status == 200
            assert (await (await process.get("/api/library?scope=local&project=empty")).json())[
                "records"
            ] == []
            request = {
                "id": "source",
                "name": "Source",
                "filesFolder": str(tmp_path / "source"),
                "startWith": {"kind": "workflow", "name": "Scene", "content": workflow},
            }
            created = await process.post("/api/projects", json=request)
            assert created.status == 200
            source = (await created.json())["project"]
            content = await process.get(f"/api/assets/{digest}")
            assert content.status == 200 and await content.text() == workflow
            assert await (await process.post("/api/projects", json=request)).json() == {
                "project": source
            }
            await process.patch(
                "/api/projects/source",
                json={"revision": 1, "patch": {"packs": {"extra": ["example.extra"]}}},
            )
        with LibraryClient(library) as helper:
            records = helper.call("records.list", scope="local", project="source")["records"]
            assert len(cast(list[object], records)) == 1
            original = cast(list[dict[str, Any]], records)[0]
            helper.call(
                "records.patch",
                scope="local",
                id=original["id"],
                revision=1,
                patch={"labels": ["favorite"], "folder": "Scenes/First"},
            )
            # An asset record is saved content, not a produced-output observation.
            helper.call(
                "records.create",
                scope="local",
                project="source",
                record={"name": "Reference", "digest": digest, "mediaType": "application/json"},
            )
            helper.call(
                "assets.record", scope="local", observation=observation("source", digest, 10.0)
            )
            helper.call("projects.opened", id="source")
            helper.call(
                "projects.patch",
                id="source",
                revision=2,
                patch={
                    "accountProject": {"issuer": "https://example.test", "id": "linked-source"},
                    "environment": {
                        "id": "old-installation",
                        "lastSnapshot": "old-snapshot",
                        "lastRunAt": "2026-01-01T00:00:00Z",
                    },
                },
            )
            grants = cast(dict[str, Any], helper.call("folders.grants.get")["folders"])
            helper.call(
                "folders.grants.patch",
                revision=grants["revision"],
                patch={
                    "mounts": {
                        key: {
                            "path": str(tmp_path / key),
                            "mode": "read",
                            "kind": "model/checkpoint",
                        }
                        for key in ("shared-models", "excluded-models", "private-models")
                    },
                },
            )
            folders = cast(dict[str, Any], helper.call("folders.projects.get")["folders"])
            helper.call(
                "folders.projects.patch",
                revision=folders["revision"],
                patch={
                    "shared": ["shared-models", "excluded-models"],
                    "projects": {"source": ["source-output", "source-input", "private-models"]},
                    "excluded": {"source": ["excluded-models"]},
                    "hiddenModels": {
                        "source": [
                            {
                                "name": "private.safetensors",
                                "kind": "model/checkpoint",
                                "identities": [digest],
                            }
                        ]
                    },
                },
            )
            before = helper.call("projects.get", id="source")
        app = create_home_app(home, frontend=None, library=library)
        async with TestClient(TestServer(app)) as process:
            request = {
                "id": "copy",
                "name": "Copy",
                "filesFolder": str(tmp_path / "copy"),
                "startWith": {"kind": "project", "project": "source"},
            }
            copied = await process.post("/api/projects", json=request)
            assert copied.status == 200
            project = (await copied.json())["project"]
            assert project["uid"] != source["uid"]
            assert project["name"] == "Copy" and project["packs"] == {
                "extra": ["example.extra"],
                "allInstalled": True,
            }
            assert project["filesFolder"] == str(tmp_path / "copy")
            assert project["folder"] == str(tmp_path / "copy" / "output")
            assert project["lastOpenedAt"] is None and project["accountProject"] is None
            assert project["environment"] is None
            assert await (await process.get("/api/projects/source")).json() == before
            results = (await (await process.get("/api/library?scope=local&project=copy")).json())[
                "records"
            ]
            assert len(results) == 2
            assert {r["name"] for r in results} == {"Scene", "Reference"}
            scene = next(r for r in results if r["name"] == "Scene")
            assert scene["id"] != original["id"] and scene["revision"] == 1
            assert scene["labels"] == ["favorite"] and scene["folder"] == "Scenes/First"
            assert scene["digest"] == digest
            assert (await process.get(f"/api/assets/{digest}")).status == 200
            assert (await (await process.get("/api/projects/copy/outputs")).json())["assets"] == []
        with LibraryClient(library) as helper:
            service = MountService(MountTable(), library=helper)
            context = service.project_context("copy")
            assert context.mounts == (
                "source-output",
                "source-input",
                "private-models",
                "copy-output",
                "copy-input",
                "shared-models",
            )
            assert context.hidden_models == (digest,)
            assert context.output_mount == "copy-output"
            assert service.projects.input("copy", None) == "copy-input"
            helper.call("records.delete", scope="local", id=scene["id"], revision=1)
            assert (
                helper.call("records.get", scope="local", id=original["id"])["record"] is not None
            )
        assert home.engine_absent

    run_scenario(scenario())


def test_home_refused_copy_leaves_no_project_records_or_new_folders(tmp_path: Path) -> None:
    import sqlite3

    from dinkster_library import LibraryClient
    from dinkster_library.asset_identity import digest_bytes

    library = tmp_path / "library"
    with LibraryClient(library) as helper:
        helper.call("projects.register", id="source")
        for name in ("First", "Second"):
            helper.call(
                "records.create",
                scope="local",
                project="source",
                record={
                    "name": name,
                    "digest": digest_bytes(b"{}"),
                    "mediaType": "application/x-dinkster-workflow+json",
                },
            )
        baseline = helper.call("folders.get")
        cursor = helper.call("changes.head")["cursor"]
    # A store refusal after registration exercises rollback after folders exist.
    with sqlite3.connect(library / "records.sqlite") as db:
        db.execute(
            "CREATE TRIGGER refuse_copy BEFORE INSERT ON saved_records "
            "WHEN NEW.project='refused' AND EXISTS("
            "SELECT 1 FROM saved_records WHERE project='refused') "
            "BEGIN SELECT RAISE(ABORT, 'copy refused'); END"
        )
    existing = tmp_path / "existing"
    existing.mkdir()
    retained = existing / "keep.txt"
    retained.write_text("keep", encoding="utf-8")

    async def scenario() -> None:
        app = create_home_app(Home(installations=frozenset), frontend=None, library=library)
        async with TestClient(TestServer(app)) as process:
            for parent in (tmp_path / "new-parent" / "project", existing):
                refused = await process.post(
                    "/api/projects",
                    json={
                        "id": "refused",
                        "filesFolder": str(parent),
                        "startWith": {"kind": "project", "project": "source"},
                    },
                )
                assert refused.status == 503
                assert (await (await process.get("/api/projects/refused")).json())[
                    "project"
                ] is None
                listed = (await (await process.get("/api/library?scope=local")).json())["records"]
                assert all(record["project"] != "refused" for record in listed)
                assert not (parent / "input").exists() and not (parent / "output").exists()
            assert not (tmp_path / "new-parent").exists()
            assert retained.read_text("utf-8") == "keep"

    run_scenario(scenario())
    with LibraryClient(library) as helper:
        assert helper.call("folders.get") == baseline
        assert helper.call("changes", cursor=cursor)["items"] == []


def test_digest_thumbnails_draw_media_without_an_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins
    import io
    import struct
    import wave

    import av
    import numpy as np
    from dinkster_assets import AssetVault, LibraryStore
    from dinkster_library import LibraryClient
    from dinkster_library.asset_identity import digest_bytes
    from dinkster_server import ServerLibrary
    from PIL import Image

    library = tmp_path / "library"
    library.mkdir()
    out = io.BytesIO()
    Image.new("RGB", (900, 300), "red").save(out, "PNG")
    image = out.getvalue()
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=4)
        stream.width, stream.height, stream.pix_fmt = 96, 48, "yuv420p"
        for color in ((255, 0, 0), (0, 0, 255), (0, 0, 255), (0, 0, 255)):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 96, 3), color, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    video = out.getvalue()
    out = io.BytesIO()
    with wave.open(out, "wb") as recording:
        recording.setparams((2, 2, 1024, 0, "NONE", "not compressed"))
        recording.writeframes(
            b"".join(
                struct.pack("<hh", *((8192, 24576) if n < 512 else (-16384, -8192)))
                for n in range(1024)
            )
        )
    audio = out.getvalue()
    payloads = (image, video, audio, b"not drawable")
    digests = [digest_bytes(data) for data in payloads]
    with LibraryClient(library) as helper:
        helper.call("projects.register", id="film")
        for index, (digest, data) in enumerate(zip(digests, payloads, strict=True)):
            held = library / "vault" / digest[7:9] / digest[7:]
            held.parent.mkdir(parents=True, exist_ok=True)
            held.write_bytes(data)
            seen = observation("film", digest, float(index + 1), "produced")
            seen["id"] = f"{index + 1:032x}"
            seen["asset"] = {**cast(dict, seen["asset"]), "size": len(data)}
            helper.call("assets.record", scope="local", observation=seen)

    async def scenario() -> None:
        engine_library = ServerLibrary(
            AssetVault(library / "vault"), LibraryStore(tmp_path / "engine.sqlite")
        )
        engine_app = create_app(
            make_execution_engine,
            SCHEMAS,
            library=engine_library,
        )
        home_app = create_home_app(Home(installations=frozenset), frontend=None, library=library)
        async with (
            TestClient(TestServer(engine_app)) as engine,
            TestClient(TestServer(home_app)) as process,
        ):
            for suffix in ("thumbnail", "preview"):
                denied = await engine.get(
                    f"/api/assets/{digests[0]}/{suffix}", headers={"If-None-Match": "*"}
                )
                assert denied.status == 404
                assert denied.headers["Cache-Control"] == "no-store"
            for digest, data in zip(digests, payloads, strict=True):
                engine_library.store.grant_asset("local", digest, data)
            for client in (engine, process):
                for digest, expected_size, source_size in (
                    (digests[0], (256, 85), "900x300"),
                    (digests[1], (96, 48), "96x48"),
                ):
                    response = await client.get(f"/api/assets/{digest}/thumbnail")
                    assert response.status == 200, (
                        await response.text() if response.status != 200 else ""
                    )
                    assert response.content_type == "image/webp"
                    assert response.headers["X-Dinkster-Source-Size"] == source_size
                    with Image.open(io.BytesIO(await response.read())) as picture:
                        assert picture.size == expected_size
                        red, _, blue = cast(
                            tuple[int, int, int], picture.convert("RGB").getpixel((10, 10))
                        )
                        assert red > 200 and blue < 30
                    if digest == digests[1]:
                        assert float(response.headers["Duration"]) == 1.0
                    cached = await client.get(
                        f"/api/assets/{digest}/thumbnail",
                        headers={"If-None-Match": response.headers["ETag"]},
                    )
                    assert cached.status == 304
                    larger = await client.get(f"/api/assets/{digest}/thumbnail?size=512")
                    preview = await client.get(f"/api/assets/{digest}/preview")
                    assert await larger.read() == await preview.read()
                    assert larger.headers["ETag"] != response.headers["ETag"]
                    if client is engine:
                        scoped = await client.get(f"/api/assets/{digest}/thumbnail?scope=local")
                        assert scoped.status == 200
                        assert await scoped.read() == await response.read()
                        assert scoped.headers["Vary"] == "Authorization"
                        assert cached.headers["Vary"] == "Authorization"
                        denied = await client.get(
                            f"/api/assets/{digest}/thumbnail?scope=other",
                            headers={"If-None-Match": "*"},
                        )
                        assert denied.status == 404
                sound = await client.get(f"/api/assets/{digests[2]}/thumbnail?size=128")
                assert sound.status == 200
                answer = await sound.json()
                assert answer == {
                    "duration": 1.0,
                    "peaks": [[0.25, 0.75]] * 64 + [[-0.5, -0.25]] * 64,
                }
                for suffix in ("?size=129", "?size=256&size=128", "?path=/tmp/a"):
                    assert (
                        await client.get(f"/api/assets/{digests[0]}/thumbnail{suffix}")
                    ).status == 400
                for digest in (digests[3], "blake3:" + "f" * 64):
                    refused = await client.get(f"/api/assets/{digest}/thumbnail")
                    assert refused.status == 404 and (await refused.json())["error"]
                absent = await client.get(
                    f"/api/assets/blake3:{'f' * 64}/thumbnail",
                    headers={"If-None-Match": "*"},
                )
                assert absent.status == 404

            original_import = builtins.__import__

            def without_video(name: str, *args: Any, **kwargs: Any) -> Any:
                if name == "dinkster_video_runtime":
                    raise ImportError("video runtime unavailable")
                return original_import(name, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(builtins, "__import__", without_video)
                refused = await process.get(f"/api/assets/{digests[1]}/thumbnail?size=128")
                assert refused.status == 404
                assert "video thumbnail runtime is unavailable" in (await refused.json())["error"]
                for digest in (digests[0], digests[2]):
                    assert (await process.get(f"/api/assets/{digest}/thumbnail")).status == 200
            held = library / "vault" / digests[0][7:9] / digests[0][7:]
            held.write_bytes(b"changed after thumbnail was cached")
            for client in (engine, process):
                changed = await client.get(f"/api/assets/{digests[0]}/thumbnail")
                assert changed.status == 409
                assert changed.headers["Cache-Control"] == "no-store"
            project = (await (await process.get("/api/projects/film")).json())["project"]
            assert (
                await process.delete("/api/projects/film", json={"revision": project["revision"]})
            ).status == 200
            denied = await process.get(
                f"/api/assets/{digests[1]}/thumbnail", headers={"If-None-Match": "*"}
            )
            assert denied.status == 404

    run_scenario(scenario())


def test_a_projects_output_folder_is_listed_and_opened_only_on_this_machine(
    tmp_path: Path,
) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    library = tmp_path / "library"
    library.mkdir()
    default, renders = tmp_path / "Dinkster output", tmp_path / "renders"
    default.mkdir()
    renders.mkdir()
    with LibraryClient(library) as helper:
        for project in ("film", "plain", "skips", "none"):
            helper.call("projects.register", id=project)

    def grant(path: Path) -> dict[str, object]:
        return {"path": str(path), "mode": "readwrite", "priority": 0, "kind": "image/output"}

    async def folders(client: TestClient) -> dict[str, object]:
        items = (await (await client.get("/api/projects")).json())["items"]
        return {item["id"]: item["folder"] for item in items if item["id"] != "default"}

    async def scenario() -> None:
        opened: list[Path] = []

        async def open_folder(folder: Path) -> None:
            opened.append(folder)

        @web.middleware
        async def peer(request: web.Request, handler: Any) -> web.StreamResponse:
            # A test-only stand-in for a request arriving from another machine.
            remote = request.headers.get("X-Test-Peer")
            return await handler(request.clone(remote=remote) if remote else request)

        async def status(request: web.Request) -> web.Response:
            return web.json_response({"protocol": 1, "state": "ready"})

        root = tmp_path / "installation"
        engine_app = create_app(make_execution_engine, SCHEMAS)
        engine_app.router.add_get("/supervisor/status", status)
        add_project_routes(engine_app, library, engine_version="0.0.18")
        engine_server = TestServer(engine_app)

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine_server.make_url("")).rstrip("/")

        home = Home(installations=lambda: frozenset({root.resolve()}), start=start)
        home_app = create_home_app(home, frontend=None, library=library, open_folder=open_folder)
        home_app.middlewares.insert(0, peer)
        elsewhere = create_home_app(Home(installations=frozenset), frontend=None, library=library)
        async with (
            TestClient(engine_server) as engine,
            TestClient(TestServer(home_app)) as process,
            TestClient(TestServer(elsewhere)) as headless,
            engine.ws_connect("/api/events") as events,
        ):
            assert (await wait_for(process, lambda s: True))["openFolder"] is True
            assert (await wait_for(headless, lambda s: True))["openFolder"] is False
            remote = await process.get("/supervisor/status", headers={"X-Test-Peer": "192.0.2.7"})
            assert (await remote.json())["openFolder"] is False

            # With no grants a project's outputs have nowhere to go.
            for client in (engine, process):
                assert await folders(client) == dict.fromkeys(("film", "plain", "skips", "none"))
            refused = await process.post("/supervisor/projects/film/folder")
            assert (refused.status, (await refused.json())["error"]) == (404, "no-folder")

            # Before any project decides, every project writes to the writable
            # grant named "output", which the engine shares on start.
            with LibraryClient(library) as helper:
                helper.call(
                    "folders.grants.patch",
                    revision=0,
                    patch={"mounts": {"output": grant(default), "renders": grant(renders)}},
                )
            for client in (engine, process):
                assert await folders(client) == dict.fromkeys(
                    ("film", "plain", "skips", "none"), str(default)
                )

            # A project's own choice wins over the default output grant; a project
            # that excludes the default, or chose none, has no output folder.
            with LibraryClient(library) as helper:
                helper.call(
                    "folders.grants.patch",
                    revision=1,
                    patch={"settings": {"output-mount": "renders"}},
                )
                helper.call(
                    "folders.projects.patch",
                    revision=0,
                    patch={
                        "version": 1,
                        "shared": ["output", "renders"],
                        "projects": {},
                        "excluded": {"skips": ["renders"]},
                        "outputs": {"film": "output", "none": None},
                    },
                )
            expected = {"film": str(default), "plain": str(renders), "skips": None, "none": None}
            for client in (engine, process):
                assert await folders(client) == expected
                film = (await (await client.get("/api/projects/film")).json())["project"]
                assert film["folder"] == str(default)

            # The process opens the folder its record names, never one the request names.
            shown = await process.post(
                "/supervisor/projects/plain/folder", json={"folder": str(default)}
            )
            assert (shown.status, await shown.json()) == (200, {"folder": str(renders)})
            assert opened == [renders]
            for project, error in (("skips", "no-folder"), ("absent", "no-folder")):
                answer = await process.post(f"/supervisor/projects/{project}/folder")
                assert (answer.status, (await answer.json())["error"]) == (404, error)
            for client, headers in ((headless, {}), (process, {"X-Test-Peer": "192.0.2.7"})):
                answer = await client.post("/supervisor/projects/plain/folder", headers=headers)
                assert (answer.status, (await answer.json())["error"]) == (404, "no-file-manager")
            renders.rmdir()
            gone = await process.post("/supervisor/projects/plain/folder")
            assert (gone.status, (await gone.json())["error"]) == (404, "no-folder")
            with LibraryClient(library) as helper:
                film = cast(dict[str, Any], helper.call("projects.get", id="film")["project"])
                helper.call("projects.delete", id="film", revision=film["revision"])
            deleted = await process.post("/supervisor/projects/film/folder")
            assert (deleted.status, (await deleted.json())["error"]) == (404, "no-folder")
            assert opened == [renders]

            parent = tmp_path / "project-files"
            created = await process.post(
                "/api/projects", json={"id": "own-files", "filesFolder": str(parent)}
            )
            assert created.status == 200
            record = (await created.json())["project"]
            assert record["filesFolder"] == str(parent)
            assert record["folder"] == str(parent / "output")
            shown = await process.post(
                "/supervisor/projects/own-files/folder", json={"folder": str(renders)}
            )
            assert (shown.status, await shown.json()) == (200, {"folder": str(parent)})
            assert opened == [renders, parent]

            # With an engine open the record comes from the engine.
            renders.mkdir()
            await process.post("/supervisor/engine", json={"root": str(root)})
            await wait_for(process, lambda s: s["state"] == "ready")
            shown = await process.post("/supervisor/projects/plain/folder")
            assert (shown.status, await shown.json()) == (200, {"folder": str(renders)})
            shown = await process.post("/supervisor/projects/own-files/folder")
            assert (shown.status, await shown.json()) == (200, {"folder": str(parent)})
            assert opened == [renders, parent, renders, parent]
            async with asyncio.timeout(5):
                while (await events.receive_json())["type"] != "library_changed":
                    pass

            installation_folder = "/supervisor/installations/folder"
            root.mkdir()
            for body, expected_status in (
                ({"root": str(renders)}, 404),
                ({"root": "relative"}, 400),
                ({"root": str(root), "folder": str(renders)}, 400),
            ):
                refused = await process.post(installation_folder, json=body)
                assert refused.status == expected_status
            for client, headers in ((headless, {}), (process, {"X-Test-Peer": "192.0.2.7"})):
                refused = await client.post(
                    installation_folder, json={"root": str(root)}, headers=headers
                )
                assert (refused.status, (await refused.json())["error"]) == (404, "no-file-manager")
            shown = await process.post(installation_folder, json={"root": str(root)})
            assert (shown.status, await shown.json()) == (200, {"folder": str(root.resolve())})
            assert opened == [renders, parent, renders, parent, root.resolve()]
            root.rmdir()
            gone = await process.post(installation_folder, json={"root": str(root)})
            assert (gone.status, (await gone.json())["error"]) == (404, "no-folder")
            assert opened == [renders, parent, renders, parent, root.resolve()]

    run_scenario(scenario())


def make_frontend_installation(
    root: Path, *, wire: int, bundle: Path | None, development: dict | None = None
) -> Path:
    """A snapshot whose own interpreter reports ``wire`` and serves ``bundle``."""
    from test_environment_runtime import make_generation

    make_generation(root)
    # The snapshot's path entries put these ahead of the checkout's own packages.
    (root / "dinkster_schema").mkdir()
    (root / "dinkster_schema/__init__.py").write_text("")
    (root / "dinkster_schema/wire.py").write_text(f"SCHEMA_WIRE_VERSION = {wire}\n")
    found = "None" if bundle is None else f"Path({str(bundle)!r})"
    (root / "dinkster/frontend.py").write_text(
        f"from pathlib import Path\ndef discover_frontend_bundle():\n    return {found}\n"
    )
    if development is not None:
        (root / "builds/1/development-sources.json").write_text(json.dumps(development))
    return root.resolve()


def test_installations_report_their_wire_version_and_own_frontend(tmp_path: Path) -> None:
    async def scenario() -> None:
        bundle = make_frontend(tmp_path / "bundle")
        folder = make_frontend(tmp_path / "folder")
        same = make_frontend_installation(tmp_path / "same", wire=1, bundle=bundle)
        newer = make_frontend_installation(tmp_path / "newer", wire=2, bundle=bundle)
        developed = make_frontend_installation(
            tmp_path / "developed", wire=1, bundle=bundle, development={"frontendRoot": str(folder)}
        )
        bare = make_frontend_installation(tmp_path / "bare", wire=1, bundle=None)
        unset = tmp_path / "unset"
        unset.mkdir()
        roots = frozenset({same, newer, developed, bare, unset.resolve()})
        client = TestClient(
            TestServer(create_home_app(Home(installations=lambda: roots), frontend=None))
        )
        await client.start_server()

        async def facts() -> dict[str, dict]:
            answer = await (await client.get("/supervisor/installations")).json()
            return {Path(row["root"]).name: row["frontend"] for row in answer["installations"]}

        try:
            assert await facts() == {
                "same": {"wire": 1, "selected": None, "available": True},
                "newer": {"wire": 2, "selected": None, "available": True},
                "developed": {"wire": 1, "selected": "folder", "available": True},
                "bare": {"wire": 1, "selected": None, "available": False},
                "unset": {"wire": None, "selected": None, "available": False},
            }
            # A published frontend chosen beside the engine, then a Git frontend.
            (same / "builds/1/artifact-sources.json").write_text(
                json.dumps({"channel": {"frontend": {"version": "0.1.1.dev9"}}})
            )
            assert (await facts())["same"]["selected"] == "version"
            manifest = json.loads((same / "builds/1/engine-manifest.json").read_text())
            manifest["sources"] = {"frontend": {"url": "https://github.com/x/y"}}
            (same / "builds/1/engine-manifest.json").write_text(json.dumps(manifest))
            assert (await facts())["same"]["selected"] == "git"
        finally:
            await client.close()

    run_scenario(scenario())


def test_installation_packs_read_stopped_snapshot_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_registry import LockedPack, Lockfile
    from dinkster_security.auth import Principal, install_auth
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from test_environment_runtime import make_generation
    from yarl import URL

    root = tmp_path / "installed"
    make_generation(root, fake_serve=False)
    generation = root / "builds/1"
    names = ("declared", "offline", "missing")
    (generation / "dinkster.lock").write_text(
        Lockfile.of(
            [LockedPack(name, "1.2", "blake3:" + "a" * 64, "", (name,)) for name in names]
        ).record_json()
    )
    for name in names[:2]:
        source = generation / "pack-sources" / name
        source.mkdir(parents=True)
        (source / "nodes.py").write_text('raise AssertionError("must not import pack code")\n')
        (source / "dinkster-pack.toml").write_text(
            f'[pack]\nname="{name}"\nnamespaces=["{name}"]\n'
            '[pack.entry]\nnodes="nodes:NODES"\n'
            + (
                '[pack.sandbox]\nnetwork-origins=["https://API.example.test:443/"]\n'
                '[[pack.parts]]\nname="extra"\n[pack.parts.entry]\nnodes="nodes:NODES"\n'
                "[pack.parts.sandbox]\ngpu=true\n"
                'network-origins=["https://mirror.example.test:8443", '
                '"https://api.example.test"]\n'
                if name == "declared"
                else "[pack.sandbox]\nnetwork=true\n"
            )
        )

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({root.resolve()}))
        client = TestClient(TestServer(create_home_app(home, frontend=None)))
        await client.start_server()
        try:
            endpoint = "/supervisor/installations/packs"
            for query, expected in (
                ({"root": "relative"}, 400),
                ({"root": str(tmp_path / "unknown")}, 404),
                ({"root": str(root), "engine": "../other"}, 400),
            ):
                assert (await client.get(endpoint, params=query)).status == expected
            response = await client.get(endpoint, params={"root": str(root)})
            assert response.status == 200
            body = await response.json()
            assert body["available"] is True and body["snapshot"] == "1"
            packs = {row["pack"]: row for row in body["packs"]}
            assert packs["declared"] == {
                "pack": "declared",
                "version": "1.2",
                "displayName": "declared",
                "available": True,
                "networkOrigins": ["https://api.example.test", "https://mirror.example.test:8443"],
                "graphicsCard": {"requested": True, "granted": False},
                "internetAddresses": [
                    {"address": "https://api.example.test", "source": "pack"},
                    {"address": "https://mirror.example.test:8443", "source": "pack"},
                ],
            }
            assert packs["offline"]["networkOrigins"] == []
            assert packs["offline"]["graphicsCard"] == {"requested": False, "granted": False}
            assert packs["missing"]["version"] == "1.2"
            assert packs["missing"]["available"] is False
            assert packs["missing"]["networkOrigins"] is None
            assert packs["missing"]["graphicsCard"] == {"requested": None, "granted": None}
            assert packs["missing"]["message"]
            sandbox = "/supervisor/installations/sandbox"
            query = {"root": str(root)}
            assert (await (await client.get(sandbox, params=query)).json())["sandboxPacks"] is False
            changed = await client.put(sandbox, json={**query, "sandboxPacks": True})
            assert changed.status == 200
            assert (await changed.json())["sandboxPacks"] is True
            grants = await (await client.get(endpoint, params=query)).json()
            by_pack = {row["pack"]: row for row in grants["packs"]}
            assert by_pack["declared"]["graphicsCard"] == {"requested": True, "granted": True}
            assert by_pack["offline"]["graphicsCard"] == {"requested": False, "granted": False}
            internet = endpoint + "/internet"
            pack_query = {**query, "pack": "declared"}
            user = {**pack_query, "address": "https://USER.example.test:443/"}
            added = await client.post(internet, json=user)
            assert added.status == 200
            assert (await added.json())["internetAddresses"][-1] == {
                "address": "https://user.example.test",
                "source": "user",
            }
            removed = await client.delete(
                internet, json={**pack_query, "address": "https://api.example.test"}
            )
            assert removed.status == 200
            assert (await removed.json())["internetAddresses"] == [
                {"address": "https://mirror.example.test:8443", "source": "pack"},
                {"address": "https://user.example.test", "source": "user"},
            ]
            restored = await client.post(
                internet, json={**pack_query, "address": "https://api.example.test"}
            )
            assert (await restored.json())["internetAddresses"][0] == {
                "address": "https://api.example.test",
                "source": "pack",
            }
            assert (await client.delete(internet, json=user)).status == 200
            for path, valid in (
                (sandbox, query),
                (sandbox + "/readiness", query),
                (endpoint, query),
                (internet, pack_query),
            ):
                assert (await client.get(path, params={**valid, "extra": "no"})).status == 400
                assert (
                    await client.get(path, params={**valid, "root": str(tmp_path / "unknown")})
                ).status == 404
            for method, path, valid in (
                ("PUT", sandbox, {**query, "sandboxPacks": True}),
                ("POST", internet, user),
                ("DELETE", internet, user),
            ):
                assert (
                    await client.request(method, path, json={**valid, "extra": False})
                ).status == 400
                assert (
                    await client.request(
                        method, path, json={**valid, "root": str(tmp_path / "unknown")}
                    )
                ).status == 404
            assert (await client.put(sandbox, json={**query, "sandboxPacks": 1})).status == 400
            assert (
                await client.post(internet, json={**user, "address": "https://127.0.0.1"})
            ).status == 400
            assert (await client.delete(internet, json={**user, "pack": "unknown"})).status == 404
            assert (await client.post(internet, json={**user, "pack": "missing"})).status == 503
            # Probe the selected engine with no host tools on PATH, not Home's interpreter.
            with monkeypatch.context() as isolated:
                isolated.setenv("PATH", "")
                readiness = await (await client.get(sandbox + "/readiness", params=query)).json()
            assert readiness["sandboxPacks"] is True
            if sys.platform == "linux":
                assert readiness["available"] is False
                assert "bubblewrap" in readiness["detail"]
            assert readiness["detail"]
            await client.close()
            client = TestClient(
                TestServer(
                    create_home_app(
                        Home(installations=lambda: frozenset({root.resolve()})), frontend=None
                    )
                )
            )
            await client.start_server()
            assert (await (await client.get(sandbox, params=query)).json())["sandboxPacks"] is True
            persisted = await (await client.get(internet, params=pack_query)).json()
            assert persisted["internetAddresses"] == packs["declared"]["internetAddresses"]
            await client.close()
            signer = Ed25519PrivateKey.generate()
            app = create_home_app(
                Home(installations=lambda: frozenset({root.resolve()})), frontend=None
            )
            install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
            client = TestClient(TestServer(app))
            await client.start_server()

            async def signed(
                method: str, path: str, fields: Mapping[str, object], details: bool
            ) -> aiohttp.ClientResponse:
                permissions = {"manage-software"}
                if details:
                    permissions.add("see-machine-details")
                return await client.request(
                    method,
                    path,
                    json=fields,
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            Principal("person", {}, machine_permissions=frozenset(permissions)),
                            method=method,
                            target=path,
                            local_to_machine=False,
                            machine_access_enabled=True,
                        )
                    },
                )

            for details in (True, False, True):
                for method, path, fields in (
                    ("PUT", sandbox, {**query, "sandboxPacks": True}),
                    ("POST", internet, user),
                    ("DELETE", internet, user),
                ):
                    response = await signed(method, path, fields, details)
                    assert response.status == 200, await response.text()
                    document = await response.json()
                    assert document.get("root") == (str(root) if details else None)
                    if not details:
                        assert document["folderName"] == root.name
                        assert str(tmp_path) not in json.dumps(document)
                    if method == "PUT":
                        assert document["sandboxPacks"] is True
                    else:
                        address = {"address": "https://user.example.test", "source": "user"}
                        assert (address in document["internetAddresses"]) == (method == "POST")

                lock = root / ".lock"
                saved_lock = lock.read_bytes()
                lock.unlink()
                lock.mkdir()
                try:
                    response = await signed("POST", internet, user, details)
                    assert response.status == 400, await response.text()
                    failed = await response.json()
                    assert failed["error"] == "invalid-request"
                    if details:
                        assert str(lock) in failed["message"]
                    else:
                        assert failed["message"] == "Installation operation failed."
                        assert str(tmp_path) not in json.dumps(failed)
                finally:
                    lock.rmdir()
                    lock.write_bytes(saved_lock)

                settings = root / "pack-sandbox.json"
                saved_settings = settings.read_bytes()
                settings.unlink()
                settings.mkdir()
                try:
                    response = await signed("POST", internet, user, details)
                    assert response.status == 503, await response.text()
                    unavailable = await response.json()
                    assert unavailable["available"] is False and unavailable["packs"] is None
                    if details:
                        assert unavailable["root"] == str(root)
                        assert str(settings) in unavailable["message"]
                    else:
                        assert unavailable["message"] == "Installation operation failed."
                        assert unavailable["folderName"] == root.name
                        assert str(tmp_path) not in json.dumps(unavailable)
                finally:
                    settings.rmdir()
                    settings.write_bytes(saved_settings)

            (generation / "dinkster.lock").unlink()
            packs_target = URL(endpoint).with_query(query).raw_path_qs
            unavailable = await (await signed("GET", packs_target, {}, True)).json()
            assert unavailable["available"] is False and unavailable["packs"] is None
            assert unavailable["message"]
            status = await (await signed("GET", "/supervisor/status", {}, True)).json()
            assert status["state"] == "stopped" and "open" not in status
        finally:
            await client.close()

    run_scenario(scenario())


def test_installation_facts_read_selected_records_without_starting_or_migrating(
    tmp_path: Path,
) -> None:
    from test_environment_state import _generation

    nightly, stable, empty = (tmp_path / name for name in ("nightly", "stable", "empty"))
    empty.mkdir()
    _generation(nightly, 1)
    selected = _generation(nightly, 2)
    document = json.loads(selected.read_text())
    document["engine"]["version"] = "0.4.2"
    document["variant"] = "linux-cuda128"
    document["source"] = "source"
    selected.write_text(json.dumps(document))
    (nightly / "current").write_text("2\n")
    _generation(stable, 1)
    (stable / "current").write_text("1\n")
    runtime = nightly / "runtime" / "2"
    runtime.mkdir(parents=True)
    (runtime / "main.json").write_text(
        json.dumps(
            {
                "name": "main",
                "generation": 2,
                "port": 12345,
                "pid": 0,
                "instance": "stopped-facts",
                "shutdownToken": "unused",
                "url": "http://127.0.0.1:12345",
                "state": "stopped",
                "gpus": [],
            }
        )
    )
    before = {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({nightly, stable, empty}))
        client = TestClient(TestServer(create_home_app(home, frontend=None)))
        await client.start_server()
        try:
            endpoint = "/supervisor/installations/facts"
            for query, expected in (
                ({}, 400),
                ({"root": "relative"}, 400),
                ({"root": str(tmp_path / "unknown")}, 404),
                ({"root": str(nightly), "generation": "1"}, 400),
                ([("root", str(nightly)), ("root", str(stable))], 400),
            ):
                assert (await client.get(endpoint, params=query)).status == expected
            response = await client.get(endpoint, params={"root": str(nightly)})
            assert response.status == 200
            facts = await response.json()
            assert facts == {
                "root": str(nightly),
                "host": {"kind": "local"},
                "current": 2,
                "build": {
                    "version": "0.4.2",
                    "release": "sha256:" + "b" * 64,
                    "variant": "linux-cuda128",
                    "label": "linux-cuda128",
                    "baseId": "sha256:" + "a" * 64,
                    "source": "source",
                },
                "engines": [
                    {
                        "name": "main",
                        "generation": 2,
                        "state": "stopped",
                        "url": "http://127.0.0.1:12345",
                        "gpus": [],
                    }
                ],
            }
            other = await (await client.get(endpoint, params={"root": str(stable)})).json()
            assert other["current"] == 1 and other["build"]["version"] == "0.3.1"
            assert other["build"]["variant"] == "linux-cpu" and other["engines"] == []
            assert other["build"]["label"] == "CPU only"
            assert await (await client.get(endpoint, params={"root": str(empty)})).json() == {
                "root": str(empty),
                "host": {"kind": "local"},
                "current": None,
                "build": None,
                "engines": [],
            }
            assert {
                str(path.relative_to(tmp_path)): path.read_bytes()
                for path in tmp_path.rglob("*")
                if path.is_file()
            } == before
            for invalid in ("broken metadata", json.dumps({**document, "generation": 1})):
                selected.write_text(invalid)
                refused = await client.get(endpoint, params={"root": str(nightly)})
                assert refused.status == 503
                assert (await refused.json())["error"] == "facts-unavailable"
                assert selected.read_text() == invalid
            selected.unlink()
            assert (await client.get(endpoint, params={"root": str(nightly)})).status == 503
            empty.rmdir()
            assert (await client.get(endpoint, params={"root": str(empty)})).status == 503
            assert not empty.exists()
            status = await (await client.get("/supervisor/status")).json()
            assert status["state"] == "stopped" and "open" not in status
        finally:
            await client.close()

    run_scenario(scenario())


def test_project_installation_choice_and_usage_share_saved_and_unbound_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3
    from contextlib import closing

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_library import LibraryClient
    from dinkster_security.auth import Principal, install_auth
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    libraries = [tmp_path / "library-a", tmp_path / "library-b"]
    roots = [tmp_path / name for name in ("nightly", "stable", "zero", "legacy", "missing")]
    for root, identity, library in zip(
        roots,
        ("a" * 32, "b" * 32, "c" * 32, None, "d" * 32),
        (libraries[0], libraries[1], libraries[0], libraries[0], tmp_path / "absent-library"),
        strict=True,
    ):
        root.mkdir()
        if identity is not None:
            (root / "environment-id").write_text(identity)
        (root / "environment.json").write_text(json.dumps({"libraryRoot": str(library)}))
    for library, identity, count in ((libraries[0], "a" * 32, 1001), (libraries[1], "b" * 32, 2)):
        with LibraryClient(library) as helper:
            for number in range(count + 1):
                identifier = f"project-{number:04}"
                helper.call("projects.register", id=identifier)
                helper.call(
                    "projects.patch",
                    id=identifier,
                    revision=1,
                    patch={"environment": {"id": identity}},
                )
            helper.call("projects.delete", id=f"project-{count:04}", revision=2)
            helper.call(
                "projects.register",
                id="unassigned-decoy",
                filesFolder=str(library / "project-files"),
            )
            helper.call("projects.register", id="other-environment-decoy")
            helper.call(
                "projects.patch",
                id="other-environment-decoy",
                revision=1,
                patch={"environment": {"id": "f" * 32}},
            )

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset(roots))
        client = TestClient(TestServer(create_home_app(home, frontend=None, library=libraries[0])))
        await client.start_server()
        try:
            endpoint = "/supervisor/installations/usage"
            for query, expected in (
                ({}, 400),
                ({"root": "relative"}, 400),
                ({"root": str(tmp_path / "unknown")}, 404),
                ({"root": str(roots[0]), "environment": "b" * 32}, 400),
                ([("root", str(roots[0])), ("root", str(roots[1]))], 400),
            ):
                assert (await client.get(endpoint, params=query)).status == expected
            for root, expected in zip(roots[:4], (1003, 4, 0, None), strict=True):
                response = await client.get(endpoint, params={"root": str(root)})
                assert response.status == 200
                assert await response.json() == {"root": str(root), "projects": expected}
            choice = "/supervisor/projects/unassigned-decoy/installation"
            assert (await (await client.get(choice)).json())["root"] == str(roots[0])
            ownership = {
                name: (libraries[0] / name).stat().st_ino
                for name in ("records-format.lock", "records-lifetime.lock")
            }
            for response in await asyncio.gather(*(client.get(choice) for _ in range(5))):
                assert response.status == 200
                assert (await response.json())["root"] == str(roots[0])
            assert {
                name: (libraries[0] / name).stat().st_ino
                for name in ("records-format.lock", "records-lifetime.lock")
            } == ownership
            assert not list(libraries[0].glob("helper-*.lock"))
            assert helper_holds(libraries[0] / "records-lifetime.lock")
            rows = (await (await client.get("/supervisor/installations")).json())["installations"]
            locator = next(row["locator"] for row in rows if row["root"] == str(roots[2]))
            changed = await client.put(choice, json={"locator": locator, "revision": 1})
            assert changed.status == 200
            saved = await changed.json()
            assert saved["project"]["environment"] == {
                "id": "c" * 32,
                "lastSnapshot": None,
                "lastRunAt": None,
            }
            assert saved["root"] == str(roots[2])
            assert saved["locator"] == locator
            assert (await (await client.get(choice)).json())["root"] == str(roots[2])
            signer = Ed25519PrivateKey.generate()
            protected = create_home_app(
                Home(installations=lambda: frozenset(roots)), frontend=None, library=libraries[0]
            )
            install_auth(protected, forwarded_by=signer.public_key().public_bytes_raw())
            async with TestClient(TestServer(protected)) as remote:
                for method, capabilities in (
                    ("GET", frozenset()),
                    ("PUT", frozenset({"assets:read"})),
                ):
                    denied = await remote.request(
                        method,
                        choice,
                        json={"locator": locator, "revision": 2},
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                Principal("person", {"local": capabilities}),
                                method=method,
                                target=choice,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            ),
                        },
                    )
                    assert denied.status == 403, await denied.text()
                    assert (await denied.json())["error"] == "capability-required"
                for details in (False, True, False):
                    response = await remote.get(
                        choice,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                Principal(
                                    "person",
                                    {"local": frozenset({"assets:read"})},
                                    machine_permissions=frozenset(
                                        {"see-machine-details"} if details else set()
                                    ),
                                ),
                                method="GET",
                                target=choice,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            ),
                        },
                    )
                    assert response.status == 200, await response.text()
                    selected = await response.json()
                    assert selected["locator"] == locator
                    if details:
                        assert selected["root"] == str(roots[2])
                        assert selected["project"]["filesFolder"] == str(
                            libraries[0] / "project-files"
                        )
                    else:
                        assert str(tmp_path) not in json.dumps(selected)
                        assert "root" not in selected
                        assert "filesFolder" not in selected["project"]
                        assert selected["folderName"] == "zero"
                written = await remote.put(
                    choice,
                    json={"locator": locator, "revision": 2},
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            Principal("person", {"local": frozenset({"assets:write"})}),
                            method="PUT",
                            target=choice,
                            local_to_machine=False,
                            machine_access_enabled=True,
                        ),
                    },
                )
                assert written.status == 200, await written.text()
                updated = await written.json()
                assert updated["project"]["revision"] == 3
                assert updated["locator"] == locator and updated["folderName"] == "zero"
                assert "root" not in updated and str(tmp_path) not in json.dumps(updated)
            assert (
                await client.put(choice, json={"root": str(roots[0]), "revision": 1})
            ).status == 409
            assert (
                await client.put(choice, json={"root": str(roots[1]), "revision": 2})
            ).status == 400
            for root, expected in ((roots[0], 1002), (roots[2], 1)):
                response = await client.get(endpoint, params={"root": str(root)})
                assert await response.json() == {"root": str(root), "projects": expected}
            assert not (roots[3] / "environment-id").exists()
            missing = await client.get(endpoint, params={"root": str(roots[4])})
            assert missing.status == 503
            assert (await missing.json())["error"] == "usage-unavailable"
            assert not (tmp_path / "absent-library").exists()
            # Close/checkpoint first; a valid live WAL can answer despite damage
            # to the main file, which would not be an unreadable-library fixture.
            await asyncio.to_thread(home.readers.retire)
            with closing(sqlite3.connect(libraries[1] / "records.sqlite")) as database:
                database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            (libraries[1] / "records.sqlite").write_bytes(b"not a SQLite database")
            unreadable = await client.get(endpoint, params={"root": str(roots[1])})
            assert unreadable.status == 503
            assert (await unreadable.json())["error"] == "usage-unavailable"
            (roots[0] / "environment-id").write_text("invalid")
            assert (await client.get(endpoint, params={"root": str(roots[0])})).status == 503
            status = await (await client.get("/supervisor/status")).json()
            assert status["state"] == "stopped" and "open" not in status
        finally:
            await client.close()

    run_scenario(scenario())


def test_saved_projects_follow_their_installation_through_update_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from dinkster_library import LibraryClient
    from dinkster_supervisor.environment_stores import (
        installation_roots,
        register_installation,
        store_installations,
        store_projects,
    )
    from test_environment_cli import _run

    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    library, store = tmp_path / "library", tmp_path / "store"
    old, new, independent = (tmp_path / name for name in ("old", "new", "independent"))
    for root, identity in ((old, "a" * 32), (new, "b" * 32), (independent, "c" * 32)):
        root.mkdir()
        (root / "environment-id").write_text(identity)
        (root / "environment.json").write_text(json.dumps({"libraryRoot": str(library)}))
        (root / "store").write_text(str(store))
    store.mkdir()
    (store / "projects.json").write_text(
        json.dumps(
            {"format": "dinkster.store/1", "projects": list(map(str, (old, new, independent)))}
        )
    )
    pointer = tmp_path / "current"
    symlink_or_skip(pointer, old, target_is_directory=True)
    register_installation(store, pointer, [old, new])
    with LibraryClient(library) as helper:
        for project, identity in (
            ("default", "a" * 32),
            ("new-project", "b" * 32),
            ("independent-project", "c" * 32),
            ("missing-project", "d" * 32),
        ):
            helper.call("projects.register", id=project)
            helper.call(
                "projects.patch", id=project, revision=1, patch={"environment": {"id": identity}}
            )

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset(installation_roots(store)))
        async with TestClient(
            TestServer(create_home_app(home, frontend=None, library=library))
        ) as client:
            for active in (old, new, old):
                replacement = tmp_path / "next"
                symlink_or_skip(replacement, active, target_is_directory=True)
                replacement.replace(pointer)
                listed = await (await client.get("/supervisor/installations")).json()
                assert {row["root"] for row in listed["installations"]} == {
                    str(active),
                    str(independent),
                }
                for project, expected, identity in (
                    ("default", active, "a" * 32),
                    ("new-project", active, "b" * 32),
                    ("independent-project", independent, "c" * 32),
                    ("missing-project", None, "d" * 32),
                ):
                    response = await client.get(f"/supervisor/projects/{project}/installation")
                    assert response.status == 200
                    choice = await response.json()
                    assert choice["root"] == (str(expected) if expected is not None else None)
                    assert choice["project"]["environment"]["id"] == identity
                    assert choice["project"]["revision"] == 2
                for root, count in ((active, 2), (independent, 1)):
                    response = await client.get(
                        "/supervisor/installations/usage", params={"root": str(root)}
                    )
                    assert response.status == 200
                    assert (await response.json())["projects"] == count
            (new / "environment-id").write_text("f" * 32)
            register_installation(store, pointer, [old, new])
            response = await client.get("/supervisor/projects/new-project/installation")
            assert response.status == 200
            assert (await response.json())["root"] == str(old)
            shutil.rmtree(new)
            for _ in range(2):
                code, result = _run(
                    old,
                    "installation",
                    "--current",
                    str(pointer),
                    "--prune-missing-under",
                    str(tmp_path),
                    "--yes",
                )
                assert code == 0, result
                assert set(store_projects(store)) == {str(old), str(independent)}
                assert store_installations(store)[str(pointer)] == [str(old)]
                response = await client.get("/supervisor/projects/new-project/installation")
                assert response.status == 200
                choice = await response.json()
                assert choice["root"] == str(old)
                assert choice["project"]["environment"]["id"] == "b" * 32
                assert choice["project"]["revision"] == 2

            # A different environment at the old pathname is an independent installation.
            new.mkdir()
            (new / "environment-id").write_text("e" * 32)
            (new / "environment.json").write_text(json.dumps({"libraryRoot": str(library)}))
            (new / "store").write_text(str(store))
            (store / "projects.json").write_text(
                json.dumps(
                    {
                        "format": "dinkster.store/1",
                        "projects": list(map(str, (old, new, independent))),
                    }
                )
            )
            with LibraryClient(library) as helper:
                helper.call("projects.register", id="reused-project")
                helper.call(
                    "projects.patch",
                    id="reused-project",
                    revision=1,
                    patch={"environment": {"id": "e" * 32}},
                )
            response = await client.get("/supervisor/projects/new-project/installation")
            assert response.status == 200
            assert (await response.json())["root"] == str(old)
            response = await client.get("/supervisor/projects/reused-project/installation")
            assert response.status == 200
            assert (await response.json())["root"] == str(new)

    run_scenario(scenario())


def test_installation_history_reads_recorded_entries_without_retained_builds(
    tmp_path: Path,
) -> None:
    import shutil

    from dinkster_supervisor.environment_history import prepare_entry, publish_entry
    from test_environment_state import _generation

    root, empty = tmp_path / "nightly", tmp_path / "empty"
    empty.mkdir()
    for number, version in ((1, "0.3.1"), (2, "0.4.2")):
        manifest = _generation(root, number)
        generation = manifest.parent
        record = json.loads(manifest.read_text())
        record["engine"]["version"] = version
        manifest.write_text(json.dumps(record))
        publish_entry(
            root,
            prepare_entry(
                root,
                generation,
                operation=str(number),
                reason="setup" if number == 1 else "update",
            ),
        )
    (root / "current").write_text("2\n")
    shutil.rmtree(root / "builds")
    before = {
        str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({root.resolve(), empty.resolve()}))
        client = TestClient(TestServer(create_home_app(home, frontend=None)))
        await client.start_server()
        try:
            endpoint = "/supervisor/installations/history"
            for query, expected in (
                ({}, 400),
                ({"root": "relative"}, 400),
                ({"root": str(tmp_path / "unregistered")}, 404),
                ({"root": str(root), "generation": "1"}, 400),
                ([("root", str(root)), ("root", str(empty))], 400),
            ):
                assert (await client.get(endpoint, params=query)).status == expected
            response = await client.get(endpoint, params={"root": str(root)})
            assert response.status == 200
            body = await response.json()
            assert body["root"] == str(root.resolve()) and body["current"] == 2
            assert [entry["id"] for entry in body["history"]] == [1, 2]
            assert [entry["snapshot"]["engine"]["version"] for entry in body["history"]] == [
                "0.3.1",
                "0.4.2",
            ]
            assert [entry["reason"] for entry in body["history"]] == ["setup", "update"]
            assert all("buildKind" not in entry for entry in body["history"])
            known_empty = await (await client.get(endpoint, params={"root": str(empty)})).json()
            assert known_empty == {"root": str(empty.resolve()), "current": None, "history": []}
            (empty / "history").write_text("not a directory")
            unavailable = await client.get(endpoint, params={"root": str(empty)})
            assert unavailable.status == 503
            assert (await unavailable.json())["error"] == "history-unavailable"
            assert (empty / "history").read_text() == "not a directory"
            (empty / "history").unlink()
            empty.rmdir()
            assert (await client.get(endpoint, params={"root": str(empty)})).status == 503
            assert not empty.exists()
            assert {
                str(path.relative_to(root)): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            } == before
            (root / "history" / "00000000000000000001.json").write_text("broken history")
            unavailable = await client.get(endpoint, params={"root": str(root)})
            assert unavailable.status == 503
            assert (await unavailable.json())["error"] == "history-unavailable"
            status = await (await client.get("/supervisor/status")).json()
            assert status["state"] == "stopped" and "open" not in status
        finally:
            await client.close()

    run_scenario(scenario())


def test_installation_frontend_address_serves_the_open_installations_own_frontend(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        from dinkster_supervisor.home import Frontends
        from dinkster_supervisor.home_frontend import FrontendSource

        shared = make_frontend(tmp_path / "shared")
        (shared / "index.html").write_text("<title>shared</title>")
        bundle = make_frontend(tmp_path / "bundle")
        (bundle / "index.html").write_text("<title>bundle</title>")
        folder = make_frontend(tmp_path / "folder")
        (folder / "index.html").write_text("<title>folder</title>")
        # An installed bundle can be reached through a link, as a site-packages folder can.
        linked = tmp_path / "bundle-link"
        symlink_or_skip(linked, bundle, target_is_directory=True)
        newer = make_frontend_installation(tmp_path / "newer", wire=2, bundle=linked)
        developed = make_frontend_installation(
            tmp_path / "developed", wire=1, bundle=bundle, development={"frontendRoot": str(folder)}
        )
        engine = TestServer(make_engine("engine"))
        await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine.make_url("")).rstrip("/")

        home = Home(
            installations=lambda: frozenset({newer, developed}), start=start, watch_interval=0.02
        )
        frontends = Frontends(FrontendSource("folder", str(shared)), "http://127.0.0.1:1")
        main = TestClient(TestServer(create_home_app(home, frontend=frontends)))
        own = TestClient(TestServer(create_home_app(home, frontend=frontends, installation=True)))
        await main.start_server()
        await own.start_server()
        try:
            assert (await own.get("/")).status == 503
            status = await (await own.get("/supervisor/status")).json()
            assert status["installationFrontend"] == "http://127.0.0.1:1"
            assert status["frontend"] == str(shared) and status["frontendKind"] == "folder"

            await main.post("/supervisor/engine", json={"root": str(developed)})
            await wait_for(main, lambda s: s["state"] == "ready")
            assert "<title>folder</title>" in await (await own.get("/")).text()
            assert "<title>shared</title>" in await (await main.get("/")).text()
            assert await (await own.get("/api/nodes")).json() == {"engine": "engine"}

            await main.post("/supervisor/engine", json={"root": str(newer)})
            await wait_for(main, lambda s: s["open"]["root"] == str(newer))
            assert "<title>bundle</title>" in await (await own.get("/")).text()
            script = await own.get("/assets/index-abc.js")
            assert script.headers["Content-Type"].startswith("text/javascript")
        finally:
            await main.close()
            await own.close()
            await engine.close()

    run_scenario(scenario())


def test_an_installation_frontend_port_that_is_an_engine_port_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dinkster_supervisor import home

    monkeypatch.setattr(home, "engine_ports", lambda: {3639: Path("/installations/nightly")})
    with pytest.raises(SystemExit) as refused:
        home.main(["--port", "3700", "--installation-frontend-port", "3639"])
    assert refused.value.code == 2
    assert f"3639 is the engine port of {Path('/installations/nightly')}" in capsys.readouterr().err


def test_development_frontend_serves_everything_but_the_engine(tmp_path: Path) -> None:
    from dinkster_supervisor.home import Frontends, shared_frontend

    with pytest.raises(RuntimeError, match="allow-frontend-dev-remote"):
        shared_frontend(None, "http://192.0.2.7:5199")
    assert shared_frontend(None, "http://192.0.2.7:5199/", allow_remote=True) is not None

    async def scenario() -> None:
        dev = web.Application()

        async def page(request: web.Request) -> web.StreamResponse:
            if request.headers.get("Upgrade", "").lower() == "websocket":
                ws = web.WebSocketResponse(protocols=("vite-hmr",))
                await ws.prepare(request)
                await ws.send_str("connected")
                async for message in ws:
                    await ws.send_str("echo " + message.data)
                return ws
            return web.Response(text=f"dev {request.path_qs}", content_type="text/html")

        dev.router.add_route("*", "/{tail:.*}", page)
        server = TestServer(dev)
        await server.start_server()
        engine = TestServer(make_engine("engine"))
        await engine.start_server()

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            return str(engine.make_url("")).rstrip("/")

        root = (tmp_path / "installation").resolve()
        home = Home(installations=lambda: frozenset({root}), start=start, watch_interval=0.02)
        source = shared_frontend(None, str(server.make_url("")))
        client = TestClient(TestServer(create_home_app(home, frontend=Frontends(source))))
        await client.start_server()
        try:
            assert await (await client.get("/")).text() == "dev /"
            assert await (await client.get("/src/main.tsx?t=1")).text() == "dev /src/main.tsx?t=1"
            # Engine paths never reach the development server.
            assert (await client.get("/api/nodes")).status == 503
            await client.post("/supervisor/engine", json={"root": str(root)})
            await wait_for(client, lambda s: s["state"] == "ready")
            assert await (await client.get("/api/nodes")).json() == {"engine": "engine"}
            status = await (await client.get("/supervisor/status")).json()
            assert status["frontendKind"] == "dev"

            reload = await client.ws_connect("/", protocols=("vite-hmr",))
            assert reload.protocol == "vite-hmr"
            assert (await reload.receive(timeout=5)).data == "connected"
            await reload.send_str("ping")
            assert (await reload.receive(timeout=5)).data == "echo ping"
            await reload.close()
        finally:
            await client.close()
            await engine.close()
            await server.close()

    run_scenario(scenario())


def recorded_table(snapshot: str) -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "dinkster": {"version": "1.2.3", "schemaWire": 2},
        "packs": {
            "core": {"displayName": "Core"},
            "kept": {"displayName": "Kept", "artifactDigest": "sha256:aa"},
            "removed": {"displayName": "Removed", "artifactDigest": "sha256:bb"},
            "live": {"displayName": "Live", "source": "local-build:/work/live"},
        },
        "nodes": {
            "core.Note": {"pack": "core", "signature": "n"},
            "kept.Load": {"pack": "kept", "signature": "old"},
            "removed.Gone": {"pack": "removed", "signature": "g"},
            "live.Edit": {"pack": "live", "signature": "l"},
        },
        "typeOwners": {},
        "recordedAt": 1_700_000_000_000,
        "snapshot": snapshot,
    }


def make_installation(root: Path, current: int, record: dict[str, object] | None) -> Path:
    (root / "node-tables").mkdir(parents=True)
    (root / "current").write_text(f"{current}\n")
    if record is not None:
        (root / "node-tables" / "main.json").write_text(json.dumps(record))
    return root.resolve()


@pytest.mark.parametrize("machine_access", [False, True])
def test_provisional_nodes_serve_the_last_recorded_table_whatever_the_engine_state(
    tmp_path: Path,
    machine_access: bool,
) -> None:
    from dinkster_security.auth import Principal, StaticBearerAuthenticator
    from dinkster_security.machine_access import MachineAccessPolicy

    async def scenario() -> None:
        recorded = make_installation(tmp_path / "recorded", 2, recorded_table("2"))
        empty = make_installation(tmp_path / "empty", 1, None)
        known = {"roots": frozenset({recorded})}

        async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
            raise RuntimeError("the engine does not start")

        home = Home(installations=lambda: known["roots"], default_root=recorded, start=start)
        policy = MachineAccessPolicy(level="locked") if machine_access else None
        client = TestClient(
            TestServer(
                create_home_app(
                    home,
                    frontend=None,
                    authenticator=StaticBearerAuthenticator({"reader": Principal("reader", {})})
                    if machine_access
                    else None,
                    machine_access=policy,
                )
            ),
            headers={"Authorization": "Bearer reader"} if machine_access else {},
        )
        await client.start_server()
        try:
            # Nothing is open: the installation restart would open answers.
            answer = await client.get("/api/nodes/provisional")
            assert answer.status == 200
            table = await answer.json()
            expected = recorded_table("2")
            if machine_access:
                cast("dict[str, dict[str, object]]", expected["packs"])["live"].pop("source")
            assert table == {**expected, "provisional": True}
            assert "epoch" not in table
            if policy is not None:
                for details in (False, True, False):
                    policy.level = "open" if details else "locked"
                    response = await client.get("/api/nodes/provisional")
                    assert response.status == 200
                    visible = await response.json()
                    expected = recorded_table("2")
                    if not details:
                        cast("dict[str, dict[str, object]]", expected["packs"])["live"].pop(
                            "source"
                        )
                    assert visible == {**expected, "provisional": True}
                assert json.loads((recorded / "node-tables" / "main.json").read_text()) == (
                    recorded_table("2")
                )
            # /api/nodes stays the engine's own.
            assert (await client.get("/api/nodes")).status == 503

            # An open engine that failed to start still has its last record served.
            if policy is not None:
                policy.level = "this-computer-only"
            await client.post("/supervisor/engine", json={"root": str(recorded)})
            await wait_for(client, lambda s: s["state"] == "failed")
            assert (await (await client.get("/api/nodes/provisional")).json())["provisional"]

            # An installation that never recorded a table answers 404.
            known["roots"] = frozenset({recorded, empty})
            await client.post("/supervisor/engine", json={"root": str(empty)})
            missing = await client.get("/api/nodes/provisional")
            assert missing.status == 404
            assert (await missing.json())["error"] == "no-node-table"
        finally:
            await client.close()

    run_scenario(scenario())


def test_provisional_nodes_from_an_older_snapshot_take_the_current_catalogs(
    tmp_path: Path,
) -> None:
    root = make_installation(tmp_path / "installation", 3, recorded_table("2"))
    # The current snapshot's sealed catalogs, as its interpreter reads them.
    (root / "node-tables" / "catalogs-3.json").write_text(
        json.dumps(
            {
                "packs": ["added", "kept"],
                "nodes": {
                    "kept.Load": {"pack": "kept", "signature": "new"},
                    "added.Make": {"pack": "added", "signature": "m"},
                },
            }
        )
    )

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({root}), default_root=root)
        client = TestClient(TestServer(create_home_app(home, frontend=None)))
        await client.start_server()
        try:
            table = await (await client.get("/api/nodes/provisional")).json()
        finally:
            await client.close()
        assert table["provisional"] is True
        assert table["nodes"] == {
            "core.Note": {"pack": "core", "signature": "n"},
            "live.Edit": {"pack": "live", "signature": "l"},
            "kept.Load": {"pack": "kept", "signature": "new"},
            "added.Make": {"pack": "added", "signature": "m"},
        }
        assert set(table["packs"]) == {"core", "kept", "live", "added"}

    run_scenario(scenario())


def test_provisional_nodes_read_the_current_snapshots_catalogs_in_its_interpreter(
    tmp_path: Path,
) -> None:
    from test_environment_runtime import make_generation

    root = make_installation(tmp_path / "installation", 2, recorded_table("1"))
    make_generation(root, 2, fake_serve=False)
    (root / "builds/2/dinkster.lock").write_text('{"format":"dinkster.lock/1","packs":[]}\n')

    async def scenario() -> dict[str, object]:
        home = Home(installations=lambda: frozenset({root}), default_root=root)
        client = TestClient(TestServer(create_home_app(home, frontend=None)))
        await client.start_server()
        try:
            return await (await client.get("/api/nodes/provisional")).json()
        finally:
            await client.close()

    table = run_scenario(scenario())
    # The new snapshot installs no artifact packs: theirs leave, the rest stays.
    assert table["nodes"] == {
        "core.Note": {"pack": "core", "signature": "n"},
        "live.Edit": {"pack": "live", "signature": "l"},
    }
    kept = json.loads((root / "node-tables/catalogs-2.json").read_text())
    assert kept == {"packs": [], "nodes": {}}


def test_provisional_nodes_for_a_project_come_from_its_installation(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient

    library = tmp_path / "z-local-library"
    library.mkdir()
    roots = {}
    for name, environment in (
        ("default", "a" * 32),
        ("film", "b" * 32),
        ("foreign", "c" * 32),
    ):
        root = make_installation(tmp_path / name, 1, {**recorded_table("1"), "nodes": {name: {}}})
        (root / "environment-id").write_text(environment + "\n")
        selected_library = library if name != "foreign" else tmp_path / "a-foreign-library"
        (root / "environment.json").write_text(json.dumps({"libraryRoot": str(selected_library)}))
        roots[name] = root
    with LibraryClient(tmp_path / "a-foreign-library") as helper:
        helper.call("projects.register", id="default")
        helper.call(
            "projects.patch", id="default", revision=1, patch={"environment": {"id": "c" * 32}}
        )
    with LibraryClient(library) as helper:
        for project, identity in (
            ("default", "a" * 32),
            ("film", "b" * 32),
            ("foreign", "c" * 32),
        ):
            helper.call("projects.register", id=project)
            helper.call(
                "projects.patch", id=project, revision=1, patch={"environment": {"id": identity}}
            )

    async def scenario() -> list[object]:
        home = Home(installations=lambda: frozenset(roots.values()), default_root=roots["default"])
        client = TestClient(TestServer(create_home_app(home, frontend=None, library=library)))
        await client.start_server()
        try:
            choice = await client.get("/supervisor/projects/foreign/installation")
            assert choice.status == 200
            assert (await choice.json())["root"] is None
            choice = await client.get("/supervisor/projects/default/installation")
            assert choice.status == 200
            assert (await choice.json())["root"] == str(roots["default"])
            return [
                (await (await client.get(path)).json())["nodes"]
                for path in (
                    "/api/nodes/provisional?project=film",
                    "/api/nodes/provisional?project=default",
                    "/api/nodes/provisional?project=unknown",
                    "/api/nodes/provisional?project=foreign",
                    "/api/nodes/provisional",
                )
            ]
        finally:
            await client.close()

    # A project not in the library falls back to the default installation.
    assert run_scenario(scenario()) == [
        {"film": {}},
        {"default": {}},
        {"default": {}},
        {"default": {}},
        {"default": {}},
    ]


def test_library_pause_status_cli_wait_and_disconnected_write_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import LibraryClient, LibraryError
    from dinkster_library._helper_locks import Coordination
    from dinkster_supervisor.environment_state import Journal, writer_lock
    from dinkster_supervisor.home import LIBRARY_KEY

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    root = tmp_path / "install"
    library = root / "dinkster-library"
    root.mkdir()
    (root / "environment.json").write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "channel": "nightly",
                "variant": "linux-cpu",
                "mirrors": ["https://releases.dinkster.org"],
                "packageIndex": None,
                "port": 3639,
                "libraryRoot": str(library),
            }
        )
    )
    (root / "environment-id").write_text("a" * 32)
    with LibraryClient(library) as helper:
        helper.call("projects.register", id="saved", name="Saved")

    # CLI wait notice prints once to stderr during update and keeps stdout pure JSON.
    coordination = Coordination(library)
    with coordination.maintenance("update"):
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dinkster_supervisor.environment",
                "--root",
                str(root),
                "library-list",
                "projects",
                "--json",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stderr is not None
        first_line = proc.stderr.readline()
    stdout, rest_err = proc.communicate(timeout=15)
    assert proc.returncode == 0
    assert first_line + rest_err == "Waiting for the library update to finish...\n"
    assert any(item["id"] == "saved" for item in json.loads(stdout)["library"]["items"])

    # CLI wait notice during an active move continues automatically once rolled back.
    target = tmp_path / "moved"
    target_library = target / "dinkster-library"
    target_library.mkdir(parents=True)
    journal_path = root / "journal" / "move.json"
    move_meta = {
        "journal": str(journal_path),
        "transaction": "b" * 32,
        "sourceLibrary": str(library),
        "targetLibrary": str(target_library),
        "sourceLibraryIdentity": [library.stat().st_dev, library.stat().st_ino],
        "targetLibraryIdentity": [target_library.stat().st_dev, target_library.stat().st_ino],
    }
    Journal(
        "move",
        1,
        1,
        "building",
        relocation={
            "sourceRoot": str(root),
            "targetRoot": str(target),
            "sourceStore": str(tmp_path / "store"),
            "targetStore": str(tmp_path / "store"),
            **{k: v for k, v in move_meta.items() if k != "journal"},
        },
    ).write(journal_path)
    with writer_lock(root):
        with coordination.gate:
            coordination.publish("moving", move=move_meta)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dinkster_supervisor.environment",
                "--root",
                str(root),
                "library-list",
                "projects",
                "--json",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stderr is not None
        first_line = proc.stderr.readline()
        Journal(
            "move",
            1,
            1,
            "rolled-back",
            relocation={
                "sourceRoot": str(root),
                "targetRoot": str(target),
                "sourceStore": str(tmp_path / "store"),
                "targetStore": str(tmp_path / "store"),
                "rollbackComplete": True,
                **{k: v for k, v in move_meta.items() if k != "journal"},
            },
        ).write(journal_path)
        with coordination.gate:
            coordination.publish("ordinary", move=move_meta)
    stdout, rest_err = proc.communicate(timeout=15)
    assert proc.returncode == 0
    assert first_line + rest_err == "Waiting for the library move to finish...\n"
    assert any(item["id"] == "saved" for item in json.loads(stdout)["library"]["items"])

    # Admission-blocked and drain-blocked updates report exact busy-start refusal,
    # while ordinary reads waiting on a live update name the library update without
    # claiming nothing was changed, and warm readers never lock records-format.lock.
    import time

    from dinkster_library._helper_locks import NativeLock
    from dinkster_library._records import Records

    warm_records = Records(library)
    try:
        with NativeLock(library / "records-format.lock"):
            assert warm_records.needs_drain() is False
            with pytest.raises(LibraryError) as blocked_admission:
                with Coordination(library, deadline=time.monotonic() + 0.05).maintenance("update"):
                    pass
            assert str(blocked_admission.value) == (
                "Library update did not start: it is still in use. Nothing was changed."
            )
        # Drain-blocked update emits one CLI wait line when DINKSTER_LIBRARY_WAIT_NOTICE=1,
        # stays silent without it, and restores ordinary state on records-format.lock.
        import io
        from contextlib import redirect_stderr

        captured = io.StringIO()
        with redirect_stderr(captured), pytest.raises(LibraryError) as blocked_drain:
            with Coordination(
                library,
                environment={"DINKSTER_LIBRARY_WAIT_NOTICE": "1"},
                deadline=time.monotonic() + 0.05,
            ).maintenance("update"):
                pass
        assert captured.getvalue() == "Waiting for the library update to finish...\n"
        assert str(blocked_drain.value) == (
            "Library update did not start: it is still in use. Nothing was changed."
        )
        silent = io.StringIO()
        with redirect_stderr(silent), pytest.raises(LibraryError):
            with Coordination(
                library, environment={}, deadline=time.monotonic() + 0.05
            ).maintenance("migration"):
                pass
        assert silent.getvalue() == ""
    finally:
        warm_records.close()
    with LibraryClient(library) as after_blocked_drain:
        assert after_blocked_drain.call("projects.get", id="saved")["project"] is not None
    with Coordination(library).maintenance("update"):
        with pytest.raises(LibraryError) as blocked_read:
            with Coordination(library, deadline=time.monotonic() + 0.05).admission():
                pass
        assert str(blocked_read.value) == "The library is still in use by the library update."

    # Home /supervisor/status exposes libraryPause and write loss returns exact non-replay message.
    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({root.resolve()}), default_root=root.resolve())
        app = create_home_app(home, frontend=None, library=library)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            assert "libraryPause" not in await (await client.get("/supervisor/status")).json()
            # Warm up HomeLibrary helper, then kill it mid-write simulation (before PATCH).
            assert (await client.get("/api/projects/saved")).status == 200
            shared = app[LIBRARY_KEY]
            assert shared is not None and shared._client is not None
            shared._client.sync._process.kill()
            shared._client.sync._process.wait(timeout=5)
            failed = await client.patch(
                "/api/projects/saved", json={"revision": 1, "patch": {"name": "Uncertain"}}
            )
            assert failed.status == 503
            payload = await failed.json()
            assert payload["code"] == "disconnected"
            assert payload["error"] == (
                "Lost the library connection. Your last change may have saved; "
                "check it before trying again."
            )
            # Reconnects on the next request without replaying the failed write.
            reconnected = await (await client.get("/api/projects/saved")).json()
            assert reconnected["project"]["name"] == "Saved"
            await shared.close()

            home.link.state = "starting"
            with Coordination(library).maintenance("migration"):
                status = await (await client.get("/supervisor/status")).json()
                assert status["libraryPause"] == "updating"
                assert status["detail"] == "Updating library..."
            home.link.state = "stopped"

            # Incomplete unheld move exposes LibraryError code on /supervisor/installations/usage.
            Journal(
                "move",
                1,
                1,
                "building",
                relocation={
                    "sourceRoot": str(root),
                    "targetRoot": str(target),
                    "sourceStore": str(tmp_path / "store"),
                    "targetStore": str(tmp_path / "store"),
                    **{k: v for k, v in move_meta.items() if k != "journal"},
                },
            ).write(journal_path)
            with coordination.gate:
                coordination.publish("moving", move=move_meta)
            usage = await client.get(f"/supervisor/installations/usage?root={root.resolve()}")
            assert usage.status == 503
            usage_payload = await usage.json()
            assert usage_payload["code"] == "recovery"
            assert "It must be recovered first." in usage_payload["message"]
        finally:
            await client.close()

    run_scenario(scenario())

    # Plain and JSON CLI failures emit diagnostics only on stderr (plain stdout stays empty).
    for extra in ((), ("--json",)):
        crashed_cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "dinkster_supervisor.environment",
                "--root",
                str(root),
                "library-list",
                "projects",
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert crashed_cli.returncode == 1
        assert "It must be recovered first." in crashed_cli.stderr
        if extra:
            assert "It must be recovered first." in json.loads(crashed_cli.stdout)["error"]
        else:
            assert crashed_cli.stdout == ""

    # Running-engine Home project folder route preserves upstream LibraryError code.
    Journal(
        "move",
        1,
        1,
        "rolled-back",
        relocation={
            "sourceRoot": str(root),
            "targetRoot": str(target),
            "sourceStore": str(tmp_path / "store"),
            "targetStore": str(tmp_path / "store"),
            "rollbackComplete": True,
            **{k: v for k, v in move_meta.items() if k != "journal"},
        },
    ).write(journal_path)
    with coordination.gate:
        coordination.publish("ordinary", move=move_meta)

    async def folder_scenario() -> None:
        import contextlib

        from dinkster_server.projects import add_project_routes

        engine_app = create_app(make_execution_engine, SCHEMAS)
        add_project_routes(engine_app, library, engine_version="0.0.20")

        async def opener(_path: Path) -> None:
            raise AssertionError("must not open folder on library error")

        home = Home(installations=frozenset)
        async with TestClient(TestServer(engine_app)) as engine:
            home.link.state = "ready"
            home.link.base_url = str(engine.make_url("")).rstrip("/")
            running_task = asyncio.create_task(asyncio.sleep(3600))
            home._task = running_task
            app = create_home_app(home, frontend=None, library=library, open_folder=opener)
            async with TestClient(TestServer(app)) as client:
                Journal(
                    "move",
                    1,
                    1,
                    "building",
                    relocation={
                        "sourceRoot": str(root),
                        "targetRoot": str(target),
                        "sourceStore": str(tmp_path / "store"),
                        "targetStore": str(tmp_path / "store"),
                        **{k: v for k, v in move_meta.items() if k != "journal"},
                    },
                ).write(journal_path)
                with coordination.gate:
                    coordination.publish("moving", move=move_meta)
                folder_resp = await client.post("/supervisor/projects/saved/folder")
                folder_body = await folder_resp.json()
                assert folder_resp.status == 503
                assert folder_body["code"] == "recovery"
                assert "It must be recovered first." in folder_body["message"]
            running_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await running_task

    run_scenario(folder_scenario())

    # Retired path on CLI fails with exact moved message and nonzero exit in plain and JSON modes.
    Journal(
        "move",
        1,
        1,
        "complete",
        relocation={
            "sourceRoot": str(root.resolve()),
            "targetRoot": str(target.resolve()),
            "sourceStore": str(tmp_path / "store"),
            "targetStore": str(tmp_path / "store"),
            **{k: v for k, v in move_meta.items() if k != "journal"},
        },
    ).write(journal_path)
    with coordination.gate:
        coordination.publish("retired", move=move_meta, target=str(target_library))
    expected_moved = f"This library moved to {target_library}. Use that path instead."
    with pytest.raises(LibraryError) as moved_err:
        LibraryClient(library)
    assert str(moved_err.value) == expected_moved
    for extra in ((), ("--json",)):
        moved_cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "dinkster_supervisor.environment",
                "--root",
                str(root.resolve()),
                "library-list",
                "projects",
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert moved_cli.returncode == 1
        assert moved_cli.stderr.strip() == expected_moved
        if extra:
            assert json.loads(moved_cli.stdout)["error"] == expected_moved
        else:
            assert moved_cli.stdout == ""


def test_start_managed_engine_adopts_starting_engine(tmp_path: Path) -> None:
    import os

    import dinkster_supervisor.home as home_module
    from test_environment_runtime import make_generation

    root = tmp_path / "inst"
    make_generation(root, fake_serve=False)
    (root / "environment.json").write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "channel": "nightly",
                "variant": "linux-cpu",
                "mirrors": [],
                "port": 3649,
                "libraryRoot": str(root / "library"),
            }
        ),
        encoding="utf-8",
    )
    runtime_dir = root / "runtime" / "1"
    runtime_dir.mkdir(parents=True)

    async def scenario() -> None:
        engine_state = {"value": "starting"}
        instance = "inst-starting"

        async def supervisor_status(_request: web.Request) -> web.Response:
            return web.json_response(
                {
                    "instance": instance,
                    "state": engine_state["value"],
                    "supervisor": {"pid": os.getpid()},
                }
            )

        engine_app = web.Application()
        engine_app.router.add_get("/supervisor/status", supervisor_status)
        async with TestServer(engine_app) as engine_server:
            engine_url = f"http://127.0.0.1:{engine_server.port}"
            (runtime_dir / "main.json").write_text(
                json.dumps(
                    {
                        "name": "main",
                        "generation": 1,
                        "port": engine_server.port,
                        "gpus": ["0"],
                        "instance": instance,
                        "shutdownToken": "tok",
                        "pid": os.getpid(),
                        "url": engine_url,
                        "state": "starting",
                    }
                ),
                encoding="utf-8",
            )
            home = Home(
                installations=lambda: frozenset({root}),
                start=home_module.start_managed_engine,
                watch_interval=0.05,
            )
            async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
                response = await client.post(
                    "/supervisor/engine", json={"root": str(root), "engine": "main"}
                )
                assert response.status == 200
                # Wait until Home adopts the starting engine's URL and confirm it never fails.
                deadline = asyncio.get_running_loop().time() + 5
                while not home.link.base_url and asyncio.get_running_loop().time() < deadline:
                    status = await (await client.get("/supervisor/status")).json()
                    assert status["state"] == "starting", status
                    await asyncio.sleep(0.05)
                assert home.link.base_url == engine_url
                for _ in range(4):
                    status = await (await client.get("/supervisor/status")).json()
                    assert status["state"] == "starting", status
                    await asyncio.sleep(0.05)

                engine_state["value"] = "ready"
                deadline = asyncio.get_running_loop().time() + 5
                while asyncio.get_running_loop().time() < deadline:
                    status = await (await client.get("/supervisor/status")).json()
                    assert status["state"] in {"starting", "ready"}, status
                    if status["state"] == "ready":
                        break
                    await asyncio.sleep(0.05)
                else:
                    raise AssertionError(
                        "Home did not become ready after adopted engine became ready"
                    )

                # Verify starting -> failed reports startup failure cleanly.
                engine_state["value"] = "starting"
                response = await client.post(
                    "/supervisor/engine", json={"root": str(root), "engine": "main"}
                )
                assert response.status == 200
                await asyncio.sleep(0.1)
                engine_state["value"] = "failed"
                deadline = asyncio.get_running_loop().time() + 5
                while asyncio.get_running_loop().time() < deadline:
                    status = await (await client.get("/supervisor/status")).json()
                    if status["state"] == "failed" and status.get("detail"):
                        assert status["detail"] == "engine failed while starting", status
                        break
                    await asyncio.sleep(0.05)
                else:
                    raise AssertionError(
                        "Home did not report failed when adopted starting engine failed"
                    )

    run_scenario(scenario())
