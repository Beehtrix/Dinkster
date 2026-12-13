"""The station: multi-install management (see packages/dinkster-supervisor/README.md).

Every configured install gets its own public port speaking the exact
single-engine supervisor surface - bound the moment the station starts,
so a stopped install answers an honest 503, never a connection refusal -
and one management port lists and drives the fleet. The management
surface is tested with stub engine subprocesses (fast, deterministic);
the final test runs TWO REAL dinkster-serve engines over one shared content
store to prove the Comfy Desktop role end to end.
"""

from __future__ import annotations

import asyncio
import os
import socket
import sys
import textwrap
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_registry import Lockfile
from dinkster_supervisor import (
    IngressDef,
    InstallDef,
    start_station,
)
from dinkster_supervisor import supervisor as supervisor_module

import dinkster.installer as installer_module
from dinkster.installer import Installer, lock_local_pack
from tests.async_scenarios import run_scenario

# Ports below the kernel's ephemeral range (32768+) cannot be claimed by
# outgoing connections between this probe and the eventual server bind.
# The suite's eight workers reserve disjoint ranges before listeners bind.
_port_start = 21100 + 1000 * int(os.environ.get("PYTEST_XDIST_WORKER", "gw0").removeprefix("gw"))
_port_candidates = iter(range(_port_start, _port_start + 1000))


def free_port() -> int:
    for candidate in _port_candidates:
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return candidate
    raise RuntimeError("no free test port below the ephemeral range")


async def wait_for(predicate, timeout: float = 60.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        await asyncio.sleep(0.05)


# A stand-in engine that accepts the full station-injected argv
# and announces its held listener using the supervisor protocol.
STUB_ENGINE = textwrap.dedent(
    """
    import argparse
    import json
    import socket
    from pathlib import Path
    from aiohttp import web

    parser = argparse.ArgumentParser()
    parser.add_argument("--install-root", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--bound-endpoint", type=Path, required=True)
    args = parser.parse_args()
    listener = socket.create_server((args.host, args.port))
    pending = args.bound_endpoint.with_suffix(".tmp")
    pending.write_text(json.dumps({
        "format": "dinkster.bound-endpoint/1", "port": listener.getsockname()[1],
    }))
    pending.replace(args.bound_endpoint)

    async def health(request):
        return web.json_response({"ok": True})

    async def root(request):
        return web.json_response({"root": args.install_root})

    app = web.Application()
    app.router.add_get("/api/health", health)
    app.router.add_get("/api/root", root)
    web.run_app(app, sock=listener, print=None)
    """
)


def stub_install(tmp_path: Path, name: str, *, autostart: bool = False) -> InstallDef:
    script = tmp_path / "stub_engine.py"
    if not script.exists():
        script.write_text(STUB_ENGINE)
    root = tmp_path / f"root-{name}"
    root.mkdir(exist_ok=True)
    return InstallDef(
        name=name,
        root=root,
        port=free_port(),
        autostart=autostart,
        engine=(sys.executable, str(script)),
    )


@pytest.mark.parametrize("native_authority", [False, True])
def test_station_ports_bind_before_any_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_authority: bool
) -> None:
    """Every port answers from the first request: the management port
    narrates the fleet, each install port speaks the ordinary supervisor
    surface (honest 503, never a refusal), and the management port
    proxies NOTHING."""
    from dinkster_security.machine_access import MachineAccessPolicy

    home = tmp_path / "home"
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    if native_authority:
        MachineAccessPolicy.from_settings(home / "machine-access.sqlite3", level="locked")

    async def scenario() -> None:
        a = stub_install(tmp_path, "alpha")
        b = stub_install(tmp_path, "beta")
        management = free_port()
        ingress = IngressDef(free_port(), ("alpha", "beta"), "alpha", tmp_path / "leases.sqlite3")
        station = await start_station(
            (a, b),
            host="localhost",
            port=management,
            allow_hosts=("station.example",),
            ingress=ingress,
            native_authority=native_authority,
        )
        try:
            async with aiohttp.ClientSession() as session:
                if native_authority:
                    for port in (management, a.port, b.port, ingress.port):
                        response = await session.get(f"http://127.0.0.1:{port}/supervisor/status")
                        assert response.status == 403
                    for path in ("/supervisor/installs", "/supervisor/installs/alpha/start"):
                        response = await session.request(
                            "POST" if path.endswith("/start") else "GET",
                            f"http://127.0.0.1:{management}{path}",
                        )
                        assert response.status == 403
                    assert all(item.link.state == "stopped" for item in station.managed.values())
                    return
                for port in (management, a.port, b.port, ingress.port):
                    url = f"http://127.0.0.1:{port}/supervisor/status"
                    rejected = await session.get(url, headers={"Host": "untrusted.example"})
                    assert rejected.status == 421
                    for authority in ("LOCALHOST.", "Station.Example:3649"):
                        allowed = await session.get(url, headers={"Host": authority})
                        assert allowed.status == 200
                base = f"http://127.0.0.1:{management}"
                async with session.get(base + "/supervisor/status") as resp:
                    status = await resp.json()
                assert status == {
                    "protocol": 1,
                    "state": "ready",
                    "role": "station",
                    "installs": 2,
                }
                async with session.get(base + "/supervisor/installs") as resp:
                    listing = (await resp.json())["installs"]
                assert set(listing) == {"alpha", "beta"}
                assert listing["alpha"]["root"] == str(a.root)
                assert listing["alpha"]["port"] == a.port
                assert listing["alpha"]["autostart"] is False
                assert listing["alpha"]["status"]["state"] == "stopped"

                # install ports: supervisor surface, deliberately down
                for install in (a, b):
                    origin = f"http://127.0.0.1:{install.port}"
                    async with session.get(origin + "/supervisor/status") as resp:
                        assert (await resp.json())["state"] == "stopped"
                    async with session.get(origin + "/api/nodes") as resp:
                        assert resp.status == 503
                        assert (await resp.json())["error"] == "engine-not-ready"

                # the management port is not an engine port
                async with session.get(base + "/api/nodes") as resp:
                    assert resp.status == 404
                    assert (await resp.json())["error"] == "not-an-engine-port"
                async with session.get(base + "/supervisor/nonsense") as resp:
                    assert resp.status == 404
                    assert (await resp.json())["error"] == "unknown-supervisor-path"

                # unknown install and wrong-state transitions are crisp
                async with session.post(base + "/supervisor/installs/ghost/start") as resp:
                    assert resp.status == 404
                    assert (await resp.json())["error"] == "unknown-install"
                async with session.post(base + "/supervisor/installs/alpha/stop") as resp:
                    assert resp.status == 409
                    assert (await resp.json())["error"] == "not-running"
        finally:
            await station.close()

    run_scenario(scenario())


def test_station_start_stop_restart_lifecycle(tmp_path: Path) -> None:
    """Runtime control end to end against a real subprocess: start makes
    the install port proxy (with the right --install-root), duplicate
    start is a 409, stop returns the port to an honest 503, and restart
    from stopped starts cleanly again."""

    async def scenario() -> None:
        install = stub_install(tmp_path, "solo")
        management = free_port()
        station = await start_station((install,), port=management)
        try:
            async with aiohttp.ClientSession() as session:
                base = f"http://127.0.0.1:{management}"
                origin = f"http://127.0.0.1:{install.port}"
                route = base + "/supervisor/installs/solo"

                async with session.post(route + "/start") as resp:
                    assert resp.status == 200

                async def is_ready() -> bool:
                    async with session.get(origin + "/supervisor/status") as resp:
                        return (await resp.json())["state"] == "ready"

                async with asyncio.timeout(60):
                    while not await is_ready():
                        await asyncio.sleep(0.05)

                # the proxy is live and the engine got the configured root
                async with session.get(origin + "/api/root") as resp:
                    assert (await resp.json())["root"] == str(install.root)

                async with session.post(route + "/start") as resp:
                    assert resp.status == 409
                    assert (await resp.json())["error"] == "already-running"

                async with session.post(route + "/stop") as resp:
                    assert resp.status == 200
                    assert (await resp.json())["state"] == "stopped"
                async with session.get(origin + "/api/root") as resp:
                    assert resp.status == 503

                async with session.post(route + "/restart") as resp:
                    assert resp.status == 200
                async with asyncio.timeout(60):
                    while not await is_ready():
                        await asyncio.sleep(0.05)
        finally:
            await station.close()

    run_scenario(scenario())


@pytest.mark.parametrize("action", ["start", "stop", "restart", "supervisor-restart"])
def test_station_rechecks_queued_control_authority(tmp_path: Path, action: str) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy
    from dinkster_supervisor.station import ManagedInstall, create_station_app, engine_command
    from dinkster_supervisor.supervisor import EngineLink, EngineProcess, create_supervisor_app

    async def scenario() -> None:
        install = stub_install(tmp_path, "solo")
        link = EngineLink(state="stopped")
        engine = EngineProcess(engine_command(install, None), link, bound_endpoint=True)
        entry = ManagedInstall(install, link, engine, asyncio.Lock())
        policy = MachineAccessPolicy.from_settings(tmp_path / "machine.sqlite3")
        direct = action == "supervisor-restart"
        app = (
            create_supervisor_app(link, restart=engine.restart, machine_access=policy)
            if direct
            else create_station_app({"solo": entry}, machine_access=policy)
        )
        admitted = asyncio.Event()

        @web.middleware
        async def observe(
            request: web.Request,
            handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
        ) -> web.StreamResponse:
            if request.method == "POST":
                asyncio.get_running_loop().call_soon(admitted.set)
            return await handler(request)

        app.middlewares.append(observe)
        pending = None
        try:
            if action != "start":
                await engine.start()
                await wait_for(lambda: link.state == "ready")
            original = link.state
            async with TestClient(TestServer(app)) as client:
                path = (
                    "/supervisor/engine/restart"
                    if direct
                    else f"/supervisor/installs/solo/{action}"
                )
                key_id, token = policy.create_key("operator")
                lock = engine._lifecycle_lock if direct else entry.lock  # pyright: ignore[reportPrivateUsage]
                async with lock:
                    pending = asyncio.ensure_future(
                        client.post(path, headers={"Authorization": f"Bearer {token}"})
                    )
                    await asyncio.wait_for(admitted.wait(), timeout=5)
                    policy.revoke_key(key_id)
                refused = await asyncio.wait_for(pending, timeout=10)
                assert refused.status == 403
                if direct:
                    status = await (await client.get("/supervisor/status")).json()
                else:
                    listing = await (await client.get("/supervisor/installs")).json()
                    status = listing["installs"]["solo"]["status"]
                assert status["state"] == original
                _, replacement = policy.create_key("operator")
                allowed = await client.post(
                    path, headers={"Authorization": f"Bearer {replacement}"}
                )
                assert allowed.status == 200
                await wait_for(lambda: link.state == ("stopped" if action == "stop" else "ready"))
        finally:
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await engine.close()

    run_scenario(scenario())


def test_station_autostart_and_failure_isolation(tmp_path: Path) -> None:
    """Autostart starts exactly the installs that ask for it, and one
    install's crash is a queryable fact on the management surface while
    its neighbor keeps serving - never a dead station."""

    async def scenario() -> None:
        good = stub_install(tmp_path, "good", autostart=True)
        dies = tmp_path / "dies.py"
        dies.write_text("import sys; sys.exit(3)\n")
        bad_root = tmp_path / "root-bad"
        bad_root.mkdir()
        bad = InstallDef(
            name="bad",
            root=bad_root,
            port=free_port(),
            autostart=True,
            engine=(sys.executable, str(dies)),
        )
        idle = stub_install(tmp_path, "idle")  # no autostart
        management = free_port()
        station = await start_station((good, bad, idle), port=management)
        try:
            link_states = station.managed
            await wait_for(lambda: link_states["good"].link.state == "ready")
            await wait_for(lambda: link_states["bad"].link.state == "failed")
            assert link_states["idle"].link.state == "stopped"

            async with aiohttp.ClientSession() as session:
                base = f"http://127.0.0.1:{management}"
                async with session.get(base + "/supervisor/installs") as resp:
                    listing = (await resp.json())["installs"]
                assert listing["good"]["status"]["state"] == "ready"
                assert listing["bad"]["status"]["state"] == "failed"
                assert listing["bad"]["status"]["engine"]["exitCode"] == 3
                assert listing["idle"]["status"]["state"] == "stopped"

                # the survivor proxies; the corpse narrates
                async with session.get(f"http://127.0.0.1:{good.port}/api/root") as resp:
                    assert resp.status == 200
                async with session.get(f"http://127.0.0.1:{bad.port}/api/root") as resp:
                    assert resp.status == 503
        finally:
            await station.close()

    run_scenario(scenario())


# -- two real engines over one shared store ----------------------------

MANIFEST_TEMPLATE = '[pack]\nname = "{name}"\n\n[pack.entry]\nnodes = "{name}:NODES"\n'


def write_pack(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "dinkster-pack.toml").write_text(MANIFEST_TEMPLATE.format(name=name))
    (directory / name).mkdir(exist_ok=True)
    (directory / name / "__init__.py").write_text("NODES = []\n")
    return directory


def test_station_authentication_covers_management_install_and_ingress_ports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster_security.auth import (
        Principal,
        PrincipalPermissionStore,
        StaticBearerAuthenticator,
    )

    home = tmp_path / "home"
    home.mkdir()
    (home / "model-settings.json").write_text('{"locations": []}')
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "app-data"))
    monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "library"))
    root = tmp_path / "install"
    root.mkdir()
    install = InstallDef(
        name="private",
        root=root,
        port=free_port(),
        autostart=True,
        engine=(sys.executable, "-m", "dinkster.serve", "--no-default-packs", "--library-root", ""),
    )
    management = free_port()
    ingress = IngressDef(free_port(), ("private",), "private", tmp_path / "leases.sqlite3")

    async def scenario() -> None:
        permissions = PrincipalPermissionStore()
        station = await start_station(
            (install,),
            port=management,
            ingress=ingress,
            authenticator=StaticBearerAuthenticator(
                {
                    "reader-key": Principal(
                        "reader", {"project-a": frozenset({"jobs:read"})}, kind="agent"
                    ),
                    "operator-key": Principal(
                        "operator", {"project-a": frozenset({"principals:manage"})}
                    ),
                }
            ),
            principal_permissions=permissions,
        )
        try:
            entry = station.managed["private"]
            await wait_for(lambda: entry.link.state in {"ready", "failed"})
            assert entry.link.state == "ready", entry.link.detail
            async with aiohttp.ClientSession() as session:
                for port in (management, install.port, ingress.port):
                    response = await session.get(f"http://127.0.0.1:{port}/supervisor/status")
                    assert response.status == 401
                for action in ("start", "stop", "restart"):
                    response = await session.post(
                        f"http://127.0.0.1:{management}/supervisor/installs/private/{action}"
                    )
                    assert response.status == 401
                assert entry.link.state == "ready"
                for port in (install.port, ingress.port):
                    url = f"http://127.0.0.1:{port}/api/jobs"
                    response = await session.get(url)
                    assert response.status == 401
                    response = await session.get(
                        url, headers={"Authorization": "Bearer reader-key"}
                    )
                    assert response.status == 200, await response.text()
                    assert (await response.json())["jobs"] == []
                    response = await session.post(
                        url, headers={"Authorization": "Bearer reader-key"}, json={}
                    )
                    assert response.status == 403
                    assert (await response.json())["capability"] == "jobs:submit"
                response = await session.get(
                    entry.link.base_url + "/api/jobs",
                    headers={"Authorization": "Bearer reader-key"},
                )
                assert response.status == 403
                assert await response.json() == {"error": "invalid-forwarded-caller"}
                response = await session.put(
                    f"http://127.0.0.1:{management}/api/principals/reader/permissions",
                    headers={"Authorization": "Bearer operator-key"},
                    json={"read": False},
                )
                assert response.status == 200
                assert (await response.json())["read"] is False
                for port in (install.port, ingress.port):
                    response = await session.get(
                        f"http://127.0.0.1:{port}/api/jobs",
                        headers={"Authorization": "Bearer reader-key"},
                    )
                    assert response.status == 403
                    assert (await response.json())["capability"] == "jobs:read"
        finally:
            await station.close()

    run_scenario(scenario())


@pytest.mark.parametrize("entry_authentication", ["missing", "broader", "matching"])
@pytest.mark.parametrize("native_authority", [False, True])
def test_station_preserves_installation_project_authentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_authentication: str,
    native_authority: bool,
) -> None:
    from dinkster_security.auth import Principal, StaticBearerAuthenticator, load_authenticator
    from dinkster_security.machine_access import MachineAccessPolicy

    home = tmp_path / "home"
    home.mkdir()
    (home / "model-settings.json").write_text('{"locations": []}')
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "app-data"))
    monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "library"))
    auth = tmp_path / "auth.toml"
    auth.write_text(
        'version = 1\n[[tokens]]\ntoken = "engine-reader"\n'
        'principalId = "reader"\n[tokens.grants]\nproject = ["jobs:read"]\n'
        '[[tokens]]\ntoken = "common-reader"\nprincipalId = "common"\n'
        'kind = "agent"\n'
        '[tokens.grants]\nproject = ["jobs:read"]\n'
        '[[tokens]]\ntoken = "primary-reader"\nprincipalId = "primary"\n'
        '[tokens.grants]\nproject = ["jobs:read"]\n'
    )
    root = tmp_path / "install"
    root.mkdir()
    install = InstallDef(
        name="private",
        root=root,
        port=free_port(),
        autostart=True,
        engine=(
            sys.executable,
            "-m",
            "dinkster.serve",
            "--no-default-packs",
            "--library-root",
            "",
            "--auth",
            str(auth),
        ),
    )
    authenticator = (
        None
        if entry_authentication == "missing"
        else load_authenticator(auth)
        if entry_authentication == "matching"
        else StaticBearerAuthenticator(
            {
                "engine-reader": Principal(
                    "reader", {"project": frozenset({"jobs:read", "jobs:submit"})}
                )
            }
        )
    )

    async def scenario() -> None:
        management_port = free_port()
        ingress_port = free_port()
        ingress_path = tmp_path / "ingress.sqlite3"
        installs = (install,)
        other_root = tmp_path / "secondary"
        if native_authority:
            other_auth = tmp_path / "secondary-auth.toml"
            other_auth.write_text(
                'version = 1\n[[tokens]]\ntoken = "engine-reader"\n'
                'principalId = "reader"\n[tokens.grants]\nproject = ["jobs:submit"]\n'
                '[[tokens]]\ntoken = "common-reader"\nprincipalId = "common"\n'
                'kind = "agent"\n'
                '[tokens.grants]\nproject = ["jobs:read"]\n'
                '[[tokens]]\ntoken = "secondary-reader"\nprincipalId = "secondary"\n'
                '[tokens.grants]\nproject = ["jobs:read"]\n'
            )
            other_root.mkdir()
            installs += (
                InstallDef(
                    name="secondary",
                    root=other_root,
                    port=free_port(),
                    autostart=True,
                    engine=(*install.engine[:-1], str(other_auth)),
                ),
            )
        station = await start_station(
            installs,
            port=management_port,
            authenticator=authenticator,
            machine_access=MachineAccessPolicy(),
            native_authority=native_authority,
            ingress=IngressDef(ingress_port, ("private", "secondary"), "private", ingress_path)
            if native_authority
            else None,
        )
        try:
            entry = station.managed["private"]
            await wait_for(
                lambda: all(
                    item.link.state in {"ready", "failed"} for item in station.managed.values()
                )
            )
            matching = native_authority or entry_authentication == "matching"
            async with aiohttp.ClientSession() as client:
                response = await client.get(
                    f"http://127.0.0.1:{install.port}/api/jobs",
                    headers={}
                    if authenticator is None and not native_authority
                    else {"Authorization": "Bearer engine-reader"},
                )
                assert response.status == (200 if matching else 503), await response.text()
                assert entry.link.state == ("ready" if matching else "failed")
                if matching:
                    assert (await response.json())["jobs"] == []
                    anonymous = await client.get(f"http://127.0.0.1:{install.port}/api/jobs")
                    assert anonymous.status == 401
                if native_authority:
                    from dinkster_supervisor.leases import LeaseStore

                    management_url = f"http://127.0.0.1:{management_port}"
                    for path in ("/supervisor/status", "/supervisor/installs"):
                        anonymous_metadata = await client.get(management_url + path)
                        assert anonymous_metadata.status == 401
                        authorized_metadata = await client.get(
                            management_url + path,
                            headers={"Authorization": "Bearer engine-reader"},
                        )
                        assert authorized_metadata.status == 200, await authorized_metadata.text()
                        metadata = await authorized_metadata.json()
                        if path == "/supervisor/status":
                            assert metadata["installs"] == 2
                        else:
                            assert metadata["installs"]["private"]["root"] == str(root)
                            assert metadata["installs"]["secondary"]["root"] == str(other_root)
                        ordinary_metadata = await client.get(
                            management_url + path,
                            headers={"Authorization": "Bearer common-reader"},
                        )
                        assert ordinary_metadata.status == 403
                        for token in ("primary-reader", "secondary-reader"):
                            incomplete_metadata = await client.get(
                                management_url + path,
                                headers={"Authorization": f"Bearer {token}"},
                            )
                            assert incomplete_metadata.status == 401
                    ingress_url = f"http://127.0.0.1:{ingress_port}"
                    ingress_read = await client.get(
                        ingress_url + "/api/jobs",
                        headers={"Authorization": "Bearer common-reader"},
                    )
                    assert ingress_read.status == 200, await ingress_read.text()
                    assert (await ingress_read.json())["jobs"] == []
                    ticket_response = await client.post(
                        ingress_url + "/api/auth/ws-ticket",
                        headers={"Authorization": "Bearer common-reader"},
                    )
                    assert ticket_response.status == 200, await ticket_response.text()
                    ticket = (await ticket_response.json())["ticket"]
                    async with client.ws_connect(
                        ingress_url + "/api/events", params={"ticket": ticket}
                    ) as events:
                        first_event = await events.receive_json(timeout=30)
                        assert first_event["type"] == "memory_status"
                        secondary_port = station.managed["secondary"].install.port
                        revoked = await client.put(
                            f"http://127.0.0.1:{secondary_port}/api/principals/common/permissions",
                            headers={"Authorization": "Bearer engine-reader"},
                            json={"read": False},
                        )
                        assert revoked.status == 200, await revoked.text()
                        async with asyncio.timeout(30):
                            closed = await events.receive()
                            while closed.type in {aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY}:
                                closed = await events.receive()
                        assert closed.type in {
                            aiohttp.WSMsgType.CLOSE,
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.ERROR,
                        }
                    revoked_read = await client.get(
                        ingress_url + "/api/jobs",
                        headers={"Authorization": "Bearer common-reader"},
                    )
                    assert revoked_read.status == 403, await revoked_read.text()
                    with pytest.raises(aiohttp.WSServerHandshakeError) as reused:
                        await client.ws_connect(
                            ingress_url + "/api/events", params={"ticket": ticket}
                        )
                    assert reused.value.status == 401
                    assert (await client.get(ingress_url + "/api/jobs")).status == 401
                    incomplete = await client.get(
                        ingress_url + "/api/jobs",
                        headers={"Authorization": "Bearer engine-reader"},
                    )
                    assert incomplete.status == 403, await incomplete.text()
                    store = LeaseStore(ingress_path)
                    await store.record_job("secondary-only", "secondary")
                    secondary = await client.get(
                        ingress_url + "/api/jobs/by-ref/secondary-only",
                        headers={"Authorization": "Bearer secondary-reader"},
                    )
                    assert secondary.status == 404, await secondary.text()
                    ingress_submit = await client.post(
                        ingress_url + "/api/jobs",
                        headers={"Authorization": "Bearer engine-reader"},
                        json={"clientId": "reader", "jobId": "denied"},
                    )
                    assert ingress_submit.status == 403, await ingress_submit.text()
                    assert (
                        await LeaseStore(ingress_path).lookup_key("default", "reader", "denied")
                        is None
                    )
                    denied = await client.post(
                        f"http://127.0.0.1:{install.port}/api/jobs",
                        headers={"Authorization": "Bearer engine-reader"},
                        json={},
                    )
                    assert denied.status == 403, await denied.text()
                    stopped = await client.post(
                        f"http://127.0.0.1:{management_port}/supervisor/installs/private/stop",
                        headers={"Authorization": "Bearer engine-reader"},
                    )
                    assert stopped.status == 200, await stopped.text()
                    assert (await stopped.json())["state"] == "stopped"
        finally:
            await station.close()

    run_scenario(scenario())


def test_station_two_real_engines_share_one_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Comfy Desktop role, live: two install roots on one shared
    content store, each generation different, one station managing both.
    Each engine serves exactly its own generation, the shared pack exists
    as one physical copy, and stopping one engine leaves the other
    serving - storage is shared, lifecycles are not."""
    monkeypatch.setattr(installer_module, "detect_runtime", lambda _accelerator: ())
    monkeypatch.setenv("DINKSTER_SERVING_PYTHON", sys.executable)
    shared = tmp_path / "shared"
    common = write_pack(tmp_path / "src-common", "common")
    only_a = write_pack(tmp_path / "src-only-a", "onlya")
    only_b = write_pack(tmp_path / "src-only-b", "onlyb")

    roots: dict[str, Path] = {}
    pack_dirs: list[Path] = []
    for name, packs in (("a", (common, only_a)), ("b", (common, only_b))):
        root = tmp_path / f"install-{name}"
        installer = Installer(root, shared_store=shared)
        target = Lockfile.of([lock_local_pack(pack, installer.artifacts_dir)[0] for pack in packs])
        installer.apply(target, venvs=False)  # host interpreter runs the packs
        roots[name] = root
        pack_dirs.extend(Path(spec.manifest).parent for spec in installer.packs_for_serving())

    # one physical copy: both roots point at the shared store, no local copies
    assert not (roots["a"] / "store").exists()
    assert not (roots["b"] / "store").exists()
    store_dirs = {path for path in pack_dirs if path.is_relative_to(shared / "store")}
    assert len(store_dirs) == 3  # common counted once, plus onlya and onlyb

    # no venvs were staged, so the engine workers import pack modules from
    # the shared store via PYTHONPATH (test wiring, inherited by children)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(str(path) for path in store_dirs))

    engine = (
        sys.executable,
        "-m",
        "dinkster.serve",
        "--no-default-packs",
        "--library-root",
        "",
    )
    installs = tuple(
        InstallDef(name=name, root=roots[name], port=free_port(), engine=engine)
        for name in ("a", "b")
    )

    management = free_port()

    async def scenario() -> None:
        # A released port guess can be recycled before either child binds.
        private_port = free_port()
        monkeypatch.setattr(supervisor_module, "_free_port", lambda _host: private_port)
        station = await start_station(installs, port=management)
        try:
            async with aiohttp.ClientSession() as session:
                starts = await asyncio.gather(
                    *(
                        session.post(
                            f"http://127.0.0.1:{management}/supervisor/installs/{install.name}/start"
                        )
                        for install in installs
                    )
                )
                for response in starts:
                    async with response:
                        assert response.status == 200

                async def packs_of(port: int) -> set[str] | None:
                    try:
                        async with session.get(f"http://127.0.0.1:{port}/api/nodes") as resp:
                            if resp.status != 200:
                                return None
                            data = await resp.json()
                    except aiohttp.ClientError:
                        return None
                    if "composing" in data:
                        return None  # still announcing; wait for the full surface
                    return set(data["packs"])

                served: list[set[str] | None] = [None, None]
                async with asyncio.timeout(120):
                    while not all(names is not None for names in served):
                        for entry in station.managed.values():
                            assert entry.link.state in ("starting", "ready"), (
                                f"{entry.install.name}: {entry.link.state} ({entry.link.detail})"
                            )
                        served = [await packs_of(install.port) for install in installs]
                        await asyncio.sleep(0)

                served_a, served_b = served
                assert served_a is not None and served_b is not None
                # each engine serves exactly its own generation
                assert {"common", "onlya"} <= served_a and "onlyb" not in served_a
                assert {"common", "onlyb"} <= served_b and "onlya" not in served_b

                # lifecycles are independent: stop a via the station API,
                # b keeps serving the exact same surface
                async with session.post(
                    f"http://127.0.0.1:{management}/supervisor/installs/a/stop"
                ) as resp:
                    assert resp.status == 200
                async with session.get(f"http://127.0.0.1:{installs[0].port}/api/nodes") as resp:
                    assert resp.status == 503
                assert await packs_of(installs[1].port) == served_b
        finally:
            await station.close()

    run_scenario(scenario())
