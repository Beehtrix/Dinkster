import asyncio
import hashlib
import os
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import aiohttp
import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_collab import SessionService, SessionStore, add_session_routes
from dinkster_library import LibraryClient
from dinkster_server.app import create_app
from dinkster_server.auth import (
    CAPABILITIES,
    Principal,
    PrincipalPermissionStore,
    TokenAuthenticator,
    principal_for,
    resolve_scope,
)
from dinkster_server.settings import SETTINGS_KEY
from joserfc.jwk import OKPKey
from test_server import SCHEMAS, echo_graph, make_engine, submit_body
from test_token_authenticator import (
    AUDIENCE,
    ISSUER,
    PRINCIPAL_ID,
    SCOPE,
    _claims,
    _JwksService,
    _sign,
)

from tests.async_scenarios import run_scenario


@asynccontextmanager
async def identity() -> AsyncIterator[tuple[OKPKey, str]]:
    key = OKPKey.generate_key("Ed25519")
    jwks = _JwksService(key)
    try:
        yield key, await jwks.start()
    finally:
        await jwks.close()


def human_headers(key: OKPKey, **claims: object) -> dict[str, str]:
    return {
        "Authorization": "Bearer "
        + _sign(key, _claims(grants={SCOPE: sorted(CAPABILITIES)}, **claims))
    }


@asynccontextmanager
async def server(
    path: Path, url: str | None, presence: int | None = None
) -> AsyncIterator[TestClient]:
    with LibraryClient(path / "library") as helper:
        sessions = SessionStore(path / "sessions.sqlite")
        app = create_app(
            make_engine,
            SCHEMAS,
            authenticator=TokenAuthenticator(url, ISSUER, AUDIENCE) if url else None,
            principal_permissions=PrincipalPermissionStore(helper),
        )
        if presence is not None:
            app[SETTINGS_KEY].update("agent-presence-seconds", presence)
        add_session_routes(
            app,
            SessionService(store=sessions),
            principal_for=principal_for,
            resolve_scope=resolve_scope,
        )
        client = TestClient(TestServer(app))
        try:
            await client.start_server()
            yield client
        finally:
            await client.close()
            sessions.close()


async def mint(client: TestClient, human: dict[str, str], **options: object) -> dict[str, object]:
    response = await client.post(
        "/api/auth/delegations",
        headers=human,
        json={"scope": SCOPE, "displayName": "Test agent", **options},
    )
    assert response.status == 201
    return await response.json()


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@asynccontextmanager
async def serve_process(
    path: Path, identity_url: str
) -> AsyncIterator[tuple[aiohttp.ClientSession, str]]:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log = path / f"serve-{port}.log"
    environment = {
        **os.environ,
        "DINKSTER_REMOTE_CATALOG_BASE": "",
        "DINKSTER_REMOTE_GATEWAY_BASE": "",
        "DINKSTER_SERVING_PYTHON": sys.executable,
    }
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dinkster.serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--library-root",
                str(path),
                "--no-default-packs",
                "--identity-jwks-url",
                identity_url,
                "--identity-issuer",
                ISSUER,
                "--identity-audience",
                AUDIENCE,
            ],
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5))
    try:
        async with asyncio.timeout(30):
            while True:
                if process.poll() is not None:
                    raise AssertionError(
                        f"dinkster-serve exited with {process.returncode}:\n"
                        + log.read_text(encoding="utf-8", errors="replace")
                    )
                try:
                    async with session.get(base + "/api/health") as response:
                        if response.status == 200 and (await response.json()).get("ok") is True:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(0.05)
        yield session, base
    except BaseException as error:
        error.add_note("server output:\n" + log.read_text(encoding="utf-8", errors="replace"))
        raise
    finally:
        await session.close()
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def test_delegation_and_revocation_survive_restart(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path_factory.mktemp("delegation-account")))

    async def scenario() -> None:
        async with identity() as (key, url):
            human = human_headers(key)
            async with serve_process(tmp_path, url) as (client, base):
                response = await client.post(
                    base + "/api/auth/delegations",
                    headers=human,
                    json={"scope": SCOPE, "displayName": "Test agent"},
                )
                assert response.status == 201
                issued = await response.json()
                assert "expiresAt" not in issued
                agent = {"Authorization": "Bearer " + str(issued["token"])}
                assert (
                    await client.get(base + "/api/jobs/probe/missing", headers=agent)
                ).status == 404
                response = await client.post(
                    base + "/api/auth/delegations",
                    headers=human,
                    json={
                        "scope": SCOPE,
                        "displayName": "Expiring agent",
                        "expiresInSeconds": 86400,
                    },
                )
                assert response.status == 201
                expiring = await response.json()
                assert float(str(expiring["expiresAt"])) > time.time() + 86000
                await client.put(
                    base + f"/api/principals/{PRINCIPAL_ID}/permissions",
                    headers=human,
                    json={"execute": False},
                )
            with sqlite3.connect(tmp_path / "records.sqlite") as db:
                row = db.execute(
                    "SELECT principal, agent, credential, created,"
                    " json_extract(document, '$.expiresAt'), revoked "
                    "FROM delegation_records WHERE id = ?",
                    (issued["id"],),
                ).fetchone()
                assert row[0] == PRINCIPAL_ID
                assert row[1].startswith("agent:")
                assert row[2] == hashlib.sha256(str(issued["token"]).encode()).hexdigest()
                assert row[3] > 0 and row[4:] == (None, None)
            async with serve_process(tmp_path, url) as (client, base):
                response = await client.get(base + "/api/jobs/probe/missing", headers=agent)
                assert response.status == 403
                assert await response.json() == {
                    "error": "user-session-required",
                    "message": "Authorization refused: user-session-required.",
                }
                assert (
                    await client.get(base + "/api/jobs/probe/missing", headers=human)
                ).status == 404
                assert (
                    await client.get(base + "/api/jobs/probe/missing", headers=agent)
                ).status == 404
                response = await client.post(
                    base + "/api/jobs",
                    headers=agent,
                    json=submit_body(echo_graph(), ["s"], scope=SCOPE),
                )
                assert response.status == 403
                assert (await response.json())["error"] == "capability-required"
                assert (
                    await client.delete(
                        base + "/api/auth/delegations/" + str(issued["id"]), headers=human
                    )
                ).status == 200
            async with serve_process(tmp_path, url) as (client, base):
                assert (
                    await client.get(base + "/api/jobs/probe/missing", headers=human)
                ).status == 404
                revoked = await client.get(base + "/api/jobs/probe/missing", headers=agent)
                assert revoked.status == 403
                assert await revoked.json() == {
                    "error": "delegation-revoked",
                    "message": "Authorization refused: delegation-revoked.",
                    "delegationId": issued["id"],
                }
                listed = await (
                    await client.get(base + "/api/auth/delegations", headers=human)
                ).json()
                assert [item["id"] for item in listed] == [expiring["id"]]
            with sqlite3.connect(tmp_path / "records.sqlite") as db:
                assert (
                    db.execute(
                        "SELECT revoked FROM delegation_records WHERE id = ?", (issued["id"],)
                    ).fetchone()[0]
                    > 0
                )

    run_scenario(scenario())


def test_agent_presence_suspends_http_and_both_sockets_then_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dinkster_server.auth as auth_module

    freshness_time = 100.0
    monkeypatch.setattr(
        auth_module,
        "time",
        SimpleNamespace(monotonic=lambda: freshness_time, time=time.time),
    )

    async def scenario() -> None:
        nonlocal freshness_time
        async with identity() as (key, url), server(tmp_path, url, presence=2) as client:
            human = human_headers(key)
            issued = await mint(client, human)
            agent = {"Authorization": "Bearer " + str(issued["token"])}
            response = await client.post(
                "/api/sessions",
                headers=human,
                json={"scope": SCOPE, "documentId": "d", "snapshot": {}},
            )
            path = "/api/sessions/" + (await response.json())["sessionId"]
            sockets = []
            for route in ("/api/events", path + "/events"):
                ticket = await (await client.post("/api/auth/ws-ticket", headers=agent)).json()
                sockets.append(await client.ws_connect(route + "?ticket=" + ticket["ticket"]))
            await sockets[1].receive_json()
            freshness_time += 2.05
            for route in (
                "/api/jobs/probe/missing",
                path,
                path + "/ops?after=0",
                path + "/snapshot",
            ):
                response = await client.get(route, headers=agent)
                assert response.status == 403
                assert await response.json() == {
                    "error": "user-session-required",
                    "message": "Authorization refused: user-session-required.",
                }
            response = await client.post("/api/auth/ws-ticket", headers=agent)
            assert response.status == 403
            assert await response.json() == {
                "error": "user-session-required",
                "message": "Authorization refused: user-session-required.",
            }
            async with asyncio.timeout(2):
                for socket in sockets:
                    closed = await socket.receive()
                    assert closed.type == WSMsgType.CLOSE
                    assert closed.data == 1008 and closed.extra == "user-session-required"
            assert (
                await client.get(
                    "/api/jobs/probe/missing", headers={"Authorization": "Bearer invalid"}
                )
            ).status == 401
            expired = human_headers(key, iat=int(time.time()) - 100, exp=int(time.time()) - 1)
            assert (await client.get("/api/jobs/probe/missing", headers=expired)).status in (
                401,
                403,
            )
            response = await client.get("/api/jobs/probe/missing", headers=agent)
            assert response.status == 403
            assert await response.json() == {
                "error": "user-session-required",
                "message": "Authorization refused: user-session-required.",
            }
            assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 403
            assert (await client.post("/api/auth/ws-ticket", headers=human)).status == 200
            assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 404
            async with client.ws_connect(path + "/events", headers=agent) as socket:
                assert (await socket.receive_json())["type"] == "session"
            freshness_time += 2.05
            assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 403
            async with client.ws_connect("/api/events", headers=human):
                assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 404
            listed = await (await client.get("/api/auth/delegations", headers=human)).json()
            assert [item["id"] for item in listed] == [issued["id"]]

    run_scenario(scenario())


def test_jwt_owner_grants_until_its_last_jwt_expires_and_caps_the_role(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with identity() as (key, url), server(tmp_path, url) as client:
            expires = int(time.time()) + 2
            original = human_headers(key, exp=expires)
            issued = await mint(client, original)
            agent = {"Authorization": "Bearer " + str(issued["token"])}
            assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 404
            await asyncio.sleep(max(0.0, expires - time.time()) + 0.05)
            response = await client.get("/api/jobs/probe/missing", headers=agent)
            assert response.status == 403
            assert await response.json() == {
                "error": "user-session-required",
                "message": "Authorization refused: user-session-required.",
            }
            human = human_headers(key)
            assert (await client.get("/api/jobs/probe/missing", headers=human)).status == 404
            assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 404
            reduced = {
                "Authorization": "Bearer " + _sign(key, _claims(grants={SCOPE: ["jobs:read"]}))
            }
            assert (await client.get("/api/jobs/probe/missing", headers=reduced)).status == 404
            assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 404
            response = await client.post(
                "/api/jobs", headers=agent, json=submit_body(echo_graph(), ["s"], scope=SCOPE)
            )
            assert (
                response.status == 403 and (await response.json())["error"] == "capability-required"
            )
            async with client.ws_connect("/api/events", headers=agent) as socket:
                withdrawn = {"Authorization": "Bearer " + _sign(key, _claims(grants={SCOPE: []}))}
                assert (await client.post("/api/auth/ws-ticket", headers=withdrawn)).status == 200
                response = await client.get("/api/jobs/probe/missing", headers=agent)
                assert (
                    response.status == 403
                    and (await response.json())["error"] == "capability-required"
                )
                async with asyncio.timeout(2):
                    closed = await socket.receive()
                    assert closed.type == WSMsgType.CLOSE
                    assert closed.data == 1008 and closed.extra == "authorization-expired"

    run_scenario(scenario())


def test_persisted_unrevoked_delegation_caps(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with identity() as (key, url):
            first = human_headers(key)
            async with server(tmp_path, url) as client:
                issued = [await mint(client, first) for _ in range(31)]
            async with server(tmp_path, url) as client:
                await mint(client, first)
                response = await client.post(
                    "/api/auth/delegations",
                    headers=first,
                    json={"scope": SCOPE, "displayName": "overflow"},
                )
                assert (
                    response.status == 429
                    and (await response.json())["error"] == "delegation-limit"
                )
            # Populate the persisted boundary in one transaction rather than
            # requiring thousands of individually flushed HTTP setup writes.
            with sqlite3.connect(tmp_path / "library" / "records.sqlite") as db:
                db.executemany(
                    "INSERT INTO delegation_records SELECT ?, ?, ?, ?, created, document,"
                    " NULL, revision FROM delegation_records WHERE id = ?",
                    (
                        (
                            f"fixture-{user}-{slot}",
                            "u_" + str(UUID(int=user + 1000)),
                            f"agent:fixture-{user}-{slot}",
                            hashlib.sha256(f"fixture-{user}-{slot}".encode()).hexdigest(),
                            issued[0]["id"],
                        )
                        for user in range(127)
                        for slot in range(31 if user == 126 else 32)
                    ),
                )
                assert (
                    db.execute(
                        "SELECT count(*) FROM delegation_records WHERE revoked IS NULL"
                    ).fetchone()[0]
                    == 4095
                )
            async with server(tmp_path, url) as client:
                await mint(client, human_headers(key, sub="u_" + str(UUID(int=1126))))
            async with server(tmp_path, url) as client:
                other = human_headers(key, sub="u_" + str(UUID(int=9999)))
                response = await client.post(
                    "/api/auth/delegations",
                    headers=other,
                    json={"scope": SCOPE, "displayName": "overflow"},
                )
                assert (
                    response.status == 429
                    and (await response.json())["error"] == "delegation-limit"
                )
                assert (
                    await client.delete(
                        "/api/auth/delegations/" + str(issued[0]["id"]), headers=first
                    )
                ).status == 200
                await mint(client, other)
                with sqlite3.connect(tmp_path / "library" / "records.sqlite") as db:
                    assert (
                        db.execute(
                            "SELECT count(*) FROM delegation_records WHERE revoked IS NULL"
                        ).fetchone()[0]
                        == 4096
                    )

    run_scenario(scenario())


def test_auth_off_agents_do_not_need_a_present_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dinkster_server.app as app_module
    import dinkster_server.auth as auth_module

    freshness_time = 100.0
    monkeypatch.setattr(
        auth_module,
        "time",
        SimpleNamespace(monotonic=lambda: freshness_time, time=time.time),
    )
    monkeypatch.setattr(app_module, "_EVENT_AUTHORITY_RECHECK_SECONDS", 0.001)

    async def scenario() -> None:
        nonlocal freshness_time
        rechecked = asyncio.Event()

        def observe_recheck(request: web.Request) -> Principal:
            principal = principal_for(request)
            if request.path == "/api/events" and freshness_time > 101:
                rechecked.set()
            return principal

        monkeypatch.setattr(app_module, "principal_for", observe_recheck)
        async with server(tmp_path, None, presence=1) as client:
            response = await client.post(
                "/api/auth/delegations", json={"scope": "local", "displayName": "Agent"}
            )
            assert response.status == 403
            assert (await response.json())["error"] == "sign-in-required"
            freshness_time += 1.02
            agent = {"X-Dinkster-Actor-Kind": "agent"}
            assert (await client.get("/api/jobs/probe/missing", headers=agent)).status == 404
            response = await client.post("/api/auth/ws-ticket", headers=agent)
            assert response.status == 200
            ticket = (await response.json())["ticket"]
            async with client.ws_connect("/api/events?ticket=" + ticket) as socket:
                freshness_time += 1.1
                await asyncio.wait_for(rechecked.wait(), 2)
                assert not socket.closed
                response = await client.post(
                    "/api/jobs",
                    headers=agent,
                    json=submit_body(echo_graph(), ["s"], jobId="after-expiry"),
                )
                assert response.status == 202
                event = await asyncio.wait_for(socket.receive_json(), 2)
                assert event["type"] == "job_state"
                assert event["jobId"] == "after-expiry"

    run_scenario(scenario())
