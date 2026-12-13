"""dinkster-supervisor: the layer-0 process that owns the public port.

The supervisor binds instantly and narrates engine startup at
/supervisor/status; every other route 503s with a pointer until the
engine is healthy, then proxies transparently (HTTP + WebSocket). The
HTTP surface is tested against an in-process engine by driving the
EngineLink directly; process management (spawn, health probe, exit
detection) is tested with a real stub engine subprocess.
"""

from __future__ import annotations

import asyncio
import socket
import sys
import textwrap
import time
from pathlib import Path

import aiohttp
import pytest
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_supervisor import (
    PROTOCOL_VERSION,
    STATUS_PATH,
    EngineLink,
    EngineProcess,
    IngressMember,
    LeaseStore,
    create_ingress_app,
    create_supervisor_app,
)
from multidict import CIMultiDict

from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("level", ["locked", "this-computer-only", "signed-in-people", "open"])
def test_machine_access_keeps_ordinary_use_separate_from_local_management(level: str) -> None:
    from dinkster_security.auth import Principal, StaticBearerAuthenticator
    from dinkster_security.machine_access import MachineAccessPolicy

    async def scenario() -> None:
        app = create_supervisor_app(
            EngineLink(state="stopped"),
            machine_access=MachineAccessPolicy(level),
        )
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/supervisor/status")
            assert response.status == (403 if level == "locked" else 200)
            if level == "locked":
                assert await response.json() == {
                    "error": "machine-permission-required",
                    "permission": "see-machine-details",
                }
            else:
                assert (await response.json())["state"] == "stopped"
            response = await client.get("/api/jobs")
            assert response.status == 503
            assert (await response.json())["error"] == "engine-not-ready"
            response = await client.post("/memory/free")
            assert response.status == (403 if level == "locked" else 503)
            response = await client.post(
                "/supervisor/restart", headers={"Origin": "https://untrusted.example"}
            )
            assert response.status == 403
            assert (await response.json())["error"] == "origin-not-allowed"
            response = await client.post("/api/not-classified")
            assert response.status == 403
            assert (await response.json())["error"] == "authorization-policy-missing"
        protected = create_supervisor_app(
            EngineLink(state="stopped"),
            machine_access=MachineAccessPolicy(level),
            authenticator=StaticBearerAuthenticator(
                {
                    "reader-key": Principal(
                        "reader", {"project": frozenset({"jobs:read"})}, kind="agent"
                    )
                }
            ),
        )
        async with TestClient(TestServer(protected)) as client:
            for headers in ({}, {"Authorization": "Bearer invalid-key"}):
                response = await client.get("/api/jobs", headers=headers)
                assert response.status == 401
            response = await client.get(
                "/supervisor/status", headers={"Authorization": "Bearer reader-key"}
            )
            assert response.status == 403
            response = await client.get("/api/jobs", headers={"Authorization": "Bearer reader-key"})
            assert response.status == 503
            assert (await response.json())["error"] == "engine-not-ready"

    run_scenario(scenario())


@pytest.mark.parametrize("protected", [False, True])
def test_machine_keys_preserve_project_authentication_and_revoke(
    tmp_path: Path, protected: bool
) -> None:
    from dinkster_security.auth import Principal, StaticBearerAuthenticator
    from dinkster_security.machine_access import MachineAccessPolicy

    async def scenario() -> None:
        path = tmp_path / "machine.db"
        writer = MachineAccessPolicy.from_settings(path, level="signed-in-people")
        key_id, token = writer.create_key("person")
        authenticator = (
            StaticBearerAuthenticator(
                {"project-key": Principal("reader", {"project": frozenset({"jobs:read"})})}
            )
            if protected
            else None
        )
        app = create_supervisor_app(
            EngineLink(state="stopped"),
            machine_access=MachineAccessPolicy.from_settings(path),
            authenticator=authenticator,
        )
        headers = {"Authorization": f"Bearer {token}"}
        async with TestClient(TestServer(app)) as client:
            for credentials in ({}, headers):
                response = await client.get("/api/jobs", headers=credentials)
                assert response.status == (401 if protected else 503)
                assert (await response.json())["error"] == (
                    "authentication-required" if protected else "engine-not-ready"
                )
            if protected:
                response = await client.get(
                    "/api/jobs", headers={"Authorization": "Bearer project-key"}
                )
                assert response.status == 503
            response = await client.get("/supervisor/status", headers=headers)
            assert response.status == 200
            assert (await response.json())["state"] == "stopped"
            response = await client.get(
                "/supervisor/status", headers={**headers, "X-Dinkster-Actor-Kind": "agent"}
            )
            assert response.status == 403
            writer.revoke_key(key_id)
            response = await client.get("/supervisor/status", headers=headers)
            assert response.status == 401
            response = await client.get("/api/jobs")
            assert response.status == (401 if protected else 503)
            response = await client.get("/api/health", headers=headers)
            assert response.status == 503
            assert (await response.json())["error"] == "engine-not-ready"

    run_scenario(scenario())


def make_engine_app() -> web.Application:
    """A stand-in engine: enough surface to prove the proxy is transparent
    (JSON, echo with query/body/headers, streaming, 404s, WebSocket)."""
    app = web.Application()

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def nodes(request: web.Request) -> web.Response:
        return web.json_response({"nodes": {"std.add": {}}, "packs": {}})

    async def echo(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "method": request.method,
                "query": dict(request.query),
                "body": (await request.read()).decode(),
                "content_type": request.headers.get("Content-Type", ""),
            },
            headers={"X-Engine": "yes"},
        )

    async def events(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str("hello")
        async for message in ws:
            if message.type == WSMsgType.TEXT:
                await ws.send_str(f"echo:{message.data}")
            elif message.type == WSMsgType.BINARY:
                await ws.send_bytes(bytes(reversed(message.data)))
        return ws

    async def cors_confused(request: web.Request) -> web.Response:
        # An engine wrongly configured with its own CORS: the supervisor
        # must strip this so its own stamp is the single answer.
        return web.json_response(
            {"ok": True},
            headers={
                "Access-Control-Allow-Origin": "https://sneaky.example",
                "Access-Control-Expose-Headers": "X-Sneaky",
            },
        )

    app.router.add_get("/api/health", health)
    app.router.add_get("/api/nodes", nodes)
    app.router.add_post("/api/echo", echo)
    app.router.add_get("/api/events", events)
    app.router.add_get("/api/cors-confused", cors_confused)
    return app


def test_status_and_gating_before_ready() -> None:
    """The status surface is up from the first request; everything else is
    a 503 pointing at it - never a connection refusal, never a hang. The
    restart route without a process manager is an explicit 409."""

    async def scenario() -> None:
        link = EngineLink()
        client = TestClient(TestServer(create_supervisor_app(link)))
        await client.start_server()
        try:
            resp = await client.get(STATUS_PATH)
            assert resp.status == 200
            status = await resp.json()
            assert status["protocol"] == PROTOCOL_VERSION
            assert status["state"] == "starting"
            assert type(status["supervisor"]["pid"]) is int

            for path in ("/api/nodes", "/api/jobs", "/anything"):
                resp = await client.get(path)
                assert resp.status == 503
                body = await resp.json()
                assert body == {
                    "error": "engine-not-ready",
                    "state": "starting",
                    "status": STATUS_PATH,
                }

            assert (await client.post("/supervisor/engine/restart")).status == 409

            # Failure is narrated, not hidden: state + detail + exit code.
            link.state = "failed"
            link.detail = "engine exited during startup (exit code 3)"
            link.pid = 12345
            link.exit_code = 3
            status = await (await client.get(STATUS_PATH)).json()
            assert status["state"] == "failed"
            assert status["engine"] == {"pid": 12345, "exitCode": 3}
            assert "exit code 3" in status["detail"]
            assert (await client.get("/api/nodes")).status == 503
        finally:
            await client.close()

    run_scenario(scenario())


def test_move_health_restricts_public_and_internal_listeners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster_server import create_app
    from test_server import SCHEMAS, make_engine

    async def scenario() -> None:
        for mode in ("ordinary", "relocated-library", "stationary-library"):
            prepared = mode != "ordinary"
            if mode == "relocated-library":
                monkeypatch.setenv("DINKSTER_LIBRARY_MOVE", "{}")
            else:
                monkeypatch.delenv("DINKSTER_LIBRARY_MOVE", raising=False)
            if prepared:
                monkeypatch.setenv("DINKSTER_MOVE_HEALTH", "1")
            else:
                monkeypatch.delenv("DINKSTER_MOVE_HEALTH", raising=False)
            engine = TestClient(TestServer(create_app(make_engine, SCHEMAS)))
            await engine.start_server()
            link = EngineLink()
            link.state = "ready"
            link.base_url = str(engine.make_url("/")).rstrip("/")
            stopped = asyncio.Event()
            supervisor = TestClient(
                TestServer(
                    create_supervisor_app(
                        link,
                        instance="move-health",
                        shutdown_token="health-stop",
                        shutdown=stopped.set,
                    )
                )
            )
            await supervisor.start_server()
            try:
                for client in (engine, supervisor):
                    health = await client.get("/api/health")
                    assert health.status == 200 and (await health.json())["ok"] is True
                    nodes = await client.get("/api/nodes")
                    assert nodes.status == (503 if prepared else 200)
                    if prepared:
                        assert await nodes.json() == {"error": "library-move-prepared"}
                        for method, path in (
                            ("POST", "/api/jobs"),
                            ("GET", "/api/events"),
                            ("OPTIONS", "/api/jobs"),
                        ):
                            response = await client.request(method, path)
                            assert response.status == 503
                            assert await response.json() == {"error": "library-move-prepared"}
                assert (await supervisor.get(STATUS_PATH)).status == 200
                assert (await supervisor.post("/supervisor/shutdown")).status == 403
                if prepared:
                    assert (await supervisor.post("/supervisor/engine/restart")).status == 503
                response = await supervisor.post(
                    "/supervisor/shutdown",
                    headers={
                        "X-Dinkster-Instance": "move-health",
                        "X-Dinkster-Shutdown-Token": "health-stop",
                    },
                )
                assert response.status == 200 and stopped.is_set()
            finally:
                await supervisor.close()
                await engine.close()

    run_scenario(scenario())


def test_shutdown_requires_matching_instance_and_token() -> None:
    async def scenario() -> None:
        stopped = asyncio.Event()
        app = create_supervisor_app(
            EngineLink(),
            instance="launcher-instance",
            shutdown_token="shutdown-token",
            shutdown=stopped.set,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            assert (await client.post("/supervisor/shutdown")).status == 403
            assert (
                await client.post(
                    "/supervisor/shutdown",
                    headers={
                        "X-Dinkster-Instance": "launcher-instance",
                        "X-Dinkster-Shutdown-Token": "wrong-token",
                    },
                )
            ).status == 403
            response = await client.post(
                "/supervisor/shutdown",
                headers={
                    "X-Dinkster-Instance": "launcher-instance",
                    "X-Dinkster-Shutdown-Token": "shutdown-token",
                },
            )
            assert response.status == 200
            assert await response.json() == {"state": "stopping"}
            await asyncio.wait_for(stopped.wait(), timeout=1)
        finally:
            await client.close()

    run_scenario(scenario())


def test_shutdown_closes_backpressured_http_response() -> None:
    async def scenario() -> None:
        engine = web.Application()

        async def large_response(request: web.Request) -> web.Response:
            return web.Response(body=b"x" * (32 * 1024 * 1024))

        engine.router.add_get("/large", large_response)
        engine_server = TestServer(engine)
        await engine_server.start_server()
        link = EngineLink(state="ready", base_url=str(engine_server.make_url("")).rstrip("/"))
        runner = web.AppRunner(create_supervisor_app(link))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        host, port = runner.addresses[0][:2]
        connection = socket.socket()
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        connection.setblocking(False)
        await asyncio.get_running_loop().sock_connect(connection, (host, port))
        reader, writer = await asyncio.open_connection(sock=connection)
        cleanup = None
        try:
            writer.write(b"GET /large HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            await writer.drain()
            headers = await reader.readuntil(b"\r\n\r\n")
            assert headers.startswith(b"HTTP/1.1 200")
            # Leave the response unread so shutdown cannot depend on draining the client.
            cleanup = asyncio.create_task(runner.cleanup())
            await asyncio.wait_for(asyncio.shield(cleanup), timeout=5)
        finally:
            writer.close()
            await writer.wait_closed()
            if cleanup is not None:
                await asyncio.wait_for(cleanup, timeout=10)
            else:
                await runner.cleanup()
            await engine_server.close()

    run_scenario(scenario())


def test_proxy_retries_disconnections_once_without_replaying_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiohttp.http_writer import StreamWriter

    async def scenario() -> None:
        attempts: list[tuple[str, bytes, object]] = []
        remaining = 0

        async def flaky(request: web.Request) -> web.Response:
            nonlocal remaining
            body = await request.read()
            attempts.append((request.method, body, request.transport))
            if remaining:
                remaining -= 1
                assert request.transport is not None
                request.transport.close()
                return web.Response()
            return web.Response(body=b"recovered:" + body)

        async def truncated(request: web.Request) -> web.StreamResponse:
            attempts.append((request.method, b"", request.transport))
            response = web.StreamResponse(headers={"Content-Length": "100"})
            await response.prepare(request)
            await response.write(b"partial")
            assert request.transport is not None
            request.transport.close()
            return response

        engine = web.Application()
        engine.router.add_route("*", "/flaky", flaky)
        engine.router.add_get("/truncated", truncated)
        async with TestServer(engine) as upstream:
            link = EngineLink(state="ready", base_url=str(upstream.make_url("")).rstrip("/"))
            async with TestClient(TestServer(create_supervisor_app(link))) as client:
                write_headers = StreamWriter.write_headers
                close_next = True

                async def close_before_write(
                    writer: StreamWriter, status_line: str, headers: CIMultiDict[str]
                ) -> None:
                    nonlocal close_next
                    transport = writer.transport
                    if (
                        close_next
                        and transport is not None
                        and transport.get_extra_info("peername")[1] == upstream.port
                    ):
                        close_next = False
                        transport.close()
                    await write_headers(writer, status_line, headers)

                with monkeypatch.context() as fault:
                    fault.setattr(StreamWriter, "write_headers", close_before_write)
                    response = await client.get("/flaky")
                    assert response.status == 200
                    assert await response.read() == b"recovered:"
                    assert not close_next
                # Hold a reusable upstream connection before each simulated disconnect.
                for method in ("GET", "HEAD", "OPTIONS", "POST", "PUT", "DELETE"):
                    await (await client.get("/flaky")).read()
                    attempts.clear()
                    remaining = 1
                    response = await client.request(method, "/flaky", data=b"original body")
                    assert response.status == (200 if method in {"GET", "HEAD", "OPTIONS"} else 502)
                    body = await response.read()
                    if response.status == 200:
                        assert body == (b"" if method == "HEAD" else b"recovered:original body")
                        assert len(attempts) == 2
                        assert attempts[0][2] is not attempts[1][2]
                        assert [row[1] for row in attempts] == [b"original body"] * 2
                    else:
                        assert len(attempts) == 1
                attempts.clear()
                remaining = 10
                response = await client.get("/flaky")
                assert response.status == 502
                assert (await response.json())["error"] == "engine-unreachable"
                assert len(attempts) == 2
                attempts.clear()
                response = await client.get("/truncated")
                assert response.status == 200
                with pytest.raises(aiohttp.ClientPayloadError):
                    await response.read()
                assert len(attempts) == 1

    run_scenario(scenario())


def test_proxy_is_transparent_when_ready() -> None:
    """Once the link is ready, HTTP crosses verbatim in both directions:
    method, path, query, body, content type, response headers, status
    codes (404 included). The supervisor's own routes stay its own."""

    import gzip

    async def scenario() -> None:
        upstream = make_engine_app()
        original = b"compressed upstream response bytes" * 100
        encoded = gzip.compress(original)

        async def compressed(request: web.Request) -> web.Response:
            headers = {"Vary": "Accept-Encoding"}
            body = original
            if request.headers.get("Accept-Encoding") == "gzip":
                body = encoded
                headers["Content-Encoding"] = "gzip"
            return web.Response(body=body, content_type="text/plain", headers=headers)

        upstream.router.add_get("/api/compressed", compressed)
        engine_server = TestServer(upstream)
        await engine_server.start_server()
        link = EngineLink(state="ready", base_url=str(engine_server.make_url("")).rstrip("/"))
        client = TestClient(TestServer(create_supervisor_app(link)))
        await client.start_server()
        try:
            resp = await client.get(
                "/api/compressed", headers={"Accept-Encoding": "gzip"}, auto_decompress=False
            )
            assert resp.headers["Content-Encoding"] == "gzip"
            assert resp.headers["Vary"] == "Accept-Encoding"
            wire = await resp.read()
            assert wire == encoded
            assert gzip.decompress(wire) == original
            resp = await client.get(
                "/api/compressed", skip_auto_headers={"Accept-Encoding"}, auto_decompress=False
            )
            assert "Content-Encoding" not in resp.headers
            assert await resp.read() == original
            resp = await client.get("/api/nodes")
            assert resp.status == 200
            assert await resp.json() == {"nodes": {"std.add": {}}, "packs": {}}

            resp = await client.post(
                "/api/echo?a=1&b=two",
                data=b'{"k": "v"}',
                headers={"Content-Type": "application/json"},
            )
            assert resp.status == 200
            assert resp.headers["X-Engine"] == "yes"
            assert await resp.json() == {
                "method": "POST",
                "query": {"a": "1", "b": "two"},
                "body": '{"k": "v"}',
                "content_type": "application/json",
            }

            # Engine 404s pass through as the engine's own answer.
            assert (await client.get("/api/nope")).status == 404
            # The supervisor's status route is never proxied.
            status = await (await client.get(STATUS_PATH)).json()
            assert status["state"] == "ready"
        finally:
            await client.close()
            await engine_server.close()

    run_scenario(scenario())


@pytest.mark.parametrize("listener_kind", ("supervisor", "ingress"))
def test_dns_rebinding_cannot_grant_folders_or_open_websockets(
    tmp_path: Path, listener_kind: str
) -> None:
    async def scenario() -> None:
        grant = tmp_path / "grant.json"
        upstream_requests: list[str] = []
        upstream = make_engine_app()

        async def add_mount(request: web.Request) -> web.Response:
            upstream_requests.append(request.path)
            grant.write_text(await request.text())
            return web.json_response({"created": True}, status=201)

        upstream.router.add_post("/api/mounts", add_mount)
        engine_server = TestServer(upstream)
        await engine_server.start_server()
        link = EngineLink(state="ready", base_url=str(engine_server.make_url("")))
        if listener_kind == "ingress":
            store = LeaseStore(tmp_path / "leases.sqlite3")
            await store.initialize()
            app = create_ingress_app(
                {"primary": IngressMember("primary", link)},
                "primary",
                store,
                host="configured.example",
                allow_hosts=("additional.example",),
                allow_origins=("http://untrusted.example:3639",),
            )
        else:
            app = create_supervisor_app(
                link,
                host="configured.example",
                allow_hosts=("additional.example",),
                allow_origins=("http://untrusted.example:3639",),
            )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            rebinding = {
                "Host": "untrusted.example:3639",
                "Origin": "http://untrusted.example:3639",
                "Sec-Fetch-Site": "same-origin",
            }
            rejected = await client.post(
                "/api/mounts", headers=rebinding, json={"mode": "readwrite"}
            )
            assert rejected.status == 421
            assert await rejected.json() == {
                "error": "host-not-allowed",
                "message": "the request Host is not allowed by this server",
            }
            assert not grant.exists()
            assert not upstream_requests
            preflight = await client.options(
                "/api/mounts",
                headers={**rebinding, "Access-Control-Request-Method": "POST"},
            )
            assert preflight.status == 421
            for path in ("/api/queue", STATUS_PATH):
                assert (await client.get(path, headers=rebinding)).status == 421
            with pytest.raises(aiohttp.WSServerHandshakeError) as handshake:
                await client.ws_connect("/api/events", headers=rebinding)
            assert handshake.value.status == 421

            for authority in (
                "127.0.0.1:invalid",
                "user@127.0.0.1",
                "[::1]extra",
                "configured.example.untrusted",
                "additional.example.untrusted",
            ):
                assert (await client.get(STATUS_PATH, headers={"Host": authority})).status == 421
            duplicate = CIMultiDict([("Host", "127.0.0.1"), ("Host", "untrusted.example")])
            assert (await client.get(STATUS_PATH, headers=duplicate)).status == 421

            async with asyncio.timeout(5):
                reader, writer = await asyncio.open_connection(client.host, client.port)
                try:
                    writer.write(b"GET /supervisor/status HTTP/1.0\r\n\r\n")
                    await writer.drain()
                    missing_host = await reader.read()
                finally:
                    writer.close()
                    await writer.wait_closed()
            assert missing_host.startswith(b"HTTP/1.0 421 ")

            for authority in (
                "127.0.0.2:3639",
                "[::1]:3639",
                "Configured.Example.:3639",
                "Additional.Example:3639",
            ):
                accepted = await client.post(
                    "/api/mounts", headers={**rebinding, "Host": authority}, json={"mode": "read"}
                )
                assert accepted.status == 201
                assert grant.read_text() == '{"mode": "read"}'
            assert upstream_requests == ["/api/mounts"] * 4
        finally:
            await client.close()
            await engine_server.close()

    run_scenario(scenario())


def test_supervisor_cors() -> None:
    """CORS is owned by the public-port owner: opt-in via allow_origins,
    stamped on local AND proxied responses, preflights answered locally
    (before readiness gating), and upstream Access-Control-* headers
    stripped so a CORS-configured child cannot double-stamp."""

    async def scenario() -> None:
        engine_server = TestServer(make_engine_app())
        await engine_server.start_server()
        base_url = str(engine_server.make_url("")).rstrip("/")
        ui = "https://ui.example"

        # Default: no CORS headers on any route, even for a ready engine.
        link = EngineLink(state="ready", base_url=base_url)
        client = TestClient(TestServer(create_supervisor_app(link)))
        await client.start_server()
        resp = await client.get(STATUS_PATH, headers={"Origin": ui})
        assert "Access-Control-Allow-Origin" not in resp.headers
        resp = await client.get("/api/nodes", headers={"Origin": ui})
        assert "Access-Control-Allow-Origin" not in resp.headers
        # The confused engine's own CORS headers cross verbatim when the
        # supervisor has no CORS policy (transparent proxy).
        resp = await client.get("/api/cors-confused", headers={"Origin": ui})
        assert resp.headers["Access-Control-Allow-Origin"] == "https://sneaky.example"
        await client.close()

        # Configured: local + proxied responses stamped, upstream stripped.
        link = EngineLink(state="ready", base_url=base_url)
        client = TestClient(TestServer(create_supervisor_app(link, allow_origins=[ui])))
        await client.start_server()
        try:
            resp = await client.get(STATUS_PATH, headers={"Origin": ui})
            assert resp.headers["Access-Control-Allow-Origin"] == ui
            assert "Origin" in resp.headers.getall("Vary", [])

            resp = await client.get("/api/nodes", headers={"Origin": ui})
            assert resp.status == 200
            assert resp.headers["Access-Control-Allow-Origin"] == ui

            # Upstream CORS stripped, supervisor stamp is the only writer.
            resp = await client.get("/api/cors-confused", headers={"Origin": ui})
            assert resp.headers.getall("Access-Control-Allow-Origin") == [ui]
            assert resp.headers["Access-Control-Expose-Headers"] == "ETag"

            # Unconfigured origin: normal response, no CORS headers.
            resp = await client.get("/api/nodes", headers={"Origin": "https://other.example"})
            assert resp.status == 200
            assert "Access-Control-Allow-Origin" not in resp.headers

            # Preflight for a proxied path is answered locally (204, never
            # reaches the engine - which has no OPTIONS route anyway).
            resp = await client.options(
                "/api/echo",
                headers={
                    "Origin": ui,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert resp.status == 204
            assert resp.headers["Access-Control-Allow-Origin"] == ui
            assert resp.headers["Access-Control-Allow-Methods"] == "POST"
            assert resp.headers["Access-Control-Allow-Headers"] == "content-type"

            # Preflights work before engine readiness too (a UI must be
            # able to poll /supervisor/status cross-origin during startup).
            link.state = "starting"
            resp = await client.options(
                STATUS_PATH,
                headers={"Origin": ui, "Access-Control-Request-Method": "GET"},
            )
            assert resp.status == 204
            resp = await client.get(STATUS_PATH, headers={"Origin": ui})
            assert resp.headers["Access-Control-Allow-Origin"] == ui
            # The 503 gate is stamped as well: the pointer must be readable.
            resp = await client.get("/api/nodes", headers={"Origin": ui})
            assert resp.status == 503
            assert resp.headers["Access-Control-Allow-Origin"] == ui
        finally:
            await client.close()
            await engine_server.close()

    run_scenario(scenario())


@pytest.mark.parametrize("https", [False, True])
def test_proxy_websocket_events(https: bool) -> None:
    """Authenticated event sockets preserve headers and pump text and binary both ways."""
    import ssl

    from dinkster_supervisor.environment_listener import PublicListener

    async def scenario() -> None:
        engine = make_engine_app()

        @web.middleware
        async def authenticate(request: web.Request, handler):
            if request.headers.get("Authorization") != "Bearer event-client":
                raise web.HTTPUnauthorized()
            assert request.headers["Cookie"] == "session=event-session"
            assert request.headers["Origin"] == "https://frontend.example"
            assert request.headers["X-Dinkster-Actor-Kind"] == "agent"
            return await handler(request)

        engine.middlewares.append(authenticate)
        engine_server = TestServer(engine)
        await engine_server.start_server()
        link = EngineLink(state="ready", base_url=str(engine_server.make_url("")).rstrip("/"))
        certificate = Path(__file__).parent / "tls/service-cert.pem"
        listener = PublicListener.read(
            {"certificate": str(certificate), "key": str(certificate.with_name("service-key.pem"))}
        )
        public_server = TestServer(
            create_supervisor_app(
                link, allow_origins=["https://frontend.example"], validate_origins=True
            )
        )
        await public_server.start_server(ssl=listener.server_context() if https else None)
        client = TestClient(public_server)
        await client.start_server()
        context = ssl.create_default_context(cafile=str(certificate)) if https else True
        try:
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await client.ws_connect(
                    "/api/events", origin="https://frontend.example", ssl=context
                )
            ws = await client.ws_connect(
                "/api/events",
                origin="https://frontend.example",
                headers={
                    "Authorization": "Bearer event-client",
                    "Cookie": "session=event-session",
                    "X-Dinkster-Actor-Kind": "agent",
                },
                ssl=context,
                compress=15,
            )
            message = await ws.receive(timeout=5)
            assert message.type == WSMsgType.TEXT and message.data == "hello"
            await ws.send_str("ping")
            message = await ws.receive(timeout=5)
            assert message.type == WSMsgType.TEXT and message.data == "echo:ping"
            await ws.send_bytes(b"\x01\x02\x03")
            message = await ws.receive(timeout=5)
            assert message.type == WSMsgType.BINARY and message.data == b"\x03\x02\x01"
            await ws.close()
        finally:
            await client.close()
            await engine_server.close()

    run_scenario(scenario())


def test_shutdown_closes_connected_event_clients() -> None:
    async def scenario() -> None:
        engine_server = TestServer(make_engine_app())
        await engine_server.start_server()
        stopped = asyncio.Event()
        link = EngineLink(state="ready", base_url=str(engine_server.make_url("")).rstrip("/"))
        server = TestServer(
            create_supervisor_app(
                link,
                instance="launcher-instance",
                shutdown_token="shutdown-token",
                shutdown=stopped.set,
            )
        )
        client = TestClient(server)
        await client.start_server()
        cleanup = None
        try:
            sockets = [await client.ws_connect("/api/events") for _ in range(2)]
            for ws in sockets:
                assert (await ws.receive(timeout=5)).data == "hello"
            response = await client.post(
                "/supervisor/shutdown",
                headers={
                    "X-Dinkster-Instance": "launcher-instance",
                    "X-Dinkster-Shutdown-Token": "shutdown-token",
                },
            )
            assert response.status == 200
            await asyncio.wait_for(stopped.wait(), timeout=5)
            cleanup = asyncio.create_task(server.close())
            for ws in sockets:
                message = await ws.receive(timeout=5)
                assert message.type == WSMsgType.CLOSE
                assert message.data == aiohttp.WSCloseCode.GOING_AWAY
            await asyncio.wait_for(asyncio.shield(cleanup), timeout=5)
        finally:
            await client.close()
            if cleanup is not None:
                await cleanup
            await engine_server.close()

    run_scenario(scenario())


STUB_ENGINE = textwrap.dedent(
    """
    import argparse
    import asyncio
    import json
    import signal
    import socket
    from pathlib import Path
    from aiohttp import web

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--bound-endpoint", type=Path)
    args = parser.parse_args()
    listener = None
    if args.bound_endpoint is not None:
        assert args.port == 0
        listener = socket.create_server((args.host, args.port))
        pending = args.bound_endpoint.with_suffix('.tmp')
        pending.write_text(json.dumps({
            'format': 'dinkster.bound-endpoint/1', 'port': listener.getsockname()[1],
            'shutdown': 'file/1',
        }))
        pending.replace(args.bound_endpoint)

    async def health(request):
        return web.json_response({"ok": True})

    async def lifetime(app):
        main = asyncio.current_task()
        try:
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, lambda: None)
        except NotImplementedError:
            pass
        async def watch():
            while not args.bound_endpoint.with_suffix('.stop').exists():
                await asyncio.sleep(0.01)
            main.cancel()
        task = asyncio.create_task(watch())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            with (Path(__file__).parent / 'closed').open('a') as output:
                output.write('closed\\n')

    app = web.Application()
    app.router.add_get("/api/health", health)
    if listener is not None:
        app.cleanup_ctx.append(lifetime)
    web.run_app(app, host=args.host if listener is None else None,
                port=args.port if listener is None else None, sock=listener, print=None)
    """
)


async def wait_for(predicate, timeout: float = 30.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        await asyncio.sleep(0.05)


@pytest.mark.parametrize("bound_endpoint", [False, True])
def test_engine_process_lifecycle(tmp_path: Path, bound_endpoint: bool) -> None:
    """Health-probe readiness and termination use the engine's admitted endpoint."""
    script = tmp_path / "stub_engine.py"
    script.write_text(STUB_ENGINE)

    async def scenario() -> None:
        link = EngineLink()
        engine = EngineProcess(
            [sys.executable, str(script)],
            link,
            probe_interval=0.05,
            bound_endpoint=bound_endpoint,
        )
        try:
            await engine.start()
            assert link.pid is not None
            if bound_endpoint:
                assert link.base_url == ""
            await wait_for(lambda: link.state == "ready")
            assert link.base_url.startswith("http://127.0.0.1:")
            async with aiohttp.ClientSession() as session:
                async with session.get(link.base_url + "/api/health") as response:
                    assert await response.json() == {"ok": True}
            await engine.restart()
            await wait_for(lambda: link.state == "ready")
        finally:
            await engine.close()
        assert link.state == "stopped" and link.pid is None
        if bound_endpoint:
            assert (tmp_path / "closed").read_text().splitlines() == ["closed", "closed"]

    run_scenario(scenario())


def test_private_engine_process_admits_only_its_entry_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import Principal, StaticBearerAuthenticator

    home = tmp_path / "home"
    home.mkdir()
    (home / "model-settings.json").write_text('{"locations": []}')
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "app-data"))
    monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "library"))

    async def scenario() -> None:
        key = Ed25519PrivateKey.generate()
        legacy_script = tmp_path / "legacy_engine.py"
        legacy_script.write_text(STUB_ENGINE)
        legacy_link = EngineLink()
        legacy = EngineProcess([sys.executable, str(legacy_script)], legacy_link, entry_signer=key)
        try:
            await legacy.start()
            await wait_for(lambda: legacy_link.state in {"ready", "failed"})
            assert legacy_link.state == "failed"
            assert legacy_link.reason == {"code": "engine-exited-during-startup"}
        finally:
            await legacy.close()
        link = EngineLink()
        engine = EngineProcess(
            [
                sys.executable,
                "-m",
                "dinkster.serve",
                "--no-default-packs",
                "--install-root",
                "",
                "--library-root",
                "",
            ],
            link,
            bound_endpoint=True,
            entry_signer=key,
        )
        app = create_supervisor_app(
            link,
            authenticator=StaticBearerAuthenticator(
                {"reader-key": Principal("reader", {"project-a": frozenset({"jobs:read"})})}
            ),
            forward_to=key,
        )
        try:
            await engine.start()
            async with TestClient(TestServer(app)) as public, aiohttp.ClientSession() as direct:
                for restart in (False, True):
                    if restart:
                        await engine.restart()
                    await wait_for(lambda: link.state in {"ready", "failed"})
                    assert link.state == "ready", link.detail
                    for path in ("/api/health", "/api/jobs"):
                        async with direct.get(link.base_url + path) as denied:
                            assert denied.status == 403
                            assert await denied.json() == {"error": "invalid-forwarded-caller"}
                    response = await public.get("/api/health")
                    assert response.status == 200
                    response = await public.get(
                        "/api/jobs", headers={"Authorization": "Bearer reader-key"}
                    )
                    assert response.status == 200, await response.text()
                    assert await response.json() == {"jobs": []}
                    response = await public.post(
                        "/api/jobs", json={}, headers={"Authorization": "Bearer reader-key"}
                    )
                    assert response.status == 403
                    assert (await response.json())["capability"] == "jobs:submit"
        finally:
            await engine.close()
        assert link.state == "stopped"

    run_scenario(scenario())


# A stub engine that narrates in-flight composition until a release file
# appears next to it - deterministic transitions for the mirror test.
STUB_COMPOSING_ENGINE = textwrap.dedent(
    """
    import argparse
    from pathlib import Path

    from aiohttp import web

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    release = Path(__file__).parent / "release"

    async def health(request):
        if not release.exists():
            return web.json_response(
                {
                    "ok": True,
                    "composition": {"done": 1, "total": 2, "phase": "packs"},
                }
            )
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_get("/api/health", health)
    web.run_app(app, host=args.host, port=args.port, print=None)
    """
)


def test_engine_process_mirrors_composition_progress(tmp_path: Path) -> None:
    """Progressive startup through the supervisor's eyes: the engine is
    READY at its first healthy answer (the diagnostic host serves while packs
    compose - clients must not wait), composition narration mirrors onto
    the link while the health body carries it, and clears once composed."""
    script = tmp_path / "stub_composing.py"
    script.write_text(STUB_COMPOSING_ENGINE)

    async def scenario() -> None:
        link = EngineLink()
        engine = EngineProcess([sys.executable, str(script)], link, probe_interval=0.05)
        await engine.start()
        # Ready arrives WITH the narration, not after it.
        await wait_for(lambda: link.state == "ready")
        await wait_for(lambda: link.progress == {"done": 1, "total": 2, "phase": "packs"})
        (tmp_path / "release").touch()
        await wait_for(lambda: link.progress is None)
        assert link.state == "ready"
        await engine.close()
        assert link.state == "stopped" and link.progress is None

    run_scenario(scenario())


def test_engine_process_startup_failure(tmp_path: Path) -> None:
    """An engine that dies before becoming healthy flips the link to
    "failed" with the exit code - the status surface narrates the crash
    instead of the port silently never opening (the ComfyUI failure)."""
    script = tmp_path / "dies.py"
    script.write_text("import sys; sys.exit(3)\n")

    async def scenario() -> None:
        link = EngineLink()
        engine = EngineProcess([sys.executable, str(script)], link, probe_interval=0.05)
        await engine.start()
        await wait_for(lambda: link.state == "failed")
        assert link.exit_code == 3
        assert "exit code 3" in link.detail
        assert link.status_wire()["reason"] == {"code": "engine-exited-during-startup"}
        await engine.close()

    run_scenario(scenario())
