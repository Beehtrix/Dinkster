from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from importlib.resources import files
from pathlib import Path
from typing import cast

import aiohttp
import pytest
from aiohttp import WSCloseCode, WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_store.http_endpoints import WORKFLOW_BODY_LIMIT
from dinkster_supervisor import (
    EngineLink,
    IngressMember,
    LeaseStore,
    LeaseStoreError,
    create_ingress_app,
    create_supervisor_app,
    parse_station_config,
)
from dinkster_supervisor import ingress as ingress_module
from dinkster_supervisor.install_manager import _write_config
from dinkster_supervisor.installs import InstallsError
from dinkster_supervisor.limits import (
    INGRESS_ACCEPTED_RESPONSE_LIMIT_BYTES,
    INGRESS_CLIENT_MAX_SIZE_BYTES,
    INGRESS_EVENT_FRAME_LIMIT_BYTES,
)
from dinkster_supervisor.routes.ingress import routes as ingress_routes
from multidict import CIMultiDict

from tests.async_scenarios import run_scenario


async def _fleet(
    tmp_path: Path,
    apps: dict[str, web.Application],
    *,
    primary: str | None = None,
    workflow_body_limit: int = WORKFLOW_BODY_LIMIT.size,
) -> tuple[TestClient, LeaseStore, list[TestServer]]:
    servers: list[TestServer] = []
    members: dict[str, IngressMember] = {}
    for name, app in apps.items():
        server = TestServer(app)
        await server.start_server()
        servers.append(server)
        members[name] = IngressMember(
            name, EngineLink(state="ready", base_url=str(server.make_url("")))
        )
    store = LeaseStore(tmp_path / "fleet.sqlite3")
    await store.initialize()
    client = TestClient(
        TestServer(
            create_ingress_app(
                members, primary or next(iter(apps)), store, workflow_body_limit=workflow_body_limit
            )
        )
    )
    await client.start_server()
    return client, store, servers


async def _close(client: TestClient, servers: list[TestServer]) -> None:
    await client.close()
    await asyncio.gather(*(server.close() for server in servers))


def _engine(name: str, submissions: list[dict[str, object]]) -> web.Application:
    app = web.Application()

    async def submit(request: web.Request) -> web.Response:
        body = await request.json()
        if submissions:
            previous = submissions[0]
            if previous != body:
                return web.json_response({"error": "job-key-in-use"}, status=409)
            return web.json_response(
                {**body, "jobRef": f"{name}-ref", "duplicate": True}, status=202
            )
        submissions.append(body)
        return web.json_response({**body, "jobRef": f"{name}-ref"}, status=202)

    async def echo(request: web.Request) -> web.Response:
        return web.json_response({"engine": name, "path": request.path})

    app.router.add_post("/api/jobs", submit)
    app.router.add_route("*", "/{tail:.*}", echo)
    return app


def test_two_lease_stores_atomically_claim_one_key(tmp_path: Path) -> None:
    path = tmp_path / "leases.sqlite3"
    first, second = LeaseStore(path), LeaseStore(path)

    async def claim() -> tuple[str, str]:
        await first.initialize()
        await second.initialize()
        return await asyncio.gather(
            first.claim_key("default", "client", "job", "alpha"),
            second.claim_key("default", "client", "job", "beta"),
        )

    winners = run_scenario(claim())
    assert winners[0] == winners[1]
    assert winners[0] in {"alpha", "beta"}


def test_install_writer_preserves_ingress_and_rejects_member_removal(tmp_path: Path) -> None:
    path = tmp_path / "installs.toml"
    path.write_text(
        '[installs.alpha]\nroot="/alpha"\nport=8200\n[ingress]\nport=8300\nmembers=["alpha"]\n'
    )
    config = parse_station_config(path.read_text())
    beta = type(config.installs[0])("beta", Path("/beta"), 8201)
    _write_config(path, (*config.installs, beta))
    written = parse_station_config(path.read_text())
    assert written.ingress is not None
    assert written.ingress.members == ("alpha",)
    assert {install.name for install in written.installs} == {"alpha", "beta"}
    with pytest.raises(InstallsError, match="unknown members"):
        _write_config(path, (beta,))
    assert parse_station_config(path.read_text()) == written


def test_install_writer_keeps_previous_config_when_sync_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "installs.toml"
    original = '[installs.alpha]\nroot="/alpha"\nport=8200\n'
    path.write_text(original)
    config = parse_station_config(original)
    beta = type(config.installs[0])("beta", Path("/beta"), 8201)

    def fail_sync(fd: int) -> None:
        raise OSError("cannot sync staged configuration")

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="cannot sync staged configuration"):
        _write_config(path, (*config.installs, beta))
    assert path.read_text() == original


@pytest.mark.parametrize(
    "ingress",
    [
        'port=3649\nmembers=["alpha"]',
        "port=8300\nmembers=[]",
        'port=8300\nmembers=[""]',
        'port=8300\nmembers=["alpha", "alpha"]',
        'port=8300\nmembers=["missing"]',
        'port=8300\nmembers=["alpha"]\nprimary="missing"',
    ],
)
def test_ingress_config_strict_validation(ingress: str) -> None:
    with pytest.raises(InstallsError):
        parse_station_config('[installs.alpha]\nroot="/alpha"\nport=8200\n[ingress]\n' + ingress)


def test_concurrent_same_key_different_content_chooses_one_owner_and_engine_409(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        submissions: list[dict[str, object]] = []
        client, store, servers = await _fleet(tmp_path, {"alpha": _engine("alpha", submissions)})
        try:
            one = {"clientId": "c", "jobId": "j", "graph": {"one": 1}}
            two = {"clientId": "c", "jobId": "j", "graph": {"two": 2}}
            responses = await asyncio.gather(
                client.post("/api/jobs", json=one), client.post("/api/jobs", json=two)
            )
            assert sorted(response.status for response in responses) == [202, 409]
            assert await store.lookup_key("default", "c", "j") == "alpha"
            assert len(submissions) == 1
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_lost_202_disconnect_retry_stays_owner_and_recovers_duplicate_true(tmp_path: Path) -> None:
    async def scenario() -> None:
        submissions: list[dict[str, object]] = []
        app = web.Application()

        async def submit(request: web.Request) -> web.Response:
            body = await request.json()
            if not submissions:
                submissions.append(body)
                assert request.transport is not None
                request.transport.close()
                return web.json_response({}, status=202)
            return web.json_response({**body, "jobRef": "alpha-ref", "duplicate": True}, status=202)

        app.router.add_post("/api/jobs", submit)
        client, store, servers = await _fleet(tmp_path, {"alpha": app})
        body = {"clientId": "c", "jobId": "j", "graph": {}}
        try:
            lost = await client.post("/api/jobs", json=body)
            assert lost.status == 503
            assert await store.lookup_key("default", "c", "j") == "alpha"
            assert await store.lookup_job("alpha-ref") is None
            response = await client.post("/api/jobs", json=body)
            assert response.status == 202
            assert (await response.json())["duplicate"] is True
            assert await store.lookup_job("alpha-ref") == "alpha"
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_restart_same_store_preserves_keyed_and_by_ref_routes(tmp_path: Path) -> None:
    async def scenario() -> None:
        server = TestServer(_engine("alpha", []))
        await server.start_server()
        member = IngressMember(
            "alpha", EngineLink(state="ready", base_url=str(server.make_url("")))
        )
        path = tmp_path / "fleet.sqlite3"
        store = LeaseStore(path)
        await store.claim_key("default", "c", "j", "alpha")
        await store.record_job("ref", "alpha")
        first = TestClient(TestServer(create_ingress_app({"alpha": member}, "alpha", store)))
        await first.start_server()
        try:
            for route in ("/api/jobs/c/j", "/api/jobs/by-ref/ref"):
                assert (await first.get(route)).status == 200
            await first.close()
            restarted_store = LeaseStore(path)
            second = TestClient(
                TestServer(create_ingress_app({"alpha": member}, "alpha", restarted_store))
            )
            await second.start_server()
            try:
                for route in ("/api/jobs/c/j", "/api/jobs/by-ref/ref"):
                    assert (await second.get(route)).status == 200
            finally:
                await second.close()
        finally:
            await first.close()
            await server.close()

    run_scenario(scenario())


def test_assignment_exists_before_downstream_202(tmp_path: Path) -> None:
    async def scenario() -> None:
        class ObservedStore(LeaseStore):
            def __init__(self, path: Path) -> None:
                super().__init__(path)
                self.entered = asyncio.Event()
                self.release = asyncio.Event()

            async def record_job(self, job_ref: str, owner_id: str) -> None:
                self.entered.set()
                await self.release.wait()
                await super().record_job(job_ref, owner_id)

        server = TestServer(_engine("alpha", []))
        await server.start_server()
        store = ObservedStore(tmp_path / "fleet.sqlite3")
        member = IngressMember(
            "alpha", EngineLink(state="ready", base_url=str(server.make_url("")))
        )
        client = TestClient(TestServer(create_ingress_app({"alpha": member}, "alpha", store)))
        await client.start_server()
        try:
            pending = asyncio.create_task(
                client.post("/api/jobs", json={"clientId": "c", "jobId": "j"})
            )
            await asyncio.wait_for(store.entered.wait(), 10)
            assert not pending.done()
            store.release.set()
            response = await pending
            assert response.status == 202
            assert await store.lookup_job("alpha-ref") == "alpha"
        finally:
            await client.close()
            await server.close()

    run_scenario(scenario())


def test_legacy_by_ref_fallback_unknown_assignment_and_owner_down_state(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = _engine("alpha", [])
        server = TestServer(app)
        await server.start_server()
        link = EngineLink(state="ready", base_url=str(server.make_url("")))
        store = LeaseStore(tmp_path / "fleet.sqlite3")
        await store.claim_key("default", "by-ref", "legacy", "alpha")
        client = TestClient(
            TestServer(create_ingress_app({"alpha": IngressMember("alpha", link)}, "alpha", store))
        )
        await client.start_server()
        try:
            assert (await client.get("/api/jobs/by-ref/legacy")).status == 200
            assert (await client.get("/api/history/legacy?scope=local")).status == 404
            assert (await client.get("/api/jobs/by-ref/unknown")).status == 404
            link.state = "crashed"
            response = await client.get("/api/jobs/by-ref/legacy")
            assert response.status == 503
            assert await response.json() == {
                "error": "engine-not-ready",
                "message": "The engine that owns this is not ready.",
                "engine": "alpha",
                "state": "crashed",
            }
            assert await store.lookup_key("default", "by-ref", "legacy") == "alpha"
        finally:
            await client.close()
            await server.close()

    run_scenario(scenario())


def test_history_merge_fails_closed_on_bad_member(tmp_path: Path) -> None:
    def aggregate_engine(marker: str, order: float, malformed: bool = False) -> web.Application:
        app = web.Application()

        async def reply(request: web.Request) -> web.Response:
            if malformed:
                return web.json_response({"wrong": []})
            return web.json_response({"records": [{"jobRef": marker, "finishedAt": order}]})

        app.router.add_get("/{tail:.*}", reply)
        return app

    async def scenario() -> None:
        client, _, servers = await _fleet(
            tmp_path,
            {"alpha": aggregate_engine("a", 1), "beta": aggregate_engine("b", 2)},
        )
        try:
            assert {
                item["jobRef"]
                for item in (await (await client.get("/api/history?scope=local")).json())["records"]
            } == {"a", "b"}
        finally:
            await _close(client, servers)

        bad, _, bad_servers = await _fleet(
            tmp_path,
            {
                "alpha": aggregate_engine("a", 1),
                "beta": aggregate_engine("b", 2, True),
            },
        )
        try:
            response = await bad.get("/api/history?scope=local")
            assert response.status == 503
            assert (await response.json())["error"] == "fleet-incomplete"
        finally:
            await _close(bad, bad_servers)

    run_scenario(scenario())


def test_history_merge_honors_global_limit_and_cursor(tmp_path: Path) -> None:
    def history_engine(name: str, timestamps: list[float]) -> web.Application:
        app = web.Application()

        async def history(request: web.Request) -> web.Response:
            offset = int(request.query.get("cursor", "0"))
            limit = int(request.query["limit"])
            page = timestamps[offset : offset + limit]
            body: dict[str, object] = {
                "records": [
                    {"jobRef": f"{name}-{timestamp}", "finishedAt": timestamp} for timestamp in page
                ]
            }
            if offset + limit < len(timestamps):
                body["cursor"] = str(offset + limit)
            return web.json_response(body)

        app.router.add_get("/api/history", history)
        return app

    async def scenario() -> None:
        client, _, servers = await _fleet(
            tmp_path,
            {
                "alpha": history_engine("a", [9, 7, 5, 3, 1]),
                "beta": history_engine("b", [10, 8, 6, 4, 2]),
            },
        )
        try:
            first = await (await client.get("/api/history?scope=local&limit=3")).json()
            assert [record["finishedAt"] for record in first["records"]] == [10, 9, 8]
            assert isinstance(first.get("cursor"), str)
            second = await (
                await client.get(
                    "/api/history",
                    params={"scope": "local", "limit": "3", "cursor": first["cursor"]},
                )
            ).json()
            assert [record["finishedAt"] for record in second["records"]] == [7, 6, 5]
            mismatch = await client.get(
                "/api/history",
                params={"scope": "other", "limit": "3", "cursor": first["cursor"]},
            )
            assert mismatch.status == 400
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_exact_primary_and_local_route_matrix(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, store, servers = await _fleet(
            tmp_path,
            {"beta": _engine("beta", []), "alpha": _engine("alpha", [])},
            primary="alpha",
        )
        try:
            for route in (
                "/api/nodes",
                "/api/choices/model",
                "/api/composition",
                "/api/templates",
                "/api/packs",
                "/api/diagnostics",
                "/api/assets",
                "/api/library",
                "/api/mounts",
                "/api/settings",
                "/api/memory",
                "/api/cache",
                "/assets",
                "/memory/status",
                "/cache/trim",
            ):
                response = await client.get(route)
                assert response.status == 200, route
                assert (await response.json())["engine"] == "alpha"
            response = await client.post("/api/queue/pause")
            assert response.status == 200
            assert (await response.json())["engine"] == "alpha"
            for route in (
                "/api/compat/comfy/prompt",
                "/api/compat/comfy/prompt?dryRun=1",
                "/api/compat/comfy/prompt/extra",
            ):
                for method in ("GET", "POST"):
                    assert (await client.request(method, route)).status == 404, route
            assert (await (await client.get("/supervisor/status")).json())["role"] == "ingress"
            assert (await client.get("/supervisor/not-real")).status == 404
            await store.claim_key("default", "client", "job", "alpha")
            response = await client.get("/api/values?clientId=client&jobId=job&nodeId=n&outputId=o")
            assert response.status == 200
            assert (await response.json())["engine"] == "alpha"
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_ingress_routes_are_engine_routes() -> None:
    # A client calls the ingress at the engine's own paths; a route the engine
    # moved or renamed would otherwise stop being routed by job ownership.
    catalog = json.loads(files("dinkster_protocol").joinpath("http_routes.json").read_text())
    engine = {
        (entry["method"], entry["path"])
        for entry in catalog["routes"]
        if entry["listener"] == "engine"
    }
    declared = {(endpoint.method, endpoint.path) for endpoint in ingress_routes}
    assert declared - engine == set()


def test_malformed_accepted_wire_and_removed_owner_fail_closed(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = web.Application()

        async def malformed(_: web.Request) -> web.Response:
            return web.json_response(["not", "a", "job"], status=202)

        app.router.add_post("/api/jobs", malformed)
        client, store, servers = await _fleet(tmp_path, {"alpha": app})
        try:
            response = await client.post("/api/jobs", json={"clientId": "c", "jobId": "j"})
            assert response.status == 502
            assert await store.lookup_key("default", "c", "j") == "alpha"
            assert await store.lookup_job("missing") is None
        finally:
            await _close(client, servers)

        stale = LeaseStore(tmp_path / "stale.sqlite3")
        await stale.claim_key("default", "c", "j", "removed-member")
        stale_client = TestClient(
            TestServer(
                create_ingress_app(
                    {"alpha": IngressMember("alpha", EngineLink(state="stopped"))},
                    "alpha",
                    stale,
                )
            )
        )
        await stale_client.start_server()
        try:
            response = await stale_client.get("/api/jobs/c/j")
            assert response.status == 503
            assert await response.json() == {
                "error": "engine-not-ready",
                "message": "The engine that owns this is not ready.",
                "engine": "removed-member",
                "state": "not-configured",
            }
            assert await stale.lookup_key("default", "c", "j") == "removed-member"
        finally:
            await stale_client.close()

    run_scenario(scenario())


def test_accepted_job_store_failure_is_structured_503(tmp_path: Path) -> None:
    class FailingStore(LeaseStore):
        async def record_job(self, job_ref: str, owner_id: str) -> None:
            raise LeaseStoreError("disk full")

    async def scenario() -> None:
        server = TestServer(_engine("alpha", []))
        await server.start_server()
        member = IngressMember(
            "alpha", EngineLink(state="ready", base_url=str(server.make_url("")))
        )
        store = FailingStore(tmp_path / "fleet.sqlite3")
        client = TestClient(TestServer(create_ingress_app({"alpha": member}, "alpha", store)))
        await client.start_server()
        try:
            response = await client.post("/api/jobs", json={"clientId": "c", "jobId": "j"})
            assert response.status == 503
            assert await response.json() == {
                "error": "ownership-store-unavailable",
                "message": "The fleet's job ownership store is unavailable.",
            }
            assert await store.lookup_key("default", "c", "j") == "alpha"
        finally:
            await client.close()
            await server.close()

    run_scenario(scenario())


def test_conditional_delete_requires_owner_and_ambiguous_failures_preserve(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = web.Application()

        async def missing(_: web.Request) -> web.Response:
            return web.json_response({}, status=404)

        app.router.add_get("/{tail:.*}", missing)
        client, store, servers = await _fleet(tmp_path, {"alpha": app})
        try:
            await store.claim_key("default", "c", "gone", "alpha")
            assert (await client.get("/api/jobs/c/gone")).status == 404
            assert await store.lookup_key("default", "c", "gone") == "alpha"
            assert not await store.delete_key_if_owner("default", "c", "gone", "beta")
            assert await store.delete_key_if_owner("default", "c", "gone", "alpha")
            assert await store.lookup_key("default", "c", "gone") is None
            await store.claim_key("default", "c", "kept", "alpha")
            # Closing the owner makes forwarding ambiguous; its lease remains.
            await servers[0].close()
            assert (await client.get("/api/jobs/c/kept")).status == 503
            assert await store.lookup_key("default", "c", "kept") == "alpha"
        finally:
            await client.close()

    run_scenario(scenario())


def test_ws_verbatim_filter_serialized_bounded_merge_and_member_reconnect(tmp_path: Path) -> None:
    # The old test relied on the unbounded upstream frame setting. This
    # remains a large legal frame; oversize closure has a dedicated proof.
    large_binary = b"x" * (2 * 1024 * 1024 + 1)

    def ws_engine(primary: bool, connections: list[int]) -> web.Application:
        app = web.Application()

        async def events(request: web.Request) -> web.WebSocketResponse:
            connection_number = len(connections)
            connections.append(1)
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            if primary and connection_number == 0:
                await ws.send_str("primary-text")
                await ws.send_bytes(large_binary)
                for index in range(96):
                    await ws.send_str(f"burst-{index}")
            elif not primary and connection_number == 0:
                await ws.send_str('{"kind":"broadcast"}')
                await ws.send_str('{"jobRef":"member-job","kind":"state"}')
                header = b'{"jobRef":"binary-job"}'
                await ws.send_bytes(len(header).to_bytes(4, "big") + header + b"payload")
            await ws.close()
            return ws

        app.router.add_get("/api/events", events)
        return app

    async def scenario() -> None:
        primary_connections: list[int] = []
        member_connections: list[int] = []
        client, _, servers = await _fleet(
            tmp_path,
            {
                "alpha": ws_engine(True, primary_connections),
                "beta": ws_engine(False, member_connections),
            },
        )
        try:
            ws = await client.ws_connect("/api/events", max_msg_size=0)
            received: list[str | bytes] = []
            async with asyncio.timeout(2):
                while len(received) < 100:
                    received.append((await ws.receive()).data)
                while len(primary_connections) < 2 or len(member_connections) < 2:
                    await asyncio.sleep(0.02)
            assert "primary-text" in received
            assert large_binary in received
            assert '{"jobRef":"member-job","kind":"state"}' in received
            assert any(isinstance(item, bytes) and b"binary-job" in item for item in received)
            assert '{"kind":"broadcast"}' not in received
            assert {f"burst-{index}" for index in range(96)} <= set(received)
            assert not ws.closed
            await ws.close()
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_streams_large_bodies_and_strips_hop_headers(tmp_path: Path) -> None:
    upload_chunks = [
        b"a" * (INGRESS_CLIENT_MAX_SIZE_BYTES // 2 + 1),
        b"b" * (INGRESS_CLIENT_MAX_SIZE_BYTES // 2 + 1),
    ]
    download_chunks = [b"download-one" * (128 * 1024), b"download-two" * (128 * 1024)]
    first_upload_received = asyncio.Event()
    first_download_received = asyncio.Event()
    seen: dict[str, object] = {}
    app = web.Application(client_max_size=16 * 1024 * 1024)

    async def transfer(request: web.Request) -> web.StreamResponse:
        chunks = [await request.content.readany()]
        first_upload_received.set()
        chunks.extend([chunk async for chunk in request.content.iter_any()])
        seen["body"] = b"".join(chunks)
        seen["header_names"] = {name.lower() for name in request.headers}
        response = web.StreamResponse(
            headers={
                "Connection": "X-Response-Hop, close",
                "Proxy-Authenticate": "removed",
                "X-Response-Hop": "secret",
            }
        )
        response.headers.add("Connection", "X-Response-Hop-Two")
        response.headers.add("X-Response-Hop-Two", "secret")
        response.headers.add("Set-Cookie", "one=1")
        response.headers.add("Set-Cookie", "two=2")
        await response.prepare(request)
        await response.write(download_chunks[0])
        await first_download_received.wait()
        await response.write(download_chunks[1])
        await response.write_eof()
        return response

    app.router.add_put("/api/assets/upload", transfer)

    async def scenario() -> None:
        async def upload() -> AsyncIterator[bytes]:
            yield upload_chunks[0]
            await first_upload_received.wait()
            yield upload_chunks[1]

        client, _, servers = await _fleet(tmp_path, {"alpha": app})
        try:
            async with asyncio.timeout(3):
                headers = CIMultiDict(
                    {
                        "Connection": "X-Hop",
                        "X-Hop": "secret",
                        "Proxy-Authorization": "secret",
                        "Proxy-Custom": "removed",
                        "TE": "trailers",
                    }
                )
                headers.add("Connection", "X-Hop-Two")
                headers.add("X-Hop-Two", "secret")
                response = await client.put(
                    "/api/assets/upload",
                    data=upload(),
                    headers=headers,
                )
                first_download = await response.content.readany()
                assert first_download
                first_download_received.set()
                received = first_download + await response.read()
                assert response.status == 200
                assert received == b"".join(download_chunks)
                assert seen["body"] == b"".join(upload_chunks)
                header_names = cast("set[str]", seen["header_names"])
                assert "x-hop" not in header_names
                assert "x-hop-two" not in header_names
                assert "proxy-authorization" not in header_names
                assert "proxy-custom" not in header_names
                assert "te" not in header_names
                assert "Connection" not in response.headers
                assert "Proxy-Authenticate" not in response.headers
                assert "X-Response-Hop" not in response.headers
                assert "X-Response-Hop-Two" not in response.headers
                assert response.headers.getall("Set-Cookie") == ["one=1", "two=2"]
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_submit_request_and_accepted_response_body_caps(tmp_path: Path) -> None:
    request_limit = 2 * 1024 * 1024 + 137
    response_limit = INGRESS_ACCEPTED_RESPONSE_LIMIT_BYTES

    def request_body(job_id: str, size: int) -> bytes:
        prefix = f'{{"clientId":"c","jobId":"{job_id}","padding":"'.encode()
        suffix = b'"}'
        body = prefix + b"x" * (size - len(prefix) - len(suffix)) + suffix
        assert len(body) == size
        return body

    def accepted_body(job_id: str, size: int) -> bytes:
        prefix = (
            f'{{"clientId":"c","jobId":"{job_id}","jobRef":"ref-{job_id}","padding":"'
        ).encode()
        suffix = b'"}'
        body = prefix + b"x" * (size - len(prefix) - len(suffix)) + suffix
        assert len(body) == size
        return body

    app = web.Application(client_max_size=16 * 1024 * 1024)

    async def submit(request: web.Request) -> web.Response:
        body = await request.json()
        job_id = cast("str", body["jobId"])
        size = response_limit + 1 if job_id == "response-over" else response_limit
        response = web.Response(
            body=accepted_body(job_id, size),
            status=202,
            headers={"Connection": "X-Buffered-Hop", "X-Buffered-Hop": "secret"},
        )
        response.headers.add("Connection", "X-Buffered-Hop-Two")
        response.headers.add("X-Buffered-Hop-Two", "secret")
        return response

    app.router.add_post("/api/jobs", submit)

    async def scenario() -> None:
        client, _, servers = await _fleet(
            tmp_path, {"alpha": app}, workflow_body_limit=request_limit
        )
        try:
            exact_request = await client.post(
                "/api/jobs", data=request_body("request-exact", request_limit)
            )
            assert exact_request.status == 202
            over_request = await client.post(
                "/api/jobs", data=request_body("request-over", request_limit + 1)
            )
            assert over_request.status == 413
            assert await over_request.json() == {
                "error": "request-entity-too-large",
                "message": f"The request body is larger than {request_limit} bytes.",
            }

            exact_response = await client.post(
                "/api/jobs", data=request_body("response-exact", 128)
            )
            assert exact_response.status == 202
            assert len(await exact_response.read()) == response_limit
            assert "Connection" not in exact_response.headers
            assert "X-Buffered-Hop" not in exact_response.headers
            assert "X-Buffered-Hop-Two" not in exact_response.headers
            over_response = await client.post("/api/jobs", data=request_body("response-over", 128))
            assert over_response.status == 502
            assert (await over_response.json())["error"] == "accepted-body-too-large"
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_upstream_failure_after_prepare_truncates_downstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = web.Application()
    not_ready_calls = 0
    original_not_ready = ingress_module._not_ready

    def tracked_not_ready(member: IngressMember) -> web.Response:
        nonlocal not_ready_calls
        not_ready_calls += 1
        return original_not_ready(member)

    monkeypatch.setattr(ingress_module, "_not_ready", tracked_not_ready)

    async def transfer(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"first-chunk")
        assert request.transport is not None
        request.transport.close()
        return response

    app.router.add_get("/api/assets/file", transfer)

    async def scenario() -> None:
        client, _, servers = await _fleet(tmp_path, {"alpha": app})
        try:
            response = await client.get("/api/assets/file")
            assert response.status == 200
            assert await response.content.readexactly(len(b"first-chunk")) == b"first-chunk"
            with pytest.raises(aiohttp.ClientPayloadError):
                await response.read()
            assert not_ready_calls == 0
        finally:
            await _close(client, servers)

    run_scenario(scenario())


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("binary", [False, True])
def test_upstream_event_frame_boundaries_and_refusal(
    tmp_path: Path, fleet: bool, binary: bool
) -> None:
    from dinkster_server.events import encode_binary_event

    app = web.Application()
    sizes = (
        4 * 1024 * 1024 + 137,
        INGRESS_EVENT_FRAME_LIMIT_BYTES - 1,
        INGRESS_EVENT_FRAME_LIMIT_BYTES,
    )
    acknowledgements = [asyncio.Event() for _ in sizes]

    def payload(size: int) -> str | bytes:
        if binary:
            event: dict[str, object] = {
                "type": "node_event",
                "event": "preview",
                "jobRef": "r",
                "data": {"mime": "image/png"},
                "_blob": b"",
            }
            event["_blob"] = b"x" * (size - len(encode_binary_event(event)))
            return encode_binary_event(event)
        event = {"type": "node_finished", "jobRef": "r", "resultOffers": {"out": ""}}
        empty = json.dumps(event)
        return empty.replace('"out": ""', '"out": "' + "x" * (size - len(empty.encode())) + '"')

    async def events(request: web.Request) -> web.WebSocketResponse:
        if request.query.get("oversized"):
            return await oversized(request)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        for size, acknowledged in zip(sizes, acknowledgements, strict=True):
            frame = payload(size)
            if isinstance(frame, bytes):
                await ws.send_bytes(frame)
            else:
                await ws.send_str(frame)
            await acknowledged.wait()
        # Protected-only pressure must drain accepted frames before refusing.
        for index in range(96):
            await ws.send_json({"type": "node_finished", "jobRef": "r", "nodeId": str(index)})
        await ws.close(code=WSCloseCode.TRY_AGAIN_LATER)
        return ws

    async def oversized(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        frame = payload(INGRESS_EVENT_FRAME_LIMIT_BYTES + 1)
        if isinstance(frame, bytes):
            await ws.send_bytes(frame)
        else:
            await ws.send_str(frame)
        await ws.close()
        return ws

    app.router.add_get("/api/events", events)

    async def scenario() -> None:
        if fleet:
            client, _, servers = await _fleet(tmp_path, {"alpha": app})
        else:
            server = TestServer(app)
            await server.start_server()
            servers = [server]
            client = TestClient(
                TestServer(
                    create_supervisor_app(
                        EngineLink(state="ready", base_url=str(server.make_url("")))
                    )
                )
            )
            await client.start_server()
        try:
            ws = await client.ws_connect("/api/events", max_msg_size=0)
            for size, acknowledged in zip(sizes, acknowledgements, strict=True):
                message = await ws.receive(timeout=10)
                assert message.type == (WSMsgType.BINARY if binary else WSMsgType.TEXT)
                assert message.data == payload(size)
                acknowledged.set()
            for index in range(96):
                assert await ws.receive_json(timeout=10) == {
                    "type": "node_finished",
                    "jobRef": "r",
                    "nodeId": str(index),
                }
            assert (await ws.receive(timeout=10)).type == WSMsgType.CLOSE
            assert ws.close_code == WSCloseCode.TRY_AGAIN_LATER
            ws = await client.ws_connect("/api/events?oversized=1", max_msg_size=0)
            message = await ws.receive(timeout=10)
            assert message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED}
            assert ws.close_code == WSCloseCode.MESSAGE_TOO_BIG
        finally:
            await _close(client, servers)

    run_scenario(scenario())


def test_history_fanout_is_concurrent_and_times_out_by_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()
    concurrent_release = asyncio.Event()
    concurrent_requests = 0

    def engine(*, hangs: bool = False, prove_concurrency: bool = False) -> web.Application:
        app = web.Application()

        async def history(_: web.Request) -> web.Response:
            nonlocal concurrent_requests
            if hangs:
                await release.wait()
            elif prove_concurrency:
                concurrent_requests += 1
                if concurrent_requests == 2:
                    concurrent_release.set()
                await concurrent_release.wait()
            return web.json_response({"records": []})

        app.router.add_get("/api/history", history)
        return app

    async def scenario() -> None:
        client, _, servers = await _fleet(
            tmp_path,
            {
                "alpha": engine(prove_concurrency=True),
                "beta": engine(prove_concurrency=True),
            },
        )
        try:
            response = await asyncio.wait_for(client.get("/api/history?scope=local"), 2)
            assert response.status == 200
            assert concurrent_requests == 2
        finally:
            await _close(client, servers)

        monkeypatch.setattr(ingress_module, "_FANOUT_TIMEOUT", 0.15)
        client, _, servers = await _fleet(tmp_path, {"alpha": engine(), "beta": engine(hangs=True)})
        try:
            response = await asyncio.wait_for(client.get("/api/history?scope=local"), 2)
            assert response.status == 503
            assert not release.is_set()
            assert (await response.json())["members"] == [
                {"engine": "beta", "state": "unreachable"}
            ]
        finally:
            release.set()
            await _close(client, servers)

    run_scenario(scenario())
