"""Native account flow against local identity HTTP contracts, never production."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from dataclasses import replace
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

import pytest
from aiohttp import (
    ClientSession,
    ServerDisconnectedError,
    TCPConnector,
    WSMsgType,
    WSServerHandshakeError,
    web,
)
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_library import AsyncLibraryClient, LibraryClient
from dinkster_server.auth import (
    BROWSER_ORIGINS_KEY,
    Principal,
    install_auth,
    principal_for,
)
from dinkster_server.machines import INSTALL_ACCOUNT_KEY
from dinkster_server.projects import PROJECTS_KEY, project_request
from dinkster_supervisor.home import Home, create_home_app
from dinkster_supervisor.station_process import NativeStationProcess
from dinkster_supervisor.supervisor import EngineLink, EngineProcess, create_supervisor_app

from dinkster.account import (
    AccountError,
    AccountSession,
    AccountSignIn,
    AccountSignInDenied,
    AccountSignInExpired,
)
from dinkster.account_api import add_account_routes
from dinkster.cli import main
from dinkster.partner_run import PartnerRuns, _PartnerRun
from dinkster.services import resolve_services
from tests.async_scenarios import run_scenario

PROJECT = "89790f18-fdad-4f48-bf67-823fdddb89da"
MACHINE_CLIENT = "native-machine-client"
MACHINE_REQUEST = "urn:dinkster:machine-request:pending-sign-in"
MACHINE_CODE = "KQ7M-2XPD"


def test_browser_partner_run_files_renewal_and_termination(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from uuid import uuid4

    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    import dinkster.partner_run as partner_run

    clock = [10000]
    monkeypatch.setattr(partner_run, "time", SimpleNamespace(time=lambda: clock[0]))

    async def scenario():
        claims = {}
        manifest = {"version": 1, "steps": [{"id": "step", "model": "approved-model"}]}
        calls = [{"path": "loop[*]/paid"}]
        pass_id = "5f142b08-794c-4b28-a52c-6c753dff825a"
        registered = False
        ended = False
        bad_manifest = False
        pause_renewal = False
        unavailable = False
        extend_deadline = False
        derive_calls = False
        authority_ended = asyncio.Event()
        renewal_entered = asyncio.Event()
        release_renewal = asyncio.Event()
        latest = "first-access"

        def grant():
            return {"id": pass_id, "access_token": latest, "renewal_token": "renew-only"}

        async def identity_request(request):
            nonlocal latest, ended
            assert "Cookie" not in request.headers
            if unavailable:
                raise web.HTTPServiceUnavailable()
            token = request.headers.get("Authorization")
            if request.path.endswith("/introspect"):
                if ended or token != f"Bearer {latest}":
                    raise web.HTTPUnauthorized()
                return web.json_response(claims)
            assert token == "Bearer renew-only"
            if request.method == "DELETE":
                ended = True
                authority_ended.set()
                return web.Response(status=204)
            if pause_renewal:
                renewal_entered.set()
                await release_renewal.wait()
            if ended or clock[0] >= claims["deadline"]:
                raise web.HTTPUnauthorized()
            latest = "renewed-access"
            claims["iat"] = clock[0]
            if extend_deadline:
                claims["deadline"] += 100
            claims["exp"] = min(clock[0] + 100, claims["deadline"])
            return web.json_response(grant())

        async def gateway_request(request):
            nonlocal registered, ended
            assert "Cookie" not in request.headers
            if unavailable:
                raise web.HTTPServiceUnavailable()
            if request.headers["Authorization"] != f"Bearer {latest}":
                raise web.HTTPUnauthorized()
            proof = request.headers["X-Dinkster-Run-Proof"].split(".")

            def decode(value):
                return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

            try:
                Ed25519PublicKey.from_public_bytes(decode(claims["engine_public_key"])).verify(
                    decode(proof[2]), f"{proof[0]}.{proof[1]}".encode()
                )
            except InvalidSignature:
                pytest.fail("Engine proof signature did not verify")
            raw = await request.read()
            payload = json.loads(decode(proof[1]))
            assert payload == {
                "iat": clock[0],
                "method": request.method,
                "url": str(request.url),
                "body_sha256": hashlib.sha256(raw).hexdigest(),
                "token_sha256": hashlib.sha256(latest.encode()).hexdigest(),
                "headers": {"content-type": "application/json"} if raw else {},
            }
            if request.method == "DELETE":
                ended = True
                return web.Response(status=204)
            if ended:
                raise web.HTTPForbidden()
            if request.method == "PUT":
                assert json.loads(raw) == manifest
                registered = True
                return web.Response(status=204)
            assert registered
            if derive_calls:
                return web.json_response(
                    {
                        "manifest": {
                            "version": 1,
                            "steps": [
                                {
                                    "id": call["id"],
                                    "model": call["inputs"]["model"],
                                    "maxInvocations": call["maxInvocations"],
                                }
                                for call in json.loads(raw)
                            ],
                        }
                    }
                )
            assert json.loads(raw) == calls
            return web.json_response({"manifest": {} if bad_manifest else manifest})

        app = web.Application()
        app.router.add_route("*", "/v1/run-passes/{tail:.*}", identity_request)
        app.router.add_route("*", "/v1/runs/{tail:.*}", gateway_request)
        app.router.add_post("/v1/run-manifests", gateway_request)
        async with TestServer(app) as server:
            base = str(server.make_url("")).rstrip("/")
            services = resolve_services(identity_base=base, catalog_base=base)

            def execution(job_ref=None):
                nonlocal registered, ended, latest
                registered, ended, latest = False, False, "first-access"
                run = _PartnerRun(services, tmp_path / "runs", job_ref or uuid4().hex, PROJECT)
                digest = hashlib.sha256(
                    json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                claims.clear()
                claims.update(
                    run.authorization_request(digest),
                    iss=base,
                    aud="gateway:run",
                    purpose="partner-run",
                    pass_id=pass_id,
                    sub="browser-person",
                    acct=PROJECT,
                    org=None,
                    iat=clock[0],
                    exp=clock[0] + 100,
                    deadline=clock[0] + 180,
                )
                return run

            run = execution()
            await run.start(grant(), manifest, calls)
            worker = json.loads(run.path.read_text())
            assert worker["access_token"] == "first-access"
            assert worker["step_paths"] == ["loop[*]/paid"]
            assert "renew-only" not in run.path.read_text()
            if os.name != "nt":
                assert run.path.stat().st_mode & 0o777 == 0o600
            with pytest.raises(AccountError, match="already consumed"):
                await run.start(grant(), manifest, calls)
            clock[0] += 50
            await run.refresh()
            assert json.loads(run.path.read_text())["access_token"] == "renewed-access"
            clock[0] = claims["deadline"]
            with pytest.raises(AccountError):
                await run.refresh()
            assert ended and not run.path.exists()
            await run.refresh()

            run = execution()
            await run.start(grant(), manifest, calls)
            extend_deadline = True
            clock[0] += 50
            with pytest.raises(AccountError, match="changed during renewal"):
                await run.refresh()
            assert ended and not run.path.exists()
            async with ClientSession() as client:
                response = await client.post(
                    base + "/v1/run-passes/introspect",
                    headers={"Authorization": "Bearer renewed-access"},
                )
                assert response.status == 401
            await run.refresh()
            assert not run.path.exists()
            extend_deadline = False

            for field in ("project_id", "run_id", "engine_public_key", "manifest_digest"):
                run = execution()
                claims[field] = "wrong-binding"
                with pytest.raises(AccountError, match="does not match"):
                    await run.start(grant(), manifest, calls)
                assert not registered and not run.path.exists()

            run = execution()
            bad_manifest = True
            with pytest.raises(AccountError, match="call plan differs"):
                await run.start(grant(), manifest, calls)
            assert ended and not run.path.exists()
            bad_manifest = False

            run = execution()
            await run.start(grant(), manifest, calls)
            unavailable = True
            with pytest.raises(AccountError, match="termination is unconfirmed"):
                await run.finish()
            assert not run.path.exists() and not ended
            unavailable = False
            await run.finish()
            assert ended

            run = execution()
            await run.start(grant(), manifest, calls)
            run.path.unlink()
            run.path.mkdir()
            try:
                with pytest.raises(OSError):
                    await run.finish()
                async with ClientSession() as client:
                    response = await client.post(
                        base + "/v1/run-passes/introspect",
                        headers={"Authorization": "Bearer first-access"},
                    )
                    assert response.status == 401
                assert ended and run.path.is_dir()
                await run.refresh()
                assert run.path.is_dir()
            finally:
                run.path.rmdir()
                await run.finish()

            run = execution()
            await run.start(grant(), manifest, calls)
            pause_renewal = True
            clock[0] += 50
            renewal = asyncio.create_task(run.refresh())
            await renewal_entered.wait()
            await run.finish()
            assert ended and not run.path.exists()
            release_renewal.set()
            with pytest.raises(AccountError):
                await renewal
            assert not run.path.exists()
            with pytest.raises(AccountError, match="ended"):
                await run.start(grant(), manifest, calls)

            pause_renewal = False
            ticks = asyncio.Queue()
            waiting = asyncio.Queue()

            async def wait_for_tick(delay):
                waiting.put_nowait(delay)
                await ticks.get()

            monkeypatch.setattr(partner_run, "sleep", wait_for_tick)
            run = execution()
            await run.start(grant(), manifest, calls)
            try:
                async with asyncio.timeout(10):
                    await waiting.get()
                    clock[0] += 50
                    ticks.put_nowait(None)
                    await waiting.get()
                assert json.loads(run.path.read_text())["access_token"] == "renewed-access"
            finally:
                await run.finish()
            assert ended and not run.path.exists()
            async with ClientSession() as client:
                response = await client.post(
                    base + "/v1/run-passes/introspect",
                    headers={"Authorization": "Bearer renewed-access"},
                )
                assert response.status == 401

            run = execution()
            pause_renewal = True
            renewal_entered.clear()
            release_renewal.clear()
            await run.start(grant(), manifest, calls)
            try:
                async with asyncio.timeout(10):
                    await waiting.get()
                    clock[0] += 50
                    ticks.put_nowait(None)
                    await renewal_entered.wait()
                    await run.finish()
                assert ended and not run.path.exists()
            finally:
                release_renewal.set()
                await run.finish()

            from dinkster_server import create_app

            from tests.test_server import SCHEMAS, echo_graph, make_engine, submit_body

            pause_renewal = False
            prepared = asyncio.Event()
            release_preparation = asyncio.Event()
            authority_ended = asyncio.Event()
            runs = {}

            async def prepare(job_ref, _link):
                run = execution(job_ref)
                runs[job_ref] = run
                await run.start(grant(), manifest, calls)
                prepared.set()
                try:
                    await release_preparation.wait()
                except asyncio.CancelledError:
                    await release_preparation.wait()
                    raise

            async def finish(job_ref):
                run = runs.get(job_ref)
                if run is not None:
                    await run.finish()
                    authority_ended.set()

            app = create_app(
                make_engine,
                SCHEMAS,
                prepare_remote_run=prepare,
                finish_remote_run=finish,
            )
            async with TestClient(TestServer(app)) as client:
                cancellation = None
                try:
                    async with asyncio.timeout(10):
                        response = await client.post(
                            "/api/jobs", json=submit_body(echo_graph("local"), ["s"])
                        )
                        assert response.status == 202, await response.text()
                        job_ref = (await response.json())["runId"]
                        await prepared.wait()
                        run = runs[job_ref]
                        assert run.path.is_file()
                        cancellation = asyncio.create_task(client.delete("/api/jobs/c1/j1"))
                        await authority_ended.wait()
                        assert not run.path.exists()
                        assert not cancellation.done()
                        async with ClientSession() as identity_client:
                            response = await identity_client.post(
                                base + "/v1/run-passes/introspect",
                                headers={"Authorization": "Bearer first-access"},
                            )
                            assert response.status == 401
                        release_preparation.set()
                        response = await cancellation
                        assert response.status == 200, await response.text()
                        while True:
                            status = await (await client.get("/api/jobs/c1/j1")).json()
                            if status["state"] in {"completed", "failed", "cancelled"}:
                                break
                            await asyncio.sleep(0.005)
                        assert status["state"] == "cancelled", status
                        assert not run.path.exists()
                        with pytest.raises(AccountError, match="ended"):
                            await run.start(grant(), manifest, calls)
                finally:
                    release_preparation.set()
                    if cancellation is not None:
                        await asyncio.gather(cancellation, return_exceptions=True)

            from dinkster_caches import MemoryLRUCache
            from dinkster_engine import Engine
            from dinkster_graph import Graph, GraphNode, graph_to_wire
            from dinkster_protocol import GRAPH_COMPILE_RESULT_TYPE
            from dinkster_schema import Input, Node, NodeSchema, Output, build_node_types
            from dinkster_server.projects import add_project_routes
            from dinkster_values import TypeRegistry, register_core_types
            from dinkster_workers import InProcessWorker

            from tests.test_server import NODES, STRING, compiler_runtime, poll_job

            derive_calls = True
            pause_renewal = False
            directory = tmp_path / "queued-runs"
            submitted = asyncio.Event()
            entered = asyncio.Event()
            prepared = asyncio.Event()
            grant_cancelled = asyncio.Event()
            release_execution = asyncio.Event()
            release_preparation = asyncio.Event()
            release_grant = asyncio.Event()
            observed = []
            mode = "allowed"
            manifest = {
                "version": 1,
                "steps": [
                    {
                        "id": hashlib.sha256(b"paid").hexdigest(),
                        "model": "compiled-approved",
                        "maxInvocations": 1,
                    }
                ],
            }

            class Paid(Node):
                @classmethod
                def define_schema(cls):
                    return NodeSchema(
                        "dinkster.remote.nanobanana.image",
                        body=(Input("model", STRING), Output("image", STRING)),
                        idempotent=False,
                    )

                @classmethod
                async def execute(cls, *, model):
                    observed.append(model)
                    entered.set()
                    await release_execution.wait()
                    return cls.outputs(image=model)

            schemas = {**SCHEMAS, Paid.define_schema().node_type: Paid.define_schema()}

            async def compile_transport(generation, wire, targets):
                graph = json.loads(json.dumps(wire))
                if "paid" in graph["nodes"]:
                    graph["nodes"]["paid"]["inputs"]["model"] = (
                        "compiled-" + graph["nodes"]["paid"]["inputs"]["model"]
                    )
                return {
                    "type": GRAPH_COMPILE_RESULT_TYPE,
                    "requestId": "queue-compile",
                    "blobs": [],
                    "generationKey": generation,
                    "graph": graph,
                    "targets": list(targets),
                    "passCount": 1,
                    "attemptedGeneratedCounts": [0],
                    "origins": [],
                }

            def queue_engine(on_event):
                registry = TypeRegistry()
                register_core_types(registry)
                worker = InProcessWorker(build_node_types([*NODES, Paid]), registry)
                runtime = replace(
                    compiler_runtime(
                        Engine(
                            schemas=schemas,
                            registry=registry,
                            worker=worker,
                            cache=MemoryLRUCache(),
                        )
                    ),
                    graph_compile_transport=compile_transport,
                )
                return Engine(
                    schemas=schemas,
                    registry=registry,
                    worker=worker,
                    cache=MemoryLRUCache(),
                    on_event=on_event,
                    pin_execution=lambda: runtime,
                )

            async def relink_project() -> None:
                current = (await helper.call("projects.get", id="film"))["project"]
                assert isinstance(current, dict)
                await helper.call(
                    "projects.patch",
                    id="film",
                    revision=current["revision"],
                    patch={"accountProject": {"issuer": base, "id": str(uuid4())}},
                )

            async def receive_grant(binding, planned):
                nonlocal registered, ended, latest
                if mode != "spent":
                    registered, ended, latest = False, mode == "revoked", "first-access"
                    claims.clear()
                    claims.update(
                        binding,
                        manifest_digest=hashlib.sha256(
                            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
                        ).hexdigest(),
                        iss=base,
                        aud="gateway:run",
                        purpose="partner-run",
                        pass_id=pass_id,
                        sub="browser-person",
                        iat=clock[0],
                        exp=clock[0] if mode == "expired" else clock[0] + 100,
                        deadline=clock[0] + 180,
                    )
                submitted.set()
                if mode == "late-grant":
                    try:
                        await release_grant.wait()
                    except asyncio.CancelledError:
                        grant_cancelled.set()
                        await release_grant.wait()
                if mode == "changed":
                    # An internal delivery callback cannot rewrite admitted selectors.
                    planned[0]["inputs"]["model"] = "compiled-approved"
                if mode == "relinked":
                    await relink_project()
                return grant(), manifest

            async def prepare_project(_project):
                prepared.set()
                if mode == "relinked-preparation":
                    await relink_project()
                if mode == "cancel-preparation":
                    try:
                        await release_preparation.wait()
                    except asyncio.CancelledError:
                        await release_preparation.wait()
                        raise

            manager = PartnerRuns(services, directory, receive_grant)
            with pytest.raises(ValueError, match="cannot use native account"):
                create_app(queue_engine, schemas, partner_runs=manager, prepare_remote_run=prepare)
            app = create_app(
                queue_engine,
                schemas,
                partner_runs=manager,
                prepare_project_run=prepare_project,
            )
            add_project_routes(app, tmp_path / "queued-library", engine_version="0.0.17")
            async with TestClient(TestServer(app)) as client:
                helper = app[PROJECTS_KEY]
                project = (await helper.call("projects.register", id="film"))["project"]
                assert isinstance(project, dict)
                await helper.call(
                    "projects.patch",
                    id="film",
                    revision=project["revision"],
                    patch={"accountProject": {"issuer": base, "id": PROJECT}},
                )
                for mode in (
                    "allowed",
                    "spent",
                    "changed",
                    "expired",
                    "revoked",
                    "renewal",
                    "extended-deadline",
                    "refused-renewal",
                    "cancel-preparation",
                    "late-grant",
                    "relinked",
                    "relinked-preparation",
                ):
                    submitted.clear()
                    entered.clear()
                    prepared.clear()
                    authority_ended.clear()
                    release_execution.clear()
                    release_preparation.clear()
                    release_grant.clear()
                    refused = mode in {
                        "spent",
                        "changed",
                        "expired",
                        "revoked",
                        "relinked",
                        "relinked-preparation",
                    }
                    if refused:
                        release_execution.set()
                    ticks = asyncio.Queue()
                    waiting = asyncio.Queue()
                    before = len(observed)
                    cancellation = None
                    async with asyncio.timeout(10):
                        try:
                            response = await client.post(
                                "/api/jobs",
                                json={
                                    "clientId": "c1",
                                    "jobId": mode,
                                    "project": "film",
                                    "graph": graph_to_wire(
                                        Graph(
                                            {
                                                "paid": GraphNode(
                                                    Paid.define_schema().node_type,
                                                    {
                                                        "model": "changed"
                                                        if mode == "changed"
                                                        else "approved"
                                                    },
                                                )
                                            }
                                        )
                                    ),
                                    "targets": ["paid"],
                                },
                            )
                            assert response.status == 202, await response.text()
                            job_ref = (await response.json())["runId"]
                            path = directory / hashlib.sha256(job_ref.encode()).hexdigest()
                            await submitted.wait()
                            if refused:
                                status = await poll_job(client, mode)
                                assert status["state"] == "failed", status
                                assert prepared.is_set() == (mode == "relinked-preparation")
                                assert not entered.is_set()
                                assert len(observed) == before and not path.exists()
                                continue
                            if mode == "late-grant":
                                cancellation = asyncio.create_task(
                                    client.delete(f"/api/jobs/c1/{mode}")
                                )
                                await grant_cancelled.wait()
                                release_grant.set()
                                await authority_ended.wait()
                                response = await cancellation
                                assert response.status == 200, await response.text()
                                assert not prepared.is_set() and not entered.is_set()
                                assert not path.exists()
                                status = await (await client.get(f"/api/jobs/c1/{mode}")).json()
                                assert status["state"] == "cancelled", status
                                continue
                            await prepared.wait()
                            assert path.is_file()
                            assert json.loads(path.read_text())["step_paths"] == ["paid"]
                            if mode == "cancel-preparation":
                                cancellation = asyncio.create_task(
                                    client.delete(f"/api/jobs/c1/{mode}")
                                )
                                await authority_ended.wait()
                                assert not path.exists() and not cancellation.done()
                                assert not entered.is_set()
                                release_preparation.set()
                                response = await cancellation
                                assert response.status == 200, await response.text()
                                assert not path.exists()
                                status = await (await client.get(f"/api/jobs/c1/{mode}")).json()
                                assert status["state"] == "cancelled", status
                                continue
                            await entered.wait()
                            assert observed[-1] == "compiled-approved"
                            await waiting.get()
                            if mode in {"renewal", "extended-deadline", "refused-renewal"}:
                                extend_deadline = mode == "extended-deadline"
                                if mode == "refused-renewal":
                                    ended = True
                                clock[0] += 50
                                ticks.put_nowait(None)
                                if mode == "renewal":
                                    await waiting.get()
                                    assert (
                                        json.loads(path.read_text())["access_token"]
                                        == "renewed-access"
                                    )
                                else:
                                    while path.exists():
                                        await asyncio.sleep(0.005)
                                    assert ended
                            release_execution.set()
                            status = await poll_job(client, mode)
                            assert status["state"] == (
                                "failed"
                                if mode in {"extended-deadline", "refused-renewal"}
                                else "completed"
                            ), status
                            assert ended and not path.exists()
                        finally:
                            extend_deadline = False
                            release_grant.set()
                            release_preparation.set()
                            release_execution.set()
                            if cancellation is not None:
                                await asyncio.gather(cancellation, return_exceptions=True)
                submitted.clear()
                response = await client.post(
                    "/api/jobs",
                    json=submit_body(echo_graph("local-without-account"), ["s"], jobId="local"),
                )
                assert response.status == 202, await response.text()
                assert (await poll_job(client, "local"))["state"] == "completed"
                assert not submitted.is_set()

    run_scenario(scenario())


def _legacy_selection(
    session: AccountSession, project: str = PROJECT, token: str = "legacy-bearer"
) -> None:
    state = json.loads(session.state_path.read_text())
    state.update(project_id=project, gateway_expires_at=time.time() + 600)
    session.state_path.write_text(json.dumps(state))
    session.token_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    session.token_path.write_text(token)
    session.token_path.chmod(0o600)


@pytest.fixture
def identity():
    observed: dict = {"requests": [], "challenge": "", "deny": False, "redirect": False}

    class Identity(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def reply(self, value, status=200):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def do_GET(self):
            observed["requests"].append((self.path, self.headers.get("Authorization")))
            assert not self.headers.get("Cookie")
            assert self.headers.get("Authorization") in {"Bearer oauth-first", "Bearer oauth-next"}
            if observed["redirect"]:
                self.send_response(302)
                self.send_header("Location", observed["base"] + "/not-allowed")
                self.end_headers()
                return
            if self.path == "/userinfo":
                if observed.get("profile_entered") is not None:
                    observed["profile_entered"].set()
                    assert observed["profile_release"].wait(5)
                if observed.get("profile_denied"):
                    self.reply({"error": "private-provider-detail"}, 403)
                    return
                self.reply(
                    {
                        "sub": observed.get("subject", "account-id"),
                        "name": observed.get("name", "  Test Person  "),
                        "email": observed.get("email", " person@example.test "),
                        "picture": "https://images.example.test/avatar.png",
                        "access_token": "must-not-leak",
                        "refresh_token": "must-not-leak",
                    }
                )
                return
            offset = parse_qs(urlsplit(self.path).query)["offset"][0]
            rows = (
                [
                    {
                        "id": f"00000000-0000-0000-0000-{index:012d}",
                        "display_name": f"Project {index}",
                    }
                    for index in range(100)
                ]
                if offset == "0"
                else [
                    {
                        "id": PROJECT,
                        "display_name": "My project",
                        **observed.get("project_extra", {}),
                    }
                ]
            )
            self.reply(rows)

        def do_DELETE(self):
            observed["requests"].append((self.path, self.headers.get("Authorization")))
            self.reply({"revoked": True})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            assert not self.headers.get("Cookie")
            observed["requests"].append((self.path, self.headers.get("Authorization")))
            if self.path == "/register":
                document = json.loads(raw)
                assert document["scope"] == "openid profile email projects:gateway offline_access"
                assert document["token_endpoint_auth_method"] == "none"
                assert document["grant_types"] == ["authorization_code", "refresh_token"]
                assert document["redirect_uris"][0].startswith("http://127.0.0.1:")
                self.reply({"client_id": "public-install-client"})
            elif self.path == "/oauth/machine-requests":
                observed.setdefault("machine_requests", []).append(parse_qs(raw.decode()))
                self.reply(
                    {
                        "request_uri": MACHINE_REQUEST,
                        "user_code": MACHINE_CODE,
                        "expires_in": observed.get("machine_lifetime", 600),
                    },
                    201,
                )
            elif self.path == "/revoke":
                if observed.get("revoke_down"):
                    self.connection.close()
                    return
                observed.setdefault("revocations", []).append(parse_qs(raw.decode()))
                self.reply({})
            elif self.path == "/oauth/machine-requests/cancel":
                observed.setdefault("machine_cancels", []).append(parse_qs(raw.decode()))
                self.send_response(204)
                self.end_headers()
            elif self.path == "/token":
                fields = parse_qs(raw.decode())
                if observed.get("lost_refresh") and fields["grant_type"] == ["refresh_token"]:
                    self.connection.close()
                    return
                assert fields["client_id"] == [observed.get("client_id", "public-install-client")]
                if fields["grant_type"] == ["authorization_code"]:
                    assert fields["code"] == ["one-use-code"]
                    challenge = (
                        base64.urlsafe_b64encode(
                            hashlib.sha256(fields["code_verifier"][0].encode()).digest()
                        )
                        .rstrip(b"=")
                        .decode()
                    )
                    assert challenge == observed["challenge"]
                    if "exchange_started" in observed:
                        observed["exchange_started"].set()
                        assert observed["exchange_continue"].wait(timeout=5)
                    access, refresh = "oauth-first", "refresh-first"
                else:
                    assert fields["refresh_token"] == ["refresh-first"]
                    access, refresh = "oauth-next", "refresh-next"
                self.reply(
                    {
                        "access_token": access,
                        "refresh_token": refresh,
                        "scope": observed.get(
                            "scope", "openid profile email projects:gateway offline_access"
                        ),
                        "token_type": "Bearer",
                        "expires_in": 30
                        if access == "oauth-first"
                        else observed.get("oauth_lifetime", 600),
                    }
                )
            else:
                project = self.path.split("/")[4]
                assert self.path == f"/v1/oauth/projects/{project}/gateway-token"
                assert project in {PROJECT, *observed.get("project_tokens", {})}
                assert raw == b"{}"
                assert self.headers["Authorization"] == "Bearer oauth-next"
                if observed["deny"] or project in observed.get("deny_projects", ()):
                    self.reply({"error": "project_access_revoked"}, 403)
                else:
                    self.reply(
                        {
                            "access_token": observed.get("project_tokens", {}).get(
                                project, observed.get("gateway_token", "project-gateway-token")
                            ),
                            "token_type": "Bearer",
                            "expires_in": observed.get("gateway_lifetime", 600),
                        }
                    )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Identity)
    observed["base"] = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield observed
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def browser(identity: dict):
    threads = []
    identity["callback_statuses"] = []

    def open_browser(url: str):
        fields = parse_qs(urlsplit(url).query)
        assert fields["scope"] == ["openid profile email projects:gateway offline_access"]
        assert fields["code_challenge_method"] == ["S256"]
        assert fields["resource"] == [identity["base"]]
        identity["challenge"] = fields["code_challenge"][0]

        def callback():
            target = fields["redirect_uri"][0]
            for wrong in ({"state": "wrong"}, {"iss": "https://foreign.example"}):
                params = {
                    "state": fields["state"][0],
                    "iss": identity["base"],
                    "code": "one-use-code",
                    **wrong,
                }
                with pytest.raises(HTTPError) as failure:
                    urlopen(target + "?" + urlencode(params), timeout=5)
                identity["callback_statuses"].append(failure.value.code)
                page = failure.value.read().decode()
                assert failure.value.headers.get_content_type() == "text/html"
                assert "This page does not belong to a sign-in that is waiting." in page
                assert "<a " not in page
                assert "one-use-code" not in page
            params = {"state": fields["state"][0], "iss": identity["base"], "code": "one-use-code"}
            with urlopen(target + "?" + urlencode(params), timeout=5) as response:
                identity["callback_statuses"].append(response.status)
                page = response.read().decode()
                assert response.headers.get_content_type() == "text/html"
                assert "You can close this tab." in page
                assert "<a " not in page
                assert "one-use-code" not in page

        thread = threading.Thread(target=callback, daemon=True)
        thread.start()
        threads.append(thread)

    return open_browser, threads


def test_pkce_project_selection_refresh_revocation_and_endpoint_isolation(
    identity: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=tmp_path / "user", install_root=tmp_path / "install")
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert identity["callback_statuses"] == [400, 400, 200]
    assert not session.token_path.exists()
    projects = session.projects()
    assert len(projects) == 101
    assert projects[0]["display_name"] == "Project 0"
    assert projects[-1] == {"id": PROJECT, "display_name": "My project"}
    session.prepare_run("selected", {"issuer": identity["base"], "id": PROJECT})
    token = next(session.run_token_directory.iterdir())
    assert token.read_text() == "project-gateway-token"
    state = json.loads(session.state_path.read_text())
    assert state["refresh_token"] == "refresh-next"
    assert "project_id" not in state
    assert not session.token_path.exists()
    assert session.state_path.parent != token.parent
    if os.name != "nt":
        assert session.state_path.stat().st_mode & 0o777 == 0o600
        assert token.stat().st_mode & 0o777 == 0o600
        assert session.state_path.parent.stat().st_mode & 0o777 == 0o700
    assert not (tmp_path / "install").exists()
    other = AccountSession(
        replace(services, gateway_audience="gateway-qa", environment="qa"),
        home=tmp_path / "user",
        install_root=tmp_path / "install",
    )
    assert other.token_path != session.token_path
    with pytest.raises(AccountError, match="Sign in"):
        other.projects()
    original_state = session.state_path.read_bytes()
    original_token = token.read_bytes()
    qa_opener, qa_callbacks = browser(identity)
    other.login(open_browser=qa_opener, timeout=5)
    for thread in qa_callbacks:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert other.projects() == projects
    assert session.state_path.read_bytes() == original_state
    assert token.read_bytes() == original_token
    qa_state = other.state_path.read_bytes()
    assert session.projects() == projects
    assert other.state_path.read_bytes() == qa_state
    other.logout()
    assert session.state_path.read_bytes() == original_state
    assert token.read_bytes() == original_token
    assert not (tmp_path / "install").exists()
    second = AccountSession(services, home=tmp_path / "user", install_root=tmp_path / "second")
    assert second.state_path != session.state_path
    with pytest.raises(AccountError, match="Sign in"):
        second.projects()
    identity["redirect"] = True
    with pytest.raises(AccountError, match="HTTP 302"):
        session.projects()
    assert not any(path == "/not-allowed" for path, _ in identity["requests"])
    identity["redirect"] = False
    identity["deny"] = True
    before = len(identity["requests"])
    token.unlink()
    with pytest.raises(AccountError, match="unavailable"):
        session.refresh_runs()
    assert len(identity["requests"]) == before + 1
    assert not token.exists()
    assert not session.token_path.exists()
    session.logout()
    assert not session.state_path.exists()
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "user"))
    assert (
        main(
            [
                "account",
                "--identity-base",
                identity["base"],
                "--gateway-base",
                identity["base"],
                "--catalog-base",
                identity["base"],
                "projects",
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "Sign in" in captured.err
    for secret in (
        "oauth-first",
        "oauth-next",
        "refresh-first",
        "refresh-next",
        "project-gateway-token",
    ):
        assert secret not in captured.out + captured.err


def test_run_credentials_stay_project_bound_and_cannot_survive_new_consent(identity, tmp_path):
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=tmp_path)
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    _legacy_selection(session)
    legacy = session.token_path.read_bytes()
    other = "c660f30c-c170-4312-a08a-542d6ce39e93"
    identity["project_tokens"] = {PROJECT: "film-bearer", other: "other-bearer"}
    identity["gateway_lifetime"] = 1
    film = session.project_link(PROJECT)
    assert film == {"issuer": identity["base"], "id": PROJECT, "displayName": "My project"}
    second = {"issuer": identity["base"], "id": other}
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda item: session.prepare_run(*item), (("film", film), ("other", second))))
    film_token = session.run_token_directory / hashlib.sha256(b"film").hexdigest()
    other_token = session.run_token_directory / hashlib.sha256(b"other").hexdigest()
    assert film_token.read_text() == "film-bearer"
    assert other_token.read_text() == "other-bearer"
    assert session.token_path.read_bytes() == legacy
    assert json.loads(session.state_path.read_text())["project_id"] == PROJECT
    if os.name != "nt":
        assert film_token.stat().st_mode & 0o777 == 0o600
        assert session.run_token_directory.stat().st_mode & 0o777 == 0o700
    session.prepare_run("unlinked", None)
    assert len(list(session.run_token_directory.iterdir())) == 2
    for run, link in (("film", second), ("unlinked", film)):
        with pytest.raises(AccountError, match="already selected"):
            session.prepare_run(run, link)
    before = len(identity["requests"])
    with pytest.raises(AccountError, match="issuer"):
        session.prepare_run("wrong-service", {"issuer": "https://wrong.test", "id": PROJECT})
    assert len(identity["requests"]) == before
    identity["project_tokens"] = {PROJECT: "film-refreshed", other: "other-refreshed"}
    session.refresh_runs()
    assert film_token.read_text() == "film-refreshed"
    assert other_token.read_text() == "other-refreshed"
    identity["deny_projects"] = [PROJECT]
    identity["project_tokens"][other] = "other-still-usable"
    identity["gateway_lifetime"] = 600
    with pytest.raises(AccountError, match="unavailable"):
        session.refresh_runs()
    assert not film_token.exists()
    assert other_token.read_text() == "other-still-usable"
    peer = AccountSession(services, home=tmp_path)
    peer.logout()
    assert not other_token.exists()
    opener, callbacks = browser(identity)
    peer.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    before = len(identity["requests"])
    session.refresh_runs()
    assert len(identity["requests"]) == before
    assert not list(session.run_token_directory.iterdir())
    session.prepare_run("new-consent", second)
    assert len(list(session.run_token_directory.iterdir())) == 1
    session.finish_run("new-consent")
    assert not list(session.run_token_directory.iterdir())
    session.prepare_run("signed-out-run", second)
    session.logout()
    assert not list(session.run_token_directory.iterdir())
    with pytest.raises(AccountError, match="already selected"):
        session.prepare_run("signed-out-run", film)
    session.finish_run("signed-out-run")


def _signed_in(identity: dict, tmp_path: Path) -> AccountSession:
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=tmp_path)
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    return session


def test_sign_out_revokes_the_session_at_identity(identity, tmp_path):
    session = _signed_in(identity, tmp_path)
    session.logout()
    assert identity["revocations"] == [
        {
            "token": ["refresh-first"],
            "token_type_hint": ["refresh_token"],
            "client_id": ["public-install-client"],
        }
    ]
    assert not session.state_path.exists()
    # Unreachable identity never keeps this install signed in.
    session = _signed_in(identity, tmp_path)
    identity["revoke_down"] = True
    session.logout()
    assert not session.state_path.exists()
    assert len(identity["revocations"]) == 1


def test_stop_trusting_revokes_the_enrollment_with_the_account_token(identity, tmp_path):
    enrollment = "0193b2a4-7c1e-7d2f-9a3b-5c6d7e8f9a0b"

    def install_account(home: Path):
        app = web.Application()
        add_account_routes(app, _signed_in(identity, home))
        return app[INSTALL_ACCOUNT_KEY]

    async def scenario() -> None:
        identity["scope"] = "openid profile email projects:gateway offline_access machines:manage"
        install = install_account(tmp_path / "machine")
        # Machine trust controls recognize the same account this install signed in with.
        assert await install.subject() == "account-id"
        await install.revoke_machine(enrollment)
        # The refreshed account token goes only to identity's enrollment endpoint.
        assert identity["requests"][-1] == (
            f"/machines/enrollments/{enrollment}",
            "Bearer oauth-next",
        )
        # Identity revokes enrollments only for a session with machine permission,
        # so an install signed in without it holds no machines.
        identity["scope"] = "openid profile email projects:gateway offline_access"
        assert await install_account(tmp_path / "plain").subject() is None

    run_scenario(scenario())


def test_server_run_credentials_use_library_links_and_settle_all_terminal_states(
    identity: dict, tmp_path: Path
) -> None:
    from collections.abc import Mapping

    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_schema import (
        Input,
        Node,
        NodeSchema,
        Output,
        TypeExpr,
        build_node_types,
        build_schemas,
    )
    from dinkster_server import create_app
    from dinkster_server.app import STATE_KEY
    from dinkster_server.library import run_owned_thread
    from dinkster_server.projects import add_project_routes
    from dinkster_values import TypeRegistry, register_core_types
    from dinkster_workers import InProcessWorker, current_execution_context

    session = AccountSession(
        resolve_services(identity_base=identity["base"], catalog_base=identity["base"]),
        home=tmp_path / "credentials",
    )
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    other = "c660f30c-c170-4312-a08a-542d6ce39e93"
    identity["project_tokens"] = {PROJECT: "film-token", other: "other-token"}

    async def scenario() -> None:
        ready: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        release = asyncio.Event()
        ending = asyncio.Event()
        finish_release = asyncio.Event()
        interrupted_ref = ""
        hold_preparation = False
        preparing = asyncio.Event()
        prepare_release = asyncio.Event()
        preparing_ref = ""

        class Probe(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                string = TypeExpr.concrete("STRING")
                return NodeSchema(
                    node_type="test.run-account",
                    body=(Input("action", string), Output("result", string)),
                    idempotent=False,
                    io_bound=True,
                )

            @classmethod
            async def execute(cls, *, action: str) -> Mapping[str, object]:
                context = current_execution_context()
                assert context is not None and context.job_ref
                path = (
                    session.run_token_directory
                    / hashlib.sha256(context.job_ref.encode()).hexdigest()
                )
                token = path.read_text() if path.exists() else "unlinked"
                await ready.put((action, token))
                await release.wait()
                if action == "fail":
                    raise ValueError("intentional local execution failure")
                return cls.outputs(result=action)

        registry = TypeRegistry()
        register_core_types(registry)
        schemas = build_schemas([Probe])
        worker = InProcessWorker(build_node_types([Probe]), registry)

        async def prepare(job_ref: str, link: Mapping[str, object] | None) -> None:
            nonlocal preparing_ref
            cancelled = False
            if hold_preparation:
                preparing_ref = job_ref
                preparing.set()
                try:
                    await prepare_release.wait()
                except asyncio.CancelledError:
                    cancelled = True
                    await prepare_release.wait()
            await run_owned_thread(lambda: session.prepare_run(job_ref, link))
            if cancelled:
                raise asyncio.CancelledError

        async def finish(job_ref: str) -> None:
            if job_ref == interrupted_ref:
                ending.set()
                async with asyncio.timeout(10):
                    await finish_release.wait()
            await run_owned_thread(lambda: session.finish_run(job_ref))
            if job_ref == preparing_ref:
                prepare_release.set()

        app = create_app(
            lambda event: Engine(
                schemas=schemas,
                registry=registry,
                worker=worker,
                cache=MemoryLRUCache(),
                on_event=event,
            ),
            schemas,
            max_running_jobs=4,
            history_limit=4,
            prepare_remote_run=prepare,
            finish_remote_run=finish,
        )
        add_project_routes(app, tmp_path / "library", engine_version="0.0.17")
        async with TestClient(TestServer(app)) as client:
            helper = app[PROJECTS_KEY]
            for local, remote in (("film", PROJECT), ("other", other)):
                project = (await helper.call("projects.register", id=local))["project"]
                assert isinstance(project, dict)
                await helper.call(
                    "projects.patch",
                    id=local,
                    revision=project["revision"],
                    patch={"accountProject": {"issuer": identity["base"], "id": remote}},
                )
            for action, local in (
                ("cancel", "film"),
                ("fail", "other"),
                ("complete", "default"),
                ("finish-fail", "film"),
            ):
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "client",
                        "jobId": action,
                        "project": local,
                        "graph": {
                            "nodes": {
                                "probe": {
                                    "nodeType": "test.run-account",
                                    "inputs": {"action": action},
                                }
                            }
                        },
                        "targets": ["probe"],
                    },
                )
                assert response.status == 202, await response.text()
            async with asyncio.timeout(10):
                observed = dict([await ready.get() for _ in range(4)])
                assert observed == {
                    "cancel": "film-token",
                    "fail": "other-token",
                    "complete": "unlinked",
                    "finish-fail": "film-token",
                }
                assert len(list(session.run_token_directory.iterdir())) == 3
                assert (await client.delete("/api/jobs/client/cancel")).status == 200
                failing = app[STATE_KEY].queue.get("client", "finish-fail")
                assert failing is not None
                blocked = (
                    session.run_token_directory
                    / hashlib.sha256(failing.run_id.encode()).hexdigest()
                )
                blocked.unlink()
                blocked.mkdir()
                release.set()
                for action, terminal in (
                    ("cancel", "cancelled"),
                    ("fail", "failed"),
                    ("complete", "completed"),
                    ("finish-fail", "failed"),
                ):
                    while True:
                        status = await (await client.get(f"/api/jobs/client/{action}")).json()
                        if status["state"] in {"completed", "failed", "cancelled"}:
                            break
                        await asyncio.sleep(0.005)
                    assert status["state"] == terminal, status
                    if action == "finish-fail":
                        assert status["error"]["kind"] == "run-authority"
            await run_owned_thread(session.refresh_runs)
            assert (await client.delete("/api/jobs/client/finish-fail")).status == 500
            blocked.rmdir()
            assert (await client.delete("/api/jobs/client/finish-fail")).status == 200
            await run_owned_thread(session.refresh_runs)
            assert not list(session.run_token_directory.iterdir())
            assert not session.token_path.exists()

            hold_preparation = True
            response = await client.post(
                "/api/jobs",
                json={
                    "clientId": "client",
                    "jobId": "preparing",
                    "project": "film",
                    "graph": {
                        "nodes": {
                            "probe": {
                                "nodeType": "test.run-account",
                                "inputs": {"action": "preparing"},
                            }
                        }
                    },
                    "targets": ["probe"],
                },
            )
            assert response.status == 202, await response.text()
            async with asyncio.timeout(10):
                await preparing.wait()
                assert (await client.delete("/api/jobs/client/preparing")).status == 200
                job = app[STATE_KEY].queue.get("client", "preparing")
                assert job is not None and job.task is not None
                with pytest.raises(asyncio.CancelledError):
                    await job.task
            assert not list(session.run_token_directory.iterdir())
            hold_preparation = False

            assert (await client.post("/api/queue/pause")).status == 200
            retained = {}
            by_ref = ""
            for action in (
                "replaced-fail",
                "evicted-fail",
                "keyed",
                "by-ref",
                "clear",
                "project",
                "interrupted",
                "shutdown",
                "shutdown-fail",
            ):
                local = "film" if action == "project" else "other"
                owner = "clear-only" if action == "clear" else "client"
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": owner,
                        "jobId": action,
                        "project": local,
                        "graph": {
                            "nodes": {
                                "probe": {
                                    "nodeType": "test.run-account",
                                    "inputs": {"action": action},
                                }
                            }
                        },
                        "targets": ["probe"],
                    },
                )
                assert response.status == 202, await response.text()
                job = await response.json()
                ref = job["jobRef"]
                await run_owned_thread(
                    lambda ref=ref, remote=PROJECT if local == "film" else other: (
                        session.prepare_run(ref, {"issuer": identity["base"], "id": remote})
                    )
                )
                retained[action] = (
                    session.run_token_directory / hashlib.sha256(ref.encode()).hexdigest()
                )
                if action == "by-ref":
                    by_ref = ref
                if action == "interrupted":
                    interrupted_ref = ref
            assert len(list(session.run_token_directory.iterdir())) == 9
            obstructed = {}
            for action in ("replaced-fail", "evicted-fail"):
                path = retained[action]
                obstructed[action] = path.read_bytes()
                path.unlink()
                path.mkdir()
                assert (await client.delete(f"/api/jobs/client/{action}")).status == 500
            response = await client.post(
                "/api/jobs",
                json={
                    "clientId": "client",
                    "jobId": "replaced-fail",
                    "project": "other",
                    "graph": {
                        "nodes": {
                            "probe": {
                                "nodeType": "test.run-account",
                                "inputs": {"action": "replaced-fail"},
                            }
                        }
                    },
                    "targets": ["probe"],
                },
            )
            assert response.status == 202, await response.text()
            assert (await client.delete("/api/jobs/client/keyed")).status == 200
            assert not retained["keyed"].exists()
            assert (await client.delete(f"/api/jobs/by-ref/{by_ref}")).status == 200
            assert not retained["by-ref"].exists()
            assert (
                await client.post("/api/queue/clear", json={"clientId": "clear-only"})
            ).status == 200
            assert not retained["clear"].exists()
            await app[STATE_KEY].queue.remove_project("film")
            assert not retained["project"].exists()
            termination = asyncio.create_task(app[STATE_KEY].queue.cancel("client", "interrupted"))
            await ending.wait()
            termination.cancel()
            finish_release.set()
            with pytest.raises(asyncio.CancelledError):
                await termination
            assert not retained["interrupted"].exists()
            assert (await client.get("/api/jobs/client/evicted-fail")).status == 404
            assert retained["shutdown"].exists()
            retained["shutdown-fail"].unlink()
            retained["shutdown-fail"].mkdir()
            with pytest.raises(IsADirectoryError):
                await app[STATE_KEY].queue.close()
            assert app[STATE_KEY].queue.status()["queued"] == 0
            assert app[STATE_KEY].queue.status()["running"] == []
            with pytest.raises(IsADirectoryError):
                await app[STATE_KEY].queue.close()
            subscription = app[STATE_KEY].hub.subscribe()
            with pytest.raises(IsADirectoryError):
                await app.cleanup()
            assert subscription.closed
            retained["shutdown-fail"].rmdir()
            for action, credential in obstructed.items():
                retained[action].rmdir()
                retained[action].write_bytes(credential)
            await app[STATE_KEY].queue.close()
            await run_owned_thread(session.refresh_runs)
            assert not list(session.run_token_directory.iterdir())
        assert not retained["shutdown"].exists()

    run_scenario(scenario())


def test_automatic_refresh_boundary_and_lost_rotation_are_fail_closed(
    identity: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster import account

    clock = [account.time.time()]
    monkeypatch.setattr(account.time, "time", lambda: clock[0])
    identity["oauth_lifetime"] = 3600
    session = AccountSession(
        resolve_services(identity_base=identity["base"], catalog_base=identity["base"]),
        home=tmp_path,
    )
    session.refresh_runs()
    assert not identity["requests"]
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    session.refresh_runs()
    assert not session.token_path.exists()
    session.prepare_run("running", {"issuer": identity["base"], "id": PROJECT})
    token = next(session.run_token_directory.iterdir())
    before = len(identity["requests"])
    clock[0] += 539
    session.refresh_runs()
    assert len(identity["requests"]) == before
    identity["gateway_token"] = "replacement-bearer"
    clock[0] += 2
    session.refresh_runs()
    assert len(identity["requests"]) == before + 1
    assert token.read_text() == "replacement-bearer"
    token.unlink()
    session.refresh_runs()
    assert len(identity["requests"]) == before + 2
    assert token.read_text() == "replacement-bearer"
    assert not session.token_path.exists()
    identity["lost_refresh"] = True
    clock[0] += 3600
    with pytest.raises(AccountError, match="no exchange was retried"):
        session.refresh_runs()
    after_failure = len(identity["requests"])
    assert not session.state_path.exists()
    assert not session.token_path.exists()
    assert not list(session.run_token_directory.iterdir())
    session.refresh_runs()
    assert len(identity["requests"]) == after_failure


@pytest.mark.parametrize(
    "migration", ["unique", "shared", "unknown", "other-library", "linked", "invalid"]
)
def test_engine_migrates_only_a_known_project_without_refreshing_legacy_authority(
    identity: dict, tmp_path: Path, migration: str
) -> None:
    install = tmp_path / "install"
    home = tmp_path / "user"
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=home, install_root=install)
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    identity["gateway_lifetime"] = 1
    _legacy_selection(session)
    library_root = tmp_path / "library"
    environment = "a" * 32
    install.mkdir()
    if migration != "unknown":
        (install / "environment-id").write_text(
            "invalid" if migration == "invalid" else environment
        )
    (install / "environment.json").write_text(
        json.dumps({"libraryRoot": str(library_root if migration != "other-library" else home)})
    )
    existing_link = {"issuer": identity["base"], "id": "c660f30c-c170-4312-a08a-542d6ce39e93"}
    with LibraryClient(library_root) as library:
        library.call("projects.register", id="film")
        library.call(
            "projects.patch",
            id="film",
            revision=1,
            patch={
                "environment": {"id": environment},
                **({"accountProject": existing_link} if migration == "linked" else {}),
            },
        )
        if migration == "shared":
            library.call("projects.register", id="other")
            library.call(
                "projects.patch", id="other", revision=1, patch={"environment": {"id": environment}}
            )
    identity["gateway_token"] = "engine-startup-bearer"
    identity["gateway_lifetime"] = 600
    endpoint = tmp_path / "bound-endpoint.json"
    log = tmp_path / "engine.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dinkster.serve",
                "--no-default-packs",
                "--account-root",
                str(install),
                "--account-identity-base",
                identity["base"],
                "--remote-catalog-base",
                identity["base"],
                "--remote-gateway-base",
                identity["base"],
                "--library-root",
                str(tmp_path / "library"),
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--bound-endpoint",
                str(endpoint),
            ],
            env={
                **os.environ,
                "DINKSTER_HOME": str(home),
                "DINKSTER_ENGINE_IDENTITY": json.dumps(
                    {"identityVersion": 1, "environment": environment, "snapshot": "1"}
                ),
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 45
        while True:
            assert process.poll() is None, log.read_text()
            try:
                port = json.loads(endpoint.read_text())["port"]
                with urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as response:
                    assert response.status == 200
                break
            except OSError:
                if time.monotonic() >= deadline:
                    pytest.fail("engine did not start: " + log.read_text())
                time.sleep(0.05)
        assert session.token_path.exists() == (migration == "invalid")
        with LibraryClient(library_root) as library:
            if migration in {"unknown", "other-library"}:
                (install / "environment-id").write_text(environment)
                (install / "environment.json").write_text(
                    json.dumps({"libraryRoot": str(library_root)})
                )
                session.migrate_project_link(
                    library, library_root=library_root, environment=environment
                )
            linked = cast(dict, library.call("projects.get", id="film")["project"])
            assert linked["accountProject"] == (
                {"issuer": identity["base"], "id": PROJECT}
                if migration == "unique"
                else existing_link
                if migration == "linked"
                else None
            )
            assert (
                cast(dict, library.call("projects.get", id="default")["project"])["accountProject"]
                is None
            )
            if migration == "shared":
                assert (
                    cast(dict, library.call("projects.get", id="other")["project"])[
                        "accountProject"
                    ]
                    is None
                )
                library.call("projects.delete", id="other", revision=2)
                session.migrate_project_link(
                    library, library_root=library_root, environment=environment
                )
                assert (
                    cast(dict, library.call("projects.get", id="film")["project"])["accountProject"]
                    is None
                )
        assert not list(session.run_token_directory.iterdir())
        with urlopen(f"http://127.0.0.1:{port}/api/account", timeout=5) as response:
            status = json.load(response)
        assert status["signedIn"] is False
        assert status["profile"] is None
        assert session.status() == {
            "signedIn": True,
            "profile": {"displayName": "Test Person", "email": "person@example.test"},
        }
        request = Request(
            f"http://127.0.0.1:{port}/api/account/sign-out",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            assert json.load(response)["signedIn"] is False
        assert not session.token_path.exists()
        assert not session.state_path.exists()
    finally:
        process.terminate()
        process.wait(timeout=30)
    assert "oauth-first" not in log.read_text()
    assert "refresh-next" not in log.read_text()
    if migration == "invalid":
        assert "Legacy account link unavailable" in log.read_text()
        assert "invalid environment identity" not in log.read_text()


@pytest.mark.parametrize("interruption", ["before-write", "after-write", "unlink", "delete"])
def test_legacy_link_migration_resumes_without_retargeting(
    identity, tmp_path, monkeypatch, interruption
):
    root = tmp_path / "library"
    install = tmp_path / "install"
    install.mkdir()
    environment = "b" * 32
    (install / "environment-id").write_text(environment)
    (install / "environment.json").write_text(json.dumps({"libraryRoot": str(root)}))
    session = AccountSession(
        resolve_services(identity_base=identity["base"], catalog_base=identity["base"]),
        home=tmp_path / "account",
        install_root=install,
    )
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    _legacy_selection(session)
    requests = list(identity["requests"])
    with LibraryClient(root) as library:
        library.call("projects.register", id="film")
        library.call(
            "projects.patch", id="film", revision=1, patch={"environment": {"id": environment}}
        )
        original_call = library.call

        def interrupted(operation, **arguments):
            if operation == "projects.patch":
                if interruption != "before-write":
                    original_call(operation, **arguments)
                raise OSError("interrupted migration")
            return original_call(operation, **arguments)

        with monkeypatch.context() as patch:
            patch.setattr(library, "call", interrupted)
            with pytest.raises(OSError, match="interrupted migration"):
                session.migrate_project_link(library, library_root=root, environment=environment)
        assert not session.token_path.exists()
        record = cast(dict, library.call("projects.get", id="film")["project"])
        if interruption == "unlink":
            library.call(
                "projects.patch",
                id="film",
                revision=record["revision"],
                patch={"accountProject": None},
            )
        elif interruption == "delete":
            library.call("projects.delete", id="film", revision=record["revision"])
            library.call("projects.register", id="replacement")
            library.call(
                "projects.patch",
                id="replacement",
                revision=1,
                patch={"environment": {"id": environment}},
            )
        session = AccountSession(session.services, home=tmp_path / "account", install_root=install)
        for _ in range(2):
            session.migrate_project_link(library, library_root=root, environment=environment)
        film = cast(dict, library.call("projects.get", id="film")["project"])
        if interruption in {"before-write", "after-write"}:
            assert film["accountProject"] == {"issuer": identity["base"], "id": PROJECT}
            assert film["revision"] == 3
            library.call("projects.patch", id="film", revision=3, patch={"accountProject": None})
            session.migrate_project_link(library, library_root=root, environment=environment)
            assert (
                cast(dict, library.call("projects.get", id="film")["project"])["accountProject"]
                is None
            )
        elif interruption == "unlink":
            assert film["accountProject"] is None
            assert film["revision"] == 4
        else:
            assert film is None
            assert (
                cast(dict, library.call("projects.get", id="replacement")["project"])[
                    "accountProject"
                ]
                is None
            )
        assert (
            cast(dict, library.call("projects.get", id="default")["project"])["accountProject"]
            is None
        )
        assert not session.token_path.exists()
        assert identity["requests"] == requests


def test_consent_denial_never_exchanges_or_persists_tokens(identity: dict, tmp_path: Path) -> None:
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=tmp_path)
    callbacks = []
    statuses = []

    def deny(url: str) -> None:
        fields = parse_qs(urlsplit(url).query)
        target = fields["redirect_uri"][0]
        params = {"state": fields["state"][0], "iss": identity["base"], "error": "access_denied"}

        def callback() -> None:
            with urlopen(target + "?" + urlencode(params), timeout=5) as response:
                statuses.append(response.status)
                page = response.read().decode()
                assert "Sign-in was not allowed" in page
                assert "Nothing was allowed. To sign in, start again from Dinkster." in page
                assert "access_denied" not in page
                assert "<a " not in page

        thread = threading.Thread(target=callback, daemon=True)
        thread.start()
        callbacks.append(thread)

    with pytest.raises(AccountError, match="consent was refused"):
        session.login(open_browser=deny, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    assert statuses == [200]
    assert [path for path, _ in identity["requests"]] == ["/register"]
    assert not session.state_path.exists()
    assert not session.token_path.exists()


def test_cancel_during_exchange_never_saves_late_tokens(identity, tmp_path):
    session = AccountSession(
        resolve_services(identity_base=identity["base"], catalog_base=identity["base"]),
        home=tmp_path,
    )
    attempt = AccountSignIn()
    identity["exchange_started"] = threading.Event()
    identity["exchange_continue"] = threading.Event()
    opener, callbacks = browser(identity)
    with ThreadPoolExecutor() as pool:
        result = pool.submit(session.login, open_browser=opener, timeout=5, sign_in=attempt)
        try:
            assert identity["exchange_started"].wait(timeout=5)
            attempt.cancel()
        finally:
            identity["exchange_continue"].set()
        with pytest.raises(AccountError, match="cancelled"):
            result.result(timeout=5)
    for callback in callbacks:
        callback.join(timeout=5)
    assert not session.state_path.exists()
    assert not session.token_path.exists()


def _local_get(url: str) -> tuple[int, str | None]:
    parsed = urlsplit(url)
    connection = HTTPConnection(parsed.hostname or "", parsed.port, timeout=5)
    try:
        connection.request("GET", f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path)
        response = connection.getresponse()
        response.read()
        return response.status, response.getheader("Location")
    finally:
        connection.close()


def _machine_services(identity: dict):
    identity["client_id"] = MACHINE_CLIENT
    return resolve_services(
        identity_base=identity["base"],
        catalog_base=identity["base"],
        machine_client_id=MACHINE_CLIENT,
    )


def _callback(form: dict, identity: dict, **result: str) -> str:
    return (
        form["redirect_uri"][0]
        + "?"
        + urlencode({"state": form["state"][0], "iss": identity["base"], **result})
    )


def _unpadded(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def test_machine_sign_in_confirms_on_this_computer_with_the_install_key(identity, tmp_path):
    session = AccountSession(_machine_services(identity), home=tmp_path)
    opened: list[str] = []
    visits: list[dict[str, tuple[int, str | None]]] = []
    refused_pages: list[tuple[int, dict[str, str], bytes]] = []
    threads = []

    def open_browser(url: str) -> None:
        opened.append(url)
        form = identity["machine_requests"][-1]
        identity["challenge"] = form["code_challenge"][0]

        def visit() -> None:
            local = url.split("/start?", 1)[0]

            def confirm(request_uri: str) -> tuple[int, str | None]:
                return _local_get(
                    local
                    + "/confirm?"
                    + urlencode({"request_uri": request_uri, "challenge": "identity-challenge"})
                )

            # /start needs the token only the opened browser has. Each page then
            # answers once, and /confirm only after /start, so another local
            # process can neither take the request nor sign for its browser.
            refused = HTTPConnection("127.0.0.1", urlsplit(local).port, timeout=5)
            try:
                refused.request("GET", "/start?token=guess")
                answer = refused.getresponse()
                refused_pages.append((answer.status, dict(answer.getheaders()), answer.read()))
            finally:
                refused.close()
            outcomes = {
                "early": confirm(MACHINE_REQUEST),
                "start without token": _local_get(local + "/start"),
                "start with another token": _local_get(local + "/start?token=guess"),
                "start": _local_get(url),
            }
            outcomes["start again"] = _local_get(url)
            outcomes["foreign"] = confirm(MACHINE_REQUEST + "-other")
            outcomes["own"] = confirm(MACHINE_REQUEST)
            outcomes["own again"] = confirm(MACHINE_REQUEST)
            visits.append(outcomes)
            _local_get(_callback(form, identity, code="one-use-code"))

        thread = threading.Thread(target=visit, daemon=True)
        thread.start()
        threads.append(thread)

    session.login(open_browser=open_browser, timeout=5)
    session.login(open_browser=open_browser, timeout=5)
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert session.state_path.exists()
    assert not any(path == "/register" for path, _ in identity["requests"])
    first, second = identity["machine_requests"]
    # One key per install: a later sign-in proves the same machine.
    assert first["public_key"] == second["public_key"]
    stored = serialization.load_pem_private_key(session.machine_key_path.read_bytes(), None)
    assert isinstance(stored, Ed25519PrivateKey)
    public = stored.public_key()
    assert _unpadded(first["public_key"][0]) == public.public_bytes_raw()
    if os.name != "nt":
        assert session.machine_key_path.stat().st_mode & 0o777 == 0o600
    assert first["public_key"][0] not in session.state_path.read_text()
    for url, form in zip(opened, (first, second), strict=True):
        port = urlsplit(form["redirect_uri"][0]).port
        start = urlsplit(url)
        assert f"{start.scheme}://{start.netloc}{start.path}" == f"http://127.0.0.1:{port}/start"
        assert len(parse_qs(start.query)["token"][0]) >= 32
        assert form["local_port"] == [str(port)]
        assert form["machine_name"] == [socket.gethostname()]
        assert form["client_id"] == [MACHINE_CLIENT]
        assert "machines:manage" in form["scope"][0].split()
        assert form["code_challenge_method"] == ["S256"]
    # A refused local page is the shared sign-in failure page, never a redirect.
    for status, headers, page in refused_pages:
        assert status == 400 and "Location" not in headers
        assert headers["Cache-Control"] == "no-store"
        assert headers["Referrer-Policy"] == "no-referrer"
        assert b"This page does not belong to a sign-in that is waiting." in page
        assert b"<a " not in page
    for outcomes in visits:
        status, location = outcomes["start"]
        assert status == 303 and location is not None
        start = urlsplit(location)
        assert f"{start.scheme}://{start.netloc}{start.path}" == identity["base"] + "/authorize"
        assert parse_qs(start.query) == {
            "client_id": [MACHINE_CLIENT],
            "request_uri": [MACHINE_REQUEST],
            "local": ["1"],
        }
        for refused in (
            "early",
            "start without token",
            "start with another token",
            "start again",
            "foreign",
            "own again",
        ):
            assert outcomes[refused] == (400, None)
        status, location = outcomes["own"]
        assert status == 303 and location is not None
        confirm = urlsplit(location)
        assert f"{confirm.scheme}://{confirm.netloc}{confirm.path}" == (
            identity["base"] + "/authorize/local-confirm"
        )
        fields = parse_qs(confirm.query)
        assert fields["client_id"] == [MACHINE_CLIENT]
        assert fields["request_uri"] == [MACHINE_REQUEST]
        assert fields["challenge"] == ["identity-challenge"]
        public.verify(
            _unpadded(fields["signature"][0]),
            b"dinkster-machine-local-confirm\0"
            + identity["base"].encode()
            + b"\0"
            + MACHINE_REQUEST.encode()
            + b"\0identity-challenge",
        )
    assert "machine_cancels" not in identity


def test_machine_sign_in_ends_its_pending_request_when_it_fails(identity, tmp_path):
    session = AccountSession(_machine_services(identity), home=tmp_path)
    attempt = AccountSignIn()
    with pytest.raises(AccountError, match="cancelled"):
        session.login(open_browser=lambda _: attempt.cancel(), timeout=5, sign_in=attempt)
    assert attempt.code == ""
    # Identity's shorter request lifetime bounds the wait.
    identity["machine_lifetime"] = 1
    started = time.monotonic()
    with pytest.raises(AccountSignInExpired):
        session.login(open_browser=lambda _: None, timeout=30)
    assert time.monotonic() - started < 10
    threads = []

    def deny(_: str) -> None:
        form = identity["machine_requests"][-1]
        thread = threading.Thread(
            target=_local_get, args=(_callback(form, identity, error="access_denied"),)
        )
        thread.start()
        threads.append(thread)

    with pytest.raises(AccountSignInDenied):
        session.login(open_browser=deny, timeout=5)
    for thread in threads:
        thread.join(timeout=5)
    assert (
        identity["machine_cancels"]
        == [{"client_id": [MACHINE_CLIENT], "request_uri": [MACHINE_REQUEST]}] * 3
    )
    assert not session.state_path.exists()
    assert not any(path == "/token" for path, _ in identity["requests"])


def test_machine_sign_in_code_reaches_only_its_owner_on_this_computer(identity, tmp_path):
    run_scenario(_machine_sign_in_code(identity, tmp_path))


async def _machine_sign_in_code(identity, tmp_path):
    class Auth:
        async def authenticate(self, token):
            if token in {"operator", "other"}:
                return Principal(
                    "owner" if token == "operator" else "other",
                    {"*": frozenset({"settings:read", "settings:write"})},
                )
            return None

    session = AccountSession(_machine_services(identity), home=tmp_path)
    app = web.Application()
    install_auth(app, Auth())
    add_account_routes(app, session)
    owner = {"Authorization": "Bearer operator"}
    async with TestClient(TestServer(app)) as client:
        started = await client.post("/api/account/sign-in", json={}, headers=owner)
        assert started.status == 202
        assert MACHINE_CODE not in await started.text()
        assert urlsplit((await started.json())["authorizationUrl"]).path == "/start"
        status = await client.get("/api/account", headers=owner)
        assert MACHINE_CODE not in await status.text()
        assert (await status.json())["signIn"] == {
            "state": "pending",
            "machineSignIn": True,
            "computerName": socket.gethostname(),
        }
        other = await client.post(
            "/api/account/sign-in/code", headers={"Authorization": "Bearer other"}
        )
        assert other.status == 403
        assert MACHINE_CODE not in await other.text()
        remote = await client.post(
            "/api/account/sign-in/code", headers={**owner, "Host": "remote.example"}
        )
        assert remote.status == 409
        assert MACHINE_CODE not in await remote.text()
        code = await client.post("/api/account/sign-in/code", headers=owner)
        assert code.status == 200
        assert code.headers["Cache-Control"] == "no-store"
        assert await code.json() == {"code": MACHINE_CODE}
        await client.delete("/api/account/sign-in", headers=owner)
        assert identity["machine_cancels"] == [
            {"client_id": [MACHINE_CLIENT], "request_uri": [MACHINE_REQUEST]}
        ]
        ended = await client.post("/api/account/sign-in/code", headers=owner)
        assert ended.status == 409
        assert MACHINE_CODE not in await ended.text()
        await client.post("/api/account/sign-in", json={}, headers=owner)
        form = identity["machine_requests"][-1]

        def deny() -> None:
            assert _local_get(_callback(form, identity, error="access_denied"))[0] == 200

        await asyncio.to_thread(deny)
        async with asyncio.timeout(5):
            while (
                state := (await (await client.get("/api/account", headers=owner)).json())["signIn"]
            )["state"] == "pending":
                await asyncio.sleep(0.01)
        assert state == {"state": "failed", "error": "account-sign-in-denied"}


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("entry_kind", ["direct", "supervisor", "home"])
def test_browser_account_native_flow_cancel_profile_and_local_logout(
    identity, tmp_path, legacy, entry_kind
):
    if legacy:
        identity["scope"] = "projects:gateway offline_access"
    run_scenario(_browser_account_native_flow(identity, tmp_path, entry_kind))


@pytest.mark.parametrize("replace_account", [False, True])
@pytest.mark.parametrize("native_authority", [False, True])
def test_browser_account_sign_in_and_logout_cross_engine_process(
    identity, tmp_path, monkeypatch, replace_account, native_authority
):
    home = tmp_path / "home"
    home.mkdir()
    (home / "model-settings.json").write_text('{"locations": []}')
    for name, value in {
        "DINKSTER_HOME": home,
        "XDG_DATA_HOME": tmp_path / "xdg-data",
        "LOCALAPPDATA": tmp_path / "local-app-data",
        "APPDATA": tmp_path / "app-data",
        "DINKSTER_LIBRARY_ROOT": tmp_path / "library",
        "CUDA_VISIBLE_DEVICES": "",
        "DINKSTER_ACCELERATOR": "cpu",
    }.items():
        monkeypatch.setenv(name, str(value))

    async def scenario():
        signer = Ed25519PrivateKey.generate()
        binding_path = tmp_path / "browser.sqlite"
        link = EngineLink()
        command = [
            sys.executable,
            "-m",
            "dinkster.serve",
            "--no-default-packs",
            "--install-root",
            "",
            "--library-root",
            "",
            "--account-root",
            str(tmp_path / "account"),
            "--account-identity-base",
            identity["base"],
            "--remote-catalog-base",
            identity["base"],
            "--remote-gateway-base",
            identity["base"],
        ]
        engine = (
            NativeStationProcess(command, link, signer)
            if native_authority
            else EngineProcess(
                command,
                link,
                bound_endpoint=True,
                entry_signer=signer,
                browser_binding_path=binding_path,
            )
        )
        entry = create_supervisor_app(
            link,
            forward_to=signer,
            browser_binding_path=None if native_authority else binding_path,
            native_resolver=engine.resolve_native
            if isinstance(engine, NativeStationProcess)
            else None,
        )
        try:
            await engine.start()
            async with asyncio.timeout(30):
                while link.state not in {"ready", "failed"}:
                    await asyncio.sleep(0.05)
            assert link.state == "ready", link.detail
            async with TestClient(TestServer(entry)) as client, ClientSession() as other:
                for method, path in (
                    ("DELETE", "/api/account/sign-in"),
                    ("POST", "/api/account/sign-out"),
                ):
                    pending = await client.post("/api/account/sign-in", json={})
                    assert pending.status == 202, await pending.text()
                    unowned_cancel = await other.request(method, client.make_url(path), json={})
                    assert unowned_cancel.status == 403, await unowned_cancel.text()
                    cancelled = await client.request(method, path, json={})
                    assert cancelled.status == 200, await cancelled.text()
                    assert (await cancelled.json())["signedIn"] is False
                    idle = await client.get("/api/account")
                    assert idle.status == 200, await idle.text()
                    assert (await idle.json())["signIn"]["state"] == "idle"
                started = await client.post("/api/account/sign-in", json={})
                assert started.status == 202, await started.text()
                fields = parse_qs(urlsplit((await started.json())["authorizationUrl"]).query)
                identity["challenge"] = fields["code_challenge"][0]
                callback = (
                    fields["redirect_uri"][0]
                    + "?"
                    + urlencode(
                        {
                            "state": fields["state"][0],
                            "iss": identity["base"],
                            "code": "one-use-code",
                        }
                    )
                )
                assert (await asyncio.to_thread(_local_get, callback))[0] == 200
                async with asyncio.timeout(5):
                    while True:
                        response = await client.get("/api/account")
                        assert response.status == 200, await response.text()
                        document = await response.json()
                        if document["signedIn"] or document["signIn"]["state"] == "failed":
                            break
                        await asyncio.sleep(0.01)
                assert document["signedIn"] is True, document["signIn"]
                assert document["profile"]["displayName"] == "Test Person"
                cookie = client.session.cookie_jar.filter_cookies(client.make_url("/"))[
                    "dinkster_account"
                ].value
                if not native_authority:
                    assert cookie.encode() not in binding_path.read_bytes()
                unbound = await other.get(client.make_url("/api/account"))
                assert (await unbound.json())["signedIn"] is False
                direct = await other.get(link.base_url + "/api/account")
                assert direct.status == 403
                replacement: AccountSession | None = None
                if replace_account:
                    identity.update(subject="other-account", name="Other Person")
                    services = resolve_services(
                        identity_base=identity["base"], catalog_base=identity["base"]
                    )
                    replacement = AccountSession(
                        services, home=home, install_root=tmp_path / "other-account"
                    )
                    opener, threads = browser(identity)
                    await asyncio.to_thread(replacement.login, open_browser=opener, timeout=5)
                    for thread in threads:
                        await asyncio.to_thread(thread.join, 5)
                    engine.command.extend(["--account-root", str(replacement.install_root)])
                    if native_authority:
                        await engine.close()
                await engine.restart()
                async with asyncio.timeout(30):
                    while link.state not in {"ready", "failed"}:
                        await asyncio.sleep(0.05)
                assert link.state == "ready", link.detail
                after_restart = await client.get("/api/account")
                assert after_restart.status == 200, await after_restart.text()
                status = await after_restart.json()
                assert status["signedIn"] is not replace_account
                if replace_account:
                    assert status["profile"] is None
                    assert replacement is not None
                    assert replacement.state_path.exists()
                else:
                    assert status["profile"]["displayName"] == "Test Person"
                    ended = await client.post("/api/account/sign-out", json={})
                    assert ended.status == 200, await ended.text()
                    assert (await ended.json())["signedIn"] is False
                stale = await client.get(
                    "/api/jobs", headers={"Cookie": f"dinkster_account={cookie}"}
                )
                assert stale.status == 401
        finally:
            await engine.close()
            if isinstance(engine, NativeStationProcess):
                await engine.cleanup()

    run_scenario(scenario())


async def _browser_account_native_flow(identity, tmp_path, entry_kind):
    from dinkster_security.auth import NATIVE_AUTHORITY_KEY, NativeCaller, entry_request_id

    proxied = entry_kind != "direct"
    legacy = bool(identity.get("scope"))
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=tmp_path)
    signer = Ed25519PrivateKey.generate() if proxied else None
    binding_path = tmp_path / "browser.sqlite" if proxied else None
    app = web.Application()
    install_auth(app, forwarded_by=signer.public_key().public_bytes_raw() if signer else None)
    add_account_routes(app, session, browser_binding_path=binding_path)
    hold_status = False
    status_entered = asyncio.Event()
    status_release = asyncio.Event()

    @web.middleware
    async def pending_account_status(request, handler):
        if hold_status and request.method == "GET" and request.path == "/api/account":
            status_entered.set()
            await status_release.wait()
        return await handler(request)

    app.middlewares.append(pending_account_status)

    if not proxied and not legacy:

        @web.middleware
        async def native_account_boundary(request, handler):
            if (request.method, request.path) not in {
                ("DELETE", "/api/account/sign-in"),
                ("POST", "/api/account/sign-out"),
            }:
                return await handler(request)
            arguments: dict[str, object] = {
                "method": request.method,
                "path": request.path,
                "requestId": entry_request_id(request),
                "authorization": None,
                "cookie": request.cookies.get("dinkster_account"),
                "ticket": None,
                "localToMachine": True,
                "originAllowed": True,
                "agent": False,
                "websocket": False,
            }
            caller = await NativeCaller.resolve(app[NATIVE_AUTHORITY_KEY].handle, arguments)
            unrelated = await NativeCaller.resolve(
                app[NATIVE_AUTHORITY_KEY].handle, arguments | {"requestId": "unrelated-request"}
            )
            try:
                response = await handler(request)
                await caller.current(response=True)
                if caller.browser_owner and response.status < 400:
                    with pytest.raises(web.HTTPForbidden):
                        await caller.current()
                    with pytest.raises(web.HTTPForbidden):
                        await unrelated.current(response=True)
                return response
            finally:
                await caller.close()
                await unrelated.close()

        app.middlewares.append(native_account_boundary)

    async def who(request):
        return web.json_response({"principal": principal_for(request).principal_id})

    async def events(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for _ in socket:
            principal = principal_for(request)
            await socket.send_json(
                {"principal": principal.principal_id, "allowed": principal.allows("history:read")}
            )
        return socket

    app.router.add_get("/api/jobs", who)
    app.router.add_get("/api/events", events)
    tls_dir = Path(__file__).parent / "tls"
    client_tls = ssl.create_default_context(cafile=str(tls_dir / "service-cert.pem"))
    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(TestClient(TestServer(app)))
        if proxied:
            link = EngineLink(state="ready", base_url=str(client.make_url("")).rstrip("/"))
            home_signer = Ed25519PrivateKey.generate() if entry_kind == "home" else None
            entry = create_supervisor_app(
                link,
                forward_to=signer,
                browser_binding_path=binding_path,
                forwarded_by=home_signer.public_key().public_bytes_raw() if home_signer else None,
            )
            if home_signer is not None:
                private = await stack.enter_async_context(TestClient(TestServer(entry)))
                home = Home()
                home.link.state = "ready"
                home.link.base_url = str(private.make_url("")).rstrip("/")
                entry = create_home_app(
                    home,
                    frontend=None,
                    forward_to=home_signer,
                    browser_binding_path=binding_path,
                )
            server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server_tls.load_cert_chain(tls_dir / "service-cert.pem", tls_dir / "service-key.pem")
            public = TestServer(entry)
            await public.start_server(ssl=server_tls)
            client = await stack.enter_async_context(
                TestClient(public, connector=TCPConnector(ssl=client_tls))
            )
        public_origin = str(client.make_url("")).rstrip("/")
        client.session.headers.update(
            {
                "Origin": public_origin,
                "X-Forwarded-Proto": "http" if proxied else "https",
                "X-Forwarded-Host": "untrusted.example",
                "Forwarded": "proto=http;host=untrusted.example",
            }
        )
        out = await client.get("/api/account")
        assert await out.json() == {
            "available": True,
            "canStartSignIn": True,
            "signInUnavailableReason": None,
            "signedIn": False,
            "profile": None,
            "principalRevision": "local",
            "signIn": {"state": "idle"},
        }
        start = await client.post("/api/account/sign-in", json={})
        assert start.status == 202
        assert bool(start.cookies["dinkster_account"]["secure"]) is proxied
        pending = await start.json()
        assert pending["signIn"] == {"state": "pending"}
        choices = await client.get("/api/account/projects")
        assert choices.status == 409
        assert await choices.json() == {"error": "account-sign-in-pending"}
        code = await client.post("/api/account/sign-in/code")
        assert code.status == 409
        fields = parse_qs(urlsplit(pending["authorizationUrl"]).query)
        assert fields["nonce"]
        duplicate = await client.post("/api/account/sign-in", json={})
        assert (await duplicate.json())["authorizationUrl"] == pending["authorizationUrl"]
        cancelled = await client.delete("/api/account/sign-in")
        assert (await cancelled.json())["signIn"] == {"state": "idle"}
        assert not session.state_path.exists()
        assert not session.token_path.exists()
        assert [path for path, _ in identity["requests"]] == ["/register"]
        start = await client.post("/api/account/sign-in", json={})
        fields = parse_qs(urlsplit((await start.json())["authorizationUrl"]).query)
        denied_url = (
            fields["redirect_uri"][0]
            + "?"
            + urlencode(
                {"state": fields["state"][0], "iss": identity["base"], "error": "private-error"}
            )
        )

        def deny():
            with urlopen(denied_url, timeout=5) as response:
                assert response.status == 200

        await asyncio.to_thread(deny)
        document = {}
        for _ in range(100):
            document = await (await client.get("/api/account")).json()
            if document["signIn"]["state"] != "pending":
                break
            await asyncio.sleep(0.01)
        assert document["signIn"] == {"state": "failed", "error": "account-sign-in-failed"}
        assert document["signedIn"] is False
        assert not session.state_path.exists()
        assert not session.token_path.exists()
        start = await client.post("/api/account/sign-in", json={})
        fields = parse_qs(urlsplit((await start.json())["authorizationUrl"]).query)
        identity["challenge"] = fields["code_challenge"][0]
        callback = (
            fields["redirect_uri"][0]
            + "?"
            + urlencode(
                {"state": fields["state"][0], "iss": identity["base"], "code": "one-use-code"}
            )
        )

        def finish():
            with urlopen(callback, timeout=5) as response:
                assert response.status == 200
                assert f'href="{public_origin}/"' in response.read().decode()

        pending_status = None
        if not legacy:
            hold_status = True
            pending_status = asyncio.ensure_future(client.get("/api/account"))
            async with asyncio.timeout(5):
                await status_entered.wait()
        await asyncio.to_thread(finish)
        if pending_status is not None:
            async with asyncio.timeout(5):
                while (await (await client.get("/api/jobs")).json())["principal"] != "account-id":
                    await asyncio.sleep(0.01)
            hold_status = False
            status_release.set()
            stale_status = await (await pending_status).json()
            assert stale_status["principalRevision"] == "local"
            assert stale_status["signIn"] == {"state": "pending"}
        document = {}
        response = out
        for _ in range(100):
            response = await client.get("/api/account")
            document = await response.json()
            if document["signIn"]["state"] != "pending":
                break
            await asyncio.sleep(0.01)
        revision = document.pop("principalRevision")
        assert (revision != "local") is (not legacy)
        assert (await (await client.get("/api/jobs")).json())["principal"] == (
            "local" if legacy else "account-id"
        )
        async with ClientSession(connector=TCPConnector(ssl=client_tls)) as other:
            unbound = await other.get(client.make_url("/api/account"))
            unbound_status = await unbound.json()
            assert unbound_status["principalRevision"] == "local"
            assert unbound_status["signedIn"] is False
            assert unbound_status["profile"] is None
            assert (await (await other.get(client.make_url("/api/jobs"))).json())[
                "principal"
            ] == "local"
            if not legacy:
                browser_ticket = (await (await client.post("/api/auth/ws-ticket")).json())["ticket"]
                try:
                    async with other.ws_connect(
                        client.make_url("/api/events"), params={"ticket": browser_ticket}
                    ):
                        pytest.fail("Unbound browser redeemed an account WebSocket ticket")
                except WSServerHandshakeError as error:
                    if error.status != 401:
                        pytest.fail(f"Unbound browser ticket returned HTTP {error.status}")
            forged = await other.get(
                client.make_url("/api/jobs"), headers={"Cookie": "dinkster_account=forged"}
            )
            assert forged.status == 401
        refused = await client.post(
            "/api/account/sign-out", json={}, headers={"Origin": "https://foreign.example"}
        )
        assert refused.status == 403
        assert document == {
            "available": True,
            "canStartSignIn": True,
            "signInUnavailableReason": None,
            "signedIn": not legacy,
            **(
                {"machinesUrl": identity["base"] + "/account/security#signed-in-computers"}
                if not legacy
                else {}
            ),
            "profile": None
            if identity.get("scope")
            else {"displayName": "Test Person", "email": "person@example.test"},
            "signIn": {"state": "idle"},
        }
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["Referrer-Policy"] == "no-referrer"
        if identity.get("scope"):
            assert not any(path == "/userinfo" for path, _ in identity["requests"])
        else:
            identity.update(name=" \t", email={"unsafe": "value"})
            empty_profile = await (await client.get("/api/account")).json()
            assert empty_profile["profile"] == {"displayName": None, "email": None}
            identity["profile_denied"] = True
            unavailable = await client.get("/api/account")
            assert unavailable.status == 503
            assert await unavailable.json() == {"error": "account-status-unavailable"}
        await asyncio.to_thread(
            session.prepare_run, "browser-run", {"issuer": identity["base"], "id": PROJECT}
        )
        assert list(session.run_token_directory.iterdir())
        old_cookie = client.session.cookie_jar.filter_cookies(client.make_url("/"))[
            "dinkster_account"
        ].value
        ticket = (await (await client.post("/api/auth/ws-ticket")).json())["ticket"]
        live_ticket = (await (await client.post("/api/auth/ws-ticket")).json())["ticket"]
        socket = await client.ws_connect("/api/events", params={"ticket": live_ticket})
        await socket.send_str("read")
        assert await socket.receive_json() == {
            "principal": "local" if legacy else "account-id",
            "allowed": True,
        }
        signed_out = await client.post("/api/account/sign-out", json={})
        out_document = await signed_out.json()
        assert out_document["signedIn"] is False
        assert out_document["principalRevision"] == "local"
        assert (await (await client.get("/api/jobs")).json())["principal"] == "local"
        stale = await client.get("/api/jobs", headers={"Cookie": f"dinkster_account={old_cookie}"})
        assert stale.status == 401
        if proxied and not legacy:
            assert (await socket.receive(timeout=5)).type in {WSMsgType.CLOSE, WSMsgType.CLOSED}
        else:
            await socket.send_str("read")
            assert (await socket.receive_json())["allowed"] is legacy
        await socket.close()
        if not legacy:
            old_ticket = await client.get(
                "/api/events", params={"ticket": ticket}, headers={"Upgrade": "websocket"}
            )
            assert old_ticket.status == 401
            assert await old_ticket.json() == {"error": "account-session-ended"}
        assert not session.state_path.exists()
        assert not session.token_path.exists()
        if not legacy:
            identity["profile_denied"] = False
            for subject, invalidation in (
                ("other-account", "sign-out"),
                ("account-id", "sign-out"),
                ("account-id", "expiry"),
                ("account-id", "replacement"),
            ):
                identity["subject"] = subject
                start = await client.post("/api/account/sign-in", json={})
                fields = parse_qs(urlsplit((await start.json())["authorizationUrl"]).query)
                identity["challenge"] = fields["code_challenge"][0]
                callback = (
                    fields["redirect_uri"][0]
                    + "?"
                    + urlencode(
                        {
                            "state": fields["state"][0],
                            "iss": identity["base"],
                            "code": "one-use-code",
                        }
                    )
                )
                await asyncio.to_thread(finish)
                async with asyncio.timeout(5):
                    while True:
                        status = await (await client.get("/api/account")).json()
                        if status["signIn"]["state"] != "pending":
                            break
                        await asyncio.sleep(0.01)
                assert (await (await client.get("/api/jobs")).json())["principal"] == subject
                assert status["principalRevision"] not in {"local", revision}
                revision = status["principalRevision"]
                if invalidation != "sign-out":
                    state = json.loads(session.state_path.read_text())
                    invalid = dict(state)
                    profile_request = None
                    if proxied and invalidation == "expiry":
                        identity["profile_entered"] = threading.Event()
                        identity["profile_release"] = threading.Event()
                        profile_request = asyncio.ensure_future(
                            client.delete("/api/account/sign-in")
                        )
                        assert await asyncio.to_thread(identity["profile_entered"].wait, 5)
                    if invalidation == "expiry":
                        invalid["expires_at"] = time.time() - 1
                    else:
                        invalid["session_id"] = "replacement-native-session"
                    session.state_path.write_text(json.dumps(invalid))
                    refused = await client.get("/api/jobs")
                    assert refused.status == 401
                    assert await refused.json() == {"error": "account-session-ended"}
                    if profile_request is not None:
                        identity["profile_release"].set()
                        try:
                            response = await profile_request
                        except ServerDisconnectedError:
                            pass
                        else:
                            assert response.status in {401, 403}, (
                                "Released a revoked account profile"
                            )
                        identity.pop("profile_entered")
                        identity.pop("profile_release")
                    # A later valid native state cannot revive a revoked browser binding.
                    session.state_path.write_text(json.dumps(state))
                    status = await (await client.get("/api/account")).json()
                    assert status["principalRevision"] == "local"
                    assert status["signedIn"] is False
                    assert status["profile"] is None
                    assert (await (await client.get("/api/jobs")).json())["principal"] == "local"
                await client.post("/api/account/sign-out", json={})


def test_cli_account_link_changes_only_the_named_library_project(
    identity, tmp_path, monkeypatch, capsys
):
    home = tmp_path / "account"
    install = tmp_path / "install"
    root = tmp_path / "library"
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=home, install_root=install)
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)
    assert session.projects()[-1]["id"] == PROJECT
    legacy_project = "c660f30c-c170-4312-a08a-542d6ce39e93"
    _legacy_selection(session, legacy_project, "legacy-gateway-token")
    original_state = session.state_path.read_bytes()
    original_token = session.token_path.read_bytes()
    prefix = [
        "account",
        "--root",
        str(install),
        "--identity-base",
        identity["base"],
        "--catalog-base",
        identity["base"],
        "--gateway-base",
        identity["base"],
    ]
    for arguments in (("select-project", legacy_project), ("refresh",)):
        with pytest.raises(SystemExit) as removed:
            main([*prefix, *arguments])
        assert removed.value.code == 2
    for exists in (False, True):
        if exists:
            root.mkdir()
        assert (
            main(
                [
                    *prefix,
                    "link-project",
                    PROJECT,
                    "--library-root",
                    str(root),
                    "--project",
                    "default",
                    "--revision",
                    "1",
                ]
            )
            == 1
        )
        assert not root.exists() if not exists else not any(root.iterdir())
    with LibraryClient(root) as library:
        for project in ("film", "other", "deleted"):
            library.call("projects.register", id=project)
        library.call("projects.delete", id="deleted", revision=1)
        other = library.call("projects.get", id="other")

        def command(operation, *, project="film", revision=1, account=PROJECT):
            return main(
                [
                    *prefix,
                    operation,
                    "--library-root",
                    str(root),
                    "--project",
                    project,
                    "--revision",
                    str(revision),
                    *([account] if operation == "link-project" else []),
                ]
            )

        for project in ("missing", "deleted"):
            assert command("link-project", project=project) == 1
        assert library.call("projects.get", id="missing")["project"] is None
        assert command("link-project", account="not-a-uuid") == 1
        assert command("link-project", account="ffffffff-ffff-4fff-bfff-ffffffffffff") == 1
        assert command("link-project") == 0
        linked = cast(dict, library.call("projects.get", id="film")["project"])
        assert linked["accountProject"] == {
            "issuer": identity["base"],
            "id": PROJECT,
            "displayName": "My project",
        }
        assert linked["revision"] == 2
        assert command("unlink-project") == 1
        assert library.call("projects.get", id="film")["project"] == linked
        assert library.call("projects.get", id="other") == other
        assert session.state_path.read_bytes() == original_state
        assert session.token_path.read_bytes() == original_token
        session.logout()
        assert command("link-project", revision=2) == 1
        assert library.call("projects.get", id="film")["project"] == linked
        assert command("unlink-project", revision=2) == 0
        unlinked = cast(dict, library.call("projects.get", id="film")["project"])
        assert unlinked["accountProject"] is None
        assert unlinked["revision"] == 3
        assert library.call("projects.get", id="other") == other
        assert not session.state_path.exists()
        assert not session.token_path.exists()
    output = capsys.readouterr()
    for secret in ("oauth-first", "oauth-next", "refresh-next", "legacy-gateway-token"):
        assert secret not in output.out + output.err


def test_account_project_link_is_sanitized_authorized_and_revision_guarded(identity, tmp_path):
    identity["project_extra"] = {"access_token": "private-provider-token", "owner": "private-owner"}
    services = resolve_services(identity_base=identity["base"], catalog_base=identity["base"])
    session = AccountSession(services, home=tmp_path / "account")
    opener, callbacks = browser(identity)
    session.login(open_browser=opener, timeout=5)
    for thread in callbacks:
        thread.join(timeout=5)

    class Auth:
        async def authenticate(self, token):
            if token in {"operator", "agent", "editor"}:
                capabilities = {"assets:read", "assets:write", "settings:read"}
                if token != "editor":
                    capabilities.add("settings:write")
                return Principal(
                    token,
                    {"*": frozenset(capabilities)},
                    kind="agent" if token == "agent" else "human",
                )
            return None

    async def scenario():
        with LibraryClient(tmp_path / "library") as helper:
            helper.call("projects.register", id="film")
            helper.call("projects.register", id="other")
            helper.call("projects.register", id="deleted")
            helper.call("projects.delete", id="deleted", revision=1)
            helper.call("projects.register", id="older")
            old_link = {"issuer": identity["base"], "id": PROJECT}
            helper.call(
                "projects.patch", id="older", revision=1, patch={"accountProject": old_link}
            )
            assert (
                cast(dict, helper.call("projects.get", id="older")["project"])["accountProject"]
                == old_link
            )
            app = web.Application()
            app[PROJECTS_KEY] = AsyncLibraryClient(helper)
            install_auth(app, Auth())
            add_account_routes(app, session)
            app.router.add_patch("/api/projects/{project}", project_request)
            headers = {"Authorization": "Bearer operator"}
            async with TestClient(TestServer(app), headers=headers) as client:
                for token, expected in (("unknown", 401), ("agent", 403), ("editor", 403)):
                    for method, path in (
                        ("GET", "/api/account/projects"),
                        ("PUT", "/api/account/projects/film"),
                    ):
                        response = await client.request(
                            method,
                            path,
                            headers={"Authorization": f"Bearer {token}"},
                            json={"revision": 1, "accountProject": PROJECT},
                        )
                        assert response.status == expected
                response = await client.get("/api/account/projects")
                choices = await response.json()
                assert response.status == 200
                assert choices["issuer"] == identity["base"]
                assert len(choices["projects"]) == 101
                assert choices["projects"][-1] == {"id": PROJECT, "displayName": "My project"}
                assert all(set(row) == {"id", "displayName"} for row in choices["projects"])
                assert response.headers["Cache-Control"] == "no-store"
                remembered = {**old_link, "displayName": "My project"}
                assert (
                    cast(dict, helper.call("projects.get", id="older")["project"])["accountProject"]
                    == remembered
                )
                identity["project_extra"]["display_name"] = " \t"
                response = await client.get("/api/account/projects")
                assert (await response.json())["projects"][-1]["displayName"] is None
                assert (
                    cast(dict, helper.call("projects.get", id="older")["project"])["accountProject"]
                    == remembered
                )
                identity["project_extra"]["display_name"] = "My project"
                path = "/api/account/projects/film"
                for body in (
                    {},
                    {"revision": True, "accountProject": PROJECT},
                    {"revision": 1, "accountProject": "not-a-uuid"},
                    {"revision": 1, "accountProject": PROJECT, "issuer": "https://wrong.test"},
                ):
                    assert (await client.put(path, json=body)).status == 400
                unknown = "ffffffff-ffff-4fff-bfff-ffffffffffff"
                assert (
                    await client.put(path, json={"revision": 1, "accountProject": unknown})
                ).status == 400
                for project in ("missing", "deleted"):
                    assert (
                        await client.put(
                            f"/api/account/projects/{project}",
                            json={"revision": 1, "accountProject": PROJECT},
                        )
                    ).status == 404
                direct = await client.patch(
                    "/api/projects/film",
                    json={
                        "revision": 1,
                        "patch": {"accountProject": {"issuer": identity["base"], "id": PROJECT}},
                    },
                )
                assert direct.status == 400
                response = await client.put(path, json={"revision": 1, "accountProject": PROJECT})
                assert response.status == 200
                linked = (await response.json())["project"]
                assert linked["accountProject"] == remembered
                assert linked["revision"] == 2
                other = cast(dict, helper.call("projects.get", id="other")["project"])
                assert other["accountProject"] is None
                assert not session.token_path.exists()
                identity["project_extra"]["display_name"] = "Renamed studio"
                response = await client.get("/api/account/projects")
                assert response.status == 200
                assert (await response.json())["projects"][-1]["displayName"] == "Renamed studio"
                linked = cast(dict, helper.call("projects.get", id="film")["project"])
                renamed = {**old_link, "displayName": "Renamed studio"}
                assert linked["accountProject"] == renamed
                assert linked["revision"] == 3
                assert (
                    cast(dict, helper.call("projects.get", id="older")["project"])["accountProject"]
                    == renamed
                )
                await client.get("/api/account/projects")
                assert helper.call("projects.get", id="film")["project"] == linked
                retargeted = helper.call(
                    "projects.patch",
                    id="older",
                    revision=4,
                    patch={"accountProject": {"id": unknown}},
                )
                assert cast(dict, retargeted["project"])["accountProject"] == {
                    "issuer": identity["base"],
                    "id": unknown,
                }
                stale = await client.put(path, json={"revision": 1, "accountProject": None})
                assert stale.status == 409
                await asyncio.to_thread(session.logout)
                unavailable = await client.put(
                    path, json={"revision": 3, "accountProject": PROJECT}
                )
                assert unavailable.status == 503
                assert helper.call("projects.get", id="film")["project"] == linked
                response = await client.put(path, json={"revision": 3, "accountProject": None})
                assert response.status == 200
                assert (await response.json())["project"]["accountProject"] is None
                assert not session.state_path.exists()

    run_scenario(scenario())


@pytest.mark.parametrize("machine_details", [None, False, True])
def test_unconfigured_account_routes_do_not_offer_sign_in(machine_details):
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    async def scenario():
        app = web.Application()
        signer = Ed25519PrivateKey.generate()
        install_auth(
            app,
            forwarded_by=signer.public_key().public_bytes_raw()
            if machine_details is not None
            else None,
        )
        add_account_routes(app, None)
        async with TestClient(TestServer(app)) as client:
            headers = {}
            if machine_details is not None:
                principal = Principal(
                    "reader",
                    {
                        "local": frozenset()
                        if machine_details
                        else frozenset({"settings:read", "settings:write"})
                    },
                    machine_permissions=frozenset(
                        {"see-machine-details"} if machine_details else ()
                    ),
                )
                headers[CALLER_HEADER] = sign_caller(
                    signer,
                    principal,
                    method="GET",
                    target="/api/account",
                    local_to_machine=False,
                    machine_access_enabled=True,
                )
            response = await client.get("/api/account", headers=headers)
            if machine_details is False:
                assert response.status == 403
                return
            assert response.status == 200
            assert await response.json() == {
                "available": False,
                "canStartSignIn": False,
                "signInUnavailableReason": "account-unavailable",
                "principalRevision": "local",
                "signedIn": False,
                "profile": None,
                "signIn": {"state": "idle"},
            }
            if machine_details is not None:
                return
            response = await client.post("/api/account/sign-in", json={})
            assert response.status == 409
            assert await response.json() == {"error": "account-unavailable"}

    run_scenario(scenario())


@pytest.mark.parametrize("machine_access", [False, True])
def test_account_routes_require_operator_and_bind_pending_owner(identity, tmp_path, machine_access):
    run_scenario(_account_route_authority(identity, tmp_path, machine_access))


def test_account_sign_in_uses_entry_locality_behind_private_proxy(identity, tmp_path):
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    async def scenario():
        session = AccountSession(
            resolve_services(identity_base=identity["base"], catalog_base=identity["base"]),
            home=tmp_path,
        )
        app = web.Application()
        signer = Ed25519PrivateKey.generate()
        install_auth(app, forwarded_by=signer.public_key().public_bytes_raw())
        add_account_routes(app, session)
        principal = Principal(
            "shared",
            {"local": frozenset()},
            local=True,
            machine_permissions=frozenset({"manage-access", "see-machine-details"}),
        )
        async with TestClient(TestServer(app)) as client:

            async def request(method, path, local):
                return await client.request(
                    method,
                    path,
                    json={} if method == "POST" else None,
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            principal,
                            method=method,
                            target=path,
                            local_to_machine=local,
                            machine_access_enabled=True,
                        ),
                    },
                )

            for local in (False, True):
                status = await request("GET", "/api/account", local)
                assert status.status == 200
                assert (await status.json())["canStartSignIn"] is local
            for path in ("/api/account/sign-in", "/api/account/sign-in/code"):
                denied = await request("POST", path, False)
                assert denied.status == 409
                assert (await denied.json())["error"] == "account-sign-in-requires-engine-machine"
            status = await request("GET", "/api/account", True)
            assert (await status.json())["signIn"] == {"state": "idle"}
            started = await request("POST", "/api/account/sign-in", True)
            assert started.status == 202
            # The private listener cannot use a cookie to add ownership that
            # was absent from the entry's signed caller assertion.
            cancelled = await request("DELETE", "/api/account/sign-in", True)
            assert cancelled.status == 403
            status = await request("GET", "/api/account", True)
            assert (await status.json())["signIn"] == {"state": "pending"}

    run_scenario(scenario())


async def _account_route_authority(identity, tmp_path, machine_access):
    from dinkster_security.machine_access import MachineAccessPolicy

    class Auth:
        async def authenticate(self, token):
            if token == "operator":
                return Principal(
                    "owner",
                    {
                        "*": frozenset()
                        if machine_access
                        else frozenset({"settings:read", "settings:write"})
                    },
                )
            if token == "other":
                return Principal("other", {"*": frozenset({"settings:read", "settings:write"})})
            if token == "agent":
                return Principal(
                    "agent", {"*": frozenset({"settings:read", "settings:write"})}, kind="agent"
                )
            return None

    session = AccountSession(
        resolve_services(identity_base=identity["base"], catalog_base=identity["base"]),
        home=tmp_path,
    )
    app = web.Application()
    # The supervisor passes its browser-facing origin to the engine it proxies.
    app[BROWSER_ORIGINS_KEY] = frozenset({"http://127.0.0.1:3"})
    policy = MachineAccessPolicy() if machine_access else None
    install_auth(app, Auth(), machine_access=policy)
    add_account_routes(app, session)
    async with TestClient(TestServer(app)) as client:
        for method, path in (
            ("GET", "/api/account"),
            ("POST", "/api/account/sign-in"),
            ("DELETE", "/api/account/sign-in"),
            ("POST", "/api/account/sign-out"),
        ):
            response = await client.request(method, path, json={})
            assert response.status == 401
            response = await client.request(
                method, path, json={}, headers={"Authorization": "Bearer agent"}
            )
            assert response.status == 403
        if policy is not None:
            policy.level = "locked"
            for method, path in (
                ("POST", "/api/account/sign-in"),
                ("DELETE", "/api/account/sign-in"),
                ("POST", "/api/account/sign-in/code"),
                ("POST", "/api/account/sign-out"),
            ):
                denied = await client.request(
                    method, path, json={}, headers={"Authorization": "Bearer other"}
                )
                assert denied.status == 403
                assert (await denied.json())["error"] == "machine-permission-required"
            policy.level = "this-computer-only"
        started = await client.post(
            "/api/account/sign-in", json={}, headers={"Authorization": "Bearer operator"}
        )
        assert started.status == 202
        for method, path in (
            ("POST", "/api/account/sign-in"),
            ("DELETE", "/api/account/sign-in"),
            ("POST", "/api/account/sign-out"),
        ):
            response = await client.request(
                method, path, json={}, headers={"Authorization": "Bearer other"}
            )
            assert response.status == 403
        remote_status = await client.get(
            "/api/account", headers={"Authorization": "Bearer operator", "Host": "remote.example"}
        )
        remote_document = await remote_status.json()
        assert remote_document["signIn"] == {"state": "pending"}
        cancelled = await client.delete(
            "/api/account/sign-in",
            headers={"Authorization": "Bearer operator", "Host": "remote.example"},
        )
        assert cancelled.status == 200
        assert (await cancelled.json())["signIn"] == {"state": "idle"}
        assert remote_document["canStartSignIn"] is False
        assert (
            remote_document["signInUnavailableReason"] == "account-sign-in-requires-engine-machine"
        )
        remote = await client.post(
            "/api/account/sign-in",
            json={},
            headers={"Authorization": "Bearer operator", "Host": "remote.example"},
        )
        assert remote.status == 409
        assert (await remote.json())["error"] == "account-sign-in-requires-engine-machine"
        # Through the supervisor's proxy the browser's origin is the public port,
        # never the engine's own Host.
        proxied = {"Authorization": "Bearer operator", "Origin": "http://127.0.0.1:1"}
        other_site = await client.post(
            "/api/account/sign-in", json={}, headers={**proxied, "Sec-Fetch-Site": "same-site"}
        )
        assert other_site.status == 403
        started = await client.post(
            "/api/account/sign-in", json={}, headers={**proxied, "Sec-Fetch-Site": "same-origin"}
        )
        assert started.status == 202
        fields = parse_qs(urlsplit((await started.json())["authorizationUrl"]).query)
        identity["challenge"] = fields["code_challenge"][0]
        callback_url = (
            fields["redirect_uri"][0]
            + "?"
            + urlencode(
                {"state": fields["state"][0], "iss": identity["base"], "code": "one-use-code"}
            )
        )

        def complete():
            with urlopen(callback_url, timeout=5) as response:
                assert response.status == 200

        await asyncio.to_thread(complete)
        for _ in range(100):
            response = await client.get("/api/account", headers={"Authorization": "Bearer other"})
            if (await response.json()).get("signedIn"):
                break
            await asyncio.sleep(0.01)
        # A WebSocket handshake carries the account cookie and only an Origin:
        # an origin the operator allows passes, any other is still refused.
        for origin, status in (("http://127.0.0.1:3", 200), ("http://127.0.0.1:1", 403)):
            response = await client.get("/api/account", headers={"Origin": origin})
            assert response.status == status
        response = await client.post(
            "/api/account/sign-out", json={}, headers={"Authorization": "Bearer other"}
        )
        assert response.status == 200
        assert (await response.json())["signedIn"] is False
