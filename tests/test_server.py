"""dinkster-server: queue policy above the engine plus the native HTTP/WS
protocol (DESIGN 3.5, 3.10). Job identity is (clientId, jobId); events are
typed; node progress is a state map, never a single cursor."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_caches import MemoryLRUCache
from dinkster_collab import SessionService, add_session_routes
from dinkster_engine import (
    CompiledGraph,
    Engine,
    EngineEvent,
    EventListener,
    ExecutionRuntime,
)
from dinkster_graph import Graph, GraphNode, Link, RegionNode, RegionOutput, graph_to_wire, validate
from dinkster_memory import (
    ConsumerItem,
    MeasuredMemory,
    MemoryGovernor,
    PageMap,
    PressureSignal,
    Shedder,
)
from dinkster_protocol import (
    GRAPH_COMPILERS_SURFACE,
    GraphCompilerRegistrySnapshot,
    KeyedContribution,
    MachineIdentity,
    PackSettingsSchema,
)
from dinkster_schema import (
    Choice,
    Formula,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    ReplacementCase,
    ReplacementRule,
    TypeExpr,
    ValueTransform,
    build_node_types,
    build_schemas,
    report_preview,
    report_progress,
)
from dinkster_server import (
    BINARY_BLOB_KEY,
    STATE_KEY,
    Job,
    PackFrontendAsset,
    PackInfo,
    Principal,
    SecretWorker,
    WorkerInfo,
    create_app,
    principal_for,
    resolve_scope,
)
from dinkster_server.machines import INSTALL_ACCOUNT_KEY
from dinkster_values import (
    CURVE_TYPE,
    PNG_CONTAINER_VERSION,
    Curve,
    TypeRegistry,
    register_core_types,
    register_curve_type,
)
from dinkster_workers import InProcessWorker
from dinkster_workers.catalog import CatalogTypes
from scaffold_nodes import (
    SCAFFOLD_NODES,
    register_scaffold_types,
    scaffold_choices,
    scaffold_lazy_choices,
)

from tests.async_scenarios import run_scenario

STRING = TypeExpr.concrete("STRING")
FLOAT = TypeExpr.concrete("FLOAT")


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


class Shout(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.shout",
            body=(Input("text", STRING), Output("out", STRING)),
        )

    @classmethod
    async def execute(cls, *, text: str) -> Mapping[str, object]:
        return cls.outputs(out=text.upper())


class Sleeper(Node):
    """Waits on a class-level gate so tests control when jobs finish."""

    gate: asyncio.Event
    entered: asyncio.Event

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.sleeper",
            body=(Input("tag", STRING), Output("out", STRING)),
            idempotent=False,  # never coalesced/cached across tests
        )

    @classmethod
    async def execute(cls, *, tag: str) -> Mapping[str, object]:
        Sleeper.entered.set()
        await Sleeper.gate.wait()
        return cls.outputs(out=tag)


class Boom(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.boom",
            body=(Input("tag", STRING), Output("out", STRING)),
        )

    @classmethod
    async def execute(cls, *, tag: str) -> Mapping[str, object]:
        raise ValueError(f"boom: {tag}")


class ShapeBoom(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.shape_boom",
            body=(Input("layout", STRING), Output("out", STRING)),
        )

    @classmethod
    async def execute(cls, *, layout: str) -> Mapping[str, object]:
        if layout == "permutation":
            raise RuntimeError(
                "size mismatch for input: got torch.Size([1, 64, 64, 4]) "
                "and expected torch.Size([1, 4, 64, 64])"
            )
        raise RuntimeError(
            "The size of tensor a (64) must match the size of tensor b (32) "
            "at non-singleton dimension 2"
        )


class Previewer(Node):
    """Reports progress and a binary preview while running (DESIGN 3.5)."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.previewer",
            body=(Input("text", STRING), Output("out", STRING)),
            idempotent=False,  # never cached: events must fire every run
        )

    @classmethod
    async def execute(cls, *, text: str) -> Mapping[str, object]:
        report_progress(1, 2, text="rendering")
        report_preview(b"\x89png-bytes", mime="image/png", width=2, height=2)
        return cls.outputs(out=text)


class Splitter(Node):
    """List output: descriptors must carry runtime length (DESIGN 3.13)."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.splitter",
            body=(Input("text", STRING), Output("words", TypeExpr.list_of(STRING))),
        )

    @classmethod
    async def execute(cls, *, text: str) -> Mapping[str, object]:
        return cls.outputs(words=text.split())


NODES: list[type[Node]] = [Echo, Shout, Sleeper, Boom, ShapeBoom, Previewer, Splitter]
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


def compiler_runtime(engine: Engine) -> ExecutionRuntime:
    async def unused_transport(*_args: object) -> Mapping[str, object]:
        raise AssertionError("tests replace compile_for_execution before transport")

    contribution = KeyedContribution(
        surface_id=GRAPH_COMPILERS_SURFACE,
        id="test.compiler",
        behavior_metadata=(("contractVersion", 1), ("order", 0)),
    )
    return replace(
        engine.pin_execution(),
        graph_compiler_registry=GraphCompilerRegistrySnapshot((contribution,)),
        graph_compile_transport=unused_transport,
    )


def generated_echo_compiled(runtime: ExecutionRuntime, text: str = "compiled") -> CompiledGraph:
    node_id = "$gen-test-compiled"
    return CompiledGraph(
        Graph({node_id: GraphNode("test.echo", {"text": text})}),
        (node_id,),
        runtime.extension_snapshot_digest,
        {
            node_id: {
                "nodeId": node_id,
                "compilerId": "test.compiler",
                "passIndex": 0,
                "sources": ("e",),
                "localKey": "compiled",
            }
        },
    )


def echo_graph(text: str = "hello") -> Graph:
    return Graph(
        nodes={
            "e": GraphNode("test.echo", {"text": text}),
            "s": GraphNode("test.shout", {"text": Link("e", "out")}),
        }
    )


def reset_sleeper() -> None:
    Sleeper.gate = asyncio.Event()
    Sleeper.entered = asyncio.Event()


async def wait_for_state(job: Job, *states: str, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while job.state not in states:
            await asyncio.sleep(0.005)


# -- queue policy (no HTTP) ---------------------------------------------------


# -- HTTP/WS protocol ---------------------------------------------------------


async def make_client() -> TestClient:
    app = create_app(make_engine, SCHEMAS)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


class StubAuthenticator:
    def __init__(self, principal: Principal) -> None:
        self.principal = principal
        self.tokens: list[str] = []

    async def authenticate(self, token: str) -> Principal | None:
        self.tokens.append(token)
        return self.principal if token == "accepted" else None


class MappingAuthenticator:
    def __init__(self, principals: Mapping[str, Principal]) -> None:
        self.principals = dict(principals)

    async def authenticate(self, token: str) -> Principal | None:
        return self.principals.get(token)


def test_machine_trust_is_account_owned_persistent_and_bound_to_peer_identity(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        peers = [
            WorkerInfo("local", "connected", (), machine_id="local"),
            WorkerInfo("render", "connected", (), machine_id="tls-sha256:original"),
            WorkerInfo("unverified", "connected", ()),
        ]
        auth = MappingAuthenticator(
            {
                "alice": Principal("alice", {}),
                "bob": Principal("bob", {}),
                "agent": Principal("agent", {}, kind="agent"),
                "delegated": Principal("alice", {}, delegation_id="delegation"),
            }
        )

        def app() -> web.Application:
            return create_app(
                make_engine,
                SCHEMAS,
                authenticator=auth,
                workers=lambda: tuple(peers),
                machine_trust_path=tmp_path / "machine-trust.sqlite3",
            )

        async def list_trust(client: TestClient, token: str) -> list[bool]:
            response = await client.get(
                "/api/machines", headers={"Authorization": "Bearer " + token}
            )
            assert response.status == 200
            assert response.headers["Cache-Control"] == "no-store"
            return [item["trusted"] for item in (await response.json())["machines"]]

        async with TestClient(TestServer(app())) as client:
            assert (await client.get("/api/machines")).status == 401
            assert await list_trust(client, "alice") == [True, False, False]
            for token in ("agent", "delegated"):
                response = await client.put(
                    "/api/machines/render/trust",
                    json={"machineId": "tls-sha256:original", "trusted": True},
                    headers={"Authorization": "Bearer " + token},
                )
                assert response.status == 403
            response = await client.put(
                "/api/machines/render/trust",
                json={"machineId": "tls-sha256:original", "trusted": True},
                headers={"Authorization": "Bearer alice"},
            )
            assert response.status == 200
            assert (await response.json())["trusted"] is True
            assert await list_trust(client, "alice") == [True, True, False]
            assert await list_trust(client, "bob") == [True, False, False]
            for name, machine_id in (("local", "local"), ("unverified", "claimed")):
                response = await client.put(
                    f"/api/machines/{name}/trust",
                    json={"machineId": machine_id, "trusted": True},
                    headers={"Authorization": "Bearer alice"},
                )
                assert response.status == 409

            # Offline, a marked machine keeps its mark visible to the account that
            # set it, which can clear it without waiting for it to reconnect.
            online = peers[1]
            peers[1] = replace(
                online, status="disconnected", machine_id=None, last_machine_id=online.machine_id
            )

            async def offline_change(token: str, trusted: bool) -> int:
                response = await client.put(
                    "/api/machines/render/trust",
                    json={"machineId": "tls-sha256:original", "trusted": trusted},
                    headers={"Authorization": "Bearer " + token},
                )
                return response.status

            assert await list_trust(client, "bob") == [True, False, False]
            assert await offline_change("bob", False) == 409
            assert await offline_change("alice", True) == 409
            assert await list_trust(client, "alice") == [True, True, False]
            assert await offline_change("alice", False) == 200
            assert await list_trust(client, "alice") == [True, False, False]
            peers[1] = online
            assert await list_trust(client, "alice") == [True, False, False]
            response = await client.put(
                "/api/machines/render/trust",
                json={"machineId": "tls-sha256:original", "trusted": True},
                headers={"Authorization": "Bearer alice"},
            )
            assert response.status == 200

        async with TestClient(TestServer(app())) as client:
            assert await list_trust(client, "alice") == [True, True, False]
            peers[1] = replace(peers[1], name="renamed")
            assert await list_trust(client, "alice") == [True, True, False]
            peers[1] = replace(peers[1], machine_id="tls-sha256:replacement")
            assert await list_trust(client, "alice") == [True, False, False]
            response = await client.put(
                "/api/machines/renamed/trust",
                json={"machineId": "tls-sha256:original", "trusted": True},
                headers={"Authorization": "Bearer alice"},
            )
            assert response.status == 409
            peers[1] = replace(peers[1], machine_id="tls-sha256:original")
            response = await client.put(
                "/api/machines/renamed/trust",
                json={"machineId": "tls-sha256:original", "trusted": False},
                headers={"Authorization": "Bearer alice"},
            )
            assert response.status == 200
            assert (await response.json())["trusted"] is False
            assert await list_trust(client, "alice") == [True, False, False]

        async with TestClient(TestServer(app())) as client:
            assert await list_trust(client, "alice") == [True, False, False]

    run_scenario(scenario())


def test_account_holder_stops_trusting_a_machine_signed_in_to_their_account() -> None:
    enrollment = "0193b2a4-7c1e-7d2f-9a3b-5c6d7e8f9a0b"

    class InstallAccount:
        issuer = "https://id.invalid"

        def __init__(self) -> None:
            self.revoked: list[str] = []
            self.reachable = True

        async def subject(self) -> str | None:
            return "alice"

        async def revoke_machine(self, enrollment_id: str) -> None:
            if not self.reachable:
                raise OSError("identity unreachable")
            self.revoked.append(enrollment_id)
            # Identity revokes the enrollment, so its status answers inactive.
            answer[0] = None

    proof = MachineIdentity(
        "tls-sha256:ripper", "https://id.invalid", "alice", "account", "synthetic", enrollment
    )
    answer: list[MachineIdentity | None] = [proof]

    async def approve() -> MachineIdentity | None:
        return answer[0]

    async def scenario() -> None:
        account = InstallAccount()
        app = create_app(
            make_engine,
            SCHEMAS,
            authenticator=MappingAuthenticator(
                {
                    "alice": Principal("alice", {}, issuer="https://id.invalid"),
                    "bob": Principal("bob", {}, issuer="https://id.invalid"),
                    # The same subject named by another issuer is another account.
                    "imposter": Principal("alice", {}, issuer="https://other.invalid"),
                    "delegated": Principal(
                        "alice", {}, delegation_id="delegation", issuer="https://id.invalid"
                    ),
                }
            ),
            workers=lambda: (
                WorkerInfo("local", "connected", (), machine_id="local"),
                WorkerInfo(
                    "RipperPC", "connected", (), machine_id="tls-sha256:ripper", approve=approve
                ),
            ),
        )
        app[INSTALL_ACCOUNT_KEY] = account
        async with TestClient(TestServer(app)) as client:

            async def row(who: str) -> dict[str, object]:
                listed = await client.get(
                    "/api/machines", headers={"Authorization": "Bearer " + who}
                )
                assert listed.status == 200
                return (await listed.json())["machines"][1]

            async def stop(
                who: str, machine_id: str = "tls-sha256:ripper"
            ) -> aiohttp.ClientResponse:
                return await client.post(
                    "/api/machines/RipperPC/stop-trust",
                    json={"machineId": machine_id},
                    headers={"Authorization": "Bearer " + who},
                )

            assert (await row("alice"))["canStopTrust"] is True
            unmarked = await client.put(
                "/api/machines/RipperPC/trust",
                json={"machineId": "tls-sha256:ripper", "trusted": False},
                headers={"Authorization": "Bearer alice"},
            )
            assert (await unmarked.json())["canStopTrust"] is True
            for who in ("bob", "imposter"):
                assert (await row(who))["canStopTrust"] is False
            for who in ("bob", "imposter", "delegated"):
                assert (await stop(who)).status == 403
            changed = await stop("alice", "tls-sha256:replacement")
            assert changed.status == 409
            assert (await changed.json())["error"] == (
                "The machine changed. Refresh before changing trust"
            )
            account.reachable = False
            unreachable = await stop("alice")
            assert unreachable.status == 503
            assert await unreachable.json() == {"error": "Cannot reach your account. Try again"}
            assert account.revoked == []
            assert (await row("alice"))["trustSource"] == "account"

            account.reachable = True
            stopped = await stop("alice")
            assert stopped.status == 200
            assert account.revoked == [enrollment]
            entry = await stopped.json()
            assert (entry["trusted"], entry["trustSource"], entry["canStopTrust"]) == (
                False,
                None,
                False,
            )
            again = await stop("alice")
            assert again.status == 409
            assert await again.json() == {
                "error": "This machine is no longer signed in to your account"
            }
            assert account.revoked == [enrollment]

    run_scenario(scenario())


def test_numeric_limit_diagnostics_name_cycles_without_rejecting_the_catalog() -> None:
    async def scenario() -> None:
        integer = TypeExpr.concrete("INT")
        limited = NodeSchema(
            node_type="test.limited",
            body=(
                Input("amount", integer, pin=False, widget=NumberWidget(max=Formula("cap"))),
                Input("cap", integer, pin=False, default=0, automatic=Formula("amount - 1")),
                Input("other", integer, pin=False, widget=NumberWidget(min=Formula("floor"))),
                Input("floor", integer, pin=False),
            ),
        )
        client = TestClient(
            TestServer(create_app(make_engine, {**SCHEMAS, "test.limited": limited}))
        )
        await client.start_server()
        try:
            response = await client.get("/api/diagnostics")
            assert response.status == 200
            problems = (await response.json())["numericLimitProblems"]
            assert len(problems) == 1
            assert problems[0]["nodeType"] == "test.limited"
            assert problems[0]["field"] == "amount"
            assert problems[0]["limit"] == "max"
            assert problems[0]["cycle"] == ["amount", "cap", "amount"]
            assert "treated as unknown" in problems[0]["message"]
            catalog = await client.get("/api/nodes")
            assert catalog.status == 200
            assert "test.limited" in (await catalog.json())["nodes"]
        finally:
            await client.close()

    run_scenario(scenario())


def test_authentication_failures_are_structured_and_never_echo_tokens() -> None:
    async def scenario() -> None:
        authenticator = StubAuthenticator(Principal("alice", {"scope": frozenset()}))
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers_cases = (
                {},
                {"Authorization": "Basic opaque"},
                {"Authorization": "Bearer unknown-secret"},
                {"Authorization": f"Bearer nonascii-{chr(233)}"},
            )
            for headers in headers_cases:
                response = await client.get("/api/nodes", headers=headers)
                assert response.status == 401
                assert response.headers["WWW-Authenticate"] == "Bearer"
                body = await response.json()
                assert body == {
                    "error": "authentication-required",
                    "message": "a valid Bearer credential is required",
                }
                assert "unknown-secret" not in await response.text()
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("proxy_hops", [1, 2])
def test_private_proxy_preserves_caller_and_rejects_direct_bypass(
    monkeypatch: pytest.MonkeyPatch,
    proxy_hops: int,
) -> None:
    import time
    from types import SimpleNamespace

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security import forwarding
    from dinkster_security.auth import PRINCIPAL_PERMISSIONS_KEY
    from dinkster_supervisor import EngineLink, create_supervisor_app
    from dinkster_supervisor.home import Home, create_home_app
    from yarl import URL

    async def scenario() -> None:
        key = Ed25519PrivateKey.generate()
        alice = Principal(
            "alice",
            {
                "project-a": frozenset(
                    {"jobs:submit", "jobs:read", "sessions:read", "sessions:write"}
                )
            },
            verified_jwt=True,
            expires_at=time.time() + 3600,
        )
        agent = replace(alice, principal_id="agent", kind="agent")
        auth = MappingAuthenticator({"alice-key": alice, "agent-key": agent})
        engine = TestClient(
            TestServer(
                create_app(
                    make_engine,
                    SCHEMAS,
                    authenticator=auth,
                    forwarded_by=key.public_key().public_bytes_raw(),
                )
            )
        )
        add_session_routes(
            engine.app, SessionService(), principal_for=principal_for, resolve_scope=resolve_scope
        )
        release_chunk = asyncio.Event()

        async def streamed_result(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b"before\n")
            await release_chunk.wait()
            await response.write(b"after\n")
            return response

        engine.app.router.add_get("/api/jobs/streamed-result", streamed_result)
        await engine.start_server()
        link = EngineLink(state="ready", base_url=str(engine.make_url("")))
        intermediate = None
        entry_key = key
        entry_link = link
        if proxy_hops == 2:
            entry_key = Ed25519PrivateKey.generate()
            intermediate = TestClient(
                TestServer(
                    create_supervisor_app(
                        link,
                        authenticator=auth,
                        forwarded_by=entry_key.public_key().public_bytes_raw(),
                        forward_to=key,
                    )
                )
            )
            await intermediate.start_server()
            entry_link = EngineLink(state="ready", base_url=str(intermediate.make_url("")))
            home = Home(installations=lambda: frozenset())
            home.link = entry_link
            entry = create_home_app(home, frontend=None, authenticator=auth, forward_to=entry_key)
        else:
            entry = create_supervisor_app(
                entry_link,
                authenticator=auth,
                forward_to=entry_key,
            )
        public = TestClient(TestServer(entry), headers={"Authorization": "Bearer alice-key"})
        await public.start_server()
        try:
            response = await public.get("/api/health", headers={"Authorization": ""})
            assert response.status == 200, await response.text()
            assert (await engine.get("/api/health")).status == 403
            forged = forwarding.sign_caller(
                Ed25519PrivateKey.generate(),
                Principal("attacker", {"project-b": frozenset({"jobs:submit"})}, local=True),
                method="POST",
                target="/api/jobs",
                local_to_machine=True,
            )
            body = submit_body(echo_graph(), ["s"], scope="project-a")
            for headers in (
                {},
                {"Authorization": "Bearer alice-key"},
                {forwarding.CALLER_HEADER: forged},
            ):
                for private in (engine, intermediate):
                    if private is not None:
                        response = await private.post("/api/jobs", json=body, headers=headers)
                        assert response.status == 403
                        assert await response.json() == {"error": "invalid-forwarded-caller"}

            hostile = await public.post(
                "/api/jobs", json=body, headers={"Origin": "https://untrusted.example"}
            )
            assert hostile.status == 403
            assert await hostile.json() == {"error": "origin-not-allowed"}
            response = await public.post(
                "/api/jobs",
                json=body,
                headers={
                    forwarding.CALLER_HEADER: forged,
                    "Origin": str(public.make_url("").origin()),
                },
            )
            assert response.status == 202, await response.text()
            result = await response.json()
            assert result["scope"] == "project-a"
            assert result["submittedBy"] == {"principalId": "alice", "kind": "human"}
            response = await public.get(URL("/api/jobs?scope=project%2Da", encoded=True))
            assert response.status == 200, await response.text()
            response = await public.post(
                "/api/jobs", json=submit_body(echo_graph(), ["s"], scope="project-b", jobId="no")
            )
            assert response.status == 403

            created = await public.post(
                "/api/sessions",
                json={"scope": "project-a", "documentId": "document", "snapshot": {}},
            )
            assert created.status == 201, await created.text()
            session_id = (await created.json())["sessionId"]
            minted = await public.post(
                "/api/auth/delegations",
                json={"scope": "project-a", "sessionId": session_id, "displayName": "Editor"},
            )
            assert minted.status == 201, await minted.text()
            delegation = await minted.json()
            delegated_headers = {"Authorization": "Bearer " + delegation["token"]}
            path = f"/api/sessions/{session_id}"
            snapshot = await public.get(path + "/snapshot", headers=delegated_headers)
            assert snapshot.status == 200, await snapshot.text()
            assert (
                await public.get("/api/sessions/other/snapshot", headers=delegated_headers)
            ).status == 403
            session_ticket = await public.post("/api/auth/ws-ticket", headers=delegated_headers)
            assert session_ticket.status == 200
            async with public.ws_connect(
                path + "/events?ticket=" + (await session_ticket.json())["ticket"],
                headers={"Authorization": ""},
            ) as session_ws:
                assert not session_ws.closed
            assert (await public.delete("/api/auth/delegations/" + delegation["id"])).status == 200
            assert (await public.get(path + "/snapshot", headers=delegated_headers)).status == 403

            link.state = "starting"
            ticket_response = await public.post("/api/auth/ws-ticket")
            assert ticket_response.status == 200, await ticket_response.text()
            ticket = (await ticket_response.json())["ticket"]
            link.state = "ready"
            assert (
                await public.get(f"/api/nodes?ticket={ticket}", headers={"Authorization": ""})
            ).status == 401
            with pytest.raises(aiohttp.WSServerHandshakeError) as wrong_path:
                await public.ws_connect(
                    f"/api/sessions/a/extra/events?ticket={ticket}",
                    headers={"Authorization": ""},
                )
            assert wrong_path.value.status == 401
            async with public.ws_connect(
                f"/api/events?ticket={ticket}",
                headers={"Authorization": ""},
                origin=str(public.make_url("").origin()),
            ) as ws:
                assert not ws.closed
            with pytest.raises(aiohttp.WSServerHandshakeError) as reused:
                await public.ws_connect(
                    f"/api/events?ticket={ticket}", headers={"Authorization": ""}
                )
            assert reused.value.status == 401

            async with (
                public.ws_connect(
                    "/api/events", headers={"Authorization": "Bearer agent-key"}
                ) as ws,
                public.ws_connect(
                    "/api/events?clientId=idle", headers={"Authorization": "Bearer agent-key"}
                ) as idle,
            ):
                # Expiry limits admission, not the life of an already accepted
                # connection. The entry still owns revocation of that connection.
                with monkeypatch.context() as clock:
                    clock.setattr(
                        forwarding, "time", SimpleNamespace(time=lambda: time.time() + 31)
                    )
                    clock.setattr(
                        "dinkster_security.auth.time",
                        SimpleNamespace(time=lambda: time.time() + 31, monotonic=time.monotonic),
                    )
                    engine.app[STATE_KEY].hub.publish(
                        {"type": "after-admission-expiry", "jobRef": result["jobRef"]},
                        client_id=None,
                        droppable=False,
                    )
                    async with asyncio.timeout(5):
                        while (await ws.receive_json())["type"] != "after-admission-expiry":
                            pass
                entry[PRINCIPAL_PERMISSIONS_KEY].update("agent", {"read": False})
                engine.app[STATE_KEY].hub.publish(
                    {"type": "after-revocation", "jobRef": result["jobRef"]},
                    client_id="c1",
                    droppable=False,
                )
                async with asyncio.timeout(5):
                    while (message := await ws.receive()).type == aiohttp.WSMsgType.TEXT:
                        assert json.loads(message.data)["type"] != "after-revocation"
                assert ws.closed
                async with asyncio.timeout(5):
                    while (await idle.receive()).type == aiohttp.WSMsgType.TEXT:
                        pass
                assert idle.closed
            with pytest.raises(aiohttp.WSServerHandshakeError) as revoked:
                await public.ws_connect(
                    "/api/events", headers={"Authorization": "Bearer agent-key"}
                )
            assert revoked.value.status == 403

            entry[PRINCIPAL_PERMISSIONS_KEY].update("agent", {"read": True})
            async with public.get(
                "/api/jobs/streamed-result", headers={"Authorization": "Bearer agent-key"}
            ) as stream:
                assert stream.status == 200
                assert await stream.content.readexactly(7) == b"before\n"
                entry[PRINCIPAL_PERMISSIONS_KEY].update("agent", {"read": False})
                release_chunk.set()
                after = bytearray()
                async with asyncio.timeout(5):
                    try:
                        async for chunk in stream.content.iter_any():
                            after.extend(chunk)
                    except aiohttp.ClientError:
                        pass
                assert not after

            signed = forwarding.sign_caller(
                key, alice, method="GET", target="/api/jobs", local_to_machine=False
            )
            headers = {forwarding.CALLER_HEADER: signed}
            response = await engine.get("/api/jobs", headers=headers)
            assert response.status == 200
            assert [(job["jobId"], job["scope"]) for job in (await response.json())["jobs"]] == [
                ("j1", "project-a")
            ]
            assert (await engine.get("/api/jobs?scope=project-b", headers=headers)).status == 403
            assert (await engine.post("/api/jobs", json=body, headers=headers)).status == 403
            with monkeypatch.context() as clock:
                clock.setattr(forwarding, "time", SimpleNamespace(time=lambda: time.time() + 31))
                assert (await engine.get("/api/jobs", headers=headers)).status == 403
        finally:
            release_chunk.set()
            await public.close()
            if intermediate is not None:
                await intermediate.close()
            await engine.close()

    run_scenario(scenario())


def test_ingress_keeps_project_authority_for_submissions_lists_history_and_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from contextlib import AsyncExitStack
    from types import SimpleNamespace

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security import forwarding
    from dinkster_security.auth import PRINCIPAL_PERMISSIONS_KEY
    from dinkster_server.history import HistoryStore
    from dinkster_supervisor import EngineLink, IngressMember, LeaseStore, create_ingress_app
    from yarl import URL

    async def scenario() -> None:
        key = Ed25519PrivateKey.generate()
        grants = frozenset({"jobs:submit", "jobs:read", "history:read"})
        alice = Principal("alice", {"project-a": grants}, kind="agent")
        bob = Principal("bob", {"project-b": grants})
        engines: dict[str, TestClient] = {}
        refs: dict[tuple[str, str], str] = {}
        async with AsyncExitStack() as stack:
            for name in ("alpha", "beta"):
                app = create_app(
                    make_engine,
                    SCHEMAS,
                    forwarded_by=key.public_key().public_bytes_raw(),
                    history=HistoryStore(tmp_path / f"{name}.sqlite"),
                )
                engine = await stack.enter_async_context(TestClient(TestServer(app)))
                engines[name] = engine
                for principal, scope in ((alice, "project-a"), (bob, "project-b")):
                    job_id = f"{principal.principal_id}-{name}"
                    response = await engine.post(
                        "/api/jobs",
                        json=submit_body(echo_graph(), ["s"], scope=scope, jobId=job_id),
                        headers={
                            forwarding.CALLER_HEADER: forwarding.sign_caller(
                                key,
                                principal,
                                method="POST",
                                target="/api/jobs",
                                local_to_machine=False,
                            )
                        },
                    )
                    assert response.status == 202, await response.text()
                    refs[name, principal.principal_id] = (await response.json())["jobRef"]
                    path = f"/api/jobs/c1/{job_id}"
                    async with asyncio.timeout(5):
                        while True:
                            response = await engine.get(
                                path,
                                headers={
                                    forwarding.CALLER_HEADER: forwarding.sign_caller(
                                        key,
                                        principal,
                                        method="GET",
                                        target=path,
                                        local_to_machine=False,
                                    )
                                },
                            )
                            assert response.status == 200
                            if (await response.json())["state"] == "completed":
                                break
                            await asyncio.sleep(0)
            store = LeaseStore(tmp_path / "routing.sqlite")
            await store.initialize()
            entry = create_ingress_app(
                {
                    name: IngressMember(
                        name, EngineLink(state="ready", base_url=str(engine.make_url("")))
                    )
                    for name, engine in engines.items()
                },
                "alpha",
                store,
                authenticator=MappingAuthenticator({"alice-key": alice}),
                forward_to=key,
            )
            public = await stack.enter_async_context(
                TestClient(TestServer(entry), headers={"Authorization": "Bearer alice-key"})
            )
            assert (
                await public.post(
                    "/api/jobs", json={}, headers={"Origin": "https://untrusted.example"}
                )
            ).status == 403
            response = await public.post(
                "/api/jobs",
                json=submit_body(echo_graph(), ["s"], scope="project-a", jobId="new"),
                headers={"Origin": str(public.make_url("").origin())},
            )
            assert response.status == 202, await response.text()
            assert (await response.json())["submittedBy"] == {
                "principalId": "alice",
                "kind": "agent",
            }
            assert (await poll_job(public, "new"))["state"] == "completed"
            response = await public.get(URL("/api/jobs?scope=project%2Da", encoded=True))
            assert response.status == 200, await response.text()
            assert {row["jobId"] for row in (await response.json())["jobs"]} == {
                "alice-alpha",
                "alice-beta",
                "new",
            }
            response = await public.get("/api/history?scope=project-a&limit=1")
            assert response.status == 200, await response.text()
            page = await response.json()
            records = page["records"]
            while "cursor" in page:
                response = await public.get(
                    "/api/history",
                    params={"scope": "project-a", "limit": "1", "cursor": page["cursor"]},
                )
                assert response.status == 200, await response.text()
                page = await response.json()
                records.extend(page["records"])
            assert {row["jobId"] for row in records} == {"alice-alpha", "alice-beta", "new"}
            assert len(records) == 3
            hidden = await public.get("/api/history?scope=project-b")
            assert hidden.status == 200
            assert await hidden.json() == {"records": []}

            ticket = await (await public.post("/api/auth/ws-ticket")).json()
            async with public.ws_connect(
                "/api/events?ticket=" + ticket["ticket"],
                headers={"Authorization": ""},
                compress=15,
            ) as ws:
                for reconnect in (False, True):
                    if reconnect:
                        monkeypatch.setattr(
                            forwarding, "time", SimpleNamespace(time=lambda: time.time() + 31)
                        )
                        for engine in engines.values():
                            engine.app[STATE_KEY].hub.close()
                    seen: set[str] = set()
                    async with asyncio.timeout(5):
                        while len(seen) < 2:
                            for name, engine in engines.items():
                                for who in ("bob", "alice"):
                                    engine.app[STATE_KEY].hub.publish(
                                        {
                                            "type": "probe",
                                            "jobRef": refs[name, who],
                                            "owner": who,
                                            "engine": name,
                                            "reconnect": reconnect,
                                        },
                                        client_id=None,
                                        droppable=False,
                                    )
                            try:
                                event = await ws.receive_json(timeout=0.1)
                            except TimeoutError:
                                continue
                            if event["type"] == "probe":
                                assert event["owner"] == "alice"
                                if event["reconnect"] == reconnect:
                                    seen.add(event["engine"])
                entry[PRINCIPAL_PERMISSIONS_KEY].update("alice", {"read": False})
                for name, engine in engines.items():
                    engine.app[STATE_KEY].hub.publish(
                        {"type": "after-revocation", "jobRef": refs[name, "alice"]},
                        client_id=None,
                        droppable=False,
                    )
                async with asyncio.timeout(5):
                    while (message := await ws.receive()).type == aiohttp.WSMsgType.TEXT:
                        assert json.loads(message.data)["type"] != "after-revocation"
                assert ws.closed
            assert (await public.get("/api/jobs")).status == 403

    run_scenario(scenario())


def test_machine_facts_require_details_without_restricting_catalog_use(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        app = create_app(make_engine, SCHEMAS, forwarded_by=signer.public_key().public_bytes_raw())
        add_project_routes(app, tmp_path / "library", engine_version="0.0.15")
        async with TestClient(TestServer(app)) as client:
            for details in (False, True):
                principal = Principal(
                    "person",
                    {"local": frozenset({"assets:read", "memory:read"})},
                    machine_permissions=frozenset({"see-machine-details"})
                    if details
                    else frozenset(),
                )
                for path in (
                    "/api/workers",
                    "/api/diagnostics",
                    "/api/environment",
                    "/memory/status",
                    "/api/nodes",
                ):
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
                    assert response.status == (200 if details or path == "/api/nodes" else 403), (
                        await response.text()
                    )
                    if details:
                        body = await response.json()
                        if path == "/api/workers":
                            assert body["workers"][0]["name"] == "local"
                            assert "test.echo" in body["workers"][0]["routedNodeTypes"]
                        elif path == "/api/environment":
                            assert body == {"environment": None}

    run_scenario(scenario())


def test_missing_capability_is_403_for_every_route_family() -> None:
    routes = (
        ("POST", "/api/jobs", "jobs:submit"),
        ("GET", "/api/jobs", "jobs:read"),
        ("DELETE", "/api/jobs/client/job", "jobs:cancel"),
        ("GET", "/api/history", "history:read"),
        ("GET", "/api/assets/digest", "assets:read"),
        ("POST", "/api/assets", "assets:write"),
        ("GET", "/api/settings", "settings:read"),
        ("PUT", "/api/settings/jobs", "settings:write"),
        ("PUT", "/api/packs/missing/settings", "settings:write"),
        ("GET", "/api/sessions", "sessions:read"),
        ("POST", "/api/sessions", "sessions:write"),
        ("GET", "/api/queue", "queue:control"),
        ("GET", "/api/queue/idle", "queue:control"),
        ("GET", "/memory/status", "memory:read"),
        ("GET", "/cache/entry/key", "cache:read"),
    )

    async def scenario() -> None:
        authenticator = StubAuthenticator(Principal("reader", {"scope": frozenset()}))
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for method, path, capability in routes:
                response = await client.request(
                    method, path, headers={"Authorization": "Bearer accepted"}
                )
                assert response.status == 403, (method, path, await response.text())
                assert await response.json() == {
                    "error": "capability-required",
                    "capability": capability,
                    "message": f"this route requires {capability}",
                }
        finally:
            await client.close()

    run_scenario(scenario())


def test_generation_routes_require_their_declared_capabilities() -> None:
    async def scenario() -> None:
        authenticator = StubAuthenticator(Principal("reader", {"scope": frozenset()}))
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator)

        async def ok(_: web.Request) -> web.Response:
            return web.Response(status=204)

        app.router.add_get("/api/generation/models", ok)
        app.router.add_get("/v1/models", ok)
        protected = (
            ("POST", "/api/generation", "jobs:submit"),
            ("POST", "/api/generation/models/load", "jobs:submit"),
            ("POST", "/api/generation/models/unload", "jobs:submit"),
            ("DELETE", "/api/generation/sessions/session", "sessions:write"),
            ("POST", "/v1/completions", "jobs:submit"),
            ("POST", "/v1/chat/completions", "jobs:submit"),
            ("POST", "/v1/responses", "jobs:submit"),
        )
        for method, path, _ in protected:
            app.router.add_route(method, path, ok)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer accepted"}
            assert (await client.get("/api/generation/models", headers=headers)).status == 204
            assert (await client.get("/v1/models", headers=headers)).status == 204
            assert (await client.get("/v1/models")).status == 401
            for method, path, capability in protected:
                response = await client.request(method, path, headers=headers)
                assert response.status == 403
                assert (await response.json())["capability"] == capability
        finally:
            await client.close()

    run_scenario(scenario())


def test_late_mounted_session_routes_use_read_and_write_capabilities() -> None:
    async def scenario() -> None:
        authenticator = StubAuthenticator(
            Principal("reader", {"scope": frozenset({"sessions:read"})})
        )
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator)
        add_session_routes(
            app,
            SessionService(),
            principal_for=principal_for,
            resolve_scope=resolve_scope,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer accepted"}
            assert (await client.get("/api/sessions?scope=local", headers=headers)).status == 200
            assert (await client.head("/api/sessions?scope=local", headers=headers)).status == 200
            response = await client.post("/api/sessions", json={}, headers=headers)
            assert response.status == 403
            assert (await response.json())["capability"] == "sessions:write"
        finally:
            await client.close()

    run_scenario(scenario())


def test_websocket_authentication_is_rejected_before_upgrade() -> None:
    async def scenario() -> None:
        authenticator = StubAuthenticator(Principal("reader", {"scope": frozenset({"jobs:read"})}))
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            with pytest.raises(aiohttp.WSServerHandshakeError) as missing:
                await client.ws_connect("/api/events")
            assert missing.value.status == 401
            ws = await client.ws_connect(
                "/api/events", headers={"Authorization": "Bearer accepted"}
            )
            assert not ws.closed
            await ws.close()
        finally:
            await client.close()

    run_scenario(scenario())


def test_ws_ticket_is_single_use_expiring_and_never_authenticates_plain_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        principal = Principal("alice", {"a": frozenset({"jobs:read"})})
        authenticator = MappingAuthenticator({"alice-token": principal})
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer alice-token"}
            minted = await client.post("/api/auth/ws-ticket", headers=headers)
            assert minted.status == 200
            payload = await minted.json()
            assert payload["expiresInSeconds"] == 30
            ticket = payload["ticket"]

            # Tickets are ignored by plain routes and are not consumed there.
            assert (await client.get(f"/api/nodes?ticket={ticket}")).status == 401
            ws = await client.ws_connect(f"/api/events?ticket={ticket}")
            await ws.close()
            with pytest.raises(aiohttp.WSServerHandshakeError) as reused:
                await client.ws_connect(f"/api/events?ticket={ticket}")
            assert reused.value.status == 401
            with pytest.raises(aiohttp.WSServerHandshakeError) as unknown:
                await client.ws_connect("/api/events?ticket=unknown")
            assert unknown.value.status == 401

            near_miss_ticket = await (
                await client.post("/api/auth/ws-ticket", headers=headers)
            ).json()
            with pytest.raises(aiohttp.WSServerHandshakeError) as near_miss:
                await client.ws_connect(
                    f"/api/sessions/a/extra/events?ticket={near_miss_ticket['ticket']}"
                )
            assert near_miss.value.status == 401
            ws = await client.ws_connect(f"/api/events?ticket={near_miss_ticket['ticket']}")
            await ws.close()

            monkeypatch.setattr("dinkster_security.auth.time.monotonic", lambda: 100.0)
            expiring = await (await client.post("/api/auth/ws-ticket", headers=headers)).json()
            monkeypatch.setattr("dinkster_security.auth.time.monotonic", lambda: 131.0)
            with pytest.raises(aiohttp.WSServerHandshakeError) as expired:
                await client.ws_connect(f"/api/events?ticket={expiring['ticket']}")
            assert expired.value.status == 401
        finally:
            await client.close()

    run_scenario(scenario())


def test_submit_scope_resolution_stamps_jobs_and_lists_readable_scope_union() -> None:
    async def scenario() -> None:
        submitter = Principal(
            "alice",
            {
                "a": frozenset({"jobs:submit", "jobs:read"}),
                "b": frozenset({"jobs:submit"}),
                "c": frozenset({"jobs:read"}),
            },
            kind="agent",
        )
        unique = Principal("unique", {"a": frozenset({"jobs:submit", "jobs:read"})})
        app = create_app(
            make_engine,
            SCHEMAS,
            authenticator=MappingAuthenticator({"token": submitter, "unique": unique}),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer token"}
            ambiguous = await client.post(
                "/api/jobs", json=submit_body(echo_graph(), ["s"]), headers=headers
            )
            assert ambiguous.status == 400
            assert (await ambiguous.json())["error"] == "scope-required"

            denied = await client.post(
                "/api/jobs",
                json=submit_body(echo_graph(), ["s"], scope="c"),
                headers=headers,
            )
            assert denied.status == 403
            assert await denied.json() == {
                "error": "capability-required",
                "capability": "jobs:submit",
                "scope": "c",
                "message": "scope c requires jobs:submit",
            }

            accepted = await client.post(
                "/api/jobs",
                json=submit_body(echo_graph(), ["s"], scope="a"),
                headers=headers,
            )
            wire = await accepted.json()
            assert accepted.status == 202
            assert wire["scope"] == "a"
            assert wire["submittedBy"] == {"principalId": "alice", "kind": "agent"}
            state = app[STATE_KEY]
            job = state.queue.get("c1", "j1")
            assert job is not None
            assert (job.scope, job.principal_id, job.principal_kind) == ("a", "alice", "agent")
            unique_response = await client.post(
                "/api/jobs",
                json=submit_body(echo_graph("unique"), ["s"], clientId="unique", jobId="j2"),
                headers={"Authorization": "Bearer unique"},
            )
            assert unique_response.status == 202
            assert (await unique_response.json())["scope"] == "a"
            state.queue.submit("c2", "hidden", echo_graph("hidden"), ["s"], scope="b")
            state.queue.submit("c3", "visible", echo_graph("visible"), ["s"], scope="c")
            listed = await (await client.get("/api/jobs", headers=headers)).json()
            assert {(job["clientId"], job["scope"]) for job in listed["jobs"]} == {
                ("c1", "a"),
                ("c3", "c"),
                ("unique", "a"),
            }
        finally:
            await client.close()

    run_scenario(scenario())


def test_cross_scope_job_resources_are_all_hidden_as_existing_404_shapes() -> None:
    async def scenario() -> None:
        principal = Principal("alice", {"a": frozenset({"jobs:read", "jobs:cancel"})})
        app = create_app(
            make_engine,
            SCHEMAS,
            authenticator=MappingAuthenticator({"token": principal}),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            hidden = app[STATE_KEY].queue.submit(
                "other", "job", echo_graph(), ["s"], scope="b", principal_id="bob"
            )
            headers = {"Authorization": "Bearer token"}
            assert (await client.get("/api/jobs/other/job", headers=headers)).status == 404
            assert (
                await client.get(f"/api/jobs/by-ref/{hidden.run_id}", headers=headers)
            ).status == 404
            assert (
                await client.get(f"/api/jobs/by-ref/{hidden.run_id}/events", headers=headers)
            ).status == 404
            value = await client.get(
                "/api/values?clientId=other&jobId=job&nodeId=s&outputId=out",
                headers=headers,
            )
            assert value.status == 404
            assert (await value.json())["reason"] == "unknown-job"
            assert (await client.delete("/api/jobs/other/job", headers=headers)).status == 404
            assert (
                await client.delete(f"/api/jobs/by-ref/{hidden.run_id}", headers=headers)
            ).status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_websocket_events_filter_job_scopes_but_broadcast_non_job_frames() -> None:
    async def receive_probes(
        websocket: aiohttp.ClientWebSocketResponse, own: str, hidden: str
    ) -> list[str]:
        received: list[str] = []
        while len(received) < 2:
            event_type = (await websocket.receive_json())["type"]
            assert event_type != hidden
            if event_type in {own, "global-probe"}:
                received.append(event_type)
        return received

    async def scenario() -> None:
        alice = Principal("alice", {"a": frozenset({"jobs:read"})})
        bob = Principal("bob", {"b": frozenset({"jobs:read"})})
        app = create_app(
            make_engine,
            SCHEMAS,
            authenticator=MappingAuthenticator({"alice": alice, "bob": bob}),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            job_a = app[STATE_KEY].queue.submit("ca", "ja", echo_graph("a"), ["s"], scope="a")
            job_b = app[STATE_KEY].queue.submit("cb", "jb", echo_graph("b"), ["s"], scope="b")
            ws_a = await client.ws_connect("/api/events", headers={"Authorization": "Bearer alice"})
            ws_b = await client.ws_connect("/api/events", headers={"Authorization": "Bearer bob"})
            app[STATE_KEY].hub.publish(
                {"type": "probe-a", "jobRef": job_a.run_id},
                client_id="ca",
                droppable=False,
            )
            app[STATE_KEY].hub.publish(
                {"type": "probe-b", "jobRef": job_b.run_id},
                client_id="cb",
                droppable=False,
            )
            app[STATE_KEY].hub.publish({"type": "global-probe"}, client_id=None, droppable=False)
            async with asyncio.timeout(2):
                assert await receive_probes(ws_a, "probe-a", "probe-b") == [
                    "probe-a",
                    "global-probe",
                ]
                assert await receive_probes(ws_b, "probe-b", "probe-a") == [
                    "probe-b",
                    "global-probe",
                ]
            await ws_a.close()
            await ws_b.close()
        finally:
            await client.close()

    run_scenario(scenario())


def test_browser_boundary_accepts_loopback_and_rejects_foreign_host() -> None:
    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS, allow_hosts=["ui.example", "::1"])
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            accepted = await client.get("/api/health", headers={"Host": "127.0.0.2:3639"})
            assert accepted.status == 200
            configured = await client.get("/api/health", headers={"Host": "ui.example:3639"})
            assert configured.status == 200

            rejected = await client.get("/api/health", headers={"Host": "attacker.example"})
            assert rejected.status == 421
            assert await rejected.json() == {
                "error": "host-not-allowed",
                "message": "the request Host is not allowed by this server",
            }
        finally:
            await client.close()

    run_scenario(scenario())


def test_browser_boundary_rejects_foreign_origin_on_state_change() -> None:
    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS, allow_origins=["https://ui.example"])
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            rejected = await client.post(
                "/api/jobs",
                json={},
                headers={"Origin": "https://attacker.example"},
            )
            assert rejected.status == 403
            assert await rejected.json() == {
                "error": "origin-not-allowed",
                "message": "the request Origin is not allowed for this operation",
            }

            allowed = await client.post(
                "/api/jobs",
                json={},
                headers={"Origin": "https://ui.example"},
            )
            assert allowed.status == 400
        finally:
            await client.close()

    run_scenario(scenario())


def test_browser_boundary_rejects_websocket_upgrade_with_foreign_host() -> None:
    async def scenario() -> None:
        client = await make_client()
        try:
            with pytest.raises(aiohttp.WSServerHandshakeError) as rejected:
                await client.ws_connect("/api/events", headers={"Host": "attacker.example"})
            assert rejected.value.status == 421
        finally:
            await client.close()

    run_scenario(scenario())


def test_cors_exact_origin() -> None:
    """A configured exact origin is echoed with Vary: Origin and ETag
    exposed; reads from other origins get no CORS response headers."""

    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS, allow_origins=["https://ui.example"])
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            resp = await client.get("/api/health", headers={"Origin": "https://ui.example"})
            assert resp.headers["Access-Control-Allow-Origin"] == "https://ui.example"
            assert resp.headers["Access-Control-Expose-Headers"] == (
                "ETag, X-Dinkster-Type-Id, X-Dinkster-Fingerprint, X-Dinkster-Rendition, "
                "X-Dinkster-Frame-Index, X-Dinkster-Frame-Time"
            )
            assert "Origin" in resp.headers.getall("Vary", [])

            resp = await client.get("/api/health", headers={"Origin": "https://other.example"})
            assert resp.status == 200
            assert "Access-Control-Allow-Origin" not in resp.headers

            # No Origin header -> no CORS headers (same-origin/cli traffic).
            resp = await client.get("/api/health")
            assert "Access-Control-Allow-Origin" not in resp.headers

            # Preflight: answered locally, 204, permissions echoed.
            resp = await client.options(
                "/api/jobs",
                headers={
                    "Origin": "https://ui.example",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert resp.status == 204
            assert resp.headers["Access-Control-Allow-Origin"] == "https://ui.example"
            assert resp.headers["Access-Control-Allow-Methods"] == "POST"
            assert resp.headers["Access-Control-Allow-Headers"] == "content-type"

            # Preflight from an unconfigured origin is not granted.
            resp = await client.options(
                "/api/jobs",
                headers={
                    "Origin": "https://other.example",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert "Access-Control-Allow-Origin" not in resp.headers
        finally:
            await client.close()

    run_scenario(scenario())


def submit_body(graph: Graph, targets: list[str], **overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "clientId": "c1",
        "jobId": "j1",
        "graph": graph_to_wire(graph),
        "targets": targets,
    }
    body.update(overrides)
    return body


@pytest.mark.parametrize("cold", [False, True])
def test_node_catalog_reports_run_validation_type_acceptance(cold: bool) -> None:
    from dinkster.lazy_worker import CatalogTypeRegistry

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        atoms = ("compat.value", "native.value", "other.value", "incoming.value")
        registry.claim_types("native-pack~plain", ("native",))
        pairs = {"compat.value": "native.value", "native.value": "compat.value"}
        if cold:
            authority = CatalogTypeRegistry(
                registry,
                (
                    CatalogTypes.from_wire(
                        {
                            "typeIds": list(atoms),
                            "equivalences": pairs,
                            "assetDecoders": ["native.value", "list<native.value>"],
                            "batchMerges": ["native.value"],
                        }
                    ),
                    CatalogTypes.from_wire(
                        {
                            "typeIds": ["incoming.value", "native.value"],
                            "equivalences": {
                                "incoming.value": "native.value",
                                "native.value": "incoming.value",
                            },
                            "assetDecoders": [],
                            "batchMerges": [],
                        }
                    ),
                ),
            )
        else:
            for type_id in atoms:
                registry.register(type_id)
            registry.register_type_equivalence(
                "compat.value", "native.value", provider_id="test.value@1"
            )
            for target in ("native.value", "list<native.value>"):
                registry.register_asset_decoder(
                    target, provider_id="test.decode@1", decode=lambda ref: ref
                )
            registry.register_batch_merge("native.value", provider_id="test.merge@1", merge=list)
            authority = registry

        runtime = replace(make_engine().pin_execution(), known_types=authority)

        def factory(on_event: EventListener) -> Engine:
            return Engine(
                schemas=SCHEMAS,
                registry=registry,
                worker=runtime.worker,
                cache=MemoryLRUCache(),
                pin_execution=lambda: runtime,
                on_event=on_event,
            )

        async with TestClient(TestServer(create_app(factory, SCHEMAS))) as client:
            response = await client.get("/api/nodes")
            assert response.status == 200
            catalog = await response.json()
            assert catalog["typeOwners"]["native.value"] == "native-pack"
            assert catalog["typeOwners"]["other.value"] is None
            facts = catalog["dinkster"]["typeAcceptance"]
            assert facts["atoms"]["native.value"] == (
                ["compat.value", "incoming.value", "native.value"]
                if cold
                else ["compat.value", "native.value"]
            )
            assert facts["atoms"]["compat.value"] == ["compat.value", "native.value"]
            assert facts["atoms"]["other.value"] == ["other.value"]
            assert facts["atoms"]["incoming.value"] == ["incoming.value"]
            assert facts["assetDecoders"] == ["list<native.value>", "native.value"]
            assert facts["batchMerges"] == ["native.value"]
            graph = Graph(
                {
                    "source": GraphNode("source", {}),
                    "sink": GraphNode("sink", {"value": Link("source", "value")}),
                }
            )
            for source, expected, accepted in (
                (TypeExpr.concrete("native.value"), TypeExpr.concrete("native.value"), True),
                (TypeExpr.concrete("compat.value"), TypeExpr.concrete("native.value"), True),
                (TypeExpr.concrete("incoming.value"), TypeExpr.concrete("native.value"), cold),
                (TypeExpr.concrete("native.value"), TypeExpr.concrete("incoming.value"), False),
                (TypeExpr.concrete("other.value"), TypeExpr.concrete("native.value"), False),
                (
                    TypeExpr.list_of(TypeExpr.concrete("compat.value")),
                    TypeExpr.list_of(TypeExpr.concrete("native.value")),
                    False,
                ),
                (
                    TypeExpr.asset_of(TypeExpr.concrete("native.value")),
                    TypeExpr.concrete("native.value"),
                    True,
                ),
                (
                    TypeExpr.list_of(TypeExpr.asset_of(TypeExpr.concrete("native.value"))),
                    TypeExpr.concrete("native.value"),
                    True,
                ),
                (
                    TypeExpr.asset_of(TypeExpr.concrete("other.value")),
                    TypeExpr.concrete("other.value"),
                    False,
                ),
            ):
                schemas = {
                    "source": NodeSchema("source", body=(Output("value", source),)),
                    "sink": NodeSchema("sink", body=(Input("value", expected),)),
                }
                problems = validate(graph, schemas, ["sink"], known_types=authority)
                assert (not problems) is accepted, (source, problems)

            runtime = replace(runtime, known_types=frozenset(authority.type_ids()))
            response = await client.get("/api/nodes")
            assert "typeAcceptance" not in (await response.json())["dinkster"]

    run_scenario(scenario())


def test_host_node_unavailability_is_visible_and_refused_before_queueing() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        reason = "Pack 'example' requires a writable mount that was not granted."
        reasons = {"test.shout": reason}
        runtime = replace(make_engine().pin_execution(), node_unavailability=reasons)
        reasons.clear()

        def factory(on_event: EventListener) -> Engine:
            return Engine(
                schemas=SCHEMAS,
                registry=registry,
                worker=runtime.worker,
                cache=MemoryLRUCache(),
                pin_execution=lambda: runtime,
                on_event=on_event,
            )

        app = create_app(factory, SCHEMAS)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/api/nodes")
            catalog = await response.json()
            assert catalog["nodes"]["test.shout"]["unavailableReason"] == reason
            assert "unavailableReason" not in catalog["nodes"]["test.echo"]
            response = await client.post("/api/jobs", json=submit_body(echo_graph(), ["s"]))
            rejected = await response.json()
            assert response.status == 400, rejected
            assert rejected["error"] == "node-unavailable"
            assert rejected["message"] == reason
            assert rejected["problems"][0]["nodeId"] == "s"
            assert app[STATE_KEY].queue.get("c1", "j1") is None

    run_scenario(scenario())


def test_secret_node_queues_only_to_a_machine_its_account_trusts(tmp_path: Path) -> None:
    class RemoteSecret(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.remote_secret",
                body=(
                    Input("key", STRING, default="image-host", secret=True, pin=False),
                    Output("out", STRING),
                ),
            )

        @classmethod
        def execute(cls, **kwargs: object) -> Mapping[str, object]:
            return cls.outputs(out="done")

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        schemas = build_schemas([RemoteSecret])
        submit_scope = {"local": frozenset({"jobs:submit"})}
        placed = [SecretWorker("RipperPC", "tls-sha256:ripper", True)]
        peers = [
            WorkerInfo("local", "connected", (), machine_id="local"),
            WorkerInfo("RipperPC", "connected", (), machine_id="tls-sha256:ripper"),
        ]
        app = create_app(
            lambda on_event: Engine(
                schemas=schemas,
                registry=registry,
                worker=InProcessWorker(build_node_types([RemoteSecret]), registry),
                cache=MemoryLRUCache(),
                on_event=on_event,
            ),
            schemas,
            authenticator=MappingAuthenticator(
                {
                    "alice": Principal("alice", submit_scope, issuer="https://id.invalid"),
                    "bob": Principal("bob", submit_scope, issuer="https://id.invalid"),
                    # The same subject named by another issuer is another account.
                    "imposter": Principal("alice", submit_scope, issuer="https://other.invalid"),
                    "carol": Principal(
                        "carol",
                        {"local": frozenset({"jobs:submit", "secrets:use"})},
                        issuer="https://id.invalid",
                    ),
                    "admin": Principal(
                        "admin",
                        {"local": frozenset({"jobs:submit", "settings:write"})},
                        issuer="https://id.invalid",
                    ),
                    "admin2": Principal(
                        "admin2",
                        {"local": frozenset({"jobs:submit", "settings:write"})},
                        issuer="https://id.invalid",
                    ),
                }
            ),
            workers=lambda: tuple(peers),
            machine_trust_path=tmp_path / "machine-trust.sqlite3",
            secret_workers=lambda node_type, preferred_worker: placed,
        )
        app[STATE_KEY].queue.pause()
        graph = Graph(nodes={"host": GraphNode("test.remote_secret")})
        async with TestClient(TestServer(app)) as client:
            sequence = 0

            async def submit(who: str) -> aiohttp.ClientResponse:
                nonlocal sequence
                sequence += 1
                return await client.post(
                    "/api/jobs",
                    json=submit_body(graph, ["host"], jobId=str(sequence)),
                    headers={"Authorization": "Bearer " + who},
                )

            async def trust(trusted: bool, who: str = "alice") -> None:
                response = await client.put(
                    "/api/machines/RipperPC/trust",
                    json={"machineId": "tls-sha256:ripper", "trusted": trusted},
                    headers={"Authorization": "Bearer " + who},
                )
                assert response.status == 200

            for who in ("alice", "bob"):
                saved = await client.put(
                    "/api/secrets/image-host",
                    json={"value": f"synthetic-{who}-value"},
                    headers={"Authorization": "Bearer " + who},
                )
                assert saved.status == 200
            refusal = {
                "code": "machine-not-trusted",
                "message": 'RipperPC is not trusted to use the secret "image-host".',
                "machine": "RipperPC",
                "action": "Trust this machine",
                "nodeId": "host",
                "inputId": "key",
            }
            refused = await submit("alice")
            assert refused.status == 409
            assert await refused.json() == {"error": "secrets-not-ready", "problems": [refusal]}
            assert app[STATE_KEY].queue.get("c1", str(sequence)) is None
            await trust(True)
            accepted = await submit("alice")
            assert accepted.status == 202, await accepted.text()
            # Trust belongs to the account that marked the machine, never to another one.
            assert (await submit("bob")).status == 409
            await trust(False)
            assert (await submit("alice")).status == 409
            # A peer without authenticated identity cannot be marked, so no action is offered.
            placed[:] = [SecretWorker("RipperPC", None, False)]
            unverified = await submit("alice")
            assert (await unverified.json())["problems"] == [
                {key: value for key, value in refusal.items() if key != "action"}
            ]
            placed[:] = [SecretWorker("local", "local", True)]
            assert (await submit("alice")).status == 202

            # An account proof the issuer answers active right now trusts the
            # machine for that account only, with no mark and no control.
            answer: list[MachineIdentity | None] = [
                MachineIdentity(
                    "tls-sha256:ripper",
                    "https://id.invalid",
                    "alice",
                    "account",
                    "synthetic-assertion",
                )
            ]

            async def approve() -> MachineIdentity | None:
                return answer[0]

            placed[:] = [SecretWorker("RipperPC", "tls-sha256:ripper", True, approve)]
            peers[1] = replace(peers[1], approve=approve)
            assert (await submit("alice")).status == 202
            assert (await submit("bob")).status == 409
            assert (await submit("imposter")).status == 409
            listed = await client.get("/api/machines", headers={"Authorization": "Bearer alice"})
            row = (await listed.json())["machines"][1]
            assert (row["trusted"], row["trustSource"], row["canChangeTrust"]) == (
                True,
                "account",
                False,
            )
            # Revoked at the issuer: the next admission refuses.
            answer[0] = None
            assert (await submit("alice")).status == 409
            # A proof made over another TLS identity approves nothing here.
            answer[0] = MachineIdentity(
                "tls-sha256:other", "https://id.invalid", "alice", "account", "synthetic"
            )
            assert (await submit("alice")).status == 409
            answer[0] = MachineIdentity(
                "tls-sha256:ripper", "https://id.invalid", "u_service", "service", "synthetic"
            )
            assert (await submit("bob")).status == 202

            # A deployment value follows only an administrator's mark or a
            # service proof, never the trust of the account that asks for it.
            saved = await client.put(
                "/api/secrets/image-host",
                json={"scope": "deployment", "value": "synthetic-deployment-value"},
                headers={"Authorization": "Bearer admin"},
            )
            assert saved.status == 200
            answer[0] = MachineIdentity(
                "tls-sha256:ripper", "https://id.invalid", "carol", "account", "synthetic"
            )
            await trust(True, "carol")
            refused = await submit("carol")
            assert refused.status == 409
            # Carol's mark cannot help with this value, so no action is offered.
            assert "action" not in (await refused.json())["problems"][0]
            await trust(True, "admin")
            assert (await submit("carol")).status == 202
            # Another administrator sees that deployment mark and can clear it.
            listed = await client.get("/api/machines", headers={"Authorization": "Bearer admin2"})
            row = (await listed.json())["machines"][1]
            assert (row["trusted"], row["trustSource"], row["canChangeTrust"]) == (
                True,
                "marked",
                True,
            )
            await trust(False, "admin2")
            assert (await submit("carol")).status == 409

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("execution_available", "worker_capability"),
    [(False, True), (True, False), (True, None), (True, True)],
)
def test_queue_requires_the_submitters_secret_but_allows_optional_and_inactive_rows(
    execution_available: bool,
    worker_capability: bool | None,
) -> None:
    class SecretConsumer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.secret_consumer",
                body=(
                    Choice(
                        "mode",
                        options=(
                            Option(
                                "required",
                                rows=(
                                    Input(
                                        "key", STRING, default="service_key", secret=True, pin=False
                                    ),
                                ),
                            ),
                            Option(
                                "optional",
                                rows=(
                                    Input(
                                        "optional_key",
                                        STRING,
                                        default="service_key",
                                        secret=True,
                                        pin=False,
                                        required=False,
                                    ),
                                ),
                            ),
                            Option("plain"),
                        ),
                        default="required",
                    ),
                    Output("out", STRING),
                ),
            )

        @classmethod
        def execute(cls, **kwargs: object) -> Mapping[str, object]:
            return cls.outputs(out="done")

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        schemas = build_schemas([SecretConsumer])

        def engine(on_event: EventListener) -> Engine:
            return Engine(
                schemas=schemas,
                registry=registry,
                worker=InProcessWorker(build_node_types([SecretConsumer]), registry),
                cache=MemoryLRUCache(),
                on_event=on_event,
            )

        alice = Principal("alice", {"local": frozenset({"jobs:submit", "secrets:use"})})
        bob = Principal("bob", {"local": frozenset({"jobs:submit"})})
        admin = Principal("admin", {"local": frozenset({"settings:write"})})
        app = create_app(
            engine,
            schemas,
            authenticator=MappingAuthenticator({"alice": alice, "bob": bob, "admin": admin}),
            secret_execution_available=execution_available,
            secret_workers=lambda node_type, preferred_worker: [
                SecretWorker("local", "local", worker_capability)
            ],
        )
        app[STATE_KEY].queue.pause()
        graph = Graph(
            nodes={
                "consumer": GraphNode("test.secret_consumer", slot_variants={"mode": "required"})
            }
        )
        async with TestClient(TestServer(app)) as client:
            sequence = 0

            async def submit(who: str, document: Graph = graph) -> aiohttp.ClientResponse:
                nonlocal sequence
                sequence += 1
                return await client.post(
                    "/api/jobs",
                    json=submit_body(document, list(document.nodes), jobId=str(sequence)),
                    headers={"Authorization": "Bearer " + who},
                )

            if not execution_available or worker_capability is False:
                plain = Graph(
                    nodes={
                        "consumer": GraphNode(
                            "test.secret_consumer", slot_variants={"mode": "plain"}
                        )
                    }
                )
                assert (await submit("alice", plain)).status == 202
                optional = Graph(
                    nodes={
                        "consumer": GraphNode(
                            "test.secret_consumer", slot_variants={"mode": "optional"}
                        )
                    }
                )
                assert (await submit("alice", optional)).status == 202
                saved = await client.put(
                    "/api/secrets/service_key",
                    json={"value": "synthetic-unavailable-base-key"},
                    headers={"Authorization": "Bearer alice"},
                )
                assert saved.status == 200
                for document in (graph, optional):
                    refused = await submit("alice", document)
                    assert refused.status == 409
                    payload = await refused.json()
                    assert payload["error"] == "secrets-not-ready"
                    assert payload["problems"] == [
                        {
                            "code": "secret-channel-unavailable",
                            "message": "This dependency base does not support secret execution"
                            if not execution_available
                            else "This worker does not support secret execution",
                            "nodeId": "consumer",
                            "inputId": "mode.key" if document is graph else "mode.optional_key",
                        }
                    ]
                    assert app[STATE_KEY].queue.get("c1", str(sequence)) is None
                presence = await client.get(
                    "/api/secrets/service_key", headers={"Authorization": "Bearer alice"}
                )
                assert (await presence.json())["set"] is True
                assert (await submit("alice", plain)).status == 202
                return

            missing = await submit("alice")
            assert missing.status == 409
            assert missing.headers["Cache-Control"] == "no-store"
            absent = await missing.json()
            assert absent == {
                "error": "secrets-not-ready",
                "problems": [
                    {
                        "code": "secret-not-set",
                        "message": "A required secret is not set",
                        "nodeId": "consumer",
                        "inputId": "mode.key",
                        "action": "Set secret",
                        "name": "service_key",
                    }
                ],
            }
            assert app[STATE_KEY].queue.get("c1", "1") is None
            for mode in ("optional", "plain"):
                response = await submit(
                    "alice",
                    Graph(
                        nodes={
                            "consumer": GraphNode(
                                "test.secret_consumer", slot_variants={"mode": mode}
                            )
                        }
                    ),
                )
                assert response.status == 202, await response.text()
            response = await client.put(
                "/api/secrets/service_key",
                json={"scope": "deployment", "value": "deployment-credential-not-public"},
                headers={"Authorization": "Bearer admin"},
            )
            assert response.status == 200
            denied = await submit("bob")
            assert denied.status == 409
            assert await denied.json() == absent
            accepted = await submit("alice")
            assert accepted.status == 202, await accepted.text()
            duplicate_from_bob = await client.post(
                "/api/jobs",
                json=submit_body(graph, list(graph.nodes), jobId=str(sequence)),
                headers={"Authorization": "Bearer bob"},
            )
            assert duplicate_from_bob.status == 409
            assert (await duplicate_from_bob.json())["error"] == "job-key-in-use"
            response = await client.put(
                "/api/secrets/service_key",
                json={"value": "bob-private-credential"},
                headers={"Authorization": "Bearer bob"},
            )
            assert response.status == 200
            accepted = await submit("bob")
            assert accepted.status == 202, await accepted.text()
            response = await client.delete(
                "/api/secrets/service_key", headers={"Authorization": "Bearer bob"}
            )
            assert response.status == 200
            nested = Graph(
                nodes={
                    "group": RegionNode(
                        kind="map",
                        body=graph,
                        ports={"index": TypeExpr.concrete("INT")},
                        inputs={"index": [1]},
                        element_ports=("index",),
                        outputs={"result": RegionOutput(Link("consumer", "out"))},
                    )
                }
            )
            missing = await submit("bob", nested)
            assert missing.status == 409
            assert (await missing.json())["problems"][0]["nodeId"] == "group/consumer"
            invalid = await submit(
                "alice",
                Graph(
                    nodes={
                        "consumer": GraphNode(
                            "test.secret_consumer",
                            {"mode.key": Link("consumer", "out")},
                            slot_variants={"mode": "required"},
                        )
                    }
                ),
            )
            assert invalid.status == 409
            assert (await invalid.json())["problems"][0]["code"] == "invalid-secret-name"

    run_scenario(scenario())


def test_secret_accounts_deployment_fallback_and_private_persistence(tmp_path: Path) -> None:
    from dinkster_server.secrets import SECRETS_KEY

    alice = Principal("alice", {"local": frozenset({"secrets:use"})})
    bob = Principal("bob", {"local": frozenset()})
    administrator = Principal("administrator", {"local": frozenset({"settings:write"})})
    agent = Principal(
        "alice", {"local": frozenset({"secrets:use", "settings:write"})}, kind="agent"
    )
    authenticator = MappingAuthenticator(
        {"alice": alice, "bob": bob, "admin": administrator, "agent": agent}
    )
    root = tmp_path / "secrets"
    deployment_value = "test-only-deployment-credential-271"
    personal_value = "test-only-personal-credential-683"
    bob_value = "test-only-bob-credential-919"
    unset = {"name": "service_key", "set": False, "source": None, "fallback": False}

    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS, authenticator=authenticator, secrets_root=root)
        async with TestClient(TestServer(app)) as client:

            async def call(
                method: str, who: str, path: str = "/api/secrets/service_key", **kwargs: Any
            ) -> dict[str, Any]:
                response = await client.request(
                    method, path, headers={"Authorization": "Bearer " + who}, **kwargs
                )
                text = await response.text()
                assert deployment_value not in text and personal_value not in text
                assert bob_value not in text
                assert response.headers.get("Cache-Control") == "no-store"
                assert response.status == 200, text
                body = await response.json()
                assert body.pop("canManageDeployment") is (who == "admin")
                return body

            assert (await client.get("/api/secrets/service_key")).status == 401
            for who in ("bob", "agent", "admin"):
                assert await call("GET", who) == unset
            await call("PUT", "admin", json={"scope": "deployment", "value": deployment_value})
            # Existence is indistinguishable from absence without deployment permission.
            assert await call("GET", "bob") == unset
            assert await call("GET", "alice") == {
                "name": "service_key",
                "set": True,
                "source": "deployment",
                "fallback": False,
            }
            for who in ("alice", "bob", "agent"):
                response = await client.put(
                    "/api/secrets/service_key",
                    json={"scope": "deployment", "value": "must-not-replace"},
                    headers={"Authorization": "Bearer " + who},
                )
                assert response.status == 403
            assert await call("PUT", "alice", json={"value": personal_value}) == {
                "name": "service_key",
                "set": True,
                "source": "account",
                "fallback": True,
            }
            await call("PUT", "bob", json={"value": bob_value})
            await call("PUT", "alice", "/api/secrets/alice_only", json={"value": personal_value})
            await call("PUT", "bob", "/api/secrets/bob_only", json={"value": bob_value})
            await call(
                "PUT",
                "admin",
                "/api/secrets/deployment_only",
                json={"scope": "deployment", "value": deployment_value},
            )
            assert await call("GET", "alice", "/api/secrets") == {
                "names": ["alice_only", "deployment_only", "service_key"]
            }
            assert await call("GET", "bob", "/api/secrets") == {
                "names": ["bob_only", "service_key"]
            }
            assert await call("GET", "admin", "/api/secrets") == {
                "names": ["deployment_only", "service_key"]
            }
            store = app[SECRETS_KEY]
            assert store.resolve(alice, "service_key") == (personal_value, "account", True)
            assert store.resolve(bob, "service_key") == (bob_value, "account", False)
            for invalid in ({"value": ""}, {"value": 3}, {"value": "x", "scope": []}):
                response = await client.put(
                    "/api/secrets/service_key",
                    json=invalid,
                    headers={"Authorization": "Bearer alice"},
                )
                assert response.status == 400
                assert store.resolve(alice, "service_key")[0] == personal_value
            response = await client.put(
                "/api/secrets/service_key",
                json={"value": "must-not-replace"},
                headers={"Authorization": "Bearer agent"},
            )
            assert response.status == 403

        restarted = create_app(make_engine, SCHEMAS, authenticator=authenticator, secrets_root=root)
        async with TestClient(TestServer(restarted)) as client:
            store = restarted[SECRETS_KEY]
            assert store.resolve(alice, "service_key") == (personal_value, "account", True)
            assert store.resolve(bob, "service_key") == (bob_value, "account", False)
            response = await client.delete(
                "/api/secrets/service_key", headers={"Authorization": "Bearer alice"}
            )
            assert response.status == 200
            assert await response.json() == {
                "name": "service_key",
                "set": True,
                "source": "deployment",
                "fallback": False,
                "canManageDeployment": False,
            }
            assert store.resolve(alice, "service_key")[0] == deployment_value
            assert store.resolve(bob, "service_key")[0] == bob_value
            response = await client.delete(
                "/api/secrets/service_key?scope=deployment",
                headers={"Authorization": "Bearer admin"},
            )
            assert response.status == 200
            assert store.resolve(alice, "service_key") == (None, None, False)
            assert store.resolve(bob, "service_key")[0] == bob_value

    run_scenario(scenario())
    for path in root.iterdir():
        if path.is_file():
            data = path.read_bytes()
            assert deployment_value.encode() not in data
            assert personal_value.encode() not in data
            assert bob_value.encode() not in data
    if os.name != "nt":
        assert root.stat().st_mode & 0o777 == 0o700
        assert (root / "master.key").stat().st_mode & 0o777 == 0o600
        assert (root / "credentials.sqlite3").stat().st_mode & 0o777 == 0o600


def test_secret_results_are_reused_only_within_the_paying_account() -> None:
    calls: list[str] = []
    keys = {
        "alice-first-key": "alice result",
        "alice-rotated-key": "new alice result",
        "bob-key": "bob result",
        "deployment-key": "deployment result",
    }

    class PaidResult(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.paid_result",
                body=(
                    Input("key", STRING, required=False, secret=True, pin=False, default="service"),
                    Output("out", STRING),
                ),
            )

        @classmethod
        def execute(cls, *, key: str | None = None) -> Mapping[str, object]:
            result = keys[key] if key is not None else "anonymous result"
            calls.append(result)
            return cls.outputs(out=result)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        schemas = build_schemas([PaidResult, Echo])

        def engine(on_event: EventListener) -> Engine:
            return Engine(
                schemas=schemas,
                registry=registry,
                worker=InProcessWorker(build_node_types([PaidResult, Echo]), registry),
                cache=MemoryLRUCache(),
                on_event=on_event,
            )

        authenticator = MappingAuthenticator(
            {
                name: Principal(name, {"local": frozenset({"jobs:submit", "jobs:read"})})
                for name in ("alice", "bob")
            }
            | {
                "authorized": Principal(
                    "shared", {"local": frozenset({"jobs:submit", "jobs:read", "secrets:use"})}
                ),
                "limited": Principal("shared", {"local": frozenset({"jobs:submit", "jobs:read"})}),
                "admin": Principal("admin", {"local": frozenset({"settings:write"})}),
            }
        )
        app = create_app(engine, schemas, authenticator=authenticator)
        graph = Graph(
            nodes={
                "paid": GraphNode("test.paid_result"),
                "public": GraphNode("test.echo", {"text": "shared public result"}),
            }
        )
        async with TestClient(TestServer(app)) as client:
            sequence = 0

            async def save(who: str, value: str) -> None:
                response = await client.put(
                    "/api/secrets/service",
                    json={"value": value},
                    headers={"Authorization": "Bearer " + who},
                )
                assert response.status == 200

            async def run(who: str, cached: tuple[str, ...], expected: str) -> None:
                nonlocal sequence
                sequence += 1
                job_id = str(sequence)
                headers = {"Authorization": "Bearer " + who}
                response = await client.post(
                    "/api/jobs",
                    json=submit_body(graph, ["paid", "public"], jobId=job_id),
                    headers=headers,
                )
                assert response.status == 202, await response.text()
                job = app[STATE_KEY].queue.get("c1", job_id)
                assert job is not None
                await wait_for_state(job, "completed", "failed")
                response = await client.get(f"/api/jobs/c1/{job_id}", headers=headers)
                status = await response.json()
                assert status["state"] == "completed", status
                assert job.result is not None
                assert sorted(job.result.cached) == sorted(cached)
                assert job.result.outputs["paid"]["out"].resolve() == expected
                assert job.result.outputs["public"]["out"].resolve() == "shared public result"
                assert not any(value in json.dumps(status) for value in keys)

            await save("alice", "alice-first-key")
            await save("bob", "bob-key")
            await run("alice", (), "alice result")
            await run("alice", ("paid", "public"), "alice result")
            await save("alice", "alice-rotated-key")
            await run("alice", ("paid", "public"), "alice result")
            await run("bob", ("public",), "bob result")
            await run("bob", ("paid", "public"), "bob result")
            response = await client.put(
                "/api/secrets/service",
                json={"scope": "deployment", "value": "deployment-key"},
                headers={"Authorization": "Bearer admin"},
            )
            assert response.status == 200
            await run("authorized", ("public",), "deployment result")
            response = await client.get(
                "/api/secrets/service", headers={"Authorization": "Bearer limited"}
            )
            assert (await response.json())["set"] is False
            await run("limited", ("public",), "anonymous result")
            await run("limited", ("paid", "public"), "anonymous result")
            await run("authorized", ("paid", "public"), "deployment result")
            assert calls == ["alice result", "bob result", "deployment result", "anonymous result"]

    run_scenario(scenario())


def test_pack_static_assets_and_settings_end_to_end(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    schema = PackSettingsSchema.from_wire(
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "enabled": {"type": "boolean", "title": "Enabled", "default": True},
                "strength": {
                    "type": "number",
                    "title": "Strength",
                    "description": "Rendering strength",
                    "default": 0.5,
                    "minimum": 0,
                    "maximum": 1,
                },
            },
            "required": ["enabled", "strength"],
        }
    )
    other_schema = PackSettingsSchema.from_wire(
        {
            "type": "object",
            "additionalProperties": False,
            "properties": {"label": {"type": "string", "title": "Label", "default": "other"}},
            "required": ["label"],
        }
    )
    packs = {
        "visual-pack": PackInfo(
            "Visual Pack",
            frontend_assets=(
                PackFrontendAsset("badge.png", "image/png", b"\x89PNG\r\nfixture"),
                PackFrontendAsset("styles/theme.css", "text/css", b".pack { color: #123; }\n"),
            ),
            settings_schema=schema,
        ),
        "other-pack": PackInfo("Other Pack", settings_schema=other_schema),
    }
    settings_root = tmp_path / "pack-settings"

    async def scenario() -> None:
        app = create_app(
            make_engine,
            SCHEMAS,
            packs=packs,
            pack_settings_root=settings_root,
        )
        async with TestClient(TestServer(app)) as client:
            image = await client.get("/packs/visual-pack/static/badge.png")
            assert image.status == 200
            assert image.headers["Content-Type"] == "image/png"
            assert await image.read() == b"\x89PNG\r\nfixture"
            css = await client.get("/packs/visual-pack/static/styles/theme.css")
            assert css.status == 200
            assert css.headers["Content-Type"].startswith("text/css")
            assert await css.read() == b".pack { color: #123; }\n"
            for path in (
                "/packs/visual-pack/static/missing.css",
                "/packs/visual-pack/static/styles/",
                "/packs/visual-pack/static/%2e%2e/secret",
                "/packs/visual-pack/static/styles/%2e%2e/%2e%2e/secret",
                "/packs/visual-pack/static/styles%5C..%5Csecret",
                "/packs/other-pack/static/badge.png",
            ):
                assert (await client.get(path)).status == 404

            initial = await client.get("/api/packs/visual-pack/settings")
            assert initial.status == 200
            initial_wire = await initial.json()
            assert initial_wire["packId"] == "visual-pack"
            assert initial_wire["displayName"] == "Visual Pack"
            assert initial_wire["schema"] == schema.to_wire()
            assert initial_wire["values"] == {"enabled": True, "strength": 0.5}
            nodes = await (await client.get("/api/nodes")).json()
            assert nodes["packs"]["visual-pack"]["settings"] is True
            assert "settings" not in nodes["packs"]["core"]

            updated = await client.put(
                "/api/packs/visual-pack/settings",
                json={"enabled": False, "strength": 0.75},
            )
            assert updated.status == 200
            assert (await updated.json())["values"] == {"enabled": False, "strength": 0.75}
            invalid = await client.put(
                "/api/packs/visual-pack/settings",
                json={"enabled": False, "strength": 2},
            )
            assert invalid.status == 400
            assert (await (await client.get("/api/packs/visual-pack/settings")).json())[
                "values"
            ] == {"enabled": False, "strength": 0.75}
            assert (await client.get("/api/packs/missing/settings")).status == 404
            assert (await (await client.get("/api/packs/other-pack/settings")).json())[
                "values"
            ] == {"label": "other"}

        restarted = create_app(
            make_engine,
            SCHEMAS,
            packs=packs,
            pack_settings_root=settings_root,
        )
        async with TestClient(TestServer(restarted)) as client:
            persisted = await client.get("/api/packs/visual-pack/settings")
            assert (await persisted.json())["values"] == {
                "enabled": False,
                "strength": 0.75,
            }
            assert (await (await client.get("/api/packs/other-pack/settings")).json())[
                "values"
            ] == {"label": "other"}

        signer = Ed25519PrivateKey.generate()
        blocked = tmp_path / "private-settings-folder"
        blocked.write_text("not a directory")
        restricted = create_app(
            make_engine,
            SCHEMAS,
            packs=packs,
            pack_settings_root=blocked,
            forwarded_by=signer.public_key().public_bytes_raw(),
        )
        async with TestClient(TestServer(restricted)) as client:
            path = "/api/packs/visual-pack/settings"
            for details in (False, True, False):
                principal = Principal(
                    "controller",
                    {},
                    machine_permissions=frozenset({"control-engine"})
                    | (frozenset({"see-machine-details"}) if details else frozenset()),
                )
                body = json.dumps({"enabled": False, "strength": 0.25}).encode()
                headers = {
                    "Content-Type": "application/json",
                    CALLER_HEADER: sign_caller(
                        signer,
                        principal,
                        method="PUT",
                        target=path,
                        local_to_machine=False,
                        machine_access_enabled=True,
                    ),
                }
                response = await client.put(path, data=body, headers=headers)
                assert response.status == 500
                assert (str(blocked) in await response.text()) is details
                assert blocked.read_text() == "not a directory"
            blocked.unlink()
            response = await client.put(path, data=body, headers=headers)
            assert response.status == 200
            assert (await response.json())["values"] == {"enabled": False, "strength": 0.25}
            assert json.loads((blocked / "visual-pack.json").read_text()) == {
                "enabled": False,
                "strength": 0.25,
            }
            stored = blocked / "visual-pack.json"
            stored.unlink()
            stored.mkdir()
            for details in (False, True, False):
                principal = Principal(
                    "controller",
                    {},
                    machine_permissions=frozenset({"control-engine"})
                    | (frozenset({"see-machine-details"}) if details else frozenset()),
                )
                headers = {
                    CALLER_HEADER: sign_caller(
                        signer,
                        principal,
                        method="GET",
                        target=path,
                        local_to_machine=False,
                        machine_access_enabled=True,
                    ),
                }
                response = await client.get(path, headers=headers)
                assert response.status == (500 if details else 403)
                assert (str(stored) in await response.text()) is details
                assert stored.is_dir()
            stored.rmdir()

    run_scenario(scenario())


def test_helper_pack_settings_preserve_extensions_and_refuse_stale_edits(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient, LibraryError
    from dinkster_protocol import PackSettingField
    from dinkster_server.pack_settings import PackSettingsStore

    schema = PackSettingsSchema(
        {
            "enabled": PackSettingField("boolean", True, "Enabled"),
            "count": PackSettingField("integer", 3, "Count", minimum=0, maximum=10),
        }
    )
    packs = {
        "example": PackInfo("Example", settings_schema=schema),
        "other": PackInfo("Other", settings_schema=schema),
    }
    root = tmp_path / "library"
    with LibraryClient(root) as helper, LibraryClient(root) as peer:
        peer.call("settings.patch", pack="example", revision=0, patch={"future": {"x": 7}})
        peer.call("settings.patch", environment="example", revision=0, patch={"private": True})

        async def scenario() -> None:
            app = create_app(make_engine, SCHEMAS, packs=packs, pack_settings_root=helper)
            async with TestClient(TestServer(app)) as client:
                response = await client.put(
                    "/api/packs/other/settings", json={"enabled": False, "count": 9}
                )
                assert response.status == 200
                response = await client.get("/api/packs/example/settings")
                assert response.status == 200
                assert (await response.json())["values"] == {"enabled": True, "count": 3}
                before = peer.call("changes")
                response = await client.put(
                    "/api/packs/example/settings", json={"enabled": False, "count": 11}
                )
                assert response.status == 400
                assert peer.call("changes") == before
                response = await client.put(
                    "/api/packs/example/settings", json={"enabled": True, "count": 3}
                )
                assert response.status == 200
                record = cast(
                    "dict[str, object]", peer.call("settings.get", pack="example")["settings"]
                )
                assert record["values"] == {"enabled": True, "count": 3, "future": {"x": 7}}
                peer.call(
                    "settings.patch",
                    pack="example",
                    revision=record["revision"],
                    patch={"count": 8, "future": {"peer": True}},
                )
                unchanged = peer.call("settings.get", pack="example")
                before = peer.call("changes")
                response = await client.put(
                    "/api/packs/example/settings", json={"enabled": False, "count": 4}
                )
                assert response.status == 409
                assert peer.call("settings.get", pack="example") == unchanged
                assert peer.call("changes") == before
                response = await client.get("/api/packs/example/settings")
                assert (await response.json())["values"] == {"enabled": True, "count": 8}
                response = await client.put(
                    "/api/packs/example/settings", json={"enabled": False, "count": 4}
                )
                assert response.status == 200
                record = cast(
                    "dict[str, object]", peer.call("settings.get", pack="example")["settings"]
                )
                assert record["values"] == {
                    "enabled": False,
                    "count": 4,
                    "future": {"x": 7, "peer": True},
                }
                assert cast(
                    "dict[str, object]",
                    peer.call("settings.get", environment="example")["settings"],
                )["values"] == {"private": True}
            # The app never owns the supplied helper's lifetime.
            assert helper.call("settings.get", pack="example")["settings"] == record
            restarted = create_app(make_engine, SCHEMAS, packs=packs, pack_settings_root=helper)
            async with TestClient(TestServer(restarted)) as client:
                response = await client.get("/api/packs/example/settings")
                assert (await response.json())["values"] == {"enabled": False, "count": 4}
                helper.close()
                for method in ("get", "put"):
                    response = await client.request(
                        method,
                        "/api/packs/example/settings",
                        **({"json": {"enabled": True, "count": 2}} if method == "put" else {}),
                    )
                    assert response.status == 503
                    assert "error" in await response.json()

        run_scenario(scenario())
    assert not (root / "pack-settings").exists()
    with LibraryClient(root) as reopened:
        store = PackSettingsStore(reopened)
        assert store.read("example", schema) == {"enabled": False, "count": 4}
        assert store.read("other", schema) == {"enabled": False, "count": 9}
        legacy = root / "pack-settings"
        legacy.mkdir()
        marker = legacy / "example.json"
        marker.write_text("legacy settings")
        with pytest.raises(LibraryError) as refusal:
            store.read("example", schema)
        assert refusal.value.code == "migration"
        assert marker.read_text() == "legacy settings"


@pytest.mark.parametrize("view", ["cold", "failed-read", "cached-failed-read"])
@pytest.mark.parametrize("invalid", [None, True, 1.0, 11])
def test_helper_pack_settings_can_repair_values_rejected_by_current_schema(
    tmp_path: Path, view: str, invalid: object
) -> None:
    from dinkster_library import LibraryClient
    from dinkster_protocol import PackSettingField

    schema = PackSettingsSchema(
        {"count": PackSettingField("integer", 3, "Count", minimum=0, maximum=10)}
    )
    packs = {"example": PackInfo("Example", settings_schema=schema)}
    with LibraryClient(tmp_path / "library") as helper, LibraryClient(tmp_path / "library") as peer:
        peer.call(
            "settings.patch",
            pack="example",
            revision=0,
            patch={"count": 3, "future": {"keep": True}},
        )

        async def scenario() -> None:
            app = create_app(make_engine, SCHEMAS, packs=packs, pack_settings_root=helper)
            async with TestClient(TestServer(app)) as client:
                if view == "cached-failed-read":
                    assert (await client.get("/api/packs/example/settings")).status == 200
                peer.call("settings.patch", pack="example", revision=1, patch={"count": invalid})
                unchanged = peer.call("settings.get", pack="example")
                changes = peer.call("changes")
                if view == "cached-failed-read":
                    response = await client.put("/api/packs/example/settings", json={"count": 1})
                    assert response.status == 409
                if view != "cold":
                    assert (await client.get("/api/packs/example/settings")).status == 500
                response = await client.put("/api/packs/example/settings", json={"count": 11})
                assert response.status == 400
                assert peer.call("settings.get", pack="example") == unchanged
                assert peer.call("changes") == changes
                response = await client.put("/api/packs/example/settings", json={"count": 1})
                assert response.status == 200, await response.text()
                assert (await response.json())["values"] == {"count": 1}
                response = await client.get("/api/packs/example/settings")
                assert response.status == 200, await response.text()
                assert (await response.json())["values"] == {"count": 1}
                record = cast(
                    "dict[str, object]", peer.call("settings.get", pack="example")["settings"]
                )
                assert record["values"] == {"count": 1, "future": {"keep": True}}

        run_scenario(scenario())


def test_invalid_retired_node_value_is_an_admission_error_not_a_server_error() -> None:
    schemas = {
        **SCHEMAS,
        "new": NodeSchema(
            "new",
            body=(Input("value", FLOAT),),
            replacements=(
                ReplacementRule(
                    "old",
                    (
                        ReplacementCase.build(
                            "new",
                            inputs={
                                "value": MappingSource.from_value(
                                    "value", ValueTransform.scale(100)
                                )
                            },
                        ),
                    ),
                ),
            ),
        ),
    }

    def factory(on_event: EventListener | None = None) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(NODES), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        async with TestClient(TestServer(create_app(factory, schemas))) as client:
            response = await client.post(
                "/api/jobs",
                json=submit_body(
                    Graph({"saved": GraphNode("old", {"value": "not-a-number"})}),
                    ["saved"],
                ),
            )
            assert response.status == 400
            body = await response.json()
            assert body["error"] == "node-replacement"
            assert "value" in body["message"] and "numeric" in body["message"]
            assert (await (await client.get("/api/jobs")).json())["jobs"] == []

    run_scenario(scenario())


@pytest.mark.parametrize("terminal", ("completed", "failed", "cancelled"))
def test_folder_scan_waits_only_during_http_job_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: str
) -> None:
    from dinkster_library import LibraryClient

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    root = tmp_path / "models"
    root.mkdir()
    (root / "model.bin").write_bytes(b"model bytes")
    output = tmp_path / "index.json"

    async def scenario() -> None:
        reset_sleeper()
        preparing = asyncio.Event()
        finish_preparing = asyncio.Event()

        async def prepare(_project: str) -> None:
            preparing.set()
            await finish_preparing.wait()

        async def scan_state(helper: LibraryClient, identifier: object, expected: str) -> None:
            async with asyncio.timeout(10):
                while True:
                    result = await asyncio.to_thread(helper.call, "index.progress", id=identifier)
                    if result["state"] == expected:
                        return
                    assert result["state"] != "failed", result
                    await asyncio.sleep(0.01)

        client = TestClient(
            TestServer(create_app(make_engine, SCHEMAS, prepare_project_run=prepare))
        )
        await client.start_server()
        with LibraryClient(tmp_path / "library") as helper:
            try:
                assert (await client.post("/api/queue/pause")).status == 200
                nodes = {"n": GraphNode("test.sleeper", {"tag": "x"})}
                target = "n"
                if terminal == "failed":
                    nodes["fail"] = GraphNode("test.boom", {"tag": Link("n", "out")})
                    target = "fail"
                response = await client.post("/api/jobs", json=submit_body(Graph(nodes), [target]))
                assert response.status == 202
                first = await asyncio.to_thread(
                    helper.call, "index.scan", root=str(root), output=str(output)
                )
                await scan_state(helper, first["id"], "complete")
                assert (await client.post("/api/queue/resume")).status == 200
                async with asyncio.timeout(10):
                    await preparing.wait()
                prerequisite = await asyncio.to_thread(
                    helper.call, "index.scan", root=str(root), output=str(output)
                )
                await scan_state(helper, prerequisite["id"], "complete")
                finish_preparing.set()
                async with asyncio.timeout(10):
                    await Sleeper.entered.wait()
                second = await asyncio.to_thread(
                    helper.call, "index.scan", root=str(root), output=str(output)
                )
                await scan_state(helper, second["id"], "waiting")
                if terminal == "cancelled":
                    assert (await client.delete("/api/jobs/c1/j1")).status == 200
                else:
                    Sleeper.gate.set()
                async with asyncio.timeout(10):
                    while True:
                        state = (await (await client.get("/api/jobs/c1/j1")).json())["state"]
                        if state == terminal:
                            break
                        await asyncio.sleep(0.01)
                await scan_state(helper, second["id"], "complete")
                assert json.loads(output.read_text())["model.bin"]["size"] == len(b"model bytes")
            finally:
                finish_preparing.set()
                Sleeper.gate.set()
                await client.close()

    run_scenario(scenario())


def test_job_lifecycle_over_http() -> None:
    async def scenario() -> None:
        client = await make_client()
        try:
            resp = await client.post("/api/jobs", json=submit_body(echo_graph(), ["s"]))
            assert resp.status == 202
            accepted = await resp.json()
            assert accepted["state"] == "queued"
            assert accepted["clientId"] == "c1"
            assert accepted["jobId"] == "j1"
            assert accepted["attemptId"] == 1
            assert accepted["latestSeq"] == 1
            nodes = await (await client.get("/api/nodes")).json()
            assert accepted["extensionSnapshotDigest"] == nodes["extensionSnapshotDigest"]
            # jobRef: server-assigned global job reference (platform plan),
            # same identity as the legacy runId alias.
            first_ref = accepted["jobRef"]
            assert first_ref and first_ref == accepted["runId"]

            async with asyncio.timeout(5):
                while True:
                    status = await (await client.get("/api/jobs/c1/j1")).json()
                    if status["state"] in ("completed", "failed", "cancelled"):
                        break
                    await asyncio.sleep(0.01)
            assert status["state"] == "completed"
            assert status["extensionSnapshotDigest"] == accepted["extensionSnapshotDigest"]
            # Results are value descriptors: envelope facts, not raw payloads.
            out = status["outputs"]["s"]["out"]
            assert out["typeId"] == "STRING"
            assert out["fingerprint"]
            # Node progress is a state map.
            assert status["nodeStates"] == {"e": "completed", "s": "completed"}

            # Duplicate active/terminal identity handling: resubmitting a
            # finished job key is allowed (a rerun), an active one conflicts.
            resp = await client.post("/api/jobs", json=submit_body(echo_graph(), ["s"]))
            assert resp.status == 202
            # A rerun is a new execution: same (clientId, jobId), new jobRef.
            assert (await resp.json())["jobRef"] != first_ref
        finally:
            await client.close()

    run_scenario(scenario())


def test_native_integer_results_remain_exact_over_http_and_events() -> None:
    class Integers(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            integer = TypeExpr.concrete("INT")
            return NodeSchema(
                node_type="test.integers",
                body=(
                    Input("digits", STRING),
                    Output("integer", integer),
                    Output("nested", TypeExpr.list_of(integer)),
                    Output("text", STRING),
                    Output("float", FLOAT),
                    Output("boolean", TypeExpr.concrete("BOOLEAN")),
                ),
            )

        @classmethod
        async def execute(cls, *, digits: str) -> Mapping[str, object]:
            number = int(digits)
            return cls.outputs(
                integer=number, nested=[number], text=digits, float=1.25, boolean=True
            )

    schemas = build_schemas([Integers])

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types([Integers]), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        client = TestClient(TestServer(create_app(factory, schemas)))
        await client.start_server()
        try:
            ws = await client.ws_connect("/api/events?clientId=c1")
            for index, expected in enumerate(
                (
                    "18446744073709551615",
                    "-987654321098765432109876543210987654321",
                    "1234567890" * 30 + "123",
                    "9007199254740992",
                    "-9007199254740992",
                    9007199254740991,
                    -9007199254740991,
                    37,
                )
            ):
                digits = str(expected)
                graph = Graph(nodes={"n": GraphNode("test.integers", {"digits": digits})})
                for attempt in range(2):
                    job_id = f"integer-{index}-{attempt}"
                    status = await finish_job(client, graph, ["n"], job_id=job_id)
                    outputs = status["outputs"]["n"]
                    assert outputs["integer"]["value"] == expected
                    assert outputs["nested"]["elements"][0]["value"] == expected
                    if len(digits) <= 256:
                        assert outputs["text"]["value"] == digits
                    else:
                        assert "value" not in outputs["text"]
                    assert outputs["float"]["value"] == 1.25
                    assert outputs["boolean"]["value"] is True
                    events = []
                    async with asyncio.timeout(5):
                        while True:
                            event = await ws.receive_json()
                            if event.get("jobId") != job_id:
                                continue
                            events.append(event)
                            if event["type"] == "job_state" and event["state"] == "completed":
                                break
                    result_event = next(
                        event
                        for event in events
                        if event["type"] == ("node_cached" if attempt else "node_finished")
                    )
                    assert result_event["detail"]["outputs"]["integer"]["value"] == expected
                    discovery = await (
                        await client.get(values_url("n", "integer", job_id=job_id))
                    ).json()
                    assert discovery["descriptor"]["value"] == expected
            await ws.close()
        finally:
            await client.close()

    run_scenario(scenario())


def test_no_cache_submission_reexecutes_with_warm_runtime_and_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS)
        client = TestClient(TestServer(app))
        await client.start_server()
        engine = app[STATE_KEY].engine
        worker = engine._worker
        invocations: list[tuple[int, int]] = []
        invoke = worker.invoke

        async def recording_invoke(invocation, on_event=None):
            invocations.append((os.getpid(), id(worker)))
            return await invoke(invocation, on_event)

        monkeypatch.setattr(worker, "invoke", recording_invoke)
        try:
            results = []
            for job_id, cache_enabled in (
                ("warmup", True),
                ("no-cache-1", False),
                ("no-cache-2", False),
                ("warm", True),
            ):
                response = await client.post(
                    "/api/jobs",
                    json=submit_body(
                        echo_graph("fixed-seed-output"),
                        ["s"],
                        jobId=job_id,
                        cacheEnabled=cache_enabled,
                    ),
                )
                assert response.status == 202
                submitted = await response.json()
                assert submitted["cacheEnabled"] is cache_enabled
                job = app[STATE_KEY].queue.get("c1", job_id)
                assert job is not None
                await wait_for_state(job, "completed")
                assert job.result is not None
                results.append(job.result)

            warmup, first, second, warm = results
            assert set(warmup.executed) == {"e", "s"}
            assert set(first.executed) == {"e", "s"}
            assert set(second.executed) == {"e", "s"}
            assert first.cached == second.cached == ()
            assert warm.executed == ()
            assert set(warm.cached) == {"e", "s"}
            assert [result.outputs["s"]["out"].resolve() for result in results] == [
                "FIXED-SEED-OUTPUT"
            ] * 4
            assert len(invocations) == 6
            assert {pid for pid, _worker_id in invocations} == {os.getpid()}
            assert {worker_id for _pid, worker_id in invocations} == {id(worker)}
            assert app[STATE_KEY].engine is engine
            assert engine._worker is worker
        finally:
            await client.close()

    run_scenario(scenario())


def test_image_storage_submission_keeps_default_results_and_separates_cached_pixels() -> None:
    import numpy as np
    from dinkster_memory import GovernorReservationService

    from tests.test_media_contract import SemanticSource, register_semantic_types

    schemas = build_schemas((SemanticSource,))

    def storage_engine(on_event=None):
        registry = TypeRegistry()
        register_core_types(registry)
        register_semantic_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(
                build_node_types((SemanticSource,)),
                registry,
                reservations=GovernorReservationService(MemoryGovernor({"ram": 4096})),
            ),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario():
        app = create_app(storage_engine, schemas)
        client = TestClient(TestServer(app))
        await client.start_server()
        graph = Graph(nodes={"source": GraphNode("test.semantic-source")})
        try:
            for index, policy in enumerate((None, True, False, True)):
                body = submit_body(graph, ["source"], jobId=f"storage-{index}")
                if policy is not None:
                    body["imageStorageFloat16"] = policy
                response = await client.post("/api/jobs", json=body)
                assert response.status == 202, await response.text()
                assert (await response.json())["imageStorageFloat16"] is bool(policy)
                job = app[STATE_KEY].queue.get("c1", f"storage-{index}")
                assert job is not None
                await wait_for_state(job, "completed")
                assert job.result is not None
                assert job.result.cached == (("source",) if index >= 2 else ())
                value = job.result.outputs["source"]["ordinary"]
                assert value.meta.get("storage_dtype") == ("fp16" if policy else "fp32")
                expected = np.full(
                    (1, 2, 3, 3), 0.50146484375 if policy else 0.5012345, dtype=np.float32
                )
                expected[:, :, 0, 0] = 0.125
                expected[:, :, 2, 2] = 0.75
                np.testing.assert_array_equal(value.resolve(), expected)
            invalid = await client.post(
                "/api/jobs",
                json=submit_body(
                    graph,
                    ["source"],
                    imageStorageFloat16="false",
                ),
            )
            assert invalid.status == 400
        finally:
            await client.close()

    run_scenario(scenario())


def test_active_submit_idempotency_over_http() -> None:
    async def scenario() -> None:
        reset_sleeper()
        client = await make_client()
        try:
            assert (await client.post("/api/queue/pause")).status == 200
            graph = Graph(nodes={"n": GraphNode("test.sleeper", {"tag": "x"})})
            first_response = await client.post("/api/jobs", json=submit_body(graph, ["n"]))
            assert first_response.status == 202
            first = await first_response.json()
            duplicate_response = await client.post("/api/jobs", json=submit_body(graph, ["n"]))
            assert duplicate_response.status == 202
            duplicate = await duplicate_response.json()
            assert duplicate["duplicate"] is True
            assert duplicate["jobRef"] == first["jobRef"]
            assert duplicate["latestSeq"] == first["latestSeq"] == 1
            replay = await (await client.get(f"/api/jobs/by-ref/{first['jobRef']}/events")).json()
            assert [event["state"] for event in replay["events"]] == ["queued"]

            different_submissions = (
                submit_body(graph, ["n"], priority=1),
                submit_body(graph, ["n"], imageStorageFloat16=True),
                submit_body(graph, ["other"]),
                submit_body(
                    Graph(nodes={"n": GraphNode("test.sleeper", {"tag": "y"})}),
                    ["n"],
                ),
                submit_body(
                    graph,
                    ["n"],
                    sourceDocument="blake3:" + "ab" * 32,
                ),
            )
            for different in different_submissions:
                conflict_response = await client.post("/api/jobs", json=different)
                assert conflict_response.status == 409
                conflict = await conflict_response.json()
                assert conflict == {
                    "error": "job-key-in-use",
                    "message": ("job key c1/j1 is in use by queued job with different content"),
                    "clientId": "c1",
                    "jobId": "j1",
                }
            # Cancel over HTTP; job reaches a terminal state.
            resp = await client.delete("/api/jobs/c1/j1")
            assert resp.status == 200
            async with asyncio.timeout(5):
                while True:
                    status = await (await client.get("/api/jobs/c1/j1")).json()
                    if status["state"] == "cancelled":
                        break
                    await asyncio.sleep(0.01)
        finally:
            await client.close()

    run_scenario(scenario())


def test_job_event_sequences_replay_and_by_ref_routes() -> None:
    async def scenario() -> None:
        client = await make_client()
        try:
            first_response = await client.post(
                "/api/jobs", json=submit_body(echo_graph("one"), ["s"])
            )
            second_response = await client.post(
                "/api/jobs",
                json=submit_body(echo_graph("two"), ["s"], clientId="c2", jobId="j2"),
            )
            first = await first_response.json()
            second = await second_response.json()
            refs = (first["jobRef"], second["jobRef"])

            for job_ref in refs:
                async with asyncio.timeout(5):
                    while True:
                        response = await client.get(f"/api/jobs/by-ref/{job_ref}")
                        assert response.status == 200
                        status = await response.json()
                        if status["state"] == "completed":
                            break
                        await asyncio.sleep(0.01)
                keyed = await (
                    await client.get(f"/api/jobs/{status['clientId']}/{status['jobId']}")
                ).json()
                assert status == keyed
                assert status["attemptId"] == 1
                replay_response = await client.get(f"/api/jobs/by-ref/{job_ref}/events")
                assert replay_response.status == 200
                replay = await replay_response.json()
                sequences = [event["seq"] for event in replay["events"]]
                assert sequences == list(range(1, replay["latestSeq"] + 1))
                assert replay["latestSeq"] == status["latestSeq"]
                assert all(event["jobRef"] == job_ref for event in replay["events"])
                job_states = [event for event in replay["events"] if event["type"] == "job_state"]
                assert all(event["attemptId"] == 1 for event in job_states)
                after = sequences[len(sequences) // 2]
                resumed = await (
                    await client.get(f"/api/jobs/by-ref/{job_ref}/events?after={after}")
                ).json()
                assert [event["seq"] for event in resumed["events"]] == [
                    seq for seq in sequences if seq > after
                ]
                assert resumed["latestSeq"] == replay["latestSeq"]

            for bad in ("-1", "nope", "1.0", "+1"):
                response = await client.get(f"/api/jobs/by-ref/{refs[0]}/events?after={bad}")
                assert response.status == 400
            assert (await client.get("/api/jobs/by-ref/missing")).status == 404
            assert (await client.get("/api/jobs/by-ref/missing/events")).status == 404
            assert (await client.delete("/api/jobs/by-ref/missing")).status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_cancel_by_ref_matches_keyed_cancel() -> None:
    async def scenario() -> None:
        reset_sleeper()
        client = await make_client()
        try:
            assert (await client.post("/api/queue/pause")).status == 200
            graph = Graph(nodes={"n": GraphNode("test.sleeper", {"tag": "x"})})
            accepted = await (await client.post("/api/jobs", json=submit_body(graph, ["n"]))).json()
            response = await client.delete(f"/api/jobs/by-ref/{accepted['jobRef']}")
            assert response.status == 200
            by_ref = await response.json()
            keyed = await (await client.get("/api/jobs/c1/j1")).json()
            assert by_ref == keyed
            assert by_ref["state"] == "cancelled"
        finally:
            await client.close()

    run_scenario(scenario())


def test_progress_events_throttled_at_ingestion_final_survives_in_replay() -> None:
    # Feeds synthetic progress node_events straight into the engine-event
    # listener: the throttle must collapse the flood before the replay
    # buffer sees it, while the first and final updates always survive.
    # (Replay-buffer pressure itself is covered by the _JobReplay units.)
    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            state = app[STATE_KEY]
            accepted = await (
                await client.post("/api/jobs", json=submit_body(echo_graph(), ["s"]))
            ).json()
            run_ref = accepted["jobRef"]
            async with asyncio.timeout(5):
                while (await (await client.get("/api/jobs/c1/j1")).json())["state"] != "completed":
                    await asyncio.sleep(0.01)
            for step in range(1, 2001):
                state.on_engine_event(
                    EngineEvent(
                        "node_event",
                        run_ref,
                        "s",
                        {"name": "progress", "data": {"step": step, "total": 2000}},
                    )
                )
            response = await client.get(f"/api/jobs/by-ref/{run_ref}/events?after=0")
            assert response.status == 200
            events = (await response.json())["events"]
            progress = [event for event in events if event.get("event") == "progress"]
            # The tight flood collapses to a handful of kept updates, and the
            # final one survives in the replay buffer.
            assert progress
            assert progress[0]["data"]["step"] == 1
            assert progress[-1]["data"]["step"] == 2000
            assert len(progress) < 50
        finally:
            await client.close()

    run_scenario(scenario())


def test_queue_endpoints_over_http(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        reset_sleeper()
        admission_checked = asyncio.Event()
        replacement_started = asyncio.Event()
        replacement_finished = asyncio.Event()

        async def admit_job(job: Job, running: Sequence[Job]) -> bool:
            if job.key.job_id == "waiting":
                admission_checked.set()
                return not any(other.key.job_id == "holding" for other in running)
            if job.key.job_id == "cancel-during-admission":
                replacement_started.set()
                await replacement_finished.wait()
            return True

        client = TestClient(TestServer(create_app(make_engine, SCHEMAS, admit_job=admit_job)))
        await client.start_server()
        queue = client.app[STATE_KEY].queue
        dispatch_checked = asyncio.Event()
        original_clear = queue._wakeup.clear

        def clear_wakeup() -> None:
            original_clear()
            dispatch_checked.set()

        monkeypatch.setattr(queue._wakeup, "clear", clear_wakeup)
        try:
            # Baseline shape: nothing queued, nothing running, not paused.
            status = await (await client.get("/api/queue")).json()
            assert status == {
                "queued": [],
                "running": [],
                "maxRunningJobs": 1,
                "paused": False,
            }

            assert await (await client.get("/api/queue/idle")).json() == {"idle": True}
            assert (await client.post("/api/queue/pause")).status == 200
            dispatch_checked.clear()
            graph = Graph(nodes={"n": GraphNode("test.sleeper", {"tag": "x"})})
            assert (await client.post("/api/jobs", json=submit_body(graph, ["n"]))).status == 202
            await asyncio.wait_for(dispatch_checked.wait(), 5)
            status = await (await client.get("/api/queue")).json()
            assert status["paused"] is True
            assert [j["jobId"] for j in status["queued"]] == ["j1"]
            assert status["running"] == []
            assert await (await client.get("/api/queue/idle")).json() == {"idle": False}

            assert (await client.post("/api/queue/resume")).status == 200
            await Sleeper.entered.wait()
            status = await (await client.get("/api/queue")).json()
            assert status["paused"] is False
            assert status["queued"] == []
            assert [j["jobId"] for j in status["running"]] == ["j1"]
            assert await (await client.get("/api/queue/idle")).json() == {"idle": False}

            Sleeper.gate.set()
            async with asyncio.timeout(5):
                while (await (await client.get("/api/jobs/c1/j1")).json())["state"] != "completed":
                    await asyncio.sleep(0.01)

            # Job listing: every client's, then filtered to one.
            body = submit_body(echo_graph(), ["s"], clientId="c2", jobId="other")
            assert (await client.post("/api/jobs", json=body)).status == 202
            jobs = (await (await client.get("/api/jobs")).json())["jobs"]
            assert {(j["clientId"], j["jobId"]) for j in jobs} == {("c1", "j1"), ("c2", "other")}
            jobs = (await (await client.get("/api/jobs?clientId=c2")).json())["jobs"]
            assert [(j["clientId"], j["jobId"]) for j in jobs] == [("c2", "other")]

            reset_sleeper()
            queue.set_max_running(2)
            body = submit_body(graph, ["n"], jobId="holding")
            assert (await client.post("/api/jobs", json=body)).status == 202
            await asyncio.wait_for(Sleeper.entered.wait(), 5)
            body = submit_body(echo_graph("after replacement"), ["s"], jobId="waiting")
            assert (await client.post("/api/jobs", json=body)).status == 202
            await asyncio.wait_for(admission_checked.wait(), 5)
            status = await (await client.get("/api/queue")).json()
            assert [j["jobId"] for j in status["queued"]] == ["waiting"]
            assert [j["jobId"] for j in status["running"]] == ["holding"]

            # A blocked worker does not occupy a slot or block unrelated work.
            body = submit_body(echo_graph("unaffected"), ["s"], jobId="unaffected")
            assert (await client.post("/api/jobs", json=body)).status == 202
            async with asyncio.timeout(5):
                while (await (await client.get("/api/jobs/c1/unaffected")).json())[
                    "state"
                ] != "running":
                    await asyncio.sleep(0.01)
            assert (await (await client.get("/api/jobs/c1/waiting")).json())["state"] == "queued"
            Sleeper.gate.set()
            async with asyncio.timeout(5):
                while (await (await client.get("/api/jobs/c1/waiting")).json())[
                    "state"
                ] != "completed":
                    await asyncio.sleep(0.01)
            assert (await (await client.get("/api/jobs/c1/holding")).json())["state"] == "completed"
            completed = queue.get("c1", "waiting")
            assert completed is not None and completed.result is not None
            assert completed.result.outputs["s"]["out"].resolve() == "AFTER REPLACEMENT"

            body = submit_body(echo_graph(), ["s"], jobId="cancel-during-admission")
            assert (await client.post("/api/jobs", json=body)).status == 202
            await asyncio.wait_for(replacement_started.wait(), 5)
            await queue.cancel("c1", "cancel-during-admission")
            replacement_finished.set()
            body = submit_body(echo_graph("still serving"), ["s"], jobId="after-cancel")
            assert (await client.post("/api/jobs", json=body)).status == 202
            async with asyncio.timeout(5):
                while (await (await client.get("/api/jobs/c1/after-cancel")).json())[
                    "state"
                ] != "completed":
                    await asyncio.sleep(0.01)
            cancelled = await (await client.get("/api/jobs/c1/cancel-during-admission")).json()
            assert cancelled["state"] == "cancelled"
        finally:
            Sleeper.gate.set()
            replacement_finished.set()
            await client.close()

    run_scenario(scenario())


def test_queue_clear_over_http_and_queue_state_broadcast() -> None:
    async def scenario() -> None:
        reset_sleeper()
        client = await make_client()
        try:
            async with client.ws_connect("/api/events?clientId=someone-else") as ws:
                # Occupy the single slot, then queue two more jobs.
                graph = Graph(nodes={"n": GraphNode("test.sleeper", {"tag": "x"})})
                assert (
                    await client.post("/api/jobs", json=submit_body(graph, ["n"]))
                ).status == 202
                await Sleeper.entered.wait()
                for job_id in ("q1", "q2"):
                    body = submit_body(echo_graph(), ["s"], jobId=job_id)
                    assert (await client.post("/api/jobs", json=body)).status == 202

                resp = await client.post("/api/queue/clear", json={"clientId": "c1"})
                assert resp.status == 200
                cleared = (await resp.json())["cleared"]
                assert {c["jobId"] for c in cleared} == {"q1", "q2"}
                # The running job survived the clear.
                status = await (await client.get("/api/queue")).json()
                assert [j["jobId"] for j in status["running"]] == ["j1"]

                # Pause/resume state changes are instance-wide broadcasts:
                # even a subscriber filtered to an unrelated client sees them.
                assert (await client.post("/api/queue/pause")).status == 200
                async with asyncio.timeout(5):
                    while True:
                        event = json.loads((await ws.receive()).data)
                        if event["type"] == "queue_state":
                            break
                assert event["paused"] is True
                assert (await client.post("/api/queue/resume")).status == 200

                # Validation: clientId must be a non-empty string when given.
                resp = await client.post("/api/queue/clear", json={"clientId": 42})
                assert resp.status == 400

                Sleeper.gate.set()
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("with_library", (False, True))
def test_node_events_over_websocket_with_binary_preview(tmp_path: Path, with_library: bool) -> None:
    """A reporting node's progress arrives as a typed JSON node_event; its
    preview arrives as one self-describing binary frame (length-prefixed
    JSON header + raw payload), never base64 in JSON."""
    from dinkster_assets import AssetVault, LibraryStore
    from dinkster_server import ServerLibrary

    async def scenario() -> None:
        library = (
            ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library.sqlite"))
            if with_library
            else None
        )
        client = TestClient(TestServer(create_app(make_engine, SCHEMAS, library=library)))
        await client.start_server()
        try:
            ws = await client.ws_connect("/api/events?clientId=c1")
            graph = Graph(nodes={"p": GraphNode("test.previewer", {"text": "go"})})
            resp = await client.post("/api/jobs", json=submit_body(graph, ["p"]))
            assert resp.status == 202

            progress: dict[str, object] | None = None
            preview_header: dict[str, object] | None = None
            preview_payload: bytes | None = None
            async with asyncio.timeout(5):
                while True:
                    msg = await ws.receive()
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        raw = msg.data
                        header_len = int.from_bytes(raw[:4], "big")
                        preview_header = json.loads(raw[4 : 4 + header_len])
                        preview_payload = raw[4 + header_len :]
                        continue
                    event = json.loads(msg.data)
                    if event["type"] == "node_event" and event["event"] == "progress":
                        progress = event
                    if event["type"] == "job_state" and event["state"] == "completed":
                        break

            assert progress is not None
            assert progress["nodeId"] == "p"
            assert progress["clientId"] == "c1"
            assert progress["data"] == {"step": 1, "total": 2, "text": "rendering"}
            assert "worker" not in progress
            assert "executionArm" not in progress

            assert preview_header is not None and preview_payload is not None
            assert preview_header["type"] == "node_event"
            assert preview_header["event"] == "preview"
            assert preview_header["nodeId"] == "p"
            assert preview_header["data"] == {
                "mime": "image/png",
                "width": 2,
                "height": 2,
            }
            assert BINARY_BLOB_KEY not in preview_header
            assert "worker" not in preview_header
            assert "executionArm" not in preview_header
            assert preview_payload == b"\x89png-bytes"
            assert preview_header["jobRef"] == event["jobRef"]
            assert preview_header["seq"] < event["seq"]
            replay = await (
                await client.get(f"/api/jobs/by-ref/{event['jobRef']}/events?after=0")
            ).json()
            replayed_preview = next(
                item for item in replay["events"] if item.get("event") == "preview"
            )
            assert replayed_preview == {**preview_header, "blobOmitted": True}
            if library is not None:
                assert library.vault.digests() == []
                response = await client.get(
                    f"/api/library/terminal-results/{event['jobRef']}?scope=local"
                )
                assert response.status == 200
                terminal = await response.json()
                assert terminal["complete"] is True
                assert terminal["artifacts"] == []
                assert set(terminal["resultOffers"]) == {"p"}
                assert set(terminal["resultOffers"]["p"]) == {"out"}
                output_offer = terminal["resultOffers"]["p"]["out"]
                assert output_offer["digests"] == [] and output_offer["complete"] is True
                with library.store.hold_asset_references() as roots:
                    assert roots == set()
            await ws.close()
        finally:
            await client.close()
        assert preview_payload == b"\x89png-bytes"

    run_scenario(scenario())


# -- cross-instance memory coordination (DESIGN 3.10) --------------------------


class TrimmableCache(Shedder):
    """A governed consumer holding sheddable bytes on one device."""

    def __init__(self, device: str, holding: int) -> None:
        self.device = device
        self.holding = holding

    def footprint(self, device: str) -> int:
        return self.holding if device == self.device else 0

    async def shed(self, pressure: PressureSignal) -> int:
        freed = min(self.holding, pressure.bytes_needed)
        self.holding -= freed
        return freed


async def make_governed_client(
    governor: MemoryGovernor,
) -> TestClient:
    app = create_app(make_engine, SCHEMAS, governor=governor)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


@pytest.mark.parametrize("machine_access", [False, True])
def test_reserve_status_renew_release_round_trip(machine_access: bool) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.machine_access import MachineAccessPolicy
    from dinkster_supervisor import EngineLink, create_supervisor_app

    async def scenario() -> None:
        free_memory = 60
        governor = MemoryGovernor(
            {"vram:cuda:0": 100}, telemetry=lambda _: MeasuredMemory(free_memory, 100)
        )
        signer = Ed25519PrivateKey.generate()
        app = create_app(
            make_engine,
            SCHEMAS,
            governor=governor,
            forwarded_by=signer.public_key().public_bytes_raw(),
        )
        backend = TestServer(app)
        await backend.start_server()
        entry = create_supervisor_app(
            EngineLink(state="ready", base_url=str(backend.make_url("")).rstrip("/")),
            forward_to=signer,
            machine_access=MachineAccessPolicy() if machine_access else None,
            authenticator=MappingAuthenticator(
                {
                    "owner": Principal("owner", {"scope": frozenset({"memory:read"})}),
                    "reader": Principal(
                        "reader", {"scope": frozenset({"memory:read"})}, kind="agent"
                    ),
                }
            ),
        )
        client = TestClient(TestServer(entry), headers={"Authorization": "Bearer owner"})
        await client.start_server()
        try:
            resp = await client.post(
                "/memory/reserve",
                json={"device": "vram:cuda:0", "bytes": 60, "ttlSeconds": 30},
            )
            assert resp.status == 201
            lease = await resp.json()
            assert lease["device"] == "vram:cuda:0"
            assert lease["bytes"] == 60
            assert 29 < lease["expiresInSeconds"] <= 30
            lease_id = lease["reservationId"]

            # The lease is visible in status: peers see what is pinned.
            data = await (await client.get("/memory/status")).json()
            assert data["memoryGovernor"]["vram:cuda:0"]["reservedBytes"] == 60
            assert [entry["reservationId"] for entry in data["leases"]] == [lease_id]

            if machine_access:
                free_memory = 85
                for method, path, body in (
                    ("POST", "/memory/reset-peak", {"device": "vram:cuda:0"}),
                    ("POST", "/memory/reserve", {"device": "vram:cuda:0", "bytes": 10}),
                    ("POST", f"/memory/reserve/{lease_id}/renew", {"ttlSeconds": 500}),
                    ("DELETE", f"/memory/reserve/{lease_id}", None),
                ):
                    denied = await client.request(
                        method, path, json=body, headers={"Authorization": "Bearer reader"}
                    )
                    assert denied.status == 403
                    assert (await denied.json())["permission"] == "control-engine"
                data = await (await client.get("/memory/status")).json()
                assert data["memoryGovernor"]["vram:cuda:0"]["reservedBytes"] == 60
                assert data["memoryGovernor"]["vram:cuda:0"]["peakUsedBytes"] == 40
                assert data["leases"][0]["expiresInSeconds"] <= 30
                reset = await client.post("/memory/reset-peak", json={"device": "vram:cuda:0"})
                assert reset.status == 200
                assert (await reset.json())["peakUsedBytes"] == 15

            resp = await client.post(f"/memory/reserve/{lease_id}/renew", json={"ttlSeconds": 45})
            assert resp.status == 200
            renewed = await resp.json()
            assert 44 < renewed["expiresInSeconds"] <= 45

            resp = await client.delete(f"/memory/reserve/{lease_id}")
            assert resp.status == 204
            assert governor.reserved("vram:cuda:0") == 0
            # Gone means gone: release and renew are now misses.
            assert (await client.delete(f"/memory/reserve/{lease_id}")).status == 404
            resp = await client.post(f"/memory/reserve/{lease_id}/renew", json={"ttlSeconds": 5})
            assert resp.status == 404
        finally:
            await client.close()
            await backend.close()

    run_scenario(scenario())


def test_reserve_maps_governor_verdicts_to_507_and_503() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        client = await make_governed_client(governor)
        try:
            # It can never fit: 507 Insufficient Storage.
            resp = await client.post("/memory/reserve", json={"device": "ram", "bytes": 200})
            assert resp.status == 507

            # It did not fit in time: 503, try later.
            first = await (
                await client.post("/memory/reserve", json={"device": "ram", "bytes": 100})
            ).json()
            resp = await client.post(
                "/memory/reserve",
                json={"device": "ram", "bytes": 50, "timeoutSeconds": 0.05},
            )
            assert resp.status == 503
            assert governor.reserved("ram") == 100  # no residue from failures
            await client.delete(f"/memory/reserve/{first['reservationId']}")
        finally:
            await client.close()

    run_scenario(scenario())


def test_lease_ttl_expiry_frees_reservation_over_http() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        client = await make_governed_client(governor)
        try:
            resp = await client.post(
                "/memory/reserve",
                json={"device": "ram", "bytes": 60, "ttlSeconds": 0.05},
            )
            assert resp.status == 201
            # The holder goes silent - a crashed peer. TTL is the cleanup.
            async with asyncio.timeout(2):
                while governor.reserved("ram") > 0:
                    await asyncio.sleep(0.01)
            data = await (await client.get("/memory/status")).json()
            assert data["leases"] == []
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("kind", ["human", "agent"])
@pytest.mark.parametrize("level", ["locked", "this-computer-only"])
def test_memory_shed_and_cache_trim(kind: str, level: str) -> None:
    from dinkster_security.auth import NATIVE_AUTHORITY_KEY
    from dinkster_security.machine_access import MachineAccessPolicy

    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        cache = TrimmableCache("ram", 40)
        pool = TrimmableCache("ram", 30)
        governor.register_shedder(cache, name="cache", priority=0)
        governor.register_shedder(pool, name="pool", priority=1)
        reads = frozenset({"memory:read", "cache:read"})
        authenticator = MappingAuthenticator(
            {
                "reader": Principal("reader", {"scope": reads}, kind="agent"),
                "runner": Principal("runner", {"scope": reads | {"jobs:submit"}}, kind=kind),
            }
        )
        app = create_app(
            make_engine,
            SCHEMAS,
            governor=governor,
            authenticator=authenticator,
            machine_access=MachineAccessPolicy(level),
        )
        client = TestClient(TestServer(app), headers={"Authorization": "Bearer runner"})
        await client.start_server()
        try:
            for path, request in (
                ("/memory/shed", {"device": "ram", "bytes": 50}),
                ("/memory/free", {"requestId": "read-only"}),
                ("/cache/trim", {"device": "ram"}),
            ):
                response = await client.post(
                    path, json=request, headers={"Authorization": "Bearer reader"}
                )
                assert response.status == 403, await response.text()
                assert (cache.holding, pool.holding) == (40, 30)
                if level == "locked":
                    response = await client.post(path, json=request)
                    assert response.status == 403
                    assert (await response.json())["error"] == "single-engine-action-required"
                    assert (cache.holding, pool.holding) == (40, 30)
                    admission = await app[NATIVE_AUTHORITY_KEY].handle(
                        "resolve-caller",
                        {
                            "method": "POST",
                            "path": path,
                            "requestId": "locked-native-action",
                            "authorization": "Bearer runner",
                            "cookie": None,
                            "ticket": None,
                            "localToMachine": True,
                            "originAllowed": True,
                            "agent": kind == "agent",
                            "websocket": False,
                        },
                    )
                    assert admission.get("status") == 403
                    assert admission.get("error") == "single-engine-action-required"

            if level == "locked":
                return

            # Execution authority does not grant machine inspection to an agent.
            response = await client.get("/memory/status")
            if kind == "agent":
                assert response.status == 403
            else:
                assert response.status == 200
                data = await response.json()
                assert data["memoryGovernor"]["ram"]["consumers"] == {
                    "cache": 40,
                    "pool": 30,
                }

            # Shed asks everyone in priority order; freed is honest.
            resp = await client.post("/memory/shed", json={"device": "ram", "bytes": 50})
            assert resp.status == 200
            body = await resp.json()
            assert body["freedBytes"] == 50
            assert (cache.holding, pool.holding) == (0, 20)

            # Trim targets named consumers only; the pool is untouched.
            cache.holding = 40
            resp = await client.post(
                "/cache/trim",
                json={"device": "ram", "consumers": ["cache"]},
            )
            body = await resp.json()
            assert body["freedBytes"] == 40
            assert (cache.holding, pool.holding) == (0, 20)

            # Bytes omitted means full maintenance: everything sheddable goes.
            cache.holding = 10
            resp = await client.post("/cache/trim", json={"device": "ram"})
            body = await resp.json()
            assert body["freedBytes"] == 30
            assert (cache.holding, pool.holding) == (0, 0)
        finally:
            await client.close()

    run_scenario(scenario())


def test_memory_free_requires_and_preserves_paused_idle_queue() -> None:
    async def scenario() -> None:
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def full_free(request_id: str) -> list[dict[str, object]]:
            assert request_id == "maintenance-1"
            entered.set()
            await finish.wait()
            return [
                {
                    "worker": "models-a",
                    "workerInstance": "instance-a",
                    "deviceMap": {"mapping": {"cuda:0": "cuda:1"}, "qualifier": None},
                    "status": "complete",
                    "consumers": [
                        {"consumer": "models", "status": "complete"},
                        {"consumer": "zero-cost", "status": "complete"},
                    ],
                },
                {
                    "worker": "models-b",
                    "workerInstance": "instance-b",
                    "deviceMap": {"mapping": {}, "qualifier": "cpu"},
                    "status": "complete",
                    "consumers": [
                        {"consumer": "models", "status": "complete"},
                        {"consumer": "zero-cost", "status": "complete"},
                    ],
                },
            ]

        app = create_app(make_engine, SCHEMAS, full_free=full_free)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.post("/memory/free", json={"requestId": "maintenance-1"})
            assert response.status == 409
            assert (await response.json())["queuePaused"] is False

            assert (await client.post("/api/queue/pause")).status == 200
            operation = asyncio.create_task(
                client.post("/memory/free", json={"requestId": "maintenance-1"})
            )
            await entered.wait()
            assert (await client.post("/api/queue/resume")).status == 409
            duplicate = await client.post(
                "/memory/free", json={"requestId": "maintenance-duplicate"}
            )
            assert duplicate.status == 409
            finish.set()

            response = await operation
            assert response.status == 200
            body = await response.json()
            assert body["requestId"] == "maintenance-1"
            assert body["completed"] is True
            assert body["queuePaused"] is True
            assert len(body["workers"]) == 2
            assert body["workers"][0]["deviceMap"]["mapping"] == {"cuda:0": "cuda:1"}
            assert app[STATE_KEY].queue.paused
            assert (await client.post("/api/queue/resume")).status == 200
        finally:
            await client.close()

    run_scenario(scenario())


def test_memory_free_reports_incomplete_participant_and_validates_nonce() -> None:
    async def scenario() -> None:
        async def full_free(_request_id: str) -> list[dict[str, object]]:
            return [
                {
                    "worker": "models",
                    "workerInstance": "instance-a",
                    "deviceMap": {"mapping": {}, "qualifier": None},
                    "status": "unsupported",
                    "consumers": [{"consumer": "legacy-cache", "status": "unsupported"}],
                }
            ]

        app = create_app(make_engine, SCHEMAS, full_free=full_free)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            assert (await client.post("/api/queue/pause")).status == 200
            for body in ({}, {"requestId": ""}, {"requestId": 1}):
                assert (await client.post("/memory/free", json=body)).status == 400
            response = await client.post("/memory/free", json={"requestId": "maintenance-2"})
            assert response.status == 200
            body = await response.json()
            assert body["completed"] is False
            assert body["queuePaused"] is True
            assert body["workers"][0]["status"] == "unsupported"
        finally:
            await client.close()

    run_scenario(scenario())


def test_memory_free_refuses_running_queue_without_cancelling_job() -> None:
    async def scenario() -> None:
        reset_sleeper()
        called = False

        async def full_free(_request_id: str) -> list[dict[str, object]]:
            nonlocal called
            called = True
            return []

        app = create_app(make_engine, SCHEMAS, full_free=full_free)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            graph = Graph(nodes={"n": GraphNode("test.sleeper", {"tag": "x"})})
            assert (await client.post("/api/jobs", json=submit_body(graph, ["n"]))).status == 202
            await Sleeper.entered.wait()
            assert (await client.post("/api/queue/pause")).status == 200
            response = await client.post("/memory/free", json={"requestId": "while-running"})
            assert response.status == 409
            assert called is False
            assert (await response.json())["queuePaused"] is True
            assert (await (await client.get("/api/jobs/c1/j1")).json())["state"] == "running"
            Sleeper.gate.set()
            async with asyncio.timeout(5):
                while (await (await client.get("/api/jobs/c1/j1")).json())["state"] != "completed":
                    await asyncio.sleep(0.01)
            assert app[STATE_KEY].queue.paused
        finally:
            Sleeper.gate.set()
            await client.close()

    run_scenario(scenario())


# -- consumer detail contract over the wire (DESIGN 3.10 observability) --------


class DetailedPool(TrimmableCache):
    """A consumer that also names what it holds: items with stable IDs."""

    def __init__(self, device: str, models: dict[str, int]) -> None:
        super().__init__(device, sum(models.values()))
        self.models = dict(models)

    async def shed(self, pressure: PressureSignal) -> int:
        if pressure.items is None:
            return await super().shed(pressure)
        freed = 0
        for item_id in pressure.items:
            nbytes = self.models.pop(item_id, 0)
            freed += nbytes
            self.holding -= nbytes
        return freed

    def details(self) -> list[ConsumerItem]:
        return [
            ConsumerItem(
                item_id=item_id,
                display_name=f"checkpoint {item_id}.safetensors",
                bytes_by_residency={self.device: nbytes},
                pages=PageMap(page_bytes=32, flags=(1, 1, 0)),
            )
            for item_id, nbytes in sorted(self.models.items())
        ]


def test_trim_items_unloads_one_model_by_stable_id() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"vram:cuda:0": 100})
        pool = DetailedPool("vram:cuda:0", {"ckpt-a": 40, "ckpt-b": 30})
        governor.register_shedder(pool, name="models")
        client = await make_governed_client(governor)
        try:
            # "Unload ckpt-a", as a frontend button would express it.
            resp = await client.post(
                "/cache/trim",
                json={
                    "device": "vram:cuda:0",
                    "consumers": ["models"],
                    "items": ["ckpt-a"],
                },
            )
            assert resp.status == 200
            assert (await resp.json())["freedBytes"] == 40
            assert set(pool.models) == {"ckpt-b"}
        finally:
            await client.close()

    run_scenario(scenario())


# -- frozen-run value peeking (/api/values, DESIGN 3.5) -------------------------


class CurveOutput(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.curve_output",
            body=(
                Input("oversized", TypeExpr.concrete("BOOLEAN"), default=False),
                Output("curve", TypeExpr.concrete(CURVE_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, oversized: bool = False) -> Mapping[str, object]:
        return cls.outputs(
            curve=Curve(
                tuple((float(index), float(index)) for index in range(4097))
                if oversized
                else ((0.0, 0.125), (1.25, 0.875), (4.0, 0.25)),
                "monotone_cubic",
            )
        )


VALUES_NODES: list[type[Node]] = NODES + SCAFFOLD_NODES + [CurveOutput]
VALUES_SCHEMAS = build_schemas(VALUES_NODES)


async def make_values_client(cache_entries: int = 1024) -> TestClient:
    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_scaffold_types(registry)
        register_curve_type(registry)
        return Engine(
            schemas=VALUES_SCHEMAS,
            registry=registry,
            worker=InProcessWorker(build_node_types(VALUES_NODES), registry),
            cache=MemoryLRUCache(max_entries=cache_entries),
            on_event=on_event,
        )

    app = create_app(
        factory,
        VALUES_SCHEMAS,
        choices=scaffold_choices(),
        lazy_choices=scaffold_lazy_choices(),
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


async def finish_job(
    client: TestClient, graph: Graph, targets: list[str], job_id: str = "j1"
) -> Any:
    resp = await client.post("/api/jobs", json=submit_body(graph, targets, jobId=job_id))
    assert resp.status == 202
    async with asyncio.timeout(5):
        while True:
            status = await (await client.get(f"/api/jobs/c1/{job_id}")).json()
            if status["state"] in ("completed", "failed", "cancelled"):
                assert status["state"] == "completed"
                return status
            await asyncio.sleep(0.01)


def values_url(node_id: str, output_id: str = "out", job_id: str = "j1", **extra: str) -> str:
    params = {
        "clientId": "c1",
        "jobId": job_id,
        "nodeId": node_id,
        "outputId": output_id,
        **extra,
    }
    return "/api/values?" + "&".join(f"{k}={v}" for k, v in params.items())


def test_values_endpoint_serves_target_and_intermediate() -> None:
    """Lookup authority is execution-scoped identity: targets resolve from
    the retained job result, intermediates through the exact cache key the
    run's own events reported."""

    async def scenario() -> None:
        client = await make_values_client()
        try:
            await finish_job(client, echo_graph(), ["s"])
            resp = await client.get(values_url("s"))
            assert resp.status == 200
            data = await resp.json()
            assert data["available"] is True
            assert data["descriptor"]["typeId"] == "STRING"
            assert data["descriptor"]["value"] == "HELLO"
            assert data["descriptor"]["fingerprint"]
            assert data["renditions"] == [
                {"kind": "text", "mime": "text/plain", "default": True, "cacheKey": "text"}
            ]
            text = await client.get(values_url("s", rendition="text"))
            assert text.status == 200
            assert text.content_type == "text/plain"
            assert await text.text() == "HELLO"

            resp = await client.get(values_url("e"))  # intermediate, retained
            data = await resp.json()
            assert (resp.status, data["available"]) == (200, True)
            assert data["descriptor"]["value"] == "hello"
            text = await client.get(values_url("e", rendition="default"))
            assert text.status == 200
            assert await text.text() == "hello"
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_reports_eviction_never_substitutes() -> None:
    """An evicted intermediate is a structured refusal (410), never a
    silently different value - peek's whole safety story."""

    async def scenario() -> None:
        client = await make_values_client(cache_entries=1)
        try:
            await finish_job(client, echo_graph(), ["s"])
            # "s" evicted "e" from the single-entry cache; the target output
            # itself is retained on the job result regardless.
            resp = await client.get(values_url("e"))
            data = await resp.json()
            assert (resp.status, data["available"]) == (410, False)
            assert data["reason"] == "evicted"

            resp = await client.get(values_url("s"))
            assert (await resp.json())["descriptor"]["value"] == "HELLO"
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_identity_refusals() -> None:
    async def scenario() -> None:
        client = await make_values_client()
        try:
            await finish_job(client, echo_graph(), ["s"])

            resp = await client.get(values_url("s", job_id="nope"))
            assert (resp.status, (await resp.json())["reason"]) == (404, "unknown-job")

            resp = await client.get(values_url("s", output_id="nope"))
            assert (resp.status, (await resp.json())["reason"]) == (
                404,
                "unknown-output",
            )

            resp = await client.get(values_url("ghost"))
            assert (resp.status, (await resp.json())["reason"]) == (404, "not-retained")

            resp = await client.get("/api/values?clientId=c1&jobId=j1")
            assert resp.status == 400  # missing nodeId/outputId

            resp = await client.get(values_url("s", element="0"))
            assert (resp.status, (await resp.json())["reason"]) == (404, "bad-element")

            resp = await client.get(values_url("s", element="zero"))
            assert resp.status == 400
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_refuses_running_job() -> None:
    """Frozen-view contract: values are served once the job is terminal;
    live values ride the event stream."""

    async def scenario() -> None:
        reset_sleeper()
        client = await make_values_client()
        try:
            graph = Graph(nodes={"n": GraphNode("test.sleeper", {"tag": "x"})})
            resp = await client.post("/api/jobs", json=submit_body(graph, ["n"]))
            assert resp.status == 202
            await Sleeper.entered.wait()
            resp = await client.get(values_url("n"))
            data = await resp.json()
            assert (resp.status, data["reason"]) == (409, "not-complete")
            Sleeper.gate.set()
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_element_traversal() -> None:
    async def scenario() -> None:
        client = await make_values_client()
        try:
            graph = Graph(nodes={"sp": GraphNode("test.splitter", {"text": "a b c"})})
            await finish_job(client, graph, ["sp"])

            resp = await client.get(values_url("sp", output_id="words", element="1"))
            data = await resp.json()
            assert data["descriptor"]["typeId"] == "STRING"
            assert data["descriptor"]["value"] == "b"

            resp = await client.get(values_url("sp", output_id="words", element="5"))
            data = await resp.json()
            assert (resp.status, data["reason"]) == (404, "bad-element")
            assert "length 3" in data["error"]
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_file3d_manifest_preserves_named_asset_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import (
        AssetRef,
        AssetVault,
        LibraryStore,
        digest_bytes,
        register_file3d_types,
    )
    from dinkster_server import ServerLibrary

    vault = AssetVault(tmp_path / "vault")
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault.root))
    refs = []
    for data, name in ((b'{"asset":{"version":"2.0"}}', "scene.gltf"), (b"\x01\xfe", "a.bin")):
        digest = digest_bytes(data)
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        refs.append(AssetRef(digest, name, len(data), resolver=vault))
    expected = {
        "format": "gltf",
        "source": refs[0].to_wire(),
        "resources": {"nested/a.bin": refs[1].to_wire()},
    }

    class Model(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.model",
                body=(Output("file", TypeExpr.concrete("FILE_3D_GLTF")),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(file=expected)

    schemas = build_schemas([Model])

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_file3d_types(registry, vault)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types([Model]), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        library = ServerLibrary(vault, LibraryStore(tmp_path / "library"))
        for ref in refs:
            library.store.grant_asset("local", ref.digest, ref.local_path())
        client = TestClient(TestServer(create_app(factory, schemas, library=library)))
        await client.start_server()
        try:
            await finish_job(client, Graph(nodes={"model": GraphNode("test.model", {})}), ["model"])
            url = values_url("model", output_id="file")
            response = await client.get(url)
            discovery = await response.json()
            assert response.status == 200
            assert "value" not in discovery["descriptor"]
            assert discovery["renditions"] == [
                {
                    "kind": "manifest",
                    "mime": "application/json",
                    "default": True,
                    "cacheKey": "manifest",
                }
            ]
            response = await client.get(url + "&rendition=manifest")
            assert response.status == 200
            assert response.content_type == "application/json"
            assert await response.json() == expected
            response = await client.get(
                url.replace("jobId=j1", "jobId=absent") + "&rendition=manifest"
            )
            assert response.status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_curve_points_rendition_is_authoritative_and_bounded() -> None:
    async def scenario() -> None:
        client = await make_values_client()
        try:
            graph = Graph(nodes={"curve": GraphNode("test.curve_output", {})})
            status = await finish_job(client, graph, ["curve"])
            descriptor = status["outputs"]["curve"]["curve"]
            assert set(descriptor) == {"typeId", "fingerprint", "meta"}
            assert descriptor["typeId"] == CURVE_TYPE
            assert descriptor["meta"] == {"pointCount": 3, "start": 0.0, "end": 4.0}

            url = values_url("curve", output_id="curve")
            response = await client.get(url)
            discovery = await response.json()
            assert discovery["descriptor"] == descriptor
            assert discovery["renditions"] == [
                {
                    "kind": "curve-points",
                    "mime": "application/json",
                    "default": True,
                    "cacheKey": "curve-points",
                    "limits": {"points": 4096},
                }
            ]

            response = await client.get(url + "&rendition=curve-points")
            assert response.status == 200
            assert response.headers["Content-Type"] == "application/json"
            assert await response.json() == {
                "interpolation": "monotone_cubic",
                "points": [
                    {"position": 0.0, "value": 0.125},
                    {"position": 1.25, "value": 0.875},
                    {"position": 4.0, "value": 0.25},
                ],
            }

            await finish_job(
                client,
                Graph(nodes={"curve": GraphNode("test.curve_output", {"oversized": True})}),
                ["curve"],
                job_id="oversized",
            )
            response = await client.get(
                values_url("curve", output_id="curve", job_id="oversized", rendition="curve-points")
            )
            refusal = await response.json()
            assert (response.status, refusal["available"], refusal["reason"]) == (
                404,
                False,
                "rendition_unavailable",
            )
            assert "preview exceeds 4096" in refusal["error"]
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_image_png_rendition() -> None:
    """Rich types return negotiated browser-renderable bytes: renditions are
    declared in the descriptor response, fetched by kind, and cached by the
    fingerprint-derived ETag (identity looks up, fingerprint validates)."""

    async def scenario() -> None:
        client = await make_values_client()
        try:
            graph = Graph(nodes={"g": GraphNode("dev.image.gradient", {"width": 4, "height": 2})})
            await finish_job(client, graph, ["g"])
            url = values_url("g", output_id="image")

            resp = await client.get(url)
            data = await resp.json()
            assert data["descriptor"]["typeId"] == "dev.image"
            assert "value" not in data["descriptor"]  # tensors never inline
            assert data["renditions"] == [
                {
                    "kind": "png",
                    "mime": "image/png",
                    "default": True,
                    "cacheKey": f"png/{PNG_CONTAINER_VERSION}",
                }
            ]

            legacy_url = url + "&rendition=png"
            immutable_url = url + f"&rendition=png/{PNG_CONTAINER_VERSION}"
            assert immutable_url != legacy_url
            resp = await client.get(immutable_url)
            assert resp.status == 200
            assert resp.headers["Content-Type"] == "image/png"
            assert resp.headers["Cache-Control"] == "private, max-age=31536000, immutable"
            assert resp.headers["X-Dinkster-Type-Id"] == "dev.image"
            assert resp.headers["X-Dinkster-Rendition"] == "png"
            etag = resp.headers["ETag"]
            assert resp.headers["X-Dinkster-Fingerprint"] in etag
            legacy_etag = f'"{resp.headers["X-Dinkster-Fingerprint"]}/png"'
            assert etag != legacy_etag
            body = await resp.read()
            assert body[:8] == b"\x89PNG\r\n\x1a\n"

            # The unversioned compatibility URL always revalidates.
            resp = await client.get(legacy_url, headers={"If-None-Match": legacy_etag})
            assert resp.status == 200
            assert resp.headers["Cache-Control"] == "private, no-cache"
            assert resp.headers["ETag"] == etag
            assert await resp.read() == body
            resp = await client.get(legacy_url, headers={"If-None-Match": etag})
            assert resp.status == 304
            assert resp.headers["Cache-Control"] == "private, no-cache"

            # "default" remains a revalidating compatibility alias.
            resp = await client.get(url + "&rendition=default")
            assert resp.headers["X-Dinkster-Rendition"] == "png"
            assert resp.headers["Cache-Control"] == "private, no-cache"
            resp = await client.get(immutable_url, headers={"If-None-Match": etag})
            assert resp.status == 304

            resp = await client.get(url + "&rendition=png/unknown")
            assert resp.status == 406

            resp = await client.get(url + "&rendition=bogus")
            data = await resp.json()
            assert (resp.status, data["reason"]) == (406, "no-rendition")
            assert data["renditions"] == ["png"]
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_image_batch_selects_exact_pixels_without_changing_source() -> None:
    import io

    import numpy as np
    from dinkster_inference_wire import register_inference_types
    from dinkster_values import IMAGE_TYPE, encode_image_array
    from PIL import Image

    colors = ((17, 34, 51), (68, 85, 102), (119, 136, 153))
    pixels = np.zeros((3, 2, 4, 3), dtype=np.float32)
    for index, color in enumerate(colors):
        pixels[index] = np.array(color, dtype=np.float32) / 255
    source = encode_image_array(pixels)

    class Pictures(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.pictures",
                body=(
                    Output("batch", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("single", TypeExpr.concrete(IMAGE_TYPE)),
                ),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(batch=pixels, single=pixels[1])

    nodes: list[type[Node]] = [Pictures]
    schemas = build_schemas(nodes)

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_inference_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        client = TestClient(TestServer(create_app(factory, schemas)))
        await client.start_server()
        try:
            await finish_job(
                client, Graph(nodes={"pictures": GraphNode("test.pictures", {})}), ["pictures"]
            )
            url = values_url("pictures", output_id="batch")
            discovery = await (await client.get(url)).json()
            png = next(item for item in discovery["renditions"] if item["kind"] == "png")
            assert "batch" in png["parameters"]
            rendition_url = url + "&rendition=" + png["cacheKey"]
            bodies: list[bytes] = []
            etags: list[str] = []
            for index, color in enumerate(colors):
                response = await client.get(rendition_url + f"&batch={index}")
                assert response.status == 200
                body = await response.read()
                with Image.open(io.BytesIO(body)) as image:
                    assert image.size == (4, 2)
                    assert image.convert("RGB").tobytes() == bytes(color) * 8
                bodies.append(body)
                etags.append(response.headers["ETag"])
            assert len(set(etags)) == 3
            response = await client.get(rendition_url)
            assert await response.read() == bodies[0]
            response = await client.get(rendition_url + "&batch=02")
            assert response.headers["ETag"] == etags[2]
            assert await response.read() == bodies[2]
            response = await client.get(
                rendition_url + "&batch=1", headers={"If-None-Match": etags[0]}
            )
            assert response.status == 200
            assert await response.read() == bodies[1]
            response = await client.get(
                rendition_url + "&batch=1", headers={"If-None-Match": etags[1]}
            )
            assert response.status == 304
            single_url = values_url("pictures", output_id="single") + "&rendition=png"
            response = await client.get(single_url)
            assert response.status == 200
            assert await response.read() == bodies[1]
            for invalid in ("-1", "3", "1.5", "x", "1" * 5000):
                response = await client.get(rendition_url + "&batch=" + invalid)
                assert response.status == 400
                assert (await response.json())["reason"] == "invalid_rendition_request"
            response = await client.get(single_url + "&batch=1")
            assert response.status == 400
            response = await client.get(
                values_url("pictures", output_id="missing") + "&rendition=png&batch=0"
            )
            assert response.status == 404
            assert (await response.json())["reason"] == "unknown-output"
            assert encode_image_array(pixels) == source
            assert (await (await client.get(url)).json())["descriptor"] == discovery["descriptor"]
        finally:
            await client.close()

    run_scenario(scenario())


def test_values_endpoint_av_renditions_share_discovery_and_response_mime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """AV discovery and bytes resolve MIME from the same value metadata."""
    import struct

    import numpy as np
    from dinkster_api.v1 import (
        AUDIO_TYPE,
        VIDEO_TYPE,
        register_audio_value_type,
        register_video_value_type,
    )

    from tests.test_video_probe import _encode

    mp4 = _encode("mp4", "libx264", "yuv420p")
    webm = _encode("webm", "libvpx-vp9", "yuv420p")
    waveform = np.array([[[-1.0, 0.0, 1.0]]], dtype=np.float32)

    class AVOutputs(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.av_outputs",
                body=(
                    Output("audio", TypeExpr.concrete(AUDIO_TYPE), preview=True),
                    Output("mp4", TypeExpr.concrete(VIDEO_TYPE), preview=True),
                    Output("webm", TypeExpr.concrete(VIDEO_TYPE), preview=True),
                ),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(
                audio={"waveform": waveform, "sample_rate": 8_000},
                mp4={"container": "mp4", "bytes": mp4},
                webm={"container": "webm", "bytes": webm},
            )

    nodes: list[type[Node]] = [AVOutputs]
    schemas = build_schemas(nodes)
    expected_registry = TypeRegistry()
    register_core_types(expected_registry)
    register_audio_value_type(expected_registry, AUDIO_TYPE)
    register_video_value_type(expected_registry, VIDEO_TYPE)
    expected_fingerprints = {
        "audio": expected_registry.wrap(
            AUDIO_TYPE, {"waveform": waveform, "sample_rate": 8_000}
        ).fingerprint,
        "mp4": expected_registry.wrap(VIDEO_TYPE, {"container": "mp4", "bytes": mp4}).fingerprint,
        "webm": expected_registry.wrap(
            VIDEO_TYPE, {"container": "webm", "bytes": webm}
        ).fingerprint,
    }

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_audio_value_type(registry, AUDIO_TYPE)
        register_video_value_type(registry, VIDEO_TYPE)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        import dinkster_video_runtime.renditions as video_renditions
        from dinkster_server.execution_journal import ExecutionJournal
        from dinkster_server.journal import JournalStore
        from dinkster_values import RenditionUnavailable

        reason = "video cannot be represented by the browser preview codec"

        def refuse_preview(_value: object) -> bytes:
            raise RenditionUnavailable(reason)

        monkeypatch.setattr(video_renditions, "render_preview", refuse_preview)
        journal = ExecutionJournal(JournalStore(tmp_path / "execution.sqlite"), flush_interval=0.01)
        client = TestClient(TestServer(create_app(factory, schemas, execution_journal=journal)))
        await client.start_server()
        try:
            job = await finish_job(
                client, Graph(nodes={"av": GraphNode("test.av_outputs", {})}), ["av"]
            )
            cases = (
                ("audio", "wav", "audio/wav", None),
                ("mp4", "original", "video/mp4", mp4),
                ("webm", "original", "video/webm", webm),
            )
            for output_id, kind, mime, expected_body in cases:
                url = values_url("av", output_id=output_id)
                discovery = await (await client.get(url)).json()
                assert discovery["descriptor"]["fingerprint"] == expected_fingerprints[output_id]
                expected_renditions = [
                    {"kind": kind, "mime": mime, "default": True, "cacheKey": kind}
                ]
                if output_id == "audio":
                    expected_renditions.extend(
                        [
                            {
                                "kind": "waveform",
                                "mime": "image/png",
                                "default": False,
                                "cacheKey": "waveform/rgba-v1",
                                "version": "rgba-v1",
                                "parameters": ["batch", "waveform"],
                                "defaults": {"batch": "0"},
                                "limits": {"width": 2048, "height": 512, "pixels": 262144},
                            },
                            {
                                "kind": "window",
                                "mime": "audio/wav",
                                "default": False,
                                "cacheKey": "window/pcm16-v1",
                                "version": "pcm16-v1",
                                "parameters": ["batch", "window"],
                                "defaults": {"batch": "0"},
                                "limits": {"durationSeconds": 30, "sampleValues": 8388608},
                            },
                        ]
                    )
                if output_id == "audio":
                    assert discovery["renditions"] == expected_renditions
                else:
                    assert expected_renditions[0] in discovery["renditions"]

                response = await client.get(url + "&rendition=default")
                assert response.status == 200
                assert response.headers["Content-Type"] == mime
                assert (
                    response.headers["X-Dinkster-Fingerprint"] == expected_fingerprints[output_id]
                )
                assert response.headers["ETag"] == (f'"{expected_fingerprints[output_id]}/{kind}"')
                body = await response.read()
                if expected_body is None:
                    assert body[:12] == b"RIFF" + struct.pack("<I", 42) + b"WAVE"
                    assert struct.unpack("<3h", body[44:]) == (-32768, 0, 32767)
                else:
                    assert body == expected_body
                    frame_info = next(
                        item for item in discovery["renditions"] if item["kind"] == "frame"
                    )
                    response = await client.get(
                        url + f"&rendition={frame_info['cacheKey']}&frame=1"
                    )
                    assert response.status == 200
                    assert response.headers["X-Dinkster-Frame-Index"] == "1"
                    assert float(response.headers["X-Dinkster-Frame-Time"]) > 0
                    assert (await response.read()).startswith(b"\x89PNG\r\n\x1a\n")

            audio_url = values_url("av", output_id="audio")
            response = await client.get(
                audio_url + "&rendition=waveform/rgba-v1&batch=0&waveform=3x5"
            )
            assert response.status == 200
            assert response.headers["Content-Type"] == "image/png"
            assert response.headers["Cache-Control"] == "private, max-age=31536000, immutable"
            waveform_etag = response.headers["ETag"]
            assert waveform_etag == (
                f'"{expected_fingerprints["audio"]}/waveform/rgba-v1?batch=0&waveform=3x5"'
            )
            assert (await response.read()).startswith(b"\x89PNG\r\n\x1a\n")

            response = await client.get(audio_url + "&rendition=waveform&waveform=3x5")
            assert response.status == 200
            assert response.headers["Cache-Control"] == "private, no-cache"
            assert response.headers["ETag"] == waveform_etag

            response = await client.get(
                audio_url + "&rendition=waveform/rgba-v1&batch=00&waveform=3x5",
                headers={"If-None-Match": waveform_etag},
            )
            assert response.status == 304
            assert response.headers["ETag"] == waveform_etag

            response = await client.get(
                audio_url + "&rendition=window/pcm16-v1&batch=0&window=0,0.00025"
            )
            assert response.status == 200
            assert response.headers["Content-Type"] == "audio/wav"
            assert response.headers["Cache-Control"] == "private, max-age=31536000, immutable"
            assert response.headers["ETag"] == (
                f'"{expected_fingerprints["audio"]}/window/pcm16-v1?batch=0&window=0%2C0.00025"'
            )
            assert struct.unpack("<2h", (await response.read())[44:]) == (-32768, 0)

            for query in (
                "&rendition=waveform&waveform=3x5&waveform=4x5",
                "&rendition=waveform&window=0,1&waveform=3x5",
                "&rendition=waveform&batch=1&waveform=3x5",
                "&rendition=window&batch=0",
                f"&rendition=waveform&waveform={'1' * 5000}x1",
                f"&rendition=waveform&batch={'1' * 5000}&waveform=3x5",
                f"&rendition=window&window=0,{'1' * 5000}",
            ):
                response = await client.get(audio_url + query)
                data = await response.json()
                assert response.status == 400
                assert response.headers["Content-Type"].startswith("application/problem+json")
                assert data["reason"] == "invalid_rendition_request"

            import dinkster_values.audio_codec as codec
            from dinkster_values import RenditionUnavailable

            class UnavailableReader:
                def __init__(self, _obj: object) -> None:
                    pass

                def __enter__(self) -> UnavailableReader:
                    raise RenditionUnavailable("audio source is unavailable")

                def __exit__(self, *args: object) -> None:
                    pass

            monkeypatch.setattr(codec, "AudioWindowReader", UnavailableReader)
            response = await client.get(audio_url + "&rendition=waveform&waveform=3x5")
            data = await response.json()
            assert response.status == 404
            assert response.headers["Content-Type"].startswith("application/problem+json")
            assert data["reason"] == "rendition_unavailable"

            response = await client.get(values_url("av", output_id="mp4") + "&rendition=preview")
            assert response.status == 404
            assert (await response.json())["error"] == reason
            async with asyncio.timeout(5):
                while True:
                    response = await client.get(f"/api/runs/{job['jobRef']}/journal?scope=local")
                    records = (await response.json())["records"]
                    logs = [record["payload"] for record in records if record["name"] == "log"]
                    if any(reason in log["data"]["message"] for log in logs):
                        break
                    await asyncio.sleep(0.01)
            refusal = next(log for log in logs if reason in log["data"]["message"])
            assert refusal["nodeId"] == "av"
            assert "mp4" in refusal["data"]["message"]
            assert refusal["data"]["level"] == "info"
            assert refusal["data"]["logOnly"] is True
            assert (
                next(record for record in records if record["payload"] == refusal)["durable"]
                is True
            )
        finally:
            await client.close()

    run_scenario(scenario())


def test_compat_save_target_reaches_execution_with_default_and_explicit_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The asset registry must wrap the SAVE_TARGET literal before a
    job reaches its worker. Both its advertised default and an
    explicit graph value arrive as validated SaveTarget values and produce
    digest-addressed asset receipts."""
    from dinkster_assets import (
        ASSET_TYPE,
        SAVE_TARGET_TYPE,
        AssetError,
        AssetWriter,
        MountSnapshotWriter,
        SaveTarget,
        digest_bytes,
        register_asset_type,
        register_save_target_type,
        resolver_from_env,
    )

    output_root = tmp_path / "output"
    output_root.mkdir()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [
                    {
                        "id": "comfy-output",
                        "root": str(output_root),
                        "mode": "readwrite",
                    }
                ]
            }
        ),
        "utf-8",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))

    save_target = TypeExpr.concrete(SAVE_TARGET_TYPE)

    class StringPrimitive(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="dinkster.string",
                body=(
                    Input("value", TypeExpr.concrete("STRING")),
                    Output("value", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, *, value: str) -> Mapping[str, object]:
            return cls.outputs(value=value)

    class SetSaveTargetPrefix(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="dinkster.set_save_target_prefix",
                body=(
                    Input("target", save_target),
                    Input("prefix", TypeExpr.concrete("STRING")),
                    Output("save_target", save_target),
                ),
            )

        @classmethod
        def execute(cls, *, target: SaveTarget, prefix: str) -> Mapping[str, object]:
            return cls.outputs(save_target=SaveTarget(mount=target.mount, prefix=prefix))

    class CompatSave(Node):
        seen: list[SaveTarget] = []

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="dinkster.save_image",
                body=(
                    Input(
                        "target",
                        save_target,
                        required=False,
                        default={"mount": "comfy-output", "prefix": "ComfyUI"},
                    ),
                    Output("receipt", TypeExpr.concrete(ASSET_TYPE)),
                ),
                idempotent=False,
                output_node=True,
            )

        @classmethod
        async def execute(cls, *, target: SaveTarget) -> Mapping[str, object]:
            if not isinstance(target, SaveTarget):
                raise AssetError("save target input must be a SaveTarget")
            receipt = AssetWriter(MountSnapshotWriter(snapshot)).save_bytes(
                target,
                f"saved:{target.prefix}".encode(),
                suffix=".bin",
                media_type="application/octet-stream",
            )
            cls.seen.append(target)
            return cls.outputs(receipt=receipt)

    nodes: list[type[Node]] = [StringPrimitive, SetSaveTargetPrefix, CompatSave]
    schemas = build_schemas(nodes)

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, resolver_from_env())
        register_save_target_type(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(
                build_node_types(nodes),
                registry,
            ),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        app = create_app(factory, schemas)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            default_graph = Graph(nodes={"s": GraphNode("dinkster.save_image", {})})
            default_status = await finish_job(client, default_graph, ["s"])
            default_meta = default_status["outputs"]["s"]["receipt"]["meta"]
            default_payload = b"saved:ComfyUI"
            assert default_meta["digest"] == digest_bytes(default_payload)
            assert default_meta["virtualPath"].endswith("/ComfyUI_00001.bin")
            assert (output_root / "ComfyUI_00001.bin").read_bytes() == default_payload

            explicit = {"mount": "comfy-output", "prefix": "renders/scene"}
            explicit_graph = Graph(
                nodes={"s": GraphNode("dinkster.save_image", {"target": explicit})}
            )
            explicit_status = await finish_job(client, explicit_graph, ["s"], job_id="j2")
            explicit_meta = explicit_status["outputs"]["s"]["receipt"]["meta"]
            explicit_payload = b"saved:renders/scene"
            assert explicit_meta["digest"] == digest_bytes(explicit_payload)
            assert explicit_meta["virtualPath"].endswith("/renders/scene_00001.bin")
            assert (output_root / "renders" / "scene_00001.bin").read_bytes() == (explicit_payload)

            computed_graph = Graph(
                nodes={
                    "p": GraphNode("dinkster.string", {"value": "computed/live-scene"}),
                    "t": GraphNode(
                        "dinkster.set_save_target_prefix",
                        {
                            "target": {
                                "mount": "comfy-output",
                                "prefix": "manual/fallback",
                            },
                            "prefix": Link("p", "value"),
                        },
                    ),
                    "s": GraphNode(
                        "dinkster.save_image",
                        {"target": Link("t", "save_target")},
                    ),
                }
            )
            computed_status = await finish_job(client, computed_graph, ["s"], job_id="j3")
            computed_meta = computed_status["outputs"]["s"]["receipt"]["meta"]
            computed_payload = b"saved:computed/live-scene"
            assert computed_meta["digest"] == digest_bytes(computed_payload)
            assert computed_meta["virtualPath"].endswith("/computed/live-scene_00001.bin")
            assert (
                output_root / "computed" / "live-scene_00001.bin"
            ).read_bytes() == computed_payload

            raw_string_graph = Graph(
                nodes={
                    "p": GraphNode("dinkster.string", {"value": "raw/string"}),
                    "s": GraphNode("dinkster.save_image", {"target": Link("p", "value")}),
                }
            )
            response = await client.post(
                "/api/jobs",
                json=submit_body(raw_string_graph, ["s"], jobId="j4"),
            )
            assert response.status == 202
            raw_status = await poll_job(client, "j4")
            assert raw_status["state"] == "failed"
            assert "must be a SaveTarget" in json.dumps(raw_status)

            snapshot.write_text(
                json.dumps(
                    {
                        "mounts": [
                            {
                                "id": "comfy-output",
                                "root": str(output_root),
                                "mode": "read",
                            }
                        ]
                    }
                ),
                "utf-8",
            )
            response = await client.post(
                "/api/jobs",
                json=submit_body(computed_graph, ["s"], jobId="j5"),
            )
            assert response.status == 202
            read_only_status = await poll_job(client, "j5")
            assert read_only_status["state"] == "failed"
            assert "read-only" in json.dumps(read_only_status)

            unknown_mount_graph = Graph(
                nodes={
                    "p": GraphNode("dinkster.string", {"value": "computed/unknown"}),
                    "t": GraphNode(
                        "dinkster.set_save_target_prefix",
                        {
                            "target": {
                                "mount": "missing-output",
                                "prefix": "manual/fallback",
                            },
                            "prefix": Link("p", "value"),
                        },
                    ),
                    "s": GraphNode(
                        "dinkster.save_image",
                        {"target": Link("t", "save_target")},
                    ),
                }
            )
            response = await client.post(
                "/api/jobs",
                json=submit_body(unknown_mount_graph, ["s"], jobId="j6"),
            )
            assert response.status == 202
            unknown_status = await poll_job(client, "j6")
            assert unknown_status["state"] == "failed"
            assert "'missing-output' is not on this machine" in json.dumps(unknown_status)

            snapshot.write_text(json.dumps({"mounts": []}), "utf-8")
            response = await client.post(
                "/api/jobs",
                json=submit_body(computed_graph, ["s"], jobId="j7"),
            )
            assert response.status == 202
            revoked_status = await poll_job(client, "j7")
            assert revoked_status["state"] == "failed"
            assert "'comfy-output' is not on this machine" in json.dumps(revoked_status)

            assert CompatSave.seen == [
                SaveTarget(mount="comfy-output", prefix="ComfyUI"),
                SaveTarget(**explicit),
                SaveTarget(mount="comfy-output", prefix="computed/live-scene"),
            ]
        finally:
            await client.close()

    run_scenario(scenario())


# -- progressive schema announcement -------------------------------------------


def test_partner_plan_reads_fixed_selectors_and_loop_bounds_without_queuing() -> None:
    from dinkster_graph import AbsentInput
    from dinkster_schema import ComboWidget, OutputKnownValue

    combo = TypeExpr.concrete("COMBO")
    integer = TypeExpr.concrete("INT")
    model = Input("model", combo, default="first", widget=ComboWidget(options=("first", "second")))
    fixed = NodeSchema(
        "test.fixed_model",
        body=(model, Output("value", combo, known_value=OutputKnownValue("model"))),
    )
    paid = NodeSchema(
        "dinkster.remote.nanobanana.image", version=2, body=(model, Output("image", STRING))
    )
    schemas = {
        schema.node_type: schema
        for schema in (
            fixed,
            replace(fixed, node_type="test.computed_model", body=(model, Output("value", combo))),
            NodeSchema("test.computed_models", body=(Output("values", TypeExpr.list_of(combo)),)),
            NodeSchema(
                "test.three_models", body=(Output("values", TypeExpr.list_of(combo), list_count=3),)
            ),
            NodeSchema("test.continue", body=(Output("value", TypeExpr.concrete("BOOLEAN")),)),
            NodeSchema(
                "test.fixed_count",
                body=(
                    Input("count", integer, widget=NumberWidget(max=3)),
                    Output("value", integer, known_value=OutputKnownValue("count")),
                ),
            ),
            NodeSchema(
                "test.seed_count",
                body=(
                    Input("count", integer, seed=True, widget=NumberWidget(min=0, max=3, step=1)),
                    Output("value", integer, known_value=OutputKnownValue("count")),
                ),
            ),
            NodeSchema(
                "dinkster.remote.seedance.video",
                body=(model, Input("image", STRING, required=False), Output("video", STRING)),
            ),
            paid,
            *SCHEMAS.values(),
        )
    }

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(NODES), registry),
            cache=MemoryLRUCache(1 << 20),
            on_event=on_event,
        )

    def mapped(
        values: object, *, maximum: int | None = None, linked_model: bool = True
    ) -> RegionNode:
        return RegionNode(
            "map",
            Graph(
                {
                    "paid": GraphNode(
                        paid.node_type,
                        {"model": Link("$region", "model") if linked_model else "first"},
                    )
                }
            ),
            ports={"model": combo},
            inputs={"model": values},
            element_ports=("model",),
            outputs={"images": RegionOutput(Link("paid", "image"))},
            max_iterations=maximum,
        )

    known = Graph(
        {
            "fixed": GraphNode(fixed.node_type, {"model": "second"}),
            "alias": GraphNode(fixed.node_type, {"model": Link("fixed", "value")}),
            "paid": GraphNode(paid.node_type, {"model": Link("alias", "value")}),
            "computed": GraphNode("test.computed_model", {"model": "first"}),
            "unused": GraphNode(paid.node_type, {"model": Link("computed", "value")}),
        }
    )
    unknown = Graph(
        {
            "computed": GraphNode("test.computed_model", {"model": "second"}),
            "paid": GraphNode(paid.node_type, {"model": Link("computed", "value")}),
        }
    )
    nested = RegionNode(
        "while",
        Graph({"inner": mapped(["second", "first"]), "continue": GraphNode("test.continue")}),
        ports={"state": integer},
        inputs={"state": 0},
        state_ports=("state",),
        outputs={
            "state": RegionOutput(Link("$region", "state"), "state"),
            "images": RegionOutput(Link("inner", "images")),
        },
        max_iterations=3,
        continue_source=Link("continue", "value"),
    )
    cross = replace(
        mapped(["second", "first"]),
        ports={"model": combo, "other": combo},
        inputs={"model": ["second", "first"], "other": Link("models", "values")},
        element_ports=("model", "other"),
        binding="cross",
    )
    broadcast = replace(
        cross, binding="broadcast", inputs={"model": ["second", "first"], "other": ["first"] * 3}
    )
    repeat = RegionNode(
        "repeat",
        mapped([], linked_model=False).body,
        ports={"count": integer},
        inputs={"count": 10**12},
        count_port="count",
        outputs={"images": RegionOutput(Link("paid", "image"))},
    )
    selected = replace(
        repeat,
        inputs={"count": 2},
        body=Graph(
            {
                "paid": GraphNode(paid.node_type, {"model": "second"}),
                "unused": GraphNode(paid.node_type, {"model": "first"}),
            }
        ),
        outputs={
            "images": RegionOutput(Link("paid", "image"), "last"),
            "unused": RegionOutput(Link("unused", "image")),
        },
    )
    seeded = replace(
        repeat,
        inputs={"count": 2},
        body=Graph(
            {
                "seed": GraphNode("test.seed_count", {"count": 1}),
                "inner": replace(repeat, inputs={"count": Link("seed", "value")}),
            }
        ),
        outputs={"images": RegionOutput(Link("inner", "images"))},
    )
    changing_state = replace(
        nested,
        body=Graph(
            {
                "paid": GraphNode(paid.node_type, {"model": Link("$region", "a")}),
                "computed": GraphNode("test.computed_model", {"model": "second"}),
                "continue": GraphNode("test.continue"),
            }
        ),
        ports={"a": combo, "b": combo},
        inputs={"a": "first", "b": "first"},
        state_ports=("a", "b"),
        outputs={
            "a": RegionOutput(Link("$region", "b"), "state"),
            "b": RegionOutput(Link("computed", "value"), "state"),
            "images": RegionOutput(Link("paid", "image")),
        },
    )

    async def scenario() -> None:
        authenticator = StubAuthenticator(
            Principal("runner", {"local": frozenset({"jobs:submit", "jobs:read"})})
        )
        client = TestClient(
            TestServer(create_app(factory, schemas, authenticator=authenticator)),
            headers={"Authorization": "Bearer accepted"},
        )
        await client.start_server()
        try:
            cases = [
                (known, ["paid"], {"paid": ("second", 1)}, []),
                (Graph({"paid": GraphNode(paid.node_type)}), ["paid"], {"paid": ("first", 1)}, []),
                (unknown, ["paid"], {}, [("paid", "partner-executed-selector", "model")]),
                (
                    Graph({"paid": GraphNode(paid.node_type, {"model": AbsentInput()})}),
                    ["paid"],
                    {},
                    [("paid", "partner-executed-selector", "model")],
                ),
                (
                    Graph(
                        {
                            "paid": GraphNode(
                                paid.node_type,
                                {"model": "second"},
                                automatic_inputs=frozenset({"model"}),
                            )
                        }
                    ),
                    ["paid"],
                    {},
                    [("paid", "partner-executed-selector", "model")],
                ),
                (
                    Graph({"map": mapped(["second", "first"])}),
                    ["map"],
                    {"map[0]/paid": ("second", 1), "map[1]/paid": ("first", 1)},
                    [],
                ),
                (
                    Graph(
                        {
                            "already_planned": GraphNode(paid.node_type, {"model": "first"}),
                            "map": mapped(["second", "first"] * 10_000),
                        }
                    ),
                    ["already_planned", "map"],
                    {},
                    [("map", "partner-plan-too-large", "")],
                ),
                (
                    Graph({"map": mapped(["second", "first"] * 10_000, linked_model=False)}),
                    ["map"],
                    {"map[*]/paid": ("first", 20_000)},
                    [],
                ),
                (Graph({"map": mapped([])}), ["map"], {}, []),
                (
                    Graph({"map": mapped(["second", "first"], maximum=1)}),
                    ["map"],
                    {},
                    [("map", "partner-invalid-bindings", "")],
                ),
                (
                    Graph({"models": GraphNode("test.three_models"), "map": cross}),
                    ["map"],
                    {
                        f"map[{index}]/paid": ("second" if index < 3 else "first", 1)
                        for index in range(6)
                    },
                    [],
                ),
                (
                    Graph({"map": broadcast}),
                    ["map"],
                    {
                        f"map[{index}]/paid": ("second" if index == 0 else "first", 1)
                        for index in range(3)
                    },
                    [],
                ),
                (
                    Graph(
                        {
                            "models": GraphNode("test.three_models"),
                            "map": replace(cross, binding="zip"),
                        }
                    ),
                    ["map"],
                    {},
                    [("map", "partner-invalid-bindings", "")],
                ),
                (
                    Graph({"map": replace(broadcast, inputs={"model": [], "other": ["first"]})}),
                    ["map"],
                    {},
                    [("map", "partner-invalid-bindings", "")],
                ),
                (Graph({"repeat": repeat}), ["repeat"], {"repeat[*]/paid": ("first", 10**12)}, []),
                (
                    Graph({"outer": seeded}),
                    ["outer"],
                    {"outer[*]/inner[*]/paid": ("first", None)},
                    [("outer/inner", "partner-unbounded-count", "")],
                ),
                (
                    Graph(
                        {
                            "outer": replace(
                                seeded,
                                body=Graph(
                                    {
                                        **seeded.body.nodes,
                                        "seed": replace(
                                            seeded.body.nodes["seed"], fixed_seed_inputs=("count",)
                                        ),
                                    }
                                ),
                            )
                        }
                    ),
                    ["outer"],
                    {"outer[*]/inner[*]/paid": ("first", 2)},
                    [],
                ),
                (
                    Graph(
                        {
                            "count": GraphNode("test.fixed_count", {"count": 7}),
                            "repeat": replace(repeat, inputs={"count": Link("count", "value")}),
                        }
                    ),
                    ["repeat"],
                    {"repeat[*]/paid": ("first", 3)},
                    [],
                ),
                (
                    Graph(
                        {
                            "repeat": replace(
                                repeat,
                                inputs={"count": 3},
                                body=Graph(
                                    {**repeat.body.nodes, "until": GraphNode("test.continue")}
                                ),
                                until_source=Link("until", "value"),
                            )
                        }
                    ),
                    ["repeat"],
                    {"repeat[*]/paid": ("first", 3)},
                    [],
                ),
                (
                    Graph(
                        {
                            "repeat": selected,
                            "consume": GraphNode(
                                "test.splitter", {"text": Link("repeat", "images")}
                            ),
                        }
                    ),
                    ["consume"],
                    {"repeat[*]/paid": ("second", 2)},
                    [],
                ),
                (
                    Graph(
                        {
                            "models": GraphNode("test.computed_models"),
                            "map": mapped(Link("models", "values"), linked_model=False),
                        }
                    ),
                    ["map"],
                    {"map[*]/paid": ("first", None)},
                    [("map", "partner-unbounded-count", "")],
                ),
                (
                    Graph(
                        {
                            "models": GraphNode("test.computed_models"),
                            "map": mapped(Link("models", "values"), maximum=4, linked_model=False),
                        }
                    ),
                    ["map"],
                    {"map[*]/paid": ("first", 4)},
                    [],
                ),
                (
                    Graph({"outer": nested}),
                    ["outer"],
                    {
                        "outer[*]/inner[0]/paid": ("second", 3),
                        "outer[*]/inner[1]/paid": ("first", 3),
                    },
                    [],
                ),
                (
                    Graph({"outer": changing_state}),
                    ["outer"],
                    {},
                    [("outer/paid", "partner-executed-selector", "model")],
                ),
                (
                    Graph(
                        {
                            "outer": replace(
                                changing_state,
                                outputs={
                                    **changing_state.outputs,
                                    "b": RegionOutput(Link("$region", "b"), "state"),
                                },
                            )
                        }
                    ),
                    ["outer"],
                    {"outer[*]/paid": ("first", 3)},
                    [],
                ),
            ]
            for graph, targets, expected, expected_problems in cases:
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "c1",
                        "jobId": "plan",
                        "graph": graph_to_wire(graph),
                        "targets": targets,
                        "partnerPlanOnly": True,
                    },
                )
                assert response.status == 200, await response.text()
                assert response.headers["Cache-Control"] == "no-store"
                plan = await response.json()
                assert {
                    call["path"]: (call["inputs"]["model"], call["maxInvocations"])
                    for call in plan["calls"]
                } == expected, plan
                assert [
                    (problem["nodeId"], problem["code"], problem["inputId"])
                    for problem in plan["problems"]
                ] == expected_problems, plan
                assert client.app[STATE_KEY].queue.get("c1", "plan") is None

            frame = Graph(
                {
                    "image": GraphNode("test.echo", {"text": "frame"}),
                    "video": GraphNode(
                        "dinkster.remote.seedance.video",
                        {"model": "second", "image": Link("image", "out")},
                    ),
                }
            )
            body = {
                "clientId": "c1",
                "jobId": "plan",
                "graph": graph_to_wire(frame),
                "targets": ["video"],
                "partnerPlanOnly": True,
            }
            response = await client.post("/api/jobs", json=body)
            assert response.status == 200, await response.text()
            plan = await response.json()
            assert plan["calls"][0]["providedInputs"] == {"image": True}
            assert plan["problems"] == []
            for changes in ({"partnerPlanOnly": "true"}, {"acquireAssets": ["blake3:" + "a" * 64]}):
                response = await client.post("/api/jobs", json={**body, **changes})
                assert response.status == 400, await response.text()
            authenticator.principal = Principal("reader", {"local": frozenset({"jobs:read"})})
            response = await client.post("/api/jobs", json=body)
            assert response.status == 403
            assert client.app[STATE_KEY].queue.get("c1", "plan") is None
            authenticator.principal = Principal(
                "runner", {"local": frozenset({"jobs:submit", "jobs:read"})}
            )
            response = await client.post(
                "/api/jobs",
                json={
                    **body,
                    "jobId": "ordinary",
                    "graph": graph_to_wire(echo_graph("unchanged")),
                    "targets": ["s"],
                    "partnerPlanOnly": False,
                },
            )
            assert response.status == 202, await response.text()
            assert (await poll_job(client, "ordinary"))["state"] == "completed"
        finally:
            await client.close()

    run_scenario(scenario())


async def poll_job(client: TestClient, job_id: str) -> dict[str, object]:
    async with asyncio.timeout(5):
        while True:
            status = await (await client.get(f"/api/jobs/c1/{job_id}")).json()
            if status["state"] in ("completed", "failed"):
                return status
            await asyncio.sleep(0.01)
