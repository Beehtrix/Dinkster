import asyncio
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY

import pytest
from aiohttp import ClientResponse, WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_collab import SessionService, SessionStore, add_session_routes
from dinkster_library import LibraryClient
from dinkster_server.auth import (
    BROWSER_AUTH_KEY,
    CAPABILITIES,
    CompositeAuthenticator,
    DelegationStore,
    Principal,
    PrincipalPermissionStore,
    StaticBearerAuthenticator,
    TokenAuthenticator,
    add_principal_routes,
    install_auth,
    principal_for,
    resolve_scope,
)
from dinkster_store.http_endpoints import Routes, install_routes
from joserfc.jwk import OKPKey
from test_generation_api import MODEL, PROVIDER_ID, _Provider
from test_token_authenticator import (
    AUDIENCE,
    ISSUER,
    PRINCIPAL_ID,
    SCOPE,
    _claims,
    _JwksService,
    _sign,
)

from dinkster.generation_api import GenerationModel, GenerationService, add_generation_routes
from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("jwt_auth", [False, True])
@pytest.mark.parametrize("helper_backed", [False, True])
def test_delegate_ceiling_ownership_kind_revocation_and_durable_attribution(
    tmp_path: Path, jwt_auth: bool, helper_backed: bool
) -> None:
    async def scenario() -> None:
        key = OKPKey.generate_key("Ed25519")
        jwks = _JwksService(key)
        url = await jwks.start()
        user = Principal(PRINCIPAL_ID, {SCOPE: CAPABILITIES - {"principals:manage"}})
        authenticator = (
            TokenAuthenticator(url, ISSUER, AUDIENCE)
            if jwt_auth
            else CompositeAuthenticator(
                StaticBearerAuthenticator(
                    {
                        "user-credential": user,
                        "readonly-user": Principal(
                            PRINCIPAL_ID, {SCOPE: frozenset({"sessions:read"})}
                        ),
                    }
                ),
                TokenAuthenticator(url, ISSUER, AUDIENCE),
            )
        )
        human_token = (
            _sign(key, _claims(grants={SCOPE: sorted(user.grants[SCOPE])}))
            if jwt_auth
            else "user-credential"
        )
        human = {"Authorization": f"Bearer {human_token}"}
        helper = LibraryClient(tmp_path / "library") if helper_backed else None
        permissions = PrincipalPermissionStore(helper)
        store = SessionStore(tmp_path / "sessions.sqlite")
        service = SessionService(store=store)
        app = web.Application()
        install_auth(app, authenticator, permission_store=permissions)
        add_principal_routes(app, authenticator, permissions)
        add_session_routes(app, service, principal_for=principal_for, resolve_scope=resolve_scope)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/api/principals", headers=human)
            assert response.status == 200
            assert (await response.json())[0]["principalId"] == PRINCIPAL_ID
            response = await client.post(
                "/api/sessions",
                headers=human,
                json={
                    "scope": SCOPE,
                    "documentId": "d",
                    "snapshot": {},
                },
            )
            sid = (await response.json())["sessionId"]
            path = f"/api/sessions/{sid}"
            assert (await client.get(path)).status == 401
            readonly_token = (
                _sign(key, _claims(grants={SCOPE: ["sessions:read"]}))
                if jwt_auth
                else "readonly-user"
            )
            readonly = {"Authorization": f"Bearer {readonly_token}"}
            assert (await client.get(path + "/acl", headers=readonly)).status == 200
            assert (await client.put(path + "/acl", headers=readonly, json={})).status == 403
            response = await client.post(
                "/api/auth/delegations",
                headers=human,
                json={
                    "scope": SCOPE,
                    "sessionId": sid,
                    "displayName": "Delegate",
                },
            )
            assert response.status == 201
            issued = await response.json()
            assert issued["token"] != human_token
            agent = {"Authorization": f"Bearer {issued['token']}"}
            assert (await client.get(path + "/snapshot", headers=agent)).status == 200
            assert (await client.get("/api/sessions/another", headers=agent)).status == 403
            assert (
                await client.post("/api/auth/delegations", headers=agent, json={})
            ).status == 403
            assert (
                await client.put(
                    f"/api/principals/{PRINCIPAL_ID}/permissions",
                    headers=agent,
                    json={"edit": True},
                )
            ).status == 403
            service.bind_actor(sid, "owned", "another-user")
            refused = await client.post(path + "/actors", headers=human, json={"actorId": "owned"})
            assert refused.status == 409
            assert await refused.json() == {"error": "actor-principal-mismatch", "message": ANY}
            assert (
                await client.post(path + "/actors", headers=agent, json={"actorId": "agent-one"})
            ).status == 200
            body = {
                "protocolVersion": 1,
                "actorId": "agent-one",
                "opId": "op1",
                "baseRevision": 0,
                "patch": [{"op": "add", "path": ["value"], "value": 1}],
            }
            response = await client.post(path + "/ops", headers=agent, json=body)
            assert response.status == 200
            assert set(await response.json()) == {
                "protocolVersion",
                "sessionId",
                "actorId",
                "opId",
                "baseRevision",
                "revision",
                "patch",
                "timestamp",
            }
            recorded = service.get(sid).ops[0]
            assert (recorded.principal_id, recorded.actor_id, recorded.actor_kind) == (
                "agent:" + issued["id"],
                "agent-one",
                "agent",
            )
            with sqlite3.connect(tmp_path / "sessions.sqlite") as db:
                assert db.execute("SELECT principal_id, actor_kind FROM ops").fetchone() == (
                    "agent:" + issued["id"],
                    "agent",
                )
            ticket_response = await client.post("/api/auth/ws-ticket", headers=agent)
            ticket = (await ticket_response.json())["ticket"]
            receiver = await client.ws_connect(path + "/events", headers=human)
            sender = await client.ws_connect(path + "/events?ticket=" + ticket)
            await receiver.receive_json()
            await sender.receive_json()
            await sender.send_json(
                {
                    "type": "presence",
                    "actorId": "agent-one",
                    "payload": {
                        "v": 1,
                        "graph": "g0",
                        "selection": [],
                        "identity": {"kind": "human"},
                        "activity": {
                            "v": 1,
                            "type": "agent_tool_call",
                            "tool": "node.add",
                            "status": "running",
                            "pendingAsks": [],
                        },
                    },
                }
            )
            presence = await asyncio.wait_for(receiver.receive_json(), timeout=2)
            assert presence["payload"]["identity"] == {
                "kind": "agent",
                "owner": PRINCIPAL_ID,
                "displayName": "Delegate",
            }
            assert presence["payload"]["activity"]["status"] == "running"
            roster = await asyncio.wait_for(sender.receive_json(), timeout=2)
            assert roster == {
                "type": "presence",
                "actorId": "_people",
                "payload": {
                    "v": 1,
                    "people": {"agent-one": presence["payload"]["identity"]},
                },
            }
            response = await client.put(
                f"/api/principals/{PRINCIPAL_ID}/permissions", headers=human, json={"edit": False}
            )
            assert response.status == 200
            body.update(opId="op2", baseRevision=1)
            assert (await client.post(path + "/ops", headers=agent, json=body)).status == 403
            permissions.update(PRINCIPAL_ID, {"edit": True})
            service.replace_acl(
                sid,
                principal_id=PRINCIPAL_ID,
                default_role="viewer",
                entries={"other-owner": "owner", PRINCIPAL_ID: "viewer"},
            )
            response = await client.post(path + "/ops", headers=agent, json=body)
            assert response.status == 403
            assert (await response.json())["error"] == "session-role"
            assert (
                await client.delete("/api/auth/delegations/" + issued["id"], headers=human)
            ).status == 200
            revoked = await client.get(path, headers=agent)
            assert revoked.status == 403
            assert await revoked.json() == {
                "error": "delegation-revoked",
                "message": "Authorization refused: delegation-revoked.",
                "delegationId": issued["id"],
            }
            assert (await asyncio.wait_for(sender.receive(), timeout=2)).type in {
                WSMsgType.CLOSE,
                WSMsgType.CLOSED,
            }
            await receiver.close()
        finally:
            await client.close()
            await jwks.close()
            store.close()
            if helper is not None:
                try:
                    assert helper.call("permissions.get", principalId=PRINCIPAL_ID)
                finally:
                    helper.close()

    run_scenario(scenario())


class _SignedInAccount:
    """Native account sign-ins: the X-Account header names which principal
    (the first by default), each current until the accounts sign out."""

    def __init__(self, *principals: Principal) -> None:
        signed = [replace(principal, browser_session_id="revision-1") for principal in principals]
        self.principal = signed[0]
        self.accounts = {principal.principal_id: principal for principal in signed}
        self.live = True

    def authenticate(self, request: web.Request) -> Principal | None:
        if "X-Account" not in request.headers:
            return None
        return self.accounts.get(request.headers["X-Account"], self.principal)

    def current(self, principal: Principal) -> bool:
        return self.live and principal.browser_session_id == "revision-1"

    def signed_in(self, principal_id: str) -> Principal | None:
        return self.accounts.get(principal_id) if self.live else None


def test_owner_authority_follows_how_the_owner_signed_in(tmp_path: Path) -> None:
    async def scenario() -> None:
        with LibraryClient(tmp_path / "library") as helper:
            owner = Principal("alice", {SCOPE: CAPABILITIES - {"principals:manage"}})
            permissions = PrincipalPermissionStore(helper)

            async def start(tokens: dict[str, Principal]) -> tuple[TestClient, _SignedInAccount]:
                app = web.Application()
                authenticator = StaticBearerAuthenticator(tokens)
                install_auth(app, authenticator, permission_store=permissions)
                add_principal_routes(app, authenticator, permissions)
                account = _SignedInAccount(owner)
                app[BROWSER_AUTH_KEY] = account
                client = TestClient(TestServer(app))
                await client.start_server()
                return client, account

            async def agent_error(client: TestClient, token: object) -> str | None:
                response = await client.post(
                    "/api/auth/ws-ticket", headers={"Authorization": f"Bearer {token}"}
                )
                return None if response.status == 200 else (await response.json())["error"]

            client, account = await start({"alice-token": owner})
            try:
                static = await (
                    await client.post(
                        "/api/auth/delegations",
                        headers={"Authorization": "Bearer alice-token"},
                        json={"scope": SCOPE, "displayName": "Static owner's agent"},
                    )
                ).json()
                signed_in = await (
                    await client.post(
                        "/api/auth/delegations",
                        headers={"X-Account": "1"},
                        json={"scope": SCOPE, "displayName": "Account owner's agent"},
                    )
                ).json()
                assert await agent_error(client, static["token"]) is None
                assert await agent_error(client, signed_in["token"]) is None
                account.live = False
                assert await agent_error(client, static["token"]) is None
                assert await agent_error(client, signed_in["token"]) == "user-session-required"
            finally:
                await client.close()
            client, account = await start({})
            try:
                assert await agent_error(client, static["token"]) == "delegation-owner-unknown"
                assert await agent_error(client, signed_in["token"]) is None
            finally:
                await client.close()

    run_scenario(scenario())


@dataclass(frozen=True)
class _BoundSession:
    session_id: str


@dataclass(frozen=True)
class _OtherName:
    session: str


def test_session_binding_and_socket_tickets_follow_the_declarations(tmp_path: Path) -> None:
    async def scenario() -> None:
        owner = Principal("alice", {SCOPE: CAPABILITIES - {"principals:manage"}})
        permissions = PrincipalPermissionStore()
        authenticator = StaticBearerAuthenticator({"alice-token": owner})
        app = web.Application()
        install_auth(app, authenticator, permission_store=permissions)
        add_principal_routes(app, authenticator, permissions)
        probe = Routes("probe")

        async def answer(request: web.Request, **_: object) -> web.Response:
            return web.json_response(principal_for(request).principal_id)

        probe.get(
            "/api/probe/{sessionId}", audience={"frontend"}, capability=None, params=_BoundSession
        )(answer)
        probe.get(
            "/api/renamed/{session}", audience={"frontend"}, capability=None, params=_OtherName
        )(answer)
        probe.get("/api/plain-socket", audience={"frontend"}, capability=None)(answer)
        install_routes(app, probe)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            human = {"Authorization": "Bearer alice-token"}
            response = await client.post(
                "/api/auth/delegations",
                headers=human,
                json={"scope": SCOPE, "displayName": "Bound", "sessionId": "s1"},
            )
            agent = {"Authorization": f"Bearer {(await response.json())['token']}"}
            assert (await client.get("/api/probe/s1", headers=agent)).status == 200
            for path in ("/api/probe/s2", "/api/renamed/s1"):
                refused = await client.get(path, headers=agent)
                assert refused.status == 403
                assert await refused.json() == {
                    "error": "delegation-session-required",
                    "message": "Authorization refused: delegation-session-required.",
                }
            ticket = await (await client.post("/api/auth/ws-ticket", headers=human)).json()
            response = await client.get(
                "/api/plain-socket?ticket=" + ticket["ticket"], headers={"Upgrade": "websocket"}
            )
            assert response.status == 401
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("helper_backed", [False, True])
def test_each_agent_acts_as_itself_with_its_own_switches(
    tmp_path: Path, helper_backed: bool
) -> None:
    async def scenario() -> None:
        owner = Principal("alice", {SCOPE: CAPABILITIES - {"principals:manage"}})
        authenticator = StaticBearerAuthenticator({"alice-token": owner})
        helper = LibraryClient(tmp_path / "library") if helper_backed else None
        permissions = PrincipalPermissionStore(helper)
        service = SessionService()
        app = web.Application()
        install_auth(app, authenticator, permission_store=permissions)
        add_principal_routes(app, authenticator, permissions)
        add_session_routes(app, service, principal_for=principal_for, resolve_scope=resolve_scope)
        client = TestClient(TestServer(app))
        await client.start_server()
        human = {"Authorization": "Bearer alice-token"}
        try:
            created = await client.post(
                "/api/sessions",
                headers=human,
                json={"scope": SCOPE, "documentId": "d", "snapshot": {}},
            )
            path = "/api/sessions/" + (await created.json())["sessionId"]
            agents: dict[str, dict[str, str]] = {}
            ids: dict[str, str] = {}
            for name in ("first", "second"):
                minted = await (
                    await client.post(
                        "/api/auth/delegations",
                        headers=human,
                        json={"scope": SCOPE, "displayName": name},
                    )
                ).json()
                agents[name] = {"Authorization": "Bearer " + minted["token"]}
                ids[name] = "agent:" + minted["id"]
            assert (
                await client.post(path + "/actors", headers=human, json={"actorId": "alice-pen"})
            ).status == 200
            revision = 0

            async def write(agent: str, actor: str) -> ClientResponse:
                body = {
                    "protocolVersion": 1,
                    "actorId": actor,
                    "opId": f"op{revision}-{agent}-{actor}",
                    "baseRevision": revision,
                    "patch": [{"op": "add", "path": [f"v{revision}"], "value": 1}],
                }
                return await client.post(path + "/ops", headers=agents[agent], json=body)

            # An agent cannot write through its owner's actor; its own ops are its own.
            impersonated = await write("first", "alice-pen")
            assert impersonated.status == 409
            assert (await impersonated.json())["error"] == "actor-principal-mismatch"
            assert (await write("first", "first-pen")).status == 200
            revision += 1
            assert service.get(path.rsplit("/", 1)[1]).ops[0].principal_id == ids["first"]

            rows = await (await client.get("/api/principals", headers=human)).json()
            listed = {row["principalId"]: row for row in rows if row["kind"] == "agent"}
            assert set(listed) == set(ids.values())
            assert listed[ids["first"]]["ownerId"] == "alice"
            assert listed[ids["first"]]["displayName"] == "first"
            assert (
                await client.put(
                    f"/api/principals/{ids['second']}/permissions",
                    headers=agents["second"],
                    json={"edit": True},
                )
            ).status == 403

            # Switching one agent off leaves the other writing.
            switched = await client.put(
                f"/api/principals/{ids['first']}/permissions", headers=human, json={"edit": False}
            )
            assert switched.status == 200
            assert (await switched.json())["edit"] is False
            assert (await write("first", "first-pen")).status == 403
            assert (await write("second", "second-pen")).status == 200
            revision += 1

            # An otherwise editable workflow is not authority to invite someone.
            policy = {"defaultRole": "viewer", "entries": {"alice": "owner", "bob": "editor"}}
            acl = path + "/acl"
            assert (await client.put(acl, headers=agents["second"], json=policy)).status == 403
            first_permissions = f"/api/principals/{ids['first']}/permissions"
            assert (
                await client.put(first_permissions, headers=human, json={"share": True})
            ).status == 200
            assert (await client.put(acl, headers=agents["first"], json=policy)).status == 200
            assert await (await client.get(acl, headers=human)).json() == policy
            assert (await write("first", "first-pen")).status == 403
            assert (
                await client.put(first_permissions, headers=human, json={"share": False})
            ).status == 200
            assert (await client.put(acl, headers=agents["first"], json=policy)).status == 403

            # The owner's own row is what every agent starts from; an agent's row overrides it.
            assert (
                await client.put(
                    "/api/principals/alice/permissions", headers=human, json={"edit": False}
                )
            ).status == 200
            assert (await write("second", "second-pen")).status == 403
            assert (
                await client.put(
                    f"/api/principals/{ids['second']}/permissions",
                    headers=human,
                    json={"edit": True},
                )
            ).status == 200
            assert (await write("second", "second-pen")).status == 200

            # Revoking a delegation drops its agent's switches with it.
            assert permissions.categories(ids["first"])["edit"] is False
            revoked = await client.delete(
                "/api/auth/delegations/" + ids["first"].removeprefix("agent:"), headers=human
            )
            assert revoked.status < 300
            assert permissions.categories(ids["first"])["edit"] is True
        finally:
            await client.close()
            if helper is not None:
                helper.close()

    run_scenario(scenario())


def test_an_owner_handles_its_agents_runs_and_an_agent_reads_only_with_read(
    tmp_path: Path,
) -> None:
    from dinkster_server.app import create_app
    from dinkster_server.history import HistoryStore
    from test_server import SCHEMAS, echo_graph, make_engine, submit_body

    async def scenario() -> None:
        with LibraryClient(tmp_path / "library") as helper:
            owner = Principal("alice", {SCOPE: CAPABILITIES - {"principals:manage"}})
            authenticator = StaticBearerAuthenticator({"alice-token": owner})
            history = HistoryStore(helper, accepted_path=tmp_path / "engine" / "accepted.sqlite")
            app = create_app(make_engine, SCHEMAS, authenticator=authenticator, history=history)
            client = TestClient(TestServer(app))
            await client.start_server()
            human = {"Authorization": "Bearer alice-token"}
            try:
                minted = await (
                    await client.post(
                        "/api/auth/delegations",
                        headers=human,
                        json={"scope": SCOPE, "displayName": "Runner"},
                    )
                ).json()
                agent = {"Authorization": "Bearer " + minted["token"]}
                assert (await client.post("/api/queue/pause", headers=human)).status == 200
                for headers, client_id in ((agent, "agent-run"), (human, "alice-run")):
                    body = submit_body(echo_graph(), ["s"], clientId=client_id, scope=SCOPE)
                    assert (
                        await client.post("/api/jobs", headers=headers, json=body)
                    ).status == 202

                # The owner sees and cancels its agent's run, then deletes its record.
                job = await (await client.get("/api/jobs/agent-run/j1", headers=human)).json()
                assert job["submittedBy"] == {
                    "principalId": "agent:" + minted["id"],
                    "kind": "agent",
                }
                assert (await client.delete("/api/jobs/agent-run/j1", headers=human)).status == 200
                run_id = job["jobRef"]
                for _ in range(200):
                    if history.get(SCOPE, run_id) is not None:
                        break
                    await asyncio.sleep(0.01)
                deleted = await client.delete(f"/api/history/{run_id}?scope={SCOPE}", headers=human)
                assert deleted.status == 204

                # The agent reads its owner's run only while its read switch is on.
                assert (await client.get("/api/jobs/alice-run/j1", headers=agent)).status == 200
                assert (
                    await client.put(
                        "/api/principals/agent:" + minted["id"] + "/permissions",
                        headers=human,
                        json={"read": False},
                    )
                ).status == 200
                assert (await client.get("/api/jobs/alice-run/j1", headers=agent)).status == 403
            finally:
                await client.close()
                history.close()

    run_scenario(scenario())


def test_each_accounts_built_in_agent_is_its_own(tmp_path: Path) -> None:
    async def scenario() -> None:
        accounts = _SignedInAccount(
            Principal("alice", {"local": CAPABILITIES}), Principal("bob", {"local": CAPABILITIES})
        )
        permissions = PrincipalPermissionStore()
        app = web.Application()
        install_auth(app, None, permission_store=permissions)
        add_principal_routes(app, None, permissions)
        app[BROWSER_AUTH_KEY] = accounts
        service = SessionService()
        add_session_routes(app, service, principal_for=principal_for, resolve_scope=resolve_scope)
        add_generation_routes(
            app, GenerationService((GenerationModel(MODEL, PROVIDER_ID, _Provider),))
        )
        client = TestClient(TestServer(app))
        await client.start_server()

        def agent(account: str) -> dict[str, str]:
            return {"X-Account": account, "X-Dinkster-Actor-Kind": "agent"}

        try:
            # Bob's built-in agent cannot continue a generation session Alice's opened.
            opened = await client.post(
                "/api/generation",
                headers=agent("alice"),
                json={"model": MODEL, "prompt": "Hi", "maxNewTokens": 2, "openSession": True},
            )
            session = {
                "model": MODEL,
                "prompt": "More",
                "sessionId": (await opened.json())["sessionId"],
            }
            assert (
                await client.post("/api/generation", headers=agent("bob"), json=session)
            ).status == 404
            assert (
                await client.post("/api/generation", headers=agent("alice"), json=session)
            ).status == 200

            # In a session both may edit, Bob's agent cannot write through the actor Alice's bound.
            created = await client.post(
                "/api/sessions",
                headers={"X-Account": "alice"},
                json={"scope": "local", "documentId": "d", "snapshot": {}},
            )
            path = "/api/sessions/" + (await created.json())["sessionId"]

            async def write(account: str, revision: int) -> ClientResponse:
                body = {
                    "protocolVersion": 1,
                    "actorId": "alice-agent-pen",
                    "opId": f"op-{account}",
                    "baseRevision": revision,
                    "patch": [{"op": "add", "path": [account], "value": 1}],
                }
                return await client.post(path + "/ops", headers=agent(account), json=body)

            assert (await write("alice", 0)).status == 200
            refused = await write("bob", 1)
            assert refused.status == 409
            assert (await refused.json())["error"] == "actor-principal-mismatch"

            # Each account lists its own built-in agent, distinct from the local one.
            listed: dict[str, str] = {}
            for account in ("alice", "bob"):
                rows = await (
                    await client.get("/api/principals", headers={"X-Account": account})
                ).json()
                (row,) = [row for row in rows if row.get("ownerId") == account]
                listed[account] = row["principalId"]
            assert len({*listed.values(), "agent:local"}) == 3
        finally:
            await client.close()

    run_scenario(scenario())


def test_operate_lets_an_operators_agent_pass_the_operator_check_but_never_person_only(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        operator = Principal("alice", {SCOPE: CAPABILITIES - {"principals:manage"}})
        member = Principal("bob", {SCOPE: frozenset({"assets:read", "sessions:read"})})
        authenticator = StaticBearerAuthenticator({"alice-token": operator, "bob-token": member})
        permissions = PrincipalPermissionStore()
        app = web.Application()
        install_auth(app, authenticator, permission_store=permissions)
        add_principal_routes(app, authenticator, permissions)
        probe = Routes("probe")

        async def answer(request: web.Request) -> web.Response:
            return web.json_response(principal_for(request).principal_id)

        probe.get("/api/operate", audience={"frontend"}, capability="assets:read", operator=True)(
            answer
        )
        probe.post("/api/person", audience={"frontend"}, capability=None, person_only=True)(answer)
        install_routes(app, probe)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            agents: dict[str, tuple[str, dict[str, str]]] = {}
            for owner in ("alice", "bob"):
                human = {"Authorization": f"Bearer {owner}-token"}
                minted = await (
                    await client.post(
                        "/api/auth/delegations",
                        headers=human,
                        json={"scope": SCOPE, "displayName": owner},
                    )
                ).json()
                agent = {"Authorization": "Bearer " + minted["token"]}
                agents[owner] = ("agent:" + minted["id"], agent)

            async def status(path: str, headers: dict[str, str], method: str = "GET") -> object:
                response = await client.request(method, path, headers=headers)
                return (
                    response.status if response.status == 200 else (await response.json())["error"]
                )

            async def operate(owner: str) -> None:
                switched = await client.put(
                    f"/api/principals/{agents[owner][0]}/permissions",
                    headers={"Authorization": f"Bearer {owner}-token"},
                    json={"operate": True},
                )
                assert (await switched.json())["operate"] is True

            alice_agent, bob_agent = agents["alice"][1], agents["bob"][1]
            # Off by default; the operator owner switches it on for this one agent.
            assert await status("/api/operate", alice_agent) == "operator-required"
            await operate("alice")
            assert await status("/api/operate", alice_agent) == 200
            # An owner who is not an operator cannot make its agent one.
            await operate("bob")
            assert await status("/api/operate", bob_agent) == "operator-required"
            # Person-only routes refuse every agent, and only agents.
            assert await status("/api/person", alice_agent, "POST") == "person-required"
            assert await status("/api/person", {"Authorization": "Bearer bob-token"}, "POST") == 200
        finally:
            await client.close()

    run_scenario(scenario())


def test_helper_delegations_reopen_owner_revocation_expiry_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dinkster_server.auth as auth_module

    root = tmp_path / "library"
    owner = Principal("owner", {"scope": CAPABILITIES})
    with LibraryClient(root) as helper:
        store = DelegationStore(helper)
        issued = store.mint(owner, "scope", "Agent", "session")
        expiring = store.mint(owner, "scope", "Temporary", None, 60)
        assert store.authenticate(str(issued["token"])) is not None
        assert store.authenticate("unknown") is None
        store.close()
        assert helper.call("delegations.get", id=issued["id"])["delegation"] is not None

    with LibraryClient(root) as helper, LibraryClient(root) as peer:
        store = DelegationStore(helper)
        other = DelegationStore(peer)
        principal = store.authenticate(str(issued["token"]))
        assert principal is not None
        assert (principal.principal_id, principal.session_id, principal.kind) == (
            "agent:" + str(issued["id"]),
            "session",
            "agent",
        )
        assert principal.grants == {"scope": frozenset()}
        listed = store.list("owner")
        assert [item["id"] for item in listed] == [issued["id"], expiring["id"]]
        assert set(listed[0]) == {
            "id",
            "agentPrincipalId",
            "displayName",
            "scope",
            "sessionId",
            "createdAt",
            "kind",
        }
        assert "expiresAt" in listed[1]
        assert store.list("someone-else") == []
        other.revoke("someone-else", str(issued["id"]))
        assert store.status(str(issued["id"])) == (None, "token")
        other.revoke("owner", str(issued["id"]))
        changes = peer.call("changes")
        other.revoke("owner", str(issued["id"]))
        assert peer.call("changes") == changes
        assert store.status(str(issued["id"]))[0] == "delegation-revoked"
        principal = store.authenticate(str(issued["token"]))
        assert principal is not None and principal.authorization_error == "delegation-revoked"
        assert [item["id"] for item in store.list("owner")] == [expiring["id"]]
        assert store.status("missing")[0] == "authorization-expired"
        limit_owner = Principal("limit-owner", {"scope": CAPABILITIES})
        for _ in range(32):
            other.mint(limit_owner, "scope", "Agent", None)
        assert len(store.list("limit-owner")) == 32
        before = peer.call("changes")
        with pytest.raises(web.HTTPTooManyRequests):
            store.mint(limit_owner, "scope", "One too many", None)
        assert peer.call("changes") == before
        monkeypatch.setattr(
            auth_module,
            "time",
            SimpleNamespace(time=lambda: cast(float, expiring["expiresAt"]) + 1),
        )
        assert store.authenticate(str(expiring["token"])) is None
        assert store.status(str(expiring["id"]))[0] == "authorization-expired"
        helper.close()
        with pytest.raises(web.HTTPServiceUnavailable):
            store.authenticate(str(issued["token"]))


@pytest.mark.parametrize("withdrawal", ["revoke", "read-toggle", "expiry"])
@pytest.mark.parametrize("idle_close", [False, True], ids=["immediate-event", "idle-close"])
def test_job_event_stream_closes_when_delegate_authority_is_withdrawn(
    monkeypatch: pytest.MonkeyPatch, withdrawal: str, idle_close: bool
) -> None:
    import dinkster_server.app as app_module
    import dinkster_server.auth as auth_module
    from dinkster_server.app import create_app
    from test_server import SCHEMAS, echo_graph, make_engine, submit_body

    monkeypatch.setattr(app_module, "_EVENT_AUTHORITY_RECHECK_SECONDS", 0.001)

    async def scenario() -> None:
        authority_time = time.time()
        monkeypatch.setattr(
            auth_module,
            "time",
            SimpleNamespace(time=lambda: authority_time, monotonic=time.monotonic),
        )
        key = OKPKey.generate_key("Ed25519")
        jwks = _JwksService(key)
        url = await jwks.start()
        human = {
            "Authorization": "Bearer " + _sign(key, _claims(grants={SCOPE: sorted(CAPABILITIES)}))
        }
        client = TestClient(
            TestServer(
                create_app(
                    make_engine, SCHEMAS, authenticator=TokenAuthenticator(url, ISSUER, AUDIENCE)
                )
            )
        )
        await client.start_server()
        try:
            minted = await client.post(
                "/api/auth/delegations",
                headers=human,
                json={
                    "scope": SCOPE,
                    "displayName": "Job observer",
                    "expiresInSeconds": 3 if withdrawal == "expiry" else 600,
                },
            )
            assert minted.status == 201
            delegation = await minted.json()
            agent = {"Authorization": "Bearer " + delegation["token"]}
            response = await client.post("/api/auth/ws-ticket", headers=agent)
            assert response.status == 200
            ticket = (await response.json())["ticket"]
            observer = await client.ws_connect("/api/events?ticket=" + ticket)
            human_observer = await client.ws_connect("/api/events", headers=human)
            submitted = await client.post(
                "/api/jobs",
                headers=human,
                json=submit_body(echo_graph(), ["s"], scope=SCOPE, jobId="before"),
            )
            assert submitted.status == 202
            for websocket in (observer, human_observer):
                async with asyncio.timeout(5):
                    while True:
                        event = await websocket.receive_json()
                        if event["type"] == "job_state" and event["state"] == "completed":
                            assert event["jobId"] == "before"
                            break

            if withdrawal == "revoke":
                response = await client.delete(
                    "/api/auth/delegations/" + delegation["id"], headers=human
                )
                assert response.status == 200
            elif withdrawal == "read-toggle":
                response = await client.put(
                    f"/api/principals/{PRINCIPAL_ID}/permissions",
                    headers=human,
                    json={"read": False},
                )
                assert response.status == 200
            else:
                authority_time = delegation["expiresAt"]
            expected_status = 401 if withdrawal == "expiry" else 403
            response = await client.get("/api/jobs/probe/missing", headers=agent)
            assert response.status == expected_status
            if withdrawal == "revoke":
                assert await response.json() == {
                    "error": "delegation-revoked",
                    "message": "Authorization refused: delegation-revoked.",
                    "delegationId": delegation["id"],
                }
            async with asyncio.timeout(5):
                closing = asyncio.create_task(observer.receive())
                try:
                    closed = None
                    if idle_close:
                        closed = await closing
                    submitted = await client.post(
                        "/api/jobs",
                        headers=human,
                        json=submit_body(echo_graph(), ["s"], scope=SCOPE, jobId="after"),
                    )
                    assert submitted.status == 202
                    event = await human_observer.receive_json()
                    assert event["type"] == "job_state"
                    assert event["jobId"] == "after"
                    assert {"clientId", "jobRef", "runId", "seq"} <= event.keys()
                    if closed is None:
                        closed = await closing
                    assert closed.type == WSMsgType.CLOSE
                    assert closed.data == 1008
                    assert closed.extra == (
                        f"delegation-revoked:{delegation['id']}"
                        if withdrawal == "revoke"
                        else "authorization-expired"
                    )
                finally:
                    closing.cancel()
                    await asyncio.gather(closing, return_exceptions=True)
            await human_observer.close()
        finally:
            await client.close()
            await jwks.close()

    run_scenario(scenario())


@pytest.mark.parametrize("binary", [False, True], ids=["json", "binary"])
@pytest.mark.parametrize("helper_mode", [None, "peer-withdrawal", "disconnected"])
def test_job_event_stream_rechecks_authority_after_dequeue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binary: bool, helper_mode: str | None
) -> None:
    from dinkster_server.app import STATE_KEY, create_app
    from dinkster_server.events import BINARY_BLOB_KEY, Subscription
    from test_server import SCHEMAS, make_engine

    async def scenario() -> None:
        helper = LibraryClient(tmp_path / "library") if helper_mode is not None else None
        peer = LibraryClient(tmp_path / "library") if helper_mode is not None else None
        permissions = PrincipalPermissionStore(helper)
        authenticator = StaticBearerAuthenticator(
            {"observer": Principal("agent", {"shared": CAPABILITIES}, kind="agent")}
        )
        app = create_app(
            make_engine, SCHEMAS, authenticator=authenticator, principal_permissions=permissions
        )
        original_get = Subscription.get

        async def withdraw_after_dequeue(sub: Subscription) -> dict[str, object] | None:
            event = await original_get(sub)
            if helper_mode == "disconnected":
                assert helper is not None
                helper.close()
            elif peer is not None:
                peer.call(
                    "permissions.patch", principalId="agent", revision=0, patch={"read": False}
                )
            else:
                permissions.update("agent", {"read": False})
            return event

        monkeypatch.setattr(Subscription, "get", withdraw_after_dequeue)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer observer"}
            ticket = await (await client.post("/api/auth/ws-ticket", headers=headers)).json()
            observer = await client.ws_connect("/api/events?ticket=" + ticket["ticket"])
            event: dict[str, object] = {"type": "queued-probe"}
            if binary:
                event[BINARY_BLOB_KEY] = b"private-preview"
            app[STATE_KEY].hub.publish(event, client_id=None, droppable=False)
            async with asyncio.timeout(2):
                closed = await observer.receive()
            assert closed.type == WSMsgType.CLOSE
            assert closed.data == 1008
            assert closed.extra == (
                "authorization-store-unavailable"
                if helper_mode == "disconnected"
                else "authorization-expired"
            )
        finally:
            await client.close()
            if helper is not None:
                helper.close()
            if peer is not None:
                peer.close()

    run_scenario(scenario())


def test_store_failure_does_not_advance_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path / "sessions.sqlite")
    service = SessionService(store=store)
    sid = service.create(scope="local", document_id="d", snapshot={}).session_id

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "append_op", fail)
    with pytest.raises(OSError):
        service.append(
            sid,
            op_id="op",
            actor_id="agent",
            base_revision=0,
            patch=[{"op": "add", "path": ["x"], "value": 1}],
        )
    assert service.get(sid).revision == 0
    assert service.get(sid).actor_bindings == {}
    store.close()


@pytest.mark.parametrize("auth_enabled", [False, True])
def test_agent_run_attribution_and_local_mode(auth_enabled: bool, tmp_path: Path) -> None:
    from dinkster_server.app import STATE_KEY, create_app
    from dinkster_server.history import HistoryStore, record_from_job
    from test_server import SCHEMAS, echo_graph, make_engine, submit_body

    async def scenario() -> None:
        key = OKPKey.generate_key("Ed25519")
        jwks = _JwksService(key)
        url = await jwks.start()
        authenticator = TokenAuthenticator(url, ISSUER, AUDIENCE) if auth_enabled else None
        human = (
            {"Authorization": "Bearer " + _sign(key, _claims(grants={SCOPE: sorted(CAPABILITIES)}))}
            if auth_enabled
            else {}
        )
        scope = SCOPE if auth_enabled else "shared"
        client = TestClient(
            TestServer(create_app(make_engine, SCHEMAS, authenticator=authenticator))
        )
        await client.start_server()
        try:
            listed = await client.get(
                "/api/principals",
                headers=human,
            )
            assert listed.status == 200
            assert (await listed.json())[0]["local"] is not auth_enabled
            headers = {"X-Dinkster-Actor-Kind": "agent"}
            # The run is the agent's own, never its owner's.
            principal_id = "agent:local"
            if auth_enabled:
                response = await client.post(
                    "/api/auth/delegations",
                    headers=human,
                    json={"scope": scope, "displayName": "Run agent"},
                )
                assert response.status == 201
                minted = await response.json()
                headers["Authorization"] = "Bearer " + minted["token"]
                principal_id = "agent:" + minted["id"]
            response = await client.post(
                "/api/jobs",
                headers=headers,
                json=submit_body(echo_graph(), ["s"], clientId="agent-run", scope=scope),
            )
            assert response.status == 202
            wire = await response.json()
            assert wire["submittedBy"] == {"principalId": principal_id, "kind": "agent"}
            assert wire["clientId"] == "agent-run"
            job = client.app[STATE_KEY].queue.get("agent-run", "j1")
            assert job is not None
            assert job.scope == (SCOPE if auth_enabled else "local")
            for _ in range(200):
                if job.state == "completed":
                    break
                await asyncio.sleep(0.01)
            assert job.state == "completed"
            with LibraryClient(tmp_path / "library") as helper:
                history = HistoryStore(
                    helper, accepted_path=tmp_path / "engine" / "accepted.sqlite"
                )
                try:
                    history.put(record_from_job(job))
                    record = history.get(job.scope, job.run_id)
                    assert record is not None
                    assert (record.principal_id, record.principal_kind, record.client_id) == (
                        principal_id,
                        "agent",
                        "agent-run",
                    )
                finally:
                    history.close()
        finally:
            await client.close()
            await jwks.close()

    run_scenario(scenario())
