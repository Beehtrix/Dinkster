from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_library import LibraryClient
from dinkster_server import (
    AuthError,
    Principal,
    PrincipalPermissionStore,
    StaticBearerAuthenticator,
    load_authenticator,
)
from dinkster_server.auth import (
    AGENT_PERMISSION_DEFAULTS,
    install_auth,
)

from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("persistent", [False, True])
def test_machine_grants_do_not_inherit_project_authority_or_another_issuer(
    tmp_path: Path, persistent: bool
) -> None:
    from dinkster_security.machine_access import MachineAccessPolicy

    person = Principal("person", {"project": frozenset({"settings:write"})}, issuer="issuer-a")
    anonymous = Principal("person", person.grants, local=True)
    other_issuer = Principal("person", person.grants, issuer="issuer-b")
    path = tmp_path / "machine.db" if persistent else None
    policy = MachineAccessPolicy("signed-in-people", path=path)
    for caller in (person, anonymous, other_issuer):
        assert not policy.permissions_for(caller, local_to_machine=False, authenticated=True)
    policy.set_permissions("issuer-a", "person", frozenset({"see-machine-details"}))
    if persistent:
        policy = MachineAccessPolicy("signed-in-people", path=path)
    assert policy.permissions_for(person, local_to_machine=False, authenticated=True) == frozenset(
        {"see-machine-details"}
    )
    assert not policy.permissions_for(person, local_to_machine=False, authenticated=False)
    assert not policy.permissions_for(other_issuer, local_to_machine=False, authenticated=True)
    policy.set_permissions("issuer-b", "person", frozenset({"manage-storage"}))
    writer = MachineAccessPolicy("signed-in-people", path=path) if persistent else policy
    writer.set_permissions("issuer-a", "person", frozenset())
    assert not policy.permissions_for(person, local_to_machine=False, authenticated=True)
    assert policy.permissions_for(
        other_issuer, local_to_machine=False, authenticated=True
    ) == frozenset({"manage-storage"})
    key_id, token = writer.create_key("person")
    second_id, second_token = writer.create_key("person")
    key_person = policy.authenticate_key(token)
    assert key_person is not None
    assert not key_person.grants
    assert not policy.permissions_for(key_person, local_to_machine=False, authenticated=True)
    writer.set_permissions(None, "person", frozenset({"control-engine"}))
    assert policy.permissions_for(
        key_person, local_to_machine=False, authenticated=True
    ) == frozenset({"control-engine"})
    assert policy.authenticate_key(token + "altered") is None
    writer.revoke_key(key_id)
    assert policy.authenticate_key(token) is None
    assert not policy.key_is_current(key_person)
    assert policy.authenticate_key(second_token) is not None
    writer.revoke_key(second_id)
    for level in ("locked", "this-computer-only"):
        restricted = MachineAccessPolicy(
            level, grants={("issuer-a", "person"): frozenset({"see-machine-details"})}
        )
        assert not restricted.permissions_for(person, local_to_machine=False, authenticated=True)
    opened = MachineAccessPolicy("open")
    assert "control-engine" in opened.permissions_for(
        anonymous, local_to_machine=False, authenticated=False
    )


def _authenticator(
    *, include_limited: bool = False, worker_id: str = "worker"
) -> StaticBearerAuthenticator:
    principals = {
        "agent-token": Principal(
            worker_id,
            {
                "workspace": frozenset(
                    {
                        "settings:read",
                        "settings:write",
                        "queue:control",
                        "jobs:submit",
                        "jobs:read",
                    }
                )
            },
            kind="agent",
        ),
        "operator-token": Principal(
            "operator",
            {"workspace": frozenset({"principals:manage"})},
        ),
        "reader-token": Principal(
            "reader",
            {"workspace": frozenset({"settings:read"})},
        ),
    }
    if include_limited:
        principals["limited-token"] = Principal(
            "limited",
            {"workspace": frozenset({"settings:read"})},
            kind="agent",
        )
    return StaticBearerAuthenticator(principals)


def _write_auth(path: Path, *, kind: str | None = None, extra: str = "") -> None:
    kind_line = "" if kind is None else f'kind = "{kind}"\n'
    path.write_text(
        "version = 1\n"
        "[[tokens]]\n"
        'token = "secret"\n'
        'principalId = "worker"\n'
        f"{kind_line}{extra}"
        "[tokens.grants]\n"
        'workspace = ["jobs:read"]\n',
        encoding="utf-8",
    )


def test_token_kind_parsing_defaults_to_human_and_remains_strict(tmp_path: Path) -> None:
    path = tmp_path / "auth.toml"
    _write_auth(path)
    human_authenticator = load_authenticator(path)
    _write_auth(path, kind="agent")
    agent_authenticator = load_authenticator(path)

    async def principals() -> tuple[Principal | None, Principal | None]:
        return (
            await human_authenticator.authenticate("secret"),
            await agent_authenticator.authenticate("secret"),
        )

    human, agent = run_scenario(principals())
    assert human is not None and human.kind == "human"
    assert agent is not None and agent.kind == "agent"

    _write_auth(path, kind="service")
    with pytest.raises(AuthError, match="kind"):
        load_authenticator(path)
    _write_auth(path, extra="unexpected = true\n")
    with pytest.raises(AuthError, match="optional 'kind'"):
        load_authenticator(path)

    path.write_text(
        """version = 1
[[tokens]]
token = "first"
principalId = "worker"
kind = "human"
[tokens.grants]
workspace = ["jobs:read"]
[[tokens]]
token = "second"
principalId = "worker"
kind = "agent"
[tokens.grants]
workspace = ["jobs:read"]
""",
        encoding="utf-8",
    )
    with pytest.raises(AuthError, match="must match other tokens"):
        load_authenticator(path)


def test_agent_mask_defaults_intersect_token_grants_and_humans_are_unmasked() -> None:
    store = PrincipalPermissionStore()
    agent = Principal(
        "worker",
        {
            "workspace": frozenset(
                {"jobs:submit", "settings:write", "queue:control", "principals:manage"}
            )
        },
        kind="agent",
    )
    masked = store.apply(agent)
    assert masked.allows("jobs:submit")
    assert masked.allows_in("workspace", "jobs:submit")
    assert masked.scopes_for("jobs:submit") == frozenset({"workspace"})
    assert not masked.allows("settings:write")
    assert not masked.allows_in("workspace", "settings:write")
    assert masked.scopes_for("settings:write") == frozenset()
    assert not masked.allows("queue:control")
    assert not masked.allows("principals:manage")

    store.update("worker", {"settings": True, "queue": True})
    enabled = store.apply(agent)
    assert enabled.allows("settings:write")
    assert enabled.allows("queue:control")
    assert not enabled.allows("assets:write")

    human = Principal("human", agent.grants)
    assert store.apply(human) is human
    assert human.allows("settings:write")
    assert human.allows("queue:control")


@pytest.mark.parametrize("entry", ["engine", "supervisor", "home", "native"])
def test_permission_management_and_runtime_toggle_flow(entry: str, tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import NATIVE_AUTHORITY_KEY, NativeCaller, entry_request_id
    from dinkster_supervisor.home import Home, create_home_app
    from dinkster_supervisor.supervisor import EngineLink, create_supervisor_app

    async def scenario() -> None:
        authenticator = _authenticator()
        store = PrincipalPermissionStore(tmp_path / "permissions.sqlite")
        supervised = entry in {"supervisor", "home"}
        signer = Ed25519PrivateKey.generate() if supervised else None
        app = web.Application()
        install_auth(
            app,
            authenticator,
            permission_store=store,
            forwarded_by=signer.public_key().public_bytes_raw() if signer else None,
        )

        failing = asyncio.Event()
        finish_failure = asyncio.Event()

        async def write_setting(request: web.Request) -> web.Response:
            if request.query.get("fail") == "1":
                failing.set()
                await finish_failure.wait()
                raise web.HTTPConflict(text="private settings diagnostic")
            return web.json_response({"updated": True})

        app.router.add_put("/api/settings/probe", write_setting)
        authority = app[NATIVE_AUTHORITY_KEY]
        native_source = None
        if entry == "native":
            native_source = TestClient(TestServer(app))
            await native_source.start_server()

            async def resolve_native(request):
                return await NativeCaller.resolve(
                    authority.handle,
                    {
                        "method": request.method,
                        "path": request.path,
                        "requestId": entry_request_id(request),
                        "authorization": request.headers.get("Authorization"),
                        "cookie": None,
                        "ticket": request.query.get("ticket"),
                        "localToMachine": False,
                        "originAllowed": True,
                        "agent": False,
                        "websocket": request.headers.get("Upgrade", "").lower() == "websocket",
                    },
                )

            app = web.Application()
            install_auth(app, native_resolver=resolve_native)
            app.router.add_put("/api/settings/probe", write_setting)
        engine = TestServer(app) if supervised else None
        if engine is not None:
            await engine.start_server()
            link = EngineLink(state="ready", base_url=str(engine.make_url("")).rstrip("/"))
            if entry == "home":
                home = Home(installations=frozenset)
                home.link = link
                app = create_home_app(
                    home,
                    frontend=None,
                    authenticator=authenticator,
                    forward_to=signer,
                    principal_permissions=store,
                )
            else:
                app = create_supervisor_app(
                    link,
                    authenticator=authenticator,
                    forward_to=signer,
                    principal_permissions=store,
                )
        client = TestClient(TestServer(app))
        await client.start_server()
        agent_headers = {"Authorization": "Bearer agent-token"}
        operator_headers = {"Authorization": "Bearer operator-token"}
        reader_headers = {"Authorization": "Bearer reader-token"}
        try:
            assert (await client.put("/api/settings/probe", headers=agent_headers)).status == 403
            denied = await client.get("/api/principals", headers=reader_headers)
            assert denied.status == 200
            assert [p["principalId"] for p in await denied.json()] == ["reader"]

            listed_response = await client.get("/api/principals", headers=operator_headers)
            assert listed_response.status == 200
            listed = await listed_response.json()
            assert listed == [
                {
                    "principalId": "operator",
                    "kind": "human",
                    "local": False,
                    "scopes": ["workspace"],
                    "self": True,
                    "categories": dict(AGENT_PERMISSION_DEFAULTS),
                },
                {
                    "principalId": "reader",
                    "kind": "human",
                    "local": False,
                    "scopes": ["workspace"],
                    "self": False,
                    "categories": dict(AGENT_PERMISSION_DEFAULTS),
                },
                {
                    "principalId": "worker",
                    "kind": "agent",
                    "local": False,
                    "scopes": ["workspace"],
                    "self": False,
                    "categories": dict(AGENT_PERMISSION_DEFAULTS),
                },
            ]
            assert "token" not in str(listed).lower()

            unknown_category = await client.put(
                "/api/principals/worker/permissions",
                json={"shell": True},
                headers=operator_headers,
            )
            assert unknown_category.status == 400
            assert (
                await client.put(
                    "/api/principals/operator/permissions",
                    json={"settings": True},
                    headers=operator_headers,
                )
            ).status == 200
            assert (
                await client.put(
                    "/api/principals/missing/permissions",
                    json={"settings": True},
                    headers=operator_headers,
                )
            ).status == 404

            enabled = await client.put(
                "/api/principals/worker/permissions",
                json={"settings": True},
                headers=operator_headers,
            )
            assert enabled.status == 200
            assert (await client.put("/api/settings/probe", headers=agent_headers)).status == 200
            external = PrincipalPermissionStore(tmp_path / "permissions.sqlite")
            try:
                external.update("worker", {"settings": False})
                assert (
                    await client.put("/api/settings/probe", headers=agent_headers)
                ).status == 403
                external.update("worker", {"settings": True})
                assert (
                    await client.put("/api/settings/probe", headers=agent_headers)
                ).status == 200
            finally:
                external.close()
            disabled = await client.put(
                "/api/principals/worker/permissions",
                json={"settings": False},
                headers=operator_headers,
            )
            assert disabled.status == 200
            assert (await client.put("/api/settings/probe", headers=agent_headers)).status == 403
            if entry != "engine":
                for revoke in (False, True):
                    store.update("worker", {"settings": True})
                    failing.clear()
                    finish_failure.clear()
                    pending = asyncio.ensure_future(
                        client.put("/api/settings/probe?fail=1", headers=agent_headers)
                    )
                    try:
                        async with asyncio.timeout(10):
                            await failing.wait()
                            if revoke:
                                store.update("worker", {"settings": False})
                            finish_failure.set()
                            try:
                                response = await pending
                            except aiohttp.ClientConnectionError:
                                assert revoke
                            else:
                                assert response.status == (403 if revoke else 409)
                                diagnostic = await response.text()
                                if revoke:
                                    assert "private settings diagnostic" not in diagnostic
                                else:
                                    assert diagnostic == "private settings diagnostic"
                    finally:
                        finish_failure.set()
                        await asyncio.gather(pending, return_exceptions=True)
                store.update("worker", {"settings": False})
            if native_source is not None:
                direct = await native_source.get("/api/principals", headers=operator_headers)
                assert (
                    next(p for p in await direct.json() if p["principalId"] == "worker")[
                        "categories"
                    ]["settings"]
                    is False
                )
                delegated = await client.post(
                    "/api/auth/delegations",
                    json={"scope": "workspace", "displayName": "Native agent"},
                    headers=operator_headers,
                )
                assert delegated.status == 201
                delegation = await delegated.json()
                direct = await native_source.get("/api/auth/delegations", headers=operator_headers)
                assert any(row["id"] == delegation["id"] for row in await direct.json())
                revoked = await client.delete(
                    "/api/auth/delegations/" + delegation["id"], headers=operator_headers
                )
                assert revoked.status == 200
                direct = await native_source.get("/api/auth/delegations", headers=operator_headers)
                assert all(row["id"] != delegation["id"] for row in await direct.json())

                async def redeem(ticket):
                    return await authority.handle(
                        "resolve-caller",
                        {
                            "method": "GET",
                            "path": "/api/events",
                            "requestId": "shared-ticket-redemption",
                            "authorization": None,
                            "cookie": None,
                            "ticket": ticket,
                            "localToMachine": False,
                            "originAllowed": True,
                            "agent": False,
                            "websocket": True,
                        },
                    )

                for issuer in (client, native_source):
                    response = await issuer.post("/api/auth/ws-ticket", headers=agent_headers)
                    assert response.status == 200
                    ticket = (await response.json())["ticket"]
                    admitted = await redeem(ticket)
                    assert admitted["status"] == 200
                    assert cast(dict, admitted["principal"])["principal_id"] == "worker"
                    assert (await redeem(ticket))["status"] == 401
                    await authority.handle("release-caller", {"handle": admitted["handle"]})
        finally:
            await client.close()
            if native_source is not None:
                await native_source.close()
            if engine is not None:
                await engine.close()
            store.close()

    run_scenario(scenario())


def test_machine_access_controls_permission_roster_and_changes() -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        store = PrincipalPermissionStore()
        app = web.Application()
        install_auth(
            app,
            _authenticator(worker_id="worker/secondary"),
            permission_store=store,
            forwarded_by=signer.public_key().public_bytes_raw(),
        )
        try:
            async with TestClient(TestServer(app)) as client:
                for manage in (False, True):
                    principal = Principal(
                        "operator",
                        {"workspace": frozenset({"principals:manage"} if not manage else ())},
                        machine_permissions=frozenset({"manage-access"} if manage else ()),
                    )
                    for method, path, body in (
                        ("GET", "/api/principals", None),
                        (
                            "PUT",
                            "/api/principals/worker%2Fsecondary/permissions",
                            {"execute": False},
                        ),
                    ):
                        result = await client.request(
                            method,
                            path,
                            json=body,
                            headers={
                                CALLER_HEADER: sign_caller(
                                    signer,
                                    principal,
                                    method=method,
                                    target=path,
                                    local_to_machine=False,
                                    machine_access_enabled=True,
                                )
                            },
                        )
                        assert result.status == (200 if manage else 403)
                        if manage and method == "GET":
                            assert {row["principalId"] for row in await result.json()} == {
                                "operator",
                                "reader",
                                "worker/secondary",
                            }
                    assert store.categories("worker/secondary")["execute"] is (not manage)
        finally:
            store.close()

    run_scenario(scenario())


def test_helper_permissions_observe_peer_changes_and_refuse_stale_http_edits(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        with (
            LibraryClient(tmp_path / "library") as helper,
            LibraryClient(tmp_path / "library") as peer,
        ):
            store = PrincipalPermissionStore(helper)
            app = web.Application()
            authenticator = _authenticator()
            install_auth(app, authenticator, permission_store=store)

            async def probe(request: web.Request) -> web.Response:
                return web.json_response({"allowed": True})

            app.router.add_put("/api/settings/probe", probe)
            agent = {"Authorization": "Bearer agent-token"}
            operator = {"Authorization": "Bearer operator-token"}
            path = "/api/principals/worker/permissions"
            async with TestClient(TestServer(app)) as client:
                assert (await client.put("/api/settings/probe", headers=agent)).status == 403
                peer.call(
                    "permissions.patch",
                    principalId="worker",
                    revision=0,
                    patch={"settings": True, "future": True},
                )
                assert (await client.put("/api/settings/probe", headers=agent)).status == 200
                peer.call(
                    "permissions.patch", principalId="worker", revision=1, patch={"settings": False}
                )
                unchanged = peer.call("permissions.get", principalId="worker")
                changes = peer.call("changes")
                response = await client.put(path, headers=operator, json={"settings": True})
                assert response.status == 409
                assert peer.call("permissions.get", principalId="worker") == unchanged
                assert peer.call("changes") == changes
                assert (await client.get("/api/principals", headers=operator)).status == 200
                response = await client.put(path, headers=operator, json={"settings": True})
                assert response.status == 200
                assert (await response.json())["future"] is True
                assert (await client.put("/api/settings/probe", headers=agent)).status == 200
            store.close()
            assert peer.call("permissions.get", principalId="worker") == helper.call(
                "permissions.get", principalId="worker"
            )
            assert not (tmp_path / "library" / "principals.sqlite").exists()

            unavailable = web.Application()
            install_auth(
                unavailable, authenticator, permission_store=PrincipalPermissionStore(helper)
            )
            unavailable.router.add_put("/api/settings/probe", probe)
            async with TestClient(TestServer(unavailable)) as client:
                helper.close()
                response = await client.put("/api/settings/probe", headers=agent)
                assert response.status == 503
                assert await response.json() == {"error": "authorization-store-unavailable"}

    run_scenario(scenario())


@pytest.mark.parametrize("legacy", ["principals.sqlite", "library.sqlite"])
def test_helper_permissions_refuse_legacy_stores_without_fallback(
    tmp_path: Path, legacy: str
) -> None:
    from dinkster_server.auth import DelegationStore

    with LibraryClient(tmp_path / "library") as helper:
        marker = tmp_path / "library" / legacy
        marker.write_bytes(b"legacy")
        before = helper.call("changes")
        permissions = PrincipalPermissionStore(helper)
        delegations = DelegationStore(helper)
        with pytest.raises(web.HTTPServiceUnavailable):
            permissions.categories("owner")
        with pytest.raises(web.HTTPServiceUnavailable):
            permissions.update("owner", {"read": False})
        with pytest.raises(web.HTTPServiceUnavailable):
            delegations.mint(Principal("owner", {"scope": frozenset()}), "scope", "Agent", None)
        assert marker.read_bytes() == b"legacy"
        assert helper.call("changes") == before


def test_permission_store_persists_explicit_values_and_memory_matches(tmp_path: Path) -> None:
    path = tmp_path / "principals.sqlite"
    first = PrincipalPermissionStore(path)
    first.update("worker", {"settings": True, "read": False})
    first.close()

    reopened = PrincipalPermissionStore(path)
    expected = dict(AGENT_PERMISSION_DEFAULTS)
    expected.update({"settings": True, "read": False})
    assert reopened.categories("worker") == expected
    reopened.close()

    memory = PrincipalPermissionStore()
    memory.update("worker", {"settings": True, "read": False})
    assert memory.categories("worker") == expected
    memory.close()


def test_websocket_ticket_applies_current_mask_to_original_token_grants() -> None:
    async def scenario() -> None:
        authenticator = _authenticator(include_limited=True)
        store = PrincipalPermissionStore()
        app = web.Application()
        install_auth(app, authenticator, permission_store=store)

        async def websocket(request: web.Request) -> web.WebSocketResponse:
            response = web.WebSocketResponse()
            await response.prepare(request)
            await response.close()
            return response

        app.router.add_get("/api/events", websocket)
        client = TestClient(TestServer(app))
        await client.start_server()
        agent_headers = {"Authorization": "Bearer agent-token"}
        limited_headers = {"Authorization": "Bearer limited-token"}
        try:
            enabled_ticket = await (
                await client.post("/api/auth/ws-ticket", headers=agent_headers)
            ).json()
            store.update("worker", {"read": False})
            with pytest.raises(aiohttp.WSServerHandshakeError) as disabled:
                await client.ws_connect(f"/api/events?ticket={enabled_ticket['ticket']}")
            assert disabled.value.status == 403

            disabled_ticket = await (
                await client.post("/api/auth/ws-ticket", headers=agent_headers)
            ).json()
            store.update("worker", {"read": True})
            websocket_response = await client.ws_connect(
                f"/api/events?ticket={disabled_ticket['ticket']}"
            )
            await websocket_response.close()

            limited_ticket = await (
                await client.post("/api/auth/ws-ticket", headers=limited_headers)
            ).json()
            store.update("limited", {"read": True})
            with pytest.raises(aiohttp.WSServerHandshakeError) as absent_grant:
                await client.ws_connect(f"/api/events?ticket={limited_ticket['ticket']}")
            assert absent_grant.value.status == 403
        finally:
            await client.close()
            store.close()

    run_scenario(scenario())
