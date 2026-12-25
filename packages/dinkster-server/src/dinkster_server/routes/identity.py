"""Authenticated principals, delegations, secrets, machines and account controls."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal, cast
from uuid import UUID

from aiohttp import web
from dinkster_protocol import MachineIdentity
from dinkster_store.http_endpoints import EndpointError, JsonBody, Routes

from ..app import STATE_KEY, WorkerInfo
from ..auth import (
    AGENT_ID_PREFIX,
    DELEGATIONS_KEY,
    KNOWN_PRINCIPALS_KEY,
    LOCAL_AGENT_ID,
    LOCAL_PRINCIPAL,
    PERMISSION_CATEGORIES,
    PRINCIPAL_PERMISSIONS_KEY,
    RAW_PRINCIPAL_KEY,
    SIGN_IN_REQUIRED_KEY,
    WS_TICKET_TTL_SECONDS,
    WS_TICKETS_KEY,
    Principal,
    built_in_agent,
    principal_for,
)
from ..machines import INSTALL_ACCOUNT_KEY, MACHINES_KEY, InstallAccount, MachineTrustStore
from ..secrets import SECRETS_KEY, SecretStoreError

_HEADERS = {"Cache-Control": "no-store"}
auth_routes = Routes("identity", error_headers=_HEADERS)
principal_routes = Routes("identity", error_headers=_HEADERS)
secret_routes = Routes("identity", error_headers=_HEADERS)
machine_routes = Routes("identity", error_headers=_HEADERS)


@auth_routes.post("/api/auth/ws-ticket", audience={"frontend"}, capability=None)
async def ws_ticket(request: web.Request) -> web.Response:
    ticket = request.app[WS_TICKETS_KEY].mint(request[RAW_PRINCIPAL_KEY])
    return web.json_response({"ticket": ticket, "expiresInSeconds": WS_TICKET_TTL_SECONDS})


@auth_routes.get("/api/auth/authority", audience={"frontend", "operator"}, capability=None)
async def authority(request: web.Request) -> web.Response:
    """The caller's effective grants, never another principal's configured switches."""
    principal = principal_for(request)
    return web.json_response(
        {
            "principalId": principal.principal_id,
            "local": principal.local,
            "grants": {
                scope: sorted(capabilities) for scope, capabilities in principal.grants.items()
            },
            "sessionId": principal.session_id,
        },
        headers=_HEADERS,
    )


def _human(request: web.Request) -> Principal:
    principal = principal_for(request)
    if principal.kind != "human":
        raise EndpointError(403, "human-session-required", "A human session is required.")
    return principal


def _own_agents(request: web.Request, caller: Principal) -> dict[str, dict[str, object]]:
    """The agents whose switches ``caller`` holds, as principal rows.

    Each delegation is its own agent, and so is a signed-in account's built-in
    agent. Without sign-in the local built-in agent acts for whoever runs the
    engine, so an operator holds its switches.
    """
    agents: dict[str, dict[str, object]] = {}
    if caller.browser_session_id is not None:
        own = built_in_agent(caller)
        agents[own.principal_id] = {
            "principalId": own.principal_id,
            "kind": "agent",
            "local": True,
            "ownerId": caller.principal_id,
            "scopes": sorted(caller.grants),
        }
    if caller is not LOCAL_PRINCIPAL:
        for delegation in request.app[DELEGATIONS_KEY].list(caller.principal_id):
            agent_id = cast(str, delegation["agentPrincipalId"])
            agents[agent_id] = {
                "principalId": agent_id,
                "kind": "agent",
                "local": False,
                "ownerId": caller.principal_id,
                "displayName": delegation["displayName"],
                "scopes": [delegation["scope"]],
            }
    if not request.app[SIGN_IN_REQUIRED_KEY] and (
        caller.local or caller.allows("principals:manage")
    ):
        agents[LOCAL_AGENT_ID] = {
            "principalId": LOCAL_AGENT_ID,
            "kind": "agent",
            "local": True,
            "ownerId": LOCAL_PRINCIPAL.principal_id,
            "scopes": sorted(LOCAL_PRINCIPAL.grants),
        }
    return agents


@principal_routes.get("/api/principals", audience={"frontend", "operator"}, capability=None)
async def principals(request: web.Request) -> web.Response:
    caller = _human(request)
    store = request.app[PRINCIPAL_PERMISSIONS_KEY]
    rows: list[dict[str, object]] = [
        {
            "principalId": principal.principal_id,
            "kind": principal.kind,
            "local": principal.local,
            "categories": store.categories(principal.principal_id),
            "scopes": sorted(principal.grants),
            "self": principal.principal_id == caller.principal_id,
        }
        for principal in request.app[KNOWN_PRINCIPALS_KEY].values()
        if principal.principal_id == caller.principal_id or caller.allows("principals:manage")
    ]
    for agent in _own_agents(request, caller).values():
        owner = cast(str, agent["ownerId"])
        categories = store.categories(cast(str, agent["principalId"]), owner)
        rows.append({**agent, "categories": categories, "self": False})
    return web.json_response(rows)


@dataclass(frozen=True)
class PrincipalParams:
    principal_id: str


@principal_routes.put(
    "/api/principals/{principalId}/permissions",
    audience={"frontend", "operator"},
    capability=None,
    params=PrincipalParams,
    body=JsonBody,
)
async def permissions(
    request: web.Request, *, params: PrincipalParams, body: JsonBody
) -> web.Response:
    principal_id = params.principal_id
    caller = principal_for(request)
    agent = _own_agents(request, caller).get(principal_id) if caller.kind == "human" else None
    if caller.kind != "human" or (
        agent is None
        and caller.principal_id != principal_id
        and not caller.allows("principals:manage")
    ):
        raise EndpointError(403, "permission-owner-required", "Only the permission owner may edit.")
    if agent is None and principal_id not in request.app[KNOWN_PRINCIPALS_KEY]:
        raise EndpointError(404, "unknown-principal", "The principal is not known.")
    value = body.value
    if not isinstance(value, dict):
        raise EndpointError(
            400, "invalid-permissions", "Permissions must be an object of booleans."
        )
    changes = cast("dict[str, object]", value)
    unknown = set(changes) - set(PERMISSION_CATEGORIES)
    if unknown:
        raise EndpointError(
            400,
            "unknown-permission-category",
            "Unknown permission categories.",
            categories=sorted(unknown),
        )
    if not all(type(enabled) is bool for enabled in changes.values()):
        raise EndpointError(
            400, "invalid-permissions", "Permissions must be an object of booleans."
        )
    store = request.app[PRINCIPAL_PERMISSIONS_KEY]
    store.update(principal_id, cast("Mapping[str, bool]", changes))
    owner = cast("str | None", agent["ownerId"]) if agent is not None else None
    return web.json_response(store.categories(principal_id, owner))


def _delegation_owner(request: web.Request) -> Principal:
    principal = principal_for(request)
    if principal.kind != "human" or principal is LOCAL_PRINCIPAL:
        raise EndpointError(
            403,
            "authenticated-human-session-required",
            "An authenticated human session is required.",
        )
    return principal


@auth_routes.get("/api/auth/delegations", audience={"frontend", "operator"}, capability=None)
async def delegations(request: web.Request) -> web.Response:
    principal = _delegation_owner(request)
    return web.json_response(request.app[DELEGATIONS_KEY].list(principal.principal_id))


@dataclass(frozen=True)
class DelegationParams:
    delegation_id: str


@auth_routes.delete(
    "/api/auth/delegations/{delegationId}",
    audience={"frontend", "operator"},
    capability=None,
    params=DelegationParams,
)
async def revoke_delegation(request: web.Request, *, params: DelegationParams) -> web.Response:
    principal = _delegation_owner(request)
    if request.app[DELEGATIONS_KEY].revoke(principal.principal_id, params.delegation_id):
        request.app[PRINCIPAL_PERMISSIONS_KEY].forget(AGENT_ID_PREFIX + params.delegation_id)
    return web.json_response({"revoked": True})


@dataclass(frozen=True)
class DelegationBody:
    scope: str
    display_name: str
    session_id: str | None = None
    expires_in_seconds: int | None = None

    def __post_init__(self) -> None:
        if not 1 <= len(self.display_name.strip()) <= 64 or self.session_id == "":
            raise ValueError("Choose a display name and a non-empty session ID.")
        if self.expires_in_seconds is not None:
            try:
                if self.expires_in_seconds < 1 or not math.isfinite(
                    time.time() + self.expires_in_seconds
                ):
                    raise ValueError("Delegation lifetime must be a positive finite integer.")
            except OverflowError:
                raise ValueError("Delegation lifetime must be a positive finite integer.") from None


@auth_routes.post(
    "/api/auth/delegations",
    audience={"frontend", "operator"},
    capability=None,
    body=DelegationBody,
)
async def create_delegation(request: web.Request, *, body: DelegationBody) -> web.Response:
    if not request.app[SIGN_IN_REQUIRED_KEY]:
        raise EndpointError(
            403,
            "sign-in-required",
            "Agent limits need sign-in: without it every local caller has full access.",
        )
    principal = _delegation_owner(request)
    if body.scope not in principal.grants:
        raise EndpointError(400, "invalid-delegation", "Choose a scope granted to this principal.")
    return web.json_response(
        request.app[DELEGATIONS_KEY].mint(
            principal,
            body.scope,
            body.display_name.strip(),
            body.session_id,
            body.expires_in_seconds,
        ),
        status=201,
    )


@dataclass(frozen=True)
class SecretParams:
    name: str


@dataclass(frozen=True)
class SecretScope:
    scope: str = "account"

    def __post_init__(self) -> None:
        if self.scope not in ("account", "deployment"):
            raise ValueError("Choose Your account or Deployment")


@dataclass(frozen=True)
class SecretBody:
    value: str | None = field(metadata={"required": True})
    scope: str = "account"

    def __post_init__(self) -> None:
        SecretScope(self.scope)


@secret_routes.get("/api/secrets", audience={"frontend"}, capability=None)
async def secret_names(request: web.Request) -> web.Response:
    principal = principal_for(request)
    try:
        available = await asyncio.to_thread(request.app[SECRETS_KEY].names, principal)
    except SecretStoreError as exc:
        raise EndpointError(503, "secrets-unavailable", "Cannot access secret. Try again") from exc
    return web.json_response(
        {"names": available, "canManageDeployment": principal.is_operator}, headers=_HEADERS
    )


async def _secret(
    request: web.Request, name: str, *, scope: str | None = None, value: str | None = None
) -> web.Response:
    principal = principal_for(request)
    try:
        store = request.app[SECRETS_KEY]
        if scope is not None:
            await asyncio.to_thread(
                store.write,
                principal,
                name,
                value,
                scope=cast('Literal["account", "deployment"]', scope),
            )
        status = await asyncio.to_thread(store.status, principal, name)
        status["canManageDeployment"] = principal.is_operator
        return web.json_response(status, headers=_HEADERS)
    except PermissionError as exc:
        raise EndpointError(403, "secret-access-denied", "Secret access is not permitted") from exc
    except ValueError as exc:
        raise EndpointError(400, "invalid-secret", "Cannot access secret. Try again") from exc


@secret_routes.get(
    "/api/secrets/{name}", audience={"frontend"}, capability=None, params=SecretParams
)
async def secret(request: web.Request, *, params: SecretParams) -> web.Response:
    return await _secret(request, params.name)


@secret_routes.put(
    "/api/secrets/{name}",
    person_only=True,
    audience={"frontend"},
    capability=None,
    params=SecretParams,
    body=SecretBody,
)
async def write_secret(
    request: web.Request, *, params: SecretParams, body: SecretBody
) -> web.Response:
    return await _secret(request, params.name, scope=body.scope, value=body.value)


@secret_routes.delete(
    "/api/secrets/{name}",
    person_only=True,
    audience={"frontend"},
    capability=None,
    params=SecretParams,
    query=SecretScope,
)
async def delete_secret(
    request: web.Request, *, params: SecretParams, query: SecretScope
) -> web.Response:
    return await _secret(request, params.name, scope=query.scope)


async def _approve_all(snapshot: tuple[WorkerInfo, ...]) -> list[MachineIdentity | None]:
    async def approve(worker: WorkerInfo) -> MachineIdentity | None:
        return await worker.approve() if worker.approve is not None else None

    return list(await asyncio.gather(*(approve(worker) for worker in snapshot)))


def _install_account(request: web.Request, principal: Principal) -> InstallAccount | None:
    account = request.app.get(INSTALL_ACCOUNT_KEY)
    if (
        account is None
        or principal.kind != "human"
        or principal.delegation_id is not None
        or principal.issuer != account.issuer
    ):
        return None
    return account


async def _account_holder(request: web.Request, principal: Principal) -> bool:
    account = _install_account(request, principal)
    return account is not None and await account.subject() == principal.principal_id


async def _offer_stop(
    request: web.Request, principal: Principal, entries: list[dict[str, object]]
) -> None:
    if not any(entry["trustSource"] == "account" for entry in entries):
        return
    try:
        holder = await _account_holder(request, principal)
    except (ValueError, OSError):
        holder = False
    for entry in entries:
        entry["canStopTrust"] = holder and entry["trustSource"] == "account"


def _offline_mark(store: MachineTrustStore, principal: Principal, worker: WorkerInfo) -> bool:
    last = worker.last_machine_id
    if worker.machine_id is not None or last in (None, "local"):
        return False
    return store.trust_source(principal, last) == "marked" or (
        principal.is_operator
        and store.trust_source(principal, last, owner="deployment") == "marked"
    )


def _describe_machine(
    store: MachineTrustStore,
    principal: Principal,
    worker: WorkerInfo,
    approved: MachineIdentity | None,
) -> dict[str, object]:
    machine_id = worker.machine_id
    if machine_id is None and _offline_mark(store, principal, worker):
        # A lost machine's last authenticated identity keeps its mark clearable.
        machine_id = worker.last_machine_id
    source = store.trust_source(principal, machine_id, approved)
    if source is None and principal.is_operator:
        source = store.trust_source(principal, machine_id, approved, owner="deployment")
    return {
        "name": worker.name,
        "status": worker.status,
        "machineId": machine_id,
        "trusted": source is not None,
        "trustSource": source,
        "canStopTrust": False,
        "canChangeTrust": (
            principal.kind == "human"
            and principal.delegation_id is None
            and machine_id not in (None, "local")
            and source not in ("account", "service")
        ),
    }


def _machine_unavailable() -> EndpointError:
    return EndpointError(503, "machine-trust-unavailable", "Cannot access machine trust. Try again")


@machine_routes.get("/api/machines", audience={"frontend"}, capability=None)
async def machines(request: web.Request) -> web.Response:
    principal = principal_for(request)
    store = request.app[MACHINES_KEY]
    try:
        snapshot = tuple(request.app[STATE_KEY].workers())
        approvals = await _approve_all(snapshot)
        entries = await asyncio.to_thread(
            lambda: [
                _describe_machine(store, principal, worker, approved)
                for worker, approved in zip(snapshot, approvals, strict=True)
            ]
        )
    except (OSError, sqlite3.Error) as exc:
        raise _machine_unavailable() from exc
    await _offer_stop(request, principal, entries)
    return web.json_response({"machines": entries}, headers=_HEADERS)


@dataclass(frozen=True)
class MachineParams:
    name: str


@dataclass(frozen=True)
class MachineBody:
    machine_id: str


@dataclass(frozen=True)
class MachineTrustBody(MachineBody):
    trusted: bool


def _machine_principal(request: web.Request) -> Principal:
    principal = principal_for(request)
    if principal.kind != "human" or principal.delegation_id is not None:
        raise EndpointError(
            403, "machine-trust-denied", "Machine trust cannot be changed by this caller"
        )
    return principal


def _machine_changed() -> EndpointError:
    return EndpointError(
        409, "machine-changed", "The machine changed. Refresh before changing trust"
    )


@machine_routes.put(
    "/api/machines/{name}/trust",
    person_only=True,
    audience={"frontend"},
    capability=None,
    params=MachineParams,
    body=MachineTrustBody,
)
async def trust_machine(
    request: web.Request, *, params: MachineParams, body: MachineTrustBody
) -> web.Response:
    principal = _machine_principal(request)
    store = request.app[MACHINES_KEY]
    worker = next(
        (item for item in request.app[STATE_KEY].workers() if item.name == params.name), None
    )
    offline = (
        worker is not None
        and body.trusted is False
        and body.machine_id == worker.last_machine_id
        and await asyncio.to_thread(_offline_mark, store, principal, worker)
    )
    if worker is None or (
        not offline
        and (worker.machine_id in (None, "local") or body.machine_id != worker.machine_id)
    ):
        raise _machine_changed()
    try:
        await asyncio.to_thread(store.set_trusted, principal, body.machine_id, body.trusted)
        (approved,) = await _approve_all((worker,))
        entry = await asyncio.to_thread(_describe_machine, store, principal, worker, approved)
    except (OSError, sqlite3.Error) as exc:
        raise _machine_unavailable() from exc
    await _offer_stop(request, principal, [entry])
    return web.json_response(entry, headers=_HEADERS)


@dataclass(frozen=True)
class EmptyBody:
    """An object with no declared input fields."""


@dataclass(frozen=True)
class AccountProjectParams:
    project: str


@dataclass(frozen=True)
class AccountLinkBody:
    revision: int
    account_project: str | None = field(metadata={"required": True})

    def __post_init__(self) -> None:
        if self.account_project is not None:
            UUID(self.account_project)


AccountHandler = Callable[[web.Request], Awaitable[web.Response]]


@dataclass(frozen=True)
class AccountControls:
    """Native account operations supplied by the composed host."""

    status: AccountHandler
    projects: AccountHandler
    link: Callable[[web.Request, AccountProjectParams, AccountLinkBody], Awaitable[web.Response]]
    start: AccountHandler
    cancel: AccountHandler
    code: AccountHandler
    sign_out: AccountHandler


ACCOUNT_KEY: web.AppKey[AccountControls] = web.AppKey("account_controls")
account_routes = Routes("identity", error_headers={**_HEADERS, "Referrer-Policy": "no-referrer"})


@account_routes.get(
    "/api/account", audience={"frontend"}, capability="settings:read", operator=True
)
async def account(request: web.Request) -> web.Response:
    return await request.app[ACCOUNT_KEY].status(request)


@account_routes.get(
    "/api/account/projects", audience={"frontend"}, capability="settings:read", operator=True
)
async def account_projects(request: web.Request) -> web.Response:
    return await request.app[ACCOUNT_KEY].projects(request)


@account_routes.put(
    "/api/account/projects/{project}",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    params=AccountProjectParams,
    body=AccountLinkBody,
)
async def link_account_project(
    request: web.Request, *, params: AccountProjectParams, body: AccountLinkBody
) -> web.Response:
    return await request.app[ACCOUNT_KEY].link(request, params, body)


@account_routes.post(
    "/api/account/sign-in",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    body=EmptyBody,
)
async def start_account_sign_in(request: web.Request, *, body: EmptyBody) -> web.Response:
    return await request.app[ACCOUNT_KEY].start(request)


@account_routes.delete(
    "/api/account/sign-in",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
)
async def cancel_account_sign_in(request: web.Request) -> web.Response:
    return await request.app[ACCOUNT_KEY].cancel(request)


@account_routes.post(
    "/api/account/sign-in/code",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
)
async def account_sign_in_code(request: web.Request) -> web.Response:
    return await request.app[ACCOUNT_KEY].code(request)


@account_routes.post(
    "/api/account/sign-out",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    body=EmptyBody,
)
async def sign_out_account(request: web.Request, *, body: EmptyBody) -> web.Response:
    return await request.app[ACCOUNT_KEY].sign_out(request)


@machine_routes.post(
    "/api/machines/{name}/stop-trust",
    person_only=True,
    audience={"frontend"},
    capability=None,
    params=MachineParams,
    body=MachineBody,
)
async def stop_machine_trust(
    request: web.Request, *, params: MachineParams, body: MachineBody
) -> web.Response:
    principal = _machine_principal(request)
    account = _install_account(request, principal)
    if account is None:
        raise EndpointError(
            403, "machine-trust-denied", "Machine trust cannot be changed by this caller"
        )
    try:
        holder = await _account_holder(request, principal)
    except (ValueError, OSError) as exc:
        raise EndpointError(
            503, "account-unreachable", "Cannot reach your account. Try again"
        ) from exc
    if not holder:
        raise EndpointError(
            403, "machine-trust-denied", "Machine trust cannot be changed by this caller"
        )
    worker = next(
        (item for item in request.app[STATE_KEY].workers() if item.name == params.name), None
    )
    if (
        worker is None
        or worker.machine_id in (None, "local")
        or body.machine_id != worker.machine_id
    ):
        raise _machine_changed()
    (approved,) = await _approve_all((worker,))
    if (
        approved is None
        or approved.enrollment_id is None
        or approved.machine_class != "account"
        or approved.issuer != principal.issuer
        or approved.subject != principal.principal_id
    ):
        raise EndpointError(
            409, "machine-account-ended", "This machine is no longer signed in to your account"
        )
    try:
        await account.revoke_machine(approved.enrollment_id)
    except (ValueError, OSError) as exc:
        raise EndpointError(
            503, "account-unreachable", "Cannot reach your account. Try again"
        ) from exc
    try:
        (approved,) = await _approve_all((worker,))
        entry = await asyncio.to_thread(
            _describe_machine, request.app[MACHINES_KEY], principal, worker, approved
        )
    except (OSError, sqlite3.Error) as exc:
        raise _machine_unavailable() from exc
    await _offer_stop(request, principal, [entry])
    return web.json_response(entry, headers=_HEADERS)
