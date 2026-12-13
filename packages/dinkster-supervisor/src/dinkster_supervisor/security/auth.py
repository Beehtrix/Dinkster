"""Inbound principals, capabilities, and agent permission categories.

Agent token grants are intersected with the currently enabled categories.
The category model is defined by ``PERMISSION_CATEGORIES``; humans are never
masked. Session creation and ending are governed by session-level ownership,
not a category, because all session writes share one capability. Whether an
agent may end a session is therefore a session ACL concern.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import ipaddress
import json
import math
import re
import secrets
import sqlite3
import threading
import time
import tomllib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, cast

from aiohttp import web
from aiohttp.web_urldispatcher import ResourceRoute, SystemRoute
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_library import LibraryClient, LibraryError
from dinkster_security.principals import Principal as Principal
from dinkster_token_verifier import TokenVerifier  # pyright: ignore[reportMissingTypeStubs]

from .forwarding import (
    CALLER_HEADER,
    ForwardedCaller,
    sign_caller,
    verify_caller,
)
from .machine_access import MACHINE_KEY_PREFIX, MachineAccessPolicy, required_machine_permission
from .signatures import canonical

_BEARER_TOKEN = re.compile(r"[A-Za-z0-9\-._~+/]+=*")
_DELEGATION_TOKEN_PREFIX = "dinkster_delegate_"
_AUTHENTICATED = object()
WS_TICKET_TTL_SECONDS = 30

FRONTEND_ROUTE_NAME = "browser-frontend"

SINGLE_ENGINE_ACTIONS = frozenset(
    {
        ("POST", "/memory/shed"),
        ("POST", "/memory/free"),
        ("POST", "/cache/trim"),
        ("POST", "/api/generation/models/load"),
        ("POST", "/api/generation/models/unload"),
    }
)

CAPABILITIES = frozenset(
    {
        "jobs:submit",
        "jobs:read",
        "jobs:cancel",
        "history:read",
        "history:write",
        "assets:read",
        "assets:write",
        "settings:read",
        "settings:write",
        "sessions:read",
        "sessions:write",
        "queue:control",
        "memory:read",
        "cache:read",
        "training:read",
        "principals:manage",
        "secrets:use",
    }
)
_ENGINE_ADMIN_CAPABILITIES = frozenset({"settings:write", "principals:manage", "secrets:use"})

PERMISSION_CATEGORIES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "edit": frozenset({"sessions:write", "history:write"}),
        "execute": frozenset({"jobs:submit", "jobs:cancel", "secrets:use"}),
        "read": frozenset(
            {
                "jobs:read",
                "history:read",
                "sessions:read",
                "settings:read",
                "assets:read",
                "memory:read",
                "cache:read",
                "training:read",
            }
        ),
        "assets": frozenset({"assets:write"}),
        "settings": frozenset({"settings:write"}),
        "queue": frozenset({"queue:control"}),
    }
)
AGENT_PERMISSION_DEFAULTS: Mapping[str, bool] = MappingProxyType(
    {
        "edit": True,
        "execute": True,
        "read": True,
        "assets": True,
        "settings": False,
        "queue": False,
    }
)


def _federated_error(
    code: str,
    reason: str,
    status: int,
    *,
    headers: Mapping[str, str] | None = None,
) -> web.Response:
    body = {"contractVersion": 1, "error": {"code": code, "reason": reason}}
    return web.json_response(body, status=status, headers=headers)


class AuthError(ValueError):
    """An inbound authentication configuration is malformed."""


class Authenticator(Protocol):
    """Resolve one opaque bearer credential without framework coupling."""

    async def authenticate(self, token: str) -> Principal | None: ...


class BrowserAuthenticator(Protocol):
    """Authenticate an initiating browser and recheck its session on live streams."""

    def authenticate(self, request: web.Request) -> Principal | None: ...

    def authenticate_cookie(
        self, token: str | None, *, origin_allowed: bool, path: str
    ) -> Principal | None: ...

    def cookie_owner(self, token: str | None) -> str | None: ...

    def current(self, principal: Principal) -> bool: ...

    def owner(self, request: web.Request) -> str | None: ...

    def transitioned(self, principal: Principal, request_id: str) -> bool: ...


BROWSER_AUTH_KEY: web.AppKey[BrowserAuthenticator] = web.AppKey("browser_auth")
# Exact browser origins the operator allows, never "*". Behind a proxy such as
# the supervisor, the browser's origin is not this server's own Host.
BROWSER_ORIGINS_KEY: web.AppKey[frozenset[str]] = web.AppKey("browser_origins")


class StaticBearerAuthenticator:
    """Operator-managed static bearer credentials loaded from auth.toml."""

    def __init__(self, principals: Mapping[str, Principal]) -> None:
        self._principals = {
            hashlib.sha256(token.encode()).hexdigest(): principal
            for token, principal in principals.items()
        }

    @classmethod
    def from_token_digests(cls, principals: Mapping[str, Principal]) -> StaticBearerAuthenticator:
        if any(re.fullmatch("[0-9a-f]{64}", digest) is None for digest in principals):
            raise AuthError("invalid static credential digest")
        authenticator = cls({})
        authenticator._principals = dict(principals)
        return authenticator

    def native_configuration(self) -> dict[str, object]:
        """Loaded credentials for OS-private handoff, never public status or logs."""
        tokens: dict[str, object] = {}
        for digest, principal in self._principals.items():
            record = {field.name: getattr(principal, field.name) for field in fields(Principal)}
            record["grants"] = {scope: sorted(grants) for scope, grants in principal.grants.items()}
            record["machine_permissions"] = sorted(principal.machine_permissions)
            tokens[digest] = record
        return {"kind": "static", "tokenDigests": tokens}

    async def authenticate(self, token: str) -> Principal | None:
        # Compare opaque secrets without reflecting them in diagnostics.
        if _BEARER_TOKEN.fullmatch(token) is None:
            return None
        digest = hashlib.sha256(token.encode()).hexdigest()
        found = None
        for candidate, principal in self._principals.items():
            if secrets.compare_digest(digest, candidate):
                found = principal
        return found

    def known_principals(self) -> tuple[Principal, ...]:
        """Return known identities without exposing their bearer tokens."""
        by_id: dict[str, Principal] = {}
        for principal in self._principals.values():
            by_id.setdefault(principal.principal_id, principal)
        return tuple(sorted(by_id.values(), key=lambda principal: principal.principal_id))

    def principal(self, principal_id: str) -> Principal | None:
        """Look up a known identity by public principal ID."""
        return next(
            (
                principal
                for principal in self._principals.values()
                if principal.principal_id == principal_id
            ),
            None,
        )


class TokenAuthenticator:
    """Verify identity-service access tokens against its cached JWKS.

    Every account administers its own identity projects, so engine
    administration capabilities count only in ``owner_scope``, the identity
    scope this engine belongs to. Without one, no identity token administers
    the engine.
    """

    def __init__(
        self, jwks_url: str, issuer: str, audience: str, owner_scope: str | None = None
    ) -> None:
        self._jwks_url = jwks_url
        self._issuer = issuer
        self._audience = audience
        self._verifier = TokenVerifier(
            jwks_url=jwks_url,
            issuer=issuer,
            audience=audience,
        )
        self._owner_scope = owner_scope

    def native_configuration(self) -> dict[str, object]:
        return {
            "kind": "identity",
            "jwksUrl": self._jwks_url,
            "issuer": self._issuer,
            "audience": self._audience,
            "ownerScope": self._owner_scope,
        }

    async def authenticate(self, token: str) -> Principal | None:
        verified = await self._verifier.verify(token)
        if verified is None:
            return None
        # Read expiry only after the verifier has checked this exact JWT.
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return Principal(
            principal_id=verified.principal_id,
            grants={
                scope: capabilities
                if scope == self._owner_scope
                else frozenset(capabilities) - _ENGINE_ADMIN_CAPABILITIES
                for scope, capabilities in verified.grants.items()
            },
            kind=verified.kind,
            expires_at=float(claims["exp"]),
            verified_jwt=True,
            issuer=self._issuer,
        )


class CompositeAuthenticator:
    """Try inbound credential authenticators in operator-defined order."""

    def __init__(self, *authenticators: Authenticator) -> None:
        if not authenticators:
            raise ValueError("at least one authenticator is required")
        self._authenticators = authenticators

    def native_configuration(self) -> dict[str, object]:
        return {
            "kind": "composite",
            "authenticators": [
                authentication_configuration(component) for component in self._authenticators
            ],
        }

    async def authenticate(self, token: str) -> Principal | None:
        for authenticator in self._authenticators:
            principal = await authenticator.authenticate(token)
            if principal is not None:
                return principal
        return None

    @property
    def static_authenticator(self) -> StaticBearerAuthenticator | None:
        """Return the static component used by principal administration."""
        return next(
            (
                authenticator
                for authenticator in self._authenticators
                if isinstance(authenticator, StaticBearerAuthenticator)
            ),
            None,
        )


def authentication_configuration(authenticator: Authenticator | None) -> dict[str, object]:
    """Capture loaded credentials for OS-private handoff, never public status or logs."""
    if authenticator is None:
        return {"kind": "none"}
    if isinstance(
        authenticator, StaticBearerAuthenticator | TokenAuthenticator | CompositeAuthenticator
    ):
        return authenticator.native_configuration()
    raise AuthError("unsupported authentication handoff")


def authentication_fingerprint(authenticator: Authenticator | None) -> str:
    """Compare loaded authentication across a private launch without sharing credentials."""
    return hashlib.sha256(canonical(authentication_configuration(authenticator))).hexdigest()


def authenticator_from_configuration(configuration: dict[str, object]) -> Authenticator | None:
    """Restore an OS-private configuration without rereading mutable startup files."""
    kind = configuration.get("kind")
    if kind == "none" and set(configuration) == {"kind"}:
        return None
    if kind == "static" and set(configuration) == {"kind", "tokenDigests"}:
        tokens = _object(configuration["tokenDigests"], "authentication token digests")
        principals = {
            token: Principal(**cast("dict[str, Any]", _object(record, "authentication principal")))
            for token, record in tokens.items()
        }
        return StaticBearerAuthenticator.from_token_digests(principals)
    if kind == "identity" and set(configuration) == {
        "kind",
        "jwksUrl",
        "issuer",
        "audience",
        "ownerScope",
    }:
        values = [configuration[name] for name in ("jwksUrl", "issuer", "audience")]
        owner_scope = configuration["ownerScope"]
        if all(isinstance(value, str) and value for value in values) and (
            owner_scope is None or isinstance(owner_scope, str)
        ):
            return TokenAuthenticator(*cast("list[str]", values), owner_scope=owner_scope)
    if kind == "composite" and set(configuration) == {"kind", "authenticators"}:
        components = configuration["authenticators"]
        if isinstance(components, list) and components:
            restored = [
                authenticator_from_configuration(_object(component, "authentication component"))
                for component in cast("list[object]", components)
            ]
            if all(component is not None for component in restored):
                return CompositeAuthenticator(*cast("list[Authenticator]", restored))
    raise AuthError("invalid authentication handoff")


def _authority_request(
    library: LibraryClient | Callable[[], LibraryClient], operation: str, **arguments: object
) -> dict[str, object]:
    try:
        if callable(library):
            library = library()
        return library.call(operation, **arguments)
    except LibraryError as exc:
        if exc.code == "stale":
            raise web.HTTPConflict(
                text='{"error":"permissions-changed"}', content_type="application/json"
            ) from exc
        if exc.code == "limit":
            raise web.HTTPTooManyRequests(
                text='{"error":"delegation-limit"}', content_type="application/json"
            ) from exc
        raise web.HTTPServiceUnavailable(
            text='{"error":"authorization-store-unavailable"}', content_type="application/json"
        ) from exc


class PrincipalPermissionStore:
    """Explicit agent permission overrides in memory, SQLite or a library helper."""

    def __init__(
        self, path: str | Path | LibraryClient | Callable[[], LibraryClient] | None = None
    ) -> None:
        self.path = path
        self._helper = path if isinstance(path, LibraryClient) or callable(path) else None
        if isinstance(self._helper, LibraryClient) and "permissions" not in cast(
            "list[str]", self._helper.hello["capabilities"]
        ):
            raise ValueError("library helper does not support permissions")
        self._lock = threading.Lock()
        self._values: dict[str, dict[str, bool]] = {}
        self._revisions: dict[str, int] = {}
        self._conn: sqlite3.Connection | None = None
        if path is not None and not isinstance(path, LibraryClient) and not callable(path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            with self._lock, self._conn:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS principal_permissions (
                        principal_id TEXT NOT NULL,
                        category TEXT NOT NULL,
                        enabled INTEGER NOT NULL,
                        PRIMARY KEY (principal_id, category)
                    )
                    """
                )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _read_shared(self, principal_id: str) -> dict[str, bool]:
        assert self._helper is not None
        record = cast(
            "dict[str, object]",
            _authority_request(self._helper, "permissions.get", principalId=principal_id)[
                "permissions"
            ],
        )
        self._revisions[principal_id] = cast(int, record["revision"])
        return cast("dict[str, bool]", record["values"])

    def categories(self, principal_id: str) -> dict[str, bool]:
        resolved = dict(AGENT_PERMISSION_DEFAULTS)
        with self._lock:
            if self._helper is not None:
                resolved.update(self._read_shared(principal_id))
            elif self._conn is None:
                resolved.update(self._values.get(principal_id, {}))
            else:
                rows = self._conn.execute(
                    "SELECT category, enabled FROM principal_permissions WHERE principal_id = ?",
                    (principal_id,),
                ).fetchall()
                resolved.update({str(category): bool(enabled) for category, enabled in rows})
        return resolved

    def update(self, principal_id: str, changes: Mapping[str, bool]) -> None:
        with self._lock:
            if self._helper is not None:
                if principal_id not in self._revisions:
                    self._read_shared(principal_id)
                record = cast(
                    "dict[str, object]",
                    _authority_request(
                        self._helper,
                        "permissions.patch",
                        principalId=principal_id,
                        revision=self._revisions[principal_id],
                        patch=dict(changes),
                    )["permissions"],
                )
                self._revisions[principal_id] = cast(int, record["revision"])
                return
            if self._conn is None:
                self._values.setdefault(principal_id, {}).update(changes)
                return
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO principal_permissions (principal_id, category, enabled)"
                    " VALUES (?, ?, ?)"
                    " ON CONFLICT(principal_id, category) DO UPDATE SET enabled = excluded.enabled",
                    [
                        (principal_id, category, int(enabled))
                        for category, enabled in changes.items()
                    ],
                )

    def apply(self, principal: Principal) -> Principal:
        """Derive the effective request principal from token grants and toggles."""
        if principal.kind == "human":
            return principal
        categories = self.categories(principal.principal_id)
        allowed = frozenset(
            capability
            for category, capabilities in PERMISSION_CATEGORIES.items()
            if categories[category]
            for capability in capabilities
        )
        return replace(
            principal,
            grants={
                scope: capabilities & allowed for scope, capabilities in principal.grants.items()
            },
        )


LOCAL_PRINCIPAL = Principal(
    principal_id="local",
    grants={"local": CAPABILITIES},
    local=True,
)
PRINCIPAL_KEY: web.RequestKey[Principal] = web.RequestKey("dinkster_principal")
_RAW_PRINCIPAL_KEY: web.RequestKey[Principal] = web.RequestKey("dinkster_raw_principal")
_FORWARDED_CALLER_KEY: web.RequestKey[ForwardedCaller] = web.RequestKey("forwarded_caller")
_LOCAL_CALLER_KEY: web.RequestKey[bool] = web.RequestKey("local_caller")
_CREDENTIAL_CALLER_KEY: web.RequestKey[bool] = web.RequestKey("credential_caller")
_MACHINE_ACCESS_KEY: web.AppKey[MachineAccessPolicy] = web.AppKey("machine_access")
_FORWARD_SIGNER_KEY: web.AppKey[Ed25519PrivateKey] = web.AppKey("forward_signer")
_REQUEST_ID_KEY: web.RequestKey[str] = web.RequestKey("entry_request_id")
_BROWSER_ORIGIN_KEY: web.RequestKey[str | None] = web.RequestKey("entry_browser_origin")


def entry_request_id(request: web.Request) -> str:
    """Name the entry request across private hops without accepting a client ID."""
    forwarded = request.get(_FORWARDED_CALLER_KEY)
    if forwarded is not None:
        return forwarded.request_id
    if _REQUEST_ID_KEY not in request:
        request[_REQUEST_ID_KEY] = secrets.token_hex(16)
    return request[_REQUEST_ID_KEY]


def entry_origin(request: web.Request) -> str:
    """The public listener's origin, never a client-supplied forwarding header."""
    forwarded = request.get(_FORWARDED_CALLER_KEY)
    if forwarded is not None and forwarded.request_origin is not None:
        return forwarded.request_origin
    return f"{request.scheme}://{request.host}"


def browser_origin_for(request: web.Request) -> str | None:
    """The Origin header admitted by the entry's browser boundary."""
    forwarded = request.get(_FORWARDED_CALLER_KEY)
    if forwarded is not None:
        return forwarded.browser_origin
    return request.get(_BROWSER_ORIGIN_KEY, request.headers.get("Origin"))


def browser_owner_for(request: web.Request) -> str | None:
    """Read the entry's browser binding, including ownership of pending sign-in.

    None means no cookie; an empty string means a stale or unknown cookie.
    Neither grants account identity or resource authority.
    """
    native = request.get(_NATIVE_CALLER_KEY)
    if native is not None:
        return native.browser_owner
    forwarded = request.get(_FORWARDED_CALLER_KEY)
    if forwarded is not None:
        return forwarded.browser_owner
    authority = request.get(_REQUEST_AUTHORITY_KEY)
    browser = authority.browser if authority is not None else request.app.get(BROWSER_AUTH_KEY)
    return browser.owner(request) if browser is not None else None


async def forwarding_headers(request: web.Request, *, target: str | None = None) -> dict[str, str]:
    """Replace private caller headers with this entry's signed resolved authority."""
    headers = {k: v for k, v in request.headers.items() if k.lower() != CALLER_HEADER.lower()}
    authority = request.get(_REQUEST_AUTHORITY_KEY)
    key = authority.signer if authority is not None else request.app.get(_FORWARD_SIGNER_KEY)
    if key is not None:
        principal = await require_current_forwarding_authority(request)
        assert principal is not None
        forwarded = request.get(_FORWARDED_CALLER_KEY)
        # The public listener validates the browser origin. A private hop is
        # authenticated by this signature, not the browser's cookies or origin.
        headers = {
            k: v
            for k, v in headers.items()
            if k.lower() not in {"authorization", "cookie", "origin", "x-dinkster-actor-kind"}
        }
        headers[CALLER_HEADER] = sign_caller(
            key,
            principal,
            method=request.method,
            target=request.rel_url.raw_path_qs if target is None else target,
            local_to_machine=request[_LOCAL_CALLER_KEY],
            machine_access_enabled=machine_access_enabled(request),
            expires_at=forwarded.expires_at if forwarded is not None else None,
            browser_owner=browser_owner_for(request),
            request_id=entry_request_id(request),
            request_origin=entry_origin(request),
            browser_origin=browser_origin_for(request),
        )
    return headers


async def require_current_forwarding_authority(
    request: web.Request, *, response: bool = False
) -> Principal | None:
    """Stop forwarding before releasing data under changed entry permissions."""
    native = request.get(_NATIVE_CALLER_KEY)
    if native is not None:
        return await native.current(response=response)
    authority = request.get(_REQUEST_AUTHORITY_KEY)
    signer = authority.signer if authority is not None else request.app.get(_FORWARD_SIGNER_KEY)
    if signer is None:
        return
    current = principal_for(request)
    browser = authority.browser if authority is not None else request.app.get(BROWSER_AUTH_KEY)
    if (
        response
        and current.authorization_error == "account-session-ended"
        and browser is not None
        and browser.transitioned(request[PRINCIPAL_KEY], entry_request_id(request))
        and (request.method, request.path)
        in {
            ("POST", "/api/account/sign-in"),
            ("DELETE", "/api/account/sign-in"),
            ("POST", "/api/account/sign-out"),
        }
    ):
        # Only the request recorded as ending this binding may finish its
        # cookie transition. A no-op or unrelated revocation gets no exception.
        return current
    if current != request[PRINCIPAL_KEY]:
        if request.transport is not None:
            request.transport.close()
        raise web.HTTPForbidden(text="caller authority changed")
    return current


def machine_access_enabled(request: web.Request) -> bool:
    """Whether the entry resolved machine permissions for this request."""
    native = request.get(_NATIVE_CALLER_KEY)
    if native is not None:
        return native.machine_access_enabled
    forwarded = request.get(_FORWARDED_CALLER_KEY)
    authority = request.get(_REQUEST_AUTHORITY_KEY)
    return (
        forwarded.machine_access_enabled
        if forwarded is not None
        else authority.machine_access is not None
        if authority is not None
        else _MACHINE_ACCESS_KEY in request.app
    )


def caller_is_local(request: web.Request) -> bool:
    """Read the entry's locality, preserved across authenticated private hops."""
    return request[_LOCAL_CALLER_KEY]


async def require_current_machine_permission(request: web.Request) -> None:
    """Recheck the route's machine permission immediately before a side effect."""
    permission = required_machine_permission(request.method, request.path)
    if permission is None or not machine_access_enabled(request):
        return
    native = request.get(_NATIVE_CALLER_KEY)
    principal = await native.current() if native is not None else principal_for(request)
    permission = required_machine_permission(
        request.method, request.path, principal.machine_permissions
    )
    if permission not in principal.machine_permissions:
        raise web.HTTPForbidden(
            text=json.dumps({"error": "machine-permission-required", "permission": permission}),
            content_type="application/json",
        )


def principal_for(request: web.Request) -> Principal:
    """Read current resource and machine authority from the entry's caller."""
    native = request.get(_NATIVE_CALLER_KEY)
    if native is not None:
        return native.principal
    principal = _resource_principal_for(request)
    authority = request.get(_REQUEST_AUTHORITY_KEY)
    policy = (
        authority.machine_access if authority is not None else request.app.get(_MACHINE_ACCESS_KEY)
    )
    if policy is None or _FORWARDED_CALLER_KEY in request:
        return principal
    permissions: frozenset[str] = (
        policy.permissions_for(
            principal,
            local_to_machine=request[_LOCAL_CALLER_KEY],
            authenticated=request[_CREDENTIAL_CALLER_KEY],
        )
        if principal.authorization_error is None
        and (principal.expires_at is None or principal.expires_at > time.time())
        else frozenset()
    )
    return replace(principal, machine_permissions=permissions)


def _resource_principal_for(request: web.Request) -> Principal:
    """Read the request-bound principal; there is no ambient identity."""
    forwarded = request.get(_FORWARDED_CALLER_KEY)
    if forwarded is not None:
        principal = forwarded.principal
        # Assertion expiry bounds admission. The entry retains the connection
        # and closes it when its caller's authority changes.
        if principal.expires_at is not None and time.time() >= principal.expires_at:
            return replace(principal, grants={}, authorization_error="authorization-expired")
        return principal
    principal = request[PRINCIPAL_KEY]
    if principal is LOCAL_PRINCIPAL:
        return principal
    if _RAW_PRINCIPAL_KEY not in request:
        return principal
    principal = request[_RAW_PRINCIPAL_KEY]
    authority = request[_REQUEST_AUTHORITY_KEY]
    return authority.current(
        principal, stream=request.headers.get("Upgrade", "").lower() == "websocket"
    )


def authorization_reason(principal: Principal) -> str:
    """Encode a socket-safe authorization reason with revocation identity."""
    reason = principal.authorization_error or "authorization-expired"
    if reason == "delegation-revoked" and principal.delegation_id is not None:
        return f"{reason}:{principal.delegation_id}"
    return reason


def resolve_scope(principal: Principal, capability: str, explicit_scope: object | None) -> str:
    """Resolve an optional resource scope or raise the public RBAC refusal."""
    if explicit_scope is not None:
        if (
            not isinstance(explicit_scope, str)
            or not explicit_scope
            or explicit_scope != explicit_scope.strip()
            or any(ch.isspace() for ch in explicit_scope)
        ):
            raise web.HTTPBadRequest(
                text='{"error": "scope must be a non-empty whitespace-free string"}',
                content_type="application/json",
            )
        if principal.local and principal.allows(capability):
            return explicit_scope
        if not principal.allows_in(explicit_scope, capability):
            raise web.HTTPForbidden(
                text=json.dumps(
                    {
                        "error": "capability-required",
                        "capability": capability,
                        "scope": explicit_scope,
                        "message": f"scope {explicit_scope} requires {capability}",
                    }
                ),
                content_type="application/json",
            )
        return explicit_scope
    if principal.local:
        return "local"
    scopes = sorted(principal.scopes_for(capability))
    if len(scopes) == 1:
        return scopes[0]
    raise web.HTTPBadRequest(
        text=json.dumps(
            {
                "error": "scope-required",
                "capability": capability,
                "scopes": scopes,
                "message": "an explicit scope is required",
            }
        ),
        content_type="application/json",
    )


class WebSocketTicketStore:
    """Short-lived, single-use browser WebSocket credentials."""

    def __init__(self) -> None:
        self._tickets: dict[str, tuple[Principal, float]] = {}

    def mint(self, principal: Principal) -> str:
        self._sweep()
        ticket = secrets.token_urlsafe(32)
        self._tickets[ticket] = (principal, time.monotonic() + WS_TICKET_TTL_SECONDS)
        return ticket

    def redeem(self, ticket: str) -> Principal | None:
        now = time.monotonic()
        found = self._tickets.pop(ticket, None)
        self._sweep(now)
        if found is None or found[1] <= now:
            return None
        return found[0]

    def _sweep(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        for ticket, (_, expiry) in list(self._tickets.items()):
            if expiry <= current:
                del self._tickets[ticket]


WS_TICKETS_KEY: web.AppKey[WebSocketTicketStore] = web.AppKey("ws_tickets")


async def handle_ws_ticket(request: web.Request) -> web.Response:
    if (native := request.get(_NATIVE_CALLER_KEY)) is not None:
        return await native.security_response()
    return request[_REQUEST_AUTHORITY_KEY].issue_ws_ticket(request[_RAW_PRINCIPAL_KEY])


def _object(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise AuthError(f"{where} must be a table")
    return {str(key): item for key, item in cast("Mapping[object, object]", value).items()}


def _exact_keys(body: Mapping[str, object], expected: set[str], where: str) -> None:
    if set(body) != expected:
        raise AuthError(f"{where} must contain exactly {sorted(expected)}, got {sorted(body)}")


def _token_entry_keys(body: Mapping[str, object], where: str) -> None:
    required = {"token", "principalId", "grants"}
    allowed = required | {"kind"}
    if not required <= set(body) or not set(body) <= allowed:
        raise AuthError(
            f"{where} must contain {sorted(required)} and optional 'kind', got {sorted(body)}"
        )


def load_authenticator(path: Path) -> StaticBearerAuthenticator:
    """Load a strict v1 static-token file or refuse startup loudly."""
    try:
        raw = tomllib.loads(path.read_text("utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise AuthError(f"{path}: invalid auth TOML: {exc}") from exc
    body = _object(raw, str(path))
    _exact_keys(body, {"version", "tokens"}, str(path))
    if type(body["version"]) is not int or body["version"] != 1:
        raise AuthError(f"{path}: version must be 1")
    raw_tokens = body["tokens"]
    if not isinstance(raw_tokens, list) or not raw_tokens:
        raise AuthError(f"{path}: tokens must be a non-empty array of tables")

    principals: dict[str, Principal] = {}
    principal_kinds: dict[str, str] = {}
    for index, raw_entry in enumerate(cast("list[object]", raw_tokens)):
        where = f"{path}: tokens[{index}]"
        entry = _object(raw_entry, where)
        _token_entry_keys(entry, where)
        token = entry["token"]
        principal_id = entry["principalId"]
        kind = entry.get("kind", "human")
        if not isinstance(token, str) or _BEARER_TOKEN.fullmatch(token) is None:
            raise AuthError(f"{where}.token must use the Bearer token character set")
        if token in principals:
            raise AuthError(f"{path}: duplicate bearer token at tokens[{index}]")
        if (
            not isinstance(principal_id, str)
            or not principal_id
            or principal_id != principal_id.strip()
        ):
            raise AuthError(f"{where}.principalId must be a non-empty trimmed string")
        if kind not in {"human", "agent"}:
            raise AuthError(f"{where}.kind must be 'human' or 'agent'")
        previous_kind = principal_kinds.setdefault(principal_id, cast(str, kind))
        if previous_kind != kind:
            raise AuthError(
                f"{where}.kind must match other tokens for principalId {principal_id!r}"
            )
        raw_grants = _object(entry["grants"], f"{where}.grants")
        if not raw_grants:
            raise AuthError(f"{where}.grants must contain at least one scope")
        grants: dict[str, frozenset[str]] = {}
        for scope, raw_capabilities in raw_grants.items():
            if not scope or scope != scope.strip() or any(ch.isspace() for ch in scope):
                raise AuthError(f"{where}.grants scope names must be whitespace-free")
            if not isinstance(raw_capabilities, list):
                raise AuthError(f"{where}.grants[{scope!r}] must be an array of strings")
            capability_items = cast("list[object]", raw_capabilities)
            if not all(isinstance(item, str) for item in capability_items):
                raise AuthError(f"{where}.grants[{scope!r}] must be an array of strings")
            capabilities = cast("list[str]", capability_items)
            unknown = set(capabilities) - CAPABILITIES
            if unknown:
                raise AuthError(
                    f"{where}.grants[{scope!r}] has unknown capabilities: {sorted(unknown)}"
                )
            if len(set(capabilities)) != len(capabilities):
                raise AuthError(f"{where}.grants[{scope!r}] contains duplicates")
            grants[scope] = frozenset(capabilities)
        principals[token] = Principal(
            principal_id=principal_id, grants=grants, kind=cast(str, kind)
        )
    return StaticBearerAuthenticator(principals)


async def handle_principals(request: web.Request) -> web.Response:
    if (native := request.get(_NATIVE_CALLER_KEY)) is not None:
        return await native.security_response()
    return request[_REQUEST_AUTHORITY_KEY].list_principals(
        principal_for(request), machine_permissions=machine_access_enabled(request)
    )


async def _current_security_writer(request: web.Request) -> Principal:
    await require_current_machine_permission(request)
    principal = principal_for(request)
    if principal.authorization_error is not None or (
        principal.expires_at is not None and principal.expires_at <= time.time()
    ):
        raise web.HTTPForbidden(
            text=json.dumps({"error": authorization_reason(principal)}),
            content_type="application/json",
        )
    return principal


async def handle_principal_permissions(request: web.Request) -> web.Response:
    if (native := request.get(_NATIVE_CALLER_KEY)) is not None:
        return await native.security_response(read_body=request.json)
    return await request[_REQUEST_AUTHORITY_KEY].set_principal_permissions(
        principal_for(request),
        request.match_info["principal_id"],
        machine_permissions=machine_access_enabled(request),
        read_body=request.json,
        current_writer=lambda: _current_security_writer(request),
    )


PRINCIPAL_PERMISSIONS_KEY: web.AppKey[PrincipalPermissionStore] = web.AppKey(
    "principal_permissions"
)
_KNOWN_PRINCIPALS_KEY: web.AppKey[dict[str, Principal]] = web.AppKey("known_principals")


class VerifiedUserSessions:
    """Recent human JWT authority; restarting intentionally clears freshness."""

    def __init__(self, freshness_seconds: float = 600) -> None:
        if not math.isfinite(freshness_seconds) or freshness_seconds <= 0:
            raise ValueError("user session freshness must be positive and finite")
        self.freshness_seconds = freshness_seconds
        self._users: dict[str, tuple[Principal, float]] = {}
        self._next_sweep = time.monotonic()

    def verified(self, principal: Principal) -> None:
        if (
            principal.verified_jwt
            and principal.kind == "human"
            and principal.delegation_id is None
            and principal.expires_at is not None
            and principal.expires_at > time.time()
        ):
            now = time.monotonic()
            if now >= self._next_sweep:
                self._users = {
                    owner: session
                    for owner, session in self._users.items()
                    if now - session[1] < self.freshness_seconds
                }
                self._next_sweep = now + self.freshness_seconds
            self._users[principal.principal_id] = (principal, now)

    def current(self, principal_id: str) -> Principal | None:
        found = self._users.get(principal_id)
        if found is None or time.monotonic() - found[1] >= self.freshness_seconds:
            return None
        return found[0]


USER_SESSIONS_KEY: web.AppKey[VerifiedUserSessions] = web.AppKey("verified_user_sessions")


class DelegationStore:
    """Durable hash-only credentials with owner permissions stored by principal."""

    def __init__(
        self, path: str | Path | LibraryClient | Callable[[], LibraryClient] | None = None
    ) -> None:
        self._helper = path if isinstance(path, LibraryClient) or callable(path) else None
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if self._helper is not None:
            if isinstance(self._helper, LibraryClient) and "delegations" not in cast(
                "list[str]", self._helper.hello["capabilities"]
            ):
                raise ValueError("library helper does not support delegations")
            return
        if path is not None:
            assert not isinstance(path, LibraryClient) and not callable(path)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(path) if path is not None else ":memory:", check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS delegations (
                    id TEXT PRIMARY KEY,
                    principal_id TEXT NOT NULL,
                    agent_principal_id TEXT NOT NULL UNIQUE,
                    credential_hash TEXT NOT NULL UNIQUE,
                    scope TEXT NOT NULL,
                    session_id TEXT,
                    display_name TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL,
                    revoked_at REAL
                )"""
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _find(self, identifier: str, *, credential: bool = False) -> dict[str, object] | None:
        with self._lock:
            if self._helper is not None:
                return cast(
                    "dict[str, object] | None",
                    _authority_request(
                        self._helper,
                        "delegations.lookup" if credential else "delegations.get",
                        **({"credentialHash": identifier} if credential else {"id": identifier}),
                    )["delegation"],
                )
            assert self._conn is not None
            row = self._conn.execute(
                "SELECT id, principal_id AS principalId, scope, session_id AS sessionId, "
                "display_name AS displayName, expires_at AS expiresAt, revoked_at AS revokedAt "
                "FROM delegations WHERE " + ("credential_hash" if credential else "id") + " = ?",
                (identifier,),
            ).fetchone()
            return dict(row) if row is not None else None

    def authorization_error(self, delegation_id: str) -> str | None:
        row = self._find(delegation_id)
        expiry = cast("float | None", row.get("expiresAt")) if row else None
        if row is None or (expiry is not None and expiry <= time.time()):
            return "authorization-expired"
        return "delegation-revoked" if row.get("revokedAt") is not None else None

    def authenticate(self, token: str) -> Principal | None:
        row = self._find(hashlib.sha256(token.encode()).hexdigest(), credential=True)
        expiry = cast("float | None", row.get("expiresAt")) if row else None
        if row is None or (expiry is not None and expiry <= time.time()):
            return None
        return Principal(
            cast(str, row["principalId"]),
            {cast(str, row["scope"]): frozenset()},
            kind="agent",
            delegation_id=cast(str, row["id"]),
            session_id=cast("str | None", row.get("sessionId")),
            display_name=cast(str, row["displayName"]),
            expires_at=expiry,
            authorization_error=(
                "delegation-revoked" if row.get("revokedAt") is not None else None
            ),
        )

    def list(self, principal_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows: list[dict[str, object]] = []
            if self._helper is not None:
                cursor = None
                while True:
                    page = _authority_request(
                        self._helper, "delegations.list", principalId=principal_id, cursor=cursor
                    )
                    rows.extend(cast("list[dict[str, object]]", page["items"]))
                    cursor = cast("str | None", page["cursor"])
                    if cursor is None:
                        break
            else:
                assert self._conn is not None
                rows = [
                    dict(row)
                    for row in self._conn.execute(
                        "SELECT id, agent_principal_id AS agentPrincipalId, "
                        "display_name AS displayName, scope, session_id AS sessionId, "
                        "created_at AS createdAt, expires_at AS expiresAt "
                        "FROM delegations WHERE principal_id = ? AND revoked_at IS NULL "
                        "ORDER BY created_at, id",
                        (principal_id,),
                    ).fetchall()
                ]
        return [
            {
                "id": row["id"],
                "agentPrincipalId": row["agentPrincipalId"],
                "displayName": row["displayName"],
                "scope": row["scope"],
                "sessionId": row.get("sessionId"),
                "createdAt": row["createdAt"],
                "kind": "agent",
                **({"expiresAt": row["expiresAt"]} if row.get("expiresAt") is not None else {}),
            }
            for row in rows
        ]

    def revoke(self, principal_id: str, delegation_id: str) -> None:
        with self._lock:
            if self._helper is not None:
                _authority_request(
                    self._helper, "delegations.revoke", principalId=principal_id, id=delegation_id
                )
                return
            assert self._conn is not None
            with self._conn:
                self._conn.execute(
                    "UPDATE delegations SET revoked_at = ? WHERE principal_id = ? AND id = ?"
                    " AND revoked_at IS NULL",
                    (time.time(), principal_id, delegation_id),
                )

    def mint(
        self,
        principal: Principal,
        scope: str,
        name: str,
        session_id: str | None,
        lifetime: int | None = None,
    ) -> dict[str, object]:
        token = _DELEGATION_TOKEN_PREFIX + secrets.token_urlsafe(32)
        delegation_id = secrets.token_urlsafe(16)
        now = time.time()
        expiry = now + lifetime if lifetime is not None else None
        if self._helper is not None:
            with self._lock:
                _authority_request(
                    self._helper,
                    "delegations.create",
                    record={
                        "id": delegation_id,
                        "principalId": principal.principal_id,
                        "agentPrincipalId": "agent:" + delegation_id,
                        "credentialHash": hashlib.sha256(token.encode()).hexdigest(),
                        "scope": scope,
                        "sessionId": session_id,
                        "displayName": name,
                        "createdAt": now,
                        **({"expiresAt": expiry} if expiry is not None else {}),
                    },
                )
            return {
                "token": token,
                "id": delegation_id,
                **({"expiresAt": expiry} if expiry is not None else {}),
            }
        assert self._conn is not None
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            total, owned = self._conn.execute(
                "SELECT count(*), coalesce(sum(principal_id = ?), 0) FROM delegations"
                " WHERE revoked_at IS NULL",
                (principal.principal_id,),
            ).fetchone()
            if total >= 4096 or owned >= 32:
                raise web.HTTPTooManyRequests(
                    text='{"error":"delegation-limit"}', content_type="application/json"
                )
            self._conn.execute(
                "INSERT INTO delegations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    delegation_id,
                    principal.principal_id,
                    "agent:" + delegation_id,
                    hashlib.sha256(token.encode()).hexdigest(),
                    scope,
                    session_id,
                    name,
                    now,
                    expiry,
                ),
            )
        return {
            "token": token,
            "id": delegation_id,
            **({"expiresAt": expiry} if expiry is not None else {}),
        }


DELEGATIONS_KEY: web.AppKey[DelegationStore] = web.AppKey("delegations")


async def handle_delegations(request: web.Request) -> web.Response:
    if (native := request.get(_NATIVE_CALLER_KEY)) is not None:
        return await native.security_response(
            read_body=request.json if request.method == "POST" else None
        )
    return await request[_REQUEST_AUTHORITY_KEY].manage_delegations(
        principal_for(request),
        request.method,
        delegation_id=request.match_info.get("delegation_id"),
        read_body=request.json,
        current_writer=lambda: _current_security_writer(request),
    )


_CATALOG_PATHS = frozenset(
    {
        "/api/nodes",
        "/api/nodes/provisional",
        "/api/docs",
        "/api/comfy-translations",
        "/api/workers",
        "/api/composition",
        "/api/templates",
        "/api/diagnostics",
        "/api/extensions/snapshot",
    }
)
_CATALOG_PREFIXES = ("/api/choices/", "/api/packs/", "/packs/")


def required_capability(method: str, path: str) -> str | object | None:
    """Map the existing HTTP route matrix onto the frozen vocabulary."""
    read = method in {"GET", "HEAD"}
    if (method, path) in SINGLE_ENGINE_ACTIONS:
        return "jobs:submit"
    if read and path == "/api/health":
        return _AUTHENTICATED
    if method == "POST" and path == "/api/lookups":
        return "jobs:read"
    if method == "POST" and path == "/api/node-functions/call":
        return "jobs:submit"
    if method in {"GET", "POST"} and re.fullmatch(r"/api/extensions/[^/]+/routes/[^/]+", path):
        return "jobs:read" if read else "jobs:submit"
    if read and re.fullmatch(r"/api/extension-assets/[^/]+/[^/]+/[^/]+\.js", path):
        return "jobs:read"
    if read and (
        path in _CATALOG_PATHS or any(path.startswith(prefix) for prefix in _CATALOG_PREFIXES)
    ):
        return _AUTHENTICATED
    if path == "/api/auth/ws-ticket" or path.startswith("/api/auth/delegations"):
        return _AUTHENTICATED
    if path == "/api/principals" or path.startswith("/api/principals/"):
        return _AUTHENTICATED
    if path == "/api/secrets" or path.startswith("/api/secrets/"):
        return _AUTHENTICATED
    if path == "/api/machines" or path.startswith("/api/machines/"):
        return _AUTHENTICATED
    if path == "/api/jobs":
        return "jobs:submit" if method == "POST" else "jobs:read"
    if path.startswith("/api/jobs/"):
        return "jobs:cancel" if method == "DELETE" else "jobs:read"
    if path in {"/api/generation/models", "/v1/models"}:
        return _AUTHENTICATED
    if path.startswith("/api/generation/sessions/"):
        return "sessions:write"
    if path == "/api/generation" or path in {
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/responses",
    }:
        return "jobs:submit"
    if path == "/api/values" or path == "/api/events":
        return "jobs:read"
    if path.startswith("/api/runs/"):
        return "jobs:read"
    if path.startswith("/api/history"):
        return "history:read" if read else "history:write"
    if path.startswith("/api/training"):
        return "training:read"
    if path == "/api/environment":
        return "assets:read"
    if path == "/api/account" or path.startswith("/api/account/"):
        return "settings:read" if read else "settings:write"
    if path == "/api/security" or path == "/api/security/answers":
        return "settings:read" if read else "settings:write"
    if path.startswith("/api/settings"):
        return "settings:read" if read else "settings:write"
    if path.startswith("/api/sessions"):
        if path.endswith("/actors") and method == "POST":
            return "sessions:read"
        return "sessions:read" if read else "sessions:write"
    if path.startswith("/api/queue"):
        return "queue:control"
    if path.startswith("/memory"):
        return "memory:read"
    if path.startswith("/cache"):
        return "cache:read"
    if path.startswith("/api/install/activation"):
        return "settings:read" if read else "settings:write"
    if path.startswith("/api/packs/"):
        return "settings:write"
    if path == "/api/models/providers/huggingface" or path.startswith(
        "/api/models/providers/huggingface/sign-in"
    ):
        return "assets:read" if read else "settings:write"
    if path.startswith("/api/models/hidden/"):
        return "assets:write"
    if path == "/api/models/inspect":
        return "settings:write"
    if path == "/api/models/inventory":
        return "assets:read"
    if path == "/api/models/licenses":
        return "settings:read" if read else "settings:write"
    if path == "/api/models/licenses/review":
        return "assets:read"
    if path == "/api/models/settings" or path.startswith("/api/models/locations/"):
        return "settings:read" if read else "settings:write"
    if path.startswith("/api/models/downloads"):
        return "assets:read" if read or path.endswith("/plan") else "assets:write"
    if path in {
        "/api/assets/guess",
        "/api/models/presence",
        "/api/workflows/plan",
        "/api/mounts/locations",
        "/api/mounts/resolve-path",
    }:
        return "assets:read"
    if read and path == "/api/output-profiles/model":
        return "assets:read"
    if method in {"GET", "HEAD", "PUT"} and re.fullmatch(
        r"/supervisor/projects/[^/]+/installation", path
    ):
        return "assets:read" if read else "assets:write"
    if path.startswith(("/api/assets", "/api/library", "/api/projects", "/api/mounts", "/assets")):
        return "assets:read" if read else "assets:write"
    return None


@dataclass(frozen=True)
class _AdmittedCredentials:
    raw: Principal
    principal: Principal
    credential_caller: bool


@dataclass(frozen=True)
class _RequestAuthority:
    """Bind store identities to admission while their live records remain mutable."""

    permissions: PrincipalPermissionStore
    delegations: DelegationStore
    user_sessions: VerifiedUserSessions
    tickets: WebSocketTicketStore
    known_principals: dict[str, Principal]
    browser: BrowserAuthenticator | None
    machine_access: MachineAccessPolicy | None
    signer: Ed25519PrivateKey | None

    def issue_ws_ticket(self, principal: Principal) -> web.Response:
        ticket = self.tickets.mint(principal)
        return web.json_response({"ticket": ticket, "expiresInSeconds": WS_TICKET_TTL_SECONDS})

    def list_principals(self, caller: Principal, *, machine_permissions: bool) -> web.Response:
        if caller.kind != "human":
            return web.json_response({"error": "human-session-required"}, status=403)
        return web.json_response(
            [
                {
                    "principalId": principal.principal_id,
                    "kind": principal.kind,
                    "local": principal.local,
                    "categories": self.permissions.categories(principal.principal_id),
                    "scopes": sorted(principal.grants),
                    "self": principal.principal_id == caller.principal_id,
                }
                for principal in self.known_principals.values()
                if machine_permissions
                or principal.principal_id == caller.principal_id
                or caller.allows("principals:manage")
            ]
        )

    async def set_principal_permissions(
        self,
        caller: Principal,
        principal_id: str,
        *,
        machine_permissions: bool,
        read_body: Callable[[], Awaitable[object]],
        current_writer: Callable[[], Awaitable[Principal]],
    ) -> web.Response:
        if caller.kind != "human" or (
            not machine_permissions
            and caller.principal_id != principal_id
            and not caller.allows("principals:manage")
        ):
            return web.json_response({"error": "permission-owner-required"}, status=403)
        if self.known_principals.get(principal_id) is None:
            return web.json_response({"error": "unknown-principal"}, status=404)
        try:
            body = await read_body()
        except (json.JSONDecodeError, web.HTTPBadRequest):
            return web.json_response({"error": "invalid-permissions"}, status=400)
        if not isinstance(body, Mapping):
            return web.json_response({"error": "invalid-permissions"}, status=400)
        body_mapping = cast("Mapping[object, object]", body)
        changes = {str(category): enabled for category, enabled in body_mapping.items()}
        unknown = set(changes) - set(PERMISSION_CATEGORIES)
        if unknown:
            return web.json_response(
                {"error": "unknown-permission-category", "categories": sorted(unknown)},
                status=400,
            )
        if not all(type(enabled) is bool for enabled in changes.values()):
            return web.json_response({"error": "invalid-permissions"}, status=400)
        await current_writer()
        self.permissions.update(principal_id, cast("Mapping[str, bool]", changes))
        return web.json_response(self.permissions.categories(principal_id))

    async def manage_delegations(
        self,
        principal: Principal,
        method: str,
        *,
        delegation_id: str | None,
        read_body: Callable[[], Awaitable[object]],
        current_writer: Callable[[], Awaitable[Principal]],
    ) -> web.Response:
        if principal.kind != "human" or principal == LOCAL_PRINCIPAL:
            return web.json_response({"error": "authenticated-human-session-required"}, status=403)
        if method == "GET":
            return web.json_response(self.delegations.list(principal.principal_id))
        if method == "DELETE":
            assert delegation_id is not None
            self.delegations.revoke(principal.principal_id, delegation_id)
            return web.json_response({"revoked": True})
        try:
            body = await read_body()
        except (ValueError, web.HTTPBadRequest):
            return web.json_response({"error": "invalid-delegation"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "invalid-delegation"}, status=400)
        principal = await current_writer()
        data = cast("dict[str, object]", body)
        scope, name = data.get("scope"), data.get("displayName")
        session_id, lifetime = data.get("sessionId"), data.get("expiresInSeconds")
        if (
            not isinstance(scope, str)
            or scope not in principal.grants
            or not isinstance(name, str)
            or not 1 <= len(name.strip()) <= 64
            or (session_id is not None and (not isinstance(session_id, str) or not session_id))
            or (lifetime is not None and (type(lifetime) is not int or lifetime < 1))
        ):
            return web.json_response({"error": "invalid-delegation"}, status=400)
        if lifetime is not None:
            try:
                if not math.isfinite(time.time() + lifetime):
                    raise OverflowError
            except OverflowError:
                return web.json_response({"error": "invalid-delegation"}, status=400)
        return web.json_response(
            self.delegations.mint(principal, scope, name.strip(), session_id, lifetime),
            status=201,
        )

    async def authenticate_bearer(
        self, authenticator: Authenticator, authorization: str
    ) -> Principal | None:
        """Verify a bearer without treating a delegation as fresh human sign-in."""
        scheme, separator, token = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or not _BEARER_TOKEN.fullmatch(token):
            return None
        if token.startswith(_DELEGATION_TOKEN_PREFIX):
            principal = self.delegations.authenticate(token)
            if principal is not None:
                return principal
        principal = await authenticator.authenticate(token)
        if principal is not None:
            self.user_sessions.verified(principal)
        return principal

    async def admit_credentials(
        self,
        authenticator: Authenticator | None,
        *,
        method: str,
        path: str,
        authorization: str,
        browser_principal: Principal | None,
        agent: bool,
        websocket: bool,
        ticket: str | None,
    ) -> _AdmittedCredentials | web.Response | None:
        """Resolve credentials; None leaves the route-specific bearer refusal to its adapter."""
        scheme, separator, token = authorization.partition(" ")
        public_health = method in {"GET", "HEAD"} and path == "/api/health"
        if (
            self.machine_access is not None
            and separator
            and scheme.lower() == "bearer"
            and token.startswith(MACHINE_KEY_PREFIX)
            and not public_health
        ):
            principal = self.machine_access.authenticate_key(token)
            if principal is None or (
                authenticator is not None and required_machine_permission(method, path) is None
            ):
                return web.json_response(
                    {"error": "authentication-required"},
                    status=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            if authenticator is None:
                # A machine key names the caller; it does not protect or open
                # projects. Keep the existing anonymous shared-use authority.
                principal = replace(principal, grants=LOCAL_PRINCIPAL.grants, local=True)
            return _AdmittedCredentials(principal, principal, True)
        if browser_principal is not None:
            if websocket and ticket is not None:
                ticket_principal = self.tickets.redeem(ticket)
                if ticket_principal is None or (
                    ticket_principal.principal_id != browser_principal.principal_id
                    or ticket_principal.browser_session_id != browser_principal.browser_session_id
                ):
                    return web.json_response({"error": "account-session-ended"}, status=401)
            if authenticator is None and agent:
                browser_principal = replace(browser_principal, kind="agent")
            return _AdmittedCredentials(
                browser_principal, self.permissions.apply(browser_principal), True
            )
        if authenticator is None:
            local = replace(LOCAL_PRINCIPAL, kind="agent") if agent else LOCAL_PRINCIPAL
            if websocket:
                local = self.tickets.redeem(ticket or "") or local
            return _AdmittedCredentials(local, local, local.machine_key_id is not None)
        if public_health:
            # Public health crosses private hops without any project authority.
            anonymous = Principal("anonymous-health", {})
            return _AdmittedCredentials(anonymous, anonymous, False)
        principal = await self.authenticate_bearer(authenticator, authorization)
        # A proxy route can be a catch-all. Tickets only admit the two event routes.
        is_ws_route = method == "GET" and (
            path == "/api/events" or re.fullmatch(r"/api/sessions/[^/]+/events", path) is not None
        )
        if principal is None and is_ws_route and websocket and ticket is not None:
            principal = self.tickets.redeem(ticket)
        if principal is None:
            return None
        return _AdmittedCredentials(principal, self.permissions.apply(principal), True)

    def validate_caller(
        self,
        raw: Principal,
        *,
        path: str,
        protected: bool,
        forwarded: bool,
        browser_authenticated: bool,
        agent: bool,
    ) -> None:
        if not forwarded and raw.browser_session_id is not None and not browser_authenticated:
            raise web.HTTPUnauthorized(
                text=json.dumps({"error": "account-session-ended"}), content_type="application/json"
            )
        if (
            not forwarded
            and (protected or raw.machine_key_id is not None)
            and raw.kind != "agent"
            and agent
        ):
            raise web.HTTPForbidden(
                text=json.dumps({"error": "agent-delegation-required"}),
                content_type="application/json",
            )
        if raw.kind == "human" or (not raw.local and raw.delegation_id is None):
            known = self.known_principals
            if len(known) >= 4096 and raw.principal_id not in known:
                known.pop(next(iter(known)))
            known[raw.principal_id] = raw
        if raw.session_id is not None and path != "/api/auth/ws-ticket":
            # A proxy's catch-all has no session_id route parameter.
            session_path = re.match(r"/api/sessions/([^/]+)(?:/|$)", path)
            if session_path is None or session_path[1] != raw.session_id:
                raise web.HTTPForbidden(
                    text=json.dumps({"error": "delegation-session-required"}),
                    content_type="application/json",
                )

    def current(self, principal: Principal, *, stream: bool = False) -> Principal:
        """Resolve live authority using the stores that admitted this caller."""
        if principal.machine_key_id is not None and (
            self.machine_access is None or not self.machine_access.key_is_current(principal)
        ):
            return replace(principal, grants={}, authorization_error="machine-key-revoked")
        if principal.browser_session_id is not None and (
            self.browser is None or not self.browser.current(principal)
        ):
            return replace(principal, grants={}, authorization_error="account-session-ended")
        if principal.expires_at is not None and principal.expires_at <= time.time():
            return replace(principal, grants={})
        try:
            if principal.delegation_id is not None:
                error = self.delegations.authorization_error(principal.delegation_id)
                if error is not None:
                    return replace(principal, grants={}, authorization_error=error)
            if principal.delegation_id is not None and not principal.local:
                user = self.user_sessions.current(principal.principal_id)
                if user is None:
                    return replace(
                        principal, grants={}, authorization_error="user-session-required"
                    )
                principal = replace(
                    principal,
                    grants={
                        scope: user.grants.get(scope, frozenset()) - {"principals:manage"}
                        for scope in principal.grants
                    },
                )
            return self.permissions.apply(principal)
        except web.HTTPServiceUnavailable:
            if not stream:
                raise
            # Streams withdraw authority rather than writing an HTTP error into a WebSocket.
            return replace(
                principal, grants={}, authorization_error="authorization-store-unavailable"
            )


_REQUEST_AUTHORITY_KEY: web.RequestKey[_RequestAuthority] = web.RequestKey("request_authority")


@dataclass
class _NativeCaller:
    authority: _RequestAuthority
    raw: Principal
    local: bool
    credential: bool
    websocket: bool
    cookie: str | None
    browser_owner: str | None
    request_id: str
    method: str
    path: str
    expires: float
    admission: bytes = b""
    forwarded: ForwardedCaller | None = None
    shutdown_completion: str | None = None

    @property
    def machine_access_enabled(self) -> bool:
        return (
            self.forwarded.machine_access_enabled
            if self.forwarded is not None
            else self.authority.machine_access is not None
        )

    def current(self) -> Principal:
        if self.forwarded is not None:
            # The entry owns this connection's live checks, as on the HTTP hop.
            return self.raw
        principal = self.authority.current(self.raw, stream=self.websocket)
        policy = self.authority.machine_access
        if policy is not None:
            permissions: frozenset[str] = (
                policy.permissions_for(
                    principal, local_to_machine=self.local, authenticated=self.credential
                )
                if principal.authorization_error is None
                and (principal.expires_at is None or principal.expires_at > time.time())
                else frozenset()
            )
            principal = replace(principal, machine_permissions=permissions)
        return principal


class NativeRequestAuthority:
    """Keep native admission bound to the loaded stores, never their filesystem paths."""

    def __init__(
        self,
        authenticator: Authenticator | None,
        capture: Callable[[], _RequestAuthority],
        trusted_entry: Callable[[], bytes | None] | None = None,
    ) -> None:
        self._authenticator = authenticator
        self._capture = capture
        self._trusted_entry = trusted_entry
        self._callers: dict[str, _NativeCaller] = {}

    def has_callers(self) -> bool:
        now = time.monotonic()
        self._callers = {
            handle: caller for handle, caller in self._callers.items() if caller.expires > now
        }
        return bool(self._callers)

    def shutdown_completion(self, handle: object) -> str | None:
        self.has_callers()
        caller = self._callers.get(handle) if isinstance(handle, str) else None
        return caller.shutdown_completion if caller is not None else None

    async def handle(self, operation: str, arguments: dict[str, object]) -> dict[str, object]:
        self.has_callers()
        try:
            if operation == "resolve-caller":
                return await self._resolve(arguments)
            handle = arguments.get("handle")
            expected = (
                {"handle", "body", "bodyError"} if operation == "security-caller" else {"handle"}
            )
            if set(arguments) != expected or not isinstance(handle, str):
                raise ValueError("invalid native caller handle")
            if operation == "release-caller":
                self._callers.pop(handle, None)
                return {"released": True}
            if operation not in {"current-caller", "security-caller"}:
                raise ValueError("invalid native authority operation")
            caller = self._callers.get(handle)
            if caller is None:
                return {"status": 409, "error": "native-caller-ended"}
            if operation == "security-caller":
                if type(arguments["bodyError"]) is not bool:
                    raise ValueError("invalid native security body")
                response = await self._security_response(handle, caller, arguments)
                return {"status": response.status, "body": response.text}
            result = self._document(handle, caller)
            caller.expires = time.monotonic() + 60
            return result
        except web.HTTPException as exc:
            return {"status": exc.status, "body": exc.text, "headers": dict(exc.headers)}
        except sqlite3.Error:
            return {"status": 503, "error": "authorization-store-unavailable"}

    async def _security_response(
        self, handle: str, caller: _NativeCaller, arguments: dict[str, object]
    ) -> web.Response:
        async def current_writer() -> Principal:
            document = self._document(handle, caller)
            if canonical(document) != caller.admission:
                raise web.HTTPForbidden(text='{"error":"caller-authority-changed"}')
            principal = Principal(**cast("dict[str, Any]", document["principal"]))
            if principal.authorization_error is not None or (
                principal.expires_at is not None and principal.expires_at <= time.time()
            ):
                raise web.HTTPForbidden(text='{"error":"native-caller-ended"}')
            permission = required_machine_permission(
                caller.method, caller.path, principal.machine_permissions
            )
            if (
                caller.machine_access_enabled
                and permission is not None
                and permission not in principal.machine_permissions
            ):
                raise web.HTTPForbidden(
                    text=json.dumps(
                        {"error": "machine-permission-required", "permission": permission}
                    )
                )
            return principal

        async def read_body() -> object:
            if arguments["bodyError"]:
                raise json.JSONDecodeError("invalid security body", "", 0)
            return arguments["body"]

        principal = await current_writer()
        authority = caller.authority
        machine_permissions = caller.machine_access_enabled
        method, path = caller.method, caller.path
        if method == "POST" and (
            path in {"/supervisor/shutdown", "/supervisor/engine/stop"}
            or re.fullmatch(r"/supervisor/installs/[^/]+/stop", path)
        ):
            if caller.shutdown_completion is None:
                caller.shutdown_completion = secrets.token_urlsafe(32)
            return web.json_response({"completion": caller.shutdown_completion})
        if method in {"GET", "HEAD"} and path == "/api/principals":
            return authority.list_principals(principal, machine_permissions=machine_permissions)
        if method == "PUT" and (match := re.fullmatch(r"/api/principals/(.+)/permissions", path)):
            return await authority.set_principal_permissions(
                principal,
                match[1],
                machine_permissions=machine_permissions,
                read_body=read_body,
                current_writer=current_writer,
            )
        if (method in {"GET", "HEAD", "POST"} and path == "/api/auth/delegations") or (
            method == "DELETE" and re.fullmatch(r"/api/auth/delegations/[^/]+", path)
        ):
            return await authority.manage_delegations(
                principal,
                method,
                delegation_id=path.rsplit("/", 1)[1] if method == "DELETE" else None,
                read_body=read_body,
                current_writer=current_writer,
            )
        if method == "POST" and path == "/api/auth/ws-ticket":
            return authority.issue_ws_ticket(caller.raw)
        return web.json_response({"error": "unknown-native-security-action"}, status=404)

    def _document(self, handle: str, caller: _NativeCaller) -> dict[str, object]:
        principal = caller.current()
        browser = caller.authority.browser
        owner = (
            caller.forwarded.browser_owner
            if caller.forwarded is not None
            else browser.cookie_owner(caller.cookie)
            if browser is not None
            else None
        )
        if owner != caller.browser_owner and principal.authorization_error is None:
            principal = replace(
                principal,
                grants={},
                machine_permissions=frozenset(),
                authorization_error="account-session-ended",
            )
        record = {field.name: getattr(principal, field.name) for field in fields(Principal)}
        record["grants"] = {scope: sorted(grants) for scope, grants in principal.grants.items()}
        record["machine_permissions"] = sorted(principal.machine_permissions)
        transitioned = (
            principal.authorization_error == "account-session-ended"
            and browser is not None
            and browser.transitioned(
                replace(caller.raw, browser_session_id=caller.browser_owner)
                if caller.browser_owner
                else caller.raw,
                caller.request_id,
            )
            and (caller.method, caller.path)
            in {
                ("POST", "/api/account/sign-in"),
                ("DELETE", "/api/account/sign-in"),
                ("POST", "/api/account/sign-out"),
            }
        )
        return {
            "status": 200,
            "handle": handle,
            "principal": record,
            "localToMachine": caller.local,
            "machineAccessEnabled": caller.machine_access_enabled,
            "browserOwner": owner,
            "transitioned": transitioned,
        }

    async def _resolve(self, arguments: dict[str, object]) -> dict[str, object]:
        if len(self._callers) >= 4096:
            return {"status": 503, "error": "native-admission-busy"}
        if "assertion" in arguments:
            return self._resolve_forwarded(arguments)
        strings = ("method", "path", "requestId")
        optional_strings = ("authorization", "cookie", "ticket")
        booleans = ("localToMachine", "originAllowed", "agent", "websocket")
        if (
            set(arguments) != {*strings, *optional_strings, *booleans}
            or any(not isinstance(arguments[key], str) or not arguments[key] for key in strings)
            or any(
                arguments[key] is not None and not isinstance(arguments[key], str)
                for key in optional_strings
            )
            or any(type(arguments[key]) is not bool for key in booleans)
        ):
            raise ValueError("invalid native admission arguments")
        authority = self._capture()
        browser = authority.browser
        cookie = cast("str | None", arguments["cookie"])
        method, path = str(arguments["method"]), str(arguments["path"])
        authorization = cast("str | None", arguments["authorization"])
        browser_principal = (
            browser.authenticate_cookie(
                cookie, origin_allowed=bool(arguments["originAllowed"]), path=path
            )
            if browser is not None and authorization is None
            else None
        )
        browser_owner = browser.cookie_owner(cookie) if browser is not None else None
        admitted = await authority.admit_credentials(
            self._authenticator,
            method=method,
            path=path,
            authorization=authorization or "",
            browser_principal=browser_principal,
            agent=bool(arguments["agent"]),
            websocket=bool(arguments["websocket"]),
            ticket=cast("str | None", arguments["ticket"]),
        )
        if isinstance(admitted, web.Response):
            return {
                "status": admitted.status,
                "body": admitted.text,
                "headers": dict(admitted.headers),
            }
        if admitted is None:
            return {"status": 401, "error": "authentication-required"}
        raw = admitted.raw
        authority.validate_caller(
            raw,
            path=path,
            protected=self._authenticator is not None,
            forwarded=False,
            browser_authenticated=browser_principal is not None,
            agent=bool(arguments["agent"]),
        )
        if (
            authority.machine_access is not None
            and authority.machine_access.level == "locked"
            and (method, path) in SINGLE_ENGINE_ACTIONS
        ):
            return {"status": 403, "error": "single-engine-action-required"}
        caller = _NativeCaller(
            authority=authority,
            raw=raw,
            local=bool(arguments["localToMachine"]),
            credential=admitted.credential_caller,
            websocket=bool(arguments["websocket"]),
            cookie=cookie,
            browser_owner=browser_owner,
            request_id=str(arguments["requestId"]),
            method=method,
            path=path,
            expires=time.monotonic() + 60,
        )
        return self._register(caller)

    def _resolve_forwarded(self, arguments: dict[str, object]) -> dict[str, object]:
        strings = {"assertion", "method", "path", "target"}
        if set(arguments) != strings or any(
            not isinstance(arguments[key], str) or not arguments[key] for key in strings
        ):
            raise ValueError("invalid native forwarded caller")
        key = self._trusted_entry() if self._trusted_entry is not None else None
        if key is None:
            raise ValueError("native forwarded caller has no trusted entry")
        forwarded = verify_caller(
            key,
            str(arguments["assertion"]),
            method=str(arguments["method"]),
            target=str(arguments["target"]),
        )
        from yarl import URL

        if URL(str(arguments["target"]), encoded=True).path != arguments["path"]:
            raise ValueError("native forwarded caller path mismatch")
        authority = self._capture()
        authority.validate_caller(
            forwarded.principal,
            path=str(arguments["path"]),
            protected=self._authenticator is not None,
            forwarded=True,
            browser_authenticated=False,
            agent=False,
        )
        return self._register(
            _NativeCaller(
                authority=authority,
                raw=forwarded.principal,
                local=forwarded.local_to_machine,
                credential=True,
                websocket=False,
                cookie=None,
                browser_owner=forwarded.browser_owner,
                request_id=forwarded.request_id,
                method=str(arguments["method"]),
                path=str(arguments["path"]),
                expires=time.monotonic() + 60,
                forwarded=forwarded,
            )
        )

    def _register(self, caller: _NativeCaller) -> dict[str, object]:
        handle = secrets.token_urlsafe(32)
        result = self._document(handle, caller)
        caller.admission = canonical(result)
        self._callers[handle] = caller
        return result


NATIVE_AUTHORITY_KEY: web.AppKey[NativeRequestAuthority] = web.AppKey("native_authority")


class _AuthorityState:
    """Own the shared live stores used by HTTP and native request admission."""

    def __init__(
        self,
        authenticator: Authenticator | None,
        permissions: PrincipalPermissionStore,
        *,
        browser: Callable[[], BrowserAuthenticator | None],
        user_session_freshness_seconds: float,
        machine_access: MachineAccessPolicy | None,
        signer: Ed25519PrivateKey | None,
        trusted_entry: Callable[[], bytes | None] | None,
    ) -> None:
        known: dict[str, Principal] = {}
        static_authenticator = None
        if isinstance(authenticator, StaticBearerAuthenticator):
            static_authenticator = authenticator
        elif isinstance(authenticator, CompositeAuthenticator):
            static_authenticator = authenticator.static_authenticator
        if static_authenticator is not None:
            known.update(
                (principal.principal_id, principal)
                for principal in static_authenticator.known_principals()
            )
        self.stores = _RequestAuthority(
            permissions=permissions,
            delegations=DelegationStore(permissions.path),
            user_sessions=VerifiedUserSessions(user_session_freshness_seconds),
            tickets=WebSocketTicketStore(),
            known_principals=known,
            browser=None,
            machine_access=machine_access,
            signer=signer,
        )
        self._browser = browser
        self.native = NativeRequestAuthority(authenticator, self.capture, trusted_entry)

    def capture(self) -> _RequestAuthority:
        return replace(self.stores, browser=self._browser())

    def close(self) -> None:
        self.stores.delegations.close()


@dataclass(frozen=True)
class _NativeIdentity:
    principal: Principal
    local_to_machine: bool
    machine_access_enabled: bool
    browser_owner: str | None
    transitioned: bool


class NativeCaller:
    """One native request handle, with live checks against immutable admission."""

    def __init__(
        self,
        call: Callable[[str, dict[str, object]], Awaitable[dict[str, object]]],
        handle: str,
        admitted: _NativeIdentity,
        method: str,
        path: str,
    ) -> None:
        self._call = call
        self._handle = handle
        self._admitted = admitted
        self._method = method
        self._path = path
        self._lock = asyncio.Lock()
        self._invalid = False
        self._closed = False

    @classmethod
    async def resolve(
        cls,
        call: Callable[[str, dict[str, object]], Awaitable[dict[str, object]]],
        arguments: dict[str, object],
    ) -> NativeCaller:
        # A cancelled to_thread caller can still allocate a native handle.
        # Keep its result so cleanup releases that handle rather than leaking it.
        arguments = dict(arguments)
        pending = asyncio.ensure_future(call("resolve-caller", arguments))
        document: dict[str, object] = {}
        try:
            document = await asyncio.shield(pending)
            admitted = cls._identity(document)
            if admitted.principal.authorization_error is not None or (
                admitted.principal.expires_at is not None
                and admitted.principal.expires_at <= time.time()
            ):
                raise web.HTTPForbidden(text="native caller ended")
            handle = document.get("handle")
            if not isinstance(handle, str) or not handle:
                raise web.HTTPServiceUnavailable(text="invalid native caller")
            return cls(call, handle, admitted, str(arguments["method"]), str(arguments["path"]))
        except BaseException as exc:
            with contextlib.suppress(Exception):
                document = await pending
                handle = document.get("handle")
                if isinstance(handle, str) and handle:
                    await call("release-caller", {"handle": handle})
            if isinstance(exc, Exception) and not isinstance(exc, web.HTTPException):
                raise web.HTTPServiceUnavailable(text="native authority unavailable") from exc
            raise

    @staticmethod
    def _identity(document: dict[str, object]) -> _NativeIdentity:
        if document.get("status") != 200:
            refusal = {
                400: web.HTTPBadRequest,
                401: web.HTTPUnauthorized,
                403: web.HTTPForbidden,
                409: web.HTTPConflict,
            }.get(cast(int, document.get("status")), web.HTTPServiceUnavailable)
            body = document.get("body")
            raise refusal(
                text=body
                if isinstance(body, str)
                else json.dumps({"error": document.get("error", "native-authority-unavailable")}),
                content_type="application/json",
                headers={"WWW-Authenticate": "Bearer"} if refusal is web.HTTPUnauthorized else None,
            )
        record = document.get("principal")
        local = document.get("localToMachine")
        machine_access = document.get("machineAccessEnabled")
        browser_owner = document.get("browserOwner")
        transitioned = document.get("transitioned")
        if (
            not isinstance(record, dict)
            or set(cast("dict[str, object]", record)) != {field.name for field in fields(Principal)}
            or type(local) is not bool
            or type(machine_access) is not bool
            or (browser_owner is not None and not isinstance(browser_owner, str))
            or type(transitioned) is not bool
        ):
            raise web.HTTPServiceUnavailable(text="invalid native caller")
        try:
            principal = Principal(**cast("dict[str, Any]", record))
        except (TypeError, ValueError, AttributeError) as exc:
            raise web.HTTPServiceUnavailable(text="invalid native caller") from exc
        return _NativeIdentity(principal, local, machine_access, browser_owner, transitioned)

    @property
    def principal(self) -> Principal:
        return self._admitted.principal

    @property
    def local_to_machine(self) -> bool:
        return self._admitted.local_to_machine

    @property
    def machine_access_enabled(self) -> bool:
        return self._admitted.machine_access_enabled

    @property
    def browser_owner(self) -> str | None:
        return self._admitted.browser_owner

    async def current(self, *, response: bool = False) -> Principal:
        async with self._lock:
            if self._invalid or self._closed:
                raise web.HTTPForbidden(text="native caller ended")
            try:
                document = await self._call("current-caller", {"handle": self._handle})
                current = self._identity(document)
                if document.get("handle") != self._handle:
                    raise web.HTTPServiceUnavailable(text="invalid native caller")
                if current != self._admitted:
                    if (
                        response
                        and current.transitioned
                        and current.principal.authorization_error == "account-session-ended"
                        and current.local_to_machine == self.local_to_machine
                        and current.machine_access_enabled == self.machine_access_enabled
                        and (self._method, self._path)
                        in {
                            ("POST", "/api/account/sign-in"),
                            ("DELETE", "/api/account/sign-in"),
                            ("POST", "/api/account/sign-out"),
                        }
                    ):
                        return current.principal
                    raise web.HTTPForbidden(text="caller authority changed")
                if (
                    current.principal.expires_at is not None
                    and current.principal.expires_at <= time.time()
                ):
                    raise web.HTTPForbidden(text="native caller ended")
                return current.principal
            except (web.HTTPException, asyncio.CancelledError):
                self._invalid = True
                raise
            except Exception as exc:
                self._invalid = True
                raise web.HTTPServiceUnavailable(text="native authority unavailable") from exc

    async def security_response(
        self, *, read_body: Callable[[], Awaitable[object]] | None = None
    ) -> web.Response:
        arguments: dict[str, object] = {"handle": self._handle, "body": None, "bodyError": False}
        if read_body is not None:
            try:
                arguments["body"] = await read_body()
            except (ValueError, web.HTTPBadRequest):
                arguments["bodyError"] = True
        await self.current()
        try:
            document = await self._call("security-caller", arguments)
        except Exception as exc:
            self._invalid = True
            raise web.HTTPServiceUnavailable(text="native authority unavailable") from exc
        status = document.get("status")
        body = document.get("body")
        if type(status) is not int or not 200 <= status < 600:
            raise web.HTTPServiceUnavailable(text="invalid native security response")
        return web.Response(
            status=status,
            text=body
            if isinstance(body, str)
            else json.dumps({"error": document.get("error", "native-authority-unavailable")}),
            content_type="application/json",
        )

    async def prepare_shutdown(self) -> str:
        response = await self.security_response()
        if response.status != 200:
            self._identity({"status": response.status, "body": response.text})
        try:
            completion = json.loads(response.text or "")["completion"]
            if not isinstance(completion, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{43}", completion
            ):
                raise ValueError("invalid shutdown completion")
            return completion
        except (ValueError, KeyError, TypeError) as exc:
            raise web.HTTPServiceUnavailable(text="invalid shutdown completion") from exc

    async def close(self) -> None:
        async with self._lock:
            if not self._closed:
                self._closed = True
                await self._call("release-caller", {"handle": self._handle})


_NATIVE_CALLER_KEY: web.RequestKey[NativeCaller] = web.RequestKey("native_caller")
RequestAuthorizer = Callable[
    [web.Request, Callable[[web.Request], Awaitable[web.StreamResponse]]],
    Awaitable[web.StreamResponse],
]
REQUEST_AUTHORIZER_KEY: web.AppKey[RequestAuthorizer] = web.AppKey("request_authorizer")
REQUEST_LIFETIME_KEY: web.RequestKey[asyncio.Task[object]] = web.RequestKey("request_lifetime")


async def prepare_shutdown_completion(request: web.Request) -> str | None:
    native = request.get(_NATIVE_CALLER_KEY)
    return await native.prepare_shutdown() if native is not None else None


def install_auth(
    app: web.Application,
    authenticator: Authenticator | None = None,
    *,
    route_capabilities: Mapping[tuple[str, str], str] | None = None,
    federated_asset_paths: frozenset[str] = frozenset(),
    permission_store: PrincipalPermissionStore | None = None,
    user_session_freshness_seconds: float = 600,
    forwarded_by: bytes | None = None,
    trusted_entry: Callable[[], bytes | None] | None = None,
    forward_to: Ed25519PrivateKey | None = None,
    machine_access: MachineAccessPolicy | None = None,
    native_resolver: Callable[[web.Request], Awaitable[NativeCaller | None]] | None = None,
) -> None:
    """Attach one principal per request and enforce route capabilities."""
    if machine_access is not None:
        app[_MACHINE_ACCESS_KEY] = machine_access
    if forward_to is not None:
        app[_FORWARD_SIGNER_KEY] = forward_to
    authority_state = _AuthorityState(
        authenticator,
        permission_store or PrincipalPermissionStore(),
        browser=lambda: app.get(BROWSER_AUTH_KEY),
        user_session_freshness_seconds=user_session_freshness_seconds,
        machine_access=machine_access,
        signer=forward_to,
        trusted_entry=(lambda: forwarded_by) if forwarded_by is not None else trusted_entry,
    )
    app[WS_TICKETS_KEY] = authority_state.stores.tickets
    app[PRINCIPAL_PERMISSIONS_KEY] = authority_state.stores.permissions
    app[_KNOWN_PRINCIPALS_KEY] = authority_state.stores.known_principals
    app[DELEGATIONS_KEY] = authority_state.stores.delegations
    app[USER_SESSIONS_KEY] = authority_state.stores.user_sessions
    app[NATIVE_AUTHORITY_KEY] = authority_state.native
    native_releases: set[asyncio.Task[None]] = set()

    async def close_native(native: NativeCaller) -> None:
        with contextlib.suppress(Exception):
            await native.close()

    async def close_authority(app: web.Application) -> None:
        if native_releases:
            await asyncio.gather(*tuple(native_releases))
        authority_state.close()

    app.on_cleanup.append(close_authority)
    app.router.add_get("/api/principals", handle_principals)
    app.router.add_put("/api/principals/{principal_id}/permissions", handle_principal_permissions)
    app.router.add_get("/api/auth/delegations", handle_delegations)
    app.router.add_post("/api/auth/delegations", handle_delegations)
    app.router.add_delete("/api/auth/delegations/{delegation_id}", handle_delegations)
    app.router.add_post("/api/auth/ws-ticket", handle_ws_ticket)

    async def authenticate_request(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        authority = authority_state.capture()
        request[_REQUEST_AUTHORITY_KEY] = authority
        route = request.match_info.route
        resource = route.resource if isinstance(route, ResourceRoute) else None
        canonical = resource.canonical if resource is not None else None
        is_media_ingest = request.method == "POST" and canonical == "/api/assets/media"
        request[_CREDENTIAL_CALLER_KEY] = False
        # Home may rewrite Origin for a legacy engine after admission.
        request[_BROWSER_ORIGIN_KEY] = request.headers.get("Origin")
        forwarded = None
        public_key = forwarded_by
        if public_key is None and trusted_entry is not None and CALLER_HEADER in request.headers:
            public_key = trusted_entry()
        if public_key is not None:
            try:
                headers = request.headers.getall(CALLER_HEADER, [])
                if len(headers) != 1:
                    raise ValueError("missing forwarded caller")
                forwarded = verify_caller(
                    public_key,
                    headers[0],
                    method=request.method,
                    target=request.rel_url.raw_path_qs,
                )
            except (ValueError, TypeError, KeyError):
                return web.json_response({"error": "invalid-forwarded-caller"}, status=403)
            request[_FORWARDED_CALLER_KEY] = forwarded
            request[_LOCAL_CALLER_KEY] = forwarded.local_to_machine
        else:
            peer = request.transport.get_extra_info("peername") if request.transport else None
            try:
                request[_LOCAL_CALLER_KEY] = (
                    bool(peer) and ipaddress.ip_address(peer[0]).is_loopback
                )
            except ValueError:
                request[_LOCAL_CALLER_KEY] = False
        # Request clones used by proxies must share this transition identity.
        entry_request_id(request)
        native = await native_resolver(request) if native_resolver is not None else None
        if native is not None:
            request[_NATIVE_CALLER_KEY] = native
            request[_LOCAL_CALLER_KEY] = native.local_to_machine
        browser = authority.browser
        browser_principal = (
            browser.authenticate(request)
            if native is None
            and forwarded is None
            and browser is not None
            and "Authorization" not in request.headers
            else None
        )
        if native is not None:
            request[PRINCIPAL_KEY] = native.principal
        elif forwarded is not None:
            request[_RAW_PRINCIPAL_KEY] = forwarded.principal
            request[PRINCIPAL_KEY] = forwarded.principal
        else:
            admitted = await authority.admit_credentials(
                authenticator,
                method=request.method,
                path=request.path,
                authorization=request.headers.get("Authorization", ""),
                browser_principal=browser_principal,
                agent=request.headers.get("X-Dinkster-Actor-Kind") == "agent",
                websocket=request.headers.get("Upgrade", "").lower() == "websocket",
                ticket=request.query.get("ticket"),
            )
            if isinstance(admitted, web.Response):
                return admitted
            if admitted is None:
                if canonical in federated_asset_paths:
                    return _federated_error(
                        "authentication-required",
                        "a valid Bearer credential is required",
                        401,
                        headers={"WWW-Authenticate": "Bearer"},
                    )
                if is_media_ingest:
                    return web.json_response(
                        {
                            "error": {
                                "code": "asset.media.authentication_required",
                                "message": "a valid Bearer credential is required",
                            }
                        },
                        status=401,
                        headers={"WWW-Authenticate": "Bearer"},
                    )
                return web.json_response(
                    {
                        "error": "authentication-required",
                        "message": "a valid Bearer credential is required",
                    },
                    status=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            request[_RAW_PRINCIPAL_KEY] = admitted.raw
            request[PRINCIPAL_KEY] = admitted.principal
            request[_CREDENTIAL_CALLER_KEY] = admitted.credential_caller

        if native is None:
            authority.validate_caller(
                request[_RAW_PRINCIPAL_KEY],
                path=request.path,
                protected=authenticator is not None,
                forwarded=forwarded is not None,
                browser_authenticated=browser_principal is not None,
                agent=request.headers.get("X-Dinkster-Actor-Kind") == "agent",
            )

        capability = (route_capabilities or {}).get(
            (request.method, cast(str, canonical))
        ) or required_capability(request.method, request.path)
        if (
            capability is None
            and resource is not None
            and resource.name == FRONTEND_ROUTE_NAME
            and request.method in {"GET", "HEAD"}
            and not request.path.startswith(("/api/", "/supervisor/"))
        ):
            capability = _AUTHENTICATED
        principal = principal_for(request)
        request[PRINCIPAL_KEY] = principal
        machine_permission = required_machine_permission(
            request.method, request.path, principal.machine_permissions
        )
        if machine_permission is not None and machine_access_enabled(request):
            if machine_permission not in principal.machine_permissions:
                return web.json_response(
                    {"error": "machine-permission-required", "permission": machine_permission},
                    status=403,
                )
            capability = _AUTHENTICATED
        if (
            machine_access is not None
            and forwarded is None
            and native is None
            and machine_access.level == "locked"
            and (request.method, request.path) in SINGLE_ENGINE_ACTIONS
        ):
            return web.json_response({"error": "single-engine-action-required"}, status=403)
        if principal.authorization_error is not None:
            error: dict[str, object] = {"error": principal.authorization_error}
            if (
                principal.authorization_error == "delegation-revoked"
                and principal.delegation_id is not None
            ):
                error["delegationId"] = principal.delegation_id
            return web.json_response(
                error,
                status=503
                if principal.authorization_error == "authorization-store-unavailable"
                else 403,
            )
        if (
            capability is None
            and (
                authenticator is not None
                or forwarded_by is not None
                or trusted_entry is not None
                or machine_access is not None
                or native is not None
            )
            and not isinstance(request.match_info.route, SystemRoute)
        ):
            return web.json_response(
                {
                    "error": "authorization-policy-missing",
                    "message": "this route is not classified by the capability policy",
                },
                status=403,
            )
        if isinstance(capability, str) and not principal.allows(capability):
            if canonical in federated_asset_paths:
                return _federated_error(
                    "forbidden",
                    f"this route requires {capability}",
                    403,
                )
            if is_media_ingest:
                return web.json_response(
                    {
                        "error": {
                            "code": "asset.media.capability_required",
                            "message": "this route requires assets:write",
                        }
                    },
                    status=403,
                )
            return web.json_response(
                {
                    "error": "capability-required",
                    "capability": capability,
                    "message": f"this route requires {capability}",
                },
                status=403,
            )
        if forward_to is None and native is None:
            return await handler(request)

        pending = asyncio.ensure_future(handler(request))
        try:
            while True:
                done, _ = await asyncio.wait({pending}, timeout=1)
                if done:
                    try:
                        response = await pending
                    except web.HTTPException:
                        await require_current_forwarding_authority(request, response=True)
                        raise
                    await require_current_forwarding_authority(request, response=True)
                    return response
                await require_current_forwarding_authority(request, response=True)
        finally:
            if not pending.done():
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending

    @web.middleware
    async def authenticate(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        response_task = request.get(REQUEST_LIFETIME_KEY, asyncio.current_task())
        assert response_task is not None
        check_transmission = False
        try:
            response = await authenticate_request(request, handler)
            check_transmission = True
            return response
        except web.HTTPException:
            check_transmission = True
            raise
        finally:
            native = request.get(_NATIVE_CALLER_KEY)
            if native is not None:
                # aiohttp's per-request task sends the response after middleware
                # returns. request.task instead owns the keep-alive connection.
                async def release_native() -> None:
                    try:
                        while not response_task.done():
                            done, _ = await asyncio.wait(
                                {response_task}, timeout=1 if check_transmission else None
                            )
                            if done:
                                break
                            try:
                                await native.current(response=True)
                            except web.HTTPException:
                                # Headers may already be sent. Stop this response,
                                # but never close a reused keep-alive connection.
                                if not response_task.done():
                                    if request.transport is not None:
                                        request.transport.close()
                                    response_task.cancel()
                                    await asyncio.gather(response_task, return_exceptions=True)
                                break
                    finally:
                        await close_native(native)

                task = asyncio.create_task(release_native())
                native_releases.add(task)
                task.add_done_callback(native_releases.discard)

    @web.middleware
    async def federated_authority_errors(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        try:
            return await handler(request)
        except web.HTTPServiceUnavailable as exc:
            route = request.match_info.route
            resource = route.resource if isinstance(route, ResourceRoute) else None
            if (
                isinstance(exc.__cause__, LibraryError)
                and resource is not None
                and resource.canonical in federated_asset_paths
            ):
                return _federated_error(
                    "service-unavailable", "the service is temporarily unavailable", 503
                )
            raise

    if federated_asset_paths:
        app.middlewares.append(federated_authority_errors)
    app[REQUEST_AUTHORIZER_KEY] = authenticate
    app.middlewares.append(authenticate)
