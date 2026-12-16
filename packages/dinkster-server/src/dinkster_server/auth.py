"""Inbound principals, capabilities, and agent permission categories.

Agent token grants are intersected with the currently enabled categories.
The category model is defined by ``PERMISSION_CATEGORIES``; humans are never
masked. Session creation and ending are governed by session-level ownership,
not a category, because all session writes share one capability. Whether an
agent may end a session is therefore a session ACL concern.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import sqlite3
import threading
import time
import tomllib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, cast

from aiohttp import web
from aiohttp.web_urldispatcher import ResourceRoute, SystemRoute
from dinkster_library import LibraryClient, LibraryError
from dinkster_store.http_endpoints import EndpointError, endpoint_for
from dinkster_store.primitives import open_sqlite
from dinkster_token_verifier import TokenVerifier  # pyright: ignore[reportMissingTypeStubs]

from .federated_assets_v1 import ErrorResponseV1, ErrorV1, encode_error_response

_BEARER_TOKEN = re.compile(r"[A-Za-z0-9\-._~+/]+=*")
_DELEGATION_TOKEN_PREFIX = "dinkster_delegate_"
_AUTHENTICATED = object()
WS_TICKET_TTL_SECONDS = 30

CAPABILITIES = frozenset(
    {
        "jobs:submit",
        "jobs:read",
        "jobs:cancel",
        "history:read",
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
        "edit": frozenset({"sessions:write"}),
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
        # Grants no capability: it lets an agent pass the operator check while
        # its owner is an operator (see Principal.operates).
        "operate": frozenset(),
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
        "operate": False,
    }
)


def _federated_error(
    code: str,
    reason: str,
    status: int,
    *,
    headers: Mapping[str, str] | None = None,
) -> web.Response:
    body = encode_error_response(ErrorResponseV1(ErrorV1(code, reason=reason)), status=status)
    return web.json_response(body, status=status, headers=headers)


class AuthError(ValueError):
    """An inbound authentication configuration is malformed."""


AGENT_ID_PREFIX = "agent:"
"""Starts every id the engine makes for an agent acting for an owner."""


@dataclass(frozen=True, slots=True)
class Principal:
    """An authenticated identity with immutable capabilities per scope."""

    principal_id: str
    grants: Mapping[str, frozenset[str]]
    kind: str = "human"
    expires_at: float | None = None
    delegation_id: str | None = None
    session_id: str | None = None
    display_name: str | None = None
    local: bool = False
    verified_jwt: bool = False
    authorization_error: str | None = None
    browser_session_id: str | None = None
    issuer: str | None = None
    """The identity issuer that verified ``principal_id``; None when an operator named it."""
    owner_id: str | None = None
    """The human an agent acts for; None for a human."""
    operates: bool = False
    """An agent whose operate switch is on while its owner is an operator."""

    @property
    def authority_id(self) -> str:
        """Whose roles, secrets, approvals and limits a request draws on.

        An agent acts as itself (``principal_id``) but under its owner's
        authority, so ACLs, owned resources and per-user ceilings key by this.
        """
        return self.owner_id or self.principal_id

    def __post_init__(self) -> None:
        if not self.principal_id:
            raise ValueError("principal_id must be non-empty")
        if self.principal_id.startswith(AGENT_ID_PREFIX) and self.owner_id is None:
            # agent: ids name the agents the engine makes for an owner; anyone
            # else holding one would share that agent's switches and actors.
            raise ValueError("principal ids starting with 'agent:' are reserved for agents")
        if self.kind not in {"human", "agent"}:
            raise ValueError("kind must be 'human' or 'agent'")
        frozen = {scope: frozenset(capabilities) for scope, capabilities in self.grants.items()}
        object.__setattr__(self, "grants", MappingProxyType(frozen))

    def allows(self, capability: str) -> bool:
        """Authorize a route when any scope grants the capability."""
        return any(capability in capabilities for capabilities in self.grants.values())

    @property
    def is_person(self) -> bool:
        """A person acting directly, not an agent of any kind."""
        return self.kind == "human" and self.delegation_id is None

    @property
    def is_operator(self) -> bool:
        """A person with settings authority: one who administers this engine."""
        return self.is_person and self.allows("settings:write")

    @property
    def may_operate(self) -> bool:
        """Passes the operator check: an operator, or an agent one let operate."""
        return self.is_operator or self.operates

    def allows_in(self, scope: str, capability: str) -> bool:
        """Authorize one capability against one resource scope."""
        if self.local:
            return self.allows(capability)
        return capability in self.grants.get(scope, ())

    def scopes_for(self, capability: str) -> frozenset[str]:
        """Every scope granting a capability."""
        return frozenset(
            scope for scope, capabilities in self.grants.items() if capability in capabilities
        )


class Authenticator(Protocol):
    """Resolve one opaque bearer credential without framework coupling."""

    async def authenticate(self, token: str) -> Principal | None: ...


class BrowserAuthenticator(Protocol):
    """Authenticate an initiating browser and recheck its session on live streams."""

    def authenticate(self, request: web.Request) -> Principal | None: ...

    def current(self, principal: Principal) -> bool: ...

    def signed_in(self, principal_id: str) -> Principal | None:
        """The account principal while that account is signed in on this machine."""
        ...


BROWSER_AUTH_KEY: web.AppKey[BrowserAuthenticator] = web.AppKey("browser_auth")
# Exact browser origins the operator allows, never "*". Behind a proxy such as
# the supervisor, the browser's origin is not this server's own Host.
BROWSER_ORIGINS_KEY: web.AppKey[frozenset[str]] = web.AppKey("browser_origins")


class StaticBearerAuthenticator:
    """Operator-managed static bearer credentials loaded from auth.toml."""

    def __init__(self, principals: Mapping[str, Principal]) -> None:
        self._principals = dict(principals)

    async def authenticate(self, token: str) -> Principal | None:
        # Compare opaque secrets without reflecting them in diagnostics.
        if _BEARER_TOKEN.fullmatch(token) is None:
            return None
        found = None
        for candidate, principal in self._principals.items():
            if secrets.compare_digest(token, candidate):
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
        self._issuer = issuer
        self._verifier = TokenVerifier(
            jwks_url=jwks_url,
            issuer=issuer,
            audience=audience,
        )
        self._owner_scope = owner_scope

    async def authenticate(self, token: str) -> Principal | None:
        verified = await self._verifier.verify(token)
        if verified is None or verified.principal_id.startswith(AGENT_ID_PREFIX):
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


def _authority_request(
    library: LibraryClient, operation: str, **arguments: object
) -> dict[str, object]:
    try:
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

    def __init__(self, path: str | Path | LibraryClient | None = None) -> None:
        self.path = path
        self._helper = path if isinstance(path, LibraryClient) else None
        if self._helper is not None and "permissions" not in cast(
            "list[str]", self._helper.hello["capabilities"]
        ):
            raise ValueError("library helper does not support permissions")
        self._lock = threading.Lock()
        self._values: dict[str, dict[str, bool]] = {}
        self._revisions: dict[str, int] = {}
        self._conn: sqlite3.Connection | None = None
        if path is not None and not isinstance(path, LibraryClient):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = open_sqlite(path, check_same_thread=False)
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

    def categories(self, principal_id: str, owner_id: str | None = None) -> dict[str, bool]:
        """An agent's switches: the defaults, then its owner's row, then its own.

        A human's row holds the switches every agent of theirs starts from,
        so a switch saved for all agents before per-agent rows existed keeps
        applying until that agent's own row says otherwise.
        """
        resolved = dict(AGENT_PERMISSION_DEFAULTS)
        with self._lock:
            for key in (owner_id, principal_id):
                if key is None:
                    continue
                if self._helper is not None:
                    resolved.update(self._read_shared(key))
                elif self._conn is None:
                    resolved.update(self._values.get(key, {}))
                else:
                    rows = self._conn.execute(
                        "SELECT category, enabled FROM principal_permissions"
                        " WHERE principal_id = ?",
                        (key,),
                    ).fetchall()
                    resolved.update({str(category): bool(enabled) for category, enabled in rows})
        return resolved

    def forget(self, principal_id: str) -> None:
        """Drop a revoked agent's switches; it can never act again.

        A library helper drops them in the revocation's own transaction.
        """
        with self._lock:
            if self._helper is not None:
                self._revisions.pop(principal_id, None)
            elif self._conn is None:
                self._values.pop(principal_id, None)
            else:
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM principal_permissions WHERE principal_id = ?",
                        (principal_id,),
                    )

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
        categories = self.categories(principal.principal_id, principal.owner_id)
        # Before masking, an owned agent's grants are its owner's, so this asks
        # whether the owner is an operator now.
        operates = (
            categories["operate"]
            and principal.owner_id is not None
            and principal.allows("settings:write")
        )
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
            operates=operates,
        )


LOCAL_PRINCIPAL = Principal(
    principal_id="local",
    grants={"local": CAPABILITIES},
    local=True,
)
LOCAL_AGENT_ID = "agent:local"
"""The built-in agent: an agent that says so on a request no credential names."""


def built_in_agent(principal: Principal) -> Principal:
    """The built-in agent acting for ``principal`` with its grants.

    Each owner has its own: ``agent:local`` for the local operator and
    ``agent:built-in:<owner>`` for a signed-in account. A delegation's
    ``agent:<delegationId>`` never contains a colon, so neither can equal one.
    """
    agent_id = (
        LOCAL_AGENT_ID
        if principal.local
        else AGENT_ID_PREFIX + "built-in:" + principal.principal_id
    )
    return replace(principal, principal_id=agent_id, kind="agent", owner_id=principal.principal_id)


PRINCIPAL_KEY: web.RequestKey[Principal] = web.RequestKey("dinkster_principal")
RAW_PRINCIPAL_KEY: web.RequestKey[Principal] = web.RequestKey("dinkster_raw_principal")


def principal_for(request: web.Request) -> Principal:
    """Read the request-bound principal; there is no ambient identity."""
    principal = request[PRINCIPAL_KEY]
    if principal is LOCAL_PRINCIPAL:
        return principal
    if RAW_PRINCIPAL_KEY not in request:
        return principal
    principal = request[RAW_PRINCIPAL_KEY]
    if principal.browser_session_id is not None:
        browser = request.app.get(BROWSER_AUTH_KEY)
        if browser is None or not browser.current(principal):
            return replace(principal, grants={}, authorization_error="account-session-ended")
    if principal.expires_at is not None and principal.expires_at <= time.time():
        return replace(principal, grants={})
    try:
        if principal.delegation_id is not None:
            authorization_error, owner_kind = request.app[DELEGATIONS_KEY].status(
                principal.delegation_id
            )
            if authorization_error is not None:
                return replace(principal, grants={}, authorization_error=authorization_error)
            if not principal.local:
                assert principal.owner_id is not None
                owner = _owner_authority(request.app, principal.owner_id, owner_kind)
                if isinstance(owner, str):
                    return replace(principal, grants={}, authorization_error=owner)
                principal = replace(
                    principal,
                    grants={
                        scope: owner.grants.get(scope, frozenset()) - {"principals:manage"}
                        for scope in principal.grants
                    },
                    issuer=owner.issuer,
                )
        return request.app[PRINCIPAL_PERMISSIONS_KEY].apply(principal)
    except web.HTTPServiceUnavailable:
        if request.headers.get("Upgrade", "").lower() != "websocket":
            raise
        # Streams must withdraw authority, not write an HTTP error into a WebSocket.
        return replace(principal, grants={}, authorization_error="authorization-store-unavailable")


def _owner_authority(
    app: web.Application, owner_id: str, owner_kind: str | None
) -> Principal | str:
    """The authority a delegation's owner holds now, or why it holds none.

    A static-token owner holds its configured grants at any time; an account
    owner while that account is signed in on this engine; a JWT owner until
    the expiry of the last JWT it presented here (kept in memory, so a restart
    waits for its next request). Records minted before the owner's sign-in
    kind was stored try each kind in turn.
    """
    seen = app[OWNER_PRESENCE_KEY].last(owner_id)
    presence = app[AGENT_PRESENCE_KEY]()
    if presence is not None and (seen is None or time.monotonic() - seen[1] >= presence):
        return "user-session-required"
    if owner_kind in (None, "token"):
        static = app[STATIC_PRINCIPALS_KEY]
        owner = static.principal(owner_id) if static is not None else None
        if owner is not None:
            return owner
        if owner_kind == "token":
            return "delegation-owner-unknown"
    if owner_kind in (None, "account"):
        browser = app.get(BROWSER_AUTH_KEY)
        owner = browser.signed_in(owner_id) if browser is not None else None
        if owner is not None:
            return owner
    if owner_kind in (None, "jwt") and seen is not None:
        owner = seen[0]
        if owner.verified_jwt and owner.expires_at is not None and owner.expires_at > time.time():
            return owner
    return "user-session-required"


def sign_in_kind(principal: Principal) -> str:
    """How a delegation owner signed in: an account, an identity JWT, or a static token."""
    if principal.browser_session_id is not None:
        return "account"
    return "jwt" if principal.verified_jwt else "token"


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
        if principal_id.startswith(AGENT_ID_PREFIX):
            raise AuthError(f"{where}.principalId must not start with {AGENT_ID_PREFIX!r}")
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


PRINCIPAL_PERMISSIONS_KEY: web.AppKey[PrincipalPermissionStore] = web.AppKey(
    "principal_permissions"
)
KNOWN_PRINCIPALS_KEY: web.AppKey[dict[str, Principal]] = web.AppKey("known_principals")


def add_principal_routes(
    app: web.Application,
    authenticator: Authenticator | None,
    store: PrincipalPermissionStore,
) -> None:
    app[PRINCIPAL_PERMISSIONS_KEY] = store
    static_authenticator = None
    if isinstance(authenticator, StaticBearerAuthenticator):
        static_authenticator = authenticator
    elif isinstance(authenticator, CompositeAuthenticator):
        static_authenticator = authenticator.static_authenticator
    if static_authenticator is not None:
        app[KNOWN_PRINCIPALS_KEY].update(
            (principal.principal_id, principal)
            for principal in static_authenticator.known_principals()
        )
    from dinkster_store.http_endpoints import install_routes

    from .routes.identity import principal_routes

    install_routes(app, principal_routes)


class OwnerPresence:
    """When each human last sent an authenticated request, and with what authority."""

    def __init__(self) -> None:
        self._owners: dict[str, tuple[Principal, float]] = {}

    def seen(self, principal: Principal) -> None:
        owners = self._owners
        # Reinsert so iteration order is least recently seen first.
        if owners.pop(principal.principal_id, None) is None and len(owners) >= 4096:
            owners.pop(next(iter(owners)))
        owners[principal.principal_id] = (principal, time.monotonic())

    def last(self, principal_id: str) -> tuple[Principal, float] | None:
        return self._owners.get(principal_id)


OWNER_PRESENCE_KEY: web.AppKey[OwnerPresence] = web.AppKey("owner_presence")
# The agent-presence-seconds runtime setting: None, or how recently an owner
# must have been seen for its delegated agents to act.
AGENT_PRESENCE_KEY: web.AppKey[Callable[[], int | None]] = web.AppKey("agent_presence")
# The operator's static principals; None without --auth.
STATIC_PRINCIPALS_KEY: web.AppKey[StaticBearerAuthenticator | None] = web.AppKey(
    "static_principals"
)
# Whether requests must sign in; without it every local caller has full
# authority, so a delegation could not limit anything.
SIGN_IN_REQUIRED_KEY: web.AppKey[bool] = web.AppKey("sign_in_required")


class DelegationStore:
    """Durable hash-only credentials with owner permissions stored by principal."""

    def __init__(self, path: str | Path | LibraryClient | None = None) -> None:
        self._helper = path if isinstance(path, LibraryClient) else None
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if self._helper is not None:
            if "delegations" not in cast("list[str]", self._helper.hello["capabilities"]):
                raise ValueError("library helper does not support delegations")
            return
        if path is not None:
            assert not isinstance(path, LibraryClient)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = open_sqlite(path if path is not None else ":memory:", check_same_thread=False)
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
                    revoked_at REAL,
                    owner_kind TEXT
                )"""
            )
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(delegations)")}
            if "owner_kind" not in columns:
                # Records from before the owner's sign-in kind was stored keep NULL.
                self._conn.execute("ALTER TABLE delegations ADD COLUMN owner_kind TEXT")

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
                "SELECT id, principal_id AS principalId, agent_principal_id AS agentPrincipalId, "
                "scope, session_id AS sessionId, "
                "display_name AS displayName, expires_at AS expiresAt, revoked_at AS revokedAt, "
                "owner_kind AS ownerKind FROM delegations WHERE "
                + ("credential_hash" if credential else "id")
                + " = ?",
                (identifier,),
            ).fetchone()
            return dict(row) if row is not None else None

    def status(self, delegation_id: str) -> tuple[str | None, str | None]:
        """Why the delegation is unusable (or None), and how its owner signed in."""
        row = self._find(delegation_id)
        expiry = cast("float | None", row.get("expiresAt")) if row else None
        if row is None or (expiry is not None and expiry <= time.time()):
            return "authorization-expired", None
        owner = cast("str | None", row.get("ownerKind"))
        return ("delegation-revoked" if row.get("revokedAt") is not None else None), owner

    def authenticate(self, token: str) -> Principal | None:
        row = self._find(hashlib.sha256(token.encode()).hexdigest(), credential=True)
        expiry = cast("float | None", row.get("expiresAt")) if row else None
        if row is None or (expiry is not None and expiry <= time.time()):
            return None
        return Principal(
            cast(str, row["agentPrincipalId"]),
            {cast(str, row["scope"]): frozenset()},
            kind="agent",
            owner_id=cast(str, row["principalId"]),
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

    def revoke(self, principal_id: str, delegation_id: str) -> bool:
        """Revoke ``principal_id``'s delegation; whether this call revoked it."""
        with self._lock:
            if self._helper is not None:
                return bool(
                    _authority_request(
                        self._helper,
                        "delegations.revoke",
                        principalId=principal_id,
                        id=delegation_id,
                    )["revoked"]
                )
            assert self._conn is not None
            with self._conn:
                return (
                    self._conn.execute(
                        "UPDATE delegations SET revoked_at = ? WHERE principal_id = ? AND id = ?"
                        " AND revoked_at IS NULL",
                        (time.time(), principal_id, delegation_id),
                    ).rowcount
                    > 0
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
                        "agentPrincipalId": AGENT_ID_PREFIX + delegation_id,
                        "credentialHash": hashlib.sha256(token.encode()).hexdigest(),
                        "scope": scope,
                        "sessionId": session_id,
                        "displayName": name,
                        "createdAt": now,
                        "ownerKind": sign_in_kind(principal),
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
                "INSERT INTO delegations (id, principal_id, agent_principal_id, credential_hash,"
                " scope, session_id, display_name, created_at, expires_at, owner_kind)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    delegation_id,
                    principal.principal_id,
                    AGENT_ID_PREFIX + delegation_id,
                    hashlib.sha256(token.encode()).hexdigest(),
                    scope,
                    session_id,
                    name,
                    now,
                    expiry,
                    sign_in_kind(principal),
                ),
            )
        return {
            "token": token,
            "id": delegation_id,
            **({"expiresAt": expiry} if expiry is not None else {}),
        }


DELEGATIONS_KEY: web.AppKey[DelegationStore] = web.AppKey("delegations")


_CATALOG_PATHS = frozenset(
    {
        "/api/workers",
        "/api/composition",
        "/api/diagnostics",
        "/api/extensions/snapshot",
    }
)
_CATALOG_PREFIXES = ("/api/packs/", "/packs/")


def required_capability(method: str, path: str) -> str | object | None:
    """Map routes not yet declared through http_endpoints onto the frozen
    vocabulary; a declared endpoint carries its own capability."""
    read = method in {"GET", "HEAD"}
    if read and (
        path in _CATALOG_PATHS or any(path.startswith(prefix) for prefix in _CATALOG_PREFIXES)
    ):
        return _AUTHENTICATED
    if path in {"/api/generation/models", "/v1/models"}:
        return _AUTHENTICATED
    if path in {"/api/generation/models/load", "/api/generation/models/unload"}:
        return "settings:write"
    if path.startswith("/api/generation/sessions/"):
        return "sessions:write"
    if path == "/api/generation" or path in {
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/responses",
    }:
        return "jobs:submit"
    if path.startswith("/api/training"):
        return "training:read"
    if path == "/api/environment":
        return "assets:read"
    if path.startswith("/api/install/activation"):
        return "settings:read" if read else "settings:write"
    if path.startswith("/api/packs/"):
        return "settings:write"
    if path == "/api/assets/guess":
        return "assets:read"
    if read and path == "/api/output-profiles/model":
        return "assets:read"
    if path.startswith(("/api/assets", "/api/library", "/api/projects", "/assets")):
        return "assets:read" if read else "assets:write"
    return None


def install_auth(
    app: web.Application,
    authenticator: Authenticator | None = None,
    *,
    route_capabilities: Mapping[tuple[str, str], str] | None = None,
    federated_asset_paths: frozenset[str] = frozenset(),
    permission_store: PrincipalPermissionStore | None = None,
    agent_presence_seconds: Callable[[], int | None] = lambda: None,
) -> None:
    """Attach one principal per request and enforce route capabilities."""
    app[WS_TICKETS_KEY] = WebSocketTicketStore()
    store = permission_store or PrincipalPermissionStore()
    app[PRINCIPAL_PERMISSIONS_KEY] = store
    app[KNOWN_PRINCIPALS_KEY] = {}
    app[DELEGATIONS_KEY] = DelegationStore(store.path)
    app[OWNER_PRESENCE_KEY] = OwnerPresence()
    app[AGENT_PRESENCE_KEY] = agent_presence_seconds
    app[STATIC_PRINCIPALS_KEY] = (
        authenticator
        if isinstance(authenticator, StaticBearerAuthenticator)
        else authenticator.static_authenticator
        if isinstance(authenticator, CompositeAuthenticator)
        else None
    )
    app[SIGN_IN_REQUIRED_KEY] = authenticator is not None

    async def close_delegations(app: web.Application) -> None:
        app[DELEGATIONS_KEY].close()

    app.on_cleanup.append(close_delegations)
    from dinkster_store.http_endpoints import install_routes

    from .routes.identity import auth_routes

    install_routes(app, auth_routes)

    @web.middleware
    async def authenticate(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        route = request.match_info.route
        resource = route.resource if isinstance(route, ResourceRoute) else None
        canonical = resource.canonical if resource is not None else None
        is_media_ingest = request.method == "POST" and canonical == "/api/assets/media"
        endpoint = endpoint_for(request)
        # Only a route declared to take a socket ticket redeems one.
        ticket = (
            request.query.get("ticket")
            if endpoint is not None
            and endpoint.socket_ticket
            and request.headers.get("Upgrade", "").lower() == "websocket"
            else None
        )
        browser = request.app.get(BROWSER_AUTH_KEY)
        browser_principal = (
            browser.authenticate(request)
            if browser is not None and "Authorization" not in request.headers
            else None
        )
        if browser_principal is not None:
            if ticket is not None:
                ticket_principal = request.app[WS_TICKETS_KEY].redeem(ticket)
                if ticket_principal is None or (
                    ticket_principal.authority_id != browser_principal.principal_id
                    or ticket_principal.browser_session_id != browser_principal.browser_session_id
                ):
                    return web.json_response({"error": "account-session-ended"}, status=401)
                # The ticket carries what the browser's request said it was, such
                # as an agent running in the page, which a socket cannot say itself.
                if ticket_principal.kind == "agent":
                    browser_principal = built_in_agent(browser_principal)
            if (
                authenticator is None
                and browser_principal.kind == "human"
                and request.headers.get("X-Dinkster-Actor-Kind") == "agent"
            ):
                browser_principal = built_in_agent(browser_principal)
            request[RAW_PRINCIPAL_KEY] = browser_principal
            request[PRINCIPAL_KEY] = store.apply(browser_principal)
        elif authenticator is None:
            local = LOCAL_PRINCIPAL
            if request.headers.get("X-Dinkster-Actor-Kind") == "agent":
                local = built_in_agent(LOCAL_PRINCIPAL)
            if ticket is not None:
                local = request.app[WS_TICKETS_KEY].redeem(ticket) or local
            request[PRINCIPAL_KEY] = local
            request[RAW_PRINCIPAL_KEY] = local
        elif request.path == "/api/health":
            return await handler(request)
        else:
            scheme, separator, token = request.headers.get("Authorization", "").partition(" ")
            principal = None
            if separator and scheme.lower() == "bearer" and _BEARER_TOKEN.fullmatch(token):
                if token.startswith(_DELEGATION_TOKEN_PREFIX):
                    principal = request.app[DELEGATIONS_KEY].authenticate(token)
                if principal is None:
                    principal = await authenticator.authenticate(token)
            if principal is None and ticket is not None:
                principal = request.app[WS_TICKETS_KEY].redeem(ticket)
            if principal is None:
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
            request[RAW_PRINCIPAL_KEY] = principal
            request[PRINCIPAL_KEY] = store.apply(principal)

        raw = request[RAW_PRINCIPAL_KEY]
        if raw.browser_session_id is not None and browser_principal is None:
            return web.json_response({"error": "account-session-ended"}, status=401)
        if (
            authenticator is not None
            and raw.kind != "agent"
            and request.headers.get("X-Dinkster-Actor-Kind") == "agent"
        ):
            return web.json_response({"error": "agent-delegation-required"}, status=403)
        if raw.kind == "human" and not raw.local and raw.delegation_id is None:
            request.app[OWNER_PRESENCE_KEY].seen(raw)
        if raw.kind == "human" or (
            not raw.local and raw.delegation_id is None and raw.owner_id is None
        ):
            known = request.app[KNOWN_PRINCIPALS_KEY]
            if len(known) >= 4096 and raw.principal_id not in known:
                known.pop(next(iter(known)))
            known[raw.principal_id] = raw
        # A session-bound delegation reaches only routes whose path model
        # declares the session it is bound to.
        if raw.session_id is not None and (
            request.path != "/api/auth/ws-ticket"
            and (endpoint is None or endpoint.path_value(request, "session_id") != raw.session_id)
        ):
            return web.json_response({"error": "delegation-session-required"}, status=403)

        capability = (
            (endpoint.capability if endpoint.capability is not None else _AUTHENTICATED)
            if endpoint is not None
            else (
                (route_capabilities or {}).get((request.method, cast(str, canonical)))
                or required_capability(request.method, request.path)
            )
        )
        principal = principal_for(request)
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
            and authenticator is not None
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
        if endpoint is not None and endpoint.person_only and not principal.is_person:
            person_error = EndpointError(403, "person-required", "Only a person can do this.")
            person_error.headers = endpoint.error_headers
            return person_error.response()
        if endpoint is not None and endpoint.operator and not principal.may_operate:
            operator_error = EndpointError(
                403, "operator-required", "A local operator is required."
            )
            operator_error.headers = endpoint.error_headers
            return operator_error.response()
        return await handler(request)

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
    app.middlewares.append(authenticate)
