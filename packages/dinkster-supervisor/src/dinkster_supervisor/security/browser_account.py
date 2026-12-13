"""Browser ownership and native-session validity shared with the public entry."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, cast

from aiohttp import web

from .auth import BROWSER_ORIGINS_KEY, browser_owner_for, entry_origin
from .principals import Principal

ACCOUNT_COOKIE = "dinkster_account"
BROWSER_BINDING_PATH_ENV = "DINKSTER_BROWSER_BINDING_PATH"


def native_session_matches(path: Path, session_id: str) -> bool:
    """Check the native session without refreshing or exposing its credentials."""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(state, dict):
        return False
    state = cast(dict[str, object], state)
    if state.get("format") != "dinkster.account/1":
        return False
    expiry = state.get("expires_at")
    return (
        state.get("session_id") == session_id
        and isinstance(expiry, (int, float))
        and not isinstance(expiry, bool)
        and math.isfinite(expiry)
        and expiry > time.time()
    )


def same_origin(request: web.Request) -> bool:
    # A private engine sees its proxy's Host rather than the browser origin.
    # WebSocket handshakes lack Sec-Fetch-Site, so allowed origins also count.
    site = request.headers.get("Sec-Fetch-Site")
    if site == "same-origin":
        return True
    origin = request.headers.get("Origin")
    return site != "cross-site" and (
        origin is None
        or origin == f"{request.scheme}://{request.host}"
        or origin in request.app.get(BROWSER_ORIGINS_KEY, frozenset[str]())
    )


@dataclass(frozen=True)
class _Binding:
    token_hash: str = field(default="", repr=False)
    revision: str = field(default_factory=lambda: secrets.token_hex(16))
    native_session: str | None = field(default=None, repr=False)
    native_state_path: str | None = field(default=None, repr=False)
    principal: Principal | None = None
    initiator: Principal | None = None
    previous_revision: str | None = None
    transition_request: str | None = None


class BrowserAccount:
    def __init__(self, native_state_path: Path | None = None, *, path: Path | None = None) -> None:
        self._native_state_path = native_state_path
        self._path = path
        self._binding = _Binding()
        self._token = ""
        if path is not None:
            path.touch(mode=0o600, exist_ok=True)
            with closing(sqlite3.connect(path, isolation_level=None)) as connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS browser_binding "
                    "(id INTEGER PRIMARY KEY CHECK (id = 1), revision TEXT, value TEXT)"
                )
        if native_state_path is not None:
            binding = self._read()
            if binding.native_session is not None and binding.native_state_path != str(
                native_state_path.resolve()
            ):
                self._write(_Binding(), replacing=binding.revision)

    def _read(self) -> _Binding:
        if self._path is None:
            return self._binding
        with closing(sqlite3.connect(self._path, isolation_level=None)) as connection:
            row = connection.execute("SELECT value FROM browser_binding WHERE id = 1").fetchone()
        if row is None:
            return self._binding
        value = json.loads(row[0])
        for name in ("principal", "initiator"):
            if value[name] is not None:
                value[name] = Principal(**value[name])
        return _Binding(**value)

    def _write(self, binding: _Binding, *, replacing: str | None = None) -> None:
        if self._path is None:
            if replacing is None or self._binding.revision == replacing:
                self._binding = binding
            return
        value = {item.name: getattr(binding, item.name) for item in fields(_Binding)}
        for name in ("principal", "initiator"):
            principal = cast(Principal | None, value[name])
            if principal is not None:
                record: dict[str, Any] = {
                    item.name: getattr(principal, item.name) for item in fields(Principal)
                }
                record["grants"] = {
                    scope: sorted(grants) for scope, grants in principal.grants.items()
                }
                record["machine_permissions"] = sorted(principal.machine_permissions)
                value[name] = record
        encoded = json.dumps(value)
        with closing(sqlite3.connect(self._path, isolation_level=None)) as connection:
            if replacing is None:
                connection.execute(
                    "INSERT OR REPLACE INTO browser_binding VALUES (1, ?, ?)",
                    (binding.revision, encoded),
                )
            else:
                # Invalidating an old stream must not end a newer browser's binding.
                connection.execute(
                    "UPDATE browser_binding SET revision = ?, value = ? "
                    "WHERE id = 1 AND revision = ?",
                    (binding.revision, encoded, replacing),
                )

    @property
    def revision(self) -> str:
        return self._read().revision

    @property
    def principal(self) -> Principal | None:
        return self._read().principal

    @property
    def initiator(self) -> Principal | None:
        return self._read().initiator

    def owns(self, request: web.Request) -> bool:
        return browser_owner_for(request) == self.revision

    def owner(self, request: web.Request) -> str | None:
        return self.cookie_owner(request.cookies.get(ACCOUNT_COOKIE))

    def cookie_owner(self, token: str | None) -> str | None:
        """Resolve ownership in this binding's namespace, including pending sign-in."""
        if token is None:
            return None
        binding = self._read()
        return binding.revision if self._owns(token, binding) else ""

    @staticmethod
    def _owns(token: str, binding: _Binding) -> bool:
        return bool(binding.token_hash) and secrets.compare_digest(
            hashlib.sha256(token.encode()).hexdigest(), binding.token_hash
        )

    def begin(self, principal: Principal, *, request_id: str) -> None:
        binding = self._read()
        if principal.browser_session_id == binding.revision and binding.initiator is not None:
            principal = binding.initiator
        self._token = secrets.token_urlsafe(32)
        self._write(
            _Binding(
                token_hash=hashlib.sha256(self._token.encode()).hexdigest(),
                initiator=principal,
                previous_revision=binding.revision,
                transition_request=request_id,
            )
        )

    def complete(self, revision: str, native_session: str, principal: Principal) -> None:
        if self._native_state_path is None:
            raise ValueError("Only the native account may complete a browser sign-in")
        binding = self._read()
        self._write(
            replace(
                binding,
                native_session=native_session,
                native_state_path=str(self._native_state_path.resolve()),
                principal=principal,
            ),
            replacing=revision,
        )

    def end(self, *, request_id: str) -> None:
        revision = self.revision
        self._write(
            _Binding(previous_revision=revision, transition_request=request_id), replacing=revision
        )
        self._token = ""

    def transitioned(self, principal: Principal, request_id: str) -> bool:
        binding = self._read()
        return (
            bool(request_id)
            and principal.browser_session_id is not None
            and binding.previous_revision == principal.browser_session_id
            and binding.transition_request == request_id
        )

    def current(self, principal: Principal) -> bool:
        binding = self._read()
        if principal.browser_session_id != binding.revision or binding.native_session is None:
            return False
        if binding.native_state_path is None or not native_session_matches(
            self._native_state_path or Path(binding.native_state_path), binding.native_session
        ):
            self._write(_Binding(), replacing=binding.revision)
            return False
        return True

    def authenticate(self, request: web.Request) -> Principal | None:
        token = request.cookies.get(ACCOUNT_COOKIE)
        return self.authenticate_cookie(
            token, origin_allowed=token is None or same_origin(request), path=request.path
        )

    def authenticate_cookie(
        self, token: str | None, *, origin_allowed: bool, path: str
    ) -> Principal | None:
        """Resolve a cookie against this binding and its current native session."""
        if token is None:
            return None
        if not origin_allowed:
            raise web.HTTPForbidden(
                text='{"error":"same-origin-required"}', content_type="application/json"
            )
        binding = self._read()
        owns = self._owns(token, binding)
        if owns and binding.principal is not None and self.current(binding.principal):
            return binding.principal
        if owns and binding.principal is None:
            return None
        # Account controls clear a stale binding without granting account authority.
        if path in {"/api/account", "/api/account/sign-in", "/api/account/sign-out"}:
            return None
        raise web.HTTPUnauthorized(
            text='{"error":"account-session-ended"}', content_type="application/json"
        )

    def cookie(self, response: web.Response, request: web.Request) -> None:
        response.set_cookie(
            ACCOUNT_COOKIE,
            self._token,
            httponly=True,
            secure=entry_origin(request).startswith("https://"),
            samesite="Strict",
            path="/",
        )
