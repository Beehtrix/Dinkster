"""Machine authority resolved at the public entry, separate from project grants."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

from dinkster_security.principals import Principal

MACHINE_PERMISSIONS = frozenset(
    {"manage-storage", "manage-software", "control-engine", "see-machine-details", "manage-access"}
)
ACCESS_LEVELS = frozenset({"locked", "this-computer-only", "signed-in-people", "open"})
MACHINE_KEY_PREFIX = "dinkster_machine_"


class MachineAccessPolicy:
    """Startup level and explicit grants bound to an issuer and person."""

    def __init__(
        self,
        level: str = "this-computer-only",
        *,
        grants: Mapping[tuple[str | None, str], frozenset[str]] | None = None,
        path: Path | None = None,
    ) -> None:
        if level not in ACCESS_LEVELS:
            raise ValueError("unknown machine access level")
        self.level = level
        self._path = path
        self._grants: dict[tuple[str | None, str], frozenset[str]] = {}
        self._keys: dict[str, tuple[str, str]] = {}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path)) as database, database:
                database.execute(
                    "CREATE TABLE IF NOT EXISTS machine_permissions ("
                    "issuer TEXT NOT NULL, principal_id TEXT NOT NULL, permission TEXT NOT NULL, "
                    "PRIMARY KEY (issuer, principal_id, permission))"
                )
                database.execute(
                    "CREATE TABLE IF NOT EXISTS machine_keys ("
                    "key_id TEXT PRIMARY KEY, principal_id TEXT NOT NULL, digest TEXT NOT NULL)"
                )
        for (issuer, principal_id), permissions in (grants or {}).items():
            self.set_permissions(issuer, principal_id, permissions)

    @classmethod
    def from_settings(cls, path: Path, *, level: str | None = None) -> MachineAccessPolicy:
        """Load the saved startup level, or save an explicit startup choice."""
        if level is not None and level not in ACCESS_LEVELS:
            raise ValueError("unknown machine access level")
        policy = cls(path=path)
        with closing(sqlite3.connect(path)) as database, database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS machine_settings ("
                "name TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            row = database.execute(
                "SELECT value FROM machine_settings WHERE name = 'startup_level'"
            ).fetchone()
            selected = level if level is not None else row[0] if row is not None else policy.level
            if selected not in ACCESS_LEVELS:
                raise ValueError("unknown stored machine access level")
            if level is not None:
                database.execute(
                    "INSERT INTO machine_settings (name, value) VALUES ('startup_level', ?) "
                    "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                    (level,),
                )
            policy.level = selected
        return policy

    def create_key(self, principal_id: str) -> tuple[str, str]:
        """Return a revocation ID and a secret shown only at creation."""
        if not principal_id:
            raise ValueError("principal_id must be non-empty")
        key_id = secrets.token_hex(16)
        secret = secrets.token_urlsafe(32)
        digest = hashlib.sha256(secret.encode("ascii")).hexdigest()
        if self._path is not None:
            with closing(sqlite3.connect(self._path)) as database, database:
                database.execute(
                    "INSERT INTO machine_keys (key_id, principal_id, digest) VALUES (?, ?, ?)",
                    (key_id, principal_id, digest),
                )
        else:
            self._keys[key_id] = (principal_id, digest)
        return key_id, f"{MACHINE_KEY_PREFIX}{key_id}.{secret}"

    def revoke_key(self, key_id: str) -> None:
        if self._path is not None:
            with closing(sqlite3.connect(self._path)) as database, database:
                database.execute("DELETE FROM machine_keys WHERE key_id = ?", (key_id,))
        else:
            self._keys.pop(key_id, None)

    def _key_record(self, key_id: str) -> tuple[str, str] | None:
        if self._path is not None:
            with closing(sqlite3.connect(self._path)) as database:
                row = database.execute(
                    "SELECT principal_id, digest FROM machine_keys WHERE key_id = ?", (key_id,)
                ).fetchone()
            return (row[0], row[1]) if row is not None else None
        return self._keys.get(key_id)

    def authenticate_key(self, token: str) -> Principal | None:
        key_id, separator, secret = token.removeprefix(MACHINE_KEY_PREFIX).partition(".")
        if not token.startswith(MACHINE_KEY_PREFIX) or not separator:
            return None
        record = self._key_record(key_id)
        if record is None or not hmac.compare_digest(
            record[1], hashlib.sha256(secret.encode("utf-8")).hexdigest()
        ):
            return None
        return Principal(record[0], {}, machine_key_id=key_id)

    def key_is_current(self, principal: Principal) -> bool:
        record = self._key_record(principal.machine_key_id or "")
        return record is not None and record[0] == principal.principal_id

    def set_permissions(
        self, issuer: str | None, principal_id: str, permissions: frozenset[str]
    ) -> None:
        if not principal_id or not permissions <= MACHINE_PERMISSIONS:
            raise ValueError("invalid machine permission grant")
        if self._path is not None:
            with closing(sqlite3.connect(self._path)) as database, database:
                database.execute(
                    "DELETE FROM machine_permissions WHERE issuer = ? AND principal_id = ?",
                    (json.dumps(issuer), principal_id),
                )
                database.executemany(
                    "INSERT INTO machine_permissions (issuer, principal_id, permission) "
                    "VALUES (?, ?, ?)",
                    [(json.dumps(issuer), principal_id, permission) for permission in permissions],
                )
            return
        self._grants[issuer, principal_id] = frozenset(permissions)

    def permissions_for(
        self, principal: Principal, *, local_to_machine: bool, authenticated: bool
    ) -> frozenset[str]:
        if (
            self.level == "locked"
            or principal.kind != "human"
            or principal.delegation_id is not None
        ):
            return frozenset()
        if self.level == "open" or local_to_machine:
            return MACHINE_PERMISSIONS
        if self.level == "signed-in-people" and authenticated:
            if self._path is not None:
                with closing(sqlite3.connect(self._path)) as database:
                    rows = database.execute(
                        "SELECT permission FROM machine_permissions "
                        "WHERE issuer = ? AND principal_id = ?",
                        (json.dumps(principal.issuer), principal.principal_id),
                    ).fetchall()
                return frozenset(row[0] for row in rows)
            return self._grants.get((principal.issuer, principal.principal_id), frozenset())
        return frozenset()


_MACHINE_ROUTES = {
    ("GET", "/api/settings"): "see-machine-details",
    ("GET", "/api/security"): "see-machine-details",
    ("POST", "/api/security/answers"): "manage-software",
    ("GET", "/api/workers"): "see-machine-details",
    ("GET", "/api/diagnostics"): "see-machine-details",
    ("GET", "/api/environment"): "see-machine-details",
    ("GET", "/memory/status"): "see-machine-details",
    ("GET", "/api/library/storage"): "see-machine-details",
    ("PUT", "/api/library/storage/policy"): "manage-storage",
    ("POST", "/api/library/storage/clear"): "manage-storage",
    ("GET", "/api/assets/resolver-indexes"): "see-machine-details",
    ("POST", "/api/assets/resolver-indexes"): "manage-storage",
    ("POST", "/api/assets/resolver-indexes/refresh"): "manage-storage",
    ("GET", "/api/principals"): "manage-access",
    ("POST", "/api/auth/delegations"): "manage-access",
    ("GET", "/api/account"): "see-machine-details",
    ("POST", "/api/account/sign-in"): "manage-access",
    ("DELETE", "/api/account/sign-in"): "manage-access",
    ("POST", "/api/account/sign-in/code"): "manage-access",
    ("POST", "/api/account/sign-out"): "manage-access",
    ("GET", "/api/models/providers/huggingface"): "see-machine-details",
    ("PUT", "/api/models/providers/huggingface"): "manage-access",
    ("DELETE", "/api/models/providers/huggingface"): "manage-access",
    ("POST", "/api/models/providers/huggingface/sign-in"): "manage-access",
    ("GET", "/api/models/settings"): ("manage-storage", "see-machine-details"),
    ("PUT", "/api/models/settings"): "manage-storage",
    ("POST", "/api/models/inspect"): "manage-storage",
    ("GET", "/api/mounts/locations"): ("manage-storage", "see-machine-details"),
    ("POST", "/api/mounts/locations"): ("manage-storage", "see-machine-details"),
    ("POST", "/api/mounts/resolve-path"): "manage-storage",
    ("POST", "/api/mounts"): "manage-storage",
    ("POST", "/api/mounts/import-file"): "manage-storage",
    ("PUT", "/api/mounts/output"): "manage-storage",
    ("GET", "/api/mounts/removal"): "manage-storage",
    ("POST", "/memory/reset-peak"): "control-engine",
    ("POST", "/memory/reserve"): "control-engine",
    ("GET", "/supervisor/status"): "see-machine-details",
    ("GET", "/supervisor/installs"): "see-machine-details",
    ("POST", "/supervisor/restart"): "control-engine",
    ("POST", "/supervisor/shutdown"): "control-engine",
    ("GET", "/supervisor/folders/places"): "manage-storage",
    ("GET", "/supervisor/folders"): "manage-storage",
    ("POST", "/supervisor/folders/create"): "manage-storage",
    ("GET", "/supervisor/installations"): "see-machine-details",
    ("PUT", "/supervisor/installations/name"): "manage-software",
    ("GET", "/supervisor/installations/facts"): "see-machine-details",
    ("GET", "/supervisor/installations/space"): "see-machine-details",
    ("GET", "/supervisor/installations/git-refs"): "manage-software",
    ("POST", "/supervisor/installations/move/plan"): "manage-software",
    ("POST", "/supervisor/installations/move"): "manage-software",
    ("POST", "/supervisor/installations/remove/plan"): "manage-software",
    ("POST", "/supervisor/installations/remove"): "manage-software",
    ("POST", "/supervisor/installations/development/plan"): "manage-software",
    ("POST", "/supervisor/installations/development"): "manage-software",
    ("GET", "/supervisor/installations/usage"): "see-machine-details",
    ("POST", "/supervisor/installations/folder"): "manage-storage",
    ("GET", "/supervisor/installations/history"): "see-machine-details",
    ("GET", "/supervisor/installations/packs"): "see-machine-details",
    ("GET", "/supervisor/installations/sandbox"): "see-machine-details",
    ("PUT", "/supervisor/installations/sandbox"): "manage-software",
    ("GET", "/supervisor/installations/sandbox/readiness"): "see-machine-details",
    ("GET", "/supervisor/installations/packs/internet"): "see-machine-details",
    ("POST", "/supervisor/installations/packs/internet"): "manage-software",
    ("DELETE", "/supervisor/installations/packs/internet"): "manage-software",
    ("POST", "/supervisor/engine"): "control-engine",
    ("POST", "/supervisor/engine/restart"): "control-engine",
    ("POST", "/supervisor/engine/stop"): "control-engine",
    ("GET", "/supervisor/engine/log"): "see-machine-details",
    ("GET", "/supervisor/setup"): "manage-software",
    ("GET", "/supervisor/installations/update"): "manage-software",
    ("POST", "/supervisor/installations/update"): "manage-software",
    ("GET", "/supervisor/installations/check"): "manage-software",
    ("POST", "/supervisor/installations/check"): "manage-software",
    ("GET", "/supervisor/installations/cleanup"): "manage-storage",
    ("POST", "/supervisor/installations/cleanup"): "manage-storage",
    ("GET", "/supervisor/installations/restore"): "manage-software",
    ("POST", "/supervisor/installations/restore"): "manage-software",
    ("POST", "/supervisor/setup"): "manage-software",
    ("GET", "/supervisor/setup/active"): "see-machine-details",
}
_MACHINE_ROUTE_PATTERNS = {
    ("POST", r"/api/models/providers/huggingface/sign-in/[^/]+"): "manage-access",
    ("DELETE", r"/api/models/providers/huggingface/sign-in/[^/]+"): "manage-access",
    ("PUT", r"/api/principals/.+/permissions"): "manage-access",
    ("DELETE", r"/api/auth/delegations/[^/]+"): "manage-access",
    ("DELETE", r"/api/mounts/[^/]+"): "manage-storage",
    ("PUT", r"/api/mounts/[^/]+/access"): "manage-storage",
    ("PUT", r"/api/mounts/projects/[^/]+"): "manage-storage",
    ("GET", r"/api/mounts/[^/]+/removal"): "manage-storage",
    ("POST", r"/api/mounts/[^/]+/removal"): "manage-storage",
    ("DELETE", r"/api/mounts/[^/]+/removal"): "manage-storage",
    ("DELETE", r"/api/assets/resolver-indexes/[^/]+"): "manage-storage",
    ("GET", r"/api/packs/[^/]+/settings"): "see-machine-details",
    ("PUT", r"/api/packs/[^/]+/settings"): "control-engine",
    ("POST", r"/api/packs/[^/]+/reload"): "manage-software",
    ("DELETE", r"/api/packs/[^/]+"): "manage-software",
    ("PUT", r"/api/settings/[^/]+"): "control-engine",
    ("DELETE", r"/api/settings/[^/]+"): "control-engine",
    ("GET", r"/api/models/locations/[^/]+/children"): "see-machine-details",
    ("PUT", r"/api/models/locations/[^/]+/projects/[^/]+"): "manage-storage",
    ("POST", r"/memory/reserve/[^/]+/renew"): "control-engine",
    ("DELETE", r"/memory/reserve/[^/]+"): "control-engine",
    ("POST", r"/supervisor/installs/[^/]+/start"): "control-engine",
    ("POST", r"/supervisor/installs/[^/]+/stop"): "control-engine",
    ("POST", r"/supervisor/installs/[^/]+/restart"): "control-engine",
    ("POST", r"/supervisor/projects/[^/]+/folder"): "manage-storage",
    ("GET", r"/supervisor/setup/[^/]+"): "see-machine-details",
    ("DELETE", r"/supervisor/setup/[^/]+"): "manage-software",
    ("GET", r"/supervisor/installations/jobs/[^/]+"): "see-machine-details",
    ("DELETE", r"/supervisor/installations/jobs/[^/]+"): "manage-software",
}


def required_machine_permission(
    method: str, path: str, permissions: frozenset[str] = frozenset()
) -> str | None:
    """Select an accepted machine grant, never inferring one from project settings."""
    method = "GET" if method == "HEAD" else method
    permission = _MACHINE_ROUTES.get((method, path))
    if isinstance(permission, tuple):
        return next((option for option in permission if option in permissions), permission[0])
    if permission is not None:
        return permission
    return next(
        (
            permission
            for (verb, pattern), permission in _MACHINE_ROUTE_PATTERNS.items()
            if verb == method and re.fullmatch(pattern, path)
        ),
        None,
    )
