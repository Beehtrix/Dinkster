"""Account-owned trust choices for authenticated execution machines."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Protocol

from aiohttp import web
from dinkster_protocol import MachineIdentity
from dinkster_store.primitives import open_sqlite

from .auth import Principal

MACHINES_KEY: web.AppKey[MachineTrustStore] = web.AppKey("machines")


class InstallAccount(Protocol):
    """The account this engine install is signed in with, at its identity issuer."""

    @property
    def issuer(self) -> str: ...

    async def subject(self) -> str | None:
        """The signed-in subject when its session may manage the account's machines,
        else None; ValueError or OSError when identity cannot answer."""
        ...

    async def revoke_machine(self, enrollment_id: str) -> None:
        """Revoke one of that account's machine enrollments; ValueError or OSError
        when identity cannot be reached or refuses."""
        ...


INSTALL_ACCOUNT_KEY: web.AppKey[InstallAccount] = web.AppKey("install_account")
# Marks for deployment-owned values. No issuer is empty, and an operator-named
# principal (issuer None) is stored under "local", so no account can share it.
_DEPLOYMENT = ("", "deployment")


def _account(principal: Principal) -> tuple[str, str]:
    """Key marks by issuer as well as subject; the same subject elsewhere is another account."""
    return (principal.issuer or "local", principal.authority_id)


class MachineTrustStore:
    """Persist grants by account and authenticated machine identity, never label.

    Identities are supplied by the host's authenticated worker catalog. A
    renamed worker keeps its grant; a replacement with another identity does
    not inherit it. None selects ephemeral storage for embedded servers.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._grants: set[tuple[str, str, str]] = set()

    def trusted(
        self,
        principal: Principal,
        machine_id: str | None,
        approved: MachineIdentity | None = None,
        *,
        owner: str | None = "account",
    ) -> bool:
        return self.trust_source(principal, machine_id, approved, owner=owner) is not None

    def trust_source(
        self,
        principal: Principal,
        machine_id: str | None,
        approved: MachineIdentity | None = None,
        *,
        owner: str | None = "account",
    ) -> str | None:
        """Why a value ``owner`` holds may go to ``machine_id``: local, marked, account or service.

        An account's own value (``owner`` "account", or None when nothing is
        stored) follows ``principal``'s marks and own-account proof. A
        deployment value follows only an administrator's mark or a service
        proof, so no user can send it to a machine by trusting it themselves.
        ``approved`` is a proof the issuer answered active for this check; it
        counts only for the TLS identity it was made over. An explicit mark wins
        so that its control stays visible while an automatic reason also holds.
        """
        if machine_id == "local":
            return "local"
        if machine_id is None:
            return None
        deployment = owner == "deployment"
        if self._marked(_DEPLOYMENT if deployment else _account(principal), machine_id):
            return "marked"
        if approved is None or approved.machine_id != machine_id:
            return None
        if approved.machine_class == "service":
            return "service"
        # The same account means the same subject at the same issuer; an
        # operator-named principal or another issuer's subject never matches.
        if (
            not deployment
            and approved.machine_class == "account"
            and principal.issuer == approved.issuer
            and approved.subject == principal.authority_id
        ):
            return "account"
        return None

    def _marked(self, account: tuple[str, str], machine_id: str) -> bool:
        with self._lock:
            if self._path is None:
                return (*account, machine_id) in self._grants
            if not self._path.exists():
                return False
            connection = self._connect()
            try:
                return (
                    connection.execute(
                        "SELECT 1 FROM account_machine_trust "
                        "WHERE issuer = ? AND account = ? AND machine = ?",
                        (*account, machine_id),
                    ).fetchone()
                    is not None
                )
            finally:
                connection.close()

    def set_trusted(self, principal: Principal, machine_id: str, trusted: bool) -> None:
        """Mark or unmark for ``principal``; an administrator's mark also covers deployment."""
        if principal.kind != "human" or principal.delegation_id is not None:
            raise PermissionError("Only a person can change machine trust")
        if not machine_id or machine_id == "local":
            raise ValueError("Choose an authenticated remote machine")
        keys = [(*_account(principal), machine_id)]
        if principal.is_operator:
            keys.append((*_DEPLOYMENT, machine_id))
        with self._lock:
            if self._path is None:
                for key in keys:
                    if trusted:
                        self._grants.add(key)
                    else:
                        self._grants.discard(key)
                return
            connection = self._connect()
            try:
                with connection:
                    for key in keys:
                        if trusted:
                            connection.execute(
                                "INSERT OR IGNORE INTO account_machine_trust VALUES (?, ?, ?)", key
                            )
                        else:
                            connection.execute(
                                "DELETE FROM account_machine_trust "
                                "WHERE issuer = ? AND account = ? AND machine = ?",
                                key,
                            )
            finally:
                connection.close()

    def _connect(self) -> sqlite3.Connection:
        assert self._path is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = open_sqlite(self._path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS account_machine_trust (issuer TEXT NOT NULL, "
            "account TEXT NOT NULL, machine TEXT NOT NULL, PRIMARY KEY (issuer, account, machine))"
        )
        return connection


def add_machine_routes(app: web.Application, store: MachineTrustStore) -> None:
    from dinkster_store.http_endpoints import install_routes

    from .routes.identity import machine_routes

    app[MACHINES_KEY] = store
    install_routes(app, machine_routes)
