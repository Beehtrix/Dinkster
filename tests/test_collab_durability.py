"""Durability tests for collaborative document sessions."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from dinkster_collab import (
    PatchConflictError,
    ResyncRequiredError,
    SessionService,
    SessionStore,
    StaleBaseError,
    UnknownSessionError,
    WriteRefusedError,
)
from dinkster_collab.sessions import FOLD_AT, RETAINED_TAIL

PATCH = [{"op": "replace", "path": ["value"], "value": 1}]


def append_ops(service: SessionService, session_id: str, count: int) -> None:
    """Append ``count`` ops; the op at revision N sets ``value`` to N."""
    start = service.get(session_id).revision
    for revision in range(start, start + count):
        service.append(
            session_id,
            op_id=f"op-{revision}",
            actor_id="actor",
            base_revision=revision,
            patch=[{"op": "replace", "path": ["value"], "value": revision + 1}],
        )


def test_sessions_survive_restart(tmp_path: Path) -> None:
    path = tmp_path / "sessions.sqlite"
    first_store = SessionStore(path)
    first = SessionService(store=first_store)
    surviving = first.create(
        scope="team",
        document_id="document",
        document_kind="workflow",
        snapshot={"value": 0},
    )
    closed = first.create(scope="team", document_id="closed", snapshot={"value": 0})
    append_ops(first, surviving.session_id, FOLD_AT + 3)
    append_ops(first, closed.session_id, 2)
    expected = first.get(surviving.session_id)
    assert expected.snapshot_revision > 0
    expected_ops = first.ops_after(surviving.session_id, expected.snapshot_revision)
    first.close(closed.session_id)
    first_store.close()

    second_store = SessionStore(path)
    second = SessionService(store=second_store)
    try:
        actual = second.get(surviving.session_id)
        assert (
            actual.session_id,
            actual.scope,
            actual.document_id,
            actual.document_kind,
            actual.snapshot,
            actual.snapshot_revision,
            actual.created_at,
        ) == (
            expected.session_id,
            expected.scope,
            expected.document_id,
            expected.document_kind,
            expected.snapshot,
            expected.snapshot_revision,
            expected.created_at,
        )
        assert actual.revision == expected.revision
        assert second.ops_after(surviving.session_id, expected.snapshot_revision) == expected_ops
        replayed_op, replayed = second.append(
            surviving.session_id,
            op_id=expected_ops[0].op_id,
            actor_id=expected_ops[0].actor_id,
            base_revision=99,
            patch=PATCH,
        )
        assert replayed
        assert replayed_op == expected_ops[0]
        with pytest.raises(UnknownSessionError):
            second.get(closed.session_id)
    finally:
        second_store.close()


class AtMost:
    """Refuses a ``value`` above ``limit`` unless the session held it before."""

    def __init__(self, limit: int) -> None:
        self.limit = limit

    def remembers(self, document_kind: str, path: tuple[str | int, ...], value: object) -> bool:
        return path == ("value",)

    def refusal(
        self,
        document_kind: str,
        before: object,
        after: object,
        held: Callable[[tuple[str | int, ...], object], bool],
    ) -> dict[str, object] | None:
        value = after["value"] if isinstance(after, dict) else None
        if isinstance(value, int) and value > self.limit and not held(("value",), value):
            return {"error": "too-big"}
        return None


def test_held_values_survive_a_fold_and_restart(tmp_path: Path) -> None:
    """A value is accepted back after a restart when the session held it,
    whether in the document it opened with or in an op a fold dropped."""
    path = tmp_path / "sessions.sqlite"

    def write(service: SessionService, session_id: str, value: int) -> None:
        revision = service.get(session_id).revision
        service.append(
            session_id,
            op_id=f"op-{value}-{revision}",
            actor_id="actor",
            base_revision=revision,
            patch=[{"op": "replace", "path": ["value"], "value": value}],
        )

    store = SessionStore(path)
    first = SessionService(store=store, write_check=AtMost(10))
    session_id = first.create(
        scope="local", document_id="d", snapshot={"value": 50}, title="Initial name"
    ).session_id
    write(first, session_id, 8)
    first.rename(session_id, "Renamed session")
    for revision in range(FOLD_AT):
        write(first, session_id, revision % 2)
    assert first.get(session_id).snapshot_revision > 1
    store.close()

    store = SessionStore(path)
    second = SessionService(store=store, write_check=AtMost(5))
    try:
        assert second.get(session_id).title == "Renamed session"
        write(second, session_id, 8)
        write(second, session_id, 50)
        with pytest.raises(WriteRefusedError):
            write(second, session_id, 9)
    finally:
        store.close()


def test_the_server_folds_its_log_into_its_own_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "sessions.sqlite"
    store = SessionStore(path)
    service = SessionService(store=store)
    session_id = service.create(
        scope="local", document_id="document", snapshot={"value": 0}
    ).session_id
    append_ops(service, session_id, FOLD_AT)
    assert service.get(session_id).snapshot_revision == 0

    append_ops(service, session_id, 1)
    folded = FOLD_AT + 1 - RETAINED_TAIL
    session = service.get(session_id)
    assert (session.snapshot_revision, session.snapshot) == (folded, {"value": folded})
    with sqlite3.connect(path) as conn:
        revisions = [
            row[0]
            for row in conn.execute(
                "SELECT revision FROM ops WHERE session_id = ? ORDER BY revision", (session_id,)
            )
        ]
        stored = conn.execute(
            "SELECT snapshot, snapshot_revision FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    assert revisions == list(range(folded + 1, FOLD_AT + 2))
    assert stored == (json.dumps({"value": folded}), folded)
    retained = service.ops_after(session_id, folded)
    store.close()

    reloaded_store = SessionStore(path)
    reloaded = SessionService(store=reloaded_store)
    try:
        assert reloaded.ops_after(session_id, folded) == retained
        with pytest.raises(ResyncRequiredError):
            reloaded.ops_after(session_id, folded - 1)
        # A folded op's id is forgotten; its retry is stale rather than replayed.
        with pytest.raises(StaleBaseError):
            reloaded.append(
                session_id, op_id="op-0", actor_id="actor", base_revision=0, patch=PATCH
            )
        append_ops(reloaded, session_id, 1)
        assert reloaded.get(session_id).revision == FOLD_AT + 2
    finally:
        reloaded_store.close()


def test_refused_appends_do_not_reach_store(tmp_path: Path) -> None:
    path = tmp_path / "sessions.sqlite"
    store = SessionStore(path)
    service = SessionService(store=store)
    session = service.create(scope="local", document_id="document", snapshot={"value": 0})
    append_ops(service, session.session_id, 1)
    with sqlite3.connect(path) as conn:
        before = conn.execute("SELECT count(*) FROM ops").fetchone()[0]

    with pytest.raises(StaleBaseError):
        service.append(
            session.session_id,
            op_id="refused",
            actor_id="actor",
            base_revision=0,
            patch=PATCH,
        )
    with pytest.raises(PatchConflictError):
        service.append(
            session.session_id,
            op_id="does-not-apply",
            actor_id="actor",
            base_revision=1,
            patch=[{"op": "add", "path": ["value"], "value": 2}],
        )

    with sqlite3.connect(path) as conn:
        after = conn.execute("SELECT count(*) FROM ops").fetchone()[0]
    assert after == before
    store.close()


def test_acl_survives_restart_and_is_deleted_on_close(tmp_path: Path) -> None:
    path = tmp_path / "sessions.sqlite"
    first_store = SessionStore(path)
    first = SessionService(store=first_store)
    session = first.create(
        scope="team", document_id="document", snapshot=None, principal_id="alice"
    )
    first.replace_acl(
        session.session_id,
        principal_id="alice",
        default_role="viewer",
        entries={"alice": "owner", "bob": "editor", "eve": "banned"},
    )
    first_store.close()

    second_store = SessionStore(path)
    second = SessionService(store=second_store)
    actual = second.get(session.session_id)
    assert actual.default_role == "viewer"
    assert actual.acl == {"alice": "owner", "bob": "editor", "eve": "banned"}
    second.close(session.session_id, principal_id="alice")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM session_acl").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM session_policy").fetchone()[0] == 0
    second_store.close()
