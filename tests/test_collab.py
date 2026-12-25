"""dinkster-collab: server-ordered document sessions (platform plan v1).

The service tests pin the ordering/idempotency/retention model; the
HTTP tests pin the wire contract - envelope shape, stale-base rebase
loop, resync, protocol version refusal - and run against a BARE aiohttp
app (no engine, no dinkster-server) because package independence is part
of the design: the surface must be extractable to its own process.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import pytest
from aiohttp import WSMsgType, WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_collab import (
    PROTOCOL_VERSION,
    SessionOp,
    SessionService,
    SessionStore,
    UnknownSessionError,
    add_session_routes,
)
from dinkster_collab.sessions import FOLD_AT, RETAINED_TAIL

from tests.async_scenarios import run_scenario

# A root replace applies to any document a test opens with.
REPLACE = [{"op": "replace", "path": [], "value": {"meta": {"title": "new"}}}]


# -- patch shape validation ----------------------------------------------------


# -- service model -------------------------------------------------------------


# -- HTTP/WS surface -----------------------------------------------------------


async def make_client(service: SessionService | None = None, **route_options: Any) -> TestClient:
    app = web.Application()  # bare host: no engine, no dinkster-server
    add_session_routes(app, service if service is not None else SessionService(), **route_options)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


class StubPrincipal:
    def __init__(self, principal_id: str, owner_id: str | None = None) -> None:
        self.principal_id = principal_id
        self.authority_id = owner_id or principal_id
        if owner_id is not None:
            self.kind = "agent"

    def allows_in(self, scope: str, capability: str) -> bool:
        return True

    def scopes_for(self, capability: str) -> frozenset[str]:
        return frozenset({"team"})


async def make_authenticated_client(
    service: SessionService | None = None, **route_options: Any
) -> TestClient:
    app = web.Application()
    add_session_routes(
        app,
        service if service is not None else SessionService(),
        principal_for=lambda request: StubPrincipal(
            request.headers["X-Principal"], request.headers.get("X-Owner")
        ),
        resolve_scope=lambda _principal, _capability, explicit: str(explicit or "team"),
        **route_options,
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def op_body(op_id: str, base: int, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "protocolVersion": PROTOCOL_VERSION,
        "opId": op_id,
        "actorId": "u1",
        "baseRevision": base,
        "patch": REPLACE,
    }
    body.update(overrides)
    return body


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_session_lifecycle_over_http() -> None:
    async def scenario() -> None:
        client = await make_client()
        try:
            resp = await client.post(
                "/api/sessions",
                json={"scope": "local", "documentId": "d1", "snapshot": {"v": 0}},
            )
            assert resp.status == 201
            created = await resp.json()
            assert created["protocolVersion"] == PROTOCOL_VERSION
            assert created["documentKind"] == "workflow"
            assert created["revision"] == 0 and created["snapshotRevision"] == 0
            sid = created["sessionId"]

            # Append: the full pinned envelope comes back, server-stamped.
            resp = await client.post(f"/api/sessions/{sid}/ops", json=op_body("a", 0))
            assert resp.status == 200
            envelope = await resp.json()
            assert envelope["sessionId"] == sid
            assert envelope["opId"] == "a" and envelope["actorId"] == "u1"
            assert envelope["baseRevision"] == 0 and envelope["revision"] == 1
            assert envelope["patch"] == REPLACE
            assert envelope["timestamp"] > 0 and "replayed" not in envelope

            # Idempotent replay is flagged, not re-ordered.
            resp = await client.post(f"/api/sessions/{sid}/ops", json=op_body("a", 5))
            assert (await resp.json())["replayed"] is True

            # Lost race: 409 stale-base names the head; rebase succeeds.
            resp = await client.post(f"/api/sessions/{sid}/ops", json=op_body("b", 0))
            assert resp.status == 409
            refusal = await resp.json()
            assert refusal == {"error": "stale-base", "message": ANY, "revision": 1}
            resp = await client.post(f"/api/sessions/{sid}/ops", json=op_body("b", 1))
            assert (await resp.json())["revision"] == 2

            # Catch-up reads replay in order.
            page = await (await client.get(f"/api/sessions/{sid}/ops?after=0")).json()
            assert [op["opId"] for op in page["ops"]] == ["a", "b"]
            assert page["revision"] == 2

            # A patch that does not apply to the session's document is refused.
            resp = await client.post(
                f"/api/sessions/{sid}/ops",
                json=op_body("c", 2, patch=[{"op": "remove", "path": ["missing"]}]),
            )
            assert resp.status == 409
            assert await resp.json() == {"error": "patch-conflict", "message": ANY}

            # Close: descriptor 404s afterwards.
            assert (await client.delete(f"/api/sessions/{sid}")).status == 200
            assert (await client.get(f"/api/sessions/{sid}")).status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_a_cursor_behind_the_fold_is_told_to_resync_from_the_server_snapshot() -> None:
    async def scenario() -> None:
        service = SessionService()
        sid = service.create(scope="local", document_id="d", snapshot={"n": 0}).session_id
        for revision in range(FOLD_AT + 1):
            service.append(
                sid,
                op_id=f"o{revision}",
                actor_id="u1",
                base_revision=revision,
                patch=[{"op": "replace", "path": ["n"], "value": revision + 1}],
            )
        folded = FOLD_AT + 1 - RETAINED_TAIL
        client = await make_client(service)
        try:
            resp = await client.get(f"/api/sessions/{sid}/ops?after={folded - 1}")
            assert resp.status == 410
            assert await resp.json() == {
                "error": "resync-required",
                "message": ANY,
                "snapshotRevision": folded,
            }
            snap = await (await client.get(f"/api/sessions/{sid}/snapshot")).json()
            assert snap == {"revision": folded, "document": {"n": folded}}
            page = await (await client.get(f"/api/sessions/{sid}/ops?after={folded}")).json()
            assert len(page["ops"]) == RETAINED_TAIL
        finally:
            await client.close()

    run_scenario(scenario())


def test_session_titles_reach_peers_and_reconnect_without_changing_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        store = SessionStore(tmp_path / "sessions.sqlite")
        service = SessionService(store=store)
        client = await make_authenticated_client(service)
        owner = {"X-Principal": "alice"}
        editor = {"X-Principal": "bob"}
        viewer = {"X-Principal": "carol"}
        document = {"lineage": "workflow-one"}
        try:
            response = await client.post(
                "/api/sessions",
                headers=owner,
                json={
                    "scope": "team",
                    "documentId": "workflow-one",
                    "documentKind": "workflow",
                    "snapshot": document,
                    "title": "Film A",
                },
            )
            assert response.status == 201
            original = await response.json()
            sid = original["sessionId"]
            assert original["title"] == "Film A"
            service.replace_acl(
                sid,
                principal_id="alice",
                default_role="viewer",
                entries={"alice": "owner", "bob": "editor"},
            )
            sockets = [
                await client.ws_connect(f"/api/sessions/{sid}/events", headers=headers)
                for headers in (owner, editor)
            ]
            for socket in sockets:
                assert (await socket.receive_json())["title"] == "Film A"
            before = service.get(sid)
            refusal = await client.put(
                f"/api/sessions/{sid}/title", headers=viewer, json={"title": "Not permitted"}
            )
            assert refusal.status == 403
            for invalid in (None, 23, "", " \n", "x" * 201):
                refusal = await client.put(
                    f"/api/sessions/{sid}/title", headers=editor, json={"title": invalid}
                )
                assert refusal.status == 400
            assert service.get(sid) == before

            title = "Edited by Bob " + "b" * 186
            response = await client.put(
                f"/api/sessions/{sid}/title", headers=editor, json={"title": title}
            )
            assert response.status == 200
            assert await response.json() == {**original, "title": title}
            for socket in sockets:
                assert await socket.receive_json() == {"type": "session_title", "title": title}
                await socket.close()
            listed = await (await client.get("/api/sessions?scope=team", headers=viewer)).json()
            assert listed["sessions"] == [{**original, "title": title, "canEdit": False}]
            original_prepare = web.WebSocketResponse.prepare

            async def rename_during_handshake(
                ws: web.WebSocketResponse, request: web.Request
            ) -> Any:
                result = await original_prepare(ws, request)
                if not ws.prepared:
                    return result
                response = await client.put(
                    f"/api/sessions/{sid}/title", headers=editor, json={"title": "During handshake"}
                )
                assert response.status == 200
                return result

            with monkeypatch.context() as patch:
                patch.setattr(web.WebSocketResponse, "prepare", rename_during_handshake)
                reconnected = await client.ws_connect(f"/api/sessions/{sid}/events", headers=viewer)
                assert (await reconnected.receive_json())["title"] == "During handshake"
            title = "During handshake"
            await reconnected.close()
            assert await (
                await client.get(f"/api/sessions/{sid}/snapshot", headers=viewer)
            ).json() == {
                "revision": 0,
                "document": document,
            }
            assert service.ops_after(sid, 0) == []
        finally:
            await client.close()
            store.close()

        reopened = SessionStore(tmp_path / "sessions.sqlite")
        try:
            restored = SessionService(store=reopened).get(sid)
            assert restored.title == title
            assert restored.revision == 0 and restored.snapshot == document
        finally:
            reopened.close()

    run_scenario(scenario())


def test_session_edit_permission_tracks_role_and_scope_without_exposing_acl() -> None:
    class Principal(StubPrincipal):
        def allows_in(self, scope: str, capability: str) -> bool:
            return not (self.principal_id == "read-only" and capability == "sessions:write")

    async def scenario() -> None:
        client = await make_client(
            principal_for=lambda request: Principal(request.headers["X-Principal"]),
            resolve_scope=lambda _principal, _capability, explicit: str(explicit or "team"),
        )
        owner = {"X-Principal": "alice"}
        editor = {"X-Principal": "bob"}
        reader = {"X-Principal": "read-only"}
        try:
            response = await client.post(
                "/api/sessions",
                headers=owner,
                json={
                    "scope": "team",
                    "documentId": "workflow-one",
                    "documentKind": "workflow",
                    "snapshot": {"lineage": "workflow-one"},
                },
            )
            original = await response.json()
            assert response.status == 201 and original["canEdit"] is True
            sid = original["sessionId"]
            sockets = [
                await client.ws_connect(f"/api/sessions/{sid}/events", headers=headers)
                for headers in (editor, reader)
            ]
            for socket, allowed in zip(sockets, (True, False), strict=True):
                assert (await socket.receive_json())["canEdit"] is allowed
            for role, allowed in (("viewer", False), ("editor", True)):
                response = await client.put(
                    f"/api/sessions/{sid}/acl",
                    headers=owner,
                    json={
                        "defaultRole": "viewer",
                        "entries": {"alice": "owner", "bob": role, "read-only": "editor"},
                    },
                )
                assert response.status == 200
                for socket, permitted in zip(sockets, (allowed, False), strict=True):
                    assert await socket.receive_json() == {
                        "type": "session_permissions",
                        "canEdit": permitted,
                    }
                for headers, permitted in ((editor, allowed), (reader, False)):
                    descriptor = await (
                        await client.get(f"/api/sessions/{sid}", headers=headers)
                    ).json()
                    assert descriptor == {**original, "canEdit": permitted}
                    listed = await (
                        await client.get("/api/sessions?scope=team", headers=headers)
                    ).json()
                    assert listed["sessions"] == [descriptor]
                renamed = await client.put(
                    f"/api/sessions/{sid}/title", headers=editor, json={"title": "Bob's Workflow"}
                )
                assert renamed.status == (200 if allowed else 403)
                if allowed:
                    assert (await renamed.json())["canEdit"] is True
                    for socket in sockets:
                        assert await socket.receive_json() == {
                            "type": "session_title",
                            "title": "Bob's Workflow",
                        }
                refused = await client.put(
                    f"/api/sessions/{sid}/title", headers=reader, json={"title": "Forbidden"}
                )
                assert refused.status == 404
            for socket in sockets:
                await socket.close()
        finally:
            await client.close()

    run_scenario(scenario())


def test_numeric_correction_provenance_reaches_peers_and_survives_restart(tmp_path: Path) -> None:
    async def scenario() -> None:
        path = tmp_path / "sessions.sqlite"
        store = SessionStore(path)
        client = await make_authenticated_client(SessionService(store=store))
        writer = {"X-Principal": "writer"}
        viewer = {"X-Principal": "viewer"}
        owner = {"graphId": "g", "nodeId": "n", "valueKey": "strength"}
        correction = [
            {"owner": owner, "causes": [{**owner, "instancePath": ["instance"], "stamp": "sdxl"}]}
        ]
        patch = [
            {
                "op": "replace",
                "path": ["graphs", "g", "nodes", "n", "values", "strength"],
                "value": 2,
            }
        ]
        body = op_body("automatic", 0, patch=patch, numericCorrections=correction)
        try:
            created = await (
                await client.post(
                    "/api/sessions",
                    headers=writer,
                    json={
                        "scope": "team",
                        "documentId": "d",
                        "snapshot": {
                            "graphs": {"g": {"nodes": {"n": {"values": {"strength": 4.25}}}}}
                        },
                    },
                )
            ).json()
            sid = created["sessionId"]
            url = f"/api/sessions/{sid}/ops"
            await client.put(
                f"/api/sessions/{sid}/acl",
                headers=writer,
                json={"defaultRole": "viewer", "entries": {"writer": "owner"}},
            )
            ws = await client.ws_connect(f"/api/sessions/{sid}/events", headers=viewer)
            await ws.receive_json()
            try:
                denied = await client.post(url, headers=viewer, json=body)
                assert denied.status == 403
                for invalid in (
                    None,
                    [{"owner": owner, "causes": []}],
                    [
                        {
                            "owner": owner,
                            "causes": [{**owner, "instancePath": "instance", "stamp": "sdxl"}],
                        }
                    ],
                    [correction[0], correction[0]],
                    [{**correction[0], "oldValue": 4.25}],
                    [{**correction[0], "owner": {**owner, "nodeId": "missing"}}],
                ):
                    refused = await client.post(
                        url, headers=writer, json={**body, "numericCorrections": invalid}
                    )
                    assert refused.status == 400
                    assert (await refused.json())["error"] == "numeric-corrections-invalid"
                unchanged = await client.post(
                    url, headers=writer, json={**body, "patch": [{**patch[0], "value": 4.25}]}
                )
                assert unchanged.status == 400
                response = await client.post(url, headers=writer, json=body)
                assert response.status == 200
                envelope = await response.json()
                assert envelope["revision"] == 1
                assert envelope["numericCorrections"] == correction
                assert await ws.receive_json() == {"type": "op", **envelope}
                competing = await client.post(
                    url, headers=writer, json={**body, "opId": "competing", "actorId": "u2"}
                )
                assert competing.status == 409
                assert (await competing.json())["error"] == "stale-base"
                page = await (await client.get(url + "?after=0", headers=viewer)).json()
                assert page["ops"] == [envelope]
            finally:
                await ws.close()
        finally:
            await client.close()
            store.close()

        # Reopen the actual database, not the previous service's in-memory state.
        store = SessionStore(path)
        client = await make_authenticated_client(SessionService(store=store))
        try:
            page = await (await client.get(url + "?after=0", headers=viewer)).json()
            assert page["ops"] == [envelope]
            replay = await client.post(url, headers=writer, json=body)
            assert await replay.json() == {**envelope, "replayed": True}
            changed = deepcopy(correction)
            changed[0]["causes"][0]["stamp"] = "other"
            for annotations in (changed, []):
                refused = await client.post(
                    url, headers=writer, json={**body, "numericCorrections": annotations}
                )
                assert refused.status == 409
                assert (await refused.json())["error"] == "op-content-mismatch"
            ordinary = await client.post(
                url, headers=writer, json=op_body("personal", 1, patch=[{**patch[0], "value": 1.5}])
            )
            assert ordinary.status == 200
            assert "numericCorrections" not in await ordinary.json()
            page = await (await client.get(url + "?after=0", headers=viewer)).json()
            assert len(page["ops"]) == 2
            assert page["ops"][0] == envelope
            assert "numericCorrections" not in page["ops"][1]
        finally:
            await client.close()
            store.close()

    run_scenario(scenario())


def test_the_write_check_judges_the_opening_document_and_each_op_alike() -> None:
    class NeedsLineage:
        def remembers(self, document_kind: str, path: Any, value: object) -> bool:
            return False

        def refusal(
            self, document_kind: str, before: Any, after: Any, held: Any
        ) -> dict[str, object] | None:
            if not isinstance(after, dict) or "lineage" not in after:
                return {"error": "lineage-required", "message": "a workflow needs a lineage"}
            return None

    async def scenario() -> None:
        client = await make_client(SessionService(write_check=NeedsLineage()))
        try:
            invalid_kind = await client.post(
                "/api/sessions",
                json={"scope": "local", "documentId": "w", "documentKind": "other", "snapshot": {}},
            )
            assert invalid_kind.status == 400
            refused = await client.post(
                "/api/sessions", json={"scope": "local", "documentId": "w", "snapshot": {}}
            )
            assert refused.status == 422
            assert await refused.json() == {
                "error": "lineage-required",
                "message": "a workflow needs a lineage",
            }
            created = await client.post(
                "/api/sessions",
                json={"scope": "local", "documentId": "w", "snapshot": {"lineage": "w"}},
            )
            assert created.status == 201
            session_id = (await created.json())["sessionId"]
            dropped = op_body("drop", 0, patch=[{"op": "remove", "path": ["lineage"]}])
            refused = await client.post(f"/api/sessions/{session_id}/ops", json=dropped)
            assert refused.status == 422
            assert (await refused.json())["error"] == "lineage-required"
            snapshot = await client.get(f"/api/sessions/{session_id}/snapshot")
            assert await snapshot.json() == {"revision": 0, "document": {"lineage": "w"}}
        finally:
            await client.close()

    run_scenario(scenario())


def test_protocol_version_and_validation_refusals() -> None:
    async def scenario() -> None:
        client = await make_client()
        try:
            resp = await client.post(
                "/api/sessions",
                json={"scope": "local", "documentId": "d", "snapshot": None},
            )
            sid = (await resp.json())["sessionId"]
            # Unsupported protocolVersion is a loud 406 refusal.
            resp = await client.post(
                f"/api/sessions/{sid}/ops", json=op_body("a", 0, protocolVersion=2)
            )
            assert resp.status == 406
            assert (await resp.json()) == {
                "error": "protocol-version-unsupported",
                "message": ANY,
                "requested": 2,
                "supported": [PROTOCOL_VERSION],
            }
            # Malformed envelopes are 400.
            for broken in (
                op_body("a", 0, opId=""),
                op_body("a", 0, actorId=""),
                # actorId is a joint frontend pin: [A-Za-z0-9_-]+ and never
                # __proto__ - actor ids are embedded in document node ids
                # and cursor-map keys, where "." is reserved for graph
                # addressing and "__proto__" is a JS prototype-pollution
                # hazard as an object key.
                op_body("a", 0, actorId="a.b"),
                op_body("a", 0, actorId="a b"),
                op_body("a", 0, actorId="u1\n"),
                op_body("a", 0, actorId="\u00fc1"),
                op_body("a", 0, actorId="__proto__"),
                op_body("a", 0, baseRevision="x"),
                op_body("a", 0, baseRevision=True),
                op_body("a", 0, patch=[{"op": "explode", "path": "/x"}]),
            ):
                resp = await client.post(f"/api/sessions/{sid}/ops", json=broken)
                assert resp.status == 400
            # The full pinned alphabet is accepted (UUIDs fit).
            ok = op_body("charset-ok", 0, actorId="AZaz09_-")
            resp = await client.post(f"/api/sessions/{sid}/ops", json=ok)
            assert resp.status == 200
            # Omitted scope lists the union of readable scopes (local here).
            assert (await client.get("/api/sessions")).status == 200
            listed = await (await client.get("/api/sessions?scope=local")).json()
            assert [s["sessionId"] for s in listed["sessions"]] == [sid]
        finally:
            await client.close()

    run_scenario(scenario())


def test_http_ops_refuse_actor_reuse_by_another_principal() -> None:
    async def scenario() -> None:
        service = SessionService()
        client = await make_authenticated_client(service)
        alice = {"X-Principal": "alice"}
        bob = {"X-Principal": "bob"}
        try:
            created = await client.post(
                "/api/sessions",
                json={"scope": "team", "documentId": "d", "snapshot": None},
                headers=alice,
            )
            sid = (await created.json())["sessionId"]
            accepted = await client.post(
                f"/api/sessions/{sid}/ops", json=op_body("first", 0), headers=alice
            )
            assert accepted.status == 200
            refused = await client.post(
                f"/api/sessions/{sid}/ops", json=op_body("spoofed", 1), headers=bob
            )
            assert refused.status == 409
            assert await refused.json() == {"error": "actor-principal-mismatch", "message": ANY}
            assert service.get(sid).revision == 1
            continued = await client.post(
                f"/api/sessions/{sid}/ops", json=op_body("continued", 1), headers=alice
            )
            assert continued.status == 200
            other = await client.post(
                f"/api/sessions/{sid}/ops",
                json=op_body("other", 2, actorId="bob-actor"),
                headers=bob,
            )
            assert other.status == 200
        finally:
            await client.close()

    run_scenario(scenario())


def test_acl_routes_enforce_roles_and_guard_the_last_owner() -> None:
    async def scenario() -> None:
        service = SessionService()
        client = await make_authenticated_client(service)
        alice = {"X-Principal": "alice"}
        bob = {"X-Principal": "bob"}
        banned = {"X-Principal": "banned"}
        try:
            created = await client.post(
                "/api/sessions",
                json={"scope": "team", "documentId": "d", "snapshot": None},
                headers=alice,
            )
            sid = (await created.json())["sessionId"]
            initial = await (await client.get(f"/api/sessions/{sid}/acl", headers=alice)).json()
            assert initial == {"defaultRole": "editor", "entries": {"alice": "owner"}}

            policy = {
                "defaultRole": "viewer",
                "entries": {"alice": "owner", "bob": "viewer", "banned": "banned"},
            }
            response = await client.put(f"/api/sessions/{sid}/acl", json=policy, headers=alice)
            assert response.status == 200
            assert await response.json() == policy
            assert (
                await (await client.get(f"/api/sessions/{sid}/acl", headers=alice)).json() == policy
            )

            refusals = (
                await client.post(f"/api/sessions/{sid}/ops", json=op_body("no", 0), headers=bob),
                await client.delete(f"/api/sessions/{sid}", headers=bob),
                await client.get(f"/api/sessions/{sid}/acl", headers=bob),
                await client.put(f"/api/sessions/{sid}/acl", json=policy, headers=bob),
            )
            for refusal in refusals:
                assert refusal.status == 403
                assert await refusal.json() == {"error": "session-role", "message": ANY}
            assert (await client.get(f"/api/sessions/{sid}/snapshot", headers=bob)).status == 200

            for path in (
                f"/api/sessions/{sid}",
                f"/api/sessions/{sid}/ops?after=0",
                f"/api/sessions/{sid}/snapshot",
            ):
                refusal = await client.get(path, headers=banned)
                assert refusal.status == 403
                assert await refusal.json() == {"error": "session-role", "message": ANY}
            with pytest.raises(WSServerHandshakeError) as exc:
                await client.ws_connect(f"/api/sessions/{sid}/events", headers=banned)
            assert exc.value.status == 403

            no_owner = await client.put(
                f"/api/sessions/{sid}/acl",
                json={"defaultRole": "editor", "entries": {"alice": "editor"}},
                headers=alice,
            )
            assert no_owner.status == 409
            assert (await no_owner.json())["error"] == "acl-invalid"
            assert service.get(sid).acl == policy["entries"]
        finally:
            await client.close()

    run_scenario(scenario())


def test_acl_demotion_closes_live_event_socket() -> None:
    async def scenario() -> None:
        client = await make_authenticated_client()
        alice = {"X-Principal": "alice"}
        bob = {"X-Principal": "bob"}
        try:
            created = await client.post(
                "/api/sessions",
                json={"scope": "team", "documentId": "d", "snapshot": None},
                headers=alice,
            )
            sid = (await created.json())["sessionId"]
            bob_ws = await client.ws_connect(f"/api/sessions/{sid}/events", headers=bob)
            assert json.loads((await bob_ws.receive()).data)["type"] == "session"
            response = await client.put(
                f"/api/sessions/{sid}/acl",
                json={
                    "defaultRole": "editor",
                    "entries": {"alice": "owner", "bob": "banned"},
                },
                headers=alice,
            )
            assert response.status == 200
            assert (await bob_ws.receive()).type in (
                WSMsgType.CLOSE,
                WSMsgType.CLOSING,
                WSMsgType.CLOSED,
            )
        finally:
            await client.close()

    run_scenario(scenario())


def test_op_rate_limit_refills_and_rotating_actors_share_principal_budget(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock()
        path = tmp_path / "sessions.sqlite"
        store = SessionStore(path)
        service = SessionService(store=store)
        client = await make_authenticated_client(
            service, op_rate=1.0, op_burst=2, monotonic_clock=clock
        )
        alice = {"X-Principal": "alice"}
        bob = {"X-Principal": "bob"}
        try:
            created = await client.post(
                "/api/sessions",
                json={"scope": "team", "documentId": "d", "snapshot": None},
                headers=alice,
            )
            sid = (await created.json())["sessionId"]
            await client.put(
                f"/api/sessions/{sid}/acl",
                json={
                    "defaultRole": "editor",
                    "entries": {"alice": "owner", "bob": "viewer"},
                },
                headers=alice,
            )
            refused = await client.post(
                f"/api/sessions/{sid}/ops",
                json=op_body("role-refused", 0, actorId="actor-c"),
                headers=bob,
            )
            assert refused.status == 403
            await client.put(
                f"/api/sessions/{sid}/acl",
                json={
                    "defaultRole": "editor",
                    "entries": {"alice": "owner", "bob": "editor"},
                },
                headers=alice,
            )
            for revision in range(2):
                response = await client.post(
                    f"/api/sessions/{sid}/ops",
                    json=op_body(f"c-{revision}", revision, actorId="actor-c"),
                    headers=bob,
                )
                assert response.status == 200
            for revision in range(2, 4):
                response = await client.post(
                    f"/api/sessions/{sid}/ops",
                    json=op_body(f"a-{revision}", revision, actorId="actor-a"),
                    headers=alice,
                )
                assert response.status == 200
            limited = await client.post(
                f"/api/sessions/{sid}/ops",
                json=op_body("limited", 4, actorId="actor-a"),
                headers=alice,
            )
            assert limited.status == 429
            assert await limited.json() == {
                "error": "rate-limited",
                "message": ANY,
                "retryAfterMs": 1000,
            }
            assert service.get(sid).revision == 4
            with sqlite3.connect(path) as conn:
                assert conn.execute("SELECT count(*) FROM ops").fetchone()[0] == 4

            independent = await client.post(
                f"/api/sessions/{sid}/ops",
                json=op_body("actor-b", 4, actorId="actor-b"),
                headers=alice,
            )
            assert independent.status == 429
            assert service.get(sid).revision == 4
            clock.advance(1.0)
            refilled = await client.post(
                f"/api/sessions/{sid}/ops",
                json=op_body("refilled", 4, actorId="actor-a"),
                headers=alice,
            )
            assert refilled.status == 200
        finally:
            await client.close()
            store.close()

    run_scenario(scenario())


def test_agents_spend_their_owners_op_budget() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        service = SessionService()
        client = await make_authenticated_client(
            service, op_rate=1.0, op_burst=2, monotonic_clock=clock
        )
        alice = {"X-Principal": "alice"}
        try:
            created = await client.post(
                "/api/sessions",
                json={"scope": "team", "documentId": "d", "snapshot": None},
                headers=alice,
            )
            sid = (await created.json())["sessionId"]
            for revision, agent in enumerate(("agent:one", "agent:two")):
                response = await client.post(
                    f"/api/sessions/{sid}/ops",
                    json=op_body(f"op-{revision}", revision, actorId=agent.replace(":", "-")),
                    headers={"X-Principal": agent, "X-Owner": "alice"},
                )
                assert response.status == 200
            # Each agent had budget left, but together they spent alice's.
            limited = await client.post(
                f"/api/sessions/{sid}/ops", json=op_body("mine", 2, actorId="pen"), headers=alice
            )
            assert limited.status == 429
        finally:
            await client.close()

    run_scenario(scenario())


def test_ws_presence_binds_actors_and_drops_spoofed_frames() -> None:
    async def scenario() -> None:
        client = await make_authenticated_client()
        alice = {"X-Principal": "alice"}
        bob = {"X-Principal": "bob"}
        try:
            created = await client.post(
                "/api/sessions",
                json={"scope": "team", "documentId": "d", "snapshot": None},
                headers=alice,
            )
            sid = (await created.json())["sessionId"]
            alice_ws = await client.ws_connect(f"/api/sessions/{sid}/events", headers=alice)
            bob_ws = await client.ws_connect(f"/api/sessions/{sid}/events", headers=bob)
            await alice_ws.receive()
            await bob_ws.receive()

            await alice_ws.send_json({"type": "presence", "actorId": "alice-actor"})
            assert json.loads((await bob_ws.receive()).data)["actorId"] == "alice-actor"
            await bob_ws.send_json(
                {"type": "presence", "actorId": "alice-actor", "payload": {"spoofed": True}}
            )
            await bob_ws.send_json(
                {"type": "presence", "actorId": "bob-actor", "payload": {"valid": True}}
            )
            assert json.loads((await alice_ws.receive()).data) == {
                "type": "presence",
                "actorId": "bob-actor",
                "payload": {"valid": True},
            }
            await alice_ws.close()
            await bob_ws.close()
        finally:
            await client.close()

    run_scenario(scenario())


def test_guest_names_stay_consistent_across_memberships_and_departures() -> None:
    async def scenario() -> None:
        class NamedPrincipal(StubPrincipal):
            display_name = "Avery"

        class AgentPrincipal(StubPrincipal):
            kind = "agent"
            display_name = "Helper"

        app = web.Application()
        principals = {"named": NamedPrincipal("named"), "agent": AgentPrincipal("agent")}
        add_session_routes(
            app,
            SessionService(),
            principal_for=lambda request: principals.get(
                request.headers["X-Principal"], StubPrincipal(request.headers["X-Principal"])
            ),
            resolve_scope=lambda _principal, _capability, explicit: str(explicit or "team"),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        sockets = []

        async def connect(person: str, session_id: str):
            ws = await client.ws_connect(
                f"/api/sessions/{session_id}/events", headers={"X-Principal": person}
            )
            sockets.append(ws)
            await ws.receive_json()
            await ws.send_json(
                {
                    "type": "presence",
                    "actorId": person,
                    "payload": {
                        "v": 1,
                        "graph": "root",
                        "selection": [],
                        "identity": {"displayName": "forged", "guestNumber": 99},
                    },
                }
            )
            return ws

        async def people(ws, numbers: dict[str, int], count: int, named: bool = False):
            async with asyncio.timeout(5):
                while True:
                    frame = await ws.receive_json()
                    roster = frame.get("payload", {}).get("people")
                    if not isinstance(roster, dict):
                        continue
                    actual = {
                        key: identity["guestNumber"]
                        for key, identity in roster.items()
                        if "guestNumber" in identity
                    }
                    if actual != numbers:
                        continue
                    if any(roster[key].get("guestCount") != count for key in numbers):
                        continue
                    if named and not {"named", "agent"}.issubset(roster):
                        continue
                    assert all("displayName" not in roster[key] for key in numbers)
                    if named:
                        assert roster["named"]["displayName"] == "Avery"
                        assert roster["agent"]["displayName"] == "Helper"
                        assert "guestNumber" not in roster["agent"]
                    return roster

        try:
            sessions = []
            for document in ("first", "second"):
                created = await client.post(
                    "/api/sessions",
                    json={"scope": "team", "documentId": document, "snapshot": None},
                    headers={"X-Principal": "g1"},
                )
                sessions.append((await created.json())["sessionId"])
            first = await connect("g1", sessions[0])
            await people(first, {"g1": 1}, 1)
            second = await connect("g2", sessions[0])
            await people(first, {"g1": 1, "g2": 2}, 2)
            third = await connect("g3", sessions[0])
            await people(first, {"g1": 1, "g2": 2, "g3": 3}, 3)
            other_view = await connect("g1", sessions[1])
            await people(other_view, {"g1": 1}, 3)
            named = await connect("named", sessions[0])
            await connect("agent", sessions[0])
            await people(named, {"g1": 1, "g2": 2, "g3": 3}, 3, named=True)
            await second.close()
            await people(first, {"g1": 1, "g3": 3}, 2, named=True)
            fourth = await connect("g4", sessions[0])
            await people(fourth, {"g1": 1, "g3": 3, "g4": 4}, 3, named=True)
            await first.close()
            await people(other_view, {"g1": 1}, 3)
            await other_view.close()
            await people(fourth, {"g3": 3, "g4": 4}, 2, named=True)
            await third.close()
            await people(fourth, {"g4": 4}, 1, named=True)
            await fourth.close()
            await people(named, {}, 0, named=True)
            restarted = await connect("g5", sessions[0])
            await people(restarted, {"g5": 1}, 1, named=True)
        finally:
            for ws in sockets:
                await ws.close()
            await client.close()

    run_scenario(scenario())


def test_ws_delivers_ops_and_relays_presence() -> None:
    async def scenario() -> None:
        client = await make_client()
        try:
            resp = await client.post(
                "/api/sessions",
                json={"scope": "local", "documentId": "d", "snapshot": None},
            )
            sid = (await resp.json())["sessionId"]
            ws1 = await client.ws_connect(f"/api/sessions/{sid}/events")
            ws2 = await client.ws_connect(f"/api/sessions/{sid}/events")
            # Connect handshake: the session descriptor.
            for ws in (ws1, ws2):
                hello = json.loads((await ws.receive()).data)
                assert hello["type"] == "session" and hello["sessionId"] == sid

            # An HTTP-appended op fans out to every subscriber.
            await client.post(f"/api/sessions/{sid}/ops", json=op_body("a", 0))
            for ws in (ws1, ws2):
                frame = json.loads((await ws.receive()).data)
                assert frame["type"] == "op" and frame["opId"] == "a"
                assert frame["revision"] == 1 and frame["patch"] == REPLACE

            # Presence relays to OTHER subscribers only, never echoed.
            # A pin-violating actorId drops like any malformed frame
            # (joint pin: [A-Za-z0-9_-]+ and never __proto__): ws2 sees
            # only the valid frame sent after them, proving the drops.
            await ws1.send_str(
                json.dumps({"type": "presence", "actorId": "u.1", "payload": {"x": 2}})
            )
            await ws1.send_str(
                json.dumps({"type": "presence", "actorId": "__proto__", "payload": {"x": 2}})
            )
            await ws1.send_str(
                json.dumps({"type": "presence", "actorId": "u1", "payload": {"x": 3}})
            )
            frame = json.loads((await ws2.receive()).data)
            assert frame == {"type": "presence", "actorId": "u1", "payload": {"x": 3}}

            # Closing the session notifies and closes subscribers.
            await client.delete(f"/api/sessions/{sid}")
            frame = json.loads((await ws1.receive()).data)
            assert frame == {"type": "session_closed"}
            assert (await ws1.receive()).type in (
                WSMsgType.CLOSE,
                WSMsgType.CLOSING,
                WSMsgType.CLOSED,
            )
            await ws1.close()
            await ws2.close()
        finally:
            await client.close()

    run_scenario(scenario())


def test_ws_synthesizes_session_closed_when_delete_wins_the_handshake() -> None:
    """A DELETE before subscriber registration still delivers session_closed.

    The handler synthesizes the terminal frame when replay finds the session
    gone. The service reports the session unknown at exactly the handler's
    replay read to exercise this interleaving deterministically.
    """

    class DeleteWinsService(SessionService):
        rigged = False

        def ops_after(
            self, session_id: str, after: int, *, principal_id: str = "local"
        ) -> list[SessionOp]:
            if self.rigged:
                self.rigged = False
                raise UnknownSessionError(session_id)
            return super().ops_after(session_id, after, principal_id=principal_id)

    async def scenario() -> None:
        service = DeleteWinsService()
        client = await make_client(service)
        try:
            resp = await client.post(
                "/api/sessions",
                json={"scope": "local", "documentId": "d", "snapshot": None},
            )
            sid = (await resp.json())["sessionId"]
            service.rigged = True
            ws = await client.ws_connect(f"/api/sessions/{sid}/events")
            hello = json.loads((await ws.receive()).data)
            assert hello["type"] == "session" and hello["sessionId"] == sid
            frame = json.loads((await ws.receive()).data)
            assert frame == {"type": "session_closed"}
            assert (await ws.receive()).type in (
                WSMsgType.CLOSE,
                WSMsgType.CLOSING,
                WSMsgType.CLOSED,
            )
            await ws.close()
        finally:
            await client.close()

    run_scenario(scenario())


def test_delete_always_delivers_session_closed_to_registered_subscribers() -> None:
    """Regression canary for the same race under real scheduling: the
    descriptor now rides the sender queue AFTER registration, so a
    client that has received it is provably registered, and a subsequent
    DELETE's broadcast cannot miss it. The old order (descriptor sent
    before registration) failed rounds like these ~1 in 5 live."""

    async def scenario() -> None:
        client = await make_client()
        try:
            for _ in range(10):
                resp = await client.post(
                    "/api/sessions",
                    json={"scope": "local", "documentId": "d", "snapshot": None},
                )
                sid = (await resp.json())["sessionId"]
                ws1 = await client.ws_connect(f"/api/sessions/{sid}/events")
                ws2 = await client.ws_connect(f"/api/sessions/{sid}/events")
                for ws in (ws1, ws2):
                    hello = json.loads((await ws.receive()).data)
                    assert hello["type"] == "session"
                await client.delete(f"/api/sessions/{sid}")
                for ws in (ws1, ws2):
                    frame = json.loads((await ws.receive()).data)
                    assert frame == {"type": "session_closed"}
                    await ws.close()
        finally:
            await client.close()

    run_scenario(scenario())
