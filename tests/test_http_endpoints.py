"""Declared routes preserve tolerant peers and opt-in strict operations."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_server.auth import Principal, StaticBearerAuthenticator, install_auth
from dinkster_store.http_endpoints import (
    DEFAULT_BODY_LIMIT,
    BodyLimit,
    EndpointError,
    Routes,
    StreamBody,
    catalog,
    install_routes,
)
from dinkster_supervisor.supervisor import install_gates

from tests.async_scenarios import run_scenario


@dataclass(frozen=True)
class SelectionQuery:
    folder_path: str
    tag: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class SelectionBody:
    selection: list[SelectionQuery]


def test_external_envelope_formats_engine_codes_and_status_types() -> None:
    @dataclass(frozen=True)
    class StatusParams:
        status: int

    async def scenario() -> None:
        routes = Routes("test")

        @routes.get(
            "/errors/{status}",
            audience={"external"},
            capability=None,
            params=StatusParams,
            error_envelope="openai",
        )
        async def failure(request: web.Request, *, params: StatusParams) -> web.Response:
            raise EndpointError(params.status, "example-refusal", "The operation was refused.")

        app = web.Application()
        install_routes(app, routes)
        async with TestClient(TestServer(app)) as client:
            for status, error_type in (
                (400, "invalid_request_error"),
                (401, "authentication_error"),
                (403, "permission_error"),
                (404, "not_found_error"),
                (429, "rate_limit_error"),
                (502, "server_error"),
            ):
                response = await client.get(f"/errors/{status}")
                assert response.status == status
                assert await response.json() == {
                    "error": {
                        "message": "The operation was refused.",
                        "type": error_type,
                        "param": None,
                        "code": "example_refusal",
                    }
                }

    run_scenario(scenario())


def test_operator_authority_precedes_decoding_without_restricting_contextual_reads() -> None:
    async def scenario() -> None:
        routes = Routes("test", error_headers={"Cache-Control": "no-store"})

        @routes.post(
            "/select",
            audience={"frontend"},
            capability="assets:read",
            operator=True,
            body=SelectionBody,
        )
        async def select(request: web.Request, *, body: SelectionBody) -> web.Response:
            return web.json_response(asdict(body))

        @routes.get("/visible", audience={"frontend"}, capability="assets:read")
        async def visible(request: web.Request) -> web.Response:
            return web.json_response({"visible": True})

        app = web.Application()
        install_auth(
            app,
            StaticBearerAuthenticator(
                {
                    "reader": Principal("reader", {"local": frozenset({"assets:read"})}),
                    "operator": Principal(
                        "operator", {"local": frozenset({"assets:read", "settings:write"})}
                    ),
                    "ungranted": Principal("ungranted", {}),
                }
            ),
        )
        install_routes(app, routes)
        assert {
            endpoint.path: endpoint.catalog_entry("engine")["operator"] for endpoint in routes
        } == {
            "/select": True,
            "/visible": False,
        }
        async with TestClient(TestServer(app)) as client:
            for token, status, code in (
                ("ungranted", 403, "capability-required"),
                ("reader", 403, "operator-required"),
                ("operator", 400, "invalid-request"),
            ):
                response = await client.post(
                    "/select", data="not JSON", headers={"Authorization": f"Bearer {token}"}
                )
                assert response.status == status
                assert (await response.json())["error"] == code
                if token != "ungranted":
                    assert response.headers["Cache-Control"] == "no-store"
            response = await client.post(
                "/select", json={"selection": []}, headers={"Authorization": "Bearer operator"}
            )
            assert response.status == 200
            assert await response.json() == {"selection": []}
            response = await client.get("/visible", headers={"Authorization": "Bearer reader"})
            assert response.status == 200
            assert await response.json() == {"visible": True}

    run_scenario(scenario())


@pytest.mark.parametrize("chunked", [False, True])
def test_streaming_body_reaches_consumer_before_sender_finishes(chunked: bool) -> None:
    async def scenario() -> None:
        routes = Routes("ingest")
        first_chunk = asyncio.Event()
        payload = b"\x00not JSON\xff" * 120001

        @routes.post("/ingest", audience={"operator"}, capability=None, body=StreamBody)
        async def ingest(request: web.Request, *, body: StreamBody) -> web.Response:
            received = bytearray()
            async for chunk in body.content.iter_chunked(65536):
                received.extend(chunk)
                first_chunk.set()
            assert bytes(received) == payload
            return web.json_response({"bytes": len(received), "length": body.length})

        async def send() -> AsyncIterator[bytes]:
            yield payload[:65536]
            # Eager buffering would deadlock here instead of reaching the consumer.
            await first_chunk.wait()
            yield payload[65536:]

        app = web.Application(client_max_size=32)
        install_routes(app, routes)
        async with TestClient(TestServer(app)) as client:
            async with asyncio.timeout(10):
                response = await client.post("/ingest", data=send() if chunked else payload)
                assert response.status == 200
                assert await response.json() == {
                    "bytes": len(payload),
                    "length": None if chunked else len(payload),
                }

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("flag", "refusal"),
    (("operator", "operator authority"), ("person_only", "person-only routes")),
)
def test_supervisor_refuses_unenforced_authority(flag: str, refusal: str) -> None:
    routes = Routes("test")

    @routes.get("/guarded", audience={"operator"}, capability=None, **{flag: True})
    async def guarded(request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    app = web.Application()
    install_routes(app, routes)
    with pytest.raises(ValueError, match=f"no supervisor gate enforces {refusal}"):
        install_gates(app)


@pytest.mark.parametrize("strict", (False, True))
def test_declared_operations_refuse_extra_fields_only_when_strict(strict: bool) -> None:
    async def scenario() -> None:
        routes = Routes("test", error_headers={"Cache-Control": "no-store"})

        @routes.post(
            "/select",
            audience={"operator"},
            capability=None,
            query=SelectionQuery,
            body=SelectionBody,
            strict=strict,
        )
        async def select(
            request: web.Request, *, query: SelectionQuery, body: SelectionBody
        ) -> web.Response:
            return web.json_response({"query": asdict(query), "body": asdict(body)})

        @routes.delete("/clear", audience={"operator"}, capability=None, strict=strict)
        async def clear(request: web.Request) -> web.Response:
            return web.json_response({"cleared": True})

        app = web.Application()
        install_routes(app, routes)
        async with TestClient(TestServer(app)) as client:
            query = [("folderPath", "images"), ("tag", "red"), ("tag", "blue")]
            body = {"selection": [{"folderPath": "outputs", "tag": ["green"]}]}
            response = await client.post("/select", params=query, json=body)
            assert response.status == 200
            assert await response.json() == {
                "query": {"folder_path": "images", "tag": ["red", "blue"]},
                "body": {"selection": [{"folder_path": "outputs", "tag": ["green"]}]},
            }
            for invalid_query, invalid_body in (
                (query + [("unknown", "value")], body),
                (query + [("folderPath", "different")], body),
                (query, {**body, "unknown": True}),
                (query, {"selection": [{"folderPath": "outputs", "unknown": True}]}),
            ):
                response = await client.post("/select", params=invalid_query, json=invalid_body)
                assert response.status == (400 if strict else 200)
                if strict:
                    refusal = await response.json()
                    assert refusal["error"] == "invalid-request"
                    assert isinstance(refusal["message"], str)
                    assert response.headers["Cache-Control"] == "no-store"
                else:
                    assert (await response.json())["query"]["folder_path"] == "images"
            response = await client.delete("/clear")
            assert response.status == 200
            assert await response.json() == {"cleared": True}
            for payload in (b"", b"{}", b"x"):
                for chunked in (None, True):
                    response = await client.delete("/clear", data=payload, chunked=chunked)
                    refused = strict and bool(payload)
                    assert response.status == (400 if refused else 200)
                    assert await response.json() == (
                        {"error": "invalid-request", "message": "request body is not accepted"}
                        if refused
                        else {"cleared": True}
                    )
                    if refused:
                        assert response.headers["Cache-Control"] == "no-store"
            response = await client.delete("/clear", params={"unknown": "value"})
            assert response.status == (400 if strict else 200)
            assert (await response.json()) == (
                {"error": "invalid-request", "message": "query fields are not accepted"}
                if strict
                else {"cleared": True}
            )

    run_scenario(scenario())


def test_body_limit_defaults_for_every_route_and_a_route_can_raise_it() -> None:
    @dataclass(frozen=True)
    class Note:
        text: str

    routes = Routes("test")
    larger = BodyLimit(2 * DEFAULT_BODY_LIMIT.size, "note-too-large")

    @routes.post("/note", audience={"operator"}, capability=None, body=Note)
    async def note(request: web.Request, *, body: Note) -> web.Response:
        return web.json_response({"length": len(body.text)})

    @routes.post("/long-note", audience={"operator"}, capability=None, body=Note, body_limit=larger)
    async def long_note(request: web.Request, *, body: Note) -> web.Response:
        return web.json_response({"length": len(body.text)})

    @routes.get("/notes", audience={"operator"}, capability=None)
    async def notes(request: web.Request) -> web.Response:
        return web.json_response([])

    assert {entry["name"]: entry["bodyLimit"] for entry in catalog({"engine": [routes]})} == {
        "note": DEFAULT_BODY_LIMIT.size,
        "longNote": larger.size,
        "notes": None,
    }

    async def scenario() -> None:
        # The app allows more than the default; the seam's default still holds.
        app = web.Application(client_max_size=4 * DEFAULT_BODY_LIMIT.size)
        install_routes(app, routes)
        text = "x" * DEFAULT_BODY_LIMIT.size
        async with TestClient(TestServer(app)) as client:
            # The limit counts bytes on the wire, including JSON syntax.
            boundary = b'{"text":"' + b"x" * (DEFAULT_BODY_LIMIT.size - 11) + b'"}'
            assert len(boundary) == DEFAULT_BODY_LIMIT.size
            response = await client.post("/note", data=boundary)
            assert (response.status, await response.json()) == (
                200,
                {"length": DEFAULT_BODY_LIMIT.size - 11},
            )
            response = await client.post("/note", data=boundary + b" ")
            assert response.status == 413
            response = await client.post("/note", json={"text": text})
            assert response.status == 413
            assert await response.json() == {
                "error": "request-entity-too-large",
                "message": f"The request body is larger than {DEFAULT_BODY_LIMIT.size} bytes.",
            }
            response = await client.post("/long-note", json={"text": text})
            assert (response.status, await response.json()) == (200, {"length": len(text)})
            response = await client.post("/long-note", json={"text": text * 2})
            assert response.status == 413
            assert (await response.json())["error"] == "note-too-large"

    run_scenario(scenario())


@pytest.mark.parametrize("operator_limit", [None, 32771])
def test_whole_workflows_share_policy_without_raising_control_limits(
    tmp_path: Path, operator_limit: int | None
) -> None:
    from dinkster_assets import AssetVault, LibraryStore
    from dinkster_collab import SessionService, add_session_routes
    from dinkster_server import ServerLibrary, create_app

    from dinkster.workflow_requirements_api import add_workflow_requirement_routes
    from tests.test_server import SCHEMAS, echo_graph, make_engine, submit_body

    async def scenario() -> None:
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "db"))
        if operator_limit is None:
            app = create_app(make_engine, SCHEMAS, library=library)
        else:
            app = create_app(
                make_engine, SCHEMAS, library=library, workflow_body_limit=operator_limit
            )
        add_session_routes(app, SessionService())
        add_workflow_requirement_routes(app, manifests=lambda: {}, engine_variant="linux-cpu")
        text = "x" * (1024 * 1024 + 19)
        document = {
            "format": "dinkster-workflow",
            "formatVersion": 1,
            "root": "root",
            "graphs": {"root": {"nodes": {}}},
            "view": {"padding": text},
        }
        async with TestClient(TestServer(app)) as client:
            assert (await client.post("/api/queue/pause")).status == 200
            for path, body, status in (
                ("/api/jobs", submit_body(echo_graph(text), ["s"]), 202),
                ("/api/workflows/plan", {"workflows": [document]}, 200),
                (
                    "/api/sessions",
                    {"scope": "local", "documentId": "large", "snapshot": document},
                    201,
                ),
            ):
                response = await client.post(path, json=body)
                value = await response.json()
                if operator_limit is not None:
                    assert response.status == 413
                    assert value == {
                        "error": "request-entity-too-large",
                        "message": f"The request body is larger than {operator_limit} bytes.",
                    }
                else:
                    assert response.status == status, value
                    if path == "/api/jobs":
                        assert value["jobId"] == "j1"
                    elif path == "/api/workflows/plan":
                        assert value["packs"] == []
                    else:
                        snapshot = await client.get(f"/api/sessions/{value['sessionId']}/snapshot")
                        assert (await snapshot.json())["document"] == document
            response = await client.post("/api/queue/clear", json={"clientId": text})
            assert response.status == 413
            assert await response.json() == {
                "error": "request-entity-too-large",
                "message": "The request body is larger than 1048576 bytes.",
            }
            # Lowering the workflow policy must not lower unrelated control limits.
            response = await client.post("/api/queue/clear", json={"clientId": text[:65536]})
            assert (response.status, await response.json()) == (200, {"cleared": []})

    run_scenario(scenario())
