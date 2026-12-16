"""Declared routes preserve tolerant peers and opt-in strict operations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_store.http_endpoints import (
    DEFAULT_BODY_LIMIT,
    BodyLimit,
    Routes,
    catalog,
    install_routes,
)

from tests.async_scenarios import run_scenario


@dataclass(frozen=True)
class SelectionQuery:
    folder_path: str
    tag: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class SelectionBody:
    selection: list[SelectionQuery]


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
