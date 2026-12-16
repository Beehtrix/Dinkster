"""The library browse contract, shared by the engine and Home."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from aiohttp import web
from dinkster_store.http_endpoints import Routes

from . import library_errors


@dataclass(frozen=True)
class LibraryQuery:
    scope: str = ""
    q: str = ""
    label: str = ""
    limit: int = 50
    project: str | None = None
    media_type: str | None = None
    cursor: str | None = None

    def __post_init__(self) -> None:
        if not self.scope.strip():
            raise ValueError("scope is required (single-user: 'local')")

    def arguments(self) -> dict[str, object]:
        return {
            "scope": self.scope.strip(),
            "q": self.q,
            "label": self.label,
            "limit": min(200, max(1, self.limit)),
            **{
                key: value
                for key, value in (
                    ("project", self.project),
                    ("mediaType", self.media_type),
                    ("cursor", self.cursor),
                )
                if value is not None
            },
        }


LibraryList = Callable[[web.Request, LibraryQuery], Awaitable[dict[str, object]]]
LIBRARY_LIST_KEY: web.AppKey[LibraryList] = web.AppKey("library_list")
routes = Routes("libraryBrowse")


@routes.get("/api/library", audience={"frontend"}, capability="assets:read", query=LibraryQuery)
async def list_records(request: web.Request, *, query: LibraryQuery) -> web.Response:
    with library_errors(listing=True):
        result = await request.app[LIBRARY_LIST_KEY](request, query)
    if result.get("cursor", False) is None:
        del result["cursor"]
    return web.json_response(result)
