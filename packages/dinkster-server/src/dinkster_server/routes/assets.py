"""Streaming asset ingest; byte policies belong to the domain consumers."""

from __future__ import annotations

from dataclasses import dataclass

from aiohttp import web
from dinkster_store.http_endpoints import Routes, StreamBody

routes = Routes("assets")


@dataclass(frozen=True)
class ImageScopeQuery:
    scope: str

    def __post_init__(self) -> None:
        if not self.scope or any(character.isspace() for character in self.scope):
            raise ValueError("exactly one non-empty whitespace-free scope is required")


@routes.post(
    "/api/assets/image-document",
    audience={"frontend"},
    capability="assets:write",
    query=ImageScopeQuery,
    body=StreamBody,
    strict=True,
)
async def upload_image_document(
    request: web.Request, *, query: ImageScopeQuery, body: StreamBody
) -> web.Response:
    from ..image_document import handle_image_document

    return await handle_image_document(request, query, body)
