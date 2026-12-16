"""Proof exchanges on the private direct-loopback listener."""

from __future__ import annotations

from dataclasses import dataclass, field

from aiohttp import web
from dinkster_store.http_endpoints import BodyLimit, JsonBody, Routes

proof_routes = Routes("localUploadProof", error_headers={"Cache-Control": "no-store"})


@dataclass(frozen=True)
class ProofBody:
    # A missing or non-string token is an authority refusal, not a decoding error.
    challenge: JsonBody = field(default_factory=lambda: JsonBody(None))


@proof_routes.post(
    "/prove",
    audience={"frontend"},
    capability=None,
    body=ProofBody,
    body_limit=BodyLimit(4096),
)
async def prove(request: web.Request, *, body: ProofBody) -> web.Response:
    from ..local_uploads import LOCAL_UPLOADS_KEY

    return await request.app[LOCAL_UPLOADS_KEY].prove(request, body)


@proof_routes.options("/prove", audience={"frontend"}, capability=None)
async def preflight(request: web.Request) -> web.Response:
    from ..local_uploads import LOCAL_UPLOADS_KEY

    return request.app[LOCAL_UPLOADS_KEY].preflight(request)
