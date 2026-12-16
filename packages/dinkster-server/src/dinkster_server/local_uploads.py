"""Upload-only capabilities proved on a private, non-proxied loopback listener."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from aiohttp import web
from dinkster_store.http_endpoints import EndpointError, Handler, install_routes, invalid_request
from yarl import URL

from .auth import principal_for

if TYPE_CHECKING:
    from .routes.local_uploads import ChallengeBody, ProofBody, RedeemBody

SESSION_HEADER = "X-Dinkster-Upload-Session"
PROOF_HEADER = "X-Dinkster-Local-Upload"
ORIGIN_HEADER = "X-Dinkster-Upload-Origin"
_TTL = 60
_LEASE_TTL = 300
_MAX_PENDING = 256
_MAX_LEASES = 256


@dataclass
class _Challenge:
    binding: tuple[str, ...]
    origin: str
    expires: float
    proof: str | None = None


class LocalUploads:
    def __init__(self, trusted_origins: Callable[[], Sequence[str]]) -> None:
        self.port: int | None = None
        self.trusted_origins = trusted_origins
        self.pending: dict[str, _Challenge] = {}
        self.leases: dict[str, tuple[tuple[str, ...], float]] = {}

    def _prune(self) -> None:
        now = time.monotonic()
        self.pending = {key: value for key, value in self.pending.items() if value.expires > now}
        self.leases = {key: value for key, value in self.leases.items() if value[1] > now}

    def _binding(self, request: web.Request) -> tuple[str, ...] | None:
        if (
            len(request.headers.getall(SESSION_HEADER, [])) != 1
            or len(request.headers.getall(ORIGIN_HEADER, [])) != 1
        ):
            return None
        session = request.headers.get(SESSION_HEADER, "")
        if len(session) != 64 or any(c not in "0123456789abcdef" for c in session):
            return None
        principal = principal_for(request)
        credential = (
            request.headers.get("Authorization", "") + "\0" + request.headers.get("Cookie", "")
        )
        return (
            principal.principal_id,
            principal.session_id or "",
            principal.browser_session_id or "",
            hashlib.sha256(credential.encode()).hexdigest(),
            session,
            request.headers.get(ORIGIN_HEADER, ""),
        )

    def permits(self, request: web.Request) -> bool:
        self._prune()
        lease = self.leases.get(request.headers.get(PROOF_HEADER, ""))
        return (
            lease is not None
            and lease[0] == self._binding(request)
            and lease[0][-1] in self.trusted_origins()
        )

    async def exchange_guard(self, request: web.Request, handler: Handler) -> web.StreamResponse:
        self._prune()
        if request.path.endswith("local-upload-challenge") and (
            self.port is None or self._binding(request) is None
        ):
            raise EndpointError(403, "forbidden", "An upload session is required.")
        try:
            async with asyncio.timeout(3):
                return await handler(request)
        except TimeoutError as error:
            raise invalid_request("Local upload exchange body timed out.") from error

    async def challenge(self, request: web.Request, body: ChallengeBody) -> web.Response:
        self._prune()
        binding = self._binding(request)
        if self.port is None or binding is None:
            raise web.HTTPForbidden()
        origin = body.origin
        if len(origin) > 2048:
            raise web.HTTPBadRequest()
        try:
            parsed = urlsplit(origin)
            canonical = str(URL(origin).origin())
        except ValueError as error:
            raise web.HTTPBadRequest() from error
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or origin != canonical
            or origin not in self.trusted_origins()
            or binding[-1] != origin
        ):
            raise web.HTTPBadRequest()
        self._prune()
        if (
            len(self.pending) >= _MAX_PENDING
            or sum(challenge.binding[:4] == binding[:4] for challenge in self.pending.values())
            >= 16
        ):
            raise web.HTTPTooManyRequests()
        token = secrets.token_urlsafe(32)
        self.pending[token] = _Challenge(binding, origin, time.monotonic() + _TTL)
        return web.json_response(
            {"challenge": token, "port": self.port}, headers={"Cache-Control": "no-store"}
        )

    async def proof_guard(self, request: web.Request, handler: Handler) -> web.StreamResponse:
        """Verify the direct listener and origin before the seam reads any body."""
        self._prune()
        transport = request.transport
        peer = transport.get_extra_info("peername") if transport is not None else None
        local = transport.get_extra_info("sockname") if transport is not None else None
        if (
            request.headers.getall("Host", []) != [f"127.0.0.1:{self.port}"]
            or not peer
            or peer[0] != "127.0.0.1"
            or not local
            or local[:2] != ("127.0.0.1", self.port)
        ):
            raise EndpointError(403, "forbidden", "A direct loopback connection is required.")
        origins = request.headers.getall("Origin", [])
        origin = origins[0] if len(origins) == 1 else ""
        if origin not in self.trusted_origins():
            raise EndpointError(403, "forbidden", "A trusted origin is required.")
        if request.method != "OPTIONS" and request.content_type != "application/json":
            raise EndpointError(
                415, "unsupported-media-type", "Content-Type must be application/json."
            )
        try:
            async with asyncio.timeout(3):
                return await handler(request)
        except TimeoutError as error:
            raise invalid_request("Local upload proof body timed out.") from error

    @staticmethod
    def _cors(request: web.Request) -> dict[str, str]:
        return {
            "Access-Control-Allow-Origin": request.headers["Origin"],
            "Access-Control-Allow-Methods": "POST",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Private-Network": "true",
            "Cache-Control": "no-store",
            "Vary": "Origin",
        }

    def preflight(self, request: web.Request) -> web.Response:
        if request.headers.get("Access-Control-Request-Method") != "POST" or {
            value.strip().lower()
            for value in request.headers.get("Access-Control-Request-Headers", "").split(",")
            if value.strip()
        } - {"content-type"}:
            raise EndpointError(403, "forbidden", "Unsupported proof preflight.")
        return web.Response(status=204, headers=self._cors(request))

    async def prove(self, request: web.Request, body: ProofBody) -> web.Response:
        self._prune()
        token = body.challenge.value
        challenge = self.pending.get(token) if isinstance(token, str) else None
        if (
            challenge is None
            or challenge.origin != request.headers["Origin"]
            or challenge.proof is not None
        ):
            raise EndpointError(403, "forbidden", "The upload challenge is unavailable.")
        challenge.proof = secrets.token_urlsafe(32)
        return web.json_response({"proof": challenge.proof}, headers=self._cors(request))

    async def redeem(self, request: web.Request, body: RedeemBody) -> web.Response:
        self._prune()
        token = body.challenge.value
        proof = body.proof.value
        challenge = self.pending.get(token) if isinstance(token, str) else None
        if (
            not isinstance(token, str)
            or challenge is None
            or challenge.binding != self._binding(request)
            or challenge.proof is None
            or not isinstance(proof, str)
            or not secrets.compare_digest(challenge.proof, proof)
            or challenge.origin not in self.trusted_origins()
        ):
            raise web.HTTPForbidden()
        if len(self.leases) >= _MAX_LEASES:
            raise web.HTTPTooManyRequests()
        del self.pending[token]
        self.leases = {
            token: lease for token, lease in self.leases.items() if lease[0] != challenge.binding
        }
        capability = secrets.token_urlsafe(32)
        self.leases[capability] = (challenge.binding, time.monotonic() + _LEASE_TTL)
        return web.json_response(
            {"capability": capability, "expiresIn": _LEASE_TTL},
            headers={"Cache-Control": "no-store"},
        )

    async def listener(self, _app: web.Application) -> AsyncIterator[None]:
        slots = asyncio.Semaphore(16)

        @web.middleware
        async def bounded(
            request: web.Request,
            handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
        ) -> web.StreamResponse:
            if slots.locked():
                return EndpointError(429, "too-many-requests", "Proof capacity is busy.").response()
            async with slots:
                return await handler(request)

        private = web.Application(client_max_size=4096, middlewares=[bounded])
        private[LOCAL_UPLOADS_KEY] = self
        from .routes.local_uploads import proof_routes

        install_routes(private, proof_routes, guard=self.proof_guard)
        runner = web.AppRunner(private, access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            self.port = runner.addresses[0][1]
            yield
        finally:
            self.port = None
            self.pending.clear()
            self.leases.clear()
            await runner.cleanup()


LOCAL_UPLOADS_KEY: web.AppKey[LocalUploads] = web.AppKey("local_uploads")


def install_local_uploads(
    app: web.Application, trusted_origins: Callable[[], Sequence[str]]
) -> None:
    uploads = LocalUploads(trusted_origins)
    app[LOCAL_UPLOADS_KEY] = uploads
    app.cleanup_ctx.append(uploads.listener)
    from .routes.local_uploads import routes

    install_routes(app, routes, guard=uploads.exchange_guard)
