"""The HTTP route a button's ``Call`` step uses: one press, one streamed answer.

The response is newline-delimited JSON. Progress lines go to the presser only
while the function runs; the last line is the answer, a refusal, or, for a
file, its size followed by exactly that many bytes. Closing the request
cancels the call.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from typing import Final

from aiohttp import web
from dinkster_protocol.lookups import LookupCallError
from dinkster_protocol.pack_functions import (
    FAILED_MESSAGE,
    PAUSED_MESSAGE,
    TIMEOUT_MESSAGE,
    PackFunctionAnswer,
    PackFunctionRefused,
    PackFunctionRequest,
    secret_arguments,
)
from dinkster_schema import NodeSchema
from dinkster_schema.body import MAX_PACK_FUNCTION_TIME_LIMIT
from dinkster_store.http_endpoints import EndpointError, install_routes

from .auth import principal_for
from .call_budget import CallBudget
from .secrets import SECRETS_KEY

PackFunctionDispatch = Callable[
    [PackFunctionRequest, Callable[[float, str], None]], Awaitable[PackFunctionAnswer]
]

_HOST_MARGIN: Final = 5.0
_DISCONNECT_POLL: Final = 0.25


def _line(data: dict[str, object]) -> bytes:
    return json.dumps(data, separators=(",", ":")).encode() + b"\n"


def install_pack_functions(
    app: web.Application,
    dispatch: PackFunctionDispatch | None,
    budget: CallBudget,
    *,
    schemas: Callable[[], Mapping[str, NodeSchema]] | None = None,
) -> None:
    """Install the declared call route without changing its worker dispatch."""
    from .routes.pack_extensions import FUNCTION_KEY, function_routes

    async def call(request: web.Request, call_request: PackFunctionRequest) -> web.StreamResponse:
        if dispatch is None:
            raise EndpointError(404, "not-found", "Pack function dispatch is not available.")
        principal = principal_for(request)
        store = request.app.get(SECRETS_KEY)
        if store is not None and not store.execution_available and schemas is not None:
            try:
                positions = secret_arguments(schemas().get(call_request.node_type), call_request)
            except PackFunctionRefused:
                pass
            else:
                if positions:
                    raise EndpointError(
                        409,
                        "secret-channel-unavailable",
                        "This dependency base does not support secret execution",
                    )
        try:
            release = budget.admit(principal.authority_id)
        except LookupCallError:
            raise EndpointError(429, "paused", PAUSED_MESSAGE) from None
        try:
            if store is not None:
                call_request = replace(
                    call_request, resolve_secret=store.execution_resolver(principal)
                )
            return await _stream(request, call_request, dispatch)
        finally:
            release()

    app[FUNCTION_KEY] = call
    install_routes(app, function_routes)


async def _stream(
    request: web.Request, call_request: PackFunctionRequest, dispatch: PackFunctionDispatch
) -> web.StreamResponse:
    lines: asyncio.Queue[bytes] = asyncio.Queue()

    def on_progress(fraction: float, text: str) -> None:
        lines.put_nowait(_line({"progress": fraction, "text": text}))

    response = web.StreamResponse(
        headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"}
    )
    await response.prepare(request)
    running = asyncio.ensure_future(dispatch(call_request, on_progress))
    deadline = time.monotonic() + MAX_PACK_FUNCTION_TIME_LIMIT + _HOST_MARGIN
    try:
        while not running.done():
            transport = request.transport
            if transport is None or transport.is_closing():
                return response
            if time.monotonic() > deadline:
                await response.write(_line({"error": "timeout", "message": TIMEOUT_MESSAGE}))
                return response
            next_line = asyncio.ensure_future(lines.get())
            await asyncio.wait(
                {running, next_line}, timeout=_DISCONNECT_POLL, return_when=asyncio.FIRST_COMPLETED
            )
            if next_line.done():
                await response.write(next_line.result())
            else:
                next_line.cancel()
        while not lines.empty():
            await response.write(lines.get_nowait())
        try:
            answer = running.result()
        except PackFunctionRefused as exc:
            await response.write(_line({"error": exc.code, "message": exc.message}))
        except Exception:
            await response.write(_line({"error": "failed", "message": FAILED_MESSAGE}))
        else:
            notes = list(answer.notes)
            if answer.file is not None:
                await response.write(_line({"file": len(answer.file), "notes": notes}))
                await response.write(answer.file)
            else:
                await response.write(_line({"answer": dict(answer.fields or {}), "notes": notes}))
        await response.write_eof()
        return response
    finally:
        if not running.done():
            running.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await running
