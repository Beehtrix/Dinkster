"""Pack settings, managed installation previews and development lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import cast

from aiohttp import web
from dinkster_library import LibraryError
from dinkster_library.http_routes import library_error_body
from dinkster_protocol import PackSettingsSchema
from dinkster_store.http_endpoints import EndpointError, JsonBody, Routes

from ..app import PACK_SETTINGS_KEY, STATE_KEY, PackInfo

routes = Routes("packs", error_headers={"Cache-Control": "no-store"})
install_routes_group = Routes("packs", error_headers={"Cache-Control": "no-store"})
activation_routes = Routes("packs", error_headers={"Cache-Control": "no-store"})
reload_routes = Routes("packs", error_headers={"Cache-Control": "no-store"})


@dataclass(frozen=True)
class PackParams:
    pack_id: str


@dataclass(frozen=True)
class PackSelection:
    pack: str
    version: str


@dataclass(frozen=True)
class PrepareBody:
    packs: list[PackSelection]

    def __post_init__(self) -> None:
        if not 1 <= len(self.packs) <= 64:
            raise ValueError("packs must contain 1 to 64 exact selections")


@dataclass(frozen=True)
class PreparationBody:
    preparation: str


@dataclass(frozen=True)
class ApplyBody:
    confirmation: str

    def __post_init__(self) -> None:
        if not self.confirmation.isascii():
            raise ValueError("confirmation must be an ASCII string")


@dataclass(frozen=True)
class ActivationBody:
    generation: int | None = None


@dataclass(frozen=True)
class InstallControls:
    prepare: Callable[[web.Request, PrepareBody], Awaitable[web.Response]]
    status: Callable[[web.Request, PreparationBody], Awaitable[web.Response]]
    cancel: Callable[[web.Request, PreparationBody], Awaitable[web.Response]]
    apply: Callable[[web.Request, ApplyBody], Awaitable[web.Response]]


@dataclass(frozen=True)
class ActivationControls:
    plan: Callable[[web.Request], Awaitable[web.Response]]
    activate: Callable[[web.Request, ActivationBody], Awaitable[web.Response]]


@dataclass(frozen=True)
class ReloadControls:
    reload: Callable[[web.Request, PackParams], Awaitable[web.Response]]
    remove: Callable[[web.Request, PackParams], Awaitable[web.Response]]


INSTALL_KEY: web.AppKey[InstallControls] = web.AppKey("pack_install_controls")
ACTIVATION_KEY: web.AppKey[ActivationControls] = web.AppKey("pack_activation_controls")
RELOAD_KEY: web.AppKey[ReloadControls] = web.AppKey("pack_reload_controls")


def _settings_info(request: web.Request, params: PackParams) -> tuple[PackInfo, PackSettingsSchema]:
    info = request.app[STATE_KEY].packs.get(params.pack_id)
    if info is None or info.settings_schema is None:
        raise EndpointError(404, "unknown-pack-settings", "no such pack settings")
    return info, info.settings_schema


def _settings_wire(
    pack_id: str, info: PackInfo, schema: PackSettingsSchema, values: object
) -> dict[str, object]:
    return {
        "packId": pack_id,
        "displayName": info.display_name,
        "schema": schema.to_wire(),
        "values": values,
    }


def _library_error(error: LibraryError, *, mutating: bool = False) -> EndpointError:
    return EndpointError(
        409 if mutating and error.code == "stale" else 503,
        error.code,
        str(library_error_body(error, mutating=mutating)["message"]),
    )


@routes.get(
    "/api/packs/{packId}/settings", audience={"frontend"}, capability=None, params=PackParams
)
async def settings(request: web.Request, *, params: PackParams) -> web.Response:
    info, schema = _settings_info(request, params)
    try:
        values = await asyncio.to_thread(
            request.app[PACK_SETTINGS_KEY].read, params.pack_id, schema
        )
    except LibraryError as error:
        raise _library_error(error) from error
    except ValueError as error:
        raise EndpointError(500, "pack-settings-invalid", str(error)) from error
    return web.json_response(_settings_wire(params.pack_id, info, schema, values))


@routes.put(
    "/api/packs/{packId}/settings",
    audience={"frontend"},
    capability="settings:write",
    params=PackParams,
    body=JsonBody,
)
async def update_settings(
    request: web.Request, *, params: PackParams, body: JsonBody
) -> web.Response:
    info, schema = _settings_info(request, params)
    value = body.value
    if not isinstance(value, dict):
        raise EndpointError(400, "invalid-request", "pack settings must be a JSON object")
    try:
        values = await asyncio.to_thread(
            request.app[PACK_SETTINGS_KEY].write,
            params.pack_id,
            schema,
            cast(dict[str, object], value),
        )
    except LibraryError as error:
        raise _library_error(error, mutating=True) from error
    except ValueError as error:
        raise EndpointError(400, "invalid-request", str(error)) from error
    except OSError as error:
        raise EndpointError(
            500, "pack-settings-unavailable", f"pack settings could not be persisted: {error}"
        ) from error
    return web.json_response(_settings_wire(params.pack_id, info, schema, values))


@install_routes_group.post(
    "/api/packs/install/prepare",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=PrepareBody,
    strict=True,
)
async def prepare(request: web.Request, *, body: PrepareBody) -> web.Response:
    return await request.app[INSTALL_KEY].prepare(request, body)


@install_routes_group.post(
    "/api/packs/install/preparation/status",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=PreparationBody,
    strict=True,
)
async def preparation_status(request: web.Request, *, body: PreparationBody) -> web.Response:
    return await request.app[INSTALL_KEY].status(request, body)


@install_routes_group.post(
    "/api/packs/install/preparation/cancel",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=PreparationBody,
    strict=True,
)
async def preparation_cancel(request: web.Request, *, body: PreparationBody) -> web.Response:
    return await request.app[INSTALL_KEY].cancel(request, body)


@install_routes_group.post(
    "/api/packs/install/apply",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=ApplyBody,
    strict=True,
)
async def apply(request: web.Request, *, body: ApplyBody) -> web.Response:
    return await request.app[INSTALL_KEY].apply(request, body)


@activation_routes.get("/api/install/activation", audience={"operator"}, capability="settings:read")
async def activation_plan(request: web.Request) -> web.Response:
    return await request.app[ACTIVATION_KEY].plan(request)


@activation_routes.post(
    "/api/install/activation",
    audience={"operator"},
    capability="settings:write",
    body=ActivationBody,
    body_optional=True,
)
async def activate(request: web.Request, *, body: ActivationBody) -> web.Response:
    return await request.app[ACTIVATION_KEY].activate(request, body)


@reload_routes.post(
    "/api/packs/{packId}/reload",
    audience={"operator"},
    capability="settings:write",
    params=PackParams,
)
async def reload(request: web.Request, *, params: PackParams) -> web.Response:
    return await request.app[RELOAD_KEY].reload(request, params)


@reload_routes.delete(
    "/api/packs/{packId}", audience={"operator"}, capability="settings:write", params=PackParams
)
async def remove(request: web.Request, *, params: PackParams) -> web.Response:
    return await request.app[RELOAD_KEY].remove(request, params)
