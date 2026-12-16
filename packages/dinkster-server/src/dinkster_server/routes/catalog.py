"""Authenticated node schemas, replacement tables, choice lists and templates."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from aiohttp import web
from dinkster_library import LibraryError
from dinkster_schema import combo_choices_json_bytes
from dinkster_store.http_endpoints import EndpointError, Routes

from ..app import CORE_PACK_ID, STATE_KEY, ChoiceOwnerGone, PackTemplateAsset, nodes_wire
from ..library import LIBRARY_KEY, effective_upload_limits
from ..paging import decode_cursor, encode_cursor
from ..projects import PROJECTS_KEY, project_needs

routes = Routes("catalog")
template_routes = Routes("catalog")
choice_routes = Routes("catalog", error_headers={"Cache-Control": "no-store"})
standalone_folder_routes = Routes("standaloneFolders")
LAZY_CHOICE_TIMEOUT_SECONDS = 4.0


@standalone_folder_routes.get("/supervisor/folders/places", audience={"frontend"}, capability=None)
async def places(_request: web.Request) -> web.Response:
    # Only Home browses the host filesystem; standalone forms accept typed paths.
    return web.json_response({"places": []})


@dataclass(frozen=True)
class NodesQuery:
    project: str | None = None


@routes.get("/api/nodes", audience={"frontend", "operator"}, capability=None, query=NodesQuery)
async def nodes(request: web.Request, *, query: NodesQuery) -> web.Response:
    state = request.app[STATE_KEY]
    enabled: set[str] | None = None
    if query.project is not None:
        if PROJECTS_KEY not in request.app:
            raise EndpointError(
                503, "project-library-unavailable", "project library is unavailable"
            )
        try:
            needs = await project_needs(request, query.project)
        except LibraryError as error:
            raise EndpointError(
                {"missing": 404, "invalid": 400}.get(error.code, 503), error.code, str(error)
            ) from error
        enabled = {
            CORE_PACK_ID,
            *cast("list[str]", needs["extra"]),
            *(str(pack["pack"]) for pack in cast("list[dict[str, object]]", needs["packs"])),
        }
    wire = nodes_wire(state, enabled)
    library = request.app.get(LIBRARY_KEY)
    if library is not None:
        limits = effective_upload_limits(request)
        header = cast("dict[str, object]", wire["dinkster"])
        header["uploadLimits"] = dict(limits) if limits is not None else None
        header["uploadLimitsPartial"] = limits is library.local_upload_limits
        header["uploadLimitsDefault"] = (
            dict(library.upload_limits) if library.upload_limits is not None else None
        )
        header["localUploadProof"] = True
    body = json.dumps(wire).encode("utf-8")
    digest = hashlib.sha256(body).hexdigest()
    headers = {"ETag": f'"{digest}"', "Cache-Control": "no-cache"}
    if any(tag.value in (digest, "*") for tag in (request.if_none_match or ())):
        return web.Response(status=304, headers=headers)
    return web.Response(
        body=body, content_type="application/json", charset="utf-8", headers=headers
    )


@dataclass(frozen=True)
class ReplacementParams:
    hash: str


@routes.get(
    "/api/nodes/replacements/{hash}",
    audience={"frontend", "operator"},
    capability=None,
    params=ReplacementParams,
)
async def replacements(request: web.Request, *, params: ReplacementParams) -> web.Response:
    state = request.app[STATE_KEY]
    if (
        state.unfiltered_replacements is None
        or state.unfiltered_replacements[0] != state.schema_epoch
    ):
        nodes_wire(state)
    cached_epoch, cached_tables = state.replacement_tables
    canonical_replacements = (
        cached_tables.get(params.hash) if cached_epoch == state.schema_epoch else None
    )
    if canonical_replacements is None:
        raise EndpointError(404, "unknown-replacements-hash", "Unknown replacements hash.")
    return web.Response(
        text=canonical_replacements,
        content_type="application/json",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@dataclass(frozen=True)
class ChoiceParams:
    choice_id: str


@choice_routes.get(
    "/api/choices/{choiceId}",
    audience={"frontend", "operator"},
    capability=None,
    params=ChoiceParams,
)
async def choices(request: web.Request, *, params: ChoiceParams) -> web.Response:
    """Run a lazy provider once per fetch under the server-owned timeout."""
    state = request.app[STATE_KEY]
    choice_id = params.choice_id
    values: Sequence[str] | None = state.choices.get(choice_id)
    if values is None:
        fetcher = state.lazy_choices.get(choice_id)
        if fetcher is None:
            raise EndpointError(404, "unknown-choice-list", "no such choice list")
        try:
            values = tuple(await asyncio.wait_for(fetcher(), LAZY_CHOICE_TIMEOUT_SECONDS))
        except TimeoutError:
            raise EndpointError(
                504, "choice-list-timeout", f"choice list {choice_id!r} timed out"
            ) from None
        except ChoiceOwnerGone:
            raise EndpointError(
                503, "choice-owner-unavailable", f"choice list {choice_id!r} owner is not connected"
            ) from None
        except Exception as exc:
            raise EndpointError(
                502, "choice-provider-failed", f"choice list {choice_id!r} provider failed: {exc}"
            ) from None
    try:
        body = combo_choices_json_bytes(values, subject=f"HTTP choice {choice_id!r}")
    except ValueError as exc:
        raise EndpointError(
            502, "invalid-choice-list", f"choice list {choice_id!r} is invalid: {exc}"
        ) from None
    return web.Response(
        body=body,
        content_type="application/json",
        charset="utf-8",
        headers={"Cache-Control": "no-store"},
    )


@dataclass(frozen=True)
class TemplatesQuery:
    q: str = ""
    tag: str = ""
    pack: str = ""
    limit: int = 50
    cursor: str | None = None


def _template_matches(template: PackTemplateAsset, text: str, tag_filter: str) -> bool:
    if tag_filter and tag_filter not in template.tags:
        return False
    if text:
        needle = text.lower()
        hay = (template.id, template.name, template.description, *template.tags)
        if not any(needle in value.lower() for value in hay):
            return False
    return True


@template_routes.get(
    "/api/templates", audience={"frontend", "operator"}, capability=None, query=TemplatesQuery
)
async def templates(request: web.Request, *, query: TemplatesQuery) -> web.Response:
    """Page qualified pack/template ids with a cursor bound to the filters."""
    state = request.app[STATE_KEY]
    limit = min(200, max(1, query.limit))
    bound = {"q": query.q, "t": query.tag, "p": query.pack}
    after_id = decode_cursor(query.cursor, bound)[1] if query.cursor else ""
    rows: list[tuple[str, str, PackTemplateAsset]] = []
    for pack_id, info in state.packs.items():
        if query.pack and pack_id != query.pack:
            continue
        for template in info.templates:
            if not _template_matches(template, query.q, query.tag):
                continue
            qualified = f"{pack_id}/{template.id}"
            if after_id and qualified <= after_id:
                continue
            rows.append((qualified, pack_id, template))
    # Sort by the cursor's qualified id, not by pack/id tuples: '-' and '.'
    # in pack ids sort before '/', so tuple ordering would skip or repeat rows.
    rows.sort(key=lambda row: row[0])
    wire: dict[str, object] = {
        "templates": [template.descriptor(pack_id) for _, pack_id, template in rows[:limit]]
    }
    if len(rows) > limit:
        wire["cursor"] = encode_cursor(bound, (0.0, rows[limit - 1][0]))
    return web.json_response(wire)


@routes.get("/api/workers", audience={"frontend", "operator"}, capability=None)
async def workers(request: web.Request) -> web.Response:
    from ..app import handle_workers

    return await handle_workers(request)


@routes.get("/api/composition", audience={"frontend", "operator"}, capability=None)
async def composition(request: web.Request) -> web.Response:
    from ..app import handle_composition

    return await handle_composition(request)


@routes.get("/api/extensions/snapshot", audience={"frontend", "operator"}, capability=None)
async def extension_snapshot(request: web.Request) -> web.Response:
    from ..app import handle_extension_snapshot

    return await handle_extension_snapshot(request)


@routes.get("/api/diagnostics", audience={"frontend", "operator"}, capability=None)
async def diagnostics(request: web.Request) -> web.Response:
    from ..app import handle_diagnostics

    return await handle_diagnostics(request)


@dataclass(frozen=True)
class PackParams:
    pack_id: str


@dataclass(frozen=True)
class PackStaticParams(PackParams):
    path: str


@dataclass(frozen=True)
class BlueprintParams(PackParams):
    blueprint_id: str


@dataclass(frozen=True)
class TemplateParams(PackParams):
    template_id: str


@dataclass(frozen=True)
class PackDigestParams(PackParams):
    digest: str


@dataclass(frozen=True)
class DocsQuery:
    q: str = ""
    kind: str = ""
    pack: str = ""
    id: str = ""
    limit: int = 50
    cursor: str | None = None


@routes.get("/api/packs/{packId}/icon", audience={"frontend"}, capability=None, params=PackParams)
async def pack_icon(request: web.Request, *, params: PackParams) -> web.Response:
    from ..app import handle_pack_icon

    return await handle_pack_icon(request, params)


@routes.get(
    "/packs/{packId}/static/{path:.*}",
    audience={"frontend"},
    capability=None,
    params=PackStaticParams,
)
async def pack_static(request: web.Request, *, params: PackStaticParams) -> web.Response:
    from ..app import handle_pack_static

    return await handle_pack_static(request, params)


@routes.get(
    "/api/packs/{packId}/blueprints/{blueprintId}",
    audience={"frontend"},
    capability=None,
    params=BlueprintParams,
)
async def blueprint(request: web.Request, *, params: BlueprintParams) -> web.Response:
    from ..app import handle_pack_blueprint

    return await handle_pack_blueprint(request, params)


@template_routes.get(
    "/api/packs/{packId}/templates/{templateId}",
    audience={"frontend"},
    capability=None,
    params=TemplateParams,
)
async def template(request: web.Request, *, params: TemplateParams) -> web.Response:
    from ..app import handle_pack_template

    return await handle_pack_template(request, params)


@template_routes.get(
    "/api/packs/{packId}/templates/{templateId}/thumbnail",
    audience={"frontend"},
    capability=None,
    params=TemplateParams,
)
async def template_thumbnail(request: web.Request, *, params: TemplateParams) -> web.Response:
    from ..app import handle_pack_template_thumbnail

    return await handle_pack_template_thumbnail(request, params)


@routes.get("/api/docs", audience={"frontend"}, capability=None, query=DocsQuery)
async def docs(request: web.Request, *, query: DocsQuery) -> web.Response:
    from ..app import handle_docs_list

    return await handle_docs_list(request, query)


@routes.get(
    "/api/packs/{packId}/docs/pages/{digest}",
    audience={"frontend"},
    capability=None,
    params=PackDigestParams,
)
async def doc_page(request: web.Request, *, params: PackDigestParams) -> web.Response:
    from ..app import handle_pack_doc_page

    return await handle_pack_doc_page(request, params)


@routes.get(
    "/api/packs/{packId}/docs/assets/{digest}",
    audience={"frontend"},
    capability=None,
    params=PackDigestParams,
)
async def doc_asset(request: web.Request, *, params: PackDigestParams) -> web.Response:
    from ..app import handle_pack_doc_asset

    return await handle_pack_doc_asset(request, params)


@routes.get(
    "/api/packs/{packId}/locales/{digest}",
    audience={"frontend"},
    capability=None,
    params=PackDigestParams,
)
async def locale(request: web.Request, *, params: PackDigestParams) -> web.Response:
    from ..app import handle_pack_locale_catalog

    return await handle_pack_locale_catalog(request, params)
