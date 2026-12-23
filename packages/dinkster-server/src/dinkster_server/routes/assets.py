"""Asset ingest, immutable delivery, and scoped library records."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_assets import is_digest
from dinkster_image_document import RENDER_PROFILE
from dinkster_store.http_endpoints import Routes, StreamBody

routes = Routes("assets")
record_routes = Routes("libraryRecords")
selection_routes = Routes("assets")
export_routes = Routes("assetExport")


def trash_key(value: str) -> bool:
    return re.fullmatch(r"trash:[a-z0-9][a-z0-9-]{0,63}:[0-9a-f]{32}", value) is not None


@dataclass(frozen=True)
class DigestParams:
    digest: str


@dataclass(frozen=True)
class BindingParams:
    binding: str


@dataclass(frozen=True)
class RecordParams:
    record_id: str


@dataclass(frozen=True)
class OfferParams:
    token: str


@dataclass(frozen=True)
class ResultParams:
    job_ref: str


@dataclass(frozen=True)
class ScopeQuery:
    scope: str | None = field(default=None, metadata={"single": True})


@dataclass(frozen=True)
class SelectionQuery:
    kind: str = ""
    project: str = "default"


@dataclass(frozen=True)
class UploadQuery:
    scope: str | None = None
    name: str | None = None
    kind: str | None = None
    project: str | None = None
    mount: str | None = None
    folder: str | None = None
    extra: dict[str, list[str]] = field(
        default_factory=dict[str, list[str]], metadata={"query_extra": True}
    )

    def fields(self) -> set[str]:
        return {
            name
            for name in ("scope", "name", "kind", "project", "mount", "folder")
            if getattr(self, name) is not None
        } | self.extra.keys()


@dataclass(frozen=True)
class CatalogQuery:
    scope: str | None = None
    source: str = "scoped"
    project: str = "default"
    q: str = ""
    kind: str | None = None
    origin: str | None = None
    since: str | None = None
    until: str | None = None
    limit: str = "50"
    cursor: str | None = None


@dataclass(frozen=True)
class ThumbnailQuery(ScopeQuery):
    size: str = "256"


@dataclass(frozen=True)
class VideoQuery(ScopeQuery):
    frame: str | None = None
    offset: str | None = None
    quality: str | None = None
    edits: str | None = None
    playback: str | None = None


@dataclass(frozen=True)
class OutputProfileQuery(ScopeQuery):
    digest: str | None = None
    revision: str | None = None


@dataclass(frozen=True)
class ImageScopeQuery:
    scope: str

    def __post_init__(self) -> None:
        if (
            not self.scope
            or self.scope != self.scope.strip()
            or any(character.isspace() for character in self.scope)
        ):
            raise ValueError("exactly one non-empty whitespace-free scope is required")


@dataclass(frozen=True)
class RenderBody:
    selector: str = field(default="composite", metadata={"reject_null": True})
    profile: str = field(default=RENDER_PROFILE, metadata={"reject_null": True})


@dataclass(frozen=True)
class AccessBody:
    scope: str
    digests: list[str]

    def __post_init__(self) -> None:
        if len(self.digests) > 256 or len(set(self.digests)) != len(self.digests):
            raise ValueError("digests must contain at most 256 unique digests")
        if any(not trash_key(d) and (len(d) != 71 or not is_digest(d)) for d in self.digests):
            raise ValueError("expected canonical blake3 digests or Trash media keys")


@dataclass(frozen=True)
class CreateRecordBody:
    scope: str
    digest: str
    name: str = field(default="", metadata={"reject_null": True})
    media_type: str = field(default="", metadata={"reject_null": True})
    folder: str = field(default="", metadata={"reject_null": True})
    labels: list[str] = field(default_factory=list[str], metadata={"reject_null": True})
    project: str | None = field(default=None, metadata={"reject_null": True})


@dataclass(frozen=True)
class UpdateRecordBody:
    scope: str
    revision: int
    digest: str | None = None
    name: str | None = None
    media_type: str | None = None
    folder: str | None = None
    labels: list[str] | None = None
    project: str | None = field(default=None, metadata={"reject_null": True})


@record_routes.post(
    "/api/library", audience={"frontend"}, capability="assets:write", body=CreateRecordBody
)
async def create(request: web.Request, *, body: CreateRecordBody) -> web.Response:
    from ..library import handle_library_create

    return await handle_library_create(request, body)


@record_routes.get(
    "/api/library/{recordId}",
    audience={"frontend"},
    capability="assets:read",
    params=RecordParams,
    query=ScopeQuery,
)
async def get(request: web.Request, *, params: RecordParams, query: ScopeQuery) -> web.Response:
    from ..library import handle_library_get

    return await handle_library_get(request, params, query)


@record_routes.patch(
    "/api/library/{recordId}",
    audience={"frontend"},
    capability="assets:write",
    params=RecordParams,
    body=UpdateRecordBody,
)
async def update(
    request: web.Request, *, params: RecordParams, body: UpdateRecordBody
) -> web.Response:
    from ..library import handle_library_update

    return await handle_library_update(request, params, body)


@record_routes.delete(
    "/api/library/{recordId}",
    audience={"frontend"},
    capability="assets:write",
    params=RecordParams,
    query=ScopeQuery,
)
async def delete(request: web.Request, *, params: RecordParams, query: ScopeQuery) -> web.Response:
    from ..library import handle_library_delete

    return await handle_library_delete(request, params, query)


@record_routes.get(
    "/api/library/result-offers/{token}",
    audience={"frontend"},
    capability="assets:read",
    params=OfferParams,
    query=ScopeQuery,
)
async def result_offer(
    request: web.Request, *, params: OfferParams, query: ScopeQuery
) -> web.Response:
    from ..library import handle_result_asset_offer

    return await handle_result_asset_offer(request, params, query)


@record_routes.get(
    "/api/library/terminal-results/{jobRef}",
    audience={"frontend"},
    capability="assets:read",
    params=ResultParams,
    query=ScopeQuery,
)
async def terminal_result(
    request: web.Request, *, params: ResultParams, query: ScopeQuery
) -> web.Response:
    from ..library import handle_terminal_result

    return await handle_terminal_result(request, params, query)


@routes.post(
    "/api/assets",
    audience={"frontend"},
    capability="assets:write",
    query=UploadQuery,
    body=StreamBody,
    strict=True,
)
async def upload(request: web.Request, *, query: UploadQuery, body: StreamBody) -> web.Response:
    from ..library import handle_upload

    return await handle_upload(request, query, body)


@routes.post(
    "/api/assets/transfers",
    audience={"peer"},
    capability="assets:write",
    query=UploadQuery,
    body=StreamBody,
    strict=True,
)
async def transfer(request: web.Request, *, query: UploadQuery, body: StreamBody) -> web.Response:
    from ..library import handle_transfer_upload

    return await handle_transfer_upload(request, query, body)


@routes.post(
    "/api/assets/media",
    audience={"frontend"},
    capability="assets:write",
    query=UploadQuery,
    body=StreamBody,
    strict=True,
)
async def upload_media(
    request: web.Request, *, query: UploadQuery, body: StreamBody
) -> web.Response:
    from ..library import handle_media_upload

    return await handle_media_upload(request, query, body)


@routes.post(
    "/api/assets/latent",
    audience={"frontend"},
    capability="assets:write",
    query=UploadQuery,
    body=StreamBody,
    strict=True,
)
async def upload_latent(
    request: web.Request, *, query: UploadQuery, body: StreamBody
) -> web.Response:
    from ..library import handle_latent_upload

    return await handle_latent_upload(request, query, body)


@routes.get(
    "/api/assets/upload-limits", audience={"frontend", "operator"}, capability="assets:read"
)
async def upload_limits(request: web.Request) -> web.Response:
    from ..library import handle_upload_limits

    return await handle_upload_limits(request)


@routes.get(
    "/api/assets/catalog",
    audience={"frontend"},
    capability="assets:read",
    query=CatalogQuery,
    strict="query",
)
async def catalog(request: web.Request, *, query: CatalogQuery) -> web.Response:
    from ..library import handle_asset_catalog

    return await handle_asset_catalog(request, query)


@routes.post(
    "/api/assets/access",
    audience={"frontend"},
    capability="assets:read",
    body=AccessBody,
    strict=True,
)
async def access(request: web.Request, *, body: AccessBody) -> web.Response:
    from ..library import handle_asset_access

    return await handle_asset_access(request, body)


@routes.get(
    "/api/assets/local/{binding}",
    audience={"frontend"},
    capability="assets:read",
    params=BindingParams,
    query=ScopeQuery,
    strict="query",
)
async def local(
    request: web.Request, *, params: BindingParams, query: ScopeQuery
) -> web.StreamResponse:
    from ..library import handle_local_asset_get

    return await handle_local_asset_get(request, params, query)


@routes.get(
    "/api/assets/{digest}",
    audience={"frontend"},
    capability="assets:read",
    params=DigestParams,
    query=ScopeQuery,
)
async def bytes(
    request: web.Request, *, params: DigestParams, query: ScopeQuery
) -> web.StreamResponse:
    from ..library import handle_asset_get

    return await handle_asset_get(request, params, query)


@routes.get(
    "/api/assets/{digest}/thumbnail",
    audience={"frontend"},
    capability="assets:read",
    params=DigestParams,
    query=ThumbnailQuery,
    strict="query",
)
async def thumbnail(
    request: web.Request, *, params: DigestParams, query: ThumbnailQuery
) -> web.Response:
    from ..library import handle_asset_thumbnail

    return await handle_asset_thumbnail(request, params, query)


@routes.get(
    "/api/assets/{digest}/preview",
    audience={"frontend"},
    capability="assets:read",
    params=DigestParams,
    query=ThumbnailQuery,
    strict="query",
)
async def preview(
    request: web.Request, *, params: DigestParams, query: ThumbnailQuery
) -> web.Response:
    from ..library import handle_asset_thumbnail

    return await handle_asset_thumbnail(request, params, query)


@routes.get(
    "/api/assets/{digest}/metadata",
    audience={"frontend"},
    capability="assets:read",
    params=DigestParams,
    query=ScopeQuery,
)
async def metadata(
    request: web.Request, *, params: DigestParams, query: ScopeQuery
) -> web.Response:
    from ..library import handle_asset_metadata

    return await handle_asset_metadata(request, params, query)


@routes.get(
    "/api/assets/{digest}/video",
    audience={"frontend"},
    capability="assets:read",
    params=DigestParams,
    query=VideoQuery,
    strict="query",
)
async def video(
    request: web.Request, *, params: DigestParams, query: VideoQuery
) -> web.StreamResponse:
    from ..library import handle_asset_video

    return await handle_asset_video(request, params, query)


@routes.get(
    "/api/output-profiles/model",
    audience={"frontend"},
    capability="assets:read",
    query=OutputProfileQuery,
)
async def model_output_profile(request: web.Request, *, query: OutputProfileQuery) -> web.Response:
    from ..library import handle_model_output_profile

    return await handle_model_output_profile(request, query)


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


@routes.get(
    "/api/assets/{digest}/dependencies",
    audience={"frontend"},
    capability="assets:read",
    params=DigestParams,
    query=ScopeQuery,
)
async def dependencies(
    request: web.Request, *, params: DigestParams, query: ScopeQuery
) -> web.Response:
    from ..image_document import handle_dependencies

    return await handle_dependencies(request, params, query)


@routes.post(
    "/api/assets/{digest}/render",
    audience={"frontend"},
    capability="assets:write",
    params=DigestParams,
    query=ImageScopeQuery,
    body=RenderBody,
    strict=True,
)
async def render(
    request: web.Request, *, params: DigestParams, query: ImageScopeQuery, body: RenderBody
) -> web.Response:
    from ..image_document import handle_render

    return await handle_render(request, params, query, body)


@selection_routes.get(
    "/api/assets/selections", audience={"frontend"}, capability="assets:read", query=SelectionQuery
)
async def selections(request: web.Request, *, query: SelectionQuery) -> web.Response:
    from ..app import handle_asset_selections

    return await handle_asset_selections(request, query)


@export_routes.get(
    "/assets/{digest}",
    audience={"worker"},
    capability="assets:read",
    params=DigestParams,
    query=ScopeQuery,
)
async def export(
    request: web.Request, *, params: DigestParams, query: ScopeQuery
) -> web.StreamResponse:
    from ..app import handle_asset_bytes

    return await handle_asset_bytes(request, params, query)
