"""Filesystem grants, project folder selection and native file import."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_store.http_endpoints import Routes

routes = Routes("mounts", error_headers={"Cache-Control": "no-store"})


@dataclass(frozen=True)
class MountParams:
    mount_id: str


@dataclass(frozen=True)
class ProjectParams:
    project: str


@dataclass(frozen=True)
class ProjectQuery:
    project: str = "default"


@dataclass(frozen=True)
class LocationsQuery:
    project: str = "default"
    scope: str | None = None
    digest: str | None = None


@dataclass(frozen=True)
class LocationsBody:
    digests: list[str]
    scope: str | None = None
    project: str = "default"

    def __post_init__(self) -> None:
        if len(self.digests) > 500:
            raise ValueError("digests must be a list of at most 500 strings")


@dataclass(frozen=True)
class FolderQuery:
    project: str = "default"
    path: str = ""


@dataclass(frozen=True)
class EntriesQuery:
    project: str = "default"
    mount: list[str] = field(default_factory=list[str])
    q: str = ""
    kind: str = ""
    accept: list[str] = field(default_factory=list[str])
    exclude_models: bool = False
    sort: str = "path"
    path: str = ""
    recursive: bool = True
    limit: int = 100
    cursor: str | None = None
    folders: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= 500:
            raise ValueError("limit must be in 1..500")
        if self.sort not in ("path", "name", "newest"):
            raise ValueError("sort must be path, name or newest")


@dataclass(frozen=True)
class PlaceCountQuery:
    accept: list[str] = field(metadata={"required": True})
    at_most: int = field(metadata={"required": True})
    project: str = "default"
    path: str = ""
    recursive: bool = False

    def __post_init__(self) -> None:
        if not self.accept or any(not media_type for media_type in self.accept):
            raise ValueError("accept must name at least one media type")
        if not 0 <= self.at_most <= 1_000_000:
            raise ValueError("atMost must be in 0..1000000")


@dataclass(frozen=True)
class ResolvePathBody:
    path: str
    project: str
    scope: str


@dataclass(frozen=True)
class ImportFileBody:
    path: str
    media_type: str


@dataclass(frozen=True)
class ImportFileQuery:
    scope: str
    name: str
    kind: str | None = None
    project: str | None = None
    mount: str | None = None
    folder: str | None = None


@dataclass(frozen=True)
class AddMountBody:
    id: str
    path: str
    mode: str = "read"
    priority: int = 0
    kind: str = ""
    project: str = "default"
    shared: bool = False


@dataclass(frozen=True)
class AccessBody:
    mode: str
    revision: str

    def __post_init__(self) -> None:
        if self.mode not in ("read", "readwrite"):
            raise ValueError("mode must be read or readwrite")


@dataclass(frozen=True)
class RemoveFolderQuery:
    revision: int
    confirmation: str | None = None


@dataclass(frozen=True)
class ForgetFolderBody:
    revision: int
    location: str | None = None


@dataclass(frozen=True)
class OutputBody:
    id: str


@dataclass(frozen=True)
class ProjectBody:
    mounts: list[str]
    output_mount: str | None = field(metadata={"required": True})
    input_mount: str | None = None


@dataclass(frozen=True)
class MountControls:
    list: Callable[[web.Request, ProjectQuery], Awaitable[web.Response]]
    locations: Callable[[web.Request, LocationsQuery], Awaitable[web.Response]]
    batch_locations: Callable[[web.Request, LocationsBody], Awaitable[web.Response]]
    entries: Callable[[web.Request, EntriesQuery, str | None], Awaitable[web.Response]]
    place_count: Callable[[web.Request, MountParams, PlaceCountQuery], Awaitable[web.Response]]
    resolve_path: Callable[[web.Request, ResolvePathBody], Awaitable[web.Response]]
    import_file: Callable[
        [web.Request, ImportFileQuery, ImportFileBody], Awaitable[web.StreamResponse]
    ]
    folder: Callable[[web.Request, MountParams, FolderQuery], Awaitable[web.Response]]
    output: Callable[[web.Request, OutputBody], Awaitable[web.Response]]
    project: Callable[[web.Request, ProjectParams, ProjectBody], Awaitable[web.Response]]
    access: Callable[[web.Request, MountParams, ProjectQuery, AccessBody], Awaitable[web.Response]]
    removal: Callable[
        [web.Request, str | None, RemoveFolderQuery | ForgetFolderBody | None],
        Awaitable[web.Response],
    ]
    retry: Callable[[web.Request, MountParams], Awaitable[web.Response]]
    add: Callable[[web.Request, AddMountBody], Awaitable[web.Response]]
    remove: Callable[[web.Request, MountParams], Awaitable[web.Response]]


MOUNT_CONTROLS_KEY: web.AppKey[MountControls] = web.AppKey("mount_controls")


@routes.get(
    "/api/mounts", audience={"frontend", "operator"}, capability="assets:read", query=ProjectQuery
)
async def list_mounts(request: web.Request, *, query: ProjectQuery) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].list(request, query)


@routes.get("/api/mounts/removal", audience={"frontend"}, capability="assets:read", operator=True)
async def removals(request: web.Request) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].removal(request, None, None)


@routes.get(
    "/api/mounts/locations",
    audience={"frontend", "operator"},
    capability="assets:read",
    operator=True,
    query=LocationsQuery,
    strict=True,
)
async def locations(request: web.Request, *, query: LocationsQuery) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].locations(request, query)


@routes.post(
    "/api/mounts/locations",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    body=LocationsBody,
    strict=True,
)
async def batch_locations(request: web.Request, *, body: LocationsBody) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].batch_locations(request, body)


@routes.get(
    "/api/mounts/entries", audience={"frontend"}, capability="assets:read", query=EntriesQuery
)
async def entries(request: web.Request, *, query: EntriesQuery) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].entries(request, query, None)


@routes.post(
    "/api/mounts/resolve-path",
    audience={"frontend", "operator"},
    capability="assets:read",
    operator=True,
    body=ResolvePathBody,
    strict=True,
)
async def resolve_path(request: web.Request, *, body: ResolvePathBody) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].resolve_path(request, body)


@routes.post(
    "/api/mounts/import-file",
    audience={"operator"},
    capability="assets:write",
    operator=True,
    query=ImportFileQuery,
    body=ImportFileBody,
    strict=True,
)
async def import_file(
    request: web.Request, *, query: ImportFileQuery, body: ImportFileBody
) -> web.StreamResponse:
    return await request.app[MOUNT_CONTROLS_KEY].import_file(request, query, body)


@routes.get(
    "/api/mounts/{mountId}/list",
    audience={"frontend"},
    capability="assets:read",
    params=MountParams,
    query=FolderQuery,
)
async def folder(request: web.Request, *, params: MountParams, query: FolderQuery) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].folder(request, params, query)


@routes.get(
    "/api/mounts/{mountId}/entries",
    audience={"frontend", "operator"},
    capability="assets:read",
    params=MountParams,
    query=EntriesQuery,
)
async def mount_entries(
    request: web.Request, *, params: MountParams, query: EntriesQuery
) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].entries(request, query, params.mount_id)


@routes.get(
    "/api/mounts/{mountId}/place-count",
    audience={"frontend"},
    capability="assets:read",
    params=MountParams,
    query=PlaceCountQuery,
    strict=True,
)
async def place_count(
    request: web.Request, *, params: MountParams, query: PlaceCountQuery
) -> web.Response:
    """How many files of the accepted media types a place holds, up to ``atMost``."""
    return await request.app[MOUNT_CONTROLS_KEY].place_count(request, params, query)


@routes.put(
    "/api/mounts/output",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    body=OutputBody,
)
async def output(request: web.Request, *, body: OutputBody) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].output(request, body)


@routes.put(
    "/api/mounts/projects/{project}",
    audience={"frontend", "operator"},
    capability="assets:write",
    operator=True,
    params=ProjectParams,
    body=ProjectBody,
    strict=True,
)
async def project(
    request: web.Request, *, params: ProjectParams, body: ProjectBody
) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].project(request, params, body)


@routes.put(
    "/api/mounts/{mountId}/access",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    params=MountParams,
    query=ProjectQuery,
    body=AccessBody,
    strict=True,
)
async def access(
    request: web.Request, *, params: MountParams, query: ProjectQuery, body: AccessBody
) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].access(request, params, query, body)


@routes.get(
    "/api/mounts/{mountId}/removal",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    params=MountParams,
)
async def removal(request: web.Request, *, params: MountParams) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].removal(request, params.mount_id, None)


@routes.delete(
    "/api/mounts/{mountId}/removal",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    params=MountParams,
    query=RemoveFolderQuery,
    strict=True,
)
async def delete_folder(
    request: web.Request, *, params: MountParams, query: RemoveFolderQuery
) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].removal(request, params.mount_id, query)


@routes.post(
    "/api/mounts/{mountId}/removal",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    params=MountParams,
    body=ForgetFolderBody,
    strict=True,
)
async def forget_folder(
    request: web.Request, *, params: MountParams, body: ForgetFolderBody
) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].removal(request, params.mount_id, body)


@routes.post(
    "/api/mounts/{mountId}/retry",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    params=MountParams,
)
async def retry(request: web.Request, *, params: MountParams) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].retry(request, params)


@routes.post(
    "/api/mounts",
    audience={"frontend", "operator"},
    capability="assets:write",
    operator=True,
    body=AddMountBody,
)
async def add(request: web.Request, *, body: AddMountBody) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].add(request, body)


@routes.delete(
    "/api/mounts/{mountId}",
    audience={"frontend", "operator"},
    capability="assets:write",
    operator=True,
    params=MountParams,
)
async def remove(request: web.Request, *, params: MountParams) -> web.Response:
    return await request.app[MOUNT_CONTROLS_KEY].remove(request, params)
