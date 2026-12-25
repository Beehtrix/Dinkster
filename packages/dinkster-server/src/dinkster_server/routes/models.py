"""Model settings, provider access, licenses and consented downloads."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_store.http_endpoints import JsonBody, Routes

settings_routes = Routes("models", error_headers={"Cache-Control": "no-store"})
license_routes = Routes("models", error_headers={"Cache-Control": "no-store"})
download_routes = Routes("models", error_headers={"Cache-Control": "no-store"})

provider_routes = Routes(
    "models", error_headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
)
provider_callback_routes = Routes("models")


@dataclass(frozen=True)
class ModelScopeQuery:
    scope: str | None = None


@dataclass(frozen=True)
class ProviderSignInBody:
    method: str


@dataclass(frozen=True)
class ProviderSignInParams:
    flow_id: str


@dataclass(frozen=True)
class ProviderCallbackQuery:
    # The browser must get a helpful HTML page for absent or repeated fields.
    state: list[str] | None = None
    code: list[str] | None = None


@dataclass(frozen=True)
class ProviderSignInControls:
    start: Callable[[web.Request, ModelScopeQuery, ProviderSignInBody], Awaitable[web.Response]]
    poll: Callable[[web.Request, ProviderSignInParams, ModelScopeQuery], Awaitable[web.Response]]
    cancel: Callable[[web.Request, ProviderSignInParams, ModelScopeQuery], Awaitable[web.Response]]
    callback: Callable[[ProviderCallbackQuery], Awaitable[web.Response]] | None = None


PROVIDER_SIGN_IN_KEY: web.AppKey[ProviderSignInControls] = web.AppKey("provider_sign_in_controls")


@provider_routes.post(
    "/api/models/providers/huggingface/sign-in",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    query=ModelScopeQuery,
    body=ProviderSignInBody,
)
async def start_provider_sign_in(
    request: web.Request, *, query: ModelScopeQuery, body: ProviderSignInBody
) -> web.Response:
    return await request.app[PROVIDER_SIGN_IN_KEY].start(request, query, body)


@provider_routes.post(
    "/api/models/providers/huggingface/sign-in/{flowId}",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    params=ProviderSignInParams,
    query=ModelScopeQuery,
)
async def poll_provider_sign_in(
    request: web.Request, *, params: ProviderSignInParams, query: ModelScopeQuery
) -> web.Response:
    return await request.app[PROVIDER_SIGN_IN_KEY].poll(request, params, query)


@provider_routes.delete(
    "/api/models/providers/huggingface/sign-in/{flowId}",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    params=ProviderSignInParams,
    query=ModelScopeQuery,
)
async def cancel_provider_sign_in(
    request: web.Request, *, params: ProviderSignInParams, query: ModelScopeQuery
) -> web.Response:
    return await request.app[PROVIDER_SIGN_IN_KEY].cancel(request, params, query)


@provider_callback_routes.get(
    "/oauth/callback/huggingface",
    audience={"external"},
    capability=None,
    query=ProviderCallbackQuery,
)
async def provider_callback(request: web.Request, *, query: ProviderCallbackQuery) -> web.Response:
    callback = request.app[PROVIDER_SIGN_IN_KEY].callback
    assert callback is not None  # Only per-flow listeners install this route.
    return await callback(query)


@dataclass(frozen=True)
class ModelProjectQuery:
    project: str = "default"


@dataclass(frozen=True)
class ModelChildrenQuery:
    revision: list[str]
    project: list[str] = field(default_factory=lambda: ["default"])

    def __post_init__(self) -> None:
        if len(self.revision) != 1 or len(self.project) != 1:
            raise ValueError("expected one project and settings revision")


@dataclass(frozen=True)
class ModelLocationParams:
    location: str


@dataclass(frozen=True)
class ModelProjectParams:
    project: str


@dataclass(frozen=True)
class ModelLocationProjectParams:
    location: str
    project: str


@dataclass(frozen=True)
class ModelInspectBody:
    path: str


@dataclass(frozen=True)
class ModelSettingsBody:
    settings: JsonBody
    revision: str


@dataclass(frozen=True)
class ModelProjectBody:
    enabled: bool


@dataclass(frozen=True)
class ModelHiddenBody:
    asset: JsonBody
    kind: str

    def __post_init__(self) -> None:
        if not self.kind.startswith("model/"):
            raise ValueError("expected model asset and kind")


@dataclass(frozen=True)
class ModelUnhideQuery:
    identity: str


@dataclass(frozen=True)
class ModelSettingsControls:
    get: Callable[[web.Request, ModelProjectQuery], Awaitable[web.Response]]
    put: Callable[[web.Request, ModelProjectQuery, ModelSettingsBody], Awaitable[web.Response]]
    children: Callable[
        [web.Request, ModelLocationParams, ModelChildrenQuery], Awaitable[web.Response]
    ]
    inspect: Callable[[web.Request, ModelInspectBody], Awaitable[web.Response]]
    project: Callable[
        [web.Request, ModelLocationProjectParams, ModelProjectBody], Awaitable[web.Response]
    ]
    hide: Callable[[web.Request, ModelProjectParams, ModelHiddenBody], Awaitable[web.Response]]
    unhide: Callable[[web.Request, ModelProjectParams, ModelUnhideQuery], Awaitable[web.Response]]


MODEL_SETTINGS_KEY: web.AppKey[ModelSettingsControls] = web.AppKey("model_settings_controls")


@settings_routes.get(
    "/api/models/settings",
    audience={"frontend", "operator"},
    capability="settings:read",
    operator=True,
    query=ModelProjectQuery,
)
async def settings(request: web.Request, *, query: ModelProjectQuery) -> web.Response:
    return await request.app[MODEL_SETTINGS_KEY].get(request, query)


@settings_routes.put(
    "/api/models/settings",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    query=ModelProjectQuery,
    body=ModelSettingsBody,
)
async def save_settings(
    request: web.Request, *, query: ModelProjectQuery, body: ModelSettingsBody
) -> web.Response:
    return await request.app[MODEL_SETTINGS_KEY].put(request, query, body)


@settings_routes.get(
    "/api/models/locations/{location}/children",
    audience={"frontend"},
    capability="settings:read",
    operator=True,
    params=ModelLocationParams,
    query=ModelChildrenQuery,
)
async def location_children(
    request: web.Request, *, params: ModelLocationParams, query: ModelChildrenQuery
) -> web.Response:
    return await request.app[MODEL_SETTINGS_KEY].children(request, params, query)


@settings_routes.post(
    "/api/models/inspect",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    body=ModelInspectBody,
)
async def inspect_location(request: web.Request, *, body: ModelInspectBody) -> web.Response:
    return await request.app[MODEL_SETTINGS_KEY].inspect(request, body)


@settings_routes.put(
    "/api/models/locations/{location}/projects/{project}",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    params=ModelLocationProjectParams,
    body=ModelProjectBody,
)
async def project_location(
    request: web.Request, *, params: ModelLocationProjectParams, body: ModelProjectBody
) -> web.Response:
    return await request.app[MODEL_SETTINGS_KEY].project(request, params, body)


@settings_routes.put(
    "/api/models/hidden/{project}",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    params=ModelProjectParams,
    body=ModelHiddenBody,
)
async def hide_model(
    request: web.Request, *, params: ModelProjectParams, body: ModelHiddenBody
) -> web.Response:
    return await request.app[MODEL_SETTINGS_KEY].hide(request, params, body)


@settings_routes.delete(
    "/api/models/hidden/{project}",
    audience={"frontend", "operator"},
    capability="settings:write",
    operator=True,
    params=ModelProjectParams,
    query=ModelUnhideQuery,
)
async def unhide_model(
    request: web.Request, *, params: ModelProjectParams, query: ModelUnhideQuery
) -> web.Response:
    return await request.app[MODEL_SETTINGS_KEY].unhide(request, params, query)


@dataclass(frozen=True)
class ModelSelection:
    name: str
    kind: str

    def __post_init__(self) -> None:
        if not self.kind.startswith("model/"):
            raise ValueError("expected model name and kind")


@dataclass(frozen=True)
class ModelReviewBody:
    models: list[ModelSelection]
    project: str
    scope: str | None = field(metadata={"required": True})

    def __post_init__(self) -> None:
        if not 1 <= len(self.models) <= 256:
            raise ValueError("expected 1 to 256 models")


@dataclass(frozen=True)
class ModelLicenseBody:
    rules: JsonBody
    revision: int


@dataclass(frozen=True)
class ModelLicenseControls:
    get: Callable[[web.Request], Awaitable[web.Response]]
    put: Callable[[web.Request, ModelLicenseBody], Awaitable[web.Response]]
    review: Callable[[web.Request, ModelReviewBody], Awaitable[web.Response]]


MODEL_LICENSE_KEY: web.AppKey[ModelLicenseControls] = web.AppKey("model_license_controls")


@license_routes.get(
    "/api/models/licenses", audience={"frontend"}, capability="settings:read", operator=True
)
async def licenses(request: web.Request) -> web.Response:
    return await request.app[MODEL_LICENSE_KEY].get(request)


@license_routes.put(
    "/api/models/licenses",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    body=ModelLicenseBody,
)
async def save_licenses(request: web.Request, *, body: ModelLicenseBody) -> web.Response:
    return await request.app[MODEL_LICENSE_KEY].put(request, body)


@license_routes.post(
    "/api/models/licenses/review",
    audience={"frontend"},
    capability="assets:read",
    body=ModelReviewBody,
)
async def review_licenses(request: web.Request, *, body: ModelReviewBody) -> web.Response:
    return await request.app[MODEL_LICENSE_KEY].review(request, body)


@dataclass(frozen=True)
class ModelCredentialBody:
    token: str

    def __post_init__(self) -> None:
        if not 1 <= len(self.token) <= 8192 or any(
            not 33 <= ord(character) <= 126 for character in self.token
        ):
            raise ValueError("expected a provider token")


@dataclass(frozen=True)
class ModelDownloadPlanBody:
    name: str
    kind: str
    project: str
    scope: str | None = field(metadata={"required": True})
    source: str | None = None
    asset: JsonBody | None = None
    location: str | None = None


@dataclass(frozen=True)
class ModelDownloadStartBody:
    plan_id: str
    consent: bool

    def __post_init__(self) -> None:
        if not self.consent:
            raise ValueError("expected planId and explicit consent")


@dataclass(frozen=True)
class ModelDownloadParams:
    job_id: str


@dataclass(frozen=True)
class ModelDownloadControls:
    credentials: Callable[[web.Request, ModelScopeQuery], Awaitable[web.Response]]
    save_credentials: Callable[
        [web.Request, ModelScopeQuery, ModelCredentialBody], Awaitable[web.Response]
    ]
    clear_credentials: Callable[[web.Request, ModelScopeQuery], Awaitable[web.Response]]
    presence: Callable[[web.Request, ModelReviewBody], Awaitable[web.Response]]
    plan: Callable[[web.Request, ModelDownloadPlanBody], Awaitable[web.Response]]
    start: Callable[[web.Request, ModelScopeQuery, ModelDownloadStartBody], Awaitable[web.Response]]
    jobs: Callable[[web.Request, ModelScopeQuery], Awaitable[web.Response]]
    job: Callable[[web.Request, ModelDownloadParams, ModelScopeQuery], Awaitable[web.Response]]
    cancel: Callable[[web.Request, ModelDownloadParams, ModelScopeQuery], Awaitable[web.Response]]


MODEL_DOWNLOAD_KEY: web.AppKey[ModelDownloadControls] = web.AppKey("model_download_controls")


@download_routes.get(
    "/api/models/providers/huggingface",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    query=ModelScopeQuery,
)
async def provider_credentials(request: web.Request, *, query: ModelScopeQuery) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].credentials(request, query)


@download_routes.put(
    "/api/models/providers/huggingface",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    query=ModelScopeQuery,
    body=ModelCredentialBody,
)
async def save_provider_credentials(
    request: web.Request, *, query: ModelScopeQuery, body: ModelCredentialBody
) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].save_credentials(request, query, body)


@download_routes.delete(
    "/api/models/providers/huggingface",
    person_only=True,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    query=ModelScopeQuery,
)
async def clear_provider_credentials(
    request: web.Request, *, query: ModelScopeQuery
) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].clear_credentials(request, query)


@download_routes.post(
    "/api/models/presence",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    body=ModelReviewBody,
)
async def model_presence(request: web.Request, *, body: ModelReviewBody) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].presence(request, body)


@download_routes.post(
    "/api/models/downloads/plan",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    body=ModelDownloadPlanBody,
)
async def plan_download(request: web.Request, *, body: ModelDownloadPlanBody) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].plan(request, body)


@download_routes.post(
    "/api/models/downloads/start",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    query=ModelScopeQuery,
    body=ModelDownloadStartBody,
)
async def start_download(
    request: web.Request, *, query: ModelScopeQuery, body: ModelDownloadStartBody
) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].start(request, query, body)


@download_routes.get(
    "/api/models/downloads",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    query=ModelScopeQuery,
)
async def downloads(request: web.Request, *, query: ModelScopeQuery) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].jobs(request, query)


@download_routes.get(
    "/api/models/downloads/{jobId}",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    params=ModelDownloadParams,
    query=ModelScopeQuery,
)
async def download_job(
    request: web.Request, *, params: ModelDownloadParams, query: ModelScopeQuery
) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].job(request, params, query)


@download_routes.delete(
    "/api/models/downloads/{jobId}",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    params=ModelDownloadParams,
    query=ModelScopeQuery,
)
async def cancel_download(
    request: web.Request, *, params: ModelDownloadParams, query: ModelScopeQuery
) -> web.Response:
    return await request.app[MODEL_DOWNLOAD_KEY].cancel(request, params, query)
