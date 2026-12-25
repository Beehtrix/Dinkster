"""The engine's active project environment; Home has no active environment."""

from aiohttp import web
from dinkster_store.http_endpoints import Routes

from ..projects import ACTIVE_ENVIRONMENT_KEY

environment_routes = Routes("projectEnvironment")


@environment_routes.get("/api/environment", audience={"frontend"}, capability="assets:read")
async def active(request: web.Request) -> web.Response:
    return web.json_response({"environment": request.app.get(ACTIVE_ENVIRONMENT_KEY)})
