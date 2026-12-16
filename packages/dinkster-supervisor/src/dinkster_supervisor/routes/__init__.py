"""The supervisor's declared HTTP routes, one module per area.

``SUPERVISOR_ROUTES`` is the route catalog's source for the supervisor
listener, beside the engine's ``dinkster_server.routes.ENGINE_ROUTES``;
tools/gen_http_routes.py writes both to dinkster_protocol/http_routes.json.
Each supervisor program installs only the groups it answers.
"""

from __future__ import annotations

from dinkster_store.http_endpoints import Routes

from . import folders, home, installations, setup, station, supervisor

SUPERVISOR_ROUTES: tuple[Routes, ...] = (
    supervisor.status_routes,
    supervisor.engine_routes,
    supervisor.shutdown_routes,
    station.routes,
    home.routes,
    folders.routes,
    installations.routes,
    setup.routes,
)
