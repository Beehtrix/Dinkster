"""The engine's declared HTTP routes, one module per area.

``ENGINE_ROUTES`` is the route catalog's source: tools/gen_http_routes.py
writes it to dinkster_protocol/http_routes.json, which the frontend's
client check reads. A group declared here but installed only under a
condition (such as cache export) is still listed. Collaboration sessions
declare theirs in dinkster_collab.routes, a package folded beside the
engine; the generator lists them with these.
"""

from __future__ import annotations

from dinkster_shared_routes.library import availability_routes
from dinkster_shared_routes.library import routes as library_browse_routes
from dinkster_shared_routes.projects import routes as project_routes
from dinkster_store.http_endpoints import Routes

from . import (
    assets,
    catalog,
    execution,
    federated_assets,
    generation,
    health,
    identity,
    local_uploads,
    memory,
    models,
    mounts,
    pack_extensions,
    packs,
    resolver,
    runtime_settings,
    storage_cleanup,
    training,
    trash,
)
from . import (
    projects as project_environment,
)

ENGINE_ROUTES: tuple[Routes, ...] = (
    availability_routes,
    assets.routes,
    assets.record_routes,
    assets.selection_routes,
    assets.export_routes,
    trash.routes,
    catalog.routes,
    catalog.choice_routes,
    catalog.template_routes,
    catalog.standalone_folder_routes,
    execution.routes,
    execution.history_routes,
    execution.journal_routes,
    execution.plan_routes,
    federated_assets.routes,
    generation.routes,
    health.routes,
    identity.auth_routes,
    identity.principal_routes,
    identity.secret_routes,
    identity.machine_routes,
    identity.account_routes,
    local_uploads.routes,
    memory.routes,
    memory.cache_exchange,
    models.settings_routes,
    models.license_routes,
    models.download_routes,
    models.provider_routes,
    models.provider_callback_routes,
    mounts.routes,
    pack_extensions.lookup_routes,
    pack_extensions.function_routes,
    pack_extensions.routes,
    packs.routes,
    packs.install_routes_group,
    packs.activation_routes,
    packs.reload_routes,
    project_environment.environment_routes,
    project_routes,
    library_browse_routes,
    resolver.routes,
    resolver.guess_routes,
    runtime_settings.routes,
    runtime_settings.security_routes,
    storage_cleanup.routes,
    training.routes,
)

# This listener is direct loopback only, separate from the engine's HTTP address.
LOCAL_UPLOAD_ROUTES: tuple[Routes, ...] = (local_uploads.proof_routes,)
