"""Project requests use the tools-selected library helper, not a record file."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

from aiohttp import web
from dinkster_assets import AssetError, AssetRef, LibraryRecord
from dinkster_library import AsyncLibraryClient, LibraryClient, LibraryError
from dinkster_library.client import MAX_MESSAGE

from .library import json_body

PROJECTS_KEY: web.AppKey[AsyncLibraryClient] = web.AppKey("library_helper", AsyncLibraryClient)
ACTIVE_ENVIRONMENT_KEY: web.AppKey[dict[str, str] | None] = web.AppKey("active_environment")
INSTALLATION_ENVIRONMENTS_KEY: web.AppKey[frozenset[str]] = web.AppKey("installation_environments")
_DELETING_PROJECTS_KEY: web.AppKey[set[str]] = web.AppKey("deleting_projects")


class ProjectSessions(Protocol):
    def count(self, identifier: str) -> int: ...

    async def close(self, identifier: str) -> None: ...

    async def prune(self) -> None: ...


PROJECT_SESSIONS_KEY: web.AppKey[ProjectSessions] = web.AppKey("project_sessions")


def project_is_deleting(app: web.Application, identifier: object) -> bool:
    return isinstance(identifier, str) and identifier in app.get(_DELETING_PROJECTS_KEY, set[str]())


class ProjectEnvironmentError(ValueError):
    """The project must be opened on its assigned installation before running."""


async def project_for_run(
    app: web.Application, identifier: str, *, project_uid: str | None
) -> dict[str, object] | None:
    client = app.get(PROJECTS_KEY)
    if client is None:
        return None
    result = await client.call("projects.get", id=identifier)
    project = cast("dict[str, object] | None", result["project"])
    if (
        project is None
        or project["deleted"]
        or project["uid"] != project_uid
        or project_is_deleting(app, identifier)
    ):
        raise ValueError("project is unavailable")
    previous = cast("dict[str, object] | None", project["environment"])
    environment = app.get(ACTIVE_ENVIRONMENT_KEY)
    if environment is None:
        if previous is not None:
            raise ValueError("this engine cannot identify the project's environment")
        return project
    if (
        previous is not None
        and previous["id"] != environment["id"]
        and previous["id"] not in app.get(INSTALLATION_ENVIRONMENTS_KEY, frozenset[str]())
    ):
        raise ProjectEnvironmentError(
            f'Project "{project["name"]}" runs on another installation. '
            "Open it from Projects to run it there."
        )
    return project


async def record_project_run(
    app: web.Application, identifier: str, started_at: float, *, project_uid: str | None
) -> None:
    if project_is_deleting(app, identifier):
        return
    while (project := await project_for_run(app, identifier, project_uid=project_uid)) is not None:
        environment = app[ACTIVE_ENVIRONMENT_KEY]
        if environment is None:
            return
        previous = cast("dict[str, object] | None", project["environment"])
        last_run = datetime.fromtimestamp(started_at, UTC)
        if previous is not None and previous["lastRunAt"] is not None:
            try:
                previous_run = datetime.fromisoformat(cast(str, previous["lastRunAt"]))
            except ValueError:
                previous_run = None
            if (
                previous_run is not None
                and previous_run.tzinfo is not None
                and previous_run >= last_run
            ):
                return
        try:
            await app[PROJECTS_KEY].call(
                "projects.patch",
                id=identifier,
                revision=project["revision"],
                expectedUid=project_uid,
                patch={
                    "environment": {
                        "id": environment["id"],
                        "lastSnapshot": environment["snapshot"],
                        "lastRunAt": last_run.isoformat(),
                    }
                },
            )
            return
        except LibraryError as error:
            if error.code != "stale":
                raise


def _library_error_text(request: web.Request, error: LibraryError) -> str:
    from dinkster_library.http_routes import library_error_body
    from dinkster_security.auth import machine_access_enabled, principal_for

    return cast(
        str,
        library_error_body(
            error,
            include_details=not machine_access_enabled(request)
            or "see-machine-details" in principal_for(request).machine_permissions,
        )["message"],
    )


async def validate_project(request: web.Request, project: object) -> str | None:
    client = request.app.get(PROJECTS_KEY)
    if client is None:
        return
    try:
        result = await client.call("projects.get", id=project)
        selected = result["project"]
        if (
            selected is None
            or cast("dict[str, object]", selected)["deleted"]
            or project_is_deleting(request.app, project)
        ):
            raise web.HTTPBadRequest(text="project is unavailable")
        return cast(str, cast("dict[str, object]", selected)["uid"])
    except LibraryError as error:
        if error.code == "invalid":
            raise web.HTTPBadRequest(text=_library_error_text(request, error)) from error
        raise web.HTTPServiceUnavailable(text=_library_error_text(request, error)) from error


async def workflow_project(
    request: web.Request, body: Mapping[str, object], *, record_id: str | None = None
) -> str | None:
    client = request.app.get(PROJECTS_KEY)
    if client is None:
        return None
    try:
        owner = (
            await client.call("workflows.get", scope=body["scope"], id=record_id)
            if record_id is not None
            else None
        )
    except LibraryError as error:
        raise web.HTTPServiceUnavailable(text=_library_error_text(request, error)) from error
    project = body.get("project", owner["project"] if owner is not None else "default")
    await validate_project(request, project)
    if owner is not None and owner["project"] != project:
        raise web.HTTPBadRequest(text="copy the workflow to put it in another project")
    return cast(str, project)


async def workflow_record_wire(
    request: web.Request, record: LibraryRecord, *, project: str | None = None
) -> dict[str, object]:
    wire = record.to_wire()
    client = request.app.get(PROJECTS_KEY)
    if client is None or record.media_type != "application/x-dinkster-workflow+json":
        return wire
    from .app import STATE_KEY
    from .library import LIBRARY_KEY, require_asset_read
    from .workflow_facts import workflow_facts

    await require_asset_read(request, record.digest, scope=record.scope)
    library = request.app[LIBRARY_KEY]

    def read_facts() -> dict[str, object] | None:
        data = AssetRef(record.digest, record.name, 0, resolver=library.vault).read_bytes()
        state = request.app[STATE_KEY]
        return workflow_facts(
            data, record.digest, state.schemas, library, node_packs=state.node_packs
        )

    try:
        current = await client.call("workflows.get", scope=record.scope, id=record.id)
        wire["project"] = current["project"] if project is None else project
        if project is None and current["facts"] is not None:
            return wire
        if project is not None:
            current = await client.call(
                "workflows.record",
                scope=record.scope,
                id=record.id,
                revision=current["revision"],
                project=project,
            )
    except LibraryError as error:
        raise web.HTTPServiceUnavailable(text=_library_error_text(request, error)) from error
    facts = await asyncio.to_thread(read_facts)
    if facts is None:
        return wire
    try:
        await client.call(
            "workflows.record",
            scope=record.scope,
            id=record.id,
            revision=current["revision"],
            facts=facts,
        )
    except LibraryError as error:
        if error.code in {"stale", "missing"}:
            # A concurrent save or deletion wins; facts stay digest-checked.
            return wire
        raise web.HTTPServiceUnavailable(text=_library_error_text(request, error)) from error
    return wire


async def project_needs(request: web.Request, identifier: str) -> dict[str, object]:
    from .app import STATE_KEY
    from .auth import principal_for, resolve_scope
    from .library import LIBRARY_KEY, require_asset_read
    from .workflow_facts import workflow_facts

    selected = await request.app[PROJECTS_KEY].call(
        "projects.needs", id=identifier, includeWorkflows=True
    )
    workflows = cast("list[dict[str, str]]", selected["workflows"])
    # Scope refusal must not reveal whether another record has a byte grant.
    try:
        for record in workflows:
            resolve_scope(principal_for(request), "assets:read", record["scope"])
    except web.HTTPForbidden as error:
        raise web.HTTPForbidden(
            text='{"error": "project needs are unavailable"}', content_type="application/json"
        ) from error
    unreadable: set[tuple[str, str]] = set()
    for record in workflows:
        try:
            await require_asset_read(request, record["digest"], scope=record["scope"])
        except web.HTTPNotFound:
            unreadable.add((record["scope"], record["id"]))
    state = request.app[STATE_KEY]
    library = request.app[LIBRARY_KEY]
    schemas, node_packs = state.schemas, state.node_packs
    can_write = principal_for(request).allows("assets:write")
    installed = [
        {"pack": pack, "version": info.version or None}
        for pack, info in sorted(state.packs.items())
    ]

    def compute() -> dict[str, object]:
        packs: dict[str, dict[str, object]] = {}
        unknown: list[dict[str, object]] = []
        for record in workflows:
            if (record["scope"], record["id"]) in unreadable:
                unknown.append({"scope": record["scope"], "id": record["id"]})
                continue
            try:
                data = AssetRef(
                    record["digest"], record["name"], 0, resolver=library.vault
                ).read_bytes()
                facts = workflow_facts(
                    data,
                    record["digest"],
                    schemas,
                    library,
                    node_packs=node_packs,
                    include_models=False,
                )
            except (AssetError, OSError):
                facts = None
            if facts is None:
                unknown.append({"scope": record["scope"], "id": record["id"]})
            else:
                for pack in cast("list[dict[str, object]]", facts["packs"]):
                    packs[json.dumps(pack, sort_keys=True)] = pack
        return {
            "packs": [packs[key] for key in sorted(packs)],
            "extra": (
                sorted(
                    set(cast("list[str]", selected["extra"]))
                    | {cast("str", pack["pack"]) for pack in installed}
                )
                if selected["allInstalled"]
                else selected["extra"]
            ),
            "unknown": unknown,
            "installed": installed,
            "hasInstalledNodes": bool(schemas),
            "canWrite": can_write,
        }

    return await asyncio.to_thread(compute)


async def project_request(request: web.Request) -> web.Response:
    from dinkster_library.http_routes import (
        ERROR_STATUS,
        outputs_call,
        project_call,
        project_response,
    )
    from dinkster_security.auth import machine_access_enabled, principal_for

    include_details = (
        not machine_access_enabled(request)
        or "see-machine-details" in principal_for(request).machine_permissions
    )

    def public_body(body: dict[str, object]) -> dict[str, object]:
        return project_response(body, include_paths=include_details)

    client = request.app[PROJECTS_KEY]
    identifier = request.match_info.get("project")
    # The matched route, not the path, names the action: a project may be called "restore".
    resource = request.match_info.route.resource
    route = resource.canonical if resource is not None else ""
    try:
        if route.endswith("/needs"):
            assert identifier is not None
            return web.json_response(
                await project_needs(request, identifier), headers={"Cache-Control": "no-store"}
            )
        if route.endswith("/opened"):
            assert identifier is not None
            return web.json_response(
                public_body(await client.call("projects.opened", id=identifier))
            )
        if route.endswith("/usage"):
            assert identifier is not None
            return web.json_response(await client.call("projects.usage", id=identifier))
        if route.endswith("/removal"):
            assert identifier is not None
            from .app import STATE_KEY

            result = await client.call("projects.removal", id=identifier)
            result["runs"] = sum(
                job.project == identifier and job.state in ("queued", "running")
                for job in request.app[STATE_KEY].queue.jobs()
            )
            sessions = request.app.get(PROJECT_SESSIONS_KEY)
            result["sessions"] = sessions.count(identifier) if sessions is not None else 0
            return web.json_response(public_body(result), headers={"Cache-Control": "no-store"})
        if route.endswith("/outputs"):
            assert identifier is not None
            result = await client.call("assets.list", **outputs_call(identifier, request.query))
            return web.json_response(result)
        if request.method == "POST" and identifier is None:
            request = request.clone(client_max_size=MAX_MESSAGE)
        body = {} if request.method == "GET" else await json_body(request)
        operation, arguments = project_call(request.method, identifier, request.query, body)
        if request.method != "GET" and project_is_deleting(request.app, identifier):
            return web.json_response({"error": "project deletion is in progress"}, status=409)
        if operation == "projects.delete":
            assert identifier is not None
            from .auth import principal_for

            if body.get("deleteFolders") is True and not principal_for(request).is_operator:
                return web.json_response({"error": "operator-required"}, status=403)
            deleting = request.app[_DELETING_PROJECTS_KEY]
            if identifier in deleting:
                return web.json_response({"error": "project deletion is in progress"}, status=409)
            project = cast(
                "dict[str, object] | None",
                (await client.call("projects.get", id=identifier))["project"],
            )
            if project is None:
                return web.json_response({"error": "project does not exist"}, status=404)
            if identifier == "default":
                return web.json_response(
                    {"error": "the default project cannot be deleted"}, status=400
                )
            if type(body.get("revision")) is not int or body["revision"] != project["revision"]:
                return web.json_response(
                    {"error": "project changed; read it again before deleting"}, status=409
                )
            arguments["expectedUid"] = project["uid"]
            if identifier in deleting:
                return web.json_response({"error": "project deletion is in progress"}, status=409)
            deleting.add(identifier)
            try:
                from .app import STATE_KEY

                state = request.app[STATE_KEY]
                await state.queue.remove_project(identifier)
                state.prune_job_state()
                sessions = request.app.get(PROJECT_SESSIONS_KEY)
                if sessions is not None:
                    await sessions.close(identifier)
                return web.json_response(public_body(await client.call(operation, **arguments)))
            finally:
                deleting.discard(identifier)
        result = await client.call(operation, **arguments)
        return web.json_response(public_body(result))
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    except LibraryError as error:
        from dinkster_library.http_routes import library_error_body

        mutating = request.method in {"POST", "PATCH", "DELETE"} and not route.endswith("/opened")
        status = ERROR_STATUS.get(error.code, 503)
        return web.json_response(
            library_error_body(error, mutating=mutating, include_details=include_details),
            status=status,
        )


def add_project_routes(
    app: web.Application, root: Path | LibraryClient, *, engine_version: str
) -> None:
    environment: dict[str, str] | None = None
    app[_DELETING_PROJECTS_KEY] = set()

    async def active_environment(request: web.Request) -> web.Response:
        return web.json_response({"environment": environment})

    async def relay_changes(client: AsyncLibraryClient, cursor: int) -> None:
        from dinkster_schema import core_logger

        from .app import STATE_KEY

        unavailable = False
        while True:
            try:
                page = await client.call("changes", cursor=cursor, limit=1000)
            except LibraryError as error:
                if not unavailable:
                    core_logger("server").warning("Library change relay unavailable: %s", error)
                unavailable = True
                await asyncio.sleep(0.5)
                continue
            unavailable = False
            cursor = cast(int, page["cursor"])
            items = cast("list[dict[str, object]]", page["items"])
            for identifier in {
                cast(str, item["id"]) for item in items if item["kind"] == "project"
            }:
                if project_is_deleting(app, identifier):
                    continue
                project = (await client.call("projects.get", id=identifier))["project"]
                created = (
                    cast("dict[str, object]", project)["created"] if project is not None else None
                )
                await app[STATE_KEY].queue.remove_project(
                    identifier,
                    submitted_before=datetime.fromisoformat(cast(str, created)).timestamp()
                    if created is not None
                    else None,
                )
                app[STATE_KEY].prune_job_state()
            sessions = app.get(PROJECT_SESSIONS_KEY)
            if sessions is not None and any(item["kind"] == "project" for item in items):
                await sessions.prune()
            # Working-reference publications do not change a library view. No
            # record identities or scope details cross the broadcast; subscribers
            # refetch through their authorized HTTP routes.
            kinds = sorted({cast(str, item["kind"]) for item in items} - {"engine-references"})
            if kinds:
                app[STATE_KEY].hub.publish(
                    {"type": "library_changed", "kinds": kinds}, client_id=None, droppable=False
                )
            if len(items) < 1000:
                await asyncio.sleep(0.5)

    async def helper_lifetime(app: web.Application) -> AsyncIterator[None]:
        nonlocal environment
        client = (
            AsyncLibraryClient(root)
            if isinstance(root, LibraryClient)
            else await AsyncLibraryClient.start(root)
        )
        relay: asyncio.Task[None] | None = None
        try:
            if not {"changes.head", "projects.pack-selection"}.issubset(
                cast("list[str]", client.sync.hello["capabilities"])
            ):
                raise LibraryError("capability", "Project library requires updated tools.")
            identity = os.environ.get("DINKSTER_ENGINE_IDENTITY")
            if identity is not None:
                value: object = json.loads(identity)
                if not isinstance(value, dict):
                    raise ValueError("engine identity must be an object")
                supplied = cast("dict[str, object]", value)
                if supplied.get("identityVersion") == 1:
                    identifier, snapshot = supplied.get("environment"), supplied.get("snapshot")
                    if (
                        not isinstance(identifier, str)
                        or re.fullmatch(r"[0-9a-f]{32}", identifier) is None
                        or not isinstance(snapshot, str)
                        or re.fullmatch(r"[1-9][0-9]*", snapshot) is None
                    ):
                        raise ValueError("invalid managed environment identity")
                    environment = {"id": identifier, "snapshot": snapshot}
                    retained = supplied.get("installationEnvironments", [])
                    if not isinstance(retained, list) or any(
                        not isinstance(item, str) or re.fullmatch(r"[0-9a-f]{32}", item) is None
                        for item in cast("list[object]", retained)
                    ):
                        raise ValueError("invalid installation environment identities")
                    app[INSTALLATION_ENVIRONMENTS_KEY] = frozenset(cast("list[str]", retained))
                await client.call(
                    "engines.seen",
                    environment=supplied.get("environment"),
                    snapshot=supplied.get("snapshot"),
                    engineVersion=engine_version,
                    apiVersion=1,
                )
            app[PROJECTS_KEY] = client
            app[ACTIVE_ENVIRONMENT_KEY] = environment
            sessions = app.get(PROJECT_SESSIONS_KEY)
            if sessions is not None:
                await sessions.prune()
            cursor = cast(int, (await client.call("changes.head"))["cursor"])
            relay = asyncio.create_task(relay_changes(client, cursor))
            yield
        finally:
            try:
                if relay is not None:
                    relay.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await relay
            finally:
                if not isinstance(root, LibraryClient):
                    await client.close()

    # The queue settles through the helper, so the helper must outlive it.
    app.cleanup_ctx.insert(0, helper_lifetime)
    app.router.add_get("/api/environment", active_environment)
    app.router.add_get("/api/projects", project_request)
    app.router.add_post("/api/projects", project_request)
    app.router.add_get("/api/projects/{project}", project_request)
    app.router.add_patch("/api/projects/{project}", project_request)
    app.router.add_delete("/api/projects/{project}", project_request)
    app.router.add_get("/api/projects/{project}/needs", project_request)
    app.router.add_get("/api/projects/{project}/usage", project_request)
    app.router.add_get("/api/projects/{project}/removal", project_request)
    app.router.add_post("/api/projects/{project}/opened", project_request)
    app.router.add_get("/api/projects/{project}/outputs", project_request)
