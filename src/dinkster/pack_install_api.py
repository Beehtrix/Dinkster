"""Local-human managed-generation previews; application remains terminal-owned."""

from __future__ import annotations

import asyncio
import importlib
import ipaddress
import os
import shlex
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import cast

from aiohttp import web
from dinkster_server import PathRedactor, principal_for
from dinkster_server.routes.packs import (
    INSTALL_KEY,
    ApplyBody,
    InstallControls,
    PreparationBody,
    PrepareBody,
    install_routes_group,
)
from dinkster_store.http_endpoints import EndpointError, Handler, install_routes

from .pack_preparation import PackPreparation, PreparationStopped
from .registries import parse_registry_spec


def add_pack_install_routes(
    app: web.Application,
    project: Path,
    *,
    redactor: PathRedactor,
    staging_root: Path | None = None,
) -> None:
    plan_pack_install = importlib.import_module(
        "dinkster_supervisor.environment_pack_install"
    ).plan_pack_install
    observe_preparation = importlib.import_module(
        "dinkster_supervisor.environment_progress"
    ).observe_preparation

    pending: dict[str, tuple[float, list[str]]] = {}
    preparations: dict[str, PackPreparation] = {}
    busy = asyncio.Lock()
    operations: set[asyncio.Task[dict[str, object]]] = set()

    async def drain_previews(_: web.Application) -> None:
        for preparation in preparations.values():
            preparation.cancel()
        await asyncio.gather(*operations, return_exceptions=True)

    app.on_cleanup.insert(0, drain_previews)

    async def loopback_guard(request: web.Request, decode: Handler) -> web.StreamResponse:
        peer = request.transport.get_extra_info("peername") if request.transport else None
        try:
            address = ipaddress.ip_address(peer[0]) if isinstance(peer, tuple) and peer else None
            loopback = address is not None and address.is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            raise EndpointError(
                403, "local-operator-required", "Pack installation requires a loopback connection."
            )
        return await decode(request)

    def commands_for(selections: list[str]) -> list[str]:
        output = (
            staging_root or Path(tempfile.gettempdir())
        ) / f"dinkster-pack-review-{uuid.uuid4().hex}"
        receipt = str(output) + ".json"
        if os.name == "nt":

            def quote(value: str) -> str:
                return "'" + value.replace("'", "''") + "'"

            command = "& 'dinkster-env' --root " + quote(str(project))
            return [
                command
                + " packs-plan "
                + " ".join(map(quote, selections))
                + " --output "
                + quote(str(output))
                + " --json > "
                + quote(receipt)
                + "; if ($LASTEXITCODE -ne 0) { throw 'Pack planning failed; do not apply.' }; "
                + "Get-Content -Raw "
                + quote(receipt),
                command
                + " packs-apply --input "
                + quote(str(output))
                + " --approval ((Get-Content -Raw "
                + quote(receipt)
                + ") | ConvertFrom-Json).approval",
            ]
        command = shlex.join(["dinkster-env", "--root", str(project)])
        approval = shlex.join(
            [
                sys.executable,
                "-c",
                "import json,sys; print(json.load(sys.stdin)['approval'])",
            ]
        )
        return [
            command
            + " packs-plan "
            + shlex.join(selections)
            + " --output "
            + shlex.quote(str(output))
            + " --json > "
            + shlex.quote(receipt)
            + " && cat "
            + shlex.quote(receipt),
            command
            + " packs-apply --input "
            + shlex.quote(str(output))
            + ' --approval "$('
            + approval
            + " < "
            + shlex.quote(receipt)
            + ')"',
        ]

    async def handle_prepare(request: web.Request, body: PrepareBody) -> web.Response:
        owner = principal_for(request).principal_id
        selections: list[str] = []
        for item in body.packs:
            pack, version = item.pack, item.version
            if parse_registry_spec(f"{pack}@{version}") != (pack, version):
                raise EndpointError(
                    400, "invalid-request", "pack must be canonical and version exact"
                )
            selections.append(f"{pack}@{version}")
        if len({selection.partition("@")[0] for selection in selections}) != len(selections):
            raise EndpointError(400, "invalid-request", "pack selections must be unique")
        if busy.locked():
            raise EndpointError(409, "install-in-progress", "Another pack preview is in progress.")
        now = time.monotonic()
        for key in tuple(pending):
            if pending[key][0] <= now:
                del pending[key]
        if owner not in pending and len(pending) >= 64:
            raise EndpointError(503, "too-many-plans", "Too many pack previews are pending.")

        preparation = PackPreparation(owner)

        def preview() -> dict[str, object]:
            with tempfile.TemporaryDirectory(
                prefix="dinkster-pack-preview-", dir=staging_root
            ) as directory:
                with observe_preparation(preparation.progress):
                    return plan_pack_install(project, tuple(selections), Path(directory) / "inputs")

        def reviewed(result: dict[str, object]) -> dict[str, object]:
            commands = commands_for(selections)
            pending[owner] = (time.monotonic() + 900, commands)
            return {
                "plan": result["packPlan"],
                "review": redactor.redact_text("\n".join(cast("list[str]", result["plan"]))),
                "expiresInSeconds": result["expiresInSeconds"],
                "commands": commands,
            }

        for key in tuple(preparations):
            if preparations[key].snapshot()["state"] in {"failed", "cancelled"}:
                del preparations[key]
        if owner not in preparations and len(preparations) >= 64:
            raise EndpointError(503, "too-many-plans", "Too many pack previews are pending.")
        preparations[owner] = preparation
        pending.pop(owner, None)
        await busy.acquire()

        async def prepare() -> dict[str, object]:
            worker = asyncio.create_task(asyncio.to_thread(preview))
            try:
                while True:
                    try:
                        result = await asyncio.shield(worker)
                        break
                    except asyncio.CancelledError:
                        preparation.cancel()
                        if worker.cancelled():
                            raise
                if preparation.snapshot()["state"] == "preparing":
                    preparation.complete(reviewed(result))
            except PreparationStopped:
                pass
            except Exception:
                preparation.fail("plan-failed")
            finally:
                if preparation.snapshot()["state"] != "ready":
                    pending.pop(owner, None)
                busy.release()
            return preparation.snapshot()

        operation = asyncio.create_task(prepare())
        operations.add(operation)
        operation.add_done_callback(operations.discard)
        return web.json_response(
            preparation.snapshot(), status=202, headers={"Cache-Control": "no-store"}
        )

    async def handle_preparation(
        request: web.Request, body: PreparationBody, *, cancel: bool = False
    ) -> web.Response:
        owner = principal_for(request).principal_id
        preparation = preparations.get(owner)
        if preparation is None or preparation.identity != body.preparation:
            raise EndpointError(404, "preparation-not-found", "No such pack preparation.")
        if cancel:
            preparation.cancel()
        snapshot = preparation.snapshot()
        if snapshot["state"] in {"cancelled", "failed"}:
            pending.pop(owner, None)
        return web.json_response(snapshot, headers={"Cache-Control": "no-store"})

    async def handle_cancel(request: web.Request, body: PreparationBody) -> web.Response:
        return await handle_preparation(request, body, cancel=True)

    async def handle_apply(request: web.Request, body: ApplyBody) -> web.Response:
        owner = principal_for(request).principal_id
        stored = pending.get(owner)
        # Commands must retain exact paths, not the diagnostic redactor's labels.
        raise EndpointError(
            409,
            "managed-generation-required",
            "Run packs-plan, review it, then run packs-apply in the terminal.",
            commands=stored[1] if stored is not None else [],
        )

    app[INSTALL_KEY] = InstallControls(
        handle_prepare, handle_preparation, handle_cancel, handle_apply
    )
    install_routes(app, install_routes_group, guard=loopback_guard)
