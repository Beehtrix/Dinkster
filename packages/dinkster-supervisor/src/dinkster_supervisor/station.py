"""The station: multi-install management over the supervisor machinery.

The Comfy Desktop role, absorbed onto what already exists: every
configured install (see :mod:`.installs`) gets its OWN public port
running the exact single-engine supervisor surface - status, restart,
transparent proxy - bound the moment the station starts, so a stopped
install's port answers an honest 503 instead of a connection refusal,
and a frontend pointed at an install port needs zero changes. One
management port on top narrates and drives the fleet:

- GET  /supervisor/status                    {"protocol": 1, "state":
                                             "ready", "role": "station",
                                             "installs": <count>} - the
                                             "role" key is what tells a
                                             client this port manages
                                             engines rather than fronting
                                             one (install ports omit it)
- GET  /supervisor/installs                  every install's config facts
                                             (root, port, autostart) plus
                                             its live engine status wire
- POST /supervisor/installs/{name}/start     409 {"error":
                                             "already-running"} when up
- POST /supervisor/installs/{name}/stop      409 {"error": "not-running"}
                                             when already stopped
- POST /supervisor/installs/{name}/restart   any state; stopped = start
- unknown /supervisor/*                      local 404, reserved namespace
- anything else                              404 {"error":
                                             "not-an-engine-port", ...} -
                                             the management port proxies
                                             NOTHING; engines live on
                                             their install ports

Engine command per install: the config's ``engine`` list (or the
station's default, ``<this python> -m dinkster.serve``) plus
``--install-root <root>``; the supervisor protocol appends
``--host <host> --port 0 --bound-endpoint <path>``. Station engines must
announce their held listener with bound-endpoint/1 before admission;
legacy fixed-port engines are not supported. Different installs may name
different interpreters - different Dinkster versions in different venvs -
which is the whole point: this layer never imports engine code, so it can
manage engines it could not import.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from aiohttp import web

if TYPE_CHECKING:
    from dinkster_security.auth import (
        Authenticator,
        NativeCaller,
        PrincipalPermissionStore,
        RequestAuthorizer,
    )
    from dinkster_security.machine_access import MachineAccessPolicy

from .ingress import IngressMember, create_ingress_app
from .installs import (
    DEFAULT_INSTALLS_FILE,
    IngressDef,
    InstallDef,
    InstallsError,
    load_station_config,
)
from .leases import LeaseStore
from .station_process import NativeStationProcess
from .supervisor import (
    PROTOCOL_VERSION,
    STATUS_PATH,
    EngineLink,
    EngineProcess,
    create_supervisor_app,
    install_cors,
    install_host_validation,
)

__all__ = ["ManagedInstall", "Station", "create_station_app", "engine_command", "start_station"]

log = logging.getLogger("dinkster.station")


def engine_command(install: InstallDef, default: list[str] | None = None) -> list[str]:
    """The full engine argv for an install: its configured command (or the
    default engine) plus the install root. Listener arguments ride the
    bound-endpoint/1 supervisor protocol, appended at spawn."""
    base = list(install.engine) if install.engine else (default or _default_engine())
    return [*base, "--install-root", str(install.root)]


def _default_engine() -> list[str]:
    return [sys.executable, "-m", "dinkster.serve"]


@dataclass
class ManagedInstall:
    """One install's runtime: config + link + process + a mutation lock
    (concurrent start/stop requests on one engine serialize, never
    interleave a terminate with a spawn)."""

    install: InstallDef
    link: EngineLink
    engine: EngineProcess | NativeStationProcess
    lock: asyncio.Lock

    def wire(self) -> dict[str, object]:
        return {
            "root": str(self.install.root),
            "port": self.install.port,
            "autostart": self.install.autostart,
            "status": self.link.status_wire(),
        }


MANAGED_KEY: web.AppKey[dict[str, ManagedInstall]] = web.AppKey("station_managed")

RUNNING_STATES = frozenset({"starting", "ready"})


async def _handle_station_status(request: web.Request) -> web.Response:
    managed = request.app[MANAGED_KEY]
    return web.json_response(
        {
            "protocol": PROTOCOL_VERSION,
            "state": "ready",
            "role": "station",
            "installs": len(managed),
        }
    )


async def _handle_installs(request: web.Request) -> web.Response:
    managed = request.app[MANAGED_KEY]
    return web.json_response(
        {
            "protocol": PROTOCOL_VERSION,
            "installs": {name: entry.wire() for name, entry in managed.items()},
        }
    )


def _managed_or_none(request: web.Request) -> ManagedInstall | None:
    return request.app[MANAGED_KEY].get(request.match_info["name"])


async def _handle_start(request: web.Request) -> web.Response:
    from dinkster_security.auth import require_current_machine_permission

    entry = _managed_or_none(request)
    if entry is None:
        return web.json_response({"error": "unknown-install"}, status=404)
    async with entry.lock:
        if entry.link.state in RUNNING_STATES:
            return web.json_response(
                {"error": "already-running", "state": entry.link.state}, status=409
            )
        # restart(), not start(): it resets the process wrapper's closing
        # flag, so an engine stopped earlier starts cleanly again.
        await entry.engine.restart(authorize=lambda: require_current_machine_permission(request))
    return web.json_response({"ok": True, "state": entry.link.state})


async def _handle_stop(request: web.Request) -> web.Response:
    from dinkster_security.auth import (
        prepare_shutdown_completion,
        require_current_machine_permission,
    )

    entry = _managed_or_none(request)
    if entry is None:
        return web.json_response({"error": "unknown-install"}, status=404)
    async with entry.lock:
        if entry.link.state == "stopped":
            return web.json_response({"error": "not-running", "state": "stopped"}, status=409)
        if isinstance(entry.engine, NativeStationProcess):
            await entry.engine.close(
                authorize=lambda: require_current_machine_permission(request),
                prepare_completion=lambda: prepare_shutdown_completion(request),
            )
        else:
            await entry.engine.close(authorize=lambda: require_current_machine_permission(request))
    return web.json_response({"ok": True, "state": entry.link.state})


async def _handle_restart_install(request: web.Request) -> web.Response:
    from dinkster_security.auth import require_current_machine_permission

    entry = _managed_or_none(request)
    if entry is None:
        return web.json_response({"error": "unknown-install"}, status=404)
    async with entry.lock:
        await entry.engine.restart(authorize=lambda: require_current_machine_permission(request))
    return web.json_response({"ok": True, "state": entry.link.state})


async def _handle_station_unknown(request: web.Request) -> web.Response:
    return web.json_response({"error": "unknown-supervisor-path"}, status=404)


async def _handle_not_engine(request: web.Request) -> web.Response:
    return web.json_response(
        {"error": "not-an-engine-port", "installs": "/supervisor/installs"},
        status=404,
    )


def create_station_app(
    managed: dict[str, ManagedInstall],
    *,
    host: str = "127.0.0.1",
    allow_hosts: tuple[str, ...] = (),
    allow_origins: tuple[str, ...] = (),
    authenticator: Authenticator | None = None,
    principal_permissions: PrincipalPermissionStore | None = None,
    machine_access: MachineAccessPolicy | None = None,
    install_authorizers: tuple[RequestAuthorizer, ...] = (),
) -> web.Application:
    """The management surface. Proxies nothing - install engines answer on
    their own ports through the ordinary supervisor app."""
    app = web.Application()
    app[MANAGED_KEY] = managed
    install_host_validation(app, (host, *allow_hosts))
    if machine_access is not None:

        @web.middleware
        async def browser_boundary(
            request: web.Request,
            handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
        ) -> web.StreamResponse:
            origins = request.headers.getall("Origin", [])
            if origins and (
                len(origins) != 1
                or origins[0] not in {*allow_origins, f"{request.scheme}://{request.host}"}
            ):
                return web.json_response({"error": "origin-not-allowed"}, status=403)
            return await handler(request)

        app.middlewares.append(browser_boundary)
    install_cors(app, frozenset(allow_origins))
    native = any(isinstance(entry.engine, NativeStationProcess) for entry in managed.values())
    if authenticator is not None or machine_access is not None or native:
        from dinkster_security.auth import install_auth

        async def resolve_native(request: web.Request) -> NativeCaller | None:
            entry = managed.get(request.match_info.get("name", ""))
            if entry is not None and isinstance(entry.engine, NativeStationProcess):
                return await entry.engine.resolve_native(request)
            return None

        install_auth(
            app,
            authenticator,
            permission_store=principal_permissions,
            machine_access=machine_access,
            native_resolver=resolve_native if native else None,
        )
        if install_authorizers:
            from dinkster_security.auth import REQUEST_AUTHORIZER_KEY, REQUEST_LIFETIME_KEY

            default_authorizer = app[REQUEST_AUTHORIZER_KEY]

            @web.middleware
            async def authenticate_station(
                request: web.Request,
                handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
            ) -> web.StreamResponse:
                if request.match_info.handler not in {_handle_station_status, _handle_installs}:
                    return await default_authorizer(request, handler)
                lifetime = asyncio.current_task()
                assert lifetime is not None
                # Fleet metadata belongs to every installation it describes.
                contexts = [request.clone() for _ in install_authorizers]
                for context in contexts:
                    context[REQUEST_LIFETIME_KEY] = lifetime

                async def admit(index: int) -> web.StreamResponse:
                    if index == len(contexts):
                        return await handler(request)

                    async def admitted(_context: web.Request) -> web.StreamResponse:
                        return await admit(index + 1)

                    return await install_authorizers[index](contexts[index], admitted)

                return await admit(0)

            app.middlewares[-1] = authenticate_station
            app[REQUEST_AUTHORIZER_KEY] = authenticate_station
    app.router.add_get(STATUS_PATH, _handle_station_status)
    app.router.add_get("/supervisor/installs", _handle_installs)
    app.router.add_post("/supervisor/installs/{name}/start", _handle_start)
    app.router.add_post("/supervisor/installs/{name}/stop", _handle_stop)
    app.router.add_post("/supervisor/installs/{name}/restart", _handle_restart_install)
    app.router.add_route("*", "/supervisor/{tail:.*}", _handle_station_unknown)
    app.router.add_route("*", "/{tail:.*}", _handle_not_engine)
    return app


@dataclass
class Station:
    """A running station: the managed fleet plus every bound port."""

    managed: dict[str, ManagedInstall]
    runners: list[web.AppRunner]

    async def close(self) -> None:
        for entry in self.managed.values():
            await entry.engine.close()
        for runner in self.runners:
            await runner.cleanup()
        for entry in self.managed.values():
            if isinstance(entry.engine, NativeStationProcess):
                await entry.engine.cleanup()


async def start_station(
    installs: tuple[InstallDef, ...],
    *,
    host: str = "127.0.0.1",
    port: int = 3649,
    allow_hosts: tuple[str, ...] = (),
    allow_origins: tuple[str, ...] = (),
    startup_timeout: float = 600.0,
    default_engine: list[str] | None = None,
    ingress: IngressDef | None = None,
    authenticator: Authenticator | None = None,
    principal_permissions: PrincipalPermissionStore | None = None,
    machine_access: MachineAccessPolicy | None = None,
    native_authority: bool = False,
) -> Station:
    """Bind the management port and every install's port, then autostart
    the installs that ask for it. Every port answers immediately; a
    stopped install's port 503s honestly. An autostart engine that fails
    leaves its link "failed" and the station serving - a broken install
    is a queryable fact, never a dead station."""
    if native_authority and machine_access is None:
        from dinkster_security.machine_access import MachineAccessPolicy

        machine_access = MachineAccessPolicy.from_settings(
            Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
            / "machine-access.sqlite3"
        )
    taken = {entry.port: entry.name for entry in installs}
    if port in taken:
        raise InstallsError(f"management port {port} collides with [installs.{taken[port]}]")
    if ingress is not None and ingress.port == port:
        raise InstallsError(f"ingress port {ingress.port} collides with management port")
    if ingress is not None and ingress.port in taken:
        raise InstallsError(
            f"ingress port {ingress.port} collides with [installs.{taken[ingress.port]}]"
        )
    names = set(taken.values())
    if ingress is not None and (
        not ingress.members
        or len(set(ingress.members)) != len(ingress.members)
        or not set(ingress.members) <= names
        or ingress.primary not in ingress.members
    ):
        raise InstallsError("ingress members and primary must name configured installs")
    entry_signer = None
    if authenticator is not None or machine_access is not None or native_authority:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from dinkster_security.auth import PrincipalPermissionStore

        entry_signer = Ed25519PrivateKey.generate()
        principal_permissions = principal_permissions or PrincipalPermissionStore()
    managed: dict[str, ManagedInstall] = {}
    for install in installs:
        link = EngineLink(state="stopped")
        engine: EngineProcess | NativeStationProcess
        if native_authority:
            assert entry_signer is not None
            engine = NativeStationProcess(
                engine_command(install, default_engine),
                link,
                entry_signer,
                startup_timeout=startup_timeout,
            )
        else:
            engine = EngineProcess(
                engine_command(install, default_engine),
                link,
                startup_timeout=startup_timeout,
                bound_endpoint=True,
                entry_signer=entry_signer,
                entry_authenticator=authenticator,
            )
        managed[install.name] = ManagedInstall(install, link, engine, asyncio.Lock())

    runners: list[web.AppRunner] = []

    async def bind(app: web.Application, bind_port: int) -> None:
        runner = web.AppRunner(app)
        await runner.setup()
        runners.append(runner)
        await web.TCPSite(runner, host, bind_port).start()

    try:
        install_apps: dict[str, web.Application] = {}
        for name, entry in managed.items():
            install_apps[name] = create_supervisor_app(
                entry.link,
                restart=entry.engine.restart,
                host=host,
                allow_hosts=allow_hosts,
                allow_origins=allow_origins,
                authenticator=authenticator,
                principal_permissions=principal_permissions,
                forward_to=entry_signer,
                machine_access=machine_access,
                native_resolver=entry.engine.resolve_native
                if isinstance(entry.engine, NativeStationProcess)
                else None,
            )
        from dinkster_security.auth import REQUEST_AUTHORIZER_KEY

        await bind(
            create_station_app(
                managed,
                host=host,
                allow_hosts=allow_hosts,
                allow_origins=allow_origins,
                authenticator=authenticator,
                principal_permissions=principal_permissions,
                machine_access=machine_access,
                install_authorizers=tuple(
                    app[REQUEST_AUTHORIZER_KEY] for app in install_apps.values()
                )
                if native_authority
                else (),
            ),
            port,
        )
        for name, entry in managed.items():
            await bind(install_apps[name], entry.install.port)
        if ingress is not None:
            store = LeaseStore(
                ingress.state_path or DEFAULT_INSTALLS_FILE.with_name("ingress.sqlite3")
            )
            await store.initialize()
            members = {
                name: IngressMember(
                    name,
                    managed[name].link,
                    install_apps[name][REQUEST_AUTHORIZER_KEY] if native_authority else None,
                )
                for name in ingress.members
            }
            await bind(
                create_ingress_app(
                    members,
                    ingress.primary,
                    store,
                    host=host,
                    allow_hosts=allow_hosts,
                    allow_origins=allow_origins,
                    authenticator=authenticator,
                    principal_permissions=principal_permissions,
                    forward_to=entry_signer,
                    machine_access=machine_access,
                ),
                ingress.port,
            )
        for entry in managed.values():
            if entry.install.autostart:
                await entry.engine.start()
    except BaseException:
        for entry in managed.values():
            await entry.engine.close()
        for runner in runners:
            await runner.cleanup()
        for entry in managed.values():
            if isinstance(entry.engine, NativeStationProcess):
                await entry.engine.cleanup()
        raise
    return Station(managed=managed, runners=runners)


async def _run_forever(
    installs: tuple[InstallDef, ...],
    *,
    host: str,
    port: int,
    allow_hosts: tuple[str, ...],
    allow_origins: tuple[str, ...],
    startup_timeout: float,
    ingress: IngressDef | None,
) -> None:
    station = await start_station(
        installs,
        host=host,
        port=port,
        allow_hosts=allow_hosts,
        allow_origins=allow_origins,
        startup_timeout=startup_timeout,
        ingress=ingress,
    )
    names = ", ".join(sorted(station.managed)) or "none configured"
    print(f"dinkster station on http://{host}:{port} (installs: {names})")
    try:
        await asyncio.Event().wait()
    finally:
        await station.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Dinkster station: one management port, one "
        "supervised engine port per configured install"
    )
    parser.add_argument(
        "--installs",
        default=os.environ.get("DINKSTER_INSTALLS", ""),
        metavar="FILE",
        help=f"installs config (default: $DINKSTER_INSTALLS, else {DEFAULT_INSTALLS_FILE})",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3649)
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="accept this HTTP Host in addition to the bind address and loopback IPs (repeatable)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="enable CORS for this browser origin (repeatable; '*' allows "
        "any) on the management port AND every install port",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=600.0,
        metavar="SECONDS",
        help="how long each engine may take to become healthy (default: 600)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    config = Path(args.installs) if args.installs else DEFAULT_INSTALLS_FILE
    try:
        station_config = load_station_config(config)
    except InstallsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(
            _run_forever(
                station_config.installs,
                host=args.host,
                port=args.port,
                allow_hosts=tuple(args.allow_host),
                allow_origins=tuple(args.allow_origin),
                startup_timeout=args.startup_timeout,
                ingress=station_config.ingress,
            )
        )


if __name__ == "__main__":
    main()
