"""Home source forms: field refusals contain codes and log-only detail.

POST installations/{move,development}/plan accepts the form and returns
{plan,activeJob}. plan has id, operation and refusal; development also has
refusals keyed by request property path, such as engine.location or packs.0.live.
Native roots, destinations, folder sources and command arguments are returned
only with See machine details.
POST the operation with
{planId} rechecks it and starts the existing installation job (bare job, 202).
Refused starts return 409 with refusal/refusals in the same shape as the plan.
Plans are process-local and bounded, not durable approvals.

Move refusals use empty-destination, destination-exists, parent-missing,
insufficient-space (with neededBytes), inside-installation, or other.
Development field refusals use empty-source, invalid-source, remote-dev-server,
or other; changed reviewed inputs use plan-changed. detail is for logs, never
a sentence for the form to display.

GET installations/git-refs?address=... returns branches, tags, defaultBranch,
refusal (not-git-address, unreachable, or timeout). GET installations/space
with destination=... returns destination and nullable freeBytes; neither route
requires a registered installation.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import cast
from urllib.parse import urlencode, urlsplit, urlunsplit

from aiohttp import web

from .environment_development import (
    development_selection,
    frontend_development_url,
    source_files,
)
from .environment_move import MoveRefused, plan_move
from .git_sources import GitSourceError, fetched_git_source, parse_git_source

GIT_REFS_TIMEOUT = 15.0


def refusal(error: Exception) -> dict[str, object]:
    result: dict[str, object] = {"code": getattr(error, "code", "other"), "detail": str(error)}
    if isinstance(error, MoveRefused) and error.needed_bytes is not None:
        result["neededBytes"] = error.needed_bytes
    return result


def move_facts(root: Path, destination: str) -> dict[str, object]:
    result: dict[str, object] = {
        "operation": "move",
        "root": str(root),
        "destination": destination,
        "refusal": None,
    }
    if not destination.strip():
        result["refusal"] = {"code": "empty-destination"}
        return result
    try:
        selected = plan_move(root, Path(destination), None)
        result["destination"] = str(selected.target)
    except (OSError, ValueError) as error:
        result["refusal"] = refusal(error)
    return result


def destination_space(destination: str) -> dict[str, object]:
    free = None
    try:
        folder = Path(destination)
        if not destination.strip() or not folder.is_absolute():
            raise ValueError("destination must be absolute")
        while not folder.exists():
            folder = folder.parent
        free = shutil.disk_usage(folder).free
    except (OSError, ValueError):
        pass
    return {"destination": destination, "freeBytes": free}


def development_arguments(body: dict[str, object]) -> tuple[list[str], dict[str, object]]:
    """Validate all source fields before asking the CLI for aggregate approval."""
    arguments = ["develop"]
    refusals: dict[str, object] = {}
    if "name" in body:
        from .environment_stores import display_name

        try:
            if not isinstance(body["name"], str):
                raise ValueError("installation name must be text")
            arguments.extend(("--name", display_name(body["name"])))
        except ValueError as error:
            refusals["name"] = {"code": "invalid-name", "detail": str(error)}

    def source(value: object, field: str, kind: str) -> None:
        code = "invalid-source"
        parent = field
        try:
            if not isinstance(value, dict):
                raise ValueError("supply a source")
            row = cast("dict[str, object]", value)
            if set(row) - {"kind", "location", "version", "live"}:
                raise ValueError("unknown source field")
            location = row.get("location")
            selected_kind = row.get("kind")
            if selected_kind == "released" and kind == "editor":
                return
            if selected_kind not in {"git", "folder"} and not (
                selected_kind == "dev" and kind == "editor"
            ):
                raise ValueError("choose a folder or Git source")
            field = parent + ".location"
            if not isinstance(location, str) or not location.strip():
                code = "empty-source"
                raise ValueError("supply a source location")
            if selected_kind == "dev" and kind == "editor":
                frontend_development_url(location, allow_remote=True)
                code = "remote-dev-server"
                frontend_development_url(location)
                arguments.extend(("--frontend-dev", location))
                return
            field = parent + ".live"
            if "live" in row and not isinstance(row["live"], bool):
                raise ValueError("live must be boolean")
            if selected_kind == "git" and row.get("live"):
                raise ValueError("live sources require a local folder")
            field = parent + ".location"
            if selected_kind == "git":
                url, ref, directory = parse_git_source(location)
                version = row.get("version", ref)
                field = parent + ".version"
                if version is not None and (not isinstance(version, str) or not version.strip()):
                    raise ValueError("choose a nonempty Git version")
                options = {"subdirectory": directory}
                if version is not None:
                    options["ref"] = version
                location = urlunsplit(urlsplit(url)._replace(fragment=urlencode(options)))
                field = parent + ".location"
                with fetched_git_source(location) as (folder, _origin):
                    validate(folder, kind)
            else:
                folder = Path(location)
                if not folder.is_absolute():
                    raise ValueError("source folder must be absolute")
                validate(folder, kind)
            option = {
                "engine": "--source",
                "pack": "--pack-source",
                "editor": "--frontend-source" if selected_kind == "git" else "--frontend-root",
            }[kind]
            arguments.extend((option, location))
            if row.get("live"):
                if kind == "engine":
                    arguments.append("--live-engine")
                elif kind == "pack":
                    arguments.extend(("--live-pack", location))
        except (OSError, ValueError) as error:
            if isinstance(error, GitSourceError):
                field = parent + "." + error.field
            refusals[field] = {
                "code": "other" if isinstance(error, OSError) else code,
                "detail": str(error),
            }

    def validate(folder: Path, kind: str) -> None:
        if kind == "engine":
            development_selection(folder, (), ())
        elif kind == "pack":
            if "dinkster-pack.toml" not in source_files(folder):
                raise ValueError("pack folder requires dinkster-pack.toml")
        elif (
            not (folder / "index.html").is_file()
            and not (folder / "frontend-release.json").is_file()
        ):
            raise ValueError("editor requires a built bundle or frontend source")

    source(body.get("engine"), "engine", "engine")
    packs = body.get("packs", [])
    if not isinstance(packs, list):
        refusals["packs"] = {"code": "invalid-source", "detail": "packs must be a list"}
    else:
        for index, pack in enumerate(cast("list[object]", packs)):
            source(pack, f"packs.{index}", "pack")
    source(body.get("editor", {"kind": "released"}), "editor", "editor")
    return arguments, refusals


async def handle_git_refs(request: web.Request) -> web.Response:
    result: dict[str, object] = {"branches": [], "tags": [], "defaultBranch": None, "refusal": None}
    try:
        if set(request.query) != {"address"}:
            raise ValueError("supply only address")
        address = request.query["address"]
        parse_git_source(address)
    except ValueError as error:
        result["refusal"] = {"code": "not-git-address", "detail": str(error)}
        return web.json_response(result)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        "import json,sys; from dinkster_supervisor.git_sources import git_refs; "
        "print(json.dumps(git_refs(sys.argv[1], symbolic=True)))",
        address,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), GIT_REFS_TIMEOUT)
        if process.returncode:
            result["refusal"] = {"code": "unreachable"}
        else:
            refs = cast("dict[str, str]", json.loads(output))
            result["branches"] = sorted(
                name[11:] for name in refs if name.startswith("refs/heads/")
            )
            result["tags"] = sorted(
                name[10:]
                for name in refs
                if name.startswith("refs/tags/") and not name.endswith("^{}")
            )
            head = refs.get("HEAD", "")
            result["defaultBranch"] = head[11:] if head.startswith("refs/heads/") else None
    except TimeoutError:
        result["refusal"] = {"code": "timeout"}
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()
    return web.json_response(result)
