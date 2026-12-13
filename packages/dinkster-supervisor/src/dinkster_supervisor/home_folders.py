"""Folder browsing for Home's shared folder chooser."""

from __future__ import annotations

import asyncio
import ipaddress
import ntpath
import os
import re
import stat
import sys
from pathlib import Path
from typing import cast

from aiohttp import web

from .home_sources import destination_space


def _can_manage_folders(request: web.Request) -> bool:
    from dinkster_security.auth import machine_access_enabled, principal_for

    if machine_access_enabled(request):
        return "manage-storage" in principal_for(request).machine_permissions
    if request.remote is None:
        return False
    try:
        return ipaddress.ip_address(request.remote).is_loopback
    except ValueError:
        return False


def _disks() -> list[Path]:
    if sys.platform == "win32":
        return [Path(drive) for drive in os.listdrives()]
    roots = [Path("/")]
    try:
        if sys.platform == "darwin":
            roots.extend(root for root in Path("/Volumes").iterdir() if root.is_mount())
        elif sys.platform.startswith("linux"):
            # mountinfo escapes whitespace and backslashes as octal sequences.
            for line in Path("/proc/self/mountinfo").read_text().splitlines():
                fields = line.split()
                separator = fields.index("-")
                source = fields[separator + 2]
                filesystem = fields[separator + 1]
                if (source.startswith("/dev/") or filesystem == "zfs") and filesystem not in {
                    "tmpfs",
                    "devtmpfs",
                }:
                    mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
                    roots.append(Path(mount))
    except OSError:
        pass
    return roots


def _places() -> dict[str, object]:
    places: list[dict[str, object]] = []
    seen: set[Path] = set()
    candidates: list[tuple[str, str, Path]] = [("home", "Home", Path.home())]
    try:
        candidates.extend(("disk", root.name or str(root), root) for root in _disks())
    except (OSError, ValueError):
        pass
    for kind, name, root in candidates:
        try:
            root = root.resolve(strict=True)
            if root in seen or not root.is_dir():
                continue
        except (OSError, ValueError, RuntimeError):
            continue
        seen.add(root)
        path = str(root)
        places.append(
            {
                "kind": kind,
                "name": name,
                "path": path,
                "freeBytes": destination_space(path)["freeBytes"],
            }
        )
    return {"places": places}


def _directory(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("absolute path required")
    path = path.resolve(strict=True)
    if not stat.S_ISDIR(path.stat().st_mode):
        raise NotADirectoryError
    return path


def _listing(value: str, nearest: bool) -> dict[str, object]:
    path = Path(value) if value else Path.home()
    if not path.is_absolute():
        raise ValueError("absolute path required")
    while True:
        try:
            path = _directory(str(path))
            break
        except FileNotFoundError:
            if not nearest or path.parent == path:
                raise
            path = path.parent
    folders: list[dict[str, str]] = []
    for child in sorted(path.iterdir(), key=lambda child: child.name):
        try:
            target = _directory(str(child))
        except (OSError, ValueError, RuntimeError):
            continue
        folders.append({"name": child.name, "path": str(target)})
    return {
        "path": str(path),
        "parent": str(path.parent) if path.parent != path else None,
        "folders": folders,
    }


def _create(parent: object, name: object) -> dict[str, str]:
    if (
        not isinstance(parent, str)
        or not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or (sys.platform == "win32" and not name.rstrip(" ."))
        or any(character in name for character in ("/", "\\", "\0"))
        or ntpath.splitdrive(name)[0]
    ):
        raise ValueError("one child name required")
    child = _directory(parent) / name
    child.mkdir()
    return {"path": str(child.resolve(strict=True))}


async def handle_places(request: web.Request) -> web.Response:
    if not _can_manage_folders(request):
        return web.json_response({"places": []})
    return web.json_response(await asyncio.to_thread(_places))


async def handle_folders(request: web.Request) -> web.Response:
    if not _can_manage_folders(request):
        return web.json_response({"error": "cannot-open"}, status=403)
    try:
        listing = await asyncio.to_thread(
            _listing, request.query.get("path", ""), request.query.get("nearest") == "true"
        )
    except FileNotFoundError:
        return web.json_response({"error": "not-found"}, status=404)
    except (OSError, ValueError, RuntimeError):
        return web.json_response({"error": "cannot-open"}, status=403)
    return web.json_response(listing)


async def handle_create_folder(request: web.Request) -> web.Response:
    if not _can_manage_folders(request):
        return web.json_response({"error": "cannot-create"}, status=403)
    try:
        value: object = await request.json()
        if not isinstance(value, dict):
            raise ValueError("object required")
        body = cast("dict[str, object]", value)
        if not _can_manage_folders(request):
            return web.json_response({"error": "cannot-create"}, status=403)
        result = await asyncio.to_thread(_create, body.get("parent"), body.get("name"))
    except (OSError, ValueError, RuntimeError):
        return web.json_response({"error": "cannot-create"}, status=409)
    return web.json_response(result, status=201)
