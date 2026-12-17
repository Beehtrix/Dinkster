"""The files of a chooser place: one definition for a node's listing and the count route.

A place is a mount-relative folder, ``mounts/<id>[/<path>]``. A file belongs
to it when its suffix is one the engine reads for a media type in the place
input's accept list, no part of its path below the place starts with a dot,
and it sits directly in the folder unless subfolders are included. A node
reads the files from disk; the count route reads the mount's catalog, which
holds the same files.
"""

from __future__ import annotations

import json
import mimetypes
import os
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Final

from dinkster_store.primitives import open_read
from dinkster_values.asset_folders import current_asset_folders

from .identity import AssetError
from .model import AssetRef, LocalAssetRef
from .mounts import MountSnapshotResolver

# Fixed here rather than read from the platform's media type table, which
# differs between systems (``.exr`` is ``image/aces`` on some).
_SUFFIXES: Final = MappingProxyType(
    {
        "image/png": (".png",),
        "image/jpeg": (".jpg", ".jpeg"),
        "image/webp": (".webp",),
        "image/gif": (".gif",),
        "image/tiff": (".tif", ".tiff"),
        "image/avif": (".avif",),
        "image/x-exr": (".exr",),
        "image/exr": (".exr",),
        "image/vnd.radiance": (".hdr",),
    }
)


def _suffixes(accept: Iterable[str]) -> frozenset[str]:
    found: set[str] = set()
    for media_type in accept:
        known = _SUFFIXES.get(media_type)
        found.update(
            known if known is not None else mimetypes.guess_all_extensions(media_type, strict=False)
        )
    return frozenset(suffix.lower() for suffix in found)


def place_mount_fits(mount_kind: str, accept: Iterable[str]) -> bool:
    """Whether a mount of ``mount_kind`` may hold files of the accepted media types."""
    return not mount_kind or any(
        mount_kind == f"media/{media_type.partition('/')[0]}" for media_type in accept
    )


def place_path(place: str) -> tuple[str, str]:
    """The mount id and the folder below it that ``place`` names."""
    parts = place.split("/", 2)
    if len(parts) < 2 or parts[0] != "mounts" or not parts[1]:
        raise AssetError("choose a place")
    relative = parts[2] if len(parts) == 3 else ""
    check_place_folder(relative)
    return parts[1], relative


def check_place_folder(relative: str) -> None:
    """Refuse a folder below a mount that is not a plain relative path."""
    if relative and (
        "\\" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or PurePosixPath(relative).is_absolute()
    ):
        raise AssetError("place must be mount-relative")


def _member(relative: str, suffixes: frozenset[str], recursive: bool) -> bool:
    parts = relative.split("/")
    return (
        (recursive or len(parts) == 1)
        and not any(part.startswith(".") for part in parts)
        and PurePosixPath(parts[-1]).suffix.lower() in suffixes
    )


def count_place_files(
    relatives: Iterable[str], *, accept: Iterable[str], recursive: bool, at_most: int
) -> int:
    """How many of ``relatives``, paths below the place, belong to it, counting
    no further than ``at_most``."""
    if at_most <= 0:
        return 0
    suffixes = _suffixes(accept)
    count = 0
    for relative in relatives:
        if _member(relative, suffixes, recursive):
            count += 1
            if count >= at_most:
                break
    return count


def place_files(
    place: str,
    *,
    accept: Iterable[str],
    recursive: bool = False,
    sort: str = "name",
    start: int = 0,
    limit: int = 0,
) -> list[tuple[str, AssetRef | LocalAssetRef]]:
    """Read a mount-relative place from disk, never a caller-supplied disk path."""
    mount, relative = place_path(place)
    accept = tuple(accept)
    context = current_asset_folders()
    if context is not None and mount not in context.mounts:
        raise AssetError("place is not granted to this project")
    if sort not in {"name", "newest", "oldest"} or start < 0 or limit < 0:
        raise AssetError("invalid folder ordering or range")
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("places require a mounts snapshot")
    # Snapshot rows are host-issued authority, not graph data.
    with open_read(snapshot, encoding="utf-8") as handle:
        raw = json.load(handle)
    rows = raw.get("mounts", [])
    row = next((row for row in rows if row.get("id") == mount), None)
    if row is None:
        raise AssetError("place is unavailable")
    kind = str(row.get("kind", ""))
    if not place_mount_fits(kind, accept):
        raise AssetError("place does not hold files of this kind")
    root = Path(row["root"]).resolve(strict=True)
    folder = (root / relative).resolve(strict=True)
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise AssetError("place is outside its grant or unavailable")
    suffixes = _suffixes(accept)
    files: list[Path] = []
    for directory, subdirs, names in os.walk(folder, followlinks=False):
        if not recursive:
            subdirs[:] = []
        for name in names:
            path = Path(directory) / name
            if (
                _member(path.relative_to(folder).as_posix(), suffixes, recursive)
                and path.resolve().is_relative_to(folder)
                and path.is_file()
            ):
                files.append(path)
    if sort == "name":
        files.sort(
            key=lambda path: (path.relative_to(folder).as_posix().casefold(), path.as_posix())
        )
    else:
        files.sort(
            key=lambda path: (path.stat().st_mtime_ns, path.as_posix()), reverse=sort == "newest"
        )
    selected = files[start : start + limit if limit else None]
    resolver = MountSnapshotResolver(snapshot)
    return [
        (
            path.name,
            resolver.bind_relative_file(kind, root, path.relative_to(root).as_posix()),
        )
        for path in selected
    ]


def image_place_files(
    place: str, *, recursive: bool = False, sort: str = "name", start: int = 0, limit: int = 0
) -> list[tuple[str, AssetRef | LocalAssetRef]]:
    """Not API: the first-party packs at the pinned ref still call it."""
    return place_files(
        place,
        accept=tuple(media_type for media_type in _SUFFIXES if media_type.startswith("image/")),
        recursive=recursive,
        sort=sort,
        start=start,
        limit=limit,
    )
