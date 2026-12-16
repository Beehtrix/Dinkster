"""Image members of a chooser place, resolved under current mount grants."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath

from dinkster_store.primitives import open_read
from dinkster_values.asset_folders import current_asset_folders

from .identity import AssetError
from .model import AssetRef, LocalAssetRef
from .mounts import MountSnapshotResolver

_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".tif", ".tiff", ".avif", ".exr", ".hdr"}


def image_place_files(
    place: str, *, recursive: bool = False, sort: str = "name", start: int = 0, limit: int = 0
) -> list[tuple[str, AssetRef | LocalAssetRef]]:
    """Read a mount-relative place, never a caller-supplied disk path."""
    parts = place.split("/", 2)
    if len(parts) < 2 or parts[0] != "mounts" or not parts[1]:
        raise AssetError("choose an image place")
    mount = parts[1]
    relative = parts[2] if len(parts) == 3 else ""
    if relative and (
        "\\" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or PurePosixPath(relative).is_absolute()
    ):
        raise AssetError("place must be mount-relative")
    context = current_asset_folders()
    if context is not None and mount not in context.mounts:
        raise AssetError("place is not granted to this project")
    if sort not in {"name", "newest", "oldest"} or start < 0 or limit < 0:
        raise AssetError("invalid image folder ordering or range")
    snapshot = os.environ.get("DINKSTER_MOUNTS_SNAPSHOT", "")
    if not snapshot:
        raise AssetError("image places require a mounts snapshot")
    # Snapshot rows are host-issued authority, not graph data.
    with open_read(snapshot, encoding="utf-8") as handle:
        raw = json.load(handle)
    rows = raw.get("mounts", [])
    row = next((row for row in rows if row.get("id") == mount), None)
    if row is None:
        raise AssetError("image place is unavailable")
    kind = str(row.get("kind", ""))
    if kind not in {"", "media/image"}:
        raise AssetError("place is not an image folder")
    root = Path(row["root"]).resolve(strict=True)
    folder = (root / relative).resolve(strict=True)
    if not folder.is_relative_to(root) or not folder.is_dir():
        raise AssetError("image place is outside its grant or unavailable")
    files: list[Path] = []
    for directory, subdirs, names in os.walk(folder, followlinks=False):
        if not recursive:
            subdirs[:] = []
        for name in names:
            path = Path(directory) / name
            if (
                path.suffix.lower() in _EXTENSIONS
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
