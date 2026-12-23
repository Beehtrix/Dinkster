"""Disposable, vault-local video pictures. Never traverse the original asset store."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from dinkster_store.primitives import atomic_write, lock_file, open_read, read_bytes, read_text

from .asset_identity import digest_bytes, require_digest

if TYPE_CHECKING:
    from dinkster_values.registry import Rendition

MAX_BYTES = 1024**3
MAX_FILES = 4096
FREE_RESERVE = 512 * 1024**2
_ENTRY = re.compile(
    r"(?:preview|fragmented|indexed|frame-[0-9.e+\-]+s?(?:-by-?[0-9]+)?)(?:-[0-9a-f]{64})?(?:\.json)?"
)


class VideoCache:
    def __init__(self, root: Path, digest: str, edits: Sequence[Mapping[str, object]]) -> None:
        self.root = root / "v3"
        identity = require_digest(digest)[7:]
        self.directory = self.root / identity[:2] / identity
        for directory in (root, self.root, self.directory.parent, self.directory):
            if directory.is_symlink() or directory.is_junction():
                raise OSError("redirected video cache directory")
        self.root.mkdir(parents=True, exist_ok=True)
        self.suffix = ""
        if edits:
            self.suffix = (
                "-" + digest_bytes(json.dumps(edits, sort_keys=True, allow_nan=False).encode())[7:]
            )

    def path(self, key: str) -> Path:
        return self.directory / (key + self.suffix)

    @contextmanager
    def producer(self, key: str) -> Generator[None]:
        from dinkster_values.media_work import check_media_work

        # A fixed set of locks avoids one permanent inode per scrub timestamp.
        stripe = digest_bytes((self.directory.name + key + self.suffix).encode())[7:9]
        with lock_file(self.root / f"{stripe}.lock", on_contention=lambda _: check_media_work()):
            check_media_work()
            yield

    def read(self, key: str) -> Rendition | None:
        from dinkster_values.registry import Rendition
        from dinkster_video_runtime.renditions import frame_png_reader

        target = self.path(key)
        try:
            if target.is_symlink():
                return None
            if not key.startswith("frame-"):
                data = read_bytes(target)
                result = Rendition("preview", "video/mp4", data)
            else:
                sidecar = Path(f"{target}.json")
                if sidecar.is_symlink():
                    return None
                timing = json.loads(read_text(sidecar))
                index = int(timing["index"]) if timing["index"] is not None else None
                selector = key.removeprefix("frame-")
                if selector.isdecimal() and index != int(selector):
                    # Old renderers aliased invalid ordinals to the last frame.
                    return None
                if not target.exists() and index is not None:
                    target = self.path(f"frame-{index}")
                    if target.is_symlink():
                        return None
                reader = frame_png_reader.get()
                if reader is None:
                    data = read_bytes(target)
                else:
                    with open_read(target, "rb", buffering=0) as handle:
                        data = reader(handle)
                result = Rendition("frame", "image/png", data, index, timing["time"])
                with suppress(OSError):
                    os.utime(sidecar, follow_symlinks=False)
            with suppress(OSError):
                os.utime(target, follow_symlinks=False)
            return result
        except (OSError, KeyError, ValueError, TypeError):
            return None

    def store(self, key: str, result: Rendition) -> bool:
        target = self.path(key)
        files: dict[Path, bytes] = {}
        if result.frame_time is not None:
            canonical = (
                self.path(f"frame-{result.frame_index}")
                if result.frame_index is not None
                else target
            )
            timing = json.dumps(
                {"index": result.frame_index, "time": result.frame_time}, allow_nan=False
            ).encode()
            files[canonical] = result.data
            files[Path(f"{canonical}.json")] = timing
            files[Path(f"{target}.json")] = timing
        else:
            files[target] = result.data
        try:
            # Serialize admission, never rendering. Readers own their bytes even
            # after eviction. A missing alias or sidecar is a conservative miss.
            with lock_file(self.root / "budget.lock", timeout=0.5):
                if not self._admit(files):
                    return False
                for path, data in files.items():
                    if not path.exists():
                        atomic_write(path, data, durable=False)
                return True
        except OSError:
            return False

    def _admit(self, files: dict[Path, bytes]) -> bool:
        needed = sum(len(data) for path, data in files.items() if not path.exists())
        if needed > MAX_BYTES or shutil.disk_usage(self.root).free < FREE_RESERVE + needed:
            return False
        total = sum(map(len, files.values()))
        count = len(files)
        victims: list[tuple[float, Path, int]] = []
        for directory, children, names in self.root.walk():
            depth = len(directory.relative_to(self.root).parts)
            if depth < 2:
                pattern = r"[0-9a-f]{2}" if not depth else r"[0-9a-f]{64}"
                children[:] = [
                    name
                    for name in children
                    if re.fullmatch(pattern, name) and not (directory / name).is_junction()
                ]
                continue
            children.clear()
            for name in names:
                path = directory / name
                if path in files or not _ENTRY.fullmatch(name):
                    continue
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    continue
                total += info.st_size
                count += 1
                # Keep a recently advertised native source available between ranges.
                if name.startswith(("indexed-", "preview")) and info.st_mtime > time.time() - 120:
                    continue
                victims.append((info.st_mtime, path, info.st_size))
        for _, path, size in sorted(victims):
            if total <= MAX_BYTES and count <= MAX_FILES:
                break
            path.unlink(missing_ok=True)
            total -= size
            count -= 1
        return total <= MAX_BYTES and count <= MAX_FILES
