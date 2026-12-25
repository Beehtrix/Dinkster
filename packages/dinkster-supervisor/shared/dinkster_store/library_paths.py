"""Resolve the runtime library default without changing explicit bindings."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_LIBRARY_DIRECTORY = "dinkster-library"


def default_library_root(root: Path) -> str:
    """Preserve explicit paths and the empty value that disables persistence."""
    return os.environ.get("DINKSTER_LIBRARY_ROOT", str(root / DEFAULT_LIBRARY_DIRECTORY))


def resolved_library_root(root: Path) -> Path | None:
    """Resolve an enabled runtime library; disabled persistence has no folder."""
    selected = default_library_root(root)
    return Path(selected).resolve() if selected else None
