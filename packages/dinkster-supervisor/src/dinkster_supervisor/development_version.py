"""Development wheel identity, also used by the standalone release builder."""

import subprocess
from pathlib import Path


def development_version(root: Path, version: str, commit: str = "HEAD") -> str:
    major, minor, patch = (int(part) for part in version.split("."))
    # Main only advances by descendants; tags must not reset its version counter.
    count = subprocess.check_output(
        ["git", "-C", str(root), "rev-list", "--count", commit], text=True
    ).strip()
    return f"{major}.{minor}.{patch + 1}.dev{count}"
