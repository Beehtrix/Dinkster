"""Select pull-request CI lanes from changed paths."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

_SHARED_TRIGGERS = (
    "pyproject.toml",
    "uv.lock",
    ".github/workflows/ci.yml",
    "tools/ci_selection.py",
)

_LIBRARY_LOCK_PREFIXES = (
    *_SHARED_TRIGGERS,
    "packages/dinkster-library/",
    "packages/dinkster-supervisor/shared/dinkster_store/",
    "tests/test_library_helper.py",
)

_CONTRIBUTOR_SETUP_PREFIXES = (
    *_SHARED_TRIGGERS,
    "scripts/develop.py",
    "scripts/prepare_validation_inputs.py",
    "scripts/base_bundles.json",
    ".github/actions/",
    "packages/dinkster-supervisor/",
    "tools/evidence",
)

_LIBRARY_LINK_PREFIXES = (
    *_SHARED_TRIGGERS,
    "packages/dinkster-library/",
    "packages/dinkster-assets/",
    "packages/dinkster-server/",
    "src/dinkster/",
    "tests/test_serve.py",
    "tests/test_library_helper.py",
    "tests/test_library_migration.py",
    "tests/test_workflow_requirements.py",
    "tests/test_mounts.py",
)

_CATALOG_PREFIXES = (
    *_SHARED_TRIGGERS,
    ".github/ci-siblings.json",
    ".github/workflows/full-validation.yml",
    "packages/dinkster-schema/",
    "packages/dinkster-api/",
    "packages/dinkster-registry/",
    "packages/dinkster-workers/",
    "packages/dinkster-engine/",
    "src/dinkster/",
    "scripts/export_default_catalog.py",
    "tools/validate_default_catalog",
)


def _matches(paths: list[str], prefixes: tuple[str, ...]) -> bool:
    return any(path == prefix or path.startswith(prefix) for path in paths for prefix in prefixes)


def select(_root: Path, paths: list[str]) -> dict[str, object]:
    code = [
        path for path in paths if not (path.endswith((".md", ".rst")) or path.startswith("docs/"))
    ]
    return {
        "docs": not code,
        "engine": bool(code),
        "library_locks": _matches(code, _LIBRARY_LOCK_PREFIXES),
        "contributor_setup": _matches(code, _CONTRIBUTOR_SETUP_PREFIXES),
        "library_links": _matches(code, _LIBRARY_LINK_PREFIXES),
        "catalog": _matches(code, _CATALOG_PREFIXES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base")
    args = parser.parse_args()
    root = Path.cwd()
    paths = (
        subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", args.base, "HEAD"], text=True
        ).split("\0")
        if args.base
        else ["pyproject.toml"]
    )
    plan = select(root, list(filter(None, paths)))
    print(json.dumps(plan, sort_keys=True))
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            for key, value in plan.items():
                output.write(f"{key}={json.dumps(value)}\n")


if __name__ == "__main__":
    main()
