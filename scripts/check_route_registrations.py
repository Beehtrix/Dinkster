"""Ratchet HTTP route registrations made outside the declared-endpoint seam.

Routes are declared through dinkster_store.http_endpoints. Every other
registration (``*.router.add_*``, ``web.get(...)``-style route tables,
``RouteTableDef``) is counted per file and must equal the committed
allowlist. ``--write`` lowers the allowlist after routes move to the seam and
refuses to raise it; ``--baseline-ref`` refuses an allowlist edited above the
merge base's.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

SEAM = "packages/dinkster-supervisor/shared/dinkster_store/http_endpoints.py"
ALLOWLIST = Path("scripts/route-registration-allowlist.json")
ROUTER_CALLS = {
    "add_delete",
    "add_get",
    "add_head",
    "add_options",
    "add_patch",
    "add_post",
    "add_put",
    "add_resource",
    "add_route",
    "add_routes",
    "add_static",
    "add_view",
}
TABLE_CALLS = {
    "delete",
    "get",
    "head",
    "options",
    "patch",
    "post",
    "put",
    "route",
    "static",
    "view",
}


def _is_router(node: ast.expr) -> bool:
    name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
    return isinstance(name, str) and name.endswith("router")


def _is_registration(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute):
        if func.attr in ROUTER_CALLS and _is_router(func.value):
            return True
        if isinstance(func.value, ast.Name) and func.value.id == "web":
            return func.attr in TABLE_CALLS or func.attr == "RouteTableDef"
    return isinstance(func, ast.Name) and func.id == "RouteTableDef"


def scan(root: Path) -> dict[str, int]:
    sources = [
        root / "src",
        root / "packages/dinkster-supervisor/shared",
        *(path / "src" for path in sorted((root / "packages").iterdir())),
    ]
    counts: dict[str, int] = {}
    for source in sources:
        for file in sorted(source.rglob("*.py")) if source.is_dir() else ():
            relative = file.relative_to(root).as_posix()
            if relative == SEAM:
                continue
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=relative)
            count = sum(
                isinstance(node, ast.Call) and _is_registration(node) for node in ast.walk(tree)
            )
            if count:
                counts[relative] = count
    return counts


def _parse(raw: object) -> dict[str, int]:
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, dict) or not all(
        isinstance(path, str) and isinstance(count, int) and count > 0
        for path, count in files.items()
    ):
        raise ValueError("allowlist needs a 'files' object of positive counts")
    return files


def _baseline(root: Path, ref: str) -> dict[str, int] | None:
    base = subprocess.run(
        ["git", "merge-base", "HEAD", ref], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    shown = subprocess.run(
        ["git", "show", f"{base}:{ALLOWLIST.as_posix()}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    # The first commit that introduces the allowlist has no baseline.
    return _parse(json.loads(shown.stdout)) if shown.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--baseline-ref")
    args = parser.parse_args()
    root = args.root.resolve()
    path = root / ALLOWLIST
    allowed = _parse(json.loads(path.read_text(encoding="utf-8")))
    counts = scan(root)
    raised = {
        file: (count, allowed.get(file, 0))
        for file, count in counts.items()
        if count > allowed.get(file, 0)
    }
    if args.baseline_ref is not None:
        baseline = _baseline(root, args.baseline_ref)
        if baseline is not None:
            raised.update(
                {
                    file: (count, baseline.get(file, 0))
                    for file, count in allowed.items()
                    if count > baseline.get(file, 0)
                }
            )
    if raised:
        print("Route registrations outside dinkster_store.http_endpoints rose:", file=sys.stderr)
        for file, (count, ceiling) in sorted(raised.items()):
            print(f"  {file}: {count} > {ceiling}", file=sys.stderr)
        print(
            "Declare new routes with dinkster_store.http_endpoints.Routes and "
            "install_routes; extend the seam in the same change when it does not fit.",
            file=sys.stderr,
        )
        return 1
    if args.write:
        path.write_text(json.dumps({"files": counts}, indent=2, sort_keys=True) + "\n")
        return 0
    if counts != allowed:
        print(
            "Route registrations fell below scripts/route-registration-allowlist.json; "
            "lower it with `python scripts/check_route_registrations.py --write`.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
