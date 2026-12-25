"""Ban HTTP route registrations outside dinkster_store.http_endpoints."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

SEAM = "packages/dinkster-supervisor/shared/dinkster_store/http_endpoints.py"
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    counts = scan(args.root.resolve())
    if counts:
        print("Route registrations outside dinkster_store.http_endpoints:", file=sys.stderr)
        for file, count in sorted(counts.items()):
            print(f"  {file}: {count}", file=sys.stderr)
        print(
            "Declare new routes with dinkster_store.http_endpoints.Routes and "
            "install_routes; extend the seam in the same change when it does not fit.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
