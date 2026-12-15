"""Stop multi-thousand-line modules and functions from building up.

This is a backstop, not a style target: cohesive code is not split to satisfy
it. A module past MAX_MODULE_LINES or a function past MAX_FUNCTION_LINES is
recorded in module_size_ceilings.json with a ceiling a little above its size,
and fails only when it grows past that ceiling. A unit that is right at a
larger size gets its entry added or raised by a hand edit a reviewer sees.
After a split, --write lowers the ceilings so the gain is kept.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CEILINGS = ROOT / "scripts/module_size_ceilings.json"
MAX_MODULE_LINES = 3000
MAX_FUNCTION_LINES = 500
# A recorded ceiling leaves between half a step and a step and a half of room,
# so a small fix in a recorded unit passes and a feature-sized addition fails.
MODULE_STEP = 100
FUNCTION_STEP = 50


class Functions(ast.NodeVisitor):
    """Measure every function under its qualified name."""

    def __init__(self) -> None:
        self.scope: list[str] = []
        self.sizes: dict[str, int] = {}

    def _enter(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        if not isinstance(node, ast.ClassDef):
            name = ".".join(self.scope)
            lines = (node.end_lineno or node.lineno) - node.lineno + 1
            # Redefinitions under one name (overloads, platform branches) share a ceiling.
            self.sizes[name] = max(self.sizes.get(name, 0), lines)
        self.generic_visit(node)
        self.scope.pop()

    visit_ClassDef = _enter
    visit_FunctionDef = _enter
    visit_AsyncFunctionDef = _enter


def measure(root: Path) -> dict[str, int]:
    """Sizes of every unit above its default limit, keyed `path` or `path::function`."""
    roots = [root / "src", root / "packages/dinkster-supervisor/shared"]
    roots.extend(sorted((root / "packages").glob("*/src")))
    sizes: dict[str, int] = {}
    for directory in roots:
        for path in sorted(directory.rglob("*.py")):
            relative = path.relative_to(root).as_posix()
            text = path.read_text("utf-8")
            lines = len(text.splitlines())
            if lines > MAX_MODULE_LINES:
                sizes[relative] = lines
            functions = Functions()
            functions.visit(ast.parse(text, filename=relative))
            for name, length in functions.sizes.items():
                if length > MAX_FUNCTION_LINES:
                    sizes[f"{relative}::{name}"] = length
    return sizes


def limit_for(unit: str) -> int:
    return MAX_FUNCTION_LINES if "::" in unit else MAX_MODULE_LINES


def ceiling_for(unit: str, size: int) -> int:
    step = FUNCTION_STEP if "::" in unit else MODULE_STEP
    return -(-(size + step // 2) // step) * step


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="lower recorded ceilings toward current sizes and drop units now within the limits",
    )
    args = parser.parse_args()
    sizes = measure(ROOT)
    recorded: dict[str, int] = json.loads(CEILINGS.read_text("utf-8"))
    if args.write:
        recorded = {
            unit: min(ceiling, ceiling_for(unit, sizes[unit]))
            for unit, ceiling in recorded.items()
            if unit in sizes
        }
        CEILINGS.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n", "utf-8")
    failed = False
    for unit, size in sorted(sizes.items()):
        ceiling = recorded.get(unit)
        if ceiling is None:
            print(
                f"{unit}: {size} lines exceeds the limit of {limit_for(unit)}; "
                "put the addition where it belongs, or record this unit by hand "
                f"in {CEILINGS.name} if it is right at this size"
            )
            failed = True
        elif size > ceiling:
            print(
                f"{unit}: {size} lines exceeds its ceiling of {ceiling}; "
                "put the addition in the module or function it belongs to, or raise "
                f"the entry by hand in {CEILINGS.name} if this unit is right at this size"
            )
            failed = True
    modules = sum("::" not in unit for unit in recorded)
    print(f"Recorded large units: {modules} modules, {len(recorded) - modules} functions")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
