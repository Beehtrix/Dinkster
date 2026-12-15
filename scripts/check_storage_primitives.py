"""Ratchet direct storage mechanisms down as their owners adopt primitives."""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIMITIVES = "packages/dinkster-supervisor/shared/dinkster_store/primitives.py"
ALLOWLIST = ROOT / "scripts/storage_primitives_allowlist.json"
REMEDIES = {
    "replace": "atomic_write or replace_file",
    "sqlite": "open_sqlite",
    "lock": "lock_file",
}


class Calls(ast.NodeVisitor):
    """Resolve imports and local callable aliases without matching source text."""

    def __init__(self) -> None:
        self.bindings: dict[str, str] = {}
        self.counts: Counter[str] = Counter()

    def resolve(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return self.bindings.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{self.resolve(node.value)}.{node.attr}"
        if isinstance(node, ast.Call):
            name = self.resolve(node.func)
            if name in {"typing.cast", "cast"} and len(node.args) == 2:
                return self.resolve(node.args[1])
            if (
                name == "importlib.import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                return node.args[0].value
            if name in {"pathlib.Path", "pathlib.PosixPath", "pathlib.WindowsPath"}:
                return "pathlib.Path()"
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr
                in {
                    "with_name",
                    "with_suffix",
                    "resolve",
                    "absolute",
                    "joinpath",
                    "expanduser",
                }
                and (
                    node.func.attr in {"with_name", "with_suffix", "joinpath", "expanduser"}
                    or self.resolve(node.func.value).startswith("pathlib.Path()")
                )
            ):
                return "pathlib.Path()"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if self.resolve(node.left).startswith("pathlib.Path()"):
                return "pathlib.Path()"
        return ""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.bindings[alias.asname or alias.name.split(".")[0]] = (
                alias.name if alias.asname else alias.name.split(".")[0]
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.bindings[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def visit_Assign(self, node: ast.Assign) -> None:
        value = self.resolve(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.bindings[target.id] = value
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name):
            annotation = node.annotation
            if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
                annotation = ast.parse(annotation.value, mode="eval").body
            name = self.resolve(annotation)
            self.bindings[node.target.id] = (
                "pathlib.Path()"
                if name == "pathlib.Path"
                else self.resolve(node.value)
                if node.value is not None
                else ""
            )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = self.bindings.copy()
        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            name = self.resolve(argument.annotation) if argument.annotation else ""
            self.bindings[argument.arg] = "pathlib.Path()" if name == "pathlib.Path" else ""
        self.generic_visit(node)
        self.bindings = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        previous = self.bindings.copy()
        self.generic_visit(node)
        self.bindings = previous

    def visit_Call(self, node: ast.Call) -> None:
        name = self.resolve(node.func)
        if (
            name == "os.replace"
            or name
            in {
                "pathlib.Path.replace",
                "pathlib.PosixPath.replace",
                "pathlib.WindowsPath.replace",
            }
            or name.startswith("pathlib.Path()")
            and name.endswith(".replace")
        ):
            self.counts["replace"] += 1
        elif name == "sqlite3.connect":
            self.counts["sqlite"] += 1
        elif name in {"fcntl.flock", "fcntl.lockf", "msvcrt.locking"} or name.endswith(
            ".LockFileEx"
        ):
            self.counts["lock"] += 1
        self.generic_visit(node)


def inventory(root: Path) -> dict[str, dict[str, int]]:
    roots = [root / "src", root / "packages/dinkster-supervisor/shared"]
    roots.extend(sorted((root / "packages").glob("*/src")))
    counts: dict[str, dict[str, int]] = {}
    for directory in roots:
        for path in sorted(directory.rglob("*.py")):
            relative = path.relative_to(root).as_posix()
            if relative == PRIMITIVES:
                continue
            visitor = Calls()
            visitor.visit(ast.parse(path.read_text("utf-8"), filename=relative))
            if visitor.counts:
                counts[relative] = dict(sorted(visitor.counts.items()))
    return dict(sorted(counts.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the reviewed allowlist")
    args = parser.parse_args()
    counts = inventory(ROOT)
    if args.write:
        ALLOWLIST.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", "utf-8")
    allowed = json.loads(ALLOWLIST.read_text("utf-8"))
    failed = False
    for path, primitives in counts.items():
        for primitive, count in primitives.items():
            limit = allowed.get(path, {}).get(primitive, 0)
            if count > limit:
                print(
                    f"{path}: {primitive} has {count} direct calls (allowed {limit}); "
                    f"use dinkster_store.primitives.{REMEDIES[primitive]}"
                )
                failed = True
    totals: Counter[str] = Counter()
    for primitives in counts.values():
        totals.update(primitives)
    print(
        "Remaining direct storage calls: "
        + ", ".join(f"{primitive}={totals[primitive]}" for primitive in REMEDIES)
        + f" in {len(counts)} files"
    )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
