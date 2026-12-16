"""Require storage mechanisms to use dinkster_store.primitives."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIMITIVES = "packages/dinkster-supervisor/shared/dinkster_store/primitives.py"
READ_ALLOWLIST = "scripts/storage-read-allowlist.json"
LIBRARY = "packages/dinkster-library/src/dinkster_library/"
ASSETS = "packages/dinkster-assets/src/dinkster_assets/"
MEMORY = "packages/dinkster-memory/src/dinkster_memory/"
SERVER = "packages/dinkster-server/src/dinkster_server/"
SUPERVISOR = "packages/dinkster-supervisor/src/dinkster_supervisor/"
WORKERS = "packages/dinkster-workers/src/dinkster_workers/"
READ_EXCEPTIONS = {
    ("src/dinkster/compose.py", "_installed_pack_spec", ".read_text"): (
        1,
        "Distribution metadata uses importlib's reader, including non-path distributions",
    ),
    ("src/dinkster/mounts_api.py", "handle_mount_import_file", "os.open"): (
        1,
        "Native import requires nonblocking no-follow opening and descriptor regular-file checks",
    ),
    ("src/dinkster/project_requirements.py", "load_project_requirements", ".read_bytes"): (
        1,
        "Authorized AssetRef reading preserves vault digest verification and library authority",
    ),
    ("src/dinkster/provider_credentials.py", "ProviderCredentials._read", "os.open"): (
        1,
        "Credentials require no-follow nonblocking opening and descriptor owner/link/mode checks",
    ),
    (
        "packages/dinkster-assets/src/dinkster_assets/revision.py",
        "_open_windows_file",
        "CreateFileW:1",
    ): (1, "Local asset revision identity requires write and deletion exclusion until close"),
    (LIBRARY + "_engine_lifetime.py", "_open", "os.open"): (
        1,
        "Permanent engine lock needs a read/write descriptor with nonblocking and no-follow flags",
    ),
    (LIBRARY + "_helper_locks.py", "_windows_open", "CreateFileW:7"): (
        1,
        "Library coordination needs native read/write creation and reparse-point identity checks",
    ),
    (LIBRARY + "_helper_locks.py", "_open_readonly", "os.open"): (
        1,
        "Permanent coordination identity is read through a no-follow native descriptor",
    ),
    (LIBRARY + "_helper_locks.py", "_move_history", "os.open"): (
        1,
        "Retired predecessor coordination is inspected through its no-follow native descriptor",
    ),
    (LIBRARY + "_helper_locks.py", "Coordination._validate_move", "os.open"): (
        1,
        "Move validation inspects the permanent source coordination descriptor without links",
    ),
    (LIBRARY + "_migration.py", "record_backup", "open:r+b"): (
        1,
        "Backup publication needs a writable descriptor for fsync, not a snapshot reader",
    ),
    (LIBRARY + "_migration.py", "_stage_working_state", "open:r+b"): (
        2,
        "Staged engine state and SQLite backups require writable fsync descriptors",
    ),
    (ASSETS + "file3d.py", "load_file3d", ".read_bytes"): (
        2,
        "Bound AssetRef and LocalAssetRef readers preserve digest or native revision authority",
    ),
    (ASSETS + "writer.py", "AssetWriter._open_lock_file", "os.open"): (
        1,
        "Permanent writer lock requires read/write creation with no-follow and identity checks",
    ),
    (ASSETS + "writer.py", "AssetWriter._open_windows_lock_file", "CreateFileW:0"): (
        1,
        "Writer lock initialization requires exclusive creation without following reparse points",
    ),
    (ASSETS + "writer.py", "AssetWriter._open_windows_lock_file", "CreateFileW:7"): (
        1,
        "Permanent writer coordination requires read/write access and native identity checks",
    ),
    (
        "packages/dinkster-image-document/src/dinkster_image_document/document.py",
        "ImageDocument.read_resource",
        ".read_bytes",
    ): (3, "AssetRef and binder readers preserve digest verification and asset authority"),
    (MEMORY + "system.py", "_read_cgroup_value", "pathlib.Path().read_bytes"): (
        1,
        "Linux kernel cgroup counters are not stored files Dinkster replaces",
    ),
    (MEMORY + "system.py", "_read_cgroup_v1_value", "pathlib.Path().read_bytes"): (
        1,
        "Linux kernel cgroup counters are not stored files Dinkster replaces",
    ),
    (MEMORY + "system.py", "_read_cgroup_stat", "pathlib.Path().read_text"): (
        1,
        "Linux kernel cgroup statistics are not stored files Dinkster replaces",
    ),
    (MEMORY + "system.py", "_cgroup_mounts", "pathlib.Path().read_text"): (
        1,
        "The Linux procfs mount table is not a stored file Dinkster replaces",
    ),
    (MEMORY + "system.py", "_linux_cgroup_paths", "pathlib.Path().read_text"): (
        1,
        "Linux procfs cgroup membership is not a stored file Dinkster replaces",
    ),
    (SERVER + "projects.py", "workflow_record_wire.read_facts", ".read_bytes"): (
        1,
        "Authorized AssetRef reading preserves vault digest verification and library authority",
    ),
    (SERVER + "projects.py", "project_needs.compute", ".read_bytes"): (
        1,
        "Authorized AssetRef reading preserves vault digest verification and library authority",
    ),
    (SERVER + "secrets.py", "SecretStore._cipher", "os.open"): (
        1,
        "Private keys require no-follow nonblocking opening and descriptor owner/link/mode checks",
    ),
    (SERVER + "secrets.py", "SecretStore._connection", "os.open"): (
        1,
        "SQLite creation requires a read/write no-follow descriptor with owner/link/mode checks",
    ),
    (
        "packages/dinkster-supervisor/shared/dinkster_store/__init__.py",
        "_sync_directory",
        "os.open",
    ): (
        1,
        "Durable store allocation requires a directory descriptor for fsync",
    ),
    (SUPERVISOR + "environment_downloads.py", "_append_stream", "open:None"): (
        1,
        "The dynamic mode selects append or write for download output, never a reader",
    ),
    (SUPERVISOR + "environment_space.py", "_windows_allocation", "CreateFileW:3"): (
        1,
        "Allocation measurement pins ancestors and excludes deletion with native reparse checks",
    ),
    (SUPERVISOR + "environment_space.py", "_allocation.visit", "os.open"): (
        1,
        "Extent measurement needs relative no-follow, no-atime, nonblocking native descriptors",
    ),
    (SUPERVISOR + "sqlite_runtime.py", "check", "open:r+b"): (
        1,
        "SQLite admission deliberately truncates and maps writable shared-memory recovery state",
    ),
    (WORKERS + "_pipe_transport.py", "prepare_child_pipes", "os.open"): (
        1,
        "Stdio isolation duplicates the native null-device descriptor; Dinkster never replaces it",
    ),
    (WORKERS + "accelerator.py", "_read_file", "pathlib.Path().read_text"): (
        1,
        "ROCm version inspection reads vendor installation metadata Dinkster never replaces",
    ),
    (WORKERS + "development_sources.py", "build_inputs", ".read_text"): (
        4,
        "Selected generation wheel manifests and constraints are fixed snapshot inputs",
    ),
    (WORKERS + "development_sources.py", "build_inputs", "pathlib.Path().read_text"): (
        1,
        "The installed lock belongs to the fixed selected generation, never replaced in place",
    ),
    (WORKERS + "development_sources.py", "build_inputs", ".read_bytes"): (
        1,
        "Selected library wheels are retained under their immutable content digest",
    ),
    (WORKERS + "pack_lock.py", "_wheel_requirements", "open:rb"): (
        1,
        "Wheel metadata reads immutable retained wheels or private completed downloads",
    ),
    (WORKERS + "produced_assets.py", "ProducedAssetAuthority.capture", "open:rb"): (
        1,
        "Transferred and source asset resolvers return immutable content-addressed files",
    ),
    (WORKERS + "sandbox.py", "_read_sysctl", "pathlib.Path().read_text"): (
        1,
        "Kernel sysctl files are never replaced by Dinkster",
    ),
    (WORKERS + "sandbox.py", "_wsl_host_paths", "pathlib.Path().read_text"): (
        1,
        "The kernel procfs mount table is never replaced by Dinkster",
    ),
    (WORKERS + "saved_artifacts.py", "_open_candidate", "os.open"): (
        1,
        "Saved-output authority requires a descriptor relative to pinned no-follow ancestors",
    ),
    (WORKERS + "saved_artifacts.py", "_open_candidate", "open:rb"): (
        1,
        "Saved-output identity validation retains native Windows deletion exclusion until close",
    ),
    (WORKERS + "windows_sandbox.py", "detect_windows_sandbox", "open:rb"): (
        1,
        "Executor verification retains native deletion exclusion while hashing the pinned binary",
    ),
}
REMEDIES = {
    "replace": "atomic_write or replace_file",
    "sqlite": "open_sqlite",
    "lock": "lock_file",
    "read": "open_read",
}


class Calls(ast.NodeVisitor):
    """Resolve imports and local callable aliases without matching source text."""

    def __init__(self, path: str = "") -> None:
        self.path = path
        self.bindings: dict[str, str] = {}
        self.constants: dict[str, str | int | None] = {}
        self.counts: Counter[str] = Counter()
        self.policy_counts: Counter[tuple[str, str, str]] = Counter()
        self.functions: list[str] = []
        self.fileio_class = False

    def constant(self, node: ast.AST) -> str | int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
            return node.value
        if isinstance(node, ast.Name):
            return self.constants.get(node.id)
        name = self.resolve(node)
        if name.startswith("os.O_"):
            # Symbolic bits keep this inventory independent of the host OS.
            return {"os.O_WRONLY": 1, "os.O_RDWR": 2, "os.O_DIRECTORY": 4}.get(name, 0)
        if (
            isinstance(node, ast.Call)
            and self.resolve(node.func) == "getattr"
            and len(node.args) >= 2
            and self.resolve(node.args[0]) == "os"
        ):
            attribute = self.constant(node.args[1])
            if isinstance(attribute, str) and attribute.startswith("O_"):
                return self.constant(ast.Attribute(value=node.args[0], attr=attribute))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left, right = self.constant(node.left), self.constant(node.right)
            if isinstance(left, int) and isinstance(right, int):
                return left | right
        return None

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
            if name == "importlib.resources.files":
                return "importlib.resources.Traversable()"
            if name == "super":
                return "super()"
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
                return (
                    "importlib.resources.Traversable()"
                    if self.resolve(node.func.value) == "importlib.resources.Traversable()"
                    else "pathlib.Path()"
                )
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if self.resolve(node.left).startswith("pathlib.Path()"):
                return "pathlib.Path()"
            if self.resolve(node.left) == "importlib.resources.Traversable()":
                return "importlib.resources.Traversable()"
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
                self.constants[target.id] = self.constant(node.value)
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
            self.constants[node.target.id] = (
                self.constant(node.value) if node.value is not None else None
            )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = self.bindings.copy()
        constants = self.constants.copy()
        self.functions.append(node.name)
        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            annotation = argument.annotation
            if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
                annotation = ast.parse(annotation.value, mode="eval").body
            name = self.resolve(annotation) if annotation else ""
            self.bindings[argument.arg] = "pathlib.Path()" if name == "pathlib.Path" else ""
            self.constants.pop(argument.arg, None)
        self.generic_visit(node)
        self.bindings = previous
        self.constants = constants
        self.functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        previous = self.bindings.copy()
        constants = self.constants.copy()
        previous_fileio = self.fileio_class
        self.fileio_class = any(self.resolve(base) == "io.FileIO" for base in node.bases)
        self.functions.append(node.name)
        self.generic_visit(node)
        self.functions.pop()
        self.bindings = previous
        self.constants = constants
        self.fileio_class = previous_fileio

    def is_read(self, node: ast.Call, name: str) -> bool:
        # PyAV receives already-open handles in this codebase.
        if name == "av.open":
            return False
        if name in {"dinkster_store.primitives.read_bytes", "dinkster_store.primitives.read_text"}:
            return False
        if name.endswith((".read_text", ".read_bytes")):
            return not name.startswith("importlib.resources.Traversable()")
        if name == "os.open":
            flags = next((kw.value for kw in node.keywords if kw.arg == "flags"), None)
            flags = flags if flags is not None else node.args[1] if len(node.args) > 1 else None
            value = self.constant(flags) if flags is not None else None
            return value is None or (isinstance(value, int) and not value & (1 | 4))
        if name.endswith(".CreateFileW"):
            access = self.constant(node.args[1]) if len(node.args) > 1 else None
            return access is None or isinstance(access, int) and bool(access & 0x80000000)
        constructor = self.fileio_class and name == "super().__init__"
        direct = (
            name
            in {
                "open",
                "builtins.open",
                "io.open",
                "io.FileIO",
                "pathlib.Path.open",
                "pathlib.PosixPath.open",
                "pathlib.WindowsPath.open",
            }
            or constructor
        )
        method = name.endswith(".open")
        if not direct and not method:
            return False
        position = 1 if direct else 0
        mode = next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
        mode = (
            mode if mode is not None else node.args[position] if len(node.args) > position else None
        )
        if mode is None:
            return direct or name.startswith("pathlib.Path()")
        value = self.constant(mode)
        if isinstance(value, str):
            return value in {"r", "rb", "rt", "r+", "r+b", "rb+", "rt+", "r+t"}
        # Dynamic modes on known file APIs need review; HTTP/archive opens do not.
        return direct or name.startswith("pathlib.Path()")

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
        if self.is_read(node, name):
            operation = name
            if name.endswith(".CreateFileW") and len(node.args) > 2:
                operation = f"CreateFileW:{self.constant(node.args[2])}"
            elif name != "os.open" and name.endswith(".open"):
                mode = next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
                mode = mode if mode is not None else node.args[0] if node.args else None
                operation = f"open:{self.constant(mode) if mode is not None else None}"
            policy = (self.path, ".".join(self.functions), operation)
            if policy in READ_EXCEPTIONS:
                self.policy_counts[policy] += 1
                if self.policy_counts[policy] > READ_EXCEPTIONS[policy][0]:
                    self.counts["read"] += 1
            else:
                self.counts["read"] += 1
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
            visitor = Calls(relative)
            visitor.visit(ast.parse(path.read_text("utf-8"), filename=relative))
            if visitor.counts:
                counts[relative] = dict(sorted(visitor.counts.items()))
    return dict(sorted(counts.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--baseline-ref")
    args = parser.parse_args()
    counts = inventory(ROOT)
    path = ROOT / READ_ALLOWLIST
    allowed = json.loads(path.read_text("utf-8"))["files"] if path.exists() else {}
    baseline = None
    if args.baseline_ref:
        base = subprocess.run(
            ["git", "merge-base", "HEAD", args.baseline_ref],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        shown = subprocess.run(
            ["git", "show", f"{base}:{READ_ALLOWLIST}"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if shown.returncode == 0:
            baseline = json.loads(shown.stdout)["files"]
    reads = {file: kinds["read"] for file, kinds in counts.items() if kinds.get("read")}
    raised = {
        file: (count, allowed.get(file, 0))
        for file, count in reads.items()
        if count > allowed.get(file, 0)
    }
    if args.write and not path.exists() and baseline is None:
        raised = {}
    if baseline is not None:
        raised.update(
            {
                file: (count, baseline.get(file, 0))
                for file, count in allowed.items()
                if count > baseline.get(file, 0)
            }
        )
    failed = False
    for path, primitives in counts.items():
        for primitive, count in primitives.items():
            if primitive == "read":
                continue
            print(
                f"{path}: {primitive} has {count} direct calls; "
                f"use dinkster_store.primitives.{REMEDIES[primitive]}"
            )
            failed = True
    for file, (count, ceiling) in sorted(raised.items()):
        print(f"{file}: direct reads rose: {count} > {ceiling}; use open_read")
    failed |= bool(raised)
    if args.write and not failed:
        (ROOT / READ_ALLOWLIST).write_text(
            json.dumps({"files": reads}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    elif reads != allowed:
        print(f"Refresh lowered direct-read counts with --write ({READ_ALLOWLIST})")
        failed = True
    for (file, function, operation), (limit, reason) in READ_EXCEPTIONS.items():
        print(f"Read policy exception: {file}:{function}: {operation} (max {limit}): {reason}")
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
