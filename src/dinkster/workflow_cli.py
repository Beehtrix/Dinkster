"""Launch the installed, self-contained workflow compiler without searching PATH."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sysconfig
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from pathlib import Path

from dinkster_store.primitives import open_read, read_bytes


def _digest(package: Distribution, path: str) -> str:
    for entry in package.files or ():
        if entry.as_posix() == path and entry.hash and entry.hash.mode == "sha256":
            return entry.hash.value
    raise ValueError(f"No installed digest for {path}")


def saved_workflow(arguments: list[str]) -> int:
    action = arguments[0]
    parser = argparse.ArgumentParser(
        prog=f"dinkster workflow {action}",
        description="Check admission without queueing"
        if action == "check"
        else "Queue once and wait for terminal results",
        allow_abbrev=False,
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--engine", required=True, help="engine origin (HTTPS or HTTP loopback)")
    parser.add_argument("--project", required=True, help="existing project ID")
    parser.add_argument("--target", action="append", help="occurrence key, e.g. n0.n1 (repeatable)")
    args = parser.parse_args(arguments[1:])
    try:
        package = distribution("dinkster-workflow")
        platlib = Path(sysconfig.get_path("platlib")).resolve()
        if Path(str(package.locate_file(""))).resolve() != platlib:
            raise ValueError("Workflow compiler must belong to this installation")
        manifest = Path(__file__).with_name("frontend_bundle") / "manifest.json"
        if (
            manifest.is_file()
            and json.loads(read_bytes(manifest)).get("workflowVersion") != package.version
        ):
            raise ValueError("Mismatched workflow compiler")
        name = "workflow.exe" if os.name == "nt" else "workflow"
        request = [action, str(args.file), args.engine, args.project, *(args.target or [])]
        if re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", package.version):
            runtime = package
            path = f"dinkster_workflow/{name}"
        else:
            runtime = distribution("dinkster-workflow-runtime")
            if Path(str(runtime.locate_file(""))).resolve() != platlib:
                raise ValueError("Workflow runtime must belong to this installation")
            if f"dinkster-workflow-runtime=={runtime.version}" not in (package.requires or ()):
                raise ValueError("Mismatched workflow runtime")
            path = f"dinkster_workflow_runtime/{name}"
            request.insert(0, _digest(package, "dinkster_workflow/workflow.cjs"))
        executable = platlib / path
        with open_read(executable, "rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").digest()
        if base64.urlsafe_b64encode(actual).decode().rstrip("=") != _digest(runtime, path):
            raise ValueError("Invalid workflow runtime")
        env = os.environ.copy()
        env.pop("NODE_OPTIONS", None)
        env.pop("NODE_PATH", None)
        return subprocess.run([str(executable), *request], env=env, check=False).returncode
    except (PackageNotFoundError, OSError, ValueError):
        print(
            json.dumps(
                {
                    "ok": False,
                    "diagnostics": [
                        {
                            "code": "workflow.runtimeUnavailable",
                            "message": "Reinstall the workflow compiler and runtime.",
                        }
                    ],
                }
            )
        )
        return 1
