"""Launch the installed, self-contained workflow compiler without searching PATH."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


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
        name = "workflow.exe" if os.name == "nt" else "workflow"
        executable = package.locate_file(f"dinkster_workflow/{name}")
        request = [action, str(args.file), args.engine, args.project, *(args.target or [])]
        return subprocess.run([str(executable), *request], check=False).returncode
    except (PackageNotFoundError, OSError):
        print(
            json.dumps(
                {
                    "ok": False,
                    "diagnostics": [
                        {
                            "code": "workflow.runtimeUnavailable",
                            "message": "Install the dinkster-workflow wheel for this platform.",
                        }
                    ],
                }
            )
        )
        return 1
