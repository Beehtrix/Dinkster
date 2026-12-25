"""Prepare and launch the browser editor from a source checkout."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    subprocess.run(args, cwd=cwd, env=env, check=True)


def open_browser_when_ready(url: str) -> None:
    for _attempt in range(600):
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=0.5) as response:
                if response.status == 200 and json.load(response)["ok"] is True:
                    webbrowser.open(url)
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3639)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")

    if not shutil.which("uv"):
        raise RuntimeError("uv is required; install it and restart your terminal")

    home = Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
    environment = dict(os.environ)
    environment.setdefault("DINKSTER_LIBRARY_ROOT", str(home / "library"))
    develop = str(ROOT / "scripts/develop.py")
    run(
        sys.executable,
        develop,
        "setup",
        "--port",
        str(args.port),
        "--yes",
        env=environment,
    )
    run(sys.executable, develop, "stop", "--yes", env=environment)
    launch = [sys.executable, develop, "start", "--port", str(args.port), "--yes"]
    url = f"http://127.0.0.1:{args.port}"
    print(f"Development editor: {url}", flush=True)
    run(*launch, env=environment)
    if not args.no_browser:
        open_browser_when_ready(url)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
