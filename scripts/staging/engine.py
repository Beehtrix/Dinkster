"""Produce paired dev wheels without a release tag or package publisher."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

from scripts import build_release as release
from scripts.staging.provenance import verify

INPUTS = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
ROOT = Path(__file__).resolve().parents[2]


def editor_pin(path: Path) -> dict:
    expected = INPUTS["editor"]
    verify(path, "editor", expected, (path.parent / "editor.json").read_bytes())
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("dinkster_frontend/manifest.json"))
    if (
        manifest["commit"] != expected["commit"]
        or manifest["workflowVersion"] != expected["version"]
    ):
        raise ValueError("editor and compiler source differ")
    return {
        "repository": "Kosinkadink/Dinkster-Frontend",
        "version": expected["version"],
        "engineApi": manifest["engineApi"],
        "size": path.stat().st_size,
        "sha256": release.sha256(path),
    }


def build(inputs: Path, output: Path, revision: int) -> None:
    [editor] = inputs.glob("dinkster_frontend-*.whl")
    pin = editor_pin(editor)

    def stamp(project=None):
        return release.development_version(ROOT, project).split(".dev")[0] + f".dev{revision}"

    with release.versioned_sources(
        ROOT, stamp(), supervisor_version=stamp("dinkster-supervisor")
    ) as staged:
        release.verify_and_extract(
            editor.read_bytes(), pin, staged / "src/dinkster/frontend_bundle/static"
        )
        for project in release.PUBLISHED_PROJECTS:
            subprocess.run(
                [
                    "uv",
                    "build",
                    "--package",
                    project,
                    "--wheel",
                    "--out-dir",
                    str(output.resolve()),
                ],
                cwd=staged,
                check=True,
            )
    release.validate_engine_wheels(list(output.glob("*.whl")))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
