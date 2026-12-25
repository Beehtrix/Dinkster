"""Prepare a reviewed dev transfer without giving producer code storage access."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from dinkster_supervisor.security.signatures import canonical

from scripts.staging import upload
from scripts.staging.inventory import SELECTION, inventory
from scripts.staging.release_pair import preflight


def package(cache: Path, destination: Path, approved: str) -> None:
    """Retain only small metadata; fetch native and Python artifacts by producer run."""
    items = upload.transfer(cache, approved)
    destination.mkdir()
    (destination / "transfer.json").write_bytes((cache / "transfer.json").read_bytes())
    objects = destination / "objects"
    objects.mkdir()
    for key, row, body in items:
        if not key.endswith(".whl"):
            (objects / row["sha256"]).write_bytes(body)


def download(repo: str, run: int, name: str, directory: Path) -> None:
    subprocess.run(
        [
            "gh",
            "run",
            "download",
            str(run),
            "-R",
            "Kosinkadink/" + repo,
            "-n",
            name,
            "-D",
            directory,
        ],
        check=True,
    )


def verify(root: Path, approved: str) -> None:
    annotation = (root / "annotation.json").read_bytes()
    if upload.digest(annotation) != approved:
        raise ValueError("unexpected annotation")
    approval = json.loads(annotation)
    seal = approval["seal"]
    if not re.fullmatch("[a-f0-9]{40}", seal["commit"]):
        raise ValueError("invalid seal revision")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", seal["commit"], "origin/feature/node-declaration"],
        check=True,
    )
    SELECTION.write_bytes(subprocess.check_output(["git", "show", f"{seal['commit']}:{SELECTION}"]))
    SELECTION.with_name("seal.json").write_bytes(canonical(seal))
    producers = inventory(Path.cwd())["producers"]
    engine = producers["engine"]
    if canonical(approval["transfer"]) != (root / "transfer.json").read_bytes():
        raise ValueError("receipt differs from approved transfer")
    tools = Path("native")
    download("Dinkster", engine["run"], "supervisor-tools-release", tools)
    manifest = tools / "tools-manifest.json"
    inputs = Path("inputs")
    download("Dinkster", engine["run"], "engine", inputs)
    download("Dinkster-Frontend", producers["editor"]["run"], "editor", inputs)
    for wheel in inputs.glob("*.whl"):
        body = wheel.read_bytes()
        (root / "objects" / upload.digest(body)).write_bytes(body)
    from scripts.staging import restore
    from scripts.staging.provenance import verify as verify_proof

    for row in approval["transfer"]:
        path = root / "objects" / row["sha256"]
        key = row["key"]
        if not path.exists() and Path(key).name.startswith(
            ("dinkster_workflow_runtime-", "dinkster_inference-")
        ):
            path.write_bytes(upload.readback(upload.PREFIX + key, row))
        for name in restore.SEAL_FILES:
            if key == restore.PREFIX + name:
                (root / name).write_bytes(path.read_bytes())
    restore.handoff(root)
    if upload.digest((root / "transfer.json").read_bytes()) != approval["sha256"]:
        raise ValueError("sealed receipt differs from approved transfer")
    verify_proof(manifest, "engine", engine, (root / "tools.proof.json").read_bytes())
    selected = json.loads(restore.PLAN)["objects"][restore.PREFIX + "manifest.json"]
    preflight(
        annotation,
        approved,
        (root / "objects" / selected["sha256"]).read_bytes(),
        manifest.read_bytes(),
        issue=False,
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print("digest=" + approval["sha256"], file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--package", type=Path)
    args = parser.parse_args()
    if args.package:
        package(args.directory, args.package, args.digest)
    else:
        verify(args.directory, args.digest)
