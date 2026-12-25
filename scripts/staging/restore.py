"""Verify the staging seal, recheck every producer and materialize a hash-only install."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from dinkster_supervisor.environment_artifacts import engine_constraints, validate_manifest
from dinkster_supervisor.environment_constraints import selected_wheel_requirements
from dinkster_supervisor.environment_downloads import fetch_artifact
from dinkster_supervisor.environment_frontend import frontend_requirements
from dinkster_supervisor.security.signatures import canonical, verify_envelope

from scripts.staging import upload
from scripts.staging.assemble import identify, pages
from scripts.staging.engine import INPUTS, editor_pin
from scripts.staging.provenance import FRONTEND, ROLES, verify

SEAL = json.loads(Path(__file__).with_name("seal.json").read_bytes())
PLAN = Path(__file__).with_name("selection.json").read_bytes()
PREFIX = "snapshots/" + json.loads(PLAN)["producers"]["engine"]["version"] + "/"
SEAL_FILES = ("staging.pub", "selection.proof.json", "selection.signed.json")


def checked(cache: Path) -> dict:
    proof = (cache / "selection.proof.json").read_bytes()
    for name in ("staging.pub", "selection.signed.json"):
        verify(cache / name, "selection", SEAL, proof)
    public = (cache / "staging.pub").read_bytes()
    plan = verify_envelope(
        (cache / "selection.signed.json").read_bytes(),
        {"sha256:" + hashlib.sha256(public).hexdigest(): public},
    )
    if canonical(plan) != PLAN or plan["format"] != "dinkster.staging/1":
        raise ValueError("not the reviewed staging selection")
    reviewed = json.loads(PLAN)
    records = reviewed["objects"]

    def read(key):
        row = records[key]
        data = (cache / "objects" / row["sha256"]).read_bytes()
        if len(data) != row["size"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"corrupt staging object: {key}")
        return data

    with tempfile.TemporaryDirectory() as work:
        inputs = Path(work)
        for key in records:
            data = read(key)
            if key.startswith("objects/"):
                (inputs / Path(key).name).write_bytes(data)
        for role in [*INPUTS, "engine"]:
            (inputs / f"{role}.json").write_bytes(read(PREFIX + role + ".proof.json"))
        engine = reviewed["producers"]["engine"]
        rows = identify(inputs, engine)
        editor = editor_pin(next(inputs.glob("dinkster_frontend-*.whl")))
    for key, page in pages(rows).items():
        if read(key) != page:
            raise ValueError("index differs from producer evidence")
    blob = read(PREFIX + "manifest.json")
    manifest: dict = validate_manifest(blob, "sha256:" + hashlib.sha256(blob).hexdigest(), None)
    editor["url"] = next(r["url"] for r in rows if r["name"] == FRONTEND)
    if (
        manifest["commit"] != engine["commit"]
        or manifest["inferenceCommit"] != INPUTS["inference"]["commit"]
        or manifest["frontend"] != editor
        or canonical(editor) != read(PREFIX + "frontend.json")
    ):
        raise ValueError("staged engine or frontend identity changed")
    for selection in manifest["dependencies"].values():
        for wheel in selection["wheels"]:
            if wheel["name"] in ROLES and wheel not in rows:
                raise ValueError("unauthenticated managed dependency")
    expected = [
        dict(name=r["filename"], sha256=r["sha256"], size=r["size"], url=r["url"], index=r["index"])
        for r in rows
        if ROLES[r["name"]] == "engine"
    ]
    if [a for a in manifest["artifacts"] if a["name"].endswith(".whl")] != expected:
        raise ValueError("engine artifacts differ from publisher proofs")
    return manifest


def handoff(cache: Path) -> None:
    checked(cache)
    records = json.loads(PLAN)["objects"]
    items = []
    for group in ("objects/", "versions/", "indexes/", "snapshots/"):
        items.extend(dict(key=k, **v) for k, v in records.items() if k.startswith(group))
    for name in SEAL_FILES:
        body = (cache / name).read_bytes()
        sha = upload.digest(body)
        (cache / "objects" / sha).write_bytes(body)
        items.append(
            dict(
                key=PREFIX + name,
                sha256=sha,
                size=len(body),
                media="application/json" if name.endswith(".json") else "application/octet-stream",
            )
        )
    data = canonical(items)
    (cache / "transfer.json").write_bytes(data)
    print(upload.digest(data))


def cold(cache: Path, transfer: Path, digest: str) -> None:
    data = transfer.read_bytes()
    if upload.digest(data) != digest:
        raise ValueError("unreviewed transfer")
    (cache / "objects").mkdir(parents=True)
    transfer_rows = json.loads(data)
    reviewed = json.loads(PLAN)["objects"]
    keys = set(reviewed) | {PREFIX + name for name in SEAL_FILES}
    if len(transfer_rows) != len(keys) or {r["key"] for r in transfer_rows} != keys:
        raise ValueError("transfer does not cover the sealed selection")
    for row in transfer_rows:
        key = row["key"]
        if key in reviewed and row != dict(key=key, **reviewed[key]):
            raise ValueError("transfer differs from selection")
        body = upload.readback(upload.PREFIX + key, row)
        if key in {PREFIX + name for name in SEAL_FILES}:
            (cache / Path(key).name).write_bytes(body)
        else:
            (cache / "objects" / row["sha256"]).write_bytes(body)
    checked(cache)


def install(cache: Path, variant: str, python: Path, offline: bool) -> None:
    manifest = checked(cache)
    wheels = cache / "wheels"
    out = cache / "objects"
    for key, row in json.loads(PLAN)["objects"].items():
        if key.startswith("objects/"):
            dest = wheels / Path(key).name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes((out / row["sha256"]).read_bytes())
    for row in manifest["dependencies"][variant]["wheels"]:
        if row["name"] in ROLES:
            continue
        name = row["filename"]
        source = str(wheels.resolve()) if offline else row["url"].rsplit("/", 1)[0]
        fetch_artifact((source,), name, wheels / name, row["sha256"], row["size"])
    requirements = frontend_requirements(engine_constraints(manifest, variant), manifest)
    pins, _ = selected_wheel_requirements(python, requirements, [wheels])
    path = cache / (variant + ".txt")
    path.write_text(pins)
    subprocess.run(
        [
            "uv",
            "pip",
            "sync",
            "--python",
            str(python),
            "--offline",
            "--no-cache",
            "--no-index",
            "--require-hashes",
            str(path),
        ],
        check=True,
    )
    subprocess.run(["uv", "pip", "check", "--python", str(python)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--python", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--handoff", action="store_true")
    mode.add_argument("--cold", nargs=2, metavar=("TRANSFER", "SHA256"))
    args = parser.parse_args()
    if args.handoff:
        handoff(args.cache)
    else:
        if not args.python or not args.variant:
            parser.error("supply an isolated --python and --variant")
        if args.cold:
            cold(args.cache, Path(args.cold[0]), args.cold[1])
        install(args.cache, args.variant, args.python, args.offline)
