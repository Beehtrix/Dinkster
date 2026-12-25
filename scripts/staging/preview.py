"""Reconstruct a preview from the desk's annotated tag, without release credentials."""

import json
import os
import re
import subprocess
from pathlib import Path

from dinkster_supervisor.security.signatures import canonical, parse_signed_json

from scripts.acquire_engine_bases import acquire
from scripts.build_release import sha256
from scripts.staging.engine import INPUTS, ROOT


def reviewed_selection(ref: str, commit: str) -> dict:
    if ref != f"refs/tags/engine-node-declaration-preview-{commit}":
        raise ValueError("expected the preview tag of the landed engine")
    tag = subprocess.check_output(["git", "cat-file", "tag", ref])
    header, message = tag.split(b"\n\n", 1)
    if header.decode().splitlines()[:3] != [
        f"object {commit}",
        "type commit",
        "tag " + ref.removeprefix("refs/tags/"),
    ]:
        raise ValueError("preview annotation targets a different source")
    approval = parse_signed_json(message)
    seal = approval["seal"]
    if not isinstance(seal, dict):
        raise ValueError("expected the selection workflow identity")
    revision = seal["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected the landed seal commit")
    for base, tip in [(commit, revision), (revision, "origin/feature/node-declaration")]:
        subprocess.run(["git", "merge-base", "--is-ancestor", base, tip], check=True)
    path = Path("scripts/staging/selection.json")
    data = subprocess.check_output(["git", "show", f"{revision}:{path}"])
    producers = parse_signed_json(data)["producers"]
    if not isinstance(producers, dict):
        raise ValueError("expected the reviewed producer identities")
    engine = producers["engine"]
    if engine["commit"] != commit or producers != {**INPUTS, "engine": engine}:
        raise ValueError("selection differs from the tagged engine and its reviewed inputs")
    path.write_bytes(data)
    path.with_name("seal.json").write_bytes(canonical(seal))
    return approval


def main() -> None:
    approval = reviewed_selection(os.environ["GITHUB_REF"], os.environ["GITHUB_SHA"])
    # Import only after materializing the reviewed data, never code from the seal revision.
    from scripts.staging import candidate, restore

    output = Path("candidate")
    output.mkdir()
    transfer = output / "transfer.json"
    transfer.write_bytes(canonical(approval["transfer"]))
    cache = output / "readback"
    restore.cold(cache, transfer, approval["sha256"])
    engine = json.loads(restore.PLAN)["producers"]["engine"]
    tools = output / "tools"
    subprocess.run(
        [
            "gh",
            "run",
            "download",
            str(engine["run"]),
            "-n",
            "supervisor-tools-release",
            "-D",
            tools,
        ],
        check=True,
    )
    digest = sha256(tools / "tools-manifest.json")
    if digest != approval["tools"]:
        raise ValueError("tools differ from reviewed manifest")
    proof = output / "tools.proof.json"
    endpoint = f"repos/Kosinkadink/Dinkster/attestations/sha256:{digest}"
    proof.write_bytes(
        subprocess.check_output(["gh", "api", endpoint, "--jq", ".attestations[0].bundle"])
    )
    bases = output / "bases"
    pins = json.loads((ROOT / "scripts/base_bundles.json").read_bytes())
    acquire(ROOT, [f"base-{variant}-{identity}" for variant, identity in pins.items()], bases)
    candidate.prepare(
        cache, tools, proof, bases, output, os.environ["DINKSTER_MINIMUM_DESKTOP_VERSION"]
    )


if __name__ == "__main__":
    main()
