"""Prepare Nightly release inputs only from verified public development objects."""

import argparse
import json
from pathlib import Path

from dinkster_supervisor.environment_channels import write_channel
from dinkster_supervisor.environment_state import Channel, write_document
from dinkster_supervisor.environment_tools import tools_reference, validate_tools_manifest
from dinkster_supervisor.security.signatures import canonical

from scripts.build_release import sha256
from scripts.staging import restore
from scripts.staging.provenance import verify


def prepare(cache: Path, tools: Path, proof: Path, bases: Path, output: Path, minimum: str) -> None:
    manifest = restore.checked(cache)
    producer = json.loads(restore.PLAN)["producers"]["engine"]
    path = tools / "tools-manifest.json"
    verify(path, "engine", producer, proof.read_bytes())
    digest = sha256(path)
    native: dict = validate_tools_manifest(path.read_bytes(), digest)
    if native["commit"] != producer["commit"] or native["version"] != producer["supervisor"]:
        raise ValueError("tools differ from the selected supervisor")
    for row in native["artifacts"]:
        archive = tools / row["name"]
        if archive.stat().st_size != row["size"] or sha256(archive) != row["sha256"]:
            raise ValueError("native tools differ from the attested manifest")
    paths = sorted(bases.glob("*/manifest.json"))
    if {p.parent.name for p in paths} != manifest["dependencies"].keys():
        raise ValueError("expected the complete set of selected bases")
    release = output / "release"
    release.mkdir(parents=True)
    (release / "release-manifest.json").write_bytes(canonical(manifest))
    for row in manifest["artifacts"]:
        (release / row["name"]).write_bytes((cache / "objects" / row["sha256"]).read_bytes())
    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(release.iterdir()))
    (release / "SHA256SUMS").write_text(sums, encoding="ascii")
    (output / "frontend.json").write_bytes(canonical(manifest["frontend"]))
    document = write_channel(
        release,
        paths,
        channel="nightly",
        output_root=output,
        minimum_desktop_version=minimum,
        frontend=manifest["frontend"],
    )
    label = f"{native['label']}-{digest[:8]}"
    url = f"https://releases.dinkster.org/tools/{label}"
    document["tools"] = tools_reference(
        dict(label=label, sha256=digest, release=url, manifest=url + "/tools-manifest.json")
    )
    Channel.parse(document)
    write_document(output / "channels/nightly.json", document)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("digest")
    parser.add_argument("tools", type=Path)
    parser.add_argument("proof", type=Path)
    parser.add_argument("bases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimum-desktop-version", required=True)
    args = parser.parse_args()
    cache = args.output / "readback"
    restore.cold(cache, args.transfer, args.digest)
    prepare(cache, args.tools, args.proof, args.bases, args.output, args.minimum_desktop_version)
