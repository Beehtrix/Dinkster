"""Desk-only preflight for a reviewed Nightly. Never create the preview trigger."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

from dinkster_supervisor.environment_channels import engine_publication_names
from dinkster_supervisor.environment_tools import validate_tools_manifest
from dinkster_supervisor.security.signatures import canonical, parse_signed_json

REPOSITORY = "Kosinkadink/Dinkster"
REMOTE = f"https://github.com/{REPOSITORY}.git"
BRANCH = "refs/heads/feature/node-declaration"


def release_pair(
    annotation: bytes, reviewed_sha256: str, engine: bytes, tools: bytes
) -> tuple[str, dict[str, bytes]]:
    if hashlib.sha256(annotation).hexdigest() != reviewed_sha256:
        raise ValueError("unreviewed preview annotation")
    approval: dict = parse_signed_json(annotation)
    if hashlib.sha256(canonical(approval["transfer"])).hexdigest() != approval["sha256"]:
        raise ValueError("transfer differs from the reviewed digest")
    revision = approval["seal"]["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("invalid seal commit")
    selection: dict = parse_signed_json(
        subprocess.check_output(["git", "show", f"{revision}:scripts/staging/selection.json"])
    )
    producer = selection["producers"]["engine"]
    commit, version = producer["commit"], producer["version"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(
        r"\d+\.\d+\.\d+\.dev\d+", version
    ):
        raise ValueError("expected a development producer")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, revision], check=True)
    key = f"snapshots/{version}/manifest.json"
    record = selection["objects"][key]
    digest = hashlib.sha256(engine).hexdigest()
    manifest = parse_signed_json(engine)
    native = validate_tools_manifest(tools, approval["tools"])
    if (
        record["sha256"] != digest
        or [row for row in approval["transfer"] if row["key"] == key] != [dict(record, key=key)]
        or manifest["commit"] != commit
        or manifest["version"] != version
        or not manifest.get("label")
        or native["commit"] != commit
        or native["version"] != producer["supervisor"]
    ):
        raise ValueError("release pair differs from the reviewed selection")
    _, tag = engine_publication_names(manifest, "sha256:" + digest, "nightly")
    return commit, {
        tag: json.dumps(
            dict(version=version, commit=commit, manifest=digest), separators=(",", ":")
        ).encode(),
        f"tools-{native['label']}-{approval['tools'][:8]}": json.dumps(
            dict(version=native["version"], sourceCommit=commit, manifest=approval["tools"])
        ).encode(),
    }


def release_exists(tag: str) -> bool:
    endpoint = f"repos/{REPOSITORY}/releases/tags/{quote(tag, safe='')}"
    result = subprocess.run(
        ["gh", "api", "--hostname", "github.com", endpoint], capture_output=True, check=False
    )
    if result.returncode == 0:
        return True
    if json.loads(result.stdout).get("status") != "404":
        result.check_returncode()
    return False


def inspect_refs(commit: str, messages: dict[str, bytes], revision: str) -> dict[str, str]:
    refs = [f"refs/tags/{tag}" for tag in messages]
    lines = subprocess.check_output(["git", "ls-remote", "--refs", REMOTE, BRANCH, *refs])
    remote = {ref: oid for oid, ref in (line.split() for line in lines.decode().splitlines())}
    tip = remote.pop(BRANCH)
    # Fetch objects only, without importing tags or updating the issuer's checkout.
    subprocess.run(
        ["git", "fetch", "--no-tags", "--no-write-fetch-head", REMOTE, tip, *remote.values()],
        check=True,
    )
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, tip], check=True)
    for ref, oid in remote.items():
        tag = ref.removeprefix("refs/tags/")
        raw = subprocess.check_output(["git", "cat-file", "tag", oid])
        header, message = raw.split(b"\n\n", 1)
        if (
            header.decode().splitlines()[:3] != [f"object {commit}", "type commit", f"tag {tag}"]
            or message != messages[tag]
        ):
            raise ValueError(f"conflicting release annotation: {tag}")
    return remote


def preflight(annotation: bytes, digest: str, engine: bytes, tools: bytes, *, issue: bool) -> None:
    commit, pair = release_pair(annotation, digest, engine, tools)
    preview = f"engine-node-declaration-preview-{commit}"
    messages = {**pair, preview: annotation}
    revision = json.loads(annotation)["seal"]["commit"]
    before = inspect_refs(commit, messages, revision)
    if f"refs/tags/{preview}" in before or any(release_exists(tag) for tag in pair):
        raise ValueError("publication started: inspect and resume the original run only")
    missing = [tag for tag in pair if f"refs/tags/{tag}" not in before]
    for tag in pair:
        print("missing" if tag in missing else "verified", tag, commit)
    if not issue:
        return
    expected = before.copy()
    if missing:
        ident = subprocess.check_output(["git", "var", "GIT_COMMITTER_IDENT"]).rstrip()
        specs = []
        for tag in missing:
            header = f"object {commit}\ntype commit\ntag {tag}\ntagger ".encode()
            raw = header + ident + b"\n\n" + pair[tag]
            oid = subprocess.check_output(["git", "mktag"], input=raw).decode().strip()
            expected[f"refs/tags/{tag}"] = oid
            specs.append(f"{oid}:refs/tags/{tag}")
        subprocess.run(["git", "push", "--atomic", "--no-follow-tags", REMOTE, *specs], check=True)
    after = inspect_refs(commit, messages, revision)
    if after != expected or any(release_exists(tag) for tag in pair):
        raise ValueError("release pair changed during readback; stop before preview")
    print("Verified pair. Preview trigger remains separate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("annotation", type=Path)
    parser.add_argument("reviewed_sha256")
    parser.add_argument("engine_manifest", type=Path)
    parser.add_argument("tools_manifest", type=Path)
    parser.add_argument("--issue-pair", action="store_true")
    args = parser.parse_args()
    preflight(
        args.annotation.read_bytes(),
        args.reviewed_sha256,
        args.engine_manifest.read_bytes(),
        args.tools_manifest.read_bytes(),
        issue=args.issue_pair,
    )
