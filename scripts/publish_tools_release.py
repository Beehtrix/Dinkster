"""Publish native supervisor tools without building or moving an engine release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from botocore.exceptions import ClientError
from dinkster_supervisor.environment_artifacts import artifact_rows
from dinkster_supervisor.environment_channel_signatures import verify_channel
from dinkster_supervisor.environment_downloads import STAGING_ROOT, fetch_artifact, read_metadata
from dinkster_supervisor.environment_state import Channel, write_document
from dinkster_supervisor.environment_tools import tools_reference, validate_tools_manifest
from packaging.version import Version

from scripts.build_release import sha256, tools_preview_version
from scripts.publish_environment_channel import (
    check_collision,
    object_store,
    sign_channel_file,
    upload,
    write_index,
)


def mirror_tools(client, prefix: str, files: list[Path]) -> None:
    """Create only missing immutable files. The index has a separate mutable lifecycle."""
    bucket = os.environ["R2_BUCKET"]
    types = {"tools-manifest.json": "application/json", "SHA256SUMS": "text/plain"}

    def matches(path: Path, *, created: bool = False) -> bool:
        try:
            result = client.get_object(Bucket=bucket, Key=f"{prefix}/{path.name}")
        except ClientError as error:
            if not created and error.response["Error"]["Code"] == "NoSuchKey":
                return False
            raise
        body = result["Body"]
        try:
            digest = hashlib.file_digest(body, "sha256").hexdigest()
        finally:
            body.close()
        if digest != sha256(path) or result["ContentLength"] != path.stat().st_size:
            raise ValueError(f"conflicting tools object: {path.name}")
        # Older mirrors omitted Content-Type. Never rewrite matching historical bytes.
        expected = types.get(path.name, "application/octet-stream")
        actual = result.get("ContentType")
        missing_type = actual in (None, "binary/octet-stream", "application/octet-stream")
        if actual != expected and (created or not missing_type):
            raise ValueError(f"unexpected tools media type: {path.name}")
        return True

    missing = [path for path in files if not matches(path)]
    # Collision checks need the manifest to identify an interrupted directory on retry.
    for path in sorted(missing, key=lambda p: p.name != "tools-manifest.json"):
        with path.open("rb") as body:
            try:
                client.put_object(
                    Bucket=bucket,
                    Key=f"{prefix}/{path.name}",
                    Body=body,
                    ContentType=types.get(path.name, "application/octet-stream"),
                    IfNoneMatch="*",
                )
            except ClientError as error:
                if error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                    raise
        matches(path, created=True)


def publish(release: Path) -> None:
    data = (release / "tools-manifest.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    manifest = validate_tools_manifest(data, digest)
    preview = os.environ.get("GITHUB_REF", "").startswith(
        "refs/tags/tools-node-declaration-preview-"
    )
    engine_preview = os.environ.get("GITHUB_REF", "") == (
        f"refs/tags/engine-node-declaration-preview-{manifest['commit']}"
    )
    if (
        os.environ.get("GITHUB_REPOSITORY") != "Kosinkadink/Dinkster"
        or (
            os.environ.get("GITHUB_REF") != "refs/heads/main"
            and re.fullmatch(r"refs/tags/v[0-9]+\.[0-9]+\.[0-9]+", os.environ.get("GITHUB_REF", ""))
            is None
            and not preview
            and not engine_preview
        )
        or os.environ.get("GITHUB_EVENT_NAME") != "push"
        or os.environ.get("GITHUB_SHA") != manifest["commit"]
    ):
        raise ValueError("tools publication requires the exact repository main or release-tag push")
    if engine_preview:
        subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                str(manifest["commit"]),
                "origin/feature/node-declaration",
            ],
            check=True,
        )
    public = os.environ["R2_PUBLIC_BASE_URL"].rstrip("/")
    if preview:
        root = Path(__file__).resolve().parents[1]
        expected = tools_preview_version(root, os.environ["GITHUB_REF"].removeprefix("refs/tags/"))
        if manifest["version"] != expected:
            raise ValueError("preview manifest version differs from its source tag")
        subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                str(manifest["commit"]),
                "origin/feature/node-declaration",
            ],
            cwd=root,
            check=True,
        )
        published = json.loads(read_metadata(public, "tools/index.json"))
        if any(
            Version(row["version"]).local is None and Version(row["version"]) >= Version(expected)
            for row in published
        ):
            raise ValueError("preview version must sort after every published main tools release")
    label = f"{manifest['label']}-{digest[:8]}"
    prefix, tag = f"tools/{label}", f"tools-{label}"
    rows = artifact_rows(manifest["artifacts"], "name")
    expected_checksums = {f"{row['sha256']}  {row['name']}" for row in rows} | {
        f"{digest}  tools-manifest.json"
    }
    checksums = (release / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    if set(checksums) != expected_checksums or len(checksums) != len(expected_checksums):
        raise ValueError("tools checksums differ from the complete release")
    files = [release / str(row["name"]) for row in rows]
    for path, row in zip(files, rows, strict=True):
        if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError(f"tools payload differs from its manifest: {path.name}")
    files.extend([release / "tools-manifest.json", release / "SHA256SUMS"])
    if {path.name for path in release.iterdir()} != {path.name for path in files}:
        raise ValueError("unexpected tools publication input")
    client = object_store()
    check_collision(client, "sha256:" + digest, "tools")
    endpoint = "repos/Kosinkadink/Dinkster/git/"
    reference = subprocess.run(
        ["gh", "api", endpoint + "ref/tags/" + quote(tag, safe="")],
        capture_output=True,
        text=True,
        check=False,
    )
    if reference.returncode:
        if str(json.loads(reference.stdout).get("status")) != "404":
            reference.check_returncode()
        annotation = subprocess.run(
            ["gh", "api", "--method", "POST", endpoint + "tags", "--input", "-"],
            input=json.dumps(
                {
                    "tag": tag,
                    "message": json.dumps(
                        {
                            "version": manifest["version"],
                            "sourceCommit": manifest["commit"],
                            "manifest": digest,
                        }
                    ),
                    "object": manifest["commit"],
                    "type": "commit",
                }
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        created = subprocess.run(
            ["gh", "api", "--method", "POST", endpoint + "refs", "--input", "-"],
            input=json.dumps(
                {"ref": f"refs/tags/{tag}", "sha": json.loads(annotation.stdout)["sha"]}
            ),
            capture_output=True,
            text=True,
            check=False,
        )
        if created.returncode:
            if str(json.loads(created.stdout).get("status")) != "422":
                created.check_returncode()
            reference = subprocess.run(
                ["gh", "api", endpoint + "ref/tags/" + quote(tag, safe="")],
                capture_output=True,
                text=True,
                check=True,
            )
        else:
            reference = created
    target = json.loads(reference.stdout)["object"]
    if target["type"] != "tag":
        raise ValueError("tools release tag must be annotated")
    annotated = subprocess.run(
        ["gh", "api", endpoint + "tags/" + target["sha"]],
        capture_output=True,
        text=True,
        check=True,
    )
    annotation_data = json.loads(annotated.stdout)
    if annotation_data["tag"] != tag or json.loads(annotation_data["message"]) != {
        "version": manifest["version"],
        "sourceCommit": manifest["commit"],
        "manifest": digest,
    }:
        raise ValueError("tools tag annotation differs from its manifest")
    target = annotation_data["object"]
    if target["type"] != "commit" or target["sha"] != manifest["commit"]:
        raise ValueError("existing tools release tag targets a different commit")
    existing = subprocess.run(
        [
            "gh",
            "release",
            "view",
            tag,
            "--repo",
            "Kosinkadink/Dinkster",
            "--json",
            "tagName,targetCommitish,assets",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if existing.returncode == 0:
        identity = json.loads(existing.stdout)
        # The verified tag, not targetCommitish creation metadata, identifies the release commit.
        if identity["tagName"] != tag or identity["targetCommitish"] not in {
            "main",
            manifest["commit"],
        }:
            raise ValueError("existing tools release targets a different commit")
        assets = identity["assets"]
        expected_sizes = {path.name: path.stat().st_size for path in files}
        if not isinstance(assets, list) or any(
            not isinstance(asset, dict)
            or asset.get("name") not in expected_sizes
            or asset.get("size") != expected_sizes[asset["name"]]
            for asset in assets
        ):
            raise ValueError("existing tools release has unexpected or conflicting assets")
        present = {asset["name"] for asset in assets}
        if len(present) != len(assets):
            raise ValueError("existing tools release has duplicate assets")
    else:
        # A failed lookup never permits overwriting a release or its assets.
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                tag,
                "--repo",
                "Kosinkadink/Dinkster",
                "--verify-tag",
                "--prerelease",
                "--latest=false",
                "--title",
                f"Supervisor tools {label}",
                "--notes",
                f"Native supervisor tools {manifest['version']}.",
                *(str(path) for path in files),
            ],
            check=True,
        )
        present = {path.name for path in files}
    with tempfile.TemporaryDirectory(prefix="tools-publication-") as directory:
        work = Path(directory)
        github = f"https://github.com/Kosinkadink/Dinkster/releases/download/{quote(tag, safe='')}"
        # Verify retained bytes before completing a partially uploaded release.
        for path in files:
            if path.name in present:
                fetch_artifact(
                    (github,),
                    path.name,
                    work / "github" / path.name,
                    sha256(path),
                    path.stat().st_size,
                )
        missing = [str(path) for path in files if path.name not in present]
        if missing:
            subprocess.run(
                ["gh", "release", "upload", tag, "--repo", "Kosinkadink/Dinkster", *missing],
                check=True,
            )
        for path in files:
            fetch_artifact(
                (github,), path.name, work / "github" / path.name, sha256(path), path.stat().st_size
            )
        mirror_tools(client, prefix, files)
        for path in files:
            fetch_artifact(
                (public + "/" + prefix,),
                path.name,
                work / "mirror" / path.name,
                sha256(path),
                path.stat().st_size,
            )
        index = work / "tools-index.json"
        write_index(client, index, "tools")
        upload(
            client,
            index,
            "tools/index.json",
            extra={"ContentType": "application/json", "CacheControl": "no-cache"},
        )
        if read_metadata(public, "tools/index.json") != index.read_bytes():
            raise ValueError("public tools index differs after publication")
        if preview:
            print(f"Published preview tools {label}: {digest}; no channel changed")
            return
        if os.environ["GITHUB_REF"].startswith("refs/tags/v") or engine_preview:
            print(
                f"Published release tools {label}: {digest}; engine publication moves the channel"
            )
            return
        channel = verify_channel(read_metadata(public, "channels/nightly.json"), "nightly")
        Channel.parse(channel)
        frontend = channel.get("frontend")
        if isinstance(frontend, dict) and str(frontend.get("url")).startswith(STAGING_ROOT + "/"):
            print("Development Nightly advances tools only with its engine")
            return
        reference = tools_reference(
            {
                "label": label,
                "sha256": digest,
                "manifest": f"{public}/{prefix}/tools-manifest.json",
                "release": f"{public}/{prefix}",
            }
        )
        if "tools" in channel:
            previous = tools_reference(channel["tools"])
            previous_data = read_metadata(previous["release"], "tools-manifest.json")
            previous_manifest = validate_tools_manifest(previous_data, previous["sha256"])
            if previous["label"] != f"{previous_manifest['label']}-{previous['sha256'][:8]}":
                raise ValueError("published tools manifest identity differs from channel")
            if previous == reference:
                print(f"Verified Nightly channel tools {label}: {digest}")
                return
            request = Request(
                "https://api.github.com/repos/Kosinkadink/Dinkster/compare/"
                f"{previous_manifest['commit']}...{manifest['commit']}",
                headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"},
            )
            with urlopen(request, timeout=120) as response:
                status = json.load(response)["status"]
            if status in {"behind", "diverged"}:
                print(f"Tools channel skipped: candidate {manifest['commit']} is {status}")
                return
            if status != "ahead":
                raise ValueError(f"different tools publication for the same source: {status}")
        channel["tools"] = reference
        path = work / "nightly.json"
        write_document(path, channel)
        sign_channel_file(path, "nightly")
        upload(
            client,
            path,
            "channels/nightly.json",
            extra={"ContentType": "application/json", "CacheControl": "no-cache"},
        )
        if read_metadata(public, "channels/nightly.json") != path.read_bytes():
            raise ValueError("public tools channel differs after publication")
        print(f"Published Nightly channel tools {label}: {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    args = parser.parse_args()
    publish(args.release)
