"""Distinguish canonical release evidence from configuration that can select a checkout."""

import re
import subprocess
from pathlib import Path

from dinkster_supervisor.security.signatures import canonical, parse_signed_json

SELECTION = Path("scripts/staging/selection.json")
INPUTS = SELECTION.with_name("inputs.json")
SIMPLE = "application/vnd.pypi.simple.v1+json"
BINARY = "application/octet-stream"
JSON = "application/json"


def inventory(root: Path) -> dict:
    data = (root / SELECTION).read_bytes()
    plan: dict = parse_signed_json(data)
    producers, records = plan["producers"], plan["objects"]
    if (
        set(plan) != {"format", "producers", "objects"}
        or plan["format"] != "dinkster.staging/1"
        or canonical(plan) != data
        or not isinstance(producers, dict)
        or not isinstance(records, dict)
    ):
        raise ValueError("expected canonical development inventory")
    engine = producers["engine"]
    if set(producers) != {"engine", "editor", "runtime", "inference"}:
        raise ValueError("unexpected release producer")
    for role, producer in producers.items():
        fields = {"commit", "run", "attempt", "version"}
        if role == "engine":
            fields.add("supervisor")
        if role == "inference" and producer.get("publisher") == "pypi":
            fields.add("publisher")
        if (
            set(producer) != fields
            or not re.fullmatch("[a-f0-9]{40}", producer["commit"])
            or any(type(producer[k]) is not int or producer[k] < 1 for k in ("run", "attempt"))
            or not re.fullmatch(r"\d+\.\d+\.\d+\.(?:dev|post)\d+", producer["version"])
        ):
            raise ValueError("invalid producer identity")
    # A subsequent build may already have different inputs in the working tree.
    inputs = subprocess.check_output(
        ["git", "show", f"{engine['commit']}:{INPUTS.as_posix()}"], cwd=root
    )
    if canonical(parse_signed_json(inputs)) != canonical(
        {k: v for k, v in producers.items() if k != "engine"}
    ):
        raise ValueError("producer identities differ from engine inputs")
    version = engine["version"]
    if not all(
        re.fullmatch(rf"\d+\.\d+\.\d+\.dev{engine['run']}", engine[k])
        for k in ("version", "supervisor")
    ):
        raise ValueError("engine versions must identify the build run")
    projects = {
        "dinkster": version,
        "dinkster-api": version,
        "dinkster-engine": version,
        "dinkster-supervisor": engine["supervisor"],
        "dinkster-inference": producers["inference"]["version"],
        "dinkster-frontend": producers["editor"]["version"],
        "dinkster-workflow": producers["editor"]["version"],
        "dinkster-workflow-runtime": producers["runtime"]["version"],
    }
    expected = {}
    for project, pin in projects.items():
        expected[f"indexes/{version}/simple/{project}/"] = SIMPLE
        expected[f"versions/{project}/{pin}.json"] = JSON
        platforms: tuple[str, ...] = ("any",)
        if project == "dinkster-workflow-runtime":
            platforms = ("manylinux_2_28_x86_64", "macosx_13_0_arm64", "win_amd64")
        for platform in platforms:
            expected[f"{project.replace('-', '_')}-{pin}-py3-none-{platform}.whl"] = BINARY
    for name in [
        "constraints.txt",
        "pyproject.toml",
        "uv.lock",
        "manifest.json",
        "frontend.json",
        *(f"{role}.proof.json" for role in producers),
    ]:
        expected[f"snapshots/{version}/{name}"] = JSON if name.endswith(".json") else BINARY
    for key, row in records.items():
        if (
            set(row) != {"sha256", "size", "media"}
            or type(row["size"]) is not int
            or row["size"] <= 0
            or not re.fullmatch("[a-f0-9]{64}", row["sha256"])
        ):
            raise ValueError("invalid release object")
        if key.endswith(".whl"):
            prefix = f"objects/{row['sha256']}/"
            if not key.startswith(prefix):
                raise ValueError("expected content-addressed wheel")
            key = key.removeprefix(prefix)
        if key not in expected or expected.pop(key) != row["media"]:
            raise ValueError("unexpected release object")
    if expected:
        raise ValueError("incomplete release inventory")
    return plan


def landed_selection() -> dict:
    changed = subprocess.check_output(["git", "diff", "--name-only", "HEAD^", "HEAD"], text=True)
    if changed.splitlines() != [SELECTION.as_posix()]:
        raise ValueError("seal requires an inventory-only commit")
    plan = inventory(Path.cwd())
    engine = plan["producers"]["engine"]
    commit = engine["commit"]
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD^"], check=True)
    tag = f"engine-node-declaration-artifacts-{commit}"
    target = subprocess.check_output(["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"], text=True)
    if (
        target.strip() != commit
        or subprocess.check_output(["git", "show", f"{commit}:{INPUTS}"]) != INPUTS.read_bytes()
    ):
        raise ValueError("producer tag or reviewed inputs changed")
    endpoint = (
        f"repos/Kosinkadink/Dinkster/actions/runs/{engine['run']}/attempts/{engine['attempt']}"
    )
    run = parse_signed_json(subprocess.check_output(["gh", "api", endpoint]))
    if (
        run["id"],
        run["run_attempt"],
        run["head_sha"],
        run["head_branch"],
        run["event"],
        run["path"],
        run["conclusion"],
    ) != (
        engine["run"],
        engine["attempt"],
        commit,
        tag,
        "push",
        ".github/workflows/stage-engine.yml",
        "success",
    ):
        raise ValueError("expected the successful landed artifacts build")
    return plan
