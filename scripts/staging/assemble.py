"""Assemble an unselectable, reviewable dev snapshot before requesting storage access."""

import argparse
import hashlib
import json
import re
import subprocess
import threading
import tomllib
import zipfile
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dinkster_supervisor.environment_artifacts import validate_dependency_base, validate_manifest
from dinkster_supervisor.environment_downloads import STAGING_ROOT
from dinkster_supervisor.security.signatures import canonical
from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename

from scripts import build_release as release
from scripts.staging.engine import INPUTS, ROOT, editor_pin
from scripts.staging.provenance import COMPILER, FRONTEND, INFERENCE, ROLES, RUNTIME, verify

PLATFORMS = {"manylinux_2_28_x86_64", "win_amd64", "macosx_13_0_arm64"}
MEDIA = "application/vnd.pypi.simple.v1+json"


def identify(inputs: Path, engine: dict) -> list[dict]:
    producers = {**INPUTS, "engine": engine}
    rows = []
    for wheel in sorted(inputs.glob("*.whl")):
        name, version, _, _ = parse_wheel_filename(wheel.name)
        role = ROLES[name]
        expected = producers[role]
        verify(wheel, role, expected, (inputs / f"{role}.json").read_bytes())
        wanted = expected["supervisor"] if name == "dinkster-supervisor" else expected["version"]
        if str(version) != wanted or release.wheel_metadata(wheel) != (name, wanted):
            raise ValueError(f"unapproved wheel version: {wheel.name}")
        digest = release.sha256(wheel)
        rows.append(
            dict(
                name=name,
                version=wanted,
                filename=wheel.name,
                size=wheel.stat().st_size,
                sha256=digest,
                index=f"{STAGING_ROOT}/indexes/{engine['version']}/simple",
                url=f"{STAGING_ROOT}/objects/{digest}/{wheel.name}",
            )
        )
    versions = {r["name"]: r["version"] for r in rows}
    if versions.keys() != ROLES.keys():
        raise ValueError("incomplete first-party selection")
    for name, version in versions.items():
        tags = PLATFORMS if name == RUNTIME else {"any"}
        if {r["filename"] for r in rows if r["name"] == name} != {
            f"{name.replace('-', '_')}-{version}-py3-none-{tag}.whl" for tag in tags
        }:
            raise ValueError(f"wrong platform set: {name}")
    for row in rows:
        name = row["name"]
        if name not in ("dinkster", COMPILER):
            continue
        with zipfile.ZipFile(inputs / row["filename"]) as wheel:
            [info] = [p for p in wheel.namelist() if p.endswith(".dist-info/METADATA")]
            requirements = [
                Requirement(s)
                for s in BytesParser().parsebytes(wheel.read(info)).get_all("Requires-Dist", [])
            ]
            if name == "dinkster":
                with zipfile.ZipFile(next(inputs.glob("dinkster_frontend-*.whl"))) as frontend:
                    for path in frontend.namelist():
                        if path.startswith("dinkster_frontend/") and not path.endswith(
                            "__init__.py"
                        ):
                            target = path.replace(
                                "dinkster_frontend/", "dinkster/frontend_bundle/", 1
                            )
                            if wheel.read(target) != frontend.read(path) and not (
                                path.endswith("/manifest.json")
                                and json.loads(wheel.read(target))
                                == json.loads(frontend.read(path))
                            ):
                                raise ValueError(f"embedded editor differs: {path}")
        for dep in (
            [RUNTIME]
            if name == COMPILER
            else ["dinkster-api", "dinkster-engine", "dinkster-supervisor", COMPILER, INFERENCE]
        ):
            pins = [
                str(r.specifier)
                for r in requirements
                if r.name == dep
                and (
                    not r.marker
                    or r.marker.evaluate({"extra": "inference" if dep == INFERENCE else ""})
                )
            ]
            if pins != ["==" + versions[dep]]:
                raise ValueError(f"missing exact {dep} dependency in {name}")
    return rows


def pages(rows: list[dict]) -> dict[str, bytes]:
    result = {}
    index = rows[0]["index"].removeprefix(STAGING_ROOT + "/")
    for project in sorted(ROLES):
        files = [
            dict(
                filename=r["filename"], url=r["url"], size=r["size"], hashes={"sha256": r["sha256"]}
            )
            for r in rows
            if r["name"] == project
        ]
        result[f"{index}/{project}/"] = canonical(
            {"meta": {"api-version": "1.1"}, "name": project, "files": files}
        )
    return result


def lock(root: Path, inputs: Path, rows: list[dict]) -> None:
    # Resolve against the same immutable pages before any public write. Recheck the
    # exported lock against the approved origin and every producer digest below.
    files = {"/objects/" + r["sha256"] + "/" + r["filename"]: inputs / r["filename"] for r in rows}
    index = pages(rows)
    registry = rows[0]["index"]

    class Preview(BaseHTTPRequestHandler):
        def do_GET(self):
            page = index.get(self.path.lstrip("/"))
            if page:
                body = page.replace(STAGING_ROOT.encode(), local.encode())
            elif self.path in files:
                body = files[self.path].read_bytes()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", MEDIA if page else "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_HEAD = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), Preview) as server:
        local = f"http://127.0.0.1:{server.server_port}"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        project = root / "pyproject.toml"
        text = project.read_text()
        sources = "".join(
            f'{n} = {{ index = "dev" }}\n' for n in (FRONTEND, COMPILER, RUNTIME, INFERENCE)
        )
        for n in (FRONTEND, COMPILER):
            text = re.sub(rf"{n}==[0-9.dev]+", f"{n}=={INPUTS['editor']['version']}", text)
        text = text.replace(
            "engine-base = [",
            f'''engine-base = [\n    "{RUNTIME}=={INPUTS["runtime"]["version"]}",''',
            1,
        )
        text = text.replace("[tool.uv.sources]\n", "[tool.uv.sources]\n" + sources)
        project.write_text(
            text
            + '\n[[tool.uv.index]]\nname = "dev"\nexplicit = true\n'
            + f'url = "{registry.replace(STAGING_ROOT, local)}"\n'
        )
        try:
            subprocess.run(["uv", "lock", "--no-cache"], cwd=root, check=True)
        finally:
            server.shutdown()
    for path in [project, root / "uv.lock"]:
        path.write_text(path.read_text().replace(local, STAGING_ROOT))
    packages = tomllib.loads((root / "uv.lock").read_text())["package"]
    for name in (FRONTEND, COMPILER, RUNTIME, INFERENCE):
        [pkg] = [p for p in packages if p["name"] == name]
        if (
            pkg["source"] != {"registry": registry}
            or "sdist" in pkg
            or sorted((w["url"], w["hash"], w["size"]) for w in pkg["wheels"])
            != sorted(
                (r["url"], "sha256:" + r["sha256"], r["size"]) for r in rows if r["name"] == name
            )
        ):
            raise ValueError(f"unverified lock source for {name}")


def assemble(inputs: Path, bases: Path, output: Path, engine: dict) -> None:
    rows = identify(inputs, engine)
    output.mkdir()
    root = output / "project"
    subprocess.run(["git", "clone", "--quiet", "--no-local", str(ROOT), str(root)], check=True)
    subprocess.run(
        ["git", "checkout", "--quiet", "--detach", engine["commit"]], cwd=root, check=True
    )
    lock(root, inputs, rows)
    pinned = json.loads((root / "scripts/base_bundles.json").read_bytes())
    maps = release.select_dependency_wheels(root, "uv", sorted(bases.glob("*/manifest.json")))
    if maps.keys() != pinned.keys():
        raise ValueError("incomplete platform coverage")
    for variant, selection in maps.items():
        validate_dependency_base(
            selection, json.loads((bases / variant / "manifest.json").read_bytes())
        )
        if selection["base"] != "sha256:" + pinned[variant]:
            raise ValueError("wrong base digest")
        for row in selection["wheels"]:
            if row["name"] in ROLES and row not in rows:
                raise ValueError(f"unverified dependency in {variant}")
    wheels = [inputs / r["filename"] for r in rows if r["name"] in release.PUBLISHED_PROJECTS]
    release.validate_engine_wheels(wheels)
    constraints = release.write_constraints(root, output, wheels, "uv")
    editor = next(inputs.glob("dinkster_frontend-*.whl"))
    frontend = dict(editor_pin(editor), url=next(r["url"] for r in rows if r["name"] == FRONTEND))
    wire = (root / "packages/dinkster-schema/src/dinkster_schema/wire.py").read_text()
    [wire_version] = re.findall(r"(?m)^SCHEMA_WIRE_VERSION = ([0-9]+)$", wire)
    api = int(wire_version)
    manifest = release.engine_manifest(root, engine["version"], api, frontend, wheels, maps)
    manifest["inferenceCommit"] = INPUTS["inference"]["commit"]
    manifest["artifacts"] = [
        dict(name=r["filename"], sha256=r["sha256"], size=r["size"], url=r["url"], index=r["index"])
        for r in rows
        if r["name"] in release.PUBLISHED_PROJECTS
    ] + [
        dict(
            name=constraints.name,
            size=constraints.stat().st_size,
            sha256=release.sha256(constraints),
        )
    ]
    data = canonical(manifest)
    validate_manifest(data, "sha256:" + hashlib.sha256(data).hexdigest(), None)
    objects = output / "objects"
    objects.mkdir()
    records = {}

    def add(key, body, media="application/octet-stream"):
        sha = hashlib.sha256(body).hexdigest()
        (objects / sha).write_bytes(body)
        records[key] = dict(sha256=sha, size=len(body), media=media)

    for r in rows:
        add(r["url"].removeprefix(STAGING_ROOT + "/"), (inputs / r["filename"]).read_bytes())
    for key, page in pages(rows).items():
        add(key, page, MEDIA)
        project = json.loads(page)["name"]
        version = next(r["version"] for r in rows if r["name"] == project)
        add(f"versions/{project}/{version}.json", page, "application/json")
    prefix = "snapshots/" + engine["version"] + "/"
    for role in [*INPUTS, "engine"]:
        add(
            prefix + role + ".proof.json",
            (inputs / f"{role}.json").read_bytes(),
            "application/json",
        )
    for path in [constraints, root / "uv.lock", root / "pyproject.toml"]:
        add(prefix + path.name, path.read_bytes())
    add(prefix + "frontend.json", canonical(frontend), "application/json")
    add(prefix + "manifest.json", data, "application/json")
    plan = dict(
        format="dinkster.staging/1", producers={**INPUTS, "engine": engine}, objects=records
    )
    (output / "selection.json").write_bytes(canonical(plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("bases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    assemble(
        args.inputs.resolve(),
        args.bases.resolve(),
        args.output.resolve(),
        json.loads(args.engine.read_bytes()),
    )
