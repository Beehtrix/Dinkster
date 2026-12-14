"""Build offline publisher artifacts without importing a test runner or test helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import sysconfig
import tarfile
import zipfile
from pathlib import Path

import zstandard
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_supervisor.environment_channel_signatures import sign_channel, verify_channel

KEY = (
    Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed))
    if (seed := os.environ.get("DINKSTER_TEST_CHANNEL_SEED"))
    else Ed25519PrivateKey.generate()
)
PUBLIC = KEY.public_key().public_bytes_raw()
KEYS = {"sha256:" + hashlib.sha256(PUBLIC).hexdigest(): PUBLIC}


def channel_json(document: dict, channel: str = "nightly") -> bytes:
    return sign_channel(document, channel, KEY)


def read_channel(path: Path, channel: str | None = None) -> dict:
    return verify_channel(path.read_bytes(), channel or path.stem, keys=KEYS)


def canonical_json(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def artifact(name: str, data: bytes, *, key: str = "name") -> dict:
    return {key: name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def wheel(
    directory: Path,
    name: str,
    version: str,
    value: int,
    *,
    engine: bool = False,
    pack_tools: bool = False,
    requirements: tuple[str, ...] = (),
) -> Path:
    path = directory / f"{name}-{version}-py3-none-any.whl"
    metadata = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}.py", f"VALUE = {value}\n")
        archive.writestr(
            f"{metadata}/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            + "".join(f"Requires-Dist: {requirement}\n" for requirement in requirements),
        )
        archive.writestr(
            f"{metadata}/WHEEL",
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(f"{metadata}/RECORD", "")
        if engine:
            archive.writestr("dinkster/serve.py", Path(__file__).with_name("serve.py").read_bytes())
            if pack_tools:
                source = Path(__file__).resolve().parents[3] / "src/dinkster"
                for module in sorted(source.rglob("*.py")):
                    relative = module.relative_to(source)
                    if relative != Path("serve.py"):
                        archive.writestr(
                            f"dinkster/{relative.as_posix()}",
                            f"__version__ = {version!r}\n".encode("ascii")
                            if relative == Path("__init__.py")
                            else module.read_bytes(),
                        )
                return path
            archive.writestr("dinkster/__init__.py", "")
            archive.writestr(
                "dinkster/manager.py", Path(__file__).with_name("manager.py").read_bytes()
            )
            for module in ("project_requirements", "workflow_requirements"):
                archive.writestr(
                    f"dinkster/{module}.py", Path(__file__).with_name(f"{module}.py").read_bytes()
                )
            archive.writestr(
                "dinkster/generation_packs.py",
                "import argparse,json,shutil\n"
                "from pathlib import Path\n"
                "p=argparse.ArgumentParser()\n"
                "p.add_argument('--generation',type=Path)\n"
                "p.add_argument('--catalog-lock',type=Path)\n"
                "p.add_argument('--artifacts',type=Path)\n"
                "p.add_argument('--prepare-locks',type=Path)\n"
                "p.add_argument('--variant')\n"
                "p.add_argument('--accelerator')\n"
                "p.add_argument('--index',action='append')\n"
                "p.add_argument('--find-links',action='append')\n"
                "p.add_argument('--json',action='store_true')\n"
                "a=p.parse_args()\n"
                "assert json.loads(a.catalog_lock.read_text())['packs']==[]\n"
                "if a.prepare_locks:\n"
                "    assert not (a.generation/'generation.json').exists()\n"
                "    assert not (a.generation/'dinkster.lock').exists()\n"
                "    a.prepare_locks.mkdir()\n"
                "    print(json.dumps({'locks':[],'errors':[]}))\n"
                "    raise SystemExit(0)\n"
                "shutil.copyfile(a.catalog_lock,a.generation/'dinkster.lock')\n"
                "print(json.dumps({'packs':[],'errors':[]}))\n",
            )
    return path


def standalone_tree(root: Path) -> None:
    source = Path(sys.base_prefix)
    if os.name == "nt":
        root.mkdir(parents=True)
        for path in source.iterdir():
            if path.suffix in {".exe", ".dll"}:
                shutil.copy2(path, root / path.name)
        shutil.copytree(source / "DLLs", root / "DLLs")
        shutil.copytree(
            source / "Lib", root / "Lib", ignore=shutil.ignore_patterns("site-packages")
        )
    else:
        (root / "bin").mkdir(parents=True)
        shutil.copy2(Path(sys.executable).resolve(), root / "bin/python3")
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        shutil.copytree(
            Path(sysconfig.get_path("stdlib")),
            root / "lib" / version,
            ignore=shutil.ignore_patterns("site-packages", "__pycache__"),
        )
        library = sysconfig.get_config_var("LDLIBRARY")
        if library:
            path = Path(sysconfig.get_config_var("LIBDIR")) / library
            if path.is_file():
                shutil.copy2(path.resolve(), root / "lib" / path.name)
        (root / "bin/python-alias").symlink_to("python3")
        (root / "resources").mkdir()
        (root / "resources/value").write_bytes(b"internal directory alias")
        (root / "resource-alias").symlink_to("resources", target_is_directory=True)
    python = root / ("python.exe" if os.name == "nt" else "bin/python3")
    subprocess.run([str(python), "-I", "-B", "-c", "import colorsys, http.server, ssl"], check=True)


_DEFAULT_CANONICAL_JSON = canonical_json
_DEFAULT_WHEEL = wheel
_DEFAULT_STANDALONE_TREE = standalone_tree
_BASE_CACHE: dict[tuple[str, str], tuple[dict, bytes, bytes]] = {}


def build_base(mirror: Path, scratch: Path, variant: str, *, version: str = "1.0") -> dict:
    use_cache = (
        wheel is _DEFAULT_WHEEL
        and standalone_tree is _DEFAULT_STANDALONE_TREE
        and canonical_json is _DEFAULT_CANONICAL_JSON
    )
    cache_key = (variant, version)
    cached = _BASE_CACHE.get(cache_key) if use_cache else None
    if cached is not None:
        cached_base, manifest_bytes, part_bytes = cached
        identity = cached_base["id"][7:]
        directory = mirror / "base" / variant / identity
        directory.mkdir(parents=True)
        (directory / "base.tar.zst.001").write_bytes(part_bytes)
        (directory / "manifest.json").write_bytes(manifest_bytes)
        return json.loads(manifest_bytes)

    tree = scratch / "tree"
    standalone_tree(tree / "python")
    (tree / "wheels").mkdir()
    base_wheel = wheel(tree / "wheels", "fixture_base", version, 37)
    executable = "python/python.exe" if os.name == "nt" else "python/bin/python3"
    architecture = platform.machine().lower()
    if architecture == "amd64":
        architecture = "x86_64"
    base = {
        "format": "dinkster.base/1",
        "variant": variant,
        "platform": {
            "os": "macos" if sys.platform == "darwin" else platform.system().lower(),
            "arch": architecture,
        },
        "python": platform.python_version(),
        "interpreter": {
            **artifact("interpreter.tar.gz", b"fixture interpreter source", key="filename"),
            "release": "fixture",
            "url": "https://example.invalid/interpreter.tar.gz",
            "executable": executable,
        },
        "wheels": [
            {
                **artifact(base_wheel.name, base_wheel.read_bytes(), key="filename"),
                "name": "fixture-base",
                "version": version,
                "lockedVersion": version,
                "index": "https://pypi.org/simple",
                "url": "https://example.invalid/" + base_wheel.name,
                "verification": "lock",
            }
        ],
        "replaces": ["fixture-base"],
        "workerProtocol": 11,
        "nvidia": None,
        "archive": {"format": "tar+zstd"},
    }
    identity = hashlib.sha256(canonical_json(base)).hexdigest()
    directory = mirror / "base" / variant / identity
    directory.mkdir(parents=True)
    part = directory / "base.tar.zst.001"
    with part.open("wb") as output, zstandard.ZstdCompressor().stream_writer(output) as encoded:
        with tarfile.open(fileobj=encoded, mode="w|", dereference=False) as archive:
            archive.add(tree / "python", "python")
            archive.add(tree / "wheels", "wheels")
    part_bytes = part.read_bytes()
    base.update(
        id="sha256:" + identity,
        archive={
            "format": "tar+zstd",
            "parts": [artifact(part.name, part_bytes, key="filename")],
        },
        signature=None,
    )
    manifest_bytes = canonical_json(base)
    (directory / "manifest.json").write_bytes(manifest_bytes)
    if use_cache:
        _BASE_CACHE[cache_key] = (base, manifest_bytes, part_bytes)
    return json.loads(manifest_bytes)


def executable_release(
    mirror: Path, base: dict, version: str, value: int, *, base_protocols: list[int] | None = None
) -> None:
    """Publish one engine and select it on main using the production release format."""
    scratch = mirror / "build"
    scratch.mkdir(exist_ok=True)
    try:
        path = wheel(scratch, "fixture_engine", version, value, engine=True)
        payload = path.read_bytes()
        constraints = (
            f"fixture-base=={base['wheels'][0]['version']} "
            f"--hash=sha256:{base['wheels'][0]['sha256']}\n"
            f"fixture-engine=={version} --hash=sha256:{hashlib.sha256(payload).hexdigest()}\n"
        ).encode("ascii")
        engine = {
            "format": "dinkster.engine/1",
            "repository": "Kosinkadink/Dinkster",
            "tag": "main-" + "d" * 40,
            "commit": "d" * 40,
            "version": version,
            "workerProtocol": 11,
            **({"baseWorkerProtocols": base_protocols} if base_protocols is not None else {}),
            "capabilities": ["bound-endpoint/1", "build-metadata/1", "library-move-health/2"],
            "artifacts": [artifact("constraints.txt", constraints), artifact(path.name, payload)],
        }
        data = canonical_json(engine) + b"\n"
        release = hashlib.sha256(data).hexdigest()
        directory = mirror / "engine" / release
        directory.mkdir(parents=True)
        (directory / "release-manifest.json").write_bytes(data)
        (directory / "constraints.txt").write_bytes(constraints)
        (directory / path.name).write_bytes(payload)
        channel_path = mirror / "channels/nightly.json"
        channel = read_channel(channel_path)
        channel["engine"] = {
            "version": version,
            "release": "sha256:" + release,
            "locations": [{"type": "mirror", "path": f"engine/{release}/release-manifest.json"}],
        }
        channel_path.write_bytes(channel_json(channel))
    finally:
        shutil.rmtree(scratch)


def build(output: Path, variant: str, port: int) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    mirror = output / "mirror"
    scratch = output / "build"
    scratch.mkdir()
    try:
        base = build_base(mirror, scratch, variant)
    finally:
        shutil.rmtree(scratch)
    channels = mirror / "channels"
    channels.mkdir()
    channel = {
        "format": "dinkster.channel/1",
        "base": {
            variant: {
                "id": base["id"],
                "locations": [
                    {
                        "type": "mirror",
                        "path": f"base/{variant}/{base['id'][7:]}/manifest.json",
                    }
                ],
            }
        },
        "minimumDesktopVersion": "0.2.0",
        "signature": None,
    }
    (channels / "nightly.json").write_bytes(channel_json(channel))
    executable_release(mirror, base, "1.0", 41)
    initial = (channels / "nightly.json").read_bytes()
    (output / "initial-channel.json").write_bytes(initial)
    executable_release(mirror, base, "2.0", 59)
    (output / "updated-channel.json").write_bytes((channels / "nightly.json").read_bytes())
    updated = read_channel(channels / "nightly.json")
    (output / "updated-stable-channel.json").write_bytes(
        channel_json(dict(updated, channel="stable"), "stable")
    )
    selected = read_channel(output / "initial-channel.json", "nightly")
    for name in ("nightly", "stable"):
        (channels / f"{name}.json").write_bytes(channel_json(dict(selected, channel=name), name))
    root, store = output / "project", output / "store"
    client = (
        "from dinkster_supervisor import environment, environment_channel_signatures; "
        f"environment_channel_signatures.CHANNEL_KEYS = {KEYS!r}; "
        "environment.main()"
    )
    command = [sys.executable, "-c", client, "--root", str(root)]
    document = {
        "mirror": str(mirror),
        "root": str(root),
        "store": str(store),
        "variant": variant,
        "channel": "nightly",
        "channelKeys": {key_id: public.hex() for key_id, public in KEYS.items()},
        "port": port,
        "baseManifest": str(mirror / "base" / variant / base["id"][7:] / "manifest.json"),
        "initialChannel": str(output / "initial-channel.json"),
        "updatedChannel": str(output / "updated-channel.json"),
        "commands": {
            "setup": command
            + [
                "setup",
                "--mirror",
                str(mirror),
                "--channel",
                "nightly",
                "--variant",
                variant,
                "--data",
                str(store),
                "--port",
                str(port),
                "--yes",
                "--json",
            ],
            "advance": [sys.executable, str(Path(__file__).resolve()), "--advance", str(output)],
            **{
                name: command + [name, "--yes", "--json"] for name in ("update", "rollback", "stop")
            },
            **{name: command + [name, "--json"] for name in ("status", "doctor")},
        },
        "expected": {
            "initial": {"version": "1.0", "value": 41},
            "updated": {"version": "2.0", "value": 59},
        },
    }
    (output / "fixture.json").write_bytes(canonical_json(document) + b"\n")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="New directory; existing paths are refused")
    group.add_argument(
        "--advance", type=Path, help="Select the updated release in an existing fixture"
    )
    parser.add_argument("--variant", default="win-cpu" if os.name == "nt" else "linux-cpu")
    parser.add_argument(
        "--port", type=int, help="Engine port; defaults to an available loopback port"
    )
    args = parser.parse_args()
    if args.advance:
        output = args.advance.resolve()
        for name, source in (
            ("nightly", "updated-channel.json"),
            ("stable", "updated-stable-channel.json"),
        ):
            destination = output / "mirror/channels" / f"{name}.json"
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes((output / source).read_bytes())
            temporary.replace(destination)
        document = json.loads((output / "fixture.json").read_bytes())
    else:
        port = args.port
        if port is None:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = int(sock.getsockname()[1])
        if not 1 <= port <= 65535:
            parser.error("--port must be in 1..65535")
        document = build(args.output.resolve(), args.variant, port)
    print(json.dumps(document, sort_keys=True))


if __name__ == "__main__":
    main()
