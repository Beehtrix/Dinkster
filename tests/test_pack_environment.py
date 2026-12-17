"""Real wheel and interpreter coverage for generation-layered pack dependencies."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from dinkster_store import object_path
from dinkster_workers.boundary import PROTOCOL_VERSION
from dinkster_workers.pack_environment import (
    GenerationContext,
    doctor_generation,
    fetch_pack_wheels,
    fetch_wheel,
    main,
    pack_drift,
    preflight_generation,
    provision_pack,
    rebuild_generation,
    venv_python,
)
from dinkster_workers.pack_lock import (
    GenerationPackages,
    LockedDistribution,
    LockedWheel,
    PackLock,
    normalize_requirement,
    plan_inference,
    plan_pack,
    resolve_pack_lock,
)
from dinkster_workers.provision import ProvisionError
from dinkster_workers.wheel_download import measure_wheel
from packaging.tags import Tag


def _wheel(
    root: Path, name: str, version: str, module: str, body: str, *, requires: tuple[str, ...] = ()
) -> LockedWheel:
    filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
    path = root / filename
    info = f"{name.replace('-', '_')}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{module}.py", body)
        archive.writestr(
            f"{info}/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires),
        )
        archive.writestr(
            f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(f"{info}/RECORD", "")
    return LockedWheel(
        filename, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), path.as_uri()
    )


@pytest.mark.parametrize("engine", [None, ">=0.1,<0.2"])
def test_execution_part_lock_preserves_release_identity_and_roundtrips(engine: str | None) -> None:
    main = PackLock("example", "linux-cpu", ">=3.12", ("humanize==4.13.0",), (), (), engine)
    part = replace(main, requirements=("humanize==4.12.3",), part="face")
    main_data = json.loads(main.to_json())
    part_data = json.loads(part.to_json())
    assert main_data["format"] == (
        "dinkster.pack-lock/1" if engine is None else "dinkster.pack-lock/2"
    )
    assert "part" not in main_data
    assert part_data["format"] == "dinkster.pack-lock/3"
    assert part_data["part"] == "face"
    assert part_data["pack"] == main_data["pack"] == "example"
    assert PackLock.from_json(main.to_json()) == main
    assert PackLock.from_json(part.to_json()) == part
    assert main.requirements != part.requirements


@pytest.mark.parametrize("part", [None, "", "main", "../face", "Face", 7])
def test_execution_part_lock_rejects_missing_or_invalid_selectors(part: object) -> None:
    data = json.loads(PackLock("example", "linux-cpu", ">=3.12", (), (), ()).to_json())
    data.update(format="dinkster.pack-lock/3", part=part)
    with pytest.raises(ProvisionError, match="execution part"):
        PackLock.from_json(json.dumps(data))


def test_lock_cli_resolves_only_selected_part_without_importing_pack(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "VALUE = 23\n")
    (tmp_path / "dinkster-pack.toml").write_text(
        '[pack]\nname="example"\nrequires=["fixture-extra==2.0"]\n'
        '[pack.entry]\nnodes="example.main:NODES"\n'
        '[[pack.parts]]\nname="face"\nrequires=["fixture-extra==1.2"]\n'
        '[pack.parts.entry]\nnodes="example.face:NODES"\n'
    )
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("fixture-extra==1.2\n")
    output = tmp_path / "face-lock.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dinkster_workers.pack_lock",
            str(tmp_path),
            "--part",
            "face",
            "--variant",
            "linux-cpu",
            "--generation-python",
            sys.executable,
            "--constraints",
            str(constraints),
            "--find-links",
            str(tmp_path),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    lock = PackLock.read(output)
    assert lock.pack == "example" and lock.part == "face"
    assert lock.requirements == ("fixture-extra==1.2",)
    assert lock.packages == (LockedDistribution("fixture-extra", "1.2", (wheel,)),)


@pytest.mark.parametrize("change", [None, "sha256", "size", "filename"])
def test_pack_lock_collapses_only_identical_wheel_location_aliases(
    tmp_path: Path, change: str | None
) -> None:
    wheel = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "VALUE = 23\n")
    lock = PackLock(
        "example",
        "linux-cpu",
        ">=3.12",
        ("fixture-extra==1.2",),
        (),
        (LockedDistribution("fixture-extra", "1.2", (wheel,)),),
    )
    data = json.loads(lock.to_json())
    first = data["packages"][0]["wheels"][0]
    alias = {
        **first,
        "url": f"https://example.org/{wheel.filename}",
        "registry": "https://example.org/simple",
    }
    if change == "sha256":
        alias[change] = "f" * 64
    elif change == "size":
        alias[change] += 1
    elif change == "filename":
        alias[change] = wheel.filename.replace("fixture_extra", "Fixture_extra")
    data["packages"][0]["wheels"].append(alias)
    restored = PackLock.from_json(json.dumps(data))
    if change is not None:
        assert restored.packages[0].wheels == (wheel, LockedWheel(**alias))
    else:
        assert restored == lock
        assert restored.to_json() == lock.to_json()


@pytest.mark.parametrize("legacy", [False, True])
def test_wheel_cache_keeps_same_filename_contents_distinct_and_reuses_offline(
    tmp_path: Path, legacy: bool
) -> None:
    source, store = tmp_path / "source", tmp_path / "store"
    source.mkdir()
    first = _wheel(source, "example", "1.0", "example", "VALUE = 1\n")
    original = (source / first.filename).read_bytes()
    if legacy:
        cached = store / first.sha256 / first.filename
        cached.parent.mkdir(parents=True)
        cached.write_bytes(original)
    first_path = fetch_wheel(first, store)
    assert first_path.parent.name == (first.sha256 if legacy else "example-1.0-py3-none-any")
    second = _wheel(source, "example", "1.0", "example", "VALUE = 23\n")
    second_path = fetch_wheel(second, store)
    assert second_path.parent.name == (
        "example-1.0-py3-none-any" if legacy else "example-1.0-py3-none-any--2"
    )
    assert first_path.read_bytes() == original
    assert second_path.read_bytes() == (source / second.filename).read_bytes()
    renamed_source = source / "example-1.0-1-py3-none-any.whl"
    renamed_source.write_bytes(original)
    renamed = replace(first, filename=renamed_source.name, url=renamed_source.as_uri())
    assert fetch_wheel(renamed, store) == first_path.parent / renamed.filename
    (source / first.filename).unlink()
    assert fetch_wheel(first, store, offline=True) == first_path
    assert fetch_wheel(second, store, offline=True) == second_path
    assert first_path.read_bytes() == original


def _generation(root: Path, wheels: list[LockedWheel]) -> Path:
    """A separate interpreter prefix, like a linked python-build-standalone tree."""
    base = Path(sys.base_prefix)
    if os.name == "nt":
        root.mkdir(parents=True)
        for source in base.iterdir():
            if source.suffix in {".exe", ".dll"}:
                shutil.copy2(source, root / source.name)
        shutil.copytree(base / "DLLs", root / "DLLs")
        shutil.copytree(base / "Lib", root / "Lib", ignore=shutil.ignore_patterns("site-packages"))
        python = root / "python.exe"
    else:
        (root / "bin").mkdir(parents=True)
        shutil.copy2(Path(sys.executable).resolve(), root / "bin/python")
        lib = root / "lib"
        lib.mkdir()
        for source in (base / "lib").iterdir():
            if not source.is_dir():
                (lib / source.name).symlink_to(source)
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        stdlib = lib / version
        stdlib.mkdir()
        for source in (base / "lib" / version).iterdir():
            if source.name != "site-packages":
                (stdlib / source.name).symlink_to(source)
        python = root / "bin/python"
    site = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
        ).strip()
    )
    site.mkdir(parents=True, exist_ok=True)
    import packaging

    shutil.copytree(Path(packaging.__file__).parent, site / "packaging")
    for wheel in wheels:
        with zipfile.ZipFile(
            Path(urllib.request.url2pathname(wheel.url.removeprefix("file://")))
        ) as archive:
            archive.extractall(site)
    return python


@contextmanager
def _wheel_server(
    wheel: LockedWheel, payload: bytes, outcome: str
) -> Iterator[tuple[LockedWheel, list[int]]]:
    requests: list[int] = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self) -> None:
            requests.append(1)
            if outcome == "exhausted" or outcome == "disconnect" and len(requests) == 1:
                self.close_connection = True
                return
            if outcome == "503" and len(requests) == 1 or outcome == "404":
                self.send_error(int(outcome))
                return
            content = (
                b"x" * len(payload)
                if outcome == "hash"
                else payload[:-1]
                if outcome == "short"
                else payload + b"x"
                if outcome == "oversize"
                else payload
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            if outcome == "partial" and len(requests) == 1:
                self.wfile.write(content[:7])
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_RDWR)
                self.close_connection = True
                return
            self.wfile.write(content)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield (
            replace(wheel, url=f"http://127.0.0.1:{server.server_port}/{wheel.filename}"),
            requests,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("outcome", ["disconnect", "partial", "503"])
def test_pack_install_retries_interrupted_wheel_download(tmp_path: Path, outcome: str) -> None:
    wheel = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "VALUE = 23\n")
    payload = (tmp_path / wheel.filename).read_bytes()
    python = _generation(tmp_path / "generation/python", [])
    with _wheel_server(wheel, payload, outcome) as (remote, requests):
        lock = PackLock(
            "example",
            "linux-cpu",
            ">=3.12",
            ("fixture-extra==1.2",),
            (),
            (LockedDistribution("fixture-extra", "1.2", (remote,)),),
        )
        plan = plan_pack(
            lock, GenerationPackages.inspect(python), variant="linux-cpu", own_environment_size=0
        )
        installed = provision_pack(
            plan,
            generation_python=python,
            packs=tmp_path / "generation/packs",
            wheel_store=tmp_path / "store",
            uv_cache=tmp_path / "cache",
            variant="linux-cpu",
        )
        assert (
            subprocess.check_output(
                [str(installed), "-c", "import fixture_extra; print(fixture_extra.VALUE)"],
                text=True,
            ).strip()
            == "23"
        )
        assert len(requests) == 2
        assert not list((tmp_path / "store").rglob("*.partial"))


@pytest.mark.parametrize("outcome", ["exhausted", "404", "hash", "short", "oversize", "offline"])
def test_pack_download_retry_refusals_preserve_verification_and_offline(
    tmp_path: Path, outcome: str
) -> None:
    wheel = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "VALUE = 23\n")
    with _wheel_server(wheel, (tmp_path / wheel.filename).read_bytes(), outcome) as (
        remote,
        requests,
    ):
        lock = PackLock(
            "example",
            "linux-cpu",
            ">=3.12",
            ("fixture-extra==1.2",),
            (),
            (LockedDistribution("fixture-extra", "1.2", (remote,)),),
        )
        plan = plan_pack(
            lock,
            GenerationPackages.inspect(Path(sys.executable)),
            variant="linux-cpu",
            own_environment_size=0,
        )
        with pytest.raises(ProvisionError) as failure:
            fetch_pack_wheels(plan, tmp_path / "store", offline=outcome == "offline")
        assert "pack example:" in str(failure.value)
        assert remote.url in str(failure.value)
        assert {
            "exhausted": "failed after 3 tries",
            "404": "HTTP Error 404",
            "hash": "wheel hash or size mismatch",
            "short": "wheel hash or size mismatch",
            "oversize": "wheel exceeds locked size",
            "offline": "offline pack wheel missing",
        }[outcome] in str(failure.value)
        assert len(requests) == (3 if outcome == "exhausted" else 0 if outcome == "offline" else 1)
        assert not list((tmp_path / "store").rglob("*.whl"))
        assert not list((tmp_path / "store").rglob("*.partial"))


@pytest.mark.parametrize("measured", [False, True])
@pytest.mark.parametrize("outcome", ["partial", "exhausted", "hash"])
def test_lock_resolution_retries_verified_dependency_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, measured: bool, outcome: str
) -> None:
    api = _wheel(tmp_path, "dinkster-api", "0.0.3", "dinkster_api", "VALUE = 3\n")
    wheel = _wheel(
        tmp_path,
        "fixture-extra",
        "1.2",
        "fixture_extra",
        "VALUE = 23\n",
        requires=("dinkster-api>=0.0.3",),
    )
    with _wheel_server(wheel, (tmp_path / wheel.filename).read_bytes(), outcome) as (
        remote,
        requests,
    ):

        def compile_lock(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            output = Path(command[command.index("--output-file") + 1])
            rows = []
            for name, version, artifact in (
                ("dinkster-api", "0.0.3", api),
                ("fixture-extra", "1.2", remote),
            ):
                row = (
                    f'[[packages]]\nname="{name}"\nversion="{version}"\n'
                    f"[[packages.wheels]]\nurl={json.dumps(artifact.url)}\n"
                    f'hashes.sha256="{artifact.sha256}"\n'
                )
                if measured or name == "dinkster-api":
                    row += f"size={artifact.size}\n"
                rows.append(row)
            output.write_text("".join(rows))
            return subprocess.CompletedProcess(command, 0, "", "")

        monkeypatch.setattr(subprocess, "run", compile_lock)
        (tmp_path / "constraints.txt").write_text("")

        def resolve() -> PackLock:
            return resolve_pack_lock(
                pack="example",
                variant="linux-cpu",
                requirements=["fixture-extra==1.2"],
                python=Path(sys.executable),
                constraints=tmp_path / "constraints.txt",
                engine=">=0.0.3",
            )

        if outcome != "partial":
            with pytest.raises(ProvisionError) as failure:
                resolve()
            assert remote.url in str(failure.value)
            assert ("failed after 3 tries" if outcome == "exhausted" else "hash mismatch") in str(
                failure.value
            )
            if outcome == "exhausted":
                assert "pack example:" in str(failure.value)
            assert len(requests) == (3 if outcome == "exhausted" else 1)
            return
        lock = resolve()
        assert lock.requirements == ("fixture-extra==1.2", "dinkster-api>=0.0.3")
        assert [package.name for package in lock.packages] == ["fixture-extra"]
        assert len(requests) == (2 if measured else 3)


@pytest.mark.parametrize("source", ["index", "multiple-indexes", "constraint-index", "local"])
def test_resolved_wheel_issuer_uses_only_explicit_unambiguous_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    artifact = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "VALUE = 23\n")
    content = (tmp_path / artifact.filename).read_bytes()
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            requests.append(self.path)
            self.send_response(200 if self.path == f"/artifacts/{artifact.filename}" else 404)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()

        def do_GET(self) -> None:
            requests.append(self.path)
            if self.path in {"/simple/fixture-extra/", "/other/fixture-extra/"}:
                payload = (
                    f'<a href="/artifacts/{artifact.filename}#sha256={artifact.sha256}">'
                    f"{artifact.filename}</a>"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
            elif self.path == f"/artifacts/{artifact.filename}":
                payload = content
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
            else:
                payload = b""
                self.send_response(404)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        (tmp_path / "uv.toml").write_text(
            f'[[index]]\nurl = "{endpoint}/ambient"\n', encoding="ascii"
        )
        # The offline CI gate must still reach this test's loopback index.
        monkeypatch.delenv("UV_OFFLINE", raising=False)
        monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("UV_INDEX", endpoint + "/ambient")
        monkeypatch.setenv("UV_EXTRA_INDEX_URL", endpoint + "/ambient")
        monkeypatch.setenv("UV_FIND_LINKS", endpoint + "/ambient")
        monkeypatch.setenv("UV_CONFIG_FILE", str(tmp_path / "uv.toml"))
        constraints = tmp_path / "constraints.txt"
        constraints.write_text(
            (f"--extra-index-url {endpoint}/other\n" if source == "constraint-index" else "")
            + "fixture-extra==1.2\n"
        )
        lock = resolve_pack_lock(
            pack="example",
            variant="linux-cpu",
            requirements=["fixture-extra>=1"],
            python=Path(sys.executable),
            constraints=constraints,
            indexes=(endpoint + "/simple",)
            + ((endpoint + "/other",) if source == "multiple-indexes" else ()),
            find_links=(tmp_path,) if source == "local" else (),
        )
        wheel = lock.packages[0].wheels[0]
        assert lock.packages[0].wheels == (wheel,)
        assert wheel.filename == artifact.filename and wheel.sha256 == artifact.sha256
        assert wheel.registry == (endpoint + "/simple" if source == "index" else None)
        assert not any("ambient" in path for path in requests)
        assert wheel.url == (
            artifact.url if source == "local" else endpoint + "/artifacts/" + artifact.filename
        )
        encoded_wheel = json.loads(lock.to_json())["packages"][0]["wheels"][0]
        assert encoded_wheel.get("registry") == wheel.registry
        assert ("registry" in encoded_wheel) == (wheel.registry is not None)
        assert PackLock.from_json(lock.to_json()) == lock
    finally:
        server.shutdown()
        thread.join(timeout=10)
        server.server_close()


@pytest.mark.parametrize("failure", ["missing", "hash", "short", "oversize"])
def test_pack_download_failure_names_pack_url_and_verification_result(
    tmp_path: Path, failure: str
) -> None:
    wheel = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 23\n")
    other = _wheel(tmp_path, "another-extra", "2.3", "another_extra", "value = 47\n")
    (tmp_path / other.filename).unlink()
    source = tmp_path / wheel.filename
    if failure == "missing":
        source.unlink()
    else:
        data = source.read_bytes()
        source.write_bytes(
            b"x" * len(data)
            if failure == "hash"
            else data[:-1]
            if failure == "short"
            else data + b"x"
        )
    lock = PackLock(
        "example",
        "linux-cpu",
        ">=3.12",
        ("fixture-extra==1.2",),
        (),
        (
            LockedDistribution("fixture-extra", "1.2", (wheel,)),
            LockedDistribution("another-extra", "2.3", (other,)),
        ),
    )
    generation = tmp_path / "generations/1"
    python = _generation(generation / "python", [])
    plan = plan_pack(
        lock, GenerationPackages.inspect(python), variant="linux-cpu", own_environment_size=9000
    )
    store = tmp_path / "store"
    with pytest.raises(ProvisionError) as error:
        provision_pack(
            plan,
            generation_python=python,
            packs=generation / "packs",
            wheel_store=store,
            uv_cache=tmp_path / "cache",
            variant="linux-cpu",
        )
    message = str(error.value)
    assert f"pack example: {wheel.url}: download/verification failed:" in message
    assert f"pack example: {other.url}: download/verification failed:" in message
    assert {
        "missing": "urlopen error",
        "hash": "wheel hash or size mismatch",
        "short": "wheel hash or size mismatch",
        "oversize": "wheel exceeds locked size",
    }[failure] in message
    assert not (object_path(store, "sha256:" + wheel.sha256) / wheel.filename).exists()
    assert not list(store.rglob("*.partial"))
    assert not (generation / "packs/example").exists()


@pytest.mark.parametrize("host_path", ["PYTHONPATH", "PYTHONUSERBASE"])
def test_layered_pack_downloads_only_extra_and_rebuilds_on_new_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_path: str
) -> None:
    torch = _wheel(tmp_path, "torch", "2.14.1", "torch", "value = 41\n")
    cv = _wheel(tmp_path, "opencv-contrib-python-headless", "5.0", "cv2", "value = 17\n")
    extra = _wheel(
        tmp_path,
        "fixture-extra",
        "1.2",
        "fixture_extra",
        "import torch, cv2\ndef node(): return torch.value + cv2.value\n",
    )
    extra = replace(extra, registry="https://issuer.example.test")
    alternative_source = tmp_path / "alternative"
    alternative_source.mkdir()
    alternative = _wheel(
        alternative_source, "fixture-extra", "1.2", "fixture_extra", "def node(): return -999\n"
    )
    lock = PackLock(
        "example",
        "linux-cpu",
        ">=3.12",
        (
            "torch>=2",
            normalize_requirement("opencv-python[ffmpeg]>=4"),
            "fixture-extra==1.2",
        ),
        (),
        tuple(
            LockedDistribution(
                name, version, (wheel, alternative) if name == "fixture-extra" else (wheel,)
            )
            for name, version, wheel in (
                ("torch", "2.14.1", torch),
                ("opencv-contrib-python-headless", "5.0", cv),
                ("fixture-extra", "1.2", extra),
            )
        ),
    )
    store = tmp_path / "wheels"
    for number in (1, 2):
        generation = tmp_path / "generations" / str(number)
        parent = _generation(generation, [torch, cv])
        with monkeypatch.context() as environment:
            environment.setenv(host_path, str(tmp_path / "host"))
            site = (
                Path(
                    subprocess.check_output(
                        [str(parent), "-c", "import site; print(site.getusersitepackages())"],
                        text=True,
                    ).strip()
                )
                if host_path == "PYTHONUSERBASE"
                else tmp_path / "host"
            )
            metadata = site / "host_only-9.0.dist-info"
            metadata.mkdir(parents=True, exist_ok=True)
            (metadata / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: host-only\nVersion: 9.0\n"
            )
            facts = GenerationPackages.inspect(parent)
        assert facts.versions["torch"] == "2.14.1"
        assert "host-only" not in facts.versions
        plan = plan_pack(lock, facts, variant="linux-cpu", own_environment_size=987654)
        assert not plan.conflicts
        assert plan.wheels == (extra,)
        python = provision_pack(
            plan,
            generation_python=parent,
            packs=generation / "packs",
            wheel_store=store,
            uv_cache=tmp_path / "cache",
            variant="linux-cpu",
        )
        result = subprocess.run(
            [
                str(python),
                "-c",
                "import fixture_extra, torch, cv2, json, importlib.metadata as m; "
                "print(json.dumps([fixture_extra.node(), torch.__file__, cv2.__file__, "
                "json.loads(m.distribution('fixture-extra').read_text('direct_url.json'))]))",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        value, torch_file, cv_file, origin = json.loads(result.stdout)
        assert value == 58
        with urllib.request.urlopen(origin["url"]) as installed_wheel:
            assert hashlib.sha256(installed_wheel.read()).hexdigest() == extra.sha256
        assert Path(torch_file).is_relative_to(generation)
        assert Path(cv_file).is_relative_to(generation)
        assert not Path(torch_file).is_relative_to(generation / "packs")
        assert not Path(cv_file).is_relative_to(generation / "packs")
        assert pack_drift(python, lock, facts) == ()
        assert PackLock.read(generation / "packs/example/pack-lock.json") == lock
        receipt = json.loads((generation / "packs/example/installed-wheels.json").read_text())
        assert receipt == {
            "format": "dinkster.installed-wheels/1",
            "wheels": [
                {
                    "filename": extra.filename,
                    "sha256": extra.sha256,
                    "size": extra.size,
                    "registry": extra.registry,
                }
            ],
            "inherited": ["opencv-contrib-python-headless", "torch"],
        }
        assert [path.name for path in store.rglob("*.whl")] == [extra.filename]
        assert not list((generation / "packs").rglob("torch*"))


@pytest.mark.parametrize("rooted", [True, False])
@pytest.mark.parametrize(
    ("requirement", "transitive", "accepted"),
    [
        ("dinkster-inference", "dinkster-inference>=0.1.1", True),
        ("dinkster-inference<0.1.2", "dinkster-inference", False),
        ("dinkster-inference", "dinkster-inference<0.1.2", False),
        ("dinkster-inference", 'dinkster-inference<0.1.2; sys_platform == "win32"', True),
        ("dinkster-inference", 'dinkster-inference<0.1.2; extra == "limited"', True),
        ("fixture-extra[limited]", 'dinkster-inference<0.1.2; extra == "limited"', False),
    ],
)
def test_plan_checks_engine_requirements_instead_of_publication_versions(
    tmp_path: Path, requirement: str, transitive: str, accepted: bool, rooted: bool
) -> None:
    private = _wheel(
        tmp_path,
        "fixture-extra",
        "1.2",
        "fixture_extra",
        "VALUE = 1\n",
        requires=(transitive,),
    )
    lock = PackLock(
        "example",
        "linux-cpu",
        ">=3.12",
        (requirement, "fixture-extra==1.2") if rooted else (requirement,),
        (),
        (
            LockedDistribution("dinkster-inference", "0.1.1", ()),
            LockedDistribution("fixture-extra", "1.2", (private,)),
        ),
    )
    facts = GenerationPackages(
        {"dinkster-inference": "0.1.2"},
        "3.12.0",
        frozenset({Tag("py3", "none", "any")}),
        {"sys_platform": "linux"},
    )
    plan = plan_pack(lock, facts, variant="linux-cpu", own_environment_size=100)
    if accepted:
        assert not plan.conflicts, plan.conflicts
        assert plan.wheels == (private,)
        store = tmp_path / "store"
        fetch_wheel(private, store)
        (tmp_path / private.filename).unlink()
        assert (
            plan_pack(
                lock,
                facts,
                variant="linux-cpu",
                own_environment_size=100,
                wheel_store=store,
                offline=True,
            )
            == plan
        )
    else:
        assert any("dinkster-inference" in conflict for conflict in plan.conflicts)


def test_plan_names_conflicts_and_own_environment_size(tmp_path: Path) -> None:
    torch = _wheel(tmp_path, "torch", "2.15", "torch", "")
    compiled = LockedWheel(
        "kernel-1-cp312-cp312-win_amd64.whl", 100, "a" * 64, "https://example.invalid/kernel.whl"
    )
    lock = PackLock(
        "example",
        "linux-cpu",
        ">=3.15",
        ("torch>=2.15",),
        (),
        (
            LockedDistribution("torch", "2.15", (torch,)),
            LockedDistribution("kernel", "1", (compiled,)),
        ),
    )
    facts = GenerationPackages(
        {"torch": "2.14.1"}, "3.14.6", frozenset({Tag("py3", "none", "any")}), {}
    )
    plan = plan_pack(lock, facts, variant="linux-cpu", own_environment_size=7654321)
    assert any("torch" in conflict and "2.14.1" in conflict for conflict in plan.conflicts)
    assert any("Python" in conflict for conflict in plan.conflicts)
    assert any(
        "kernel" in conflict and "no compatible wheel" in conflict for conflict in plan.conflicts
    )
    with pytest.raises(ProvisionError, match=r"own environment \(7654321 bytes\)"):
        plan.require_layering()


@pytest.mark.parametrize("multipart", [False, True])
def test_custom_archive_locks_use_selected_sources_and_target_constraints(
    tmp_path: Path, multipart: bool
) -> None:
    from dinkster_registry import LockedPack, Lockfile, build_artifact

    pinned = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 13\n")
    newer = _wheel(tmp_path, "fixture-extra", "2.0", "fixture_extra", "value = 99\n")
    source = tmp_path / "selected-source"
    source.mkdir()
    manifest = source / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname="example"\nnamespaces=["example"]\npublisher="dinkster"\n'
        'requires=["fixture-extra>=1"]\n[pack.entry]\nnodes="nodes:NODES"\n'
        + (
            '[[pack.parts]]\nname="plain"\n[pack.parts.entry]\nnodes="other:NODES"\n'
            if multipart
            else ""
        )
    )
    (source / "nodes.py").write_text('raise AssertionError("pack code must not be imported")\n')
    archive = tmp_path / "selected.zip"
    identity = build_artifact(source, archive)
    artifact = tmp_path / f"{identity.removeprefix('blake3:')}.zip"
    archive.rename(artifact)
    catalog = tmp_path / "selected.lock"
    catalog.write_text(
        Lockfile.of(
            [LockedPack("example", "3.7", identity, "dinkster", ("example",))]
        ).record_json()
    )
    # The checkout is not an input: resolution must use the locked archive's requirements.
    manifest.write_text("invalid checkout TOML\n")
    generation = tmp_path / "unsealed"
    generation.mkdir()
    constraints = generation / "constraints.txt"
    constraints.write_text(f"fixture-extra==1.2 --hash=sha256:{pinned.sha256}\n")
    original = {path: path.read_bytes() for path in (catalog, artifact, constraints)}
    command = [
        sys.executable,
        "-m",
        "dinkster.generation_packs",
        "--generation",
        str(generation),
        "--catalog-lock",
        str(catalog),
        "--artifacts",
        str(tmp_path),
        "--prepare-locks",
        str(tmp_path / "resolved"),
        "--variant",
        "my-custom-cuda",
        "--find-links",
        str(tmp_path),
        "--json",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert response["errors"] == []
    assert response["packs"] == ["example"]
    assert len(response["locks"]) == (2 if multipart else 1)
    if multipart:
        part_lock = PackLock.read(Path(response["locks"][1]))
        assert part_lock.pack == "example" and part_lock.part == "plain"
        assert part_lock.requirements == part_lock.packages == ()
        assert Path(response["locks"][1]).name == "example~plain.pack-lock.json"
    lock = PackLock.read(Path(response["locks"][0]))
    assert lock.pack == "example" and lock.variant == "my-custom-cuda"
    assert lock.requirements == ("fixture-extra>=1",)
    assert [(package.name, package.version) for package in lock.packages] == [
        ("fixture-extra", "1.2")
    ]
    assert lock.packages[0].wheels == (pinned,)
    assert {path: path.read_bytes() for path in original} == original
    assert sorted(path.name for path in generation.iterdir()) == ["constraints.txt"]
    constraints.write_text(f"fixture-extra==2.0 --hash=sha256:{newer.sha256}\n")
    command[command.index("--prepare-locks") + 1] = str(tmp_path / "newer-target")
    updated = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert updated.returncode == 0, updated.stderr
    updated_lock = PackLock.read(Path(json.loads(updated.stdout)["locks"][0]))
    assert updated_lock.packages[0].version == "2.0"
    assert updated_lock.packages[0].wheels == (newer,)
    assert PackLock.read(Path(response["locks"][0])).packages[0].version == "1.2"
    artifact.write_bytes(b"damaged selected archive")
    command[command.index("--prepare-locks") + 1] = str(tmp_path / "refused")
    refused = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert refused.returncode == 1
    assert json.loads(refused.stdout)["errors"]
    assert not list((tmp_path / "refused").glob("*.pack-lock.json"))
    assert not (generation / "dinkster.lock").exists()


@pytest.mark.parametrize("pack", ["dinkster-test-helpers", "dinkster-test-consumer"])
def test_helper_and_consumer_locks_layer_on_later_compatible_engine(
    tmp_path: Path, pack: str
) -> None:
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    engine_a = "0.0.3.dev235+g3a30be8a6f04"
    engine_b = "0.0.3.dev236+g0123456789ab"
    _wheel(wheels, "dinkster-api", engine_a, "dinkster_api", "VALUE = 1\n")
    torch = _wheel(wheels, "torch", "2.14.1", "torch", "VALUE = 41\n")
    _wheel(
        wheels,
        "dinkster-test-helpers",
        "0.0.2",
        "dinkster_test_helpers",
        "from importlib.metadata import version\n"
        "def engine_version(): return version('dinkster-api')\n",
        requires=("dinkster-api", "torch<2.15"),
    )
    _wheel(
        wheels,
        "dinkster-test-consumer",
        "0.0.4",
        "dinkster_test_consumer",
        "NODES = []\n",
        requires=("dinkster-test-helpers>=0.0.2,<1",),
    )
    constraints = tmp_path / "constraints.txt"
    constraints.write_text(f"dinkster-api=={engine_a}\ntorch==2.14.1\n")
    version = "0.0.2" if pack == "dinkster-test-helpers" else "0.0.4"
    lock = resolve_pack_lock(
        pack=pack,
        variant="linux-cpu",
        requirements=[f"{pack}=={version}"],
        python=Path(sys.executable),
        constraints=constraints,
        find_links=[wheels],
        engine=">=0.0.3.dev0,<0.1",
    )
    lock_path = tmp_path / "lock.json"
    lock.write(lock_path)
    lock = PackLock.read(lock_path)
    newer = tmp_path / "newer"
    newer.mkdir()
    api = _wheel(newer, "dinkster-api", engine_b, "dinkster_api", "VALUE = 2\n")
    parent = _generation(tmp_path / "generation/python", [api, torch])
    facts = GenerationPackages.inspect(parent)
    artifacts = {path.name: path.read_bytes() for path in wheels.iterdir()}
    plan = plan_pack(lock, facts, variant="linux-cpu", own_environment_size=9000)
    assert not plan.conflicts, plan.conflicts
    assert "dinkster-api" not in {package.name for package in lock.packages}
    for versions, refused in (
        ({**facts.versions, "torch": "2.15.0"}, "torch"),
        ({**facts.versions, "dinkster-api": "0.1.0"}, "dinkster-api"),
        (
            {key: value for key, value in facts.versions.items() if key != "dinkster-api"},
            "dinkster-api",
        ),
    ):
        bad = plan_pack(
            lock,
            replace(facts, versions=versions),
            variant="linux-cpu",
            own_environment_size=9000,
        )
        assert any(refused in conflict for conflict in bad.conflicts), bad.conflicts
    store = tmp_path / "store"
    store.mkdir()
    for wheel in plan.wheels:
        (store / wheel.filename).write_bytes(artifacts[wheel.filename])
    python = provision_pack(
        plan,
        generation_python=parent,
        packs=tmp_path / "generation/packs",
        wheel_store=store,
        uv_cache=tmp_path / "cache",
        variant="linux-cpu",
        offline=True,
    )
    if pack == "dinkster-test-consumer":
        result = subprocess.check_output(
            [
                str(python),
                "-I",
                "-c",
                "from dinkster_test_helpers import engine_version; print(engine_version())",
            ],
            text=True,
        )
        assert result.strip() == engine_b
    assert {path.name: path.read_bytes() for path in wheels.iterdir()} == artifacts


def test_transitive_api_constraints_and_legacy_exact_locks_remain_binding(tmp_path: Path) -> None:
    api = _wheel(tmp_path, "dinkster-api", "0.0.3.dev235", "dinkster_api", "value = 235\n")
    _wheel(
        tmp_path,
        "fixture-extra",
        "1.2",
        "fixture_extra",
        "value = 13\n",
        requires=("dinkster-api==0.0.3.dev235",),
    )
    with zipfile.ZipFile(tmp_path / "fixture_extra-1.2-py3-none-any.whl", "a") as archive:
        archive.writestr(
            "fixture_extra/_vendor/other-1.0.dist-info/METADATA",
            "Name: other\nVersion: 1.0\nRequires-Dist: dinkster-api==99\n",
        )
    parent = _generation(tmp_path / "generation", [api])
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("dinkster-api==0.0.3.dev235\n")
    facts = GenerationPackages.inspect(parent)
    for engine in (None, ">=0.0.3.dev0,<0.1"):
        lock = resolve_pack_lock(
            pack="example",
            variant="linux-cpu",
            requirements=["fixture-extra>=1"],
            python=parent,
            constraints=constraints,
            find_links=[tmp_path],
            engine=engine,
        )
        path = tmp_path / "lock.json"
        lock.write(path)
        restored = PackLock.read(path)
        assert restored == lock
        assert not plan_pack(
            restored, facts, variant="linux-cpu", own_environment_size=100
        ).conflicts
        newer = replace(facts, versions={**facts.versions, "dinkster-api": "0.0.3.dev240"})
        refused = plan_pack(restored, newer, variant="linux-cpu", own_environment_size=100)
        assert any("dinkster-api" in conflict for conflict in refused.conflicts)
        assert ("dinkster-api" in {package.name for package in lock.packages}) == (engine is None)


def test_local_resolution_uses_constraints_and_provision_rejects_bad_hash(tmp_path: Path) -> None:
    extra = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 13\n")
    _wheel(tmp_path, "fixture-extra", "2.0", "fixture_extra", "value = 99\n")
    parent = _generation(tmp_path / "generation", [])
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("fixture-extra==1.2\n")
    lock = resolve_pack_lock(
        pack="example",
        variant="linux-cpu",
        requirements=["fixture-extra>=1"],
        python=parent,
        constraints=constraints,
        find_links=[tmp_path],
    )
    assert [(package.name, package.version) for package in lock.packages] == [
        ("fixture-extra", "1.2")
    ]
    assert lock.packages[0].wheels[0].sha256 == extra.sha256
    pack_root = tmp_path / "checkout"
    pack_root.mkdir()
    (pack_root / "dinkster-pack.toml").write_text(
        '[pack]\nname="example"\nnamespaces=["example"]\nrequires=["fixture-extra>=1"]\n'
        '[pack.entry]\nnodes="example:NODES"\n'
    )
    published = tmp_path / "published.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "dinkster_workers.pack_lock",
            str(pack_root),
            "--variant",
            "linux-cpu",
            "--generation-python",
            str(parent),
            "--constraints",
            str(constraints),
            "--find-links",
            str(tmp_path),
            "--output",
            str(published),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert PackLock.read(published) == lock
    bad = replace(
        lock, packages=(replace(lock.packages[0], wheels=(replace(extra, sha256="b" * 64),)),)
    )
    plan = plan_pack(
        bad, GenerationPackages.inspect(parent), variant="linux-cpu", own_environment_size=9
    )
    with pytest.raises(ProvisionError, match="hash or size mismatch"):
        provision_pack(
            plan,
            generation_python=parent,
            packs=tmp_path / "packs",
            wheel_store=tmp_path / "store",
            uv_cache=tmp_path / "cache",
            variant="linux-cpu",
        )
    assert not venv_python(tmp_path / "packs/example").exists()


@pytest.mark.parametrize("minimum", ["1", "2"])
@pytest.mark.parametrize("shadowed_distribution", [False, True])
def test_shared_inference_reuses_only_closures_compatible_with_inherited_runtime(
    tmp_path: Path, minimum: str, shadowed_distribution: bool
) -> None:
    protected = [
        _wheel(
            tmp_path,
            name,
            version,
            module,
            "VALUE = 7\n",
            requires=(f"fixture-extra>={minimum}",) if name == "dinkster-inference" else (),
        )
        for name, version, module in (
            ("torch", "2.14.1+cpu", "torch"),
            ("dinkster-inference", "0.1.2", "dinkster_inference"),
            ("comfy-aimdo", "0.6.0", "comfy_aimdo"),
            ("dinkster-api", "0.0.8", "dinkster_api"),
        )
    ]
    selected = _wheel(tmp_path, "fixture-extra", "1.0", "fixture_extra", "VALUE = 11\n")
    baseline = _wheel(tmp_path, "fixture-extra", "2.0", "fixture_extra", "VALUE = 23\n")
    python = _generation(tmp_path / "generation/python", [*protected, baseline])
    if shadowed_distribution:
        shadowed = _wheel(
            tmp_path,
            "dinkster-inference",
            "9.0",
            "dinkster_inference",
            "VALUE = 99\n",
            requires=(f"fixture-extra>={3 - int(minimum)}",),
        )
        site = Path(
            subprocess.check_output(
                [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
            ).strip()
        )
        with zipfile.ZipFile(
            Path(urllib.request.url2pathname(shadowed.url.removeprefix("file://")))
        ) as archive:
            archive.extractall(site / "inherited")
        (site / "inherited.pth").write_text(str(site / "inherited") + "\n")
    lock = PackLock(
        "model-owner",
        "linux-cpu",
        ">=3.12",
        ("fixture-extra>=1,<2",),
        (),
        (
            LockedDistribution("fixture-extra", "1.0", (selected,)),
            LockedDistribution("torch", "2.0", ()),
        ),
    )
    if minimum == "2":
        with pytest.raises(ProvisionError, match="dependency conflict"):
            plan_inference((lock,), python=python, variant="linux-cpu", find_links=(tmp_path,))
    else:
        plan = plan_inference((lock,), python=python, variant="linux-cpu", find_links=(tmp_path,))
        assert not plan.conflicts
        assert {package.name: package.version for package in plan.lock.packages} == {
            "fixture-extra": "1.0",
            "torch": "2.14.1+cpu",
        }
        assert plan.overrides == ("fixture-extra",)


@pytest.mark.parametrize("multipart", [False, True])
def test_shared_inference_resolves_requirements_without_changing_parent(
    tmp_path: Path, multipart: bool
) -> None:
    protected = [
        _wheel(
            tmp_path,
            name,
            version,
            module,
            f"VALUE = {value}\n",
            requires=("fixture-extra>=1",) if name == "dinkster-inference" else (),
        )
        for name, version, module, value in (
            ("torch", "2.14.1+cpu", "torch", 19),
            ("dinkster-inference", "0.1.2", "dinkster_inference", 31),
            ("comfy-aimdo", "0.6.0", "comfy_aimdo", 47),
            ("dinkster-api", "0.0.8", "dinkster_api", 8),
        )
    ]
    versions = [
        _wheel(tmp_path, "fixture-extra", version, "fixture_extra", f"VALUE = {value}\n")
        for version, value in (("1.0", 13), ("2.0", 29), ("3.0", 53))
    ]
    target = tmp_path / "generation"
    python = _generation(target / "python", [*protected, versions[0]])
    original = GenerationPackages.inspect(python)
    locks = tuple(
        PackLock(
            name,
            "linux-cpu",
            ">=3.12",
            (requirement,),
            (),
            (LockedDistribution("fixture-extra", version, (wheel,)),),
        )
        for name, requirement, version, wheel in (
            ("model-owner", "fixture-extra>=1,<3", "1.0", versions[0]),
            ("model-consumer", "fixture-extra>=2,<4", "3.0", versions[2]),
        )
    )
    published_locks = {lock.pack: lock for lock in locks}
    if multipart:
        locks = (locks[0], replace(locks[1], pack=locks[0].pack, part="consumer"))
    with pytest.raises(ProvisionError, match="distinct, nonempty"):
        plan_inference(
            (locks[0], locks[0]), python=python, variant="linux-cpu", find_links=(tmp_path,)
        )
    plan = plan_inference(locks, python=python, variant="linux-cpu", find_links=(tmp_path,))
    assert not plan.conflicts
    assert {package.name: package.version for package in plan.lock.packages} == {
        "comfy-aimdo": "0.6.0",
        "dinkster-inference": "0.1.2",
        "fixture-extra": "2.0",
        "torch": "2.14.1+cpu",
    }
    assert plan.overrides == ("fixture-extra",)
    with pytest.raises(ProvisionError, match="overrides require a child environment"):
        provision_pack(
            plan,
            generation_python=python,
            packs=target / "inference",
            wheel_store=tmp_path / "store",
            uv_cache=tmp_path / "cache",
            variant="linux-cpu",
            in_process=True,
        )
    child = provision_pack(
        plan,
        generation_python=python,
        packs=target / "inference",
        wheel_store=tmp_path / "store",
        uv_cache=tmp_path / "cache",
        variant="linux-cpu",
    )
    output = subprocess.check_output(
        [
            str(child),
            "-c",
            "import fixture_extra, torch, dinkster_inference, comfy_aimdo; "
            "print(fixture_extra.VALUE, torch.VALUE, dinkster_inference.VALUE, comfy_aimdo.VALUE)",
        ],
        text=True,
    )
    assert output.strip() == "29 19 31 47"
    assert pack_drift(child, plan.lock, original, overrides=plan.overrides) == ()
    assert GenerationPackages.inspect(python) == original
    receipt = json.loads((child.parent.parent / "installed-wheels.json").read_text())
    assert [wheel["filename"] for wheel in receipt["wheels"]] == [versions[1].filename]
    assert receipt["inherited"] == ["comfy-aimdo", "dinkster-api", "dinkster-inference", "torch"]
    retained = PackLock.read(child.parent.parent / "pack-lock.json")
    assert retained == plan.lock
    transitive = _wheel(
        tmp_path,
        "fixture-transitive",
        "1.0",
        "fixture_transitive",
        "VALUE = 71\n",
        requires=("comfy-aimdo>=0.7",),
    )
    new_aimdo = _wheel(tmp_path, "comfy-aimdo", "0.7", "comfy_aimdo", "VALUE = 101\n")
    refused = replace(
        locks[1],
        requirements=("fixture-transitive",),
        packages=(LockedDistribution("fixture-transitive", "1.0", (transitive,)),),
    )
    with pytest.raises(ProvisionError) as failure:
        plan_inference(
            (locks[0], refused), python=python, variant="linux-cpu", find_links=(tmp_path,)
        )
    assert "comfy-aimdo" in str(failure.value)
    assert "fixture-transitive" in str(failure.value)
    assert "dependency conflict" in str(failure.value)
    for name, requirement in (
        ("torch", "torch>2.14.1"),
        ("dinkster-inference", "dinkster-inference<0.1.2"),
        ("comfy-aimdo", "comfy-aimdo>=0.7"),
    ):
        refused = replace(locks[1], requirements=(requirement,))
        with pytest.raises(ProvisionError) as failure:
            plan_inference(
                (locks[0], refused), python=python, variant="linux-cpu", find_links=(tmp_path,)
            )
        assert name in str(failure.value)
        assert "dependency conflict" in str(failure.value)
    assert GenerationPackages.inspect(python) == original
    changed = _generation(
        tmp_path / "changed/python",
        [*protected[:2], new_aimdo, protected[3]],
    )
    with pytest.raises(ProvisionError, match="comfy-aimdo.*0.7.*requirement"):
        provision_pack(
            plan,
            generation_python=changed,
            packs=tmp_path / "changed/inference",
            wheel_store=tmp_path / "store",
            uv_cache=tmp_path / "cache",
            variant="linux-cpu",
        )
    assert not (tmp_path / "changed/inference/shared-inference").exists()

    from dinkster_registry import LockedPack, Lockfile, build_artifact
    from dinkster_supervisor.environment_history import capture_software
    from dinkster_supervisor.environment_state import Generation, content_digest

    from dinkster.generation_packs import stage_generation_packs

    for wheel in (*protected, *versions):
        fetch_wheel(wheel, tmp_path / "store")
    entries = []
    artifacts = {}
    for name in ("model-owner", "model-consumer"):
        source = tmp_path / name
        source.mkdir()
        (source / "dinkster-pack.toml").write_text(
            f'[pack]\nname="{name}"\npublisher="dinkster"\n'
            f'namespaces=["{name}"]\nrequires=["fixture-extra>=2,<3"]\n'
            '[pack.entry]\nnodes="fixture:NODES"\n'
        )
        (source / "fixture.py").write_text("NODES = []\n")
        archive = tmp_path / f"{name}.zip"
        identity = build_artifact(source, archive)
        entries.append(LockedPack(name, "1.0", identity, "dinkster", (name,), "registry"))
        artifacts[name] = archive
    previous = None
    for number in (1, 2, 3, 4):
        managed = tmp_path / f"managed-{number}"
        parent = _generation(managed / "python", [*protected, versions[0]])
        if os.name != "nt":
            (parent.parent / "python3").symlink_to(parent.name)
        stage_generation_packs(managed, Lockfile.of(entries), artifacts)
        for entry in entries:
            member = managed / "packs" / entry.pack
            subprocess.run(
                ["uv", "venv", "--python", str(parent), "--system-site-packages", str(member)],
                check=True,
                capture_output=True,
            )
            member_lock = published_locks[entry.pack]
            if number == 4:
                member_lock = replace(member_lock, requirements=("fixture-extra>=2,<3",))
            member_lock.write(member / "pack-lock.json")
        command = [
            sys.executable,
            "-m",
            "dinkster.manager",
            "--root",
            "",
            "prepare-inference",
            "--generation",
            str(managed),
            "--wheel-store",
            str(tmp_path / "store"),
            "--uv-cache",
            str(tmp_path / "cache"),
        ]
        if previous is not None:
            command.extend(["--source-generation", str(previous)])
        if number >= 3:
            command.extend(["--isolated-inference-pack", "model-owner"])
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        record = json.loads((managed / "inference-process.json").read_text())
        assert record == {
            "format": "dinkster.inference-process/2",
            "members": ["model-consumer"] if number >= 3 else ["model-consumer", "model-owner"],
            "environment": "inference/shared-inference",
            "parentVersions": {
                "torch": "2.14.1+cpu",
                "dinkster-inference": "0.1.2",
                "comfy-aimdo": "0.6.0",
                "dinkster-api": "0.0.8",
            },
        }
        shared = managed / "inference/shared-inference"
        assert subprocess.check_output(
            [
                str(venv_python(shared)),
                "-c",
                "import fixture_extra; print(fixture_extra.VALUE)",
            ],
            text=True,
        ).strip() == ("53" if number == 3 else "29")
        if number == 2:
            assert previous is not None
            assert (shared / "pack-lock.json").read_bytes() == (
                previous / "inference/shared-inference/pack-lock.json"
            ).read_bytes()
        constraints = managed / "constraints.txt"
        constraints.write_text("")
        references = subprocess.run(
            [
                sys.executable,
                "-m",
                "dinkster_workers.pack_environment",
                "references",
                "--generation",
                str(managed),
                "--generation-python",
                str(parent),
                "--constraints",
                str(constraints),
                "--variant",
                "linux-cpu",
                "--worker-protocol",
                str(PROTOCOL_VERSION),
                "--wheel-store",
                str(tmp_path / "store"),
                "--uv-cache",
                str(tmp_path / "cache"),
                "--own-environment-size",
                "0",
            ],
            capture_output=True,
            text=True,
        )
        assert references.returncode == 0, references.stderr
        expected_hashes = {wheel.sha256 for wheel in (*protected[:3], *versions)}
        if number == 3:
            expected_hashes = {versions[0].sha256, versions[2].sha256}
        assert set(json.loads(references.stdout)["wheelHashes"]) == expected_hashes
        metadata = (
            "constraints.txt",
            "dinkster.lock",
            "inference-process.json",
            "inference/shared-inference/pack-lock.json",
            "inference/shared-inference/installed-wheels.json",
        )
        Generation(
            number,
            "sha256:" + "a" * 64,
            "1.0",
            "sha256:" + "b" * 64,
            content_digest(constraints),
            "linux-cpu",
            PROTOCOL_VERSION,
            tuple((name, content_digest(managed / name)) for name in metadata),
        ).write(managed / "build.json")
        snapshot = capture_software(managed, inspect_wheel_tags=False)
        assert snapshot["metadata"] == {
            name: (managed / name).read_bytes().decode("utf-8") for name in metadata
        }
        saved = (shared / "pack-lock.json").read_bytes()
        (shared / "pack-lock.json").write_text("{}\n")
        with pytest.raises(ValueError, match="intact software metadata"):
            capture_software(managed, inspect_wheel_tags=False)
        (shared / "pack-lock.json").write_bytes(saved)
        previous = managed


def test_public_inference_admission_records_members_and_node_refusals(tmp_path: Path) -> None:
    from dinkster_registry import LockedPack, Lockfile, build_artifact
    from dinkster_workers.doctor import prepare_catalog

    from dinkster.generation_packs import load_generation_packs, stage_generation_packs

    protected = [
        _wheel(tmp_path, name, version, module, "VALUE = 1\n")
        for name, version, module in (
            ("torch", "2.14.1+cpu", "torch"),
            ("dinkster-inference", "0.1.2", "dinkster_inference"),
            ("comfy-aimdo", "0.6.0", "comfy_aimdo"),
            ("dinkster-api", "0.0.8", "dinkster_api"),
        )
    ]
    generation = tmp_path / "managed"
    parent = _generation(generation / "python", protected)
    if os.name != "nt":
        (parent.parent / "python3").symlink_to(parent.name)
    store = tmp_path / "wheels"
    extra = _wheel(tmp_path, "mounted-extra", "1.0", "mounted_extra", "VALUE = 1\n")
    for wheel in (*protected, extra):
        fetch_wheel(wheel, store)
    entries = []
    artifacts = {}
    first_party = ("owner", "mounted")
    for name in (
        "owner",
        "compatible",
        "conflicting",
        "network",
        "writable",
        "mounted",
        "optout",
        "plain",
    ):
        root = tmp_path / name
        root.mkdir()
        manifest = root / "dinkster-pack.toml"
        module = name.replace("-", "_")
        manifest.write_text(
            f'[pack]\nname="{name}"\npublisher="'
            + ("dinkster" if name in first_party else "example")
            + f'"\nnamespaces=["{module}"]\n'
            + ('type-namespaces=["owner.STATE"]\n' if name == "owner" else "")
            + f'[pack.entry]\nnodes="{module}:NODES"\n'
            + (f'types="{module}:register_types"\n' if name == "owner" else "")
            + ("[pack.sandbox]\nnetwork=true\n" if name == "network" else "")
            + ("[pack.sandbox]\nwritable-mounts=true\n" if name in ("writable", "mounted") else "")
        )
        (root / f"{module}.py").write_text(
            f'''from dinkster_schema import Node, NodeSchema, Input, Output, TypeExpr

def register_types(registry):
    from dinkster_values import register_resident_type
    register_resident_type(registry, "owner.STATE")

class Touch(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type="{module}.touch",
            body=(Input("state", TypeExpr.list_of(TypeExpr.concrete("owner.STATE")),
                              lazy={name in ("plain", "mounted")}),
            Output("value", TypeExpr.concrete("INT")),))
    @classmethod
    def execute(cls, state):
        return cls.outputs(value=state[0]["weight"] * 3)

class Plain(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type="{module}.plain",
            body=(Output("value", TypeExpr.concrete("INT")),))
    @classmethod
    def execute(cls):
        return cls.outputs(value=17)

NODES = [Touch, Plain]
'''
        )
        archive = tmp_path / f"{name}.zip"
        identity = build_artifact(root, archive)
        entries.append(
            LockedPack(
                name,
                "1.0",
                identity,
                "dinkster" if name in first_party else "example",
                (module,),
                "registry",
            )
        )
        artifacts[name] = archive
        environment = generation / "packs" / name
        subprocess.run(
            ["uv", "venv", "--python", str(parent), "--system-site-packages", str(environment)],
            check=True,
            capture_output=True,
        )
        PackLock(
            name,
            "linux-cpu",
            ">=3.12",
            {"conflicting": ("comfy-aimdo>=0.7",), "mounted": ("mounted-extra==1.0",)}.get(
                name, ()
            ),
            (),
            (LockedDistribution("mounted-extra", "1.0", (extra,)),) if name == "mounted" else (),
        ).write(environment / "pack-lock.json")
    stage_generation_packs(generation, Lockfile.of(entries), artifacts)
    for entry in entries:
        report = prepare_catalog(
            generation / "pack-sources" / entry.pack / "dinkster-pack.toml",
            interpreter=sys.executable,
        )
        assert report.ok, report.findings
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dinkster.manager",
            "--root",
            "",
            "prepare-inference",
            "--generation",
            str(generation),
            "--wheel-store",
            str(store),
            "--uv-cache",
            str(tmp_path / "cache"),
            "--isolated-inference-pack",
            "optout",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    record = json.loads((generation / "inference-process.json").read_text())
    assert set(record["members"]) == {"owner", "compatible"}
    assert "Shared inference members: owner, compatible" in result.stdout
    # A writable-mounts request is a sandbox grant, so those packs share the
    # process only without pack sandboxing, on an environment that carries them.
    assert record["unsandboxedMembers"] == ["mounted", "writable"]
    assert "Shared inference members without pack sandboxing: mounted, writable" in result.stdout
    shared_lock = PackLock.read(generation / "inference/shared-inference/pack-lock.json")
    assert "mounted-extra" in {package.name for package in shared_lock.packages}
    for name, expected in (
        ("conflicting", "comfy-aimdo"),
        ("network", "pack.sandbox.network"),
        ("writable", "pack.sandbox.writable-mounts"),
        ("optout", "per-pack inference switch"),
    ):
        refusal = record["refusals"][name]
        assert expected in refusal["reason"]
        assert refusal["reason"] in result.stdout
        assert refusal["nodes"] == [name.replace("-", "_") + ".touch"]
    (generation / "build.json").write_text(
        json.dumps(
            {
                "format": "dinkster.generation/1",
                "variant": "linux-cpu",
                "isolatedInferencePacks": ["optout"],
            }
        )
    )
    _, specs = load_generation_packs(generation)
    for spec in specs:
        name = Path(spec.manifest).parent.name
        if name in record["refusals"]:
            assert spec.worker_group is None
            assert name.replace("-", "_") + ".plain" not in spec.node_unavailability
            assert spec.node_unavailability == {
                name.replace("-", "_") + ".touch": record["refusals"][name]["reason"]
            }
        elif name == "compatible":
            assert spec.worker_group is not None
        elif name in ("plain", "mounted"):
            assert spec.worker_group is None
            assert not spec.node_unavailability
    _, unsandboxed = load_generation_packs(generation, sandbox_packs=False)
    for spec in unsandboxed:
        name = Path(spec.manifest).parent.name
        if name in ("owner", "compatible", "writable", "mounted"):
            assert spec.worker_group is not None
            assert not spec.node_unavailability
        else:
            assert spec.worker_group is None

    async def scenario() -> None:
        from aiohttp.test_utils import TestClient, TestServer
        from dinkster_graph import Graph, GraphNode, graph_to_wire
        from dinkster_server import STATE_KEY, create_app

        from dinkster.compose import compose_serving

        composition = await compose_serving(specs, include_default_packs=False)
        try:
            app = create_app(composition.make_engine, composition.schemas)
            async with TestClient(TestServer(app)) as client:
                catalog = await (await client.get("/api/nodes")).json()
                for name, refusal in record["refusals"].items():
                    assert (
                        catalog["nodes"][name + ".touch"]["unavailableReason"] == refusal["reason"]
                    )
                    assert "unavailableReason" not in catalog["nodes"][name + ".plain"]
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "admission",
                        "jobId": "refused",
                        "graph": graph_to_wire(
                            Graph(nodes={"touch": GraphNode("conflicting.touch")})
                        ),
                        "targets": ["touch"],
                    },
                )
                refused = await response.json()
                assert response.status == 400, refused
                assert refused["message"] == record["refusals"]["conflicting"]["reason"]
                assert app[STATE_KEY].queue.get("admission", "refused") is None
        finally:
            await composition.close()

    from tests.async_scenarios import run_scenario

    run_scenario(scenario())


@pytest.mark.parametrize("refusal", [None, "conflict", "network", "optout"])
def test_generation_admits_multipart_pack_atomically_and_runs_selected_parts(
    tmp_path: Path, refusal: str | None
) -> None:
    from dinkster_registry import LockedPack, Lockfile, build_artifact
    from dinkster_workers.doctor import prepare_catalog

    from dinkster.generation_packs import load_generation_packs, stage_generation_packs

    protected = [
        _wheel(tmp_path, name, version, module, "VALUE = 1\n")
        for name, version, module in (
            ("torch", "2.14.1+cpu", "torch"),
            ("dinkster-inference", "0.1.2", "dinkster_inference"),
            ("comfy-aimdo", "0.6.0", "comfy_aimdo"),
            ("dinkster-api", "0.0.8", "dinkster_api"),
        )
    ]
    generation = tmp_path / "managed"
    parent = _generation(generation / "python", protected)
    if os.name != "nt":
        (parent.parent / "python3").symlink_to(parent.name)
    store = tmp_path / "wheels"
    for wheel in protected:
        fetch_wheel(wheel, store)
    entries = []
    artifacts = {}
    for name in ("owner", "helper"):
        root = tmp_path / name
        root.mkdir()
        (root / f"{name}_nodes.py").write_text(
            """import os
from dinkster_schema import Node, NodeSchema, Input, Output, TypeExpr
from dinkster_values import register_resident_type
STATE = TypeExpr.concrete("owner.STATE")
INT = TypeExpr.concrete("INT")
def register_types(registry): register_resident_type(registry, "owner.STATE")
class Source(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type="owner.source", body=(
            Output("state", STATE), Output("pid", INT)))
    @classmethod
    def execute(cls): return cls.outputs(state={"weight": 7}, pid=os.getpid())
class Touch(Node):
    factor = 3
    node_type = "helper.touch"
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type=cls.node_type, body=(
            Input("state", STATE), Input("plain", INT),
            Output("value", INT), Output("pid", INT)))
    @classmethod
    def execute(cls, state, plain):
        return cls.outputs(value=state["weight"] * cls.factor + plain, pid=os.getpid())
class Patch(Touch):
    factor = 5
    node_type = "helper.patch"
class Plain(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type="helper.plain", body=(
            Output("value", INT), Output("pid", INT)))
    @classmethod
    def execute(cls): return cls.outputs(value=11, pid=os.getpid())
SOURCE = (Source,)
MAIN = (Touch,)
PATCH = (Patch,)
PLAIN = (Plain,)
"""
        )
        text = (
            f'[pack]\nname="{name}"\npublisher="'
            + ("dinkster" if name == "owner" else "example")
            + f'"\nnamespaces=["{name}"]\n'
            + ('type-namespaces=["owner.STATE"]\n' if name == "owner" else "")
            + "[pack.entry]\n"
            + (
                'nodes="nodes:SOURCE"\ntypes="nodes:register_types"\n'
                if name == "owner"
                else 'nodes="nodes:MAIN"\n'
            )
        )
        if name == "helper":
            text += '[[pack.parts]]\nname="patch"\n'
            if refusal == "conflict":
                text += 'requires=["comfy-aimdo>=0.7"]\n'
            text += '[pack.parts.entry]\nnodes="nodes:PATCH"\n'
            if refusal == "network":
                text += "[pack.parts.sandbox]\nnetwork=true\n"
            text += '[[pack.parts]]\nname="plain"\n[pack.parts.entry]\nnodes="nodes:PLAIN"\n'
        (root / "dinkster-pack.toml").write_text(text.replace("nodes:", name + "_nodes:"))
        archive = tmp_path / f"{name}.zip"
        digest = build_artifact(root, archive)
        entries.append(
            LockedPack(
                name,
                "1.0",
                digest,
                "dinkster" if name == "owner" else "example",
                (name,),
                "registry",
            )
        )
        artifacts[name] = archive
        for part in (None,) if name == "owner" else (None, "patch", "plain"):
            dependency = PackLock(
                name,
                "linux-cpu",
                ">=3.12",
                ("comfy-aimdo>=0.7",) if part == "patch" and refusal == "conflict" else (),
                (),
                (),
                part=part,
            )
            environment = generation / "packs" / dependency.execution_id
            subprocess.run(
                ["uv", "venv", "--python", str(parent), "--system-site-packages", str(environment)],
                check=True,
                capture_output=True,
            )
            dependency.write(environment / "pack-lock.json")
    stage_generation_packs(generation, Lockfile.of(entries), artifacts)
    for entry in entries:
        for part in (None,) if entry.pack == "owner" else (None, "patch", "plain"):
            report = prepare_catalog(
                generation / "pack-sources" / entry.pack / "dinkster-pack.toml",
                part=part,
                interpreter=sys.executable,
            )
            assert report.ok, report.findings
    arguments = [
        sys.executable,
        "-m",
        "dinkster.manager",
        "--root",
        "",
        "prepare-inference",
        "--generation",
        str(generation),
        "--wheel-store",
        str(store),
        "--uv-cache",
        str(tmp_path / "cache"),
    ]
    if refusal == "optout":
        arguments += ["--isolated-inference-pack", "helper"]
    result = subprocess.run(arguments, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    record = json.loads((generation / "inference-process.json").read_text())
    assert set(record["members"]) == (
        {"owner", "helper", "helper~patch"} if refusal is None else {"owner"}
    )
    runtime_site = Path(
        subprocess.check_output(
            [str(parent), "-c", "import site; print(site.getsitepackages()[0])"], text=True
        ).strip()
    )
    (runtime_site / "runtime.pth").write_text(f"import sys; sys.path[:0] = {sys.path!r}\n")
    if refusal is not None:
        assert set(record["refusals"]) == {"helper", "helper~patch"}
        reason = {
            "conflict": "comfy-aimdo",
            "network": "pack.sandbox.network",
            "optout": "per-pack inference switch",
        }[refusal]
        for name, node in (("helper", "helper.touch"), ("helper~patch", "helper.patch")):
            assert name in record["refusals"][name]["reason"]
            assert reason in record["refusals"][name]["reason"]
            if refusal != "optout":
                assert "helper~patch" in record["refusals"][name]["reason"]
            assert record["refusals"][name]["nodes"] == [node]
    (generation / "build.json").write_text(
        json.dumps(
            {
                "format": "dinkster.generation/1",
                "variant": "linux-cpu",
                "isolatedInferencePacks": ["helper"] if refusal == "optout" else [],
            }
        )
    )
    _, specs = load_generation_packs(generation)
    assert len(specs) == 4
    assert {spec.part for spec in specs if Path(spec.manifest).parent.name == "helper"} == {
        None,
        "patch",
        "plain",
    }
    assert {name for spec in specs for name in spec.packs or {}} == {"owner", "helper"}
    for allowed in ([], ["owner"], ["helper"]):
        _, filtered = load_generation_packs(
            generation, selection={"allow": allowed, "excludePartners": False}
        )
        assert {name for spec in filtered for name in spec.packs or {}} == set(allowed)
        assert len(filtered) == (3 if allowed == ["helper"] else len(allowed))
        for spec in filtered:
            original = next(
                row for row in specs if row.manifest == spec.manifest and row.part == spec.part
            )
            assert spec.node_unavailability == original.node_unavailability
            assert spec.python == original.python
            assert all(
                Path(path).name in allowed for path in spec.env["PYTHONPATH"].split(os.pathsep)
            )
            assert all(Path(path).parent.name in allowed for path in spec.group_manifests)
            if spec.worker_group is not None:
                assert spec.group_parts == ((None, "patch") if allowed == ["helper"] else (None,))
    for spec in specs:
        name = Path(spec.manifest).parent.name
        execution = name if spec.part is None else name + "~" + spec.part
        assert (spec.worker_group is not None) == (execution in record["members"])
        if spec.worker_group is not None:
            assert spec.group_parts == ((None, None, "patch") if refusal is None else (None,))
        else:
            assert Path(str(spec.python)).parent.parent.name == execution

    async def scenario() -> None:
        from dinkster_graph import Graph, GraphNode, Link

        from dinkster.compose import ServingComposer

        composer = ServingComposer()
        try:
            for spec in composer.order_pack_entries(specs):
                await composer.add_pack(spec)
            assert set(composer.composition.packs) == {"owner", "helper"}
            assert set(composer.pack_specs()) == {"owner", "helper", "helper~patch", "helper~plain"}
            for _ in range(2):
                graph = Graph(
                    nodes={
                        "source": GraphNode("owner.source"),
                        "plain": GraphNode("helper.plain"),
                        "touch": GraphNode(
                            "helper.touch",
                            {"state": Link("source", "state"), "plain": Link("plain", "value")},
                        ),
                        "patch": GraphNode(
                            "helper.patch",
                            {"state": Link("source", "state"), "plain": Link("plain", "value")},
                        ),
                    }
                )
                engine = composer.composition.make_engine(lambda _event: None)
                targets = (
                    ["plain"] if refusal is not None else ["source", "plain", "touch", "patch"]
                )
                run = await engine.run(graph, targets)
                assert run.outputs["plain"]["value"].resolve() == 11
                if refusal is None:
                    assert run.outputs["touch"]["value"].resolve() == 32
                    assert run.outputs["patch"]["value"].resolve() == 46
                    assert (
                        run.outputs["touch"]["pid"].resolve()
                        == run.outputs["source"]["pid"].resolve()
                    )
                    assert (
                        run.outputs["patch"]["pid"].resolve()
                        == run.outputs["source"]["pid"].resolve()
                    )
                    assert (
                        run.outputs["plain"]["pid"].resolve()
                        != run.outputs["source"]["pid"].resolve()
                    )
                else:
                    from aiohttp.test_utils import TestClient, TestServer
                    from dinkster_graph import graph_to_wire
                    from dinkster_server import STATE_KEY, create_app

                    app = create_app(composer.composition.make_engine, composer.composition.schemas)
                    async with TestClient(TestServer(app)) as client:
                        for target, name in (("touch", "helper"), ("patch", "helper~patch")):
                            response = await client.post(
                                "/api/jobs",
                                json={
                                    "clientId": "multipart",
                                    "jobId": target,
                                    "graph": graph_to_wire(
                                        Graph(
                                            nodes={
                                                key: node
                                                for key, node in graph.nodes.items()
                                                if key in {"source", "plain", target}
                                            }
                                        )
                                    ),
                                    "targets": [target],
                                },
                            )
                            refused = await response.json()
                            assert response.status == 400, refused
                            assert refused["message"] == record["refusals"][name]["reason"]
                            assert app[STATE_KEY].queue.get("multipart", target) is None
                await composer.reload_pack("helper~plain")
                await composer.reload_pack("owner")
        finally:
            await composer.close()

    from tests.async_scenarios import run_scenario

    run_scenario(scenario())
    if refusal is None:
        from dinkster.compose import CompositionError

        recorded = generation / "inference-process.json"
        original = recorded.read_bytes()
        record["members"].remove("helper~patch")
        recorded.write_text(json.dumps(record))
        with pytest.raises(CompositionError, match="partially admits.*helper.*helper~patch"):
            load_generation_packs(generation)
        recorded.write_bytes(original)


def test_direct_local_wheel_wins_over_same_version_retained_wheel(tmp_path: Path) -> None:
    older, selected = tmp_path / "older", tmp_path / "selected"
    older.mkdir()
    selected.mkdir()
    stale = _wheel(older, "fixture-extra", "1.2", "fixture_extra", "value = 13\n")
    chosen = _wheel(selected, "fixture-extra", "1.2", "fixture_extra", "value = 29\n")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("fixture-extra==1.2\n")
    lock = resolve_pack_lock(
        pack="example",
        variant="linux-cpu",
        requirements=["fixture-extra>=1", f"fixture-extra @ {chosen.url}"],
        python=Path(sys.executable),
        constraints=constraints,
        find_links=[older, selected],
    )
    assert stale.sha256 != chosen.sha256
    assert lock.packages == (LockedDistribution("fixture-extra", "1.2", (chosen,)),)
    path = tmp_path / "pack-lock.json"
    lock.write(path)
    assert PackLock.read(path) == lock
    parent = _generation(tmp_path / "generation", [stale])
    plan = plan_pack(
        lock, GenerationPackages.inspect(parent), variant="linux-cpu", own_environment_size=9
    )
    assert plan.conflicts
    with pytest.raises(ProvisionError, match="does not satisfy the requirement"):
        plan.require_layering()


def test_direct_remote_wheel_is_locked_and_verified(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "VALUE = 29\n")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("")
    with _wheel_server(wheel, (tmp_path / wheel.filename).read_bytes(), "ok") as (remote, _):
        requirement = f"fixture-extra @ {remote.url}#sha256={remote.sha256}"
        lock = resolve_pack_lock(
            pack="example",
            variant="linux-cpu",
            requirements=[requirement],
            python=Path(sys.executable),
            constraints=constraints,
        )
        assert lock.packages == (LockedDistribution("fixture-extra", "1.2", (remote,)),)
        artifact = fetch_wheel(lock.packages[0].wheels[0], tmp_path / "store")
        assert artifact.read_bytes() == (tmp_path / wheel.filename).read_bytes()
        with pytest.raises(ProvisionError, match="offline resolution requires a local wheel"):
            resolve_pack_lock(
                pack="example",
                variant="linux-cpu",
                requirements=[requirement],
                python=Path(sys.executable),
                constraints=constraints,
                offline=True,
            )


@pytest.mark.parametrize("host", ["", "localhost", "example.invalid"])
def test_local_wheel_measurement_reads_only_this_host(tmp_path: Path, host: str) -> None:
    root = tmp_path / "local wheels"
    root.mkdir()
    wheel = _wheel(root, "fixture-extra", "1.2", "fixture_extra", "VALUE = 31\n")
    url = wheel.url.replace("file://", f"file://{host}", 1)
    assert "%20" in url
    if host == "example.invalid":
        with pytest.raises(urllib.error.URLError):
            measure_wheel(url)
        return
    assert measure_wheel(url) == (wheel.size, wheel.sha256)
    with pytest.raises(ProvisionError, match="exceeds locked size"):
        measure_wheel(url, max_size=wheel.size - 1)


def test_publisher_resolution_rejects_source_only_packages(tmp_path: Path) -> None:
    archive = tmp_path / "source_only_fixture-1.0.zip"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr(
            "source_only_fixture-1.0/pyproject.toml",
            '[build-system]\nrequires=["hatchling"]\nbuild-backend="hatchling.build"\n'
            '[project]\nname="source-only-fixture"\nversion="1.0"\n',
        )
        source.writestr(
            "source_only_fixture-1.0/PKG-INFO",
            "Metadata-Version: 2.1\nName: source-only-fixture\nVersion: 1.0\n",
        )
        source.writestr("source_only_fixture-1.0/source_only_fixture.py", "VALUE = 1\n")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("")
    with pytest.raises(
        ProvisionError, match="pack example: source-only-fixture==1.0: source-only closure"
    ):
        resolve_pack_lock(
            pack="example",
            variant="linux-cpu",
            requirements=[f"source-only-fixture @ {archive.as_uri()}"],
            python=Path(sys.executable),
            constraints=constraints,
            find_links=[tmp_path],
        )

    empty = PackLock("example", "linux-cpu", ">=3.12", (), (), ())
    published = tmp_path / "pack-lock.json"
    empty.write(published)
    assert PackLock.read(published) == empty
    shared = replace(empty, packages=(LockedDistribution("source-only-fixture", "1.0", ()),))
    shared.write(published)
    assert PackLock.read(published) == shared
    facts = GenerationPackages({"source-only-fixture": "1.0"}, "3.12.0", frozenset(), {})
    plan = plan_pack(shared, facts, variant="linux-cpu", own_environment_size=9)
    assert plan.conflicts == ()
    assert plan.wheels == ()


def test_multipart_environments_rebuild_atomically_and_replay_independent_locks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 23\n")
    second = _wheel(tmp_path, "fixture-extra", "2.0", "fixture_extra", "value = 47\n")
    main_lock = PackLock(
        "example",
        "linux-cpu",
        ">=3.12",
        ("fixture-extra==1.2",),
        (),
        (LockedDistribution("fixture-extra", "1.2", (first,)),),
    )
    part_lock = replace(
        main_lock,
        part="face",
        requirements=("fixture-extra==2.0",),
        packages=(LockedDistribution("fixture-extra", "2.0", (second,)),),
    )
    old = tmp_path / "generations/1"
    for lock in (main_lock, part_lock):
        directory = old / "packs" / lock.execution_id
        directory.mkdir(parents=True)
        lock.write(directory / "pack-lock.json")
    original = {path: path.read_bytes() for path in old.rglob("pack-lock.json")}
    (tmp_path / "current").write_text("1\n")
    target = tmp_path / "generations/2"
    python = _generation(target / "python", [])
    constraints = target / "constraints.txt"
    constraints.write_text("")
    context = GenerationContext(
        target,
        python,
        constraints,
        "linux-cpu",
        PROTOCOL_VERSION,
        tmp_path / "wheels",
        tmp_path / "cache",
        9000,
    )
    bad = tmp_path / "bad-part.json"
    replace(
        part_lock,
        packages=(LockedDistribution("fixture-extra", "2.0", (replace(second, sha256="b" * 64),)),),
    ).write(bad)
    plans = preflight_generation(context, source_generation=old, locks=[bad])
    assert [plan.lock.part for plan in plans] == [None, "face"]
    with pytest.raises(ProvisionError, match="example~face.*hash or size mismatch"):
        rebuild_generation(context, plans)
    assert not any((target / "packs").iterdir())
    plans = preflight_generation(context, source_generation=old)
    rebuild_generation(context, plans)
    assert doctor_generation(context) == ()
    for lock, value in ((main_lock, "23"), (part_lock, "47")):
        directory = target / "packs" / lock.execution_id
        assert PackLock.read(directory / "pack-lock.json") == lock
        actual = subprocess.check_output(
            [
                str(venv_python(directory)),
                "-I",
                "-c",
                "import fixture_extra; print(fixture_extra.value)",
            ],
            text=True,
        )
        assert actual.strip() == value
    assert {path: path.read_bytes() for path in original} == original
    assert (tmp_path / "current").read_text() == "1\n"
    override = tmp_path / "replacement-part.json"
    replace(main_lock, part="face").write(override)
    replay = preflight_generation(context, source_generation=target, locks=[override])
    assert [plan.lock for plan in replay] == [main_lock, replace(main_lock, part="face")]
    main_replacement = tmp_path / "replacement-main.json"
    main_lock.write(main_replacement)
    replay = preflight_generation(context, source_generation=target, locks=[main_replacement])
    assert [plan.lock for plan in replay] == [main_lock]
    replay = preflight_generation(
        context, source_generation=target, locks=[main_replacement, override]
    )
    assert [plan.lock for plan in replay] == [main_lock, replace(main_lock, part="face")]
    args = [
        "--generation",
        str(target),
        "--generation-python",
        str(python),
        "--constraints",
        str(constraints),
        "--variant",
        "linux-cpu",
        "--worker-protocol",
        str(PROTOCOL_VERSION),
        "--wheel-store",
        str(context.wheel_store),
        "--uv-cache",
        str(context.uv_cache),
        "--own-environment-size",
        "9000",
    ]
    assert main(["references", *args]) == 0
    assert json.loads(capsys.readouterr().out)["wheelHashes"] == sorted(
        [first.sha256, second.sha256]
    )
    assert main(["terminal", *args, "--pack", "example", "--part", "face"]) == 0
    assert json.loads(capsys.readouterr().out)["changes"] == [
        str(venv_python(target / "packs/example~face"))
    ]
    metadata = (
        next((target / "packs/example~face").rglob("fixture_extra-2.0.dist-info")) / "METADATA"
    )
    metadata.write_text("Name: fixture-extra\nVersion: 9.0\n")
    assert doctor_generation(context) == (
        "example~face: fixture-extra: expected 2.0, found 9.0; rebuild from pack-lock.json",
    )


def test_generation_adapter_preflights_rebuilds_and_reports_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 23\n")
    lock = PackLock(
        "example",
        "linux-cpu",
        ">=3.12",
        ("fixture-extra==1.2",),
        (),
        (LockedDistribution("fixture-extra", "1.2", (extra,)),),
    )
    old = tmp_path / "generations/1"
    (old / "packs/example").mkdir(parents=True)
    lock.write(old / "packs/example/pack-lock.json")
    current = tmp_path / "current"
    current.write_text("1\n")
    target = tmp_path / "generations/2"
    python = _generation(target / "python", [])
    constraints = target / "constraints.txt"
    constraints.write_text("packaging==26.2\n")
    context = GenerationContext(
        target,
        python,
        constraints,
        "linux-cpu",
        PROTOCOL_VERSION,
        tmp_path / "wheels",
        tmp_path / "cache",
        9000,
    )
    with pytest.raises(ProvisionError, match="source snapshot is required"):
        preflight_generation(context)
    plans = preflight_generation(context, source_generation=old)
    assert plans[0].wheels == (extra,)
    assert not (target / "packs").exists()
    assert not context.wheel_store.exists()
    sealed = target / "build.json"
    sealed.write_text("{}")
    with pytest.raises(ProvisionError, match="fresh, inactive target"):
        rebuild_generation(context, plans)
    sealed.unlink()
    current.write_text("2\n")
    with pytest.raises(ProvisionError, match="fresh, inactive target"):
        rebuild_generation(context, plans)
    current.write_text("1\n")
    unrelated = target / "packs/unrelated"
    unrelated.mkdir(parents=True)
    with pytest.raises(ProvisionError, match="already has pack venvs"):
        rebuild_generation(context, plans)
    unrelated.rmdir()
    assert not context.wheel_store.exists()
    context = replace(context, offline=True)

    def refuse_network(*args, **kwargs):
        pytest.fail("offline pack rebuilding attempted a download")

    with monkeypatch.context() as patch:
        patch.setattr(urllib.request, "urlopen", refuse_network)
        with pytest.raises(ProvisionError, match="offline pack wheel missing or corrupt"):
            rebuild_generation(context, plans)
        assert not context.wheel_store.exists()
        context.wheel_store.mkdir()
        cached = context.wheel_store / extra.filename
        cached.write_bytes(b"corrupt cached pack wheel")
        with pytest.raises(ProvisionError, match="offline pack wheel missing or corrupt"):
            rebuild_generation(context, plans)
        assert cached.read_bytes() == b"corrupt cached pack wheel"
        cached.write_bytes((tmp_path / extra.filename).read_bytes())
        assert rebuild_generation(context, plans) == (
            "rebuilt pack example from its dependency lock",
        )
    assert doctor_generation(context) == ()
    assert current.read_text() == "1\n"
    assert (old / "packs/example/pack-lock.json").is_file()
    args = [
        "--generation",
        str(target),
        "--generation-python",
        str(python),
        "--constraints",
        str(constraints),
        "--variant",
        "linux-cpu",
        "--worker-protocol",
        str(PROTOCOL_VERSION),
        "--wheel-store",
        str(context.wheel_store),
        "--uv-cache",
        str(context.uv_cache),
        "--own-environment-size",
        "9000",
    ]
    assert main(["doctor", *args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["changes"] == []
    assert result["packs"] == [
        {"pack": "example", "conflicts": [], "downloadBytes": 0, "ownEnvironmentBytes": 9000}
    ]
    assert main(["references", *args]) == 0
    assert json.loads(capsys.readouterr().out)["wheelHashes"] == [extra.sha256]
    assert main(["references", *args, "--in-process-pack", "missing"]) == 1
    assert "no recorded dependency lock" in json.loads(capsys.readouterr().out)["changes"][0]
    (target / "packs/unreadable").write_text("not a pack directory")
    assert main(["references", *args]) == 1
    assert "readable pack directories" in json.loads(capsys.readouterr().out)["changes"][0]
    (target / "packs/unreadable").unlink()
    pack_python = venv_python(target / "packs/example")
    unavailable = pack_python.with_name("unavailable")
    pack_python.rename(unavailable)
    assert main(["doctor", *args]) == 1
    assert json.loads(capsys.readouterr().out)["changes"] == [
        "example: interpreter unavailable; rebuild from pack-lock.json"
    ]
    unavailable.rename(pack_python)
    assert main(["terminal", *args, "--pack", "example"]) == 0
    terminal = json.loads(capsys.readouterr().out)["changes"][0]
    assert Path(terminal) == venv_python(target / "packs/example")
    assert main(["terminal", *args]) == 0
    scratch = Path(json.loads(capsys.readouterr().out)["changes"][0])
    assert scratch == venv_python(tmp_path / "scratch/2")
    assert scratch != python
    metadata = next((target / "packs/example").rglob("fixture_extra-1.2.dist-info")) / "METADATA"
    metadata.write_text("Name: fixture-extra\nVersion: 9.0\n")
    assert main(["doctor", *args]) == 1
    drift = json.loads(capsys.readouterr().out)["changes"]
    assert any("fixture-extra" in message and "found 9.0" in message for message in drift)
    metadata.write_text("Name: fixture-extra\nVersion: 1.2\n")
    moved = tmp_path / "relocated-generation"
    shutil.move(target, moved)
    config = moved / "packs/example/pyvenv.cfg"
    config.write_text(config.read_text().replace(str(target), str(moved)))
    result = subprocess.run(
        [
            str(venv_python(moved / "packs/example")),
            "-c",
            "import fixture_extra; print(fixture_extra.value)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "23"


def test_generation_preflight_never_silently_omits_packs(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "packs/broken").mkdir(parents=True)
    target = tmp_path / "target"
    python = _generation(target / "python", [])
    constraints = target / "constraints.txt"
    constraints.write_text("")
    context = GenerationContext(
        target,
        python,
        constraints,
        "linux-cpu",
        PROTOCOL_VERSION,
        tmp_path / "wheels",
        tmp_path / "cache",
        1000,
    )
    with pytest.raises(ProvisionError, match="broken.*lock missing"):
        preflight_generation(context, source_generation=source)
    wrong_variant = PackLock("broken", "win-cpu", ">=3.12", (), (), ())
    wrong_variant.write(source / "packs/broken/pack-lock.json")
    plans = preflight_generation(context, source_generation=source)
    assert plans[0].conflicts == ("variant win-cpu does not match linux-cpu",)
    with pytest.raises(ProvisionError, match="variant win-cpu"):
        rebuild_generation(context, plans)
    assert not (target / "packs").exists()
    replacement = tmp_path / "replacement.json"
    replace(wrong_variant, variant="linux-cpu").write(replacement)
    assert not preflight_generation(context, source_generation=source, locks=[replacement])[
        0
    ].conflicts


def test_collection_lists_unreadable_locks_and_valid_sibling_wheel_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source"
    for name in ("absent", "corrupt", "healthy"):
        (source / "packs" / name).mkdir(parents=True)
    (source / "packs/corrupt/pack-lock.json").write_text("not a lock")
    extra = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 73\n")
    (tmp_path / extra.filename).write_bytes(b"corrupt wheel")
    PackLock(
        "healthy",
        "linux-cpu",
        ">=3.12",
        ("fixture-extra==1.2",),
        (),
        (LockedDistribution("fixture-extra", "1.2", (extra,)),),
    ).write(source / "packs/healthy/pack-lock.json")
    target = tmp_path / "target"
    python = _generation(target / "python", [])
    constraints = target / "constraints.txt"
    constraints.write_text("")
    before = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    arguments = [
        "--generation",
        str(target),
        "--generation-python",
        str(python),
        "--constraints",
        str(constraints),
        "--variant",
        "linux-cpu",
        "--worker-protocol",
        str(PROTOCOL_VERSION),
        "--wheel-store",
        str(tmp_path / "wheels"),
        "--uv-cache",
        str(tmp_path / "cache"),
        "--own-environment-size",
        "1000",
        "--source-generation",
        str(source),
        "--in-process-pack",
        "absent",
    ]
    assert main(["collect", *arguments]) == 1
    diagnostic = capsys.readouterr().err
    assert "pack absent: recorded dependency lock missing" in diagnostic
    assert "pack corrupt:" in diagnostic and "corrupt/pack-lock.json" in diagnostic.replace(
        "\\", "/"
    )
    assert "in-process packs have no dependency lock: absent" in diagnostic
    assert f"pack healthy: {extra.filename}: wheel hash or size mismatch" in diagnostic
    observed = GenerationPackages.inspect(python)
    recorded = json.dumps(
        {"tags": [str(tag) for tag in observed.tags], "markers": dict(observed.markers)}
    )
    unavailable = list(arguments)
    unavailable[unavailable.index("--generation-python") + 1] = str(tmp_path / "absent-python")
    assert main(["collect", *unavailable, "--compatibility", recorded]) == 1
    diagnostic = capsys.readouterr().err
    assert "pack absent: recorded dependency lock missing" in diagnostic
    assert f"pack healthy: {extra.filename}: wheel hash or size mismatch" in diagnostic
    assert "cannot inspect snapshot interpreter" not in diagnostic
    assert {path: path.read_bytes() for path in source.rglob("*") if path.is_file()} == before
    assert not (target / "packs").exists()
    assert main(["preflight", *arguments]) == 1
    assert "pack absent: recorded dependency lock missing" in capsys.readouterr().err


@pytest.mark.parametrize("multipart", [False, True])
def test_in_process_packs_stage_in_fresh_generation_and_terminals_use_scratch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], multipart: bool
) -> None:
    extra = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 73\n")
    api = _wheel(tmp_path, "dinkster-api", "0.0.3.dev240", "dinkster_api", "value = 240\n")
    target = tmp_path / "generations/2"
    python = _generation(target / "python", [api])
    constraints = target / "constraints.txt"
    constraints.write_text("")
    lock = PackLock(
        "in-process",
        "linux-cpu",
        ">=3.12",
        ("fixture-extra==1.2", "dinkster-api<0.1,>=0.0.3.dev0"),
        (),
        (LockedDistribution("fixture-extra", "1.2", (extra,)),),
        engine=">=0.0.3.dev0,<0.1",
    )
    paths = []
    for name in ("in-process", "shared", "isolated"):
        path = tmp_path / f"{name}.json"
        selected = (
            replace(lock, part="face")
            if multipart and name == "isolated"
            else replace(lock, pack=name)
        )
        selected.write(path)
        paths.append(path)
    isolated_id = "in-process~face" if multipart else "isolated"
    context = GenerationContext(
        target,
        python,
        constraints,
        "linux-cpu",
        PROTOCOL_VERSION,
        tmp_path / "wheels",
        tmp_path / "cache",
        1000,
        in_process_packs=("in-process", "shared"),
    )
    plans = preflight_generation(context, locks=paths)
    assert [plan.lock.execution_id for plan in plans] == ["in-process", "shared", isolated_id]
    assert [plan.wheels for plan in plans] == [(extra,), (), ()]
    assert not context.wheel_store.exists()
    assert not (target / "packs").exists()
    seal = target / "build.json"
    seal.write_text("{}")
    with pytest.raises(ProvisionError, match="fresh, inactive target"):
        rebuild_generation(context, plans)
    assert not context.wheel_store.exists()
    seal.unlink()
    rebuild_generation(context, plans)
    for name in context.in_process_packs:
        assert {path.name for path in (target / "packs" / name).iterdir()} == {
            "pack-lock.json",
            "installed-wheels.json",
        }
    first_receipt = json.loads((target / "packs/in-process/installed-wheels.json").read_text())
    shared_receipt = json.loads((target / "packs/shared/installed-wheels.json").read_text())
    isolated_receipt = json.loads(
        (target / "packs" / isolated_id / "installed-wheels.json").read_text()
    )
    assert [wheel["sha256"] for wheel in first_receipt["wheels"]] == [extra.sha256]
    assert first_receipt["inherited"] == ["dinkster-api"]
    assert shared_receipt["wheels"] == isolated_receipt["wheels"] == []
    assert (
        shared_receipt["inherited"]
        == isolated_receipt["inherited"]
        == [
            "dinkster-api",
            "fixture-extra",
        ]
    )
    isolated = venv_python(target / "packs" / isolated_id)
    result = subprocess.check_output(
        [
            str(isolated),
            "-c",
            "import fixture_extra, dinkster_api; print(fixture_extra.value, dinkster_api.value)",
        ],
        text=True,
    )
    assert result.strip() == "73 240"
    assert doctor_generation(context) == ()
    args = [
        "--generation",
        str(target),
        "--generation-python",
        str(python),
        "--constraints",
        str(constraints),
        "--variant",
        "linux-cpu",
        "--worker-protocol",
        str(PROTOCOL_VERSION),
        "--wheel-store",
        str(context.wheel_store),
        "--uv-cache",
        str(context.uv_cache),
        "--own-environment-size",
        "1000",
        "--in-process-pack",
        "in-process",
        "--in-process-pack",
        "shared",
    ]
    assert main(["terminal", *args, "--pack", "in-process"]) == 0
    scratch = Path(json.loads(capsys.readouterr().out)["changes"][0])
    assert scratch == venv_python(tmp_path / "scratch/2")
    assert scratch != python
    metadata = next((target / "python").rglob("fixture_extra-1.2.dist-info")) / "METADATA"
    metadata.write_text("Name: fixture-extra\nVersion: 9.0\n")
    assert main(["doctor", *args]) == 1
    drift = json.loads(capsys.readouterr().out)["changes"]
    assert any("in-process: fixture-extra: expected 1.2, found 9.0" in item for item in drift)


def test_collection_replaces_in_process_versions_before_layering_siblings(tmp_path: Path) -> None:
    old = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 13\n")
    updated = _wheel(tmp_path, "fixture-extra", "2.0", "fixture_extra", "value = 79\n")
    target = tmp_path / "generations/2"
    python = _generation(target / "python", [old])
    constraints = target / "constraints.txt"
    constraints.write_text("")
    paths = []
    for name in ("a-isolated", "z-parent"):
        path = tmp_path / f"{name}.json"
        PackLock(
            name,
            "linux-cpu",
            ">=3.12",
            ("fixture-extra==2.0",),
            (),
            (LockedDistribution("fixture-extra", "2.0", (updated,)),),
        ).write(path)
        paths.append(path)
    context = GenerationContext(
        target,
        python,
        constraints,
        "linux-cpu",
        PROTOCOL_VERSION,
        tmp_path / "wheels",
        tmp_path / "cache",
        1000,
        in_process_packs=("z-parent",),
    )
    before = {path: path.read_bytes() for path in target.rglob("*") if path.is_file()}
    plans = preflight_generation(context, locks=paths, engine_only=True)
    assert [plan.lock.pack for plan in plans] == ["z-parent", "a-isolated"]
    assert [plan.wheels for plan in plans] == [(updated,), ()]
    assert all(not plan.conflicts for plan in plans)
    assert {path: path.read_bytes() for path in target.rglob("*") if path.is_file()} == before
    assert not context.wheel_store.exists()
    assert not (target / "packs").exists()


def test_in_process_dependencies_conflict_before_downloads(tmp_path: Path) -> None:
    target = tmp_path / "generations/2"
    python = _generation(target / "python", [])
    constraints = target / "constraints.txt"
    constraints.write_text("")
    first = _wheel(tmp_path, "fixture-extra", "1.2", "fixture_extra", "value = 1\n")
    second = _wheel(tmp_path, "fixture-extra", "2.0", "fixture_extra", "value = 2\n")
    paths = []
    for name, version, wheel in (("shared", "1.2", first), ("isolated", "2.0", second)):
        path = tmp_path / f"{name}.json"
        PackLock(
            name,
            "linux-cpu",
            ">=3.12",
            (f"fixture-extra=={version}",),
            (),
            (LockedDistribution("fixture-extra", version, (wheel,)),),
        ).write(path)
        paths.append(path)
    context = GenerationContext(
        target,
        python,
        constraints,
        "linux-cpu",
        PROTOCOL_VERSION,
        tmp_path / "wheels",
        tmp_path / "cache",
        1000,
        in_process_packs=("shared",),
    )
    plans = preflight_generation(context, locks=paths)
    assert plans[1].lock.pack == "isolated"
    assert plans[1].conflicts == (
        "fixture-extra==2.0: fixture-extra==1.2 does not satisfy the requirement",
    )
    with pytest.raises(ProvisionError, match="fixture-extra==2.0.*fixture-extra==1.2"):
        rebuild_generation(context, plans)
    assert not context.wheel_store.exists()
    assert not (target / "packs").exists()


@pytest.mark.parametrize("windows_error", [False, True], ids=["native", "windows-launch-error"])
def test_doctor_rejects_unavailable_generation_even_without_packs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    windows_error: bool,
) -> None:
    if windows_error:

        def missing_interpreter(
            *args: object, **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError("[WinError 2] The system cannot find the file specified")

        monkeypatch.setattr(subprocess, "run", missing_interpreter)
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("")
    assert (
        main(
            [
                "doctor",
                "--generation",
                str(tmp_path),
                "--generation-python",
                str(tmp_path / "missing-python"),
                "--constraints",
                str(constraints),
                "--variant",
                "linux-cpu",
                "--worker-protocol",
                str(PROTOCOL_VERSION),
                "--wheel-store",
                str(tmp_path / "wheels"),
                "--uv-cache",
                str(tmp_path / "cache"),
                "--own-environment-size",
                "1000",
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert result["packs"] == []
    assert "missing-python" in result["changes"][0]


@pytest.mark.parametrize("problem", ["engine", "dependency"])
def test_development_pack_build_refuses_incompatible_or_unresolvable_inputs(
    tmp_path: Path, problem: str
) -> None:
    from dinkster_workers.development_sources import build_inputs

    generation, source, index = (tmp_path / name for name in ("generation", "pack", "index"))
    for directory in (generation, source, index):
        directory.mkdir()
    (generation / "engine-manifest.json").write_text('{"wheels": []}')
    (generation / "constraints.txt").write_text("")
    (source / "example").mkdir()
    (source / "example/__init__.py").write_text("NODES = []\n")
    engine = ">=9999" if problem == "engine" else ">=0.0.2"
    requirements = [] if problem == "engine" else ["unavailable-development-helper==9999"]
    (source / "dinkster-pack.toml").write_text(
        '[pack]\nname = "example"\nversion = "1.0"\npublisher = "demo"\n'
        f'engine = "{engine}"\nrequires = {json.dumps(requirements)}\n'
        '[pack.entry]\nnodes = "example:NODES"\n'
    )
    store = tmp_path / "store"
    (store / "wheels").mkdir(parents=True)
    error = (
        "declared engine requirement is incompatible"
        if problem == "engine"
        else "dependency conflict"
    )
    with pytest.raises(ProvisionError, match=error):
        build_inputs(
            {
                "generation": str(generation),
                "store": str(store),
                "artifacts": str(tmp_path / "artifacts"),
                "libraries": [],
                "packs": [str(source)],
                "packPaths": [str(source)],
                "variant": "linux-cpu",
                "accelerator": "cpu",
                "index": index.as_uri(),
            }
        )
    assert not (tmp_path / "artifacts/development-packs.lock").exists()
    assert not (generation / "packs").exists()
