"""Pinned frontend artifacts fail closed before release packaging."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.response import addinfourl

import pytest

from scripts.build_release import versioned_sources
from scripts.download_frontend import REPOSITORY, download, verify_and_extract


def artifact(*, entry: str = "assets/app.js", **overrides: object) -> tuple[bytes, dict]:
    manifest = {
        "format": "dinkster.frontend/1",
        "repository": REPOSITORY,
        "commit": "a" * 40,
        "version": "0.1.0",
        "engineApi": {"min": 1, "max": 1},
    }
    manifest.update(overrides)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("dinkster_frontend/manifest.json", json.dumps(manifest))
        for name, data in [("index.html", b'<div id="app"></div>'), (entry, b"app();")]:
            info = zipfile.ZipInfo("dinkster_frontend/static/" + name)
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data)
    data = archive.getvalue()
    pin = {
        "repository": REPOSITORY,
        "version": "0.1.0",
        "engineApi": {"min": 1, "max": 1},
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    return data, pin


def test_staging_identifies_downloader_and_refuses_redirects(tmp_path: Path) -> None:
    version = "0.1.0.dev7"
    payload, pin = artifact(version=version)
    url = (
        f"https://releases.dinkster.org/dev/v1/objects/{pin['sha256']}/"
        f"dinkster_frontend-{version}-py3-none-any.whl"
    )
    pin.update(version=version, url=url)
    output = tmp_path / "editor.whl"
    headers = Message()
    headers["Location"] = "https://example.org/other.whl"

    class Response(addinfourl):
        msg: str

    with patch("urllib.request.HTTPSHandler.https_open") as send:
        send.return_value = Response(io.BytesIO(), headers, url, 302)
        send.return_value.msg = "Found"
        with pytest.raises(HTTPError, match="302"):
            download(pin, output, staged=True)
        send.assert_called_once()
        assert send.call_args.args[0].get_header("User-agent") == "dinkster-frontend"
        assert not output.exists()
        send.return_value = Response(io.BytesIO(payload), Message(), url, 200)
        send.return_value.msg = "OK"
        download(pin, output, staged=True)
        assert output.read_bytes() == payload


@pytest.mark.parametrize("version", ["0.0.2", "0.0.2.dev123+g" + "a" * 40])
def test_wheel_preserves_the_published_bundle_and_manifest(tmp_path: Path, version: str) -> None:
    payload, pin = artifact(workflowVersion="0.1.0")
    published = tmp_path / "frontend.zip"
    published.write_bytes(payload)
    uv = shutil.which("uv")
    assert uv is not None, "release packaging requires uv"
    with versioned_sources(Path(__file__).resolve().parents[1], version) as staged:
        verify_and_extract(payload, pin, staged / "src/dinkster/frontend_bundle/static")
        subprocess.run(
            [uv, "build", "--package", "dinkster", "--wheel", "--out-dir", str(tmp_path)],
            cwd=staged,
            check=True,
        )
    [wheel] = tmp_path.glob("*.whl")
    with zipfile.ZipFile(wheel) as installed, zipfile.ZipFile(io.BytesIO(payload)) as released:
        metadata = installed.read(f"dinkster-{version}.dist-info/METADATA").decode()
        assert "Requires-Dist: dinkster-workflow==0.1.0" in metadata.splitlines()
        assert {
            name.removeprefix("dinkster/frontend_bundle/static/"): installed.read(name)
            for name in installed.namelist()
            if name.startswith("dinkster/frontend_bundle/static/")
        } == {
            name.removeprefix("dinkster_frontend/static/"): released.read(name)
            for name in released.namelist()
            if name.startswith("dinkster_frontend/static/")
        }
        assert json.loads(installed.read("dinkster/frontend_bundle/manifest.json")) == json.loads(
            released.read("dinkster_frontend/manifest.json")
        )
    assert wheel.name == f"dinkster-{version}-py3-none-any.whl"
