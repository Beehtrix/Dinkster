"""Deterministic Python wheels derived from pack manifests."""

from __future__ import annotations

import base64
import csv
import email.parser
import hashlib
import importlib.metadata
import io
import keyword
import tomllib
import unicodedata
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import cast

from dinkster_store.primitives import read_bytes, read_text
from dinkster_values.limits import (
    PACK_WHEEL_ARCHIVE_LIMIT_BYTES,
    PACK_WHEEL_EXPANDED_LIMIT_BYTES,
    PACK_WHEEL_MANIFEST_LIMIT_BYTES,
)
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from .manifest import PackManifest, add_pack_root_to_import_path, load_manifest

MANIFEST_FILENAME = "dinkster-pack.toml"
MAX_ARCHIVE_BYTES = PACK_WHEEL_ARCHIVE_LIMIT_BYTES
MAX_FILE_BYTES = MAX_ARCHIVE_BYTES
MAX_EXPANDED_BYTES = PACK_WHEEL_EXPANDED_LIMIT_BYTES
MAX_ENTRIES = 10_000
MAX_PATH_BYTES = 512
MAX_MANIFEST_BYTES = PACK_WHEEL_MANIFEST_LIMIT_BYTES
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "tests",
    }
)


class PackArchiveError(ValueError):
    """The source cannot be published as a pack wheel."""


def pack_import_name(name: str) -> str:
    return name.replace("-", "_").replace(".", "_")


def installed_pack_manifests(
    directory: Path | None = None,
) -> Iterator[tuple[importlib.metadata.Distribution, Path]]:
    """Find pack manifests from RECORD, never by importing their packages."""
    distributions = (
        importlib.metadata.distributions(path=[str(directory)])
        if directory is not None
        else importlib.metadata.distributions()
    )
    for distribution in distributions:
        for file in distribution.files or ():
            if file.name == MANIFEST_FILENAME and len(file.parts) == 2:
                yield distribution, Path(str(distribution.locate_file(file))).resolve()


def pack_manifest_path(root: Path) -> Path:
    """Locate a local source manifest or the manifest recorded by an installed wheel."""
    local = root / MANIFEST_FILENAME
    if local.is_file():
        return local
    manifests = [path for _, path in installed_pack_manifests(root)]
    if not manifests:
        return local
    if len(manifests) > 1:
        raise PackArchiveError(f"wheel.manifest: expected one pack manifest in {root}")
    return manifests[0]


def validate_pack_wheel(archive: zipfile.ZipFile) -> str:
    """Validate wheel paths, RECORD hashes and manifest identity before extraction."""
    infos = archive.infolist()
    if not 1 <= len(infos) <= MAX_ENTRIES:
        raise PackArchiveError("wheel.invalid: invalid entry count")
    names: set[str] = set()
    folded: set[str] = set()
    expanded = 0
    for info in infos:
        name = info.filename
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or "\0" in name
            or name != path.as_posix()
            or name != unicodedata.normalize("NFC", name)
            or name.casefold() in folded
            or info.is_dir()
            or info.flag_bits & 1
            or (info.external_attr >> 16) & 0o170000 not in (0, 0o100000)
        ):
            raise PackArchiveError(f"wheel.invalid: unsafe or duplicate path {name!r}")
        if path.suffix == ".pth" or path.name == "entry_points.txt":
            raise PackArchiveError(f"wheel.entry-point-forbidden: {name}")
        _enforce_limit(len(name.encode("utf-8")), MAX_PATH_BYTES, "wheel path")
        _enforce_limit(info.file_size, MAX_FILE_BYTES, "wheel file")
        expanded += info.file_size
        names.add(name)
        folded.add(name.casefold())
    _enforce_limit(expanded, MAX_EXPANDED_BYTES, "expanded wheel")
    manifests = [name for name in names if PurePosixPath(name).name == MANIFEST_FILENAME]
    metadata_files = [name for name in names if name.endswith(".dist-info/METADATA")]
    if len(manifests) != 1 or len(metadata_files) != 1:
        raise PackArchiveError("wheel.manifest: expected one manifest and one distribution")
    manifest_path = manifests[0]
    manifest_bytes = archive.read(manifest_path)
    _enforce_limit(len(manifest_bytes), MAX_MANIFEST_BYTES, "pack manifest")
    pack = tomllib.loads(manifest_bytes.decode("utf-8")).get("pack")
    if not isinstance(pack, dict):
        raise PackArchiveError("wheel.manifest: missing pack table")
    metadata = email.parser.BytesParser().parsebytes(archive.read(metadata_files[0]))
    fields = cast("dict[str, object]", pack)
    name, version = fields.get("name"), fields.get("version")
    if not isinstance(name, str) or metadata["Name"] != name or metadata["Version"] != version:
        raise PackArchiveError("wheel.distribution-name: metadata differs from pack manifest")
    package = pack_import_name(name)
    dist_info = metadata_files[0].partition("/")[0]
    if (
        not package.isidentifier()
        or keyword.iskeyword(package)
        or dist_info != f"{canonicalize_name(name).replace('-', '_')}-{version}.dist-info"
        or f"{dist_info}/WHEEL" not in names
    ):
        raise PackArchiveError("wheel.distribution-name: invalid wheel metadata directory")
    wheel_metadata = email.parser.BytesParser().parsebytes(archive.read(f"{dist_info}/WHEEL"))
    if wheel_metadata.get_all("Tag") != ["py3-none-any"]:
        raise PackArchiveError("wheel.platform-tag: only py3-none-any packs are supported")
    if (
        manifest_path != f"{package}/{MANIFEST_FILENAME}"
        or f"{package}/__init__.py" not in names
        or any(PurePosixPath(path).parts[0] not in {package, dist_info} for path in names)
    ):
        raise PackArchiveError("wheel.import-name: wheel must contain exactly the pack package")
    record_path = f"{dist_info}/RECORD"
    if record_path not in names:
        raise PackArchiveError("wheel.record: missing RECORD")
    recorded: set[str] = set()
    for row in csv.reader(io.StringIO(archive.read(record_path).decode("utf-8"))):
        if len(row) != 3 or row[0] in recorded or row[0] not in names:
            raise PackArchiveError("wheel.record: invalid or duplicate RECORD entry")
        path, digest, size = row
        recorded.add(path)
        if path == record_path:
            if digest or size:
                raise PackArchiveError("wheel.record: RECORD must not hash itself")
            continue
        data = archive.read(path)
        actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if digest != "sha256=" + actual or size != str(len(data)):
            raise PackArchiveError(f"wheel.hash-mismatch: RECORD differs for {path}")
    if recorded != names:
        raise PackArchiveError("wheel.record: RECORD does not cover every wheel file")
    _validate_resource_paths(fields, manifest_path, names)
    return manifest_path


def _resource_paths(pack: dict[str, object]) -> Iterator[tuple[PurePosixPath, bool]]:
    declarations: list[tuple[object, bool]] = []
    for table, key, directory in (
        ("presentation", "icon", False),
        ("settings", "schema", False),
        ("frontend", "assets", True),
        ("docs", "dir", True),
    ):
        fields = pack.get(table)
        if isinstance(fields, dict):
            value = cast("dict[str, object]", fields).get(key, "docs" if table == "docs" else None)
            if value is not None:
                declarations.append((value, directory))
    for table in ("blueprints", "templates"):
        entries = pack.get(table)
        if isinstance(entries, list):
            for entry in cast("list[object]", entries):
                if isinstance(entry, dict) and "file" in entry:
                    declarations.append((cast("dict[str, object]", entry)["file"], False))
    for value, directory in declarations:
        if not isinstance(value, str) or not value:
            raise PackArchiveError(f"wheel.resource-path: invalid declared resource {value!r}")
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or any(c in value for c in "\\\0:"):
            raise PackArchiveError(f"wheel.resource-path: unsafe declared resource {value!r}")
        yield path, directory


def _validate_resource_paths(pack: dict[str, object], manifest_path: str, names: set[str]) -> None:
    root = PurePosixPath(manifest_path).parent
    for declared, directory in _resource_paths(pack):
        expected = (root / declared).as_posix()
        if (
            any(name.startswith(expected + "/") for name in names)
            if directory
            else expected in names
        ):
            continue
        alternatives = sorted(name for name in names if PurePosixPath(name).name == declared.name)
        raise PackArchiveError(
            f"wheel.resource-path: manifest declares {declared.as_posix()!r}; "
            f"expected archive path {expected!r}; "
            f"matching archived names: {alternatives[:3]!r}"
        )


def _enforce_limit(actual: int, maximum: int, subject: str) -> None:
    if actual > maximum:
        raise PackArchiveError(f"{subject} is {actual} bytes; limit is {maximum} bytes")


def _top_level_modules(directory: Path) -> set[str]:
    return {
        path.name if path.is_dir() else path.stem
        for path in directory.iterdir()
        if path.name not in _SKIP_DIRS
        and (path.is_dir() and (path / "__init__.py").is_file() or path.suffix == ".py")
    }


def import_root_modules(manifest: PackManifest) -> frozenset[str]:
    """Top-level module names the pack's import root puts on a worker's path.

    A published pack exposes only its one import package, named after the
    pack; a source checkout may also expose loose modules beside it."""
    name = pack_import_name(manifest.name)
    if manifest.root.name == name and (manifest.root / "__init__.py").is_file():
        return frozenset({name})
    roots: list[str] = []
    add_pack_root_to_import_path(manifest, roots)
    return frozenset(module for root in roots for module in _top_level_modules(Path(root)))


def pack_source_directory(manifest: PackManifest) -> Path:
    """Locate the one import package in a checkout or an installed wheel."""
    name = pack_import_name(manifest.name)
    if not name.isidentifier() or keyword.iskeyword(name):
        raise PackArchiveError(f"wheel.import-name: {name!r} is not a Python package name")
    root = manifest.root
    raw = tomllib.loads(read_text(manifest.path, encoding="utf-8"))["pack"]
    for entry in raw.get("entry", {}).values():
        if isinstance(entry, str) and entry.partition(":")[0].partition(".")[0] != name:
            raise PackArchiveError(f"wheel.import-name: entry {entry!r} must belong to {name!r}")
    if root.name == name and (root / "__init__.py").is_file():
        return root
    source = root / "src" if (root / "src").is_dir() else root
    modules = _top_level_modules(source)
    if modules != {name} or not (source / name / "__init__.py").is_file():
        raise PackArchiveError(
            f"wheel.import-name: pack {manifest.name!r} must ship exactly package {name!r}; "
            f"found {sorted(modules)!r}"
        )
    return source / name


def check_pack_project(manifest: PackManifest) -> None:
    """A supplied project may not give the pack a different identity."""
    for distribution, path in installed_pack_manifests(manifest.root.parent):
        if path != manifest.path.resolve():
            continue
        if distribution.metadata["Name"] != manifest.name:
            raise PackArchiveError(
                f"wheel.distribution-name: distribution {distribution.metadata['Name']!r} "
                f"must equal pack {manifest.name!r}"
            )
    path = manifest.root / "pyproject.toml"
    if not path.is_file():
        return
    project = tomllib.loads(read_text(path, encoding="utf-8")).get("project", {})
    if project.get("name") != manifest.name:
        raise PackArchiveError(
            f"wheel.distribution-name: distribution {project.get('name')!r} "
            f"must equal pack {manifest.name!r}"
        )
    if project.get("scripts") or project.get("gui-scripts") or project.get("entry-points"):
        raise PackArchiveError("wheel.entry-point-forbidden: packs cannot install entry points")


def wheel_filename(manifest: PackManifest) -> str:
    if manifest.compatibility is None:
        raise PackArchiveError("wheel.invalid: a published pack must declare version and engine")
    distribution = canonicalize_name(manifest.name).replace("-", "_")
    return f"{distribution}-{manifest.compatibility.version}-py3-none-any.whl"


def _collect_entries(manifest: PackManifest) -> list[tuple[str, bytes]]:
    root = manifest.root
    package = pack_source_directory(manifest)
    prefix = pack_import_name(manifest.name)
    entries: dict[str, bytes] = {}
    folded_paths: set[str] = set()
    raw = tomllib.loads(read_text(manifest.path, encoding="utf-8"))["pack"]
    resources = tuple(_resource_paths(raw))
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in _SKIP_DIRS for part in relative.parts):
            continue
        if path.is_symlink():
            raise PackArchiveError(f"{path}: symlinks are not allowed in pack wheels")
        if not path.is_file():
            continue
        if relative.as_posix() in {"pyproject.toml", "uv.lock"}:
            continue
        if path.suffix == ".pth":
            raise PackArchiveError(f"wheel.pth-forbidden: {relative}")
        if path.suffix in {".so", ".pyd", ".dll", ".dylib"}:
            raise PackArchiveError("wheel.invalid: native code requires a platform-tagged wheel")
        inside = path.relative_to(package) if path.is_relative_to(package) else relative
        locations = {inside.as_posix()}
        # Python imports use the installed package root; manifest resources retain
        # their declared checkout-relative locations without rewriting the manifest.
        if any(
            relative.as_posix() == declared.as_posix()
            or directory
            and relative.is_relative_to(declared)
            for declared, directory in resources
        ):
            locations.add(relative.as_posix())
        payload = read_bytes(path)
        _enforce_limit(len(payload), MAX_FILE_BYTES, f"file {relative.as_posix()!r}")
        if inside.as_posix() == MANIFEST_FILENAME:
            _enforce_limit(len(payload), MAX_MANIFEST_BYTES, "pack manifest")
        for location in sorted(locations):
            name = unicodedata.normalize("NFC", f"{prefix}/{location}")
            if "\\" in name or "\0" in name or ".." in PurePosixPath(name).parts:
                raise PackArchiveError(f"{path}: unsafe wheel path {name!r}")
            _enforce_limit(len(name.encode("utf-8")), MAX_PATH_BYTES, f"archive path {name!r}")
            if name.casefold() in folded_paths:
                raise PackArchiveError(f"{path}: wheel path {name!r} collides after normalization")
            folded_paths.add(name.casefold())
            entries[name] = payload
    _validate_resource_paths(raw, f"{prefix}/{MANIFEST_FILENAME}", set(entries))
    return sorted(entries.items())


def build_pack_archive(pack_root: Path | str, output: Path | str) -> str:
    """Write a wheel (or its canonical filename in a directory), returning SHA-256."""
    root = Path(pack_root)
    path = root / MANIFEST_FILENAME
    if path.is_symlink():
        raise PackArchiveError(f"{path}: symlinks are not allowed in pack wheels")
    if not path.is_file():
        raise PackArchiveError(f"{root}: no {MANIFEST_FILENAME}; not a pack")
    _enforce_limit(path.stat().st_size, MAX_MANIFEST_BYTES, "pack manifest")
    manifest = load_manifest(path)
    check_pack_project(manifest)
    filename = wheel_filename(manifest)
    destination = Path(output)
    if destination.is_dir() or not destination.suffix:
        destination /= filename
    if destination.name != filename:
        raise PackArchiveError(f"wheel.required: output filename must be {filename!r}")
    assert manifest.compatibility is not None
    entries = _collect_entries(manifest)
    dist_info = filename.removesuffix("-py3-none-any.whl") + ".dist-info"
    metadata = [
        "Metadata-Version: 2.3",
        f"Name: {manifest.name}",
        f"Version: {manifest.compatibility.version}",
    ]
    for raw in manifest.requires:
        metadata.append(f"Requires-Dist: {Requirement(raw)}")
    entries.extend(
        [
            (f"{dist_info}/METADATA", ("\n".join(metadata) + "\n\n").encode("utf-8")),
            (
                f"{dist_info}/WHEEL",
                b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            ),
        ]
    )
    record = io.StringIO(newline="")
    writer = csv.writer(record, lineterminator="\n")
    for name, payload in sorted(entries):
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
        writer.writerow((name, f"sha256={digest}", str(len(payload))))
    writer.writerow((f"{dist_info}/RECORD", "", ""))
    entries.append((f"{dist_info}/RECORD", record.getvalue().encode("utf-8")))
    if len(entries) > MAX_ENTRIES:
        raise PackArchiveError(f"archive has {len(entries)} entries; limit is {MAX_ENTRIES}")
    _enforce_limit(sum(len(data) for _, data in entries), MAX_EXPANDED_BYTES, "expanded archive")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, payload in sorted(entries):
            _enforce_limit(len(name.encode("utf-8")), MAX_PATH_BYTES, f"archive path {name!r}")
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload)
    data = buffer.getvalue()
    _enforce_limit(len(data), MAX_ARCHIVE_BYTES, "archive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return f"sha256:{hashlib.sha256(data).hexdigest()}"
