"""Disposable, portable pack declarations; never process or hardware authority."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from dinkster_protocol.lookups import lookup_marks_to_wire
from dinkster_protocol.pack_surfaces import pack_surfaces_to_wire
from dinkster_schema import TypeExpr, schema_to_wire
from dinkster_store.primitives import read_bytes, read_text, replace_file

from .manifest import PackManifest
from .session import PackDeclarations

_SKIP = {"__pycache__", ".git", ".hg", ".venv", "node_modules", ".tox"}


@dataclass(frozen=True)
class CatalogTypes:
    type_ids: frozenset[str]
    asset_decoders: frozenset[str]
    batch_merges: frozenset[str]
    equivalences: Mapping[str, str]

    @classmethod
    def from_wire(cls, value: Any) -> CatalogTypes:
        if not isinstance(value, dict):
            raise ValueError("catalog types must be an object")
        data = cast(dict[str, Any], value)
        groups: list[frozenset[str]] = []
        for key in ("typeIds", "assetDecoders", "batchMerges"):
            raw = data[key]
            if not isinstance(raw, list):
                raise ValueError(f"catalog {key} must be a list")
            items = cast(list[Any], raw)
            if any(
                not isinstance(item, str)
                or TypeExpr.runtime_type_atom(item) is None
                or (key != "assetDecoders" and TypeExpr.runtime_type_atom(item) != item)
                or (key == "assetDecoders" and "asset<" in item)
                for item in items
            ):
                raise ValueError(f"catalog {key} must contain type IDs")
            groups.append(frozenset(items))
        raw_pairs = data["equivalences"]
        if not isinstance(raw_pairs, dict):
            raise ValueError("catalog equivalences must be an object")
        pairs = cast(dict[Any, Any], raw_pairs)
        if any(
            not isinstance(left, str)
            or not isinstance(right, str)
            or TypeExpr.runtime_type_atom(left) != left
            or TypeExpr.runtime_type_atom(right) != right
            or left == right
            or pairs.get(right) != left
            for left, right in pairs.items()
        ):
            raise ValueError("catalog equivalences must contain symmetric atom pairs")
        return cls(groups[0], groups[1], groups[2], MappingProxyType(dict(pairs)))

    @property
    def atoms(self) -> frozenset[str]:
        return frozenset(
            atom
            for tid in self.type_ids
            | self.asset_decoders
            | self.batch_merges
            | self.equivalences.keys()
            if (atom := TypeExpr.runtime_type_atom(tid)) is not None
        )


class PackCatalog(PackDeclarations):
    def __init__(self, declarations: Mapping[str, Any], source: str) -> None:
        super().__init__(declarations)
        self.types = CatalogTypes.from_wire(declarations["types"])
        self.source = source


def catalog_path(manifest_path: Path, *, part: str | None = None) -> Path:
    # Artifacts exclude __pycache__; a catalog must not change its own source identity.
    if part is not None and (re.fullmatch(r"[a-z0-9][a-z0-9-]*", part) is None or part == "main"):
        raise ValueError("invalid pack execution part")
    directory = manifest_path.parent / "__pycache__" / "dinkster-schema-catalog"
    if part is not None:
        directory = directory / "parts" / part
    return directory / f"{manifest_path.name}.json"


_SOURCE_DIGEST_CACHE: OrderedDict[tuple[str, str | None], tuple[tuple[object, ...], str]] = (
    OrderedDict()
)
_CATALOG_CACHE: OrderedDict[
    tuple[str, str | None], tuple[tuple[int, int, int], str, PackCatalog]
] = OrderedDict()
_CATALOG_CACHE_LOCK = threading.Lock()
_CATALOG_CACHE_LIMIT = 256


def _tree_stat_signature(root: Path) -> tuple[tuple[str, int, int, int], ...]:
    entries: list[tuple[str, int, int, int]] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name not in _SKIP)
        for name in sorted(files):
            path = Path(current) / name
            relative = path.relative_to(root).as_posix()
            st = path.stat()
            entries.append((relative, st.st_size, st.st_mtime_ns, st.st_ino))
    return tuple(entries)


def source_digest(manifest: PackManifest) -> str:
    key = (str(manifest.path.resolve()), manifest.part)
    signature = _tree_stat_signature(manifest.root)
    with _CATALOG_CACHE_LOCK:
        cached = _SOURCE_DIGEST_CACHE.get(key)
        if cached is not None and cached[0] == signature:
            _SOURCE_DIGEST_CACHE.move_to_end(key)
            return cached[1]
    digest = hashlib.sha256(manifest.path.name.encode("utf-8") + b"\0")
    if manifest.part is not None:
        digest.update(b"part\0" + manifest.part.encode("ascii") + b"\0")
    for relative_str, _size, _mtime, _ino in signature:
        path = manifest.root / relative_str
        relative = relative_str.encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        data = read_bytes(path)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    computed = digest.hexdigest()
    after_signature = _tree_stat_signature(manifest.root)
    if after_signature == signature:
        with _CATALOG_CACHE_LOCK:
            _SOURCE_DIGEST_CACHE[key] = (signature, computed)
            _SOURCE_DIGEST_CACHE.move_to_end(key)
            while len(_SOURCE_DIGEST_CACHE) > _CATALOG_CACHE_LIMIT:
                _SOURCE_DIGEST_CACHE.popitem(last=False)
    return computed


def worker_declarations(worker: Any) -> dict[str, Any]:
    arms = cast("Mapping[str, tuple[str, ...]]", worker.body_arms or {})
    return {
        "schemas": {name: schema_to_wire(schema) for name, schema in worker.schemas.items()},
        "registeredTypes": sorted(getattr(worker, "registered_types", ())),
        "residentTypes": sorted(getattr(worker, "resident_types", ())),
        "comboChoices": {name: list(values) for name, values in worker.combo_choices.items()},
        "lazyChoiceIds": sorted(worker.lazy_choice_ids),
        "compatSkips": {name: value.to_wire() for name, value in worker.compat_skips.items()},
        "bodyArms": {name: sorted(values) for name, values in arms.items()},
        **(
            {"lookups": lookup_marks_to_wire(worker.lookup_marks)}
            if getattr(worker, "lookup_marks", None)
            else {}
        ),
        "extensionContributions": [
            {
                "scope": scope.value,
                "surfaceId": item.surface_id,
                "mode": item.mode.value,
                **pack_surfaces_to_wire(item.routes, item.events),
            }
            for scope, item in worker.extension_contributions
        ],
        "renditions": [
            {
                "typeId": item.type_id,
                "kind": item.kind,
                "mime": item.mime if isinstance(item.mime, str) else "application/octet-stream",
                "default": item.default,
                **({"version": item.version} if item.version is not None else {}),
                **({"parameters": list(item.parameters)} if item.parameters else {}),
                **({"defaults": dict(item.defaults)} if item.defaults is not None else {}),
                **({"limits": dict(item.limits)} if item.limits is not None else {}),
            }
            for item in getattr(worker, "renditions", ())
        ],
    }


def worker_declarations_match_catalog(worker: Any, catalog: PackCatalog) -> bool:
    """Compare declarations while allowing codecs and renderers supplied by the host."""
    actual = worker_declarations(worker)
    expected = worker_declarations(catalog)
    registry = getattr(worker, "registry", None)
    if registry is not None:
        # Idempotent pack registration leaves existing host codecs untouched.
        actual["registeredTypes"] = sorted(
            set(actual["registeredTypes"])
            | {type_id for type_id in expected["registeredTypes"] if type_id in registry}
        )
        declared = set(expected["registeredTypes"]) | set(expected["residentTypes"])
        actual["residentTypes"] = sorted(set(actual["residentTypes"]) & declared)
    actual_renditions = cast("list[dict[str, object]]", actual.pop("renditions"))
    expected_renditions = cast("list[dict[str, object]]", expected.pop("renditions"))
    return actual == expected and all(item in actual_renditions for item in expected_renditions)


def write_catalog(manifest: PackManifest, declarations: Mapping[str, Any], *, source: str) -> None:
    PackCatalog(declarations, source)
    destination = catalog_path(manifest.path, part=manifest.part)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": 3, "source": source, "declarations": declarations}
    fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix="catalog-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True)
        replace_file(Path(temporary), destination, durable=False)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_catalog(manifest: PackManifest) -> PackCatalog | None:
    try:
        target = catalog_path(manifest.path, part=manifest.part)
        st = target.stat()
        file_sig = (st.st_size, st.st_mtime_ns, st.st_ino)
        expected_source = source_digest(manifest)
        key = (str(manifest.path.resolve()), manifest.part)
        with _CATALOG_CACHE_LOCK:
            cached = _CATALOG_CACHE.get(key)
            if cached is not None and cached[0] == file_sig and cached[1] == expected_source:
                _CATALOG_CACHE.move_to_end(key)
                return cached[2]
        data = json.loads(read_text(target, encoding="utf-8"))
        if data["version"] != 3 or data["source"] != expected_source:
            return None
        catalog = PackCatalog(data["declarations"], data["source"])
        with _CATALOG_CACHE_LOCK:
            _CATALOG_CACHE[key] = (file_sig, expected_source, catalog)
            _CATALOG_CACHE.move_to_end(key)
            while len(_CATALOG_CACHE) > _CATALOG_CACHE_LIMIT:
                _CATALOG_CACHE.popitem(last=False)
        return catalog
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None
