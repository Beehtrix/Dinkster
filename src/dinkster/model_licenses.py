"""Instance-owned model usage rules, separate from advisory provenance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from dinkster_assets import AssetError, AssetNeed, AssetRef, LocalAssetRef
from dinkster_assets.civitai import CivitaiFile
from dinkster_assets.huggingface import HuggingFaceFile
from dinkster_assets.model import AssetLocationResolver, NamedAssetResolver, model_visibility_ids
from dinkster_assets.selections import SELECTION_KINDS, resolve_asset_selection
from dinkster_store.primitives import open_sqlite, read_bytes

Category = Literal["commercial", "non-commercial", "unknown"]
DEFAULT_RULES: dict[str, str] = {
    "commercial": "allow",
    "non-commercial": "allow",
    "unknown": "allow",
}


@dataclass(frozen=True)
class LicenseSource:
    provider: str
    repo: str
    revision: str
    file: str
    reported_license: str

    @classmethod
    def selected(cls, selected: HuggingFaceFile | CivitaiFile) -> LicenseSource:
        return cls(
            "civitai" if isinstance(selected, CivitaiFile) else "huggingface",
            selected.repo,
            selected.revision,
            selected.file,
            selected.license,
        )

    def wire(self) -> dict[str, str]:
        return {
            "provider": self.provider,
            "repo": self.repo,
            "revision": self.revision,
            "file": self.file,
            "reportedLicense": self.reported_license,
        }


class ModelLicenseError(AssetError):
    def __init__(self, decision: dict[str, object]) -> None:
        self.decision = decision
        super().__init__("Model license refused by this instance's rules")


class ModelLicenseRules:
    def __init__(self, resolver: NamedAssetResolver | None = None) -> None:
        self.resolver = resolver
        self.path = (
            Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
            / "model-license-rules.sqlite"
        )
        # Maintainer-reviewed source list, bundled without a mutable runtime fetch:
        # https://github.com/Kosinkadink/dinkster-model-provider/blob/109f03c19b66b5d68b5283da31095ef2513ffd58/curated/license-sources.json
        bundle = read_bytes(Path(__file__).with_name("model-license-sources.json"))
        self.catalog = cast("dict[str, object]", json.loads(bundle))
        self.catalog_revision = hashlib.sha256(bundle).hexdigest()
        if self.catalog.get("schemaVersion") != 1:
            raise ValueError("unsupported model license source list")

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = open_sqlite(self.path, timeout=10)
        connection.executescript(
            "CREATE TABLE IF NOT EXISTS rules (id INTEGER PRIMARY KEY CHECK(id=1), "
            "revision INTEGER NOT NULL, actions TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS bindings (identity TEXT PRIMARY KEY, source TEXT NOT NULL);"
        )
        if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute("PRAGMA user_version").fetchone()[0] < 2:
                    row = connection.execute("SELECT actions FROM rules WHERE id=1").fetchone()
                    if row:
                        saved = json.loads(row[0])
                        migrated = {
                            category: "allow" if action == "warn" else action
                            for category, action in saved.items()
                        }
                        if migrated != saved:
                            connection.execute(
                                "UPDATE rules SET revision=revision+1, actions=? WHERE id=1",
                                (json.dumps(migrated, sort_keys=True),),
                            )
                    connection.execute("DROP TABLE IF EXISTS acknowledgements")
                    connection.execute("PRAGMA user_version=2")
        if connection.execute("PRAGMA user_version").fetchone()[0] < 3:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute("PRAGMA user_version").fetchone()[0] < 3:
                    # Who last changed the rules; rules saved before this was kept say nobody.
                    connection.execute("ALTER TABLE rules ADD COLUMN changed_by TEXT")
                    connection.execute("PRAGMA user_version=3")
        return connection

    def settings(self) -> dict[str, object]:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT revision, actions, changed_by FROM rules WHERE id=1"
            ).fetchone()
        return {
            "revision": row[0] if row else 0,
            "rules": json.loads(row[1]) if row else dict(DEFAULT_RULES),
            "sourceListVersion": self.catalog["version"],
            **({"changedBy": json.loads(row[2])} if row and row[2] else {}),
        }

    def update(
        self, rules: object, revision: object, changed_by: Mapping[str, str] | None = None
    ) -> dict[str, object]:
        """Save the rules; ``changed_by`` names who accepted them, as ``principalId``
        and ``kind``, with ``ownerId`` for an agent."""
        if (
            not isinstance(rules, dict)
            or set(cast("dict[object, object]", rules)) != set(DEFAULT_RULES)
            or any(
                not isinstance(value, str) or value not in {"allow", "refuse"}
                for value in rules.values()
            )
            or type(revision) is not int
        ):
            raise ValueError("expected all three model license rules and their revision")
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT revision FROM rules WHERE id=1").fetchone()
            current = row[0] if row else 0
            if current != revision:
                raise ValueError("model license rules changed; reload before saving")
            connection.execute(
                "INSERT OR REPLACE INTO rules VALUES (1, ?, ?, ?)",
                (
                    current + 1,
                    json.dumps(rules, sort_keys=True),
                    None if changed_by is None else json.dumps(dict(changed_by), sort_keys=True),
                ),
            )
        return self.settings()

    def classify(self, source: LicenseSource | None) -> tuple[Category, str]:
        if source is None:
            return "unknown", ""
        evidence = (
            f"https://huggingface.co/{source.repo}/blob/{source.revision}/README.md"
            if source.provider == "huggingface"
            and re.fullmatch(r"[a-f0-9]{40}", source.revision) is not None
            else ""
        )
        facts = source.wire()
        records = cast("list[dict[str, str]]", self.catalog["sources"])
        matches = [
            row
            for row in records
            if all(row[key] == facts[key] for key in ("provider", "repo", "revision", "file"))
        ]
        if matches:
            if len(matches) != 1 or matches[0]["reportedLicense"] != source.reported_license:
                return "unknown", evidence
            return cast("Category", matches[0]["category"]), matches[0]["evidence"]
        # Repository cards from a pinned Hub response are provider observations,
        # not a license inherited from another location of the same bytes.
        if (
            source.provider != "huggingface"
            or re.fullmatch(r"[a-f0-9]{40}", source.revision) is None
        ):
            return "unknown", ""
        licenses = cast("dict[str, Category]", self.catalog["licenses"])
        category = licenses.get(source.reported_license.lower(), "unknown")
        return category, evidence

    def decision(
        self, source: LicenseSource | None, identity: str, principal: str
    ) -> dict[str, object]:
        settings = self.settings()
        category, evidence = self.classify(source)
        rules = cast("dict[str, str]", settings["rules"])
        token = hashlib.sha256(
            json.dumps(
                [
                    self.catalog_revision,
                    settings["revision"],
                    source.wire() if source else identity,
                ],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        action = rules[category]
        return {
            "category": category,
            "action": action,
            "evidence": evidence,
            "source": source.wire() if source else None,
            "token": token,
            "permitted": action == "allow",
        }

    def require(self, source: LicenseSource | None, identity: str, principal: str) -> None:
        decision = self.decision(source, identity, principal)
        if not decision["permitted"]:
            raise ModelLicenseError(decision)

    @staticmethod
    def identity(ref: AssetRef | LocalAssetRef) -> str:
        if isinstance(ref, LocalAssetRef):
            path = ref.local_path()
        elif isinstance(ref.resolver, AssetLocationResolver) and ref.virtual_path:
            path = ref.resolver.resolve_location(ref.virtual_path, ref.digest)
        else:
            path = ref.resolver.resolve(ref.digest) if ref.resolver else None
        if path is None:
            if isinstance(ref, AssetRef):
                return ref.digest
            raise AssetError("model file is unavailable for license review")
        return model_visibility_ids(path)[-1]

    def bind(self, path: Path, source: LicenseSource) -> None:
        identity = model_visibility_ids(path)[-1]
        with closing(self._connect()) as connection, connection:
            previous = connection.execute(
                "SELECT source FROM bindings WHERE identity=?", (identity,)
            ).fetchone()
            encoded = json.dumps(source.wire(), sort_keys=True)
            # Reusing bytes from a different source does not rewrite their origin.
            if previous is not None and previous[0] != encoded:
                encoded = "null"
            connection.execute("INSERT OR REPLACE INTO bindings VALUES (?, ?)", (identity, encoded))

    def review_selection(
        self, value: AssetNeed | AssetRef | LocalAssetRef | str, kind: str, principal: str
    ) -> list[dict[str, object]]:
        if isinstance(value, AssetNeed):
            # Remote declarations are source leads, not the origin of a local digest.
            identity = "declared:" + json.dumps(value.to_wire(), sort_keys=True)
            return [{"name": value.name, **self.decision(None, identity, principal)}]
        if isinstance(value, str):
            if kind in SELECTION_KINDS:
                selected = resolve_asset_selection(kind, value)
                if selected is None:
                    return []
                if isinstance(selected, Path):
                    return [
                        self.inspect(path, principal)
                        for path in sorted(selected.rglob("*"))
                        if path.is_file()
                    ]
                if isinstance(selected, tuple):
                    return [self.inspect(ref, principal) for ref in selected]
                value = selected
            else:
                if self.resolver is None:
                    raise AssetError("model selection has no configured resolver")
                ref = self.resolver.bind_name(value, kind)
                if ref is None:
                    raise AssetError("model file is unavailable for license review")
                value = ref
        return [self.inspect(value, principal)]

    def inspect(self, ref: AssetRef | LocalAssetRef | Path, principal: str) -> dict[str, object]:
        identity = model_visibility_ids(ref)[-1] if isinstance(ref, Path) else self.identity(ref)
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT source FROM bindings WHERE identity=?", (identity,)
            ).fetchone()
        data = json.loads(row[0]) if row else None
        source = (
            LicenseSource(
                data["provider"],
                data["repo"],
                data["revision"],
                data["file"],
                data["reportedLicense"],
            )
            if data is not None
            else None
        )
        return {"name": ref.name, **self.decision(source, identity, principal)}
