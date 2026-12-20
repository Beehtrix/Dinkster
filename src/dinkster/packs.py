"""Pack provenance glue: manifest presentation -> server pack table.

Umbrella-owned like the rest of the wiring: dinkster-workers knows manifests,
dinkster-server knows its /api/nodes packs table, and neither imports the
other. Composition code building a multi-pack server collects, per loaded
worker, ``(worker.pack, pack_info_from_manifest(manifest))`` for the packs
table and ``{node_type: worker.pack for node_type in worker.schemas}`` for
per-node attribution - attribution always comes from the host-side loading
record, never from a schema's own claims.
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from dinkster_server import (
    PackBlueprintAsset,
    PackDocAsset,
    PackDocPageAsset,
    PackDocsAsset,
    PackFrontendAsset,
    PackIconAsset,
    PackInfo,
    PackLocaleCatalogAsset,
    PackTemplateAsset,
)
from dinkster_store.primitives import read_text
from dinkster_workers import (
    PackBlueprint,
    PackManifest,
    PackPresentation,
    PackTemplate,
)
from dinkster_workers.pack_wheel import installed_pack_manifests

__all__ = [
    "blueprint_assets",
    "first_party_pack_metadata",
    "pack_info_from_manifest",
    "pack_info_from_presentation",
    "template_assets",
]


def first_party_pack_metadata() -> dict[str, tuple[str, str]]:
    """Read installed wheel entry modules and distribution names without importing nodes."""
    result: dict[str, tuple[str, str]] = {}
    seen_paths: set[Path] = set()
    for distribution, path in installed_pack_manifests():
        if path in seen_paths:
            continue
        seen_paths.add(path)
        distribution_name = distribution.metadata["Name"]
        pack = tomllib.loads(read_text(path, encoding="utf-8"))["pack"]
        if pack.get("publisher") != "dinkster":
            continue
        name = pack["name"]
        if name in result:
            raise ValueError(f"duplicate installed pack identity: {name}")
        result[name] = (pack["entry"]["nodes"].partition(":")[0], distribution_name)
    return result


def _docs_asset(manifest: PackManifest) -> PackDocsAsset | None:
    """Manifest docs -> immutable server records, preserving digested bytes."""
    if manifest.docs is None:
        return None
    assets = {
        asset.source: PackDocAsset(
            source=asset.source,
            digest=asset.digest,
            media_type=asset.media_type,
            data=asset.data,
        )
        for asset in manifest.docs.assets
    }
    return PackDocsAsset(
        default_locale=manifest.docs.default_locale,
        pages=tuple(
            PackDocPageAsset(
                kind=page.kind,
                id=page.id,
                locale=page.locale,
                title=page.title,
                summary=page.summary,
                schema_version=page.schema_version,
                digest=page.digest,
                assets=tuple(assets[asset.source] for asset in page.assets),
                order=page.order,
                tags=page.tags,
                guide_kind=page.guide_kind,
                data=page.data,
            )
            for page in manifest.docs.pages
        ),
    )


def blueprint_assets(
    blueprints: Sequence[PackBlueprint],
) -> tuple[PackBlueprintAsset, ...]:
    """Manifest blueprints -> server assets, bytes carried verbatim: the
    manifest validator already read, parsed, and digested the files, so
    whoever serves a blueprint serves exactly what was digested."""
    return tuple(
        PackBlueprintAsset(
            id=blueprint.id,
            name=blueprint.name,
            digest=blueprint.digest,
            description=blueprint.description,
            tags=blueprint.tags,
            replaces=blueprint.replaces,
            unless_nodes=blueprint.unless_nodes,
            boundary_inputs=blueprint.boundary_inputs,
            boundary_outputs=blueprint.boundary_outputs,
            data=blueprint.data,
        )
        for blueprint in blueprints
    )


def template_assets(
    templates: Sequence[PackTemplate],
) -> tuple[PackTemplateAsset, ...]:
    """Manifest templates -> server assets, bytes carried verbatim: the
    manifest validator already read, parsed, and digested the files (and
    checked asset references against the pack's surviving declarations),
    so whoever serves a template serves exactly what was digested."""
    return tuple(
        PackTemplateAsset(
            id=template.id,
            name=template.name,
            digest=template.digest,
            description=template.description,
            tags=template.tags,
            family=template.family,
            models=template.models,
            assets=template.assets,
            thumbnail=(
                PackIconAsset(
                    digest=template.thumbnail.digest,
                    media_type=template.thumbnail.media_type,
                    data=template.thumbnail.data,
                )
                if template.thumbnail is not None
                else None
            ),
            data=template.data,
        )
        for template in templates
    )


def pack_info_from_presentation(
    presentation: PackPresentation | None, fallback_name: str
) -> PackInfo:
    """The canonical presentation -> packs-table conversion: declared
    fields when present, otherwise just the fallback display name."""
    if presentation is None:
        return PackInfo(display_name=fallback_name)
    icon = None
    if presentation.icon is not None:
        # The manifest validator already read, sniffed, and digested the
        # bytes; the server asset carries them verbatim so what is served
        # is exactly what was digested.
        icon = PackIconAsset(
            digest=presentation.icon.digest,
            media_type=presentation.icon.media_type,
            data=presentation.icon.data,
        )
    return PackInfo(
        display_name=presentation.display_name or fallback_name,
        abbr=presentation.abbr,
        mark=presentation.mark,
        color=presentation.color,
        icon=icon,
    )


def pack_info_from_manifest(manifest: PackManifest) -> PackInfo:
    """Manifest -> packs-table conversion: the pack's declared presentation
    (falling back to the pack name) plus its shipped blueprints, templates,
    removed node types, and declared assets."""
    info = pack_info_from_presentation(manifest.presentation, manifest.name)
    if manifest.blueprints:
        info = replace(info, blueprints=blueprint_assets(manifest.blueprints))
    if manifest.templates:
        info = replace(info, templates=template_assets(manifest.templates))
    if manifest.removed:
        info = replace(info, removed=manifest.removed)
    if manifest.docs is not None:
        info = replace(info, docs=_docs_asset(manifest))
    if manifest.locale_catalogs:
        info = replace(
            info,
            locale_catalogs=tuple(
                PackLocaleCatalogAsset(
                    locale=catalog.locale,
                    digest=catalog.digest,
                    node_references=catalog.node_references,
                    data=catalog.data,
                )
                for catalog in manifest.locale_catalogs
            ),
        )
    if manifest.assets:
        # Already validated DeclaredAssets - the server carries them
        # verbatim as descriptors; bytes never ride the packs table.
        info = replace(info, assets=manifest.assets)
    if manifest.frontend_assets:
        info = replace(
            info,
            frontend_assets=tuple(
                PackFrontendAsset(asset.path, asset.media_type, asset.data)
                for asset in manifest.frontend_assets
            ),
        )
    if manifest.settings_schema is not None:
        info = replace(info, settings_schema=manifest.settings_schema)
    network_origins = tuple(
        dict.fromkeys(
            origin
            for execution in (manifest, *manifest.parts)
            for origin in execution.sandbox.network_origins
        )
    )
    if network_origins:
        info = replace(info, network_origins=network_origins)
    return info
