"""Job asset preflight: no run starts with unresolvable assets, and no
byte downloads without digest-exact consent (roadmap "templates/asset
distribution"; the reproduce plan/apply principle applied to submission).

A submitted graph names assets by identity (``dinkster.asset`` literals carry
digests). Before a job is queued, every referenced identity must be
locally materializable; anything else fails the submit with a
machine-readable acquisition plan (409 ``assets-missing``) listing each
missing identity, its display name, and the source leads this server
knows. The caller - UI or remote API client alike - decides, then
resubmits with ``acquireAssets: [digest, ...]``: consent per identity,
never a blanket "download whatever you need".

Consent is TOCTOU-proof by construction: a digest names exact bytes, so
consenting to it cannot authorize different content no matter what any
source serves - acquisition verifies through the vault writer or lands
nothing. ``assetSources`` (digest -> [urls]) lets the submission carry
its own leads (a template's pinned URLs); they merge with the provenance
store's and are recorded there only after bytes actually verified.

Filename-only model inputs bind to unverified local grants before digest
preflight. Missing names return a selection without a fabricated digest;
they never authorize a download or force hashing at submission.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from dinkster_assets import (
    AssetError,
    AssetNeed,
    AssetRef,
    AssetResolver,
    AssetSource,
    LocalAssetRef,
    PackagedSource,
    RemoteSource,
    asset_selection_names,
    is_digest,
    load_file3d,
    register_file3d_types,
)
from dinkster_assets.model import LocalAssetResolver, NamedAssetResolver, model_ref_is_hidden
from dinkster_assets.vault import AssetPublicationError
from dinkster_graph import Graph, Link, RegionNode, TypedLiteral, elaborate_graph
from dinkster_schema import AssetWidget, NodeSchema, WidgetRepresentations
from dinkster_values import TypeRegistry, Value
from dinkster_values.builtin_types import CORE_STRING, FILE_3D_TYPE

from .library import ServerLibrary, acquire_library_asset


class ModelLicenseRequired(AssetError):
    def __init__(self, decisions: list[dict[str, object]]) -> None:
        self.decisions = decisions
        super().__init__(
            "Model license refused by this instance's rules"
            if any(decision["action"] == "refuse" for decision in decisions)
            else "Review the model license warning before continuing"
        )


__all__ = [
    "asset_preflight",
    "bind_model_names",
    "graph_asset_names",
    "graph_model_assets",
    "graph_node_types",
    "graph_provider_selections",
    "parse_asset_consent",
]


def bind_model_names(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    library: ServerLibrary | None,
    *,
    allow_local: bool = True,
    resolver: AssetResolver | None = None,
) -> tuple[Graph, list[dict[str, object]]]:
    """Resolve local filename inputs only when allowed, without inventing a digest."""
    if resolver is None:
        resolver = library.resolver if library else None
    missing: list[dict[str, object]] = []
    nodes = dict(graph.nodes)
    effective, _ = elaborate_graph(graph, schemas)
    for node_id, node in graph.nodes.items():
        if isinstance(node, RegionNode):
            body, nested_missing = bind_model_names(
                node.body, schemas, library, allow_local=allow_local, resolver=resolver
            )
            nodes[node_id] = replace(node, body=body)
            missing.extend(nested_missing)
            continue
        schema = effective.get(node_id)
        if schema is None:
            continue
        inputs = dict(node.inputs)
        for spec in schema.inputs:
            widget = spec.widget
            if isinstance(widget, WidgetRepresentations):
                widget = widget.representations[0].widget
            file3d_union = (
                spec.type.kind == "union"
                and spec.type.accepts_concrete(CORE_STRING)
                and spec.type.accepts_concrete(FILE_3D_TYPE)
            )
            file3d = (
                spec.source_filename is not None and spec.source_filename.kind == "media/model3d"
            ) or file3d_union
            if file3d and spec.id not in inputs and spec.required and spec.default is None:
                continue
            if (
                isinstance(widget, AssetWidget)
                and widget.kind.startswith("model/")
                and spec.id not in inputs
                and spec.default is not None
            ):
                inputs[spec.id] = spec.default
            raw = inputs.get(spec.id, spec.default)
            value = raw.value if isinstance(raw, TypedLiteral) else raw
            if file3d and (value is None or isinstance(value, str) and value in {"", "none"}):
                inputs[spec.id] = TypedLiteral(FILE_3D_TYPE, None)
                continue
            local_resolver = resolver
            value_wire: Mapping[str, object] = (
                cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}
            )
            selected_model = None
            if isinstance(widget, AssetWidget) and widget.kind.startswith("model/"):
                if value_wire.get("verification") == "unverified" and isinstance(
                    local_resolver, LocalAssetResolver
                ):
                    selected_model = LocalAssetRef.from_wire(value_wire, local_resolver)
                elif isinstance(value_wire.get("digest"), str):
                    selected_model = AssetRef.from_wire(value_wire, resolver)
            if selected_model is not None and model_ref_is_hidden(selected_model):
                missing.append(
                    {
                        "name": str(value_wire.get("name", "")),
                        "kind": cast("AssetWidget", widget).kind,
                        "status": "missing",
                        **(
                            {"verification": "unverified"}
                            if isinstance(selected_model, LocalAssetRef)
                            else {"digest": selected_model.digest}
                        ),
                        "sources": [],
                        "fetchable": False,
                        "hidden": True,
                        "nodeId": node_id,
                        "inputId": spec.id,
                        "detail": "Model hidden for this project; unhide it in model settings",
                    }
                )
                continue
            if file3d_union and isinstance(value, Mapping):
                registry = TypeRegistry()
                register_file3d_types(registry, resolver)
                packet = cast("dict[str, object]", registry.wrap(FILE_3D_TYPE, value).resolve())
                loaded = load_file3d(
                    cast("AssetRef | LocalAssetRef", packet["source"]),
                    resources=cast("Mapping[str, AssetRef | LocalAssetRef]", packet["resources"]),
                )
                if packet["format"] and loaded is not None and packet["format"] != loaded["format"]:
                    raise AssetError("FILE_3D format does not match its selected source")
                inputs[spec.id] = (
                    raw
                    if isinstance(raw, TypedLiteral)
                    else TypedLiteral(FILE_3D_TYPE, cast("Mapping[str, object]", value))
                )
                continue
            if file3d and isinstance(value, Mapping) and resolver is not None:
                wire = cast("Mapping[str, object]", value)
                source = (
                    LocalAssetRef.from_wire(wire, resolver)
                    if wire.get("verification") == "unverified"
                    and isinstance(resolver, LocalAssetResolver)
                    else AssetRef.from_wire(wire, resolver)
                )
                load_file3d(source, resources=None if allow_local else {})
                continue
            if (
                not isinstance(value, str)
                or not file3d_union
                and (
                    not isinstance(widget, AssetWidget)
                    or not (widget.selection or widget.kind.startswith("model/") or file3d)
                )
            ):
                continue
            kind = "media/model3d" if file3d_union else cast("AssetWidget", widget).kind
            selection = isinstance(widget, AssetWidget) and widget.selection
            if selection and value in asset_selection_names(kind):
                if not isinstance(raw, TypedLiteral) and spec.type.runtime_type_id() is None:
                    inputs[spec.id] = TypedLiteral("COMBO", value)
                continue
            ref = (
                resolver.bind_name(value, kind)
                if allow_local and not selection and isinstance(resolver, NamedAssetResolver)
                else None
            )
            if ref is None:
                hidden = (
                    allow_local
                    and library is not None
                    and library.hidden_model_name is not None
                    and library.hidden_model_name(value, kind)
                )
                disabled = (
                    library.disabled_model_name_locations(value, kind)
                    if allow_local
                    and library is not None
                    and library.disabled_model_name_locations is not None
                    else ()
                )
                missing.append(
                    {
                        "name": value,
                        "kind": kind,
                        "status": "missing",
                        "verification": "unverified",
                        "sources": (
                            list(library.model_sources_for_name(value, kind))
                            if not disabled
                            and not hidden
                            and allow_local
                            and library is not None
                            and library.model_sources_for_name is not None
                            else []
                        ),
                        "fetchable": False,
                        "nodeId": node_id,
                        "inputId": spec.id,
                        **(
                            {
                                "hidden": True,
                                "detail": (
                                    "Model hidden for this project; unhide it in model settings"
                                ),
                            }
                            if hidden
                            else {}
                        ),
                        **(
                            {
                                "disabledLocations": list(disabled),
                                "detail": "Folder not enabled for this project",
                            }
                            if disabled
                            else {}
                        ),
                    }
                )
            else:
                if file3d:
                    packet = load_file3d(ref)
                    if file3d_union:
                        assert packet is not None
                        resources = cast("dict[str, AssetRef | LocalAssetRef]", packet["resources"])
                        inputs[spec.id] = TypedLiteral(
                            FILE_3D_TYPE,
                            {
                                "format": packet["format"],
                                "source": ref.to_wire(),
                                "resources": {
                                    name: item.to_wire() for name, item in resources.items()
                                },
                            },
                        )
                        continue
                wire = ref.to_wire()
                inputs[spec.id] = (
                    replace(raw, value=wire) if isinstance(raw, TypedLiteral) else wire
                )
        nodes[node_id] = replace(node, inputs=inputs)
    return Graph(nodes, graph.seed_fields), missing


def graph_asset_names(
    graph: Graph, schemas: Mapping[str, NodeSchema] | None = None, *, allow_local: bool = True
) -> dict[str, str]:
    """Every asset identity a graph references, with a display name:
    digest -> name. Scans literal inputs at every nesting level (region
    inputs and bodies included), including omitted schema defaults. An asset
    literal carries a canonical digest. Local bindings are refused when
    ``allow_local`` is false, including inside other asset descriptors."""
    found: dict[str, str] = {}
    _scan_graph(graph, found, allow_local, schemas or {})
    return found


def _scan_graph(
    graph: Graph, found: dict[str, str], allow_local: bool, schemas: Mapping[str, NodeSchema]
) -> None:
    effective, _ = elaborate_graph(graph, schemas)
    for node_id, node in graph.nodes.items():
        _scan_inputs(node.inputs, found, allow_local)
        if isinstance(node, RegionNode):
            _scan_graph(node.body, found, allow_local, schemas)
        elif (schema := effective.get(node_id)) is not None:
            _scan_inputs(
                {spec.id: spec.default for spec in schema.inputs if spec.id not in node.inputs},
                found,
                allow_local,
            )


def graph_model_assets(
    graph: Graph, schemas: Mapping[str, NodeSchema]
) -> dict[str, tuple[str, str]]:
    """Map model input and default digests to display names and asset kinds."""
    found: dict[str, tuple[str, str]] = {}
    for node in graph.nodes.values():
        if isinstance(node, RegionNode):
            found.update(graph_model_assets(node.body, schemas))
            continue
        schema = schemas.get(node.node_type)
        if schema is None:
            continue
        for spec in schema.inputs:
            widget = spec.widget
            if isinstance(widget, WidgetRepresentations):
                widget = widget.representations[0].widget
            if not isinstance(widget, AssetWidget) or not widget.kind.startswith("model/"):
                continue
            names: dict[str, str] = {}
            _scan_inputs({spec.id: node.inputs.get(spec.id, spec.default)}, names, True)
            found.update((digest, (name, widget.kind)) for digest, name in names.items())
    return found


def model_input_license_problems(
    schema: NodeSchema,
    inputs: Mapping[str, object],
    library: ServerLibrary,
    principal: str,
    remote_needs: Sequence[Mapping[str, object]] = (),
    *,
    resolver: AssetResolver | None = None,
) -> list[dict[str, object]]:
    review = library.model_license_review
    if review is None:
        return []
    if resolver is None:
        resolver = library.resolver
    problems: dict[str, dict[str, object]] = {}
    for spec in schema.inputs:
        widget = spec.widget
        if isinstance(widget, WidgetRepresentations):
            widget = widget.representations[0].widget
        if not isinstance(widget, AssetWidget) or not widget.kind.startswith("model/"):
            continue
        raw = inputs.get(spec.id, spec.default)
        value = raw.resolve() if isinstance(raw, Value) else raw
        if isinstance(value, TypedLiteral):
            value = value.value
        if isinstance(value, Mapping):
            wire = cast("Mapping[str, object]", value)
            if wire.get("verification") == "unverified" and isinstance(
                resolver, LocalAssetResolver
            ):
                value = LocalAssetRef.from_wire(wire, resolver)
            elif isinstance(wire.get("digest"), str):
                value = AssetRef.from_wire(wire, resolver)
        if isinstance(value, str | AssetRef | LocalAssetRef):
            for decision in review(value, widget.kind, principal):
                if not decision["permitted"]:
                    problems[str(decision["token"])] = decision
    if library.pack_assets is not None:
        provider = inputs.get("provider")
        if isinstance(provider, Value):
            provider = provider.resolve()
        if isinstance(provider, TypedLiteral):
            provider = provider.value
        selected = ((schema.node_type, provider),) if isinstance(provider, str) else ()
        linked = (
            (schema.node_type,)
            if isinstance(provider, Link) or isinstance(inputs.get("model"), Link)
            else ()
        )
        for digest, need in library.pack_assets.needs_for_nodes(
            (schema.node_type,), provider_selections=selected, linked_provider_nodes=linked
        ).items():
            if need.kind.startswith("model/"):
                ref = AssetRef(digest, need.name, max(0, need.size), resolver=library.resolver)
                for decision in review(ref, need.kind, principal):
                    if not decision["permitted"]:
                        problems[str(decision["token"])] = decision
    for wire in remote_needs:
        need = AssetNeed.from_wire(wire)
        for decision in review(need, need.kind, principal):
            if not decision["permitted"]:
                problems[str(decision["token"])] = decision
    return list(problems.values())


def model_license_problems(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    library: ServerLibrary,
    principal: str,
    remote_needs: Sequence[Mapping[str, object]] = (),
    *,
    resolver: AssetResolver | None = None,
) -> list[dict[str, object]]:
    """Review selected model files, including local names and intrinsic pack assets."""
    if library.model_license_review is None:
        return []
    problems: dict[str, dict[str, object]] = {}

    effective, _ = elaborate_graph(graph, schemas)
    for node_id, node in graph.nodes.items():
        if isinstance(node, RegionNode):
            for problem in model_license_problems(
                node.body, schemas, library, principal, resolver=resolver
            ):
                problems[str(problem["token"])] = problem
            continue
        schema = effective.get(node_id)
        if schema is None:
            continue
        for problem in model_input_license_problems(
            schema, node.inputs, library, principal, resolver=resolver
        ):
            problems[str(problem["token"])] = problem
    review = library.model_license_review
    for wire in remote_needs:
        need = AssetNeed.from_wire(wire)
        for decision in review(need, need.kind, principal):
            if not decision["permitted"]:
                problems[str(decision["token"])] = decision
    return list(problems.values())


def graph_node_types(graph: Graph) -> set[str]:
    """Every node type a graph instantiates, at every nesting level.

    Feeds the node-declared asset hook: a ``[[pack.assets]]`` entry
    naming node types makes those assets preflight requirements for any
    graph that instantiates them - the fixed-internal-model story, where
    exposing an asset input would be noise but a silent mid-execution
    download would be worse."""
    types: set[str] = set()
    _scan_types(graph, types)
    return types


def _scan_types(graph: Graph, types: set[str]) -> None:
    for node in graph.nodes.values():
        if isinstance(node, RegionNode):
            _scan_types(node.body, types)
        else:
            types.add(node.node_type)


def graph_provider_selections(graph: Graph) -> tuple[set[tuple[str, str]], set[str]]:
    """Return literal provider selections and nodes with linked selectors.

    A literal selects one provider's artifact set. A link is resolved only
    during execution, so preflight must conservatively cover every installed
    provider for that node type. Invalid or missing literals remain graph
    validation's responsibility and do not invent an asset requirement.
    """
    selected: set[tuple[str, str]] = set()
    linked: set[str] = set()

    def scan(current: Graph) -> None:
        for node in current.nodes.values():
            if isinstance(node, RegionNode):
                scan(node.body)
                continue
            value = node.inputs.get("provider")
            if isinstance(value, TypedLiteral):
                value = value.value
            if isinstance(value, str):
                selected.add((node.node_type, value))
            elif isinstance(value, Link):
                linked.add(node.node_type)
            elif isinstance(node.inputs.get("model"), Link):
                linked.add(node.node_type)

    scan(graph)
    return selected, linked


def _scan_inputs(
    inputs: Mapping[str, Link | object], found: dict[str, str], allow_local: bool
) -> None:
    for value in inputs.values():
        if isinstance(value, Link):
            continue
        # A typed literal is a stamped literal: the asset descriptor (if
        # any) lives in its value, so preflight sees through the stamp.
        if isinstance(value, TypedLiteral):
            value = value.value
        _scan_literal(value, found, allow_local)


def _scan_literal(value: object, found: dict[str, str], allow_local: bool) -> None:
    if isinstance(value, Mapping):
        mapping = cast("Mapping[str, object]", value)
        if not allow_local and (
            "localBinding" in mapping or mapping.get("verification") == "unverified"
        ):
            raise AssetError("unverified local assets cannot be used outside local scope")
        digest = mapping.get("digest")
        if isinstance(digest, str) and is_digest(digest):
            name = mapping.get("name")
            found[digest] = name if isinstance(name, str) and name else digest[:15] + "..."
        for child in mapping.values():
            _scan_literal(child, found, allow_local)
        return
    if isinstance(value, list):
        for element in cast("list[object]", value):
            _scan_literal(element, found, allow_local)


def parse_asset_consent(
    body: Mapping[str, Any],
) -> tuple[set[str], dict[str, list[str]]] | str:
    """Decode the submit body's consent fields, or return an error string.

    ``acquireAssets``: digests the caller explicitly authorizes acquiring.
    ``assetSources``: digest -> candidate http(s) URLs, submission-supplied
    leads on top of the provenance store's."""
    consent_raw = body.get("acquireAssets", [])
    if not isinstance(consent_raw, list) or not all(
        isinstance(entry, str) and is_digest(entry) for entry in cast("list[object]", consent_raw)
    ):
        return "'acquireAssets' must be a list of canonical asset digests"
    sources_raw = body.get("assetSources", {})
    if not isinstance(sources_raw, dict):
        return "'assetSources' must be an object mapping digests to URL lists"
    sources: dict[str, list[str]] = {}
    for key, value in cast("dict[object, object]", sources_raw).items():
        if not isinstance(key, str) or not is_digest(key):
            return "'assetSources' keys must be canonical asset digests"
        if not isinstance(value, list) or not all(
            isinstance(url, str) and url.startswith(("http://", "https://"))
            for url in cast("list[object]", value)
        ):
            return "'assetSources' values must be lists of http(s) URLs"
        sources[key] = cast("list[str]", value)
    return set(cast("list[str]", consent_raw)), sources


def asset_preflight(
    library: ServerLibrary,
    referenced: Mapping[str, str],
    consented: set[str],
    hinted_sources: Mapping[str, Sequence[str]],
    *,
    scope: str = "local",
    project: str = "default",
    acquired_kinds: set[str] | None = None,
    model_kinds: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    """Require scoped authority and live bytes for every referenced identity.

    Returns the acquisition plan for identities that are still missing
    after consented acquisitions - empty means the job may run. Only a
    granted parent exposes its dependencies. Runs in a worker thread:
    consented media and intrinsic pack assets may download for a while.
    Selectable model inputs and defaults use the standalone plan/start routes.

    Pack declarations ([[pack.assets]]) join here: when the composed
    surface's catalog knows a referenced digest, its declared sources -
    packaged files inside installed packs, remote mirrors - merge with
    the submission's own leads, and packaged acquisition resolves against
    the catalog's pack roots. Every path stays verified and consented.
    ``acquired_kinds`` collects the declared kinds of what was acquired."""
    required = dict(referenced)
    pending = list(sorted(required, reverse=True))

    def include_dependencies(parent: str) -> None:
        dependencies = library.store.get_dependencies(parent)
        if dependencies is None:
            return
        for dependency in dependencies:
            digest = cast(str, dependency["digest"])
            if digest in required:
                continue
            required[digest] = cast(str, dependency["resourceId"])
            pending.append(digest)

    plan: list[dict[str, object]] = []
    while pending:
        digest = pending.pop()
        granted = library.store.has_asset_grant(scope, digest)
        if (
            (granted or scope == "local")
            and library.hidden_model is not None
            and library.hidden_model(digest, project)
        ):
            plan.append(
                {
                    "digest": digest,
                    "name": required[digest],
                    "status": "missing",
                    "sources": [],
                    "fetchable": False,
                    "hidden": True,
                    "detail": "Model hidden for this project; unhide it in model settings",
                }
            )
            continue
        disabled = (
            library.disabled_model_locations(digest, project)
            if (granted or scope == "local") and library.disabled_model_locations is not None
            else ()
        )
        if disabled:
            try:
                with AssetRef(digest, "", 0, resolver=library.vault).open():
                    disabled = ()
            except (AssetError, OSError):
                pass
        if disabled:
            plan.append(
                {
                    "digest": digest,
                    "name": required[digest],
                    "status": "missing",
                    "sources": [],
                    "fetchable": False,
                    "disabledLocations": list(disabled),
                    "detail": "Folder not enabled for this project",
                }
            )
            continue
        if granted and library.asset_available(digest):
            include_dependencies(digest)
            continue
        name = required[digest]
        declared = library.asset_need(digest)
        sources: list[AssetSource] = list(declared.sources) if declared else []
        for url in hinted_sources.get(digest, ()):
            if not any(
                isinstance(source, RemoteSource) and source.url == url for source in sources
            ):
                sources.append(RemoteSource(url))
        need = AssetNeed(
            name=name,
            digest=digest,
            kind=(model_kinds or {}).get(digest, declared.kind if declared is not None else ""),
            size=declared.size if declared is not None else -1,
            media_type=declared.media_type if declared is not None else "",
            metadata=declared.metadata if declared is not None else {},
            component_manifest=declared.component_manifest if declared is not None else None,
            sources=tuple(sources),
        )
        if digest in consented and digest not in (model_kinds or {}):
            try:
                result = acquire_library_asset(library, need, scope=scope, project=project)
            except (AssetPublicationError, OSError, sqlite3.Error):
                result = None
                detail = "asset publication metadata is unavailable; retry after storage recovery"
            except AssetError as exc:  # defensive: acquire reports, not raises
                result = None
                detail = str(exc)
            else:
                detail = result.detail
            if result is not None and result.ok and library.store.has_asset_grant(scope, digest):
                if acquired_kinds is not None and need.kind:
                    acquired_kinds.add(need.kind)
                include_dependencies(digest)
                continue
            plan.append(_plan_entry(library, digest, name, need, "failed", detail, scope))
            continue
        plan.append(_plan_entry(library, digest, name, need, "missing", "", scope))
    return sorted(plan, key=lambda entry: str(entry["digest"]))


def _plan_entry(
    library: ServerLibrary,
    digest: str,
    name: str,
    need: AssetNeed,
    status: str,
    detail: str,
    scope: str,
) -> dict[str, object]:
    urls = [source.url for source in need.sources if isinstance(source, RemoteSource)]
    if library.provenance is not None and (
        scope == "local" or library.store.has_asset_grant(scope, digest)
    ):
        urls.extend(url for url in library.provenance.sources(digest) if url not in urls)
    packaged = sorted(
        {source.pack for source in need.sources if isinstance(source, PackagedSource)}
    )
    entry: dict[str, object] = {
        "digest": digest,
        "name": name,
        "status": status,
        "sources": urls,
        "fetchable": bool(urls) or bool(packaged),
    }
    if need.kind:
        entry["kind"] = need.kind
    if need.size >= 0:
        entry["size"] = need.size
    if need.metadata:
        entry["metadata"] = dict(need.metadata)
    if need.component_manifest is not None:
        entry["components"] = need.component_manifest.to_wire()
    if packaged:
        # Consent UX: "ships with pack X" - acquisition copies out of the
        # installed artifact, no network involved.
        entry["packagedFrom"] = packaged
    if detail:
        entry["detail"] = detail
    return entry
