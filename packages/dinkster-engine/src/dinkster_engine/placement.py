"""Compute-affinity classification, cutoff coarsening, and portable model routing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, cast

from dinkster_graph import (
    PORTS_NODE_ID,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    TypedLiteral,
    canonical_document_path,
    elaborate_graph,
    graph_output_types,
    normalize_execution_target,
    resolve_hierarchical_placement,
    type_boundary_crossing,
)
from dinkster_schema import NodeSchema, TypeExpr

ComputeAffinity = Literal["requires_gpu", "cpu_or_io", "data_local"]

DEFAULT_MACHINE_RESIDENT_TYPES: frozenset[str] = frozenset(
    {
        "MODEL",
        "CLIP",
        "VAE",
        "CONTROL_NET",
        "CLIP_VISION",
        "STYLE_MODEL",
        "GLIGEN",
        "GUIDER",
        "SAMPLER",
        "NOISE",
        "HOOKS",
        "HOOK_KEYFRAMES",
        "LATENT_OPERATION",
        "LATENT_UPSCALE_MODEL",
        "UPSCALE_MODEL",
        "MODEL_PATCH",
        "AUDIO_ENCODER",
        "BACKGROUND_REMOVAL",
        "DA3_MODEL",
        "MOGE_MODEL",
        "SAM3D_BODY_MODEL",
        "FACE_DETECTION_MODEL",
    }
)

HEAVY_TENSOR_TYPES: frozenset[str] = frozenset(
    {"IMAGE", "MASK", "LATENT", "VIDEO", "AUDIO", "CONDITIONING"}
)

ASSET_OR_MOUNT_TYPES: frozenset[str] = frozenset({"ASSET", "MOUNT"})


def _expr_touches(expr: TypeExpr, candidates: AbstractSet[str]) -> bool:
    if expr.kind == "asset":
        return "ASSET" in candidates
    return (
        bool(set(expr.types) & candidates)
        or (expr.element is not None and _expr_touches(expr.element, candidates))
        or any(_expr_touches(element, candidates) for element in expr.elements)
    )


def classify_node_affinity(
    schema: NodeSchema,
    resident_types: AbstractSet[str] = DEFAULT_MACHINE_RESIDENT_TYPES,
) -> ComputeAffinity:
    """Classify a node into the 3-tier compute-affinity model.

    1. ``requires_gpu``: ``"gpu" in schema.occupies`` or touches machine-resident
       GPU model ports (``MODEL``, ``CLIP``, ``VAE``, etc.).
    2. ``cpu_or_io``: ``schema.io_bound``, output/save sinks, asset/mount loaders,
       or primitive/control nodes without heavy tensor ports.
    3. ``data_local``: pure intermediate tensor transforms (``IMAGE``, ``MASK``,
       ``LATENT``, ``VIDEO``, ``AUDIO``, ``CONDITIONING``) that follow data gravity.
    """
    hard_resident = frozenset(resident_types) - {"CONDITIONING"}
    if "gpu" in schema.occupies:
        return "requires_gpu"
    if schema.io_bound:
        return "cpu_or_io"
    all_exprs = (*(inp.type for inp in schema.inputs), *(out.type for out in schema.outputs))
    if any(type_boundary_crossing(expr, hard_resident) == "machine-resident" for expr in all_exprs):
        return "requires_gpu"
    if schema.output_node or any(
        _expr_touches(inp.type, ASSET_OR_MOUNT_TYPES) for inp in schema.inputs
    ):
        return "cpu_or_io"
    if any(_expr_touches(expr, HEAVY_TENSOR_TYPES) for expr in all_exprs):
        return "data_local"
    return "cpu_or_io"


@dataclass(frozen=True)
class ModelRouteRule:
    """One portable model-routing rule mapping model selectors to a target worker/pool."""

    target: str
    digest: str | None = None
    family: str | None = None
    min_vram_bytes: int = 0
    node_types: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        normalized = normalize_execution_target(self.target)
        if normalized is None:
            raise ValueError("ModelRouteRule.target must be 'local' or a non-empty target name")
        object.__setattr__(self, "target", normalized)
        if self.min_vram_bytes < 0:
            raise ValueError("ModelRouteRule.min_vram_bytes must be >= 0")

    def matches(
        self,
        *,
        digests: AbstractSet[str],
        names: AbstractSet[str],
        node_types: AbstractSet[str],
        estimated_vram_bytes: int = 0,
    ) -> bool:
        if self.digest is not None and self.digest not in digests:
            return False
        if self.node_types and not (self.node_types & node_types):
            return False
        if self.min_vram_bytes > 0 and estimated_vram_bytes < self.min_vram_bytes:
            return False
        if self.family is not None:
            needle = self.family.casefold()
            if not any(needle in item.casefold() for item in (*names, *node_types)):
                return False
        return True


@dataclass(frozen=True)
class ModelRouter:
    """Configurable placement policy mapping coarsened GPU units to targets."""

    rules: tuple[ModelRouteRule, ...] = ()
    default_gpu_target: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))
        if self.default_gpu_target is not None:
            object.__setattr__(
                self, "default_gpu_target", normalize_execution_target(self.default_gpu_target)
            )

    def select_target(
        self,
        *,
        digests: AbstractSet[str],
        names: AbstractSet[str],
        node_types: AbstractSet[str],
        estimated_vram_bytes: int = 0,
    ) -> str:
        for rule in self.rules:
            if rule.matches(
                digests=digests,
                names=names,
                node_types=node_types,
                estimated_vram_bytes=estimated_vram_bytes,
            ):
                return rule.target
        return self.default_gpu_target or "local"


PlacementPolicy = ModelRouter


@dataclass(frozen=True)
class GpuPlacementUnit:
    """One atomic resident-connected GPU unit routed to a single execution target."""

    unit_id: str
    nodes: tuple[str, ...]
    target: str
    model_digests: tuple[str, ...] = ()
    model_names: tuple[str, ...] = ()
    node_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlacementPlan:
    """Resolved execution placement across a graph, including anti-ping-pong cutoffs."""

    node_targets: Mapping[str, str] = field(default_factory=dict[str, str])
    gpu_units: tuple[GpuPlacementUnit, ...] = ()
    required_targets: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_targets", MappingProxyType(dict(self.node_targets)))
        object.__setattr__(self, "gpu_units", tuple(self.gpu_units))
        object.__setattr__(self, "required_targets", frozenset(self.required_targets))

    def worker_for(self, runtime_node_id: str) -> str | None:
        doc_path = canonical_document_path(runtime_node_id)
        if not doc_path:
            return None
        segments = doc_path.split("/")
        for length in range(len(segments), 0, -1):
            candidate = "/".join(segments[:length])
            target = self.node_targets.get(candidate)
            if target is not None:
                return target
        return None


def _extract_asset_clues(node: GraphNode) -> tuple[set[str], set[str], int]:
    digests: set[str] = set()
    names: set[str] = set()
    max_size = 0

    def walk(value: object) -> None:
        nonlocal max_size
        if isinstance(value, TypedLiteral):
            walk(value.value)
            return
        if isinstance(value, str) and value:
            if value.startswith("blake3:") and len(value) > 10:
                digests.add(value)
            elif "/" in value or value.endswith(
                (".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin")
            ):
                names.add(value)
            return
        if isinstance(value, Mapping):
            mapping = cast("Mapping[object, object]", value)
            digest = mapping.get("digest")
            if isinstance(digest, str) and digest:
                digests.add(digest)
            name = mapping.get("name")
            if isinstance(name, str) and name:
                names.add(name)
            size = mapping.get("size")
            if isinstance(size, int) and not isinstance(size, bool) and size > max_size:
                max_size = size
            for child in mapping.values():
                walk(child)
            return
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for item in cast("Sequence[object]", value):
                walk(item)

    for val in node.inputs.values():
        if not isinstance(val, Link):
            walk(val)
    return digests, names, max_size


def resolve_placement_plan(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    *,
    resident_types: AbstractSet[str] = DEFAULT_MACHINE_RESIDENT_TYPES,
    explicit_hints: Mapping[str, str] | None = None,
    model_router: ModelRouter | None = None,
) -> PlacementPlan:
    """Resolve node placement using 3-tier affinity, model routing, and anti-ping-pong cutoffs."""
    hints = explicit_hints or {}
    hard_resident = frozenset(resident_types) - {"CONDITIONING"}

    nodes: dict[str, GraphNode] = {}
    affinities: dict[str, ComputeAffinity] = {}
    explicit_targets: dict[str, str | None] = {}
    outputs: dict[tuple[str, str], TypeExpr] = {}
    aliases: dict[tuple[str, str], list[tuple[str, str]]] = {}
    edges: list[tuple[str, str, tuple[str, str]]] = []

    def collect(current: Graph, prefix: str = "", region: RegionNode | None = None) -> None:
        def path(node_id: str) -> str:
            return f"{prefix}/{node_id}" if prefix else node_id

        declared = graph_output_types(current, schemas, {} if region is None else region.ports)
        local_effective, _ = elaborate_graph(current, schemas)
        for node_id, ports in declared.items():
            for output_id, expr in ports.items():
                outputs[path(node_id), output_id] = expr
        if region is not None:
            for port, expr in region.ports.items():
                outputs[path(PORTS_NODE_ID), port] = expr
        for node_id, node in current.nodes.items():
            node_path = path(node_id)
            if isinstance(node, GraphNode):
                nodes[node_path] = node
                schema = local_effective.get(node_id) or schemas.get(node.node_type)
                affinities[node_path] = (
                    classify_node_affinity(schema, hard_resident)
                    if schema is not None
                    else "cpu_or_io"
                )
                explicit_targets[node_path] = resolve_hierarchical_placement(
                    hints, node_path, graph
                )
                for input_id, source in node.inputs.items():
                    if isinstance(source, Link):
                        edges.append(
                            (node_path, input_id, (path(source.node_id), source.output_id))
                        )
                continue
            for port in node.ports:
                sources: list[tuple[str, str]] = []
                source = node.inputs.get(port)
                if isinstance(source, Link):
                    sources.append((path(source.node_id), source.output_id))
                if port in node.state_ports and (state := node.outputs.get(port)) is not None:
                    sources.append((f"{node_path}/{state.source.node_id}", state.source.output_id))
                aliases[f"{node_path}/{PORTS_NODE_ID}", port] = sources
            for output_id, output in node.outputs.items():
                sources = [(f"{node_path}/{output.source.node_id}", output.source.output_id)]
                if output.mode == "state":
                    source = node.inputs.get(output_id)
                    if isinstance(source, Link):
                        sources.append((path(source.node_id), source.output_id))
                aliases[node_path, output_id] = sources
            collect(node.body, node_path, node)

    collect(graph)

    has_any_gpu = any(aff == "requires_gpu" for aff in affinities.values())
    has_any_explicit = any(target is not None for target in explicit_targets.values())
    # Pure-CPU Fast Path: 0 GPU anchors and 0 explicit targets -> 0 remote/GPU leases!
    if not has_any_gpu and not has_any_explicit:
        return PlacementPlan()

    def producers(
        source: tuple[str, str], seen: frozenset[tuple[str, str]] = frozenset()
    ) -> set[str]:
        if source in seen:
            return set()
        if source in aliases:
            return {
                prod for parent in aliases[source] for prod in producers(parent, seen | {source})
            }
        return {source[0]} if source[0] in nodes else set()

    # 1. Union nodes connected by machine-resident edges into atomic components.
    parent: dict[str, str] = {p: p for p in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    heavy_producers_of: dict[str, set[str]] = {p: set() for p in nodes}
    heavy_consumers_of: dict[str, set[str]] = {p: set() for p in nodes}

    for consumer, _input_id, source in edges:
        expr = outputs.get(source)
        if expr is None:
            continue
        is_res = type_boundary_crossing(expr, hard_resident) == "machine-resident"
        is_heavy = _expr_touches(expr, HEAVY_TENSOR_TYPES)
        for prod in producers(source):
            if is_res:
                # Only union when explicit targets do not conflict (validation catches conflicts).
                pt, ct = explicit_targets.get(prod), explicit_targets.get(consumer)
                if pt is None or ct is None or pt == ct:
                    union(prod, consumer)
            if is_heavy:
                heavy_producers_of[consumer].add(prod)
                heavy_consumers_of[prod].add(consumer)

    groups: dict[str, list[str]] = {}
    for p in sorted(nodes):
        groups.setdefault(find(p), []).append(p)

    node_targets: dict[str, str] = {}
    gpu_units: list[GpuPlacementUnit] = []
    router = model_router or ModelRouter()

    for root, members in sorted(groups.items()):
        explicit_in_group = {
            explicit_targets[m] for m in members if explicit_targets.get(m) is not None
        }
        is_gpu_group = any(affinities[m] == "requires_gpu" for m in members)
        if not is_gpu_group and not explicit_in_group:
            continue
        digests: set[str] = set()
        names: set[str] = set()
        node_types: set[str] = set()
        est_vram = 0
        for m in members:
            gnode = nodes[m]
            node_types.add(gnode.node_type)
            d_set, n_set, sz = _extract_asset_clues(gnode)
            digests.update(d_set)
            names.update(n_set)
            est_vram = max(est_vram, sz)
        if len(explicit_in_group) == 1:
            chosen = next(iter(explicit_in_group))
            assert chosen is not None
        elif explicit_in_group:
            # Conflicting explicit targets inside one group preserve each node's explicit target.
            for m in members:
                if (et := explicit_targets.get(m)) is not None:
                    node_targets[m] = et
            continue
        else:
            chosen = router.select_target(
                digests=digests,
                names=names,
                node_types=node_types,
                estimated_vram_bytes=est_vram,
            )
        for m in members:
            node_targets[m] = chosen
        if is_gpu_group:
            gpu_units.append(
                GpuPlacementUnit(
                    unit_id=root,
                    nodes=tuple(members),
                    target=chosen,
                    model_digests=tuple(sorted(digests)),
                    model_names=tuple(sorted(names)),
                    node_types=tuple(sorted(node_types)),
                )
            )

    # 2. Anti-Ping-Pong Coalescing: absorb unplaced data_local chains sandwiched
    # between stages on the same target T so heavy tensors never bounce T -> local -> T.
    unplaced_data_local = [
        p for p, aff in affinities.items() if aff == "data_local" and p not in node_targets
    ]
    if unplaced_data_local:
        # Forward reachability of targets from heavy consumers and backward from heavy producers.
        changed = True
        upstream_targets: dict[str, set[str]] = {
            p: ({node_targets[p]} if p in node_targets else set()) for p in nodes
        }
        downstream_targets: dict[str, set[str]] = {
            p: ({node_targets[p]} if p in node_targets else set()) for p in nodes
        }
        while changed:
            changed = False
            for p in unplaced_data_local:
                up: set[str] = set()
                for prod in heavy_producers_of[p]:
                    up.update(upstream_targets[prod])
                if up != upstream_targets[p]:
                    upstream_targets[p] = up
                    changed = True
                down: set[str] = set()
                for cons in heavy_consumers_of[p]:
                    down.update(downstream_targets[cons])
                if down != downstream_targets[p]:
                    downstream_targets[p] = down
                    changed = True
        for p in unplaced_data_local:
            up = upstream_targets[p]
            down = downstream_targets[p]
            if len(up) == 1 and up == down:
                target = next(iter(up))
                node_targets[p] = target

    required_targets = frozenset(t for t in node_targets.values() if t != "local")
    return PlacementPlan(
        node_targets=node_targets,
        gpu_units=tuple(gpu_units),
        required_targets=required_targets,
    )
