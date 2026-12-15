"""Pre-execution checks for graph edges that can carry process-resident values."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from dinkster_schema import NodeSchema, TypeExpr

from .model import (
    PORTS_NODE_ID,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    TypedLiteral,
    normalize_execution_target,
    resolve_hierarchical_placement,
)
from .validate import Diagnostic, graph_output_types

BoundaryCrossing = Literal["transferable", "machine-resident"]


def boundary_output_types(
    graph: Graph, schemas: Mapping[str, NodeSchema], prefix: str, region: RegionNode | None
) -> dict[tuple[str, str], TypeExpr]:
    """Qualify body outputs and synthetic region ports for boundary analysis."""
    declared = graph_output_types(graph, schemas, {} if region is None else region.ports)
    outputs = {
        (f"{prefix}/{node_id}" if prefix else node_id, output_id): expr
        for node_id, ports in declared.items()
        for output_id, expr in ports.items()
    }
    if region is not None:
        outputs.update(
            ((f"{prefix}/{PORTS_NODE_ID}", port), expr) for port, expr in region.ports.items()
        )
    return outputs


def region_boundary_aliases(
    node: RegionNode, node_path: str, prefix: str
) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Resolve region interfaces to external inputs and body producers."""

    def path(node_id: str) -> str:
        return f"{prefix}/{node_id}" if prefix else node_id

    aliases: dict[tuple[str, str], list[tuple[str, str]]] = {}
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
    return aliases


def _expr_holds_resident(expr: TypeExpr, resident_types: AbstractSet[str]) -> bool:
    if expr.kind == "asset":
        return False
    return (
        bool(set(expr.types) & resident_types)
        or (expr.element is not None and _expr_holds_resident(expr.element, resident_types))
        or any(_expr_holds_resident(element, resident_types) for element in expr.elements)
    )


def type_boundary_crossing(expr: TypeExpr, resident_types: AbstractSet[str]) -> BoundaryCrossing:
    """Classify whether ``expr`` can cross a multi-machine execution boundary."""
    return "machine-resident" if _expr_holds_resident(expr, resident_types) else "transferable"


@dataclass(frozen=True)
class ResidentRoute:
    process: str
    pack: str
    worker: str = "local"
    unplaced: bool = True
    provider: str | None = None


@dataclass(frozen=True)
class ResidentTopology:
    types: frozenset[str]
    routes: Mapping[str, tuple[ResidentRoute, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "routes",
            MappingProxyType({key: tuple(value) for key, value in self.routes.items()}),
        )

    def validate(
        self,
        graph: Graph,
        schemas: Mapping[str, NodeSchema],
        placement: Callable[[str], str | None] | None = None,
    ) -> list[Diagnostic]:
        nodes: dict[str, GraphNode] = {}
        outputs: dict[tuple[str, str], TypeExpr] = {}
        aliases: dict[tuple[str, str], list[tuple[str, str]]] = {}
        inputs: list[tuple[str, str, tuple[str, str]]] = []

        def collect(current: Graph, prefix: str = "", region: RegionNode | None = None) -> None:
            def path(node_id: str) -> str:
                return f"{prefix}/{node_id}" if prefix else node_id

            outputs.update(boundary_output_types(current, schemas, prefix, region))
            for node_id, node in current.nodes.items():
                node_path = path(node_id)
                if isinstance(node, GraphNode):
                    nodes[node_path] = node
                    inputs.extend(
                        (node_path, input_id, (path(source.node_id), source.output_id))
                        for input_id, source in node.inputs.items()
                        if isinstance(source, Link)
                    )
                    continue
                aliases.update(region_boundary_aliases(node, node_path, prefix))
                collect(node.body, node_path, node)

        collect(graph)

        def producers(
            source: tuple[str, str], seen: frozenset[tuple[str, str]] = frozenset()
        ) -> set[str]:
            if source in seen:
                return set()
            if source in aliases:
                return {
                    producer
                    for parent in aliases[source]
                    for producer in producers(parent, seen | {source})
                }
            return {source[0]} if source[0] in nodes else set()

        edges = [
            (producer, consumer, input_id, expr)
            for consumer, input_id, source in inputs
            if (expr := outputs.get(source)) is not None and self._resident(expr)
            for producer in sorted(producers(source))
        ]
        targets: dict[str, str | None] = {}
        candidates: dict[str, tuple[ResidentRoute, ...]] = {}
        for path, node in nodes.items():
            routes = self.routes.get(node.node_type, ())
            hinted = None if placement is None else normalize_execution_target(placement(path))
            preferred = (
                hinted if hinted is not None else resolve_hierarchical_placement({}, path, graph)
            )
            targets[path] = preferred
            routes = tuple(
                route
                for route in routes
                if (route.unplaced if preferred is None else route.worker == preferred)
            )
            provider = node.inputs.get("provider")
            if isinstance(provider, TypedLiteral):
                provider = provider.value
            if isinstance(provider, str) and any(route.provider is not None for route in routes):
                routes = tuple(route for route in routes if route.provider == provider)
            elif provider is None and any(route.provider == "builtin" for route in routes):
                routes = tuple(route for route in routes if route.provider == "builtin")
            candidates[path] = routes
        components = {path: {path} for path in nodes}
        problems: list[Diagnostic] = []
        for producer, consumer, input_id, expr in edges:
            producer_target = targets.get(producer)
            consumer_target = targets.get(consumer)
            if (
                producer_target is not None
                and consumer_target is not None
                and producer_target != consumer_target
            ):
                type_names = ", ".join(expr.types) if expr.types else expr.kind
                problems.append(
                    Diagnostic(
                        "error",
                        "cross-machine-resident-boundary",
                        f"Machine-resident value of type '{type_names}' cannot cross execution "
                        f"boundary from '{producer_target}' to '{consumer_target}'; pass "
                        "transferable media, latents, conditioning, or asset references across "
                        "machine boundaries.",
                        consumer,
                        input_id,
                    )
                )
                continue
            left = components[producer]
            right = components[consumer]
            if left is right or not candidates[producer] or not candidates[consumer]:
                continue
            members = left | right
            processes: set[str] | None = None
            for member in sorted(members):
                choices = {route.process for route in candidates[member]}
                processes = choices if processes is None else processes & choices
            if not processes:
                problems.append(
                    Diagnostic(
                        "error",
                        "resident-process-boundary",
                        f"Pack '{candidates[consumer][0].pack}' "
                        "cannot receive a resident value "
                        f"from pack '{candidates[producer][0].pack}' "
                        "in another process; admit the pack to the shared inference process "
                        "or use the owner's node through an engine-run node on a reference.",
                        consumer,
                        input_id,
                    )
                )
            else:
                for member in members:
                    components[member] = members
        return problems

    def _resident(self, expr: TypeExpr) -> bool:
        return _expr_holds_resident(expr, self.types)
