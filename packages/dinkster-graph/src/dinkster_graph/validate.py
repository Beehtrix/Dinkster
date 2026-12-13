"""Structural validation and type diagnostics.

Structural errors, primitive literal payload mismatches, the scoped COMBO
boundary, and one node's type variable fed two different types reject a graph.
Other link type mismatches are advisory warnings.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, cast

from dinkster_schema import (
    AssetCoercionPlan,
    AssetWidget,
    CoercionProviders,
    ElaborationError,
    NodeSchema,
    TypeEquivalenceProvider,
    TypeExpr,
    TypeSolveError,
    TypeVariableConflict,
    WidgetRepresentations,
    bind_type_variables,
    combo_type_mismatch_is_error,
    elaborate,
    failed_rules,
    plan_asset_coercion,
    plan_type_equivalence,
    resolved_type_expr,
)
from dinkster_schema.model import SECRET_NAME_PATTERN
from dinkster_schema.records import contains_records, record_selection
from dinkster_values import (
    ASSET_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    parse_list_type_id,
)

from .counts import ListCounts
from .facts import DeclaredFacts
from .model import (
    NODE_ID_FORBIDDEN_CHARS,
    PORTS_NODE_ID,
    REGION_INDEX_PORT_ID,
    REGION_INDEX_PORT_TYPE,
    SEEDS_NODE_ID,
    AbsentInput,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    TypedLiteral,
    is_link,
    literal_value,
)
from .plan import find_cycle, output_node_targets


@dataclass(frozen=True)
class Diagnostic:
    severity: Literal["error", "warning"]
    code: str
    message: str
    node_id: str | None = None
    input_id: str | None = None
    """The consumer-side input (or region port) the diagnostic anchors to,
    when it anchors to one - so frontends map diagnostics onto per-port
    affordances structurally instead of parsing messages."""


@dataclass(frozen=True)
class LoopPair:
    end_id: str
    body: tuple[str, ...]


def validate_loops(
    graph: Graph,
    targets: Sequence[str],
    paired: Mapping[str, LoopPair] | None = None,
) -> tuple[dict[str, LoopPair], list[Diagnostic]]:
    """Pair boundaries not already admitted in this executing graph scope.

    Admitted pairs keep their original body after a control node drops the
    end's body-linked inputs. Newly added boundaries still validate normally.
    """
    known = paired or {}
    starts = {
        key
        for key, node in graph.nodes.items()
        if isinstance(node, GraphNode)
        and node.node_type == "dinkster.utilities.start_loop"
        and key not in known
    }
    known_ends = {pair.end_id for pair in known.values()}
    ends = {
        key
        for key, node in graph.nodes.items()
        if isinstance(node, GraphNode)
        and node.node_type == "dinkster.utilities.end_loop"
        and key not in known_ends
    }
    if not starts and not ends:
        return {}, []
    parents = {
        key: {
            value.node_id
            for value in node.inputs.values()
            if isinstance(value, Link) and value.node_id in graph.nodes
        }
        for key, node in graph.nodes.items()
    }
    children: dict[str, set[str]] = {key: set() for key in graph.nodes}
    for key, dependencies in parents.items():
        for dependency in dependencies:
            children[dependency].add(key)

    def walk(
        seeds: Iterable[str],
        edges: Mapping[str, set[str]],
        stops: Container[str] = (),
        *,
        boundaries: bool = False,
    ) -> set[str]:
        pending = list(seeds)
        visited: set[str] = set()
        reached: set[str] = set()
        while pending:
            key = pending.pop()
            if key in visited:
                continue
            visited.add(key)
            if key in stops:
                reached.add(key)
            else:
                pending.extend(edges.get(key, ()))
        return reached if boundaries else visited

    terminal = {key for key in targets if key in children and not children[key]}
    start_edges = {key: walk(children[key], children, starts, boundaries=True) for key in starts}
    descendants = {key: walk(start_edges[key], start_edges) for key in starts}
    end_edges = {key: walk(parents[key], parents, ends, boundaries=True) for key in ends}
    available = set(starts)
    remaining = set(ends)
    matched: dict[str, str] = {}

    def error(
        code: str, message: str, node_id: str
    ) -> tuple[dict[str, LoopPair], list[Diagnostic]]:
        return {}, [Diagnostic("error", f"loop.{code}", message, node_id)]

    while remaining:
        leaves = sorted(key for key in remaining if not (end_edges[key] & remaining))
        if not leaves:
            # Ordinary cycle validation reports the path; there is no pairing in a cycle.
            return {}, []
        end = leaves[0]
        candidates = walk(parents[end], parents, available, boundaries=True)
        if not candidates:
            return error("unmatchedEnd", f"End Loop {end} has no available Start Loop", end)
        closest = {
            candidate
            for candidate in candidates
            if all(other == candidate or candidate in descendants[other] for other in candidates)
        }
        if len(closest) != 1:
            return error(
                "ambiguousNesting",
                f"End Loop {end} can close unrelated Start Loops: {', '.join(sorted(candidates))}",
                end,
            )
        start = closest.pop()
        available.remove(start)
        remaining.remove(end)
        escapes = walk(children[start], children, remaining | terminal | {end}, boundaries=True)
        escapes.discard(end)
        if escapes:
            return error(
                "bodyEscape",
                f"Start Loop {start} reaches {', '.join(sorted(escapes))} without End Loop {end}",
                start,
            )
        matched[start] = end
    if available:
        return error(
            "unmatchedStart",
            f"Start Loops without End Loops: {', '.join(sorted(available))}",
            min(available),
        )
    result: dict[str, LoopPair] = {}
    for start, end in matched.items():
        body = walk(children[start], children, {end}) - {end}
        accumulate = graph.nodes[end].inputs.get("accumulate")
        if isinstance(accumulate, Link) and accumulate.node_id in body | {start}:
            return error(
                "accumulateFromBody",
                f"End Loop {end} accumulate depends on loop body node {accumulate.node_id}",
                end,
            )
        result[start] = LoopPair(end, tuple(sorted(body)))
    return result, []


def elaborate_graph(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
) -> tuple[dict[str, NodeSchema], list[Diagnostic]]:
    """One elaboration pass for the whole document (hazard H10: elaborate
    once, before all consumers). The returned map is THE effective interface
    for this document - validation resolves links against it, and the engine
    reuses the same map for cache keys and invocations instead of
    re-elaborating. Nodes with unknown types or invalid stored membership are
    absent from the map and reported as diagnostics.
    """
    effective: dict[str, NodeSchema] = {}
    diags: list[Diagnostic] = []
    for node_id, node in graph.nodes.items():
        if isinstance(node, RegionNode):
            continue  # regions have no schema; their interface is declared
        base_schema = schemas.get(node.node_type)
        if base_schema is None:
            diags.append(
                Diagnostic(
                    "error", "unknown-node-type", f"unknown node type: {node.node_type}", node_id
                )
            )
            continue
        try:
            effective[node_id] = elaborate(
                base_schema,
                node.inputs,
                node.output_members,
                node.slot_variants,
                linked=is_link,
                literal=literal_value,
            )
            selections: set[tuple[str, str]] = set()
            for spec in (*base_schema.inputs, *base_schema.outputs):
                if spec.type.kind == "record_field":
                    selections.add((spec.type.input_id, str(spec.type.index)))
            for record_id, field_id in sorted(selections):
                source = next(spec for spec in base_schema.inputs if spec.id == record_id)
                selector = next(spec for spec in base_schema.inputs if spec.id == field_id)
                value = literal_value(node.inputs.get(field_id, selector.default))
                problem = record_selection(source.type, value)[2]
                if problem is not None:
                    diags.append(
                        Diagnostic("warning", "record-field-removed", problem, node_id, field_id)
                    )
        except ElaborationError as exc:
            diags.append(Diagnostic("error", "elaboration-failed", str(exc), node_id))
    return effective, diags


@dataclass(frozen=True)
class _RegionData:
    """Everything validation derives once per region: the body's elaborated
    interfaces, nested region data, and the region's own output types."""

    body_effective: Mapping[str, NodeSchema]
    body_regions: Mapping[str, _RegionData]
    body_output_types: Mapping[str, Mapping[str, TypeExpr]]
    interface: Mapping[str, TypeExpr | None]
    """Region output id -> its type as seen from outside (``list<T>`` for
    gather, the port type for state). None when unresolvable (a body error
    reported elsewhere)."""


def _region_port_type(ports: Mapping[str, TypeExpr], output_id: str) -> TypeExpr | None:
    declared = ports.get(output_id)
    if declared is not None:
        return declared
    return REGION_INDEX_PORT_TYPE if output_id == REGION_INDEX_PORT_ID else None


def _body_output_type(region: RegionNode, data: _RegionData, source: Link) -> TypeExpr | None:
    """The type of a body output referenced by a region declaration."""
    if source.node_id == SEEDS_NODE_ID:
        return REGION_INDEX_PORT_TYPE if source.output_id in region.body.seed_fields else None
    if source.node_id == PORTS_NODE_ID:
        return _region_port_type(region.ports, source.output_id)
    nested = data.body_regions.get(source.node_id)
    if nested is not None:
        return nested.interface.get(source.output_id)
    resolved = data.body_output_types.get(source.node_id)
    if resolved is not None and source.output_id in resolved:
        return resolved[source.output_id]
    schema = data.body_effective.get(source.node_id)
    if schema is None:
        return None
    spec = schema.output(source.output_id)
    return None if spec is None else spec.type


def _body_output_exists(region: RegionNode, data: _RegionData, source: Link) -> bool:
    if source.node_id == SEEDS_NODE_ID:
        return source.output_id in region.body.seed_fields
    if source.node_id == PORTS_NODE_ID:
        return _region_port_type(region.ports, source.output_id) is not None
    nested = data.body_regions.get(source.node_id)
    if nested is not None:
        return source.output_id in nested.interface
    schema = data.body_effective.get(source.node_id)
    if schema is None:
        # Node exists but its type/elaboration failed: reported there, do
        # not pile a second diagnostic on the region declaration.
        return source.node_id in region.body.nodes
    return schema.output(source.output_id) is not None


def _prefixed(diag: Diagnostic, prefix: str) -> Diagnostic:
    if not prefix or diag.node_id is None:
        return diag
    return replace(diag, node_id=prefix + diag.node_id)


def _interface_pass(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    prefix: str,
    include_elab: bool,
) -> tuple[dict[str, NodeSchema], dict[str, _RegionData], list[Diagnostic]]:
    """Elaborate one graph level and derive every region's declared interface
    bottom-up, so sibling link checks can resolve region outputs. Body
    diagnostics carry hierarchical node ids (``region/bodyNode``)."""
    effective, elab_diags = elaborate_graph(graph, schemas)
    diags = [_prefixed(d, prefix) for d in elab_diags] if include_elab else []
    regions: dict[str, _RegionData] = {}
    for node_id, node in graph.nodes.items():
        if not isinstance(node, RegionNode):
            continue
        body_eff, body_regions, body_diags = _interface_pass(
            node.body, schemas, f"{prefix}{node_id}/", include_elab=True
        )
        diags.extend(body_diags)
        body_output_types = _resolve_linked_output_types(
            node.body, node.ports, body_eff, body_regions
        )
        data = _RegionData(body_eff, body_regions, body_output_types, {})
        interface: dict[str, TypeExpr | None] = {}
        for out_id, out in node.outputs.items():
            if out.mode == "state":
                interface[out_id] = node.ports.get(out_id)
            else:
                inner = _body_output_type(node, data, out.source)
                if inner is None:
                    interface[out_id] = None
                elif out.mode in ("flatten", "last"):
                    interface[out_id] = inner
                else:
                    interface[out_id] = TypeExpr.list_of(inner)
        regions[node_id] = replace(data, interface=interface)
    return effective, regions, diags


def _resolve_linked_output_types(
    graph: Graph,
    ports: Mapping[str, TypeExpr],
    effective: Mapping[str, NodeSchema],
    regions: Mapping[str, _RegionData],
    diagnostics: list[Diagnostic] | None = None,
    *,
    include_typed_literals: bool = False,
) -> dict[str, dict[str, TypeExpr]]:
    """Resolve generic node outputs from linked concrete input declarations,
    reporting nodes whose known input types bind one variable two ways."""
    resolved: dict[str, dict[str, TypeExpr]] = {}
    invalid_outputs: dict[str, Diagnostic] = {}
    conflicts: dict[str, Diagnostic] = {}

    def contains_variable(expr: TypeExpr) -> bool:
        if expr.kind == "variable" or (expr.kind == "record" and expr.template_id):
            return True
        return (expr.element is not None and contains_variable(expr.element)) or any(
            contains_variable(position) for position in expr.elements
        )

    def source_type(link: Link) -> TypeExpr | None:
        if link.node_id == SEEDS_NODE_ID:
            return REGION_INDEX_PORT_TYPE if link.output_id in graph.seed_fields else None
        if link.node_id == PORTS_NODE_ID:
            return _region_port_type(ports, link.output_id)
        nested = regions.get(link.node_id)
        if nested is not None:
            return nested.interface.get(link.output_id)
        node_outputs = resolved.get(link.node_id)
        if node_outputs is not None and link.output_id in node_outputs:
            return node_outputs[link.output_id]
        schema = effective.get(link.node_id)
        spec = None if schema is None else schema.output(link.output_id)
        return None if spec is None else spec.type

    for _ in range(len(graph.nodes)):
        changed = False
        for node_id, node in graph.nodes.items():
            if not isinstance(node, GraphNode):
                continue
            schema = effective.get(node_id)
            if schema is None:
                continue
            input_types: dict[str, str | TypeExpr] = {}
            all_generic_inputs_resolved = True
            for input_id, value in node.inputs.items():
                input_spec = schema.input(input_id)
                if input_spec is None or not contains_variable(input_spec.type):
                    continue
                if isinstance(value, TypedLiteral):
                    input_types[input_id] = value.type_id
                    all_generic_inputs_resolved &= include_typed_literals
                    continue
                if isinstance(value, AbsentInput):
                    continue
                linked_type = source_type(value) if isinstance(value, Link) else None
                runtime_type = None if linked_type is None else linked_type.runtime_type_id()
                if runtime_type is None or linked_type is None:
                    all_generic_inputs_resolved = False
                    continue
                input_types[input_id] = linked_type
            # The worker binds the same way and would fail this node only
            # after everything upstream ran, so a conflict among the types
            # already known rejects the graph.
            conflicts.pop(node_id, None)
            try:
                bindings = bind_type_variables(schema.inputs, input_types)
            except TypeVariableConflict as exc:
                conflicts[node_id] = Diagnostic(
                    "error",
                    "type-variable-conflict",
                    _conflict_message(schema, input_types, exc.variable),
                    node_id,
                    exc.input_id,
                )
                continue
            except TypeSolveError:
                continue
            if not all_generic_inputs_resolved:
                continue
            try:
                outputs = {
                    output.id: concrete
                    for output in schema.outputs
                    if (concrete := resolved_type_expr(output.type, bindings)) is not None
                }
            except TypeSolveError as exc:
                invalid_outputs[node_id] = Diagnostic(
                    "error", "output-type-invalid", str(exc), node_id
                )
                continue
            invalid_outputs.pop(node_id, None)
            if outputs and resolved.get(node_id) != outputs:
                resolved[node_id] = outputs
                changed = True
        if not changed:
            break
    if diagnostics is not None:
        diagnostics.extend(conflicts.values())
        diagnostics.extend(invalid_outputs.values())
    return resolved


def _conflict_message(
    schema: NodeSchema, input_types: Mapping[str, str | TypeExpr], variable: str
) -> str:
    """Each input that binds ``variable``, by its own label, with the type it brings."""
    brought: list[str] = []
    for spec in schema.inputs:
        if spec.id not in input_types:
            continue
        try:
            expression = bind_type_variables((spec,), {spec.id: input_types[spec.id]}).get(variable)
        except TypeSolveError:
            continue
        if expression is not None:
            label = spec.label if isinstance(spec.label, str) and spec.label else spec.id
            brought.append(f"{label.rsplit('.', 1)[-1]} is {expression.runtime_type_id()}")
    return "These inputs must be the same type: " + ", ".join(brought) + "."


def graph_output_types(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    ports: Mapping[str, TypeExpr] | None = None,
) -> dict[str, dict[str, TypeExpr]]:
    """Resolve output declarations, including linked template bindings and region ports."""
    effective, regions, _ = _interface_pass(graph, schemas, "", include_elab=False)
    resolved = _resolve_linked_output_types(
        graph, {} if ports is None else ports, effective, regions, include_typed_literals=True
    )
    return {
        node_id: {
            output.id: resolved.get(node_id, {}).get(output.id, output.type)
            for output in schema.outputs
        }
        for node_id, schema in effective.items()
    } | {
        node_id: {name: expr for name, expr in data.interface.items() if expr is not None}
        for node_id, data in regions.items()
    }


def region_interface(
    region: RegionNode, schemas: Mapping[str, NodeSchema]
) -> dict[str, TypeExpr | None]:
    """A region's declared output types as seen from the outer graph:
    ``list<T>`` for gather and compact outputs, the body type for last and
    flatten outputs, and the port type for state outputs. None for outputs
    whose body-side type cannot be resolved (a validation error the document
    already carries). The engine uses this for empty collections and absent
    synthesis; validation derives the same map internally, so the two can
    never disagree."""
    _, regions, _ = _interface_pass(Graph(nodes={"$": region}), schemas, "", include_elab=False)
    return dict(regions["$"].interface)


@dataclass(frozen=True)
class _Level:
    """One graph level's resolution context: the top document, or a region
    body (where ``ports`` supplies the reserved ``$region`` producer)."""

    graph: Graph
    schemas: Mapping[str, NodeSchema]
    effective: Mapping[str, NodeSchema]
    regions: Mapping[str, _RegionData]
    ports: Mapping[str, TypeExpr] | None
    prefix: str
    known_types: Container[str] | None
    output_types: Mapping[str, Mapping[str, TypeExpr]] = field(
        default_factory=dict[str, Mapping[str, TypeExpr]]
    )
    counts: ListCounts | None = None
    facts: DeclaredFacts | None = None


def _check_input_value(
    level: _Level,
    node_id: str,
    input_id: str,
    value: object,
    expected: TypeExpr | None,
    absent_policy: str,
    diags: list[Diagnostic],
    *,
    asset_stamp_required: bool = False,
    accepts_list: bool | str = False,
) -> None:
    """Every per-input check, shared by node inputs and region inputs:
    producer resolution, maybe-absent, cardinality (authoritative), advisory
    type compatibility, and literal shape rules."""
    where = level.prefix + node_id
    if isinstance(value, AbsentInput):
        # The run applies the input's absent policy; only 'fail' is known
        # to fail it already.
        if absent_policy == "fail":
            diags.append(
                Diagnostic(
                    "error",
                    "absent-input",
                    f"input '{input_id}' declares on_absent='fail' but its wire gives nothing"
                    + (f" ({value.reason})" if value.reason else ""),
                    where,
                    input_id,
                )
            )
        return
    if isinstance(value, Link):
        out_type: TypeExpr | None
        out_optional = False
        producer_desc = f"'{value.node_id}'"
        if value.node_id == SEEDS_NODE_ID:
            if value.output_id not in level.graph.seed_fields:
                diags.append(
                    Diagnostic(
                        "error",
                        "dangling-seed-field",
                        f"input '{input_id}' reads missing seed field '{value.output_id}'",
                        where,
                        input_id,
                    )
                )
                return
            out_type = REGION_INDEX_PORT_TYPE
        elif value.node_id == PORTS_NODE_ID and level.ports is not None:
            out_type = _region_port_type(level.ports, value.output_id)
            if out_type is None:
                diags.append(
                    Diagnostic(
                        "error",
                        "dangling-port",
                        f"input '{input_id}' reads undeclared region port '{value.output_id}'",
                        where,
                        input_id,
                    )
                )
                return
        else:
            producer = level.graph.nodes.get(value.node_id)
            if producer is None:
                diags.append(
                    Diagnostic(
                        "error",
                        "dangling-link",
                        f"input '{input_id}' links to missing node '{value.node_id}'",
                        where,
                        input_id,
                    )
                )
                return
            if isinstance(producer, RegionNode):
                interface = level.regions[value.node_id].interface
                if value.output_id not in interface:
                    diags.append(
                        Diagnostic(
                            "error",
                            "dangling-output",
                            f"input '{input_id}' links to missing output "
                            f"'{value.output_id}' of region '{value.node_id}'",
                            where,
                            input_id,
                        )
                    )
                    return
                out_type = interface[value.output_id]
            else:
                # Links resolve against the producer's ELABORATED outputs, so
                # dynamic members are ordinary link targets and a member the
                # document no longer stores is a document-time dangling-output
                # error - never a runtime surprise (hazard H10).
                producer_effective = level.effective.get(value.node_id)
                if producer_effective is None:
                    return  # producer unknown/failed; already reported there
                out = producer_effective.output(value.output_id)
                if out is None:
                    diags.append(
                        Diagnostic(
                            "error",
                            "dangling-output",
                            f"input '{input_id}' links to missing output "
                            f"'{value.output_id}' of {producer.node_type}",
                            where,
                            input_id,
                        )
                    )
                    return
                solved = level.output_types.get(value.node_id, {}).get(value.output_id, out.type)
                out_type = solved if contains_records(solved) else out.type
                out_optional = out.optional
                producer_desc = producer.node_type
        if expected is None:
            return  # consumer-side declaration problem, reported there
        # Maybe-absent (DESIGN 3.15): an optional output can carry no value
        # at runtime; feeding it into an input that declares on_absent='fail'
        # means this document can fail at runtime by design. Legal (the
        # consumer asked for loudness) but worth surfacing at document time.
        if out_optional and absent_policy == "fail":
            diags.append(
                Diagnostic(
                    "warning",
                    "maybe-absent",
                    f"input '{input_id}' declares on_absent='fail' but is "
                    f"driven by optional output '{value.output_id}' of "
                    f"{producer_desc}, which may produce no value at runtime",
                    where,
                    input_id,
                )
            )
        if out_type is None:
            return  # unresolvable producer type; its own error is reported
        if accepts_list and out_type.kind == "list" and expected.kind != "list":
            expected = TypeExpr.list_of(
                TypeExpr.concrete(accepts_list) if isinstance(accepts_list, str) else expected
            )
            runtime = out_type.runtime_type_id()
            if isinstance(accepts_list, str) and runtime is not None:
                if not expected.accepts_concrete(runtime):
                    diags.append(
                        Diagnostic(
                            "error",
                            "type-mismatch",
                            f"input '{input_id}' rejects {runtime}",
                            where,
                            input_id,
                        )
                    )
                return
        if problem := expected.record_connection_problem(out_type):
            diags.append(Diagnostic("error", "record-field-mismatch", problem, where, input_id))
            return
        if expected.kind == "record" and out_type.kind == "record":
            return
        # When the producer's runtime type is asset-shaped and the destination's
        # declared type matches a registered coercion plan (decode / lift /
        # merge), the engine coerces at input resolution - so both the
        # cardinality check and the advisory type check judge the COERCED
        # result, which fits by construction. Missing providers are errors
        # when a registry is at hand (mirrors typed-literal unknown-type).
        out_runtime = out_type.runtime_type_id()
        if out_runtime is not None and not expected.accepts_concrete(out_runtime):
            equivalence = (
                plan_type_equivalence(out_runtime, expected, level.known_types)
                if isinstance(level.known_types, TypeEquivalenceProvider)
                else None
            )
            if equivalence is not None:
                return
            coercion = plan_asset_coercion(out_runtime, expected)
            if coercion is not None:
                _check_coercion_providers(level, where, input_id, out_runtime, coercion, diags)
                return
        # Cardinality is structural, so a shape mismatch is an error
        # (DESIGN 3.13): a list<T> must never silently drive a scalar T
        # socket - that was v1's implicit repeated execution. The
        # diagnostics name the explicit fix.
        out_card = out_type.cardinality()
        in_card = expected.cardinality()
        if out_card != "unknown" and in_card != "unknown" and out_card != in_card:
            if out_card == "list":
                diags.append(
                    Diagnostic(
                        "error",
                        "list-into-scalar",
                        f"input '{input_id}' expects one value but is "
                        "wired to a list; repeat the node for each item "
                        "or choose one item explicitly",
                        where,
                        input_id,
                    )
                )
            else:
                diags.append(
                    Diagnostic(
                        "error",
                        "scalar-into-list",
                        f"input '{input_id}' expects a list but is "
                        "wired to one value; put the value in a list explicitly",
                        where,
                        input_id,
                    )
                )
            return
        # Type check: most mismatches stay advisory. COMBO is the one
        # hard type boundary; coercible asset sources returned above, so
        # reaching here means no accepted/coercible path exists.
        if out_runtime is not None and not expected.accepts_concrete(out_runtime):
            diags.append(
                Diagnostic(
                    ("error" if combo_type_mismatch_is_error(out_runtime, expected) else "warning"),
                    "type-mismatch",
                    f"input '{input_id}' expects {expected.kind}"
                    f"{list(expected.types)} but is driven by {out_runtime}",
                    where,
                    input_id,
                )
            )
        return
    if isinstance(value, TypedLiteral):
        if (
            accepts_list
            and expected is not None
            and expected.kind != "list"
            and parse_list_type_id(value.type_id) is not None
        ):
            expected = TypeExpr.list_of(
                TypeExpr.concrete(accepts_list) if isinstance(accepts_list, str) else expected
            )
        _check_typed_literal(level, node_id, input_id, value, expected, diags)
        return
    if expected is None:
        return
    if asset_stamp_required:
        diags.append(
            Diagnostic(
                "error",
                "unstamped-asset-widget-literal",
                f"input '{input_id}' has an asset widget on a scalar value "
                "type; its picked AssetRef literal must carry an "
                "asset<T> or list<asset<T>> type stamp",
                where,
                input_id,
            )
        )
        return
    # Current limitation: PLAIN literals are allowed only on inputs whose declared
    # type resolves to a runtime type id (concrete, or list of concrete),
    # because the engine wraps them with it. Literals into non-concrete
    # inputs carry their own stamp instead (TypedLiteral, above).
    if expected.runtime_type_id() is None:
        diags.append(
            Diagnostic(
                "error",
                "literal-on-nonconcrete",
                f"input '{input_id}' is {expected.kind}-typed; "
                "plain literals require a concrete-typed input "
                "(use a typed literal to stamp the type explicitly)",
                where,
                input_id,
            )
        )
    elif expected.cardinality() == "list" and not isinstance(value, list):
        diags.append(
            Diagnostic(
                "error",
                "literal-shape",
                f"input '{input_id}' expects a list literal, got {type(value).__name__}",
                where,
                input_id,
            )
        )
    else:
        _check_literal_type(cast(object, value), expected.runtime_type_id(), where, input_id, diags)


def _literal_type_matches(value: object, type_id: str) -> bool:
    element = parse_list_type_id(type_id)
    if element is not None:
        return isinstance(value, list) and all(
            _literal_type_matches(item, element) for item in cast(list[object], value)
        )
    if type_id == CORE_INT:
        return type(value) is int
    if type_id == CORE_FLOAT:
        return type(value) in (int, float)
    if type_id == CORE_BOOLEAN:
        return type(value) is bool
    if type_id == CORE_STRING:
        return type(value) is str
    if type_id == CORE_COMBO:
        return type(value) in (str, int, float, bool)
    # Custom codecs and asset decoding belong to their registered boundaries,
    # not document admission, which must not load models or resolve files.
    return True


def _check_literal_type(
    value: object,
    type_id: str | None,
    where: str,
    input_id: str,
    diags: list[Diagnostic],
) -> None:
    if type_id is not None and not _literal_type_matches(value, type_id):
        diags.append(
            Diagnostic(
                "error",
                "literal-type",
                f"input '{input_id}' literal does not match {type_id}",
                where,
                input_id,
            )
        )


def _check_coercion_providers(
    level: _Level,
    where: str,
    input_id: str,
    source: str,
    coercion: AssetCoercionPlan,
    diags: list[Diagnostic],
) -> None:
    """Provider availability for an asset coercion that structurally fits.

    Errors only when ``known_types`` is a real registry that can answer the
    question (TypeRegistry satisfies CoercionProviders); pure document
    tooling without one validates the plan structurally and stays silent,
    exactly like typed-literal atom checks without a registry."""
    if not isinstance(level.known_types, CoercionProviders):
        return
    for need in coercion.missing_providers(level.known_types):
        diags.append(
            Diagnostic(
                "error",
                "asset-coercion-unavailable",
                f"input '{input_id}' accepts {source} only through an asset "
                f"coercion that needs an unregistered provider: {need}",
                where,
                input_id,
            )
        )


def _check_typed_literal(
    level: _Level,
    node_id: str,
    input_id: str,
    typed: TypedLiteral,
    expected: TypeExpr | None,
    diags: list[Diagnostic],
) -> None:
    """A typed literal stamps its own runtime type id, so it is checked like
    a link from a producer of that type: the stamp's validity and cardinality
    are authoritative (errors), declared-type compatibility stays advisory
    (warning). A stamp on a runtime-resolvable input is redundant - the
    emission rule says
    frontends send plain literals there - and warns, keeping mixed-version
    behavior loud (a pre-form server treats the marker dict as a plain
    literal, which only passes silently on concrete inputs)."""
    where = level.prefix + node_id
    atom = TypeExpr.runtime_type_atom(typed.type_id)
    if atom is None:
        diags.append(
            Diagnostic(
                "error",
                "typed-literal-malformed",
                f"input '{input_id}' carries a typed literal with malformed "
                f"type id {typed.type_id!r} (expected an atom or "
                "list<...> of an atom)",
                where,
                input_id,
            )
        )
        return
    known = level.known_types is None or atom in level.known_types
    if not known:
        diags.append(
            Diagnostic(
                "error",
                "typed-literal-unknown-type",
                f"input '{input_id}' carries a typed literal stamped with "
                f"unregistered type '{atom}'",
                where,
                input_id,
            )
        )
    # The stamp gives the value a definite shape: a list<...> stamp on a
    # non-list JSON value can never wrap, so it is a document error even
    # before touching the destination type. An asset<...> stamp is one
    # AssetRef - scalar - whatever it decodes to.
    literal_value = typed.value
    is_list_stamp = TypeExpr.runtime_cardinality(typed.type_id) == "list"
    if is_list_stamp and not isinstance(typed.value, list):
        diags.append(
            Diagnostic(
                "error",
                "literal-shape",
                f"input '{input_id}' carries a typed literal stamped "
                f"{typed.type_id} but its value is "
                f"{type(typed.value).__name__}, not a list",
                where,
                input_id,
            )
        )
    else:
        _check_literal_type(literal_value, typed.type_id, where, input_id, diags)
    if expected is None:
        return  # consumer-side declaration problem, reported there
    # Asset coercion applies to stamped literals exactly as to links: an
    # asset<T> stamp into a T input coerces at input resolution, so the
    # redundancy warning, the cardinality error, and the advisory type
    # check below all judge the coerced result.
    accepted_as_is = expected.accepts_concrete(typed.type_id)
    equivalence = (
        plan_type_equivalence(typed.type_id, expected, level.known_types)
        if known and isinstance(level.known_types, TypeEquivalenceProvider)
        else None
    )
    coercion = (
        plan_asset_coercion(typed.type_id, expected)
        if known and not accepted_as_is and equivalence is None
        else None
    )
    if expected.runtime_type_id() is not None and accepted_as_is:
        # Redundant only when the plain form would wrap identically; a
        # coercible stamp (asset<T> into T) genuinely carries information.
        diags.append(
            Diagnostic(
                "warning",
                "typed-literal-on-concrete",
                f"input '{input_id}' resolves to a runtime type; the "
                "explicit stamp is redundant (emission rule: plain "
                "literals stay canonical on concrete inputs)",
                where,
                input_id,
            )
        )
    if coercion is not None:
        _check_coercion_providers(level, where, input_id, typed.type_id, coercion, diags)
        return
    if equivalence is not None:
        return
    if expected.runtime_type_id() != typed.type_id:
        _check_literal_type(literal_value, expected.runtime_type_id(), where, input_id, diags)
    # Cardinality is structural (DESIGN 3.13), mirroring the link path: the
    # stamp is definite, so a shape mismatch with a definite input is an
    # error, not a type warning.
    stamp_card = "list" if is_list_stamp else "scalar"
    in_card = expected.cardinality()
    if in_card != "unknown" and stamp_card != in_card:
        if stamp_card == "list":
            diags.append(
                Diagnostic(
                    "error",
                    "list-into-scalar",
                    f"input '{input_id}' expects one value but carries a "
                    f"typed literal stamped {typed.type_id}",
                    where,
                    input_id,
                )
            )
        else:
            diags.append(
                Diagnostic(
                    "error",
                    "scalar-into-list",
                    f"input '{input_id}' expects a list but carries a "
                    f"typed literal stamped {typed.type_id}",
                    where,
                    input_id,
                )
            )
        return
    # Type check, exactly as for links (skipped when the stamp is already an
    # error-level unknown). Most mismatches warn; COMBO is hard.
    if known and not expected.accepts_concrete(typed.type_id):
        diags.append(
            Diagnostic(
                ("error" if combo_type_mismatch_is_error(typed.type_id, expected) else "warning"),
                "type-mismatch",
                f"input '{input_id}' expects {expected.kind}"
                f"{list(expected.types)} but carries a typed literal "
                f"stamped {typed.type_id}",
                where,
                input_id,
            )
        )


def validate(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    targets: Sequence[str],
    effective: Mapping[str, NodeSchema] | None = None,
    known_types: Container[str] | None = None,
    ports: Mapping[str, TypeExpr] | None = None,
    loop_pairs: Mapping[str, LoopPair] | None = None,
) -> list[Diagnostic]:
    """Structural validation over the elaborated document.

    Pass the map from elaborate_graph() to guarantee validation and execution
    see the same interfaces; when omitted, it is computed here (and its
    diagnostics included). Full-document validity is required: errors
    anywhere in the document fail the run, even on branches the targets do
    not reach - dangling dynamic members are document bugs, not latent state.

    ``known_types`` is the registered type-atom vocabulary (the engine
    passes its registry, which is a Container of atoms). When supplied,
    typed-literal stamps naming an unregistered atom are errors; when
    omitted (pure document tooling with no registry at hand), stamp checks
    stay syntactic.

    Region bodies validate recursively; their diagnostics carry hierarchical
    node ids (``region/bodyNode``, nested as ``outer/inner/node``).
    ``ports`` supplies the enclosing region interface when validating a
    runtime-expanded body independently of its containing document.
    """
    top_effective, regions, diags = _interface_pass(
        graph, schemas, "", include_elab=effective is None
    )
    if effective is not None:
        top_effective = dict(effective)

    for target in targets:
        if target not in graph.nodes:
            diags.append(
                Diagnostic("error", "unknown-target", f"target node does not exist: {target}")
            )

    level = _Level(
        graph,
        schemas,
        top_effective,
        regions,
        ports=ports,
        prefix="",
        known_types=known_types,
    )
    _validate_level(level, diags)
    if not any(diag.code == "cycle" for diag in diags):
        _, loop_diags = validate_loops(graph, targets, loop_pairs)
        diags.extend(loop_diags)
    return diags


def _validate_level(level: _Level, diags: list[Diagnostic]) -> None:
    origins: set[tuple[str, str]] = set()
    for key, source in level.graph.seed_fields.items():
        schema = level.schemas.get(source.node_type)
        try:
            spec = None if schema is None else source.input(schema)
        except ElaborationError:
            spec = None
        node = level.graph.nodes.get(source.node_id)
        actual_schema = level.effective.get(source.node_id)
        actual_spec = None if actual_schema is None else actual_schema.input(source.input_id)
        origin = (source.node_id, source.input_id)
        if (
            not key
            or not source.node_id
            or source.node_id in (PORTS_NODE_ID, SEEDS_NODE_ID)
            or any(ch in source.node_id for ch in NODE_ID_FORBIDDEN_CHARS)
            or origin in origins
            or spec is None
            or not spec.seed
            or type(source.value) is not int
            or (
                node is not None
                and (
                    not isinstance(node, GraphNode)
                    or node.node_type != source.node_type
                    or node.inputs.get(source.input_id) != Link(SEEDS_NODE_ID, key)
                    or actual_spec is None
                    or not actual_spec.seed
                    or actual_spec.widget != spec.widget
                )
            )
        ):
            diags.append(
                Diagnostic(
                    "error",
                    "seed-field",
                    f"seed field '{key}' must bind one declared seed origin and its source input",
                    level.prefix + source.node_id,
                    source.input_id,
                )
            )
        origins.add(origin)
    output_diagnostics: list[Diagnostic] = []
    output_types = _resolve_linked_output_types(
        level.graph, level.ports or {}, level.effective, level.regions, output_diagnostics
    )
    level = replace(
        level,
        output_types=output_types,
        counts=level.counts or ListCounts(level.graph, level.schemas),
        facts=level.facts or DeclaredFacts(level.graph, level.schemas),
    )
    diags.extend(_prefixed(diag, level.prefix) for diag in output_diagnostics)
    for reserved in (PORTS_NODE_ID, SEEDS_NODE_ID):
        if reserved not in level.graph.nodes:
            continue
        diags.append(
            Diagnostic(
                "error",
                "reserved-node-id",
                f"'{reserved}' is reserved for engine-owned field references",
                level.prefix + reserved,
            )
        )
    for node_id in level.graph.nodes:
        # The iteration-id/diagnostic-path grammar is closed (DESIGN 3.13):
        # prefixed ids like "r[3]/node" parse back to document node ids
        # mechanically ONLY because '/', '[' and ']' can never appear in a
        # node id, at any nesting level. Same closure move as '<'/'>' in
        # type atoms and the $region reservation.
        if not node_id or any(ch in node_id for ch in NODE_ID_FORBIDDEN_CHARS):
            diags.append(
                Diagnostic(
                    "error",
                    "invalid-node-id",
                    f"node ids must be non-empty and may not contain '/', '[' or ']': {node_id!r}",
                    level.prefix + node_id,
                )
            )
    for node_id, node in level.graph.nodes.items():
        if isinstance(node, RegionNode):
            _validate_region(level, node_id, node, diags)
        else:
            _validate_graph_node(level, node_id, node, diags)
    cycle = find_cycle(level.graph)
    if cycle:
        diags.append(
            Diagnostic(
                "error",
                "cycle",
                "graph contains a cycle: " + " -> ".join(level.prefix + n for n in cycle),
            )
        )


def _validate_region(
    level: _Level, node_id: str, region: RegionNode, diags: list[Diagnostic]
) -> None:
    where = level.prefix + node_id
    data = level.regions[node_id]

    def shape_error(message: str, input_id: str | None = None, code: str = "region-shape") -> None:
        diags.append(Diagnostic("error", code, message, where, input_id))

    if region.kind not in ("map", "fold", "while", "repeat"):
        diags.append(
            Diagnostic(
                "error",
                "unknown-region-kind",
                f"unknown region kind {region.kind!r}; expected map, fold, while, or repeat",
                where,
            )
        )
    if region.binding not in ("zip", "cross", "broadcast"):
        diags.append(
            Diagnostic(
                "error",
                "unknown-binding-mode",
                f"unknown binding mode {region.binding!r}; expected zip, cross, or broadcast",
                where,
            )
        )
    if region.cache_policy not in ("reuse", "rerun"):
        diags.append(
            Diagnostic(
                "error",
                "unknown-cache-policy",
                f"unknown cache policy {region.cache_policy!r}; expected reuse or rerun",
                where,
            )
        )
    for out_id, out in region.outputs.items():
        if out.mode not in ("gather", "compact", "state", "flatten", "last"):
            diags.append(
                Diagnostic(
                    "error",
                    "unknown-output-mode",
                    f"region output '{out_id}' has unknown mode {out.mode!r}; "
                    "expected gather, compact, state, flatten, or last",
                    where,
                    out_id,
                )
            )

    for input_id in region.inputs:
        if input_id not in region.ports:
            diags.append(
                Diagnostic(
                    "error",
                    "undeclared-port",
                    f"region input '{input_id}' has no declared port type",
                    where,
                    input_id,
                )
            )
    for port in (*region.element_ports, *region.state_ports):
        if port not in region.ports:
            diags.append(
                Diagnostic(
                    "error",
                    "undeclared-port",
                    f"port '{port}' has no declared port type",
                    where,
                    port,
                )
            )
        if port not in region.inputs:
            diags.append(
                Diagnostic(
                    "error",
                    "missing-input",
                    f"region requires input '{port}'",
                    where,
                    port,
                )
            )
    overlap = set(region.element_ports) & set(region.state_ports)
    for port in sorted(overlap):
        shape_error(f"port '{port}' cannot be both an element and a state port", port)

    if region.kind == "map":
        if not region.element_ports:
            shape_error("map region requires at least one element port")
        if region.state_ports:
            shape_error("map region declares state ports; use a fold region")
        if region.continue_source is not None:
            shape_error("map region declares a continue source; use a while region")
    elif region.kind == "fold":
        if not region.element_ports:
            shape_error("fold region requires at least one element port")
        if region.continue_source is not None:
            shape_error("fold region declares a continue source; use a while region")
    elif region.kind == "while":
        if region.element_ports:
            shape_error(
                "while region binds no element ports; feed data through state or broadcast ports"
            )
        if not region.state_ports:
            shape_error("while region requires at least one state port")
        if region.continue_source is None:
            shape_error("while region requires a continue source")
        if region.max_iterations is None:
            shape_error("while region requires max_iterations (no infinite graphs)")
        if region.binding in ("cross", "broadcast"):
            shape_error(f"while region has no element bindings to {region.binding}")
    elif region.kind == "repeat":
        if not region.element_ports and region.count_port is None:
            shape_error("Repeat needs a number of times or each-item lists.", code="limit-missing")
        if region.continue_source is not None:
            shape_error("repeat region uses until_source, not continue_source")
        if region.max_iterations is not None:
            shape_error("Repeat uses its number of times or list length, not a second limit.")
        if region.count_port is not None:
            port = region.count_port
            if region.ports.get(port) != TypeExpr.concrete(CORE_INT):
                shape_error("count port must be declared INT", port)
            if port not in region.inputs:
                shape_error("count port requires an input", port)
            if port in (*region.element_ports, *region.state_ports):
                shape_error("count port cannot be an element or state port", port)
            if region.element_ports:
                shape_error("repeat uses either a count or element lists, not both", port)
            raw_count = region.inputs.get(port)
            if not isinstance(raw_count, Link | AbsentInput):
                count = literal_value(raw_count)
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    shape_error(
                        "The number of times must be a nonnegative whole number.", port, "bad-count"
                    )
                elif count == 0 and region.until_source is not None:
                    shape_error("Until needs a number of times of at least 1.", port, "bad-count")
    if region.kind != "repeat" and (
        region.count_port is not None or region.until_source is not None
    ):
        shape_error("count and until are only supported by repeat regions")
    if region.max_iterations is not None and region.max_iterations < 1:
        shape_error("max_iterations must be >= 1")

    if region.binding == "zip":
        lengths = {
            port: len(cast(list[object], value))
            for port in region.element_ports
            if isinstance(value := literal_value(region.inputs.get(port)), list)
        }
        if len(set(lengths.values())) > 1:
            shape_error("zip binding requires equal-length element lists")

    if not region.outputs and not output_node_targets(region.body, level.schemas):
        shape_error("region declares no outputs, so nothing in it can execute")
    state_output_keys = {out_id for out_id, out in region.outputs.items() if out.mode == "state"}
    for port in region.state_ports:
        if port not in state_output_keys:
            diags.append(
                Diagnostic(
                    "error",
                    "state-chain",
                    f"state port '{port}' needs a state-mode output of the "
                    "same id naming the body output that carries it forward",
                    where,
                    port,
                )
            )
    for out_id in sorted(state_output_keys - set(region.state_ports)):
        diags.append(
            Diagnostic(
                "error",
                "state-chain",
                f"state-mode output '{out_id}' does not correspond to a declared state port",
                where,
                out_id,
            )
        )

    for out_id, out in region.outputs.items():
        if not _body_output_exists(region, data, out.source):
            diags.append(
                Diagnostic(
                    "error",
                    "dangling-output",
                    f"region output '{out_id}' references missing body "
                    f"output '{out.source.node_id}/{out.source.output_id}'",
                    where,
                    out_id,
                )
            )
            continue
        src_type = _body_output_type(region, data, out.source)
        if src_type is None:
            continue  # body-side problem, reported there
        if out.mode in ("gather", "compact", "last"):
            # Gather constructs a typed list and last constructs typed absence
            # for zero iterations, so the body type must be runtime-resolvable.
            if src_type.runtime_type_id() is None:
                mode_name = (
                    "compact gather"
                    if out.mode == "compact"
                    else "last"
                    if out.mode == "last"
                    else "gather"
                )
                diags.append(
                    Diagnostic(
                        "error",
                        "gather-nonconcrete",
                        f"region output '{out_id}' uses {mode_name} on a "
                        f"{src_type.kind}-typed body output; {mode_name} requires "
                        "a concrete (runtime-resolvable) type",
                        where,
                        out_id,
                    )
                )
        elif out.mode == "flatten":
            if src_type.cardinality() != "list":
                diags.append(
                    Diagnostic(
                        "error",
                        "flatten-non-list",
                        f"region output '{out_id}' flattens a scalar body output; "
                        "flatten requires a list-typed body output",
                        where,
                        out_id,
                    )
                )
            elif src_type.runtime_type_id() is None:
                diags.append(
                    Diagnostic(
                        "error",
                        "flatten-nonconcrete",
                        f"region output '{out_id}' flattens a non-runtime-resolvable list type",
                        where,
                        out_id,
                    )
                )
        elif out.mode == "state":
            port_type = region.ports.get(out_id)
            src_runtime = src_type.runtime_type_id()
            if port_type is not None:
                if problem := port_type.record_connection_problem(src_type):
                    diags.append(
                        Diagnostic("error", "record-field-mismatch", problem, where, out_id)
                    )
                    continue
                if port_type.kind == src_type.kind == "record":
                    continue
            if (
                port_type is not None
                and src_runtime is not None
                and not port_type.accepts_concrete(src_runtime)
            ):
                diags.append(
                    Diagnostic(
                        (
                            "error"
                            if combo_type_mismatch_is_error(src_runtime, port_type)
                            else "warning"
                        ),
                        "type-mismatch",
                        f"state port '{out_id}' expects {port_type.kind}"
                        f"{list(port_type.types)} but its chain produces "
                        f"{src_runtime}",
                        where,
                        out_id,
                    )
                )

    condition_source = region.until_source or region.continue_source
    condition_name = "until" if region.until_source is not None else "continue"
    if condition_source is not None:
        if not _body_output_exists(region, data, condition_source):
            diags.append(
                Diagnostic(
                    "error",
                    "dangling-output",
                    f"{condition_name} source references missing body output "
                    f"'{condition_source.node_id}/{condition_source.output_id}'",
                    where,
                )
            )
        else:
            cont_type = _body_output_type(region, data, condition_source)
            cont_runtime = None if cont_type is None else cont_type.runtime_type_id()
            if cont_runtime is not None and cont_runtime != CORE_BOOLEAN:
                expected_boolean = TypeExpr.concrete(CORE_BOOLEAN)
                diags.append(
                    Diagnostic(
                        (
                            "error"
                            if combo_type_mismatch_is_error(cont_runtime, expected_boolean)
                            else "warning"
                        ),
                        "type-mismatch",
                        f"{condition_name} source produces {cont_runtime}, expected BOOLEAN",
                        where,
                    )
                )

    for input_id, value in region.inputs.items():
        port_type = region.ports.get(input_id)
        expected = (
            None
            if port_type is None
            else TypeExpr.list_of(port_type)
            if input_id in region.element_ports
            else port_type
        )
        # Region inputs behave like required skip-policy inputs (an absent
        # arriving at any region input skips the whole region), so no
        # maybe-absent warning applies.
        _check_input_value(level, node_id, input_id, value, expected, "skip", diags)

    body_level = _Level(
        graph=region.body,
        schemas=level.schemas,
        effective=data.body_effective,
        regions=data.body_regions,
        ports=region.ports,
        prefix=f"{level.prefix}{node_id}/",
        known_types=level.known_types,
        counts=level.counts,
        facts=level.facts,
    )
    _validate_level(body_level, diags)
    if not find_cycle(region.body):
        targets = [output.source.node_id for output in region.outputs.values()]
        targets.extend(output_node_targets(region.body, level.schemas))
        if region.continue_source is not None:
            targets.append(region.continue_source.node_id)
        if region.until_source is not None:
            targets.append(region.until_source.node_id)
        _, loop_diags = validate_loops(region.body, targets)
        diags.extend(
            replace(diag, node_id=body_level.prefix + diag.node_id)
            if diag.node_id is not None
            else diag
            for diag in loop_diags
        )


def _validate_graph_node(
    level: _Level, node_id: str, node: GraphNode, diags: list[Diagnostic]
) -> None:
    where = level.prefix + node_id
    base_schema = level.schemas.get(node.node_type)
    if base_schema is None:
        return  # elaborate_graph reported unknown-node-type

    schema = level.effective.get(node_id)
    if schema is None:
        return  # elaboration failed; elaborate_graph reported it

    for input_id, value in node.inputs.items():
        spec = schema.input(input_id)
        if spec is None:
            diags.append(
                Diagnostic(
                    "error",
                    "unknown-input",
                    f"{node.node_type} has no input '{input_id}'",
                    where,
                    input_id,
                )
            )
            continue
        if spec.secret:
            if not isinstance(value, str) or SECRET_NAME_PATTERN.fullmatch(value) is None:
                diags.append(
                    Diagnostic(
                        "error",
                        "invalid-secret-name",
                        "A secret input accepts only a credential name, never a wire or value",
                        where,
                        input_id,
                    )
                )
            continue
        _check_input_value(
            level,
            node_id,
            input_id,
            value,
            spec.type
            if isinstance(value, (Link, TypedLiteral, AbsentInput))
            else spec.file_literal_type(),
            spec.absent_policy(),
            diags,
            accepts_list=spec.accepts_list,
            asset_stamp_required=(
                (
                    (
                        isinstance(spec.widget, AssetWidget)
                        and not (
                            (spec.widget.selection or spec.widget.place) and isinstance(value, str)
                        )
                    )
                    or (
                        isinstance(spec.widget, WidgetRepresentations)
                        and all(
                            isinstance(representation.widget, AssetWidget)
                            and not (
                                (representation.widget.selection or representation.widget.place)
                                and isinstance(value, str)
                            )
                            for representation in spec.widget.representations
                        )
                    )
                )
                and spec.type.kind == "concrete"
                and spec.type != TypeExpr.concrete(ASSET_TYPE)
            ),
        )

    for spec in schema.inputs:
        label = spec.label if isinstance(spec.label, str) else ""
        if spec.required and spec.default is None and spec.id not in node.inputs:
            diags.append(
                Diagnostic(
                    "error",
                    "missing-input",
                    f"Missing required input: {label}."
                    if label
                    else f"{node.node_type} requires input '{spec.id}'",
                    where,
                    spec.id,
                )
            )

    # Without an explicit severity, a fix leaves the run eligible as before.
    counts = level.counts
    assert counts is not None
    facts = level.facts
    assert facts is not None
    for rule in failed_rules(
        base_schema,
        node.inputs,
        node.output_members,
        node.slot_variants,
        linked=is_link,
        literal=literal_value,
        list_count_of=lambda port: counts.input(f"{level.prefix}{node_id}", port),
        linked_list_of=lambda port: counts.linked_list(f"{level.prefix}{node_id}", port),
        declared_fact_of=lambda port, name: facts.input(f"{level.prefix}{node_id}", port, name),
    ):
        diags.append(
            Diagnostic(
                rule.severity or ("warning" if rule.fix else "error"),
                "rule-failed",
                f"{node.node_type}: {rule.message}",
                where,
            )
        )


def has_errors(diags: Sequence[Diagnostic]) -> bool:
    return any(d.severity == "error" for d in diags)
