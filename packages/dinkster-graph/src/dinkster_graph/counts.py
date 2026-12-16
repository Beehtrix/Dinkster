"""Known workflow list counts, without execution or held run/file estimates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from math import prod
from typing import cast

from dinkster_schema import NodeSchema, OutputListCount, TypeExpr
from dinkster_schema.automatic import work_out_automatic
from dinkster_schema.body import Choice, Count, Formula, Group, scope_rows
from dinkster_schema.flatten import (
    Flattened,
    FlattenError,
    InputSite,
    OutputSite,
    flatten_body,
    site_evaluator,
)
from dinkster_schema.formula import UNKNOWN, FormulaRefused

from .model import (
    PORTS_NODE_ID,
    REGION_INDEX_PORT_ID,
    REGION_INDEX_PORT_TYPE,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    TypedLiteral,
    is_link,
    literal_value,
)


class _CountDependency(Exception):
    def __init__(self, key: tuple[str, str, str]) -> None:
        self.key = key


def _authored_inputs(node: GraphNode, flat: Flattened) -> dict[str, object]:
    declared_automatic = {site.input.id for site in flat.sites if site.input.automatic is not None}
    stored = dict(node.inputs)
    for key in node.automatic_inputs:
        if key in declared_automatic:
            stored.pop(key, None)
        else:
            # A replacement can copy a run value to a non-automatic field.
            stored[key] = UNKNOWN
    return stored


class ListCounts:
    def __init__(
        self,
        graph: Graph,
        schemas: Mapping[str, NodeSchema],
        *,
        on_input_read: Callable[[str, str], None] | None = None,
        parent: ListCounts | None = None,
        region_id: str = "",
    ) -> None:
        self.graph = graph
        self.schemas = schemas
        self.on_input_read = on_input_read
        self.parent = parent
        self.region_id = region_id
        # Whole-node flattening must not report unrelated membership dependencies.
        if on_input_read is None:
            self.structure_counts = self
        elif parent is None:
            self.structure_counts = ListCounts(graph, schemas)
        else:
            region = cast("RegionNode", parent.graph.nodes[region_id])
            self.structure_counts = parent.structure_counts._child(region_id, region)
        self.children: dict[str, ListCounts] = {}
        self.flat: dict[str, Flattened | None] = {}
        self.reading: set[tuple[str, str, str]] = set()
        self.counts: dict[tuple[str, str, str], int | None] = {}

    @cached_property
    def output_types(self) -> dict[str, dict[str, TypeExpr]]:
        from .validate import graph_output_types

        region = None if self.parent is None else self.parent.graph.nodes[self.region_id]
        types = graph_output_types(
            self.graph, self.schemas, region.ports if isinstance(region, RegionNode) else None
        )
        if isinstance(region, RegionNode):
            ports = dict(region.ports)
            ports.setdefault(REGION_INDEX_PORT_ID, REGION_INDEX_PORT_TYPE)
            types[PORTS_NODE_ID] = ports
        return types

    def _child(self, node_id: str, node: RegionNode) -> ListCounts:
        if node_id not in self.children:

            def read(child: str, port: str) -> None:
                if self.on_input_read is not None:
                    self.on_input_read(f"{node_id}/{child}", port)

            self.children[node_id] = ListCounts(
                node.body,
                self.schemas,
                on_input_read=None if self.on_input_read is None else read,
                parent=self,
                region_id=node_id,
            )
        return self.children[node_id]

    def _flat(self, node_id: str, node: GraphNode) -> Flattened | None:
        if node_id not in self.flat:
            schema = self.schemas.get(node.node_type)
            self.flat[node_id] = None
            if schema is not None:
                try:
                    flat = flatten_body(
                        schema.body or schema.inputs,
                        node.inputs,
                        node.output_members,
                        node.slot_variants,
                        tables=schema.tables,
                        derived=schema.derived,
                        linked=is_link,
                        literal=literal_value,
                    )
                    self.flat[node_id] = flat
                    outcomes = work_out_automatic(
                        schema.body or schema.inputs,
                        _authored_inputs(node, flat),
                        node.output_members,
                        node.slot_variants,
                        tables=schema.tables,
                        derived=schema.derived,
                        linked=is_link,
                        literal=literal_value,
                        list_count_of=lambda path: self.structure_counts.input(node_id, path),
                        linked_list_of=lambda path: self.structure_counts.linked_list(
                            node_id, path
                        ),
                        known_only=True,
                    )
                    # Keep the declared inputs available while group counts read
                    # this same node's incoming wires.
                    self.flat[node_id] = flatten_body(
                        schema.body or schema.inputs,
                        node.inputs,
                        node.output_members,
                        node.slot_variants,
                        tables=schema.tables,
                        derived=schema.derived,
                        linked=is_link,
                        literal=literal_value,
                        in_use={
                            key: outcome.value if outcome.worked_out else UNKNOWN
                            for key, outcome in outcomes.items()
                        },
                        list_count_of=lambda path: self.structure_counts.input(node_id, path),
                        linked_list_of=lambda path: self.structure_counts.linked_list(
                            node_id, path
                        ),
                    )
                except FlattenError:
                    self.flat[node_id] = None
                except _CountDependency:
                    del self.flat[node_id]
                    raise
        return self.flat[node_id]

    def linked_list(self, path: str, input_id: str) -> bool | None:
        """The source wire's outer shape, without reading its value or count."""
        node_id, separator, rest = path.partition("/")
        node = self.graph.nodes.get(node_id)
        if separator:
            return (
                self._child(node_id, node).linked_list(rest, input_id)
                if isinstance(node, RegionNode)
                else None
            )
        if not isinstance(node, (GraphNode, RegionNode)):
            return None
        value = node.inputs.get(input_id)
        if not isinstance(value, Link):
            return False
        expr = self.output_types.get(value.node_id, {}).get(value.output_id)
        cardinality = "unknown" if expr is None else expr.cardinality()
        return None if cardinality == "unknown" else cardinality == "list"

    def input(self, path: str, input_id: str) -> int | None:
        node_id, separator, rest = path.partition("/")
        node = self.graph.nodes.get(node_id)
        if separator:
            if not isinstance(node, RegionNode):
                return None
            return self._child(node_id, node).input(rest, input_id)
        if isinstance(node, RegionNode):
            port = node.ports.get(input_id)
            if port is None or input_id not in node.element_ports and port.cardinality() != "list":
                return None
            return self._count(node_id, "input", input_id)
        if not isinstance(node, GraphNode) or (flat := self._flat(node_id, node)) is None:
            return None
        spec = next((item for item in flat.inputs if item.id == input_id), None)
        if spec is None:
            return None
        cardinality = spec.type.cardinality()
        if cardinality == "unknown":
            value = node.inputs.get(input_id)
            if isinstance(value, Link):
                expr = self.output_types.get(value.node_id, {}).get(value.output_id)
                cardinality = "unknown" if expr is None else expr.cardinality()
            elif isinstance(value, TypedLiteral):
                cardinality = TypeExpr.runtime_cardinality(value.type_id)
        if cardinality != "list":
            return None
        return self._count(node_id, "input", input_id)

    def _count(self, node_id: str, side: str, port: str) -> int | None:
        if self.parent is not None:
            return self.parent._count(f"{self.region_id}/{node_id}", side, port)
        key = (node_id, side, port)
        if key in self.counts:
            return self.counts[key]
        if key in self.reading:
            return None
        if self.reading:
            raise _CountDependency(key)
        pending = [key]
        try:
            while pending:
                current = pending[-1]
                self.reading.add(current)
                try:
                    count = self._read(*current)
                except _CountDependency as dependency:
                    pending.append(dependency.key)
                    continue
                self.counts[current] = (
                    count if type(count) is int and 0 <= count <= 2**53 - 1 else None
                )
                if current[1] == "input":
                    # Membership flattened while this input was pending used
                    # its fallback; rebuild it with the settled count.
                    owner = self
                    path = current[0].split("/")
                    for region_id in path[:-1]:
                        owner = owner.children[region_id]
                    owner.flat.pop(path[-1], None)
                pending.pop()
                self.reading.remove(current)
            return self.counts[key]
        finally:
            self.reading.clear()

    def _read(self, node_id: str, side: str, port: str) -> int | None:
        node_id, separator, rest = node_id.partition("/")
        node = self.graph.nodes.get(node_id)
        if separator:
            return (
                self._child(node_id, node)._read(rest, side, port)
                if isinstance(node, RegionNode)
                else None
            )
        if node_id == PORTS_NODE_ID and self.parent is not None:
            region = cast("RegionNode", self.parent.graph.nodes[self.region_id])
            if port in region.state_ports:
                return None
            expr = self.output_types.get(PORTS_NODE_ID, {}).get(port)
            if expr is not None and expr.cardinality() == "scalar":
                return 1
            if port in region.element_ports:
                return None
            return self.parent.input(self.region_id, port)
        if isinstance(node, RegionNode):
            if side == "input":
                value = node.inputs.get(port)
                if self.on_input_read is not None:
                    self.on_input_read(node_id, port)
                if isinstance(value, Link):
                    return self._count(value.node_id, "output", value.output_id)
                value = literal_value(value)
                return (
                    len(cast("Sequence[object]", value))
                    if isinstance(value, (list, tuple))
                    else None
                )
            return self._region_output(node_id, node, port)
        if not isinstance(node, GraphNode):
            return None
        if self.on_input_read is not None and (schema := self.schemas.get(node.node_type)):
            evaluator = site_evaluator(
                node.inputs,
                node.output_members,
                node.slot_variants,
                {},
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                in_use={},
            )
            for dependency in evaluator.port_dependencies(schema.body or schema.inputs, port):
                self.on_input_read(node_id, dependency)
                self.input(node_id, dependency)
        flat = self._flat(node_id, node)
        if flat is None:
            return None
        if side == "input":
            spec = next((item for item in flat.inputs if item.id == port), None)
            if spec is None:
                return None
            site = next(site for site in flat.sites if site.input.id == port)
            if not self._membership_known(node_id, node, flat, port, site):
                return None
            if self.on_input_read is not None:
                self.on_input_read(node_id, port)
            value = node.inputs.get(port, spec.default)
            if isinstance(value, Link):
                return self._count(value.node_id, "output", value.output_id)
            if is_link(value) or (port not in node.inputs and spec.automatic is not None):
                return None
            cardinality = (
                TypeExpr.runtime_cardinality(value.type_id)
                if isinstance(value, TypedLiteral)
                else spec.type.cardinality()
            )
            value = literal_value(value)
            if value is None:
                return None
            if cardinality == "list" or spec.accepts_list and isinstance(value, (list, tuple)):
                return (
                    len(cast("Sequence[object]", value))
                    if isinstance(value, (list, tuple))
                    else None
                )
            return 1 if cardinality == "scalar" else None
        output = next((item for item in flat.outputs if item.id == port), None)
        if output is None or output.optional:
            return None
        site = next(site for site in flat.output_sites if site.output.id == port)
        if not self._membership_known(node_id, node, flat, port, site):
            return None
        expr = self.output_types.get(node_id, {}).get(port, output.type)
        if expr.cardinality() == "scalar":
            return 1
        if expr.cardinality() != "list":
            return None
        source = output.list_count
        if type(source) is int:
            return source
        if isinstance(source, OutputListCount):
            if source.group is None:
                return self.input(node_id, source.input)
            schema = self.schemas[node.node_type]
            group = next(
                (
                    row
                    for row in scope_rows(schema.body)
                    if isinstance(row, Group) and row.id == source.group
                ),
                None,
            )
            if group is None:
                return None
            if isinstance(group.grows, Count):
                size = self._formula(node_id, node, flat, port, group.grows.formula)
                if type(size) is not int or size < 0:
                    return None
            members = dict(flat.members).get(source.group, ())
            total = 0
            for member in members:
                path = f"{source.group}.{member}" + (
                    f".{source.input}" if group.value is None else ""
                )
                spec = next((item for item in flat.inputs if item.id == path), None)
                if (
                    spec is not None
                    and not spec.required
                    and path not in node.inputs
                    and spec.default is None
                ):
                    continue
                count = self._count(node_id, "input", path)
                if count is None:
                    return None
                total += count
            return total if len(members) >= group.min_members else None
        if isinstance(source, Formula):
            value = self._formula(node_id, node, flat, port, source)
            return value if type(value) is int else None
        return None

    def _membership_known(
        self,
        node_id: str,
        node: GraphNode,
        flat: Flattened,
        port: str,
        site: InputSite | OutputSite,
    ) -> bool:
        for index, frame in enumerate(site.frames[:-1]):
            for row in scope_rows(frame.rows):
                if not isinstance(row, (Group, Choice)):
                    continue
                path = frame.prefix + row.id
                if not port.startswith(path + "."):
                    continue
                ancestor = replace(site, frames=site.frames[: index + 1])
                if isinstance(row, Group) and isinstance(row.grows, Count):
                    size = self._formula(node_id, node, flat, port, row.grows.formula, ancestor)
                    position = site.frames[index + 1].index
                    if type(size) is not int or position is None or position >= size:
                        return False
                elif isinstance(row, Choice) and row.leader is not None:
                    chosen = self._formula(node_id, node, flat, port, row.leader, ancestor)
                    if not isinstance(chosen, str) or chosen != dict(flat.choices).get(path):
                        return False
        return True

    def _region_output(self, node_id: str, node: RegionNode, port: str) -> int | None:
        output = node.outputs.get(port)
        if output is None or not node.element_ports:
            return None
        lengths = [self.input(node_id, key) for key in node.element_ports]
        if any(length is None for length in lengths):
            return None
        counts = cast("list[int]", lengths)
        if node.binding == "zip":
            if len(set(counts)) != 1:
                return None
            iterations = counts[0]
        elif node.binding == "cross":
            iterations = prod(counts)
        else:
            iterations = max(counts)
            if iterations and 0 in counts:
                return None
        if output.mode in ("gather", "compact", "flatten") and iterations == 0:
            return 0
        if (
            node.until_source is not None
            and iterations > 1
            and output.mode in ("gather", "flatten")
        ):
            return None
        if output.mode not in ("gather", "flatten", "last"):
            return None
        if output.mode == "last" and iterations == 0:
            return None
        child = self._child(node_id, node)
        source = output.source
        count = child._count(source.node_id, "output", source.output_id)
        if output.mode == "gather":
            return iterations if count is not None else None
        if count is None:
            return None
        return count * iterations if output.mode == "flatten" else count

    def _formula(
        self,
        node_id: str,
        node: GraphNode,
        flat: Flattened,
        port: str,
        formula: Formula,
        site: InputSite | OutputSite | None = None,
    ) -> object:
        schema = self.schemas[node.node_type]
        if site is None:
            site = next((site for site in flat.output_sites if site.output.id == port), None)
        if site is None:
            return None
        try:
            stored = _authored_inputs(node, flat)
            in_use: dict[str, object] = {}
            evaluator = site_evaluator(
                stored,
                node.output_members,
                node.slot_variants,
                dict(flat.choices),
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                in_use=in_use,
                list_count_of=lambda path: self.input(node_id, path),
                linked_list_of=lambda path: self.linked_list(node_id, path),
                known_only=True,
            )
            dependencies = evaluator.dependencies(formula, site)
            outcomes = work_out_automatic(
                schema.body or schema.inputs,
                stored,
                node.output_members,
                node.slot_variants,
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                list_count_of=lambda path: self.input(node_id, path),
                linked_list_of=lambda path: self.linked_list(node_id, path),
                known_only=True,
                input_ids=dependencies,
            )
            in_use.update(
                (
                    key,
                    outcome.value
                    if outcome.worked_out
                    and (
                        key not in node.automatic_inputs
                        or outcome.value == literal_value(node.inputs.get(key))
                    )
                    else UNKNOWN,
                )
                for key, outcome in outcomes.items()
            )
            if self.on_input_read is not None:
                # A correction can select another branch before this count is used.
                for dependency in dependencies:
                    self.on_input_read(node_id, dependency)
                    self.input(node_id, dependency)
            return evaluator.formula(formula, site)
        except (FlattenError, FormulaRefused):
            return None
