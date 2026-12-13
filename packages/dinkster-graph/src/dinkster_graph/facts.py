"""Authoritative output facts over declarations and document-known inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from dinkster_schema import Choice, Count, Group, NodeSchema
from dinkster_schema.body import scope_rows
from dinkster_schema.flatten import (
    FlattenError,
    InputSite,
    OutputSite,
    flatten_body,
    site_evaluator,
)
from dinkster_schema.formula import UNKNOWN, Failed, FormulaRefused

from .counts import ListCounts
from .model import PORTS_NODE_ID, Graph, GraphNode, Link, RegionNode, is_link, literal_value


class _FactDependency(Exception):
    def __init__(self, key: tuple[str, str, str, str]) -> None:
        self.key = key


class DeclaredFacts:
    def __init__(self, graph: Graph, schemas: Mapping[str, NodeSchema]) -> None:
        self.graph = graph
        self.schemas = schemas
        self.counts = ListCounts(graph, schemas)
        self.values: dict[tuple[str, str, str, str], object] = {}
        self.reading: set[tuple[str, str, str, str]] = set()

    def input(self, path: str, port: str, fact: str) -> object:
        return self._get((path, "input", port, fact))

    def output(self, path: str, port: str, fact: str) -> object:
        return self._get((path, "output", port, fact))

    def _get(self, key: tuple[str, str, str, str]) -> object:
        if key in self.values:
            return self.values[key]
        if key in self.reading:
            return UNKNOWN
        if self.reading:
            raise _FactDependency(key)
        pending = [key]
        try:
            while pending:
                current = pending[-1]
                self.reading.add(current)
                try:
                    value = self._read(*current)
                except _FactDependency as dependency:
                    pending.append(dependency.key)
                    continue
                self.values[current] = value
                self.reading.remove(current)
                pending.pop()
            return self.values[key]
        finally:
            self.reading.clear()

    def _read(self, path: str, side: str, port: str, fact: str) -> object:
        graph = self.graph
        prefix = ""
        parent: RegionNode | None = None
        region_path = ""
        parts = path.split("/")
        for part in parts[:-1]:
            region = graph.nodes.get(part)
            if not isinstance(region, RegionNode):
                return UNKNOWN
            parent = region
            region_path = prefix + part
            prefix = region_path + "/"
            graph = region.body
        node_id = parts[-1]
        if node_id == PORTS_NODE_ID:
            if parent is None or port in parent.state_ports or port in parent.element_ports:
                return UNKNOWN
            return self.input(region_path, port, fact)
        node = graph.nodes.get(node_id)
        if not isinstance(node, (GraphNode, RegionNode)):
            return UNKNOWN
        if isinstance(node, RegionNode):
            if side == "input":
                value = node.inputs.get(port)
                return (
                    self.output(prefix + value.node_id, value.output_id, fact)
                    if isinstance(value, Link)
                    else UNKNOWN
                )
            output = node.outputs.get(port)
            if output is None or output.mode != "last":
                return UNKNOWN
            return self.output(path + "/" + output.source.node_id, output.source.output_id, fact)
        schema = self.schemas.get(node.node_type)
        if schema is None:
            return UNKNOWN
        stored = {
            name: UNKNOWN if name in node.automatic_inputs else value
            for name, value in node.inputs.items()
        }
        try:
            flat = flatten_body(
                schema.body or (*schema.inputs, *schema.outputs),
                stored,
                node.output_members,
                node.slot_variants,
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                list_count_of=lambda name: self.counts.input(path, name),
                linked_list_of=lambda name: self.counts.linked_list(path, name),
                declared_fact_of=lambda name, key: self.input(path, name, key),
            )
            site: InputSite | OutputSite | None
            if side == "input":
                site = next((site for site in flat.sites if site.input.id == port), None)
            else:
                site = next((site for site in flat.output_sites if site.output.id == port), None)
            if site is None:
                return UNKNOWN
            evaluator = site_evaluator(
                stored,
                node.output_members,
                node.slot_variants,
                dict(flat.choices),
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                in_use={spec.id: UNKNOWN for spec in flat.inputs if spec.automatic is not None},
                list_count_of=lambda name: self.counts.input(path, name),
                linked_list_of=lambda name: self.counts.linked_list(path, name),
                declared_fact_of=lambda name, key: self.input(path, name, key),
                known_only=True,
            )
            for index, frame in enumerate(site.frames[:-1]):
                for row in scope_rows(frame.rows):
                    if not isinstance(row, (Group, Choice)):
                        continue
                    ancestor_path = frame.prefix + row.id
                    if not port.startswith(ancestor_path + "."):
                        continue
                    ancestor = replace(site, frames=site.frames[: index + 1])
                    if isinstance(row, Group) and isinstance(row.grows, Count):
                        size = evaluator.formula(row.grows.formula, ancestor)
                        position = site.frames[index + 1].index
                        if type(size) is not int or position is None or position >= size:
                            return UNKNOWN
                    elif isinstance(row, Choice) and row.leader is not None:
                        chosen = evaluator.formula(row.leader, ancestor)
                        if not isinstance(chosen, str) or chosen != dict(flat.choices).get(
                            ancestor_path
                        ):
                            return UNKNOWN
            if isinstance(site, InputSite):
                value = stored.get(port)
                return (
                    self.output(prefix + value.node_id, value.output_id, fact)
                    if isinstance(value, Link)
                    else UNKNOWN
                )
            formula = site.output.declared_facts.get(fact)
            if formula is None or site.output.optional:
                return UNKNOWN
            result = evaluator.formula(formula, site)
            return UNKNOWN if isinstance(result, Failed) else result
        except (FlattenError, FormulaRefused):
            return UNKNOWN
