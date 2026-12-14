"""Read partner-call selectors and bounds without executing a workflow."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING, Protocol, cast

from dinkster_graph import AbsentInput, Graph, GraphNode, Link, RegionNode, validate
from dinkster_graph.counts import ListCounts
from dinkster_graph.model import PORTS_NODE_ID, literal_value
from dinkster_graph.plan import output_node_targets, reachable_from
from dinkster_schema import NodeSchema
from dinkster_schema.formula import UNKNOWN

if TYPE_CHECKING:
    from .queue import Job


class PartnerRunService(Protocol):
    async def prepare_run(self, job: Job, link: Mapping[str, object] | None) -> None: ...

    async def finish_run(self, run_id: str) -> None: ...


_SELECTORS = {
    "dinkster.remote.nanobanana.image": ("model",),
    "dinkster.remote.seedance.video": ("model", "task_type", "draft", "draft_job_id"),
    "dinkster.remote.seedance.asset_group": (),
    "dinkster.remote.seedance.image_asset": (),
    "dinkster.remote.seedance.video_asset": (),
}
_MEDIA = (
    "image",
    "first_frame_asset_id",
    "reference_images",
    "reference_videos",
    "reference_audios",
)
_ITERATION_VALUE = object()
_MAX_PLAN_VISITS = 10_000


class _PlanTooLarge(Exception):
    pass


@dataclass
class _Scope:
    graph: Graph
    schemas: Mapping[str, NodeSchema]
    ports: Mapping[str, object] = field(default_factory=dict[str, object])
    in_region: bool = False

    @classmethod
    def region(
        cls,
        region: RegionNode,
        schemas: Mapping[str, NodeSchema],
        ports: Mapping[str, object],
        changing: object,
    ) -> _Scope:
        bindings = dict(ports)
        scope = cls(region.body, schemas, bindings, in_region=True)
        for _ in region.state_ports:
            changed = False
            for port in region.state_ports:
                if bindings[port] is changing:
                    continue
                if scope.output(region.outputs[port].source) != ports[port]:
                    bindings[port] = changing
                    changed = True
            if not changed:
                break
        return scope

    def input(self, node_id: str, port: str) -> object:
        node = self.graph.nodes[node_id]
        schema = self.schemas.get(node.node_type) if isinstance(node, GraphNode) else None
        spec = schema.input(port) if schema is not None else None
        if isinstance(node, GraphNode) and (
            port in node.automatic_inputs
            or port not in node.inputs
            and spec is not None
            and spec.automatic is not None
        ):
            return UNKNOWN
        value = node.inputs.get(port, spec.default if spec is not None else UNKNOWN)
        if (
            self.in_region
            and isinstance(node, GraphNode)
            and spec is not None
            and spec.seed
            and port in node.inputs
            and port not in node.fixed_seed_inputs
            and not isinstance(value, Link | AbsentInput)
        ):
            return UNKNOWN
        if isinstance(value, AbsentInput):
            return UNKNOWN
        return self.output(value) if isinstance(value, Link) else literal_value(value)

    def output(self, source: Link) -> object:
        if source.node_id == PORTS_NODE_ID:
            return self.ports.get(source.output_id, UNKNOWN)
        node = self.graph.nodes.get(source.node_id)
        if isinstance(node, GraphNode) and (schema := self.schemas.get(node.node_type)):
            output = schema.output(source.output_id)
            if output is not None and output.known_value is not None:
                value = self.input(source.node_id, output.known_value.input)
                if value is _ITERATION_VALUE or isinstance(value, str | int | float | bool):
                    return value
        return UNKNOWN


def partner_call_plan(
    graph: Graph, targets: Sequence[str], schemas: Mapping[str, NodeSchema]
) -> dict[str, object]:
    """Draft call specifications, not a gateway manifest or execution authority."""
    diagnostics = validate(graph, schemas, targets=targets)
    errors = [diagnostic for diagnostic in diagnostics if diagnostic.severity == "error"]
    if errors:
        return {
            "calls": [],
            "problems": [
                {
                    "code": diagnostic.code,
                    "nodeId": diagnostic.node_id,
                    "inputId": diagnostic.input_id,
                    "message": diagnostic.message,
                }
                for diagnostic in errors
            ],
        }
    counts = ListCounts(graph, schemas)
    calls: list[dict[str, object]] = []
    problems: dict[tuple[str, str], dict[str, object]] = {}
    binding_reads = 0
    remaining_visits = _MAX_PLAN_VISITS

    def problem(path: str, code: str, port: str = "") -> None:
        problems[path, port] = {"code": code, "nodeId": path, "inputId": port}

    def visit(
        scope: _Scope,
        wanted: Sequence[str],
        prefix: str,
        document_prefix: str,
        maximum: int | None,
        requested: Mapping[str, Sequence[str]] | None = None,
        unbounded_loops: tuple[str, ...] = (),
    ) -> None:
        nonlocal binding_reads, remaining_visits
        if maximum == 0:
            return
        needed = reachable_from(scope.graph, wanted)
        # Invariant loops cost one body visit regardless of their invocation count.
        remaining_visits -= max(1, len(needed))
        if remaining_visits < 0:
            raise _PlanTooLarge(document_prefix.rstrip("/"))
        demands: dict[str, set[str]] = {node_id: set() for node_id in needed}
        for node_id in needed:
            for value in scope.graph.nodes[node_id].inputs.values():
                if isinstance(value, Link) and value.node_id in demands:
                    demands[value.node_id].add(value.output_id)
        for node_id in wanted:
            node = scope.graph.nodes.get(node_id)
            if isinstance(node, RegionNode):
                selected = None if requested is None else requested.get(node_id)
                demands[node_id].update(node.outputs if selected is None else selected)
        for node_id in sorted(needed):
            node = scope.graph.nodes[node_id]
            path = prefix + node_id
            document_path = document_prefix + node_id
            if isinstance(node, RegionNode):
                sources = [
                    output.source
                    for name, output in node.outputs.items()
                    if name in demands[node_id] or output.mode == "state"
                ]
                sources.extend(
                    source for source in (node.continue_source, node.until_source) if source
                )
                body_targets = sorted(
                    {source.node_id for source in sources if source.node_id in node.body.nodes}
                    | set(output_node_targets(node.body, schemas))
                )
                body_requested: dict[str, list[str]] = {target: [] for target in body_targets}
                for source in sources:
                    if source.node_id in body_requested:
                        body_requested[source.node_id].append(source.output_id)
                ports = {port: scope.input(node_id, port) for port in node.ports}
                elements: dict[str, list[object]] = {}
                lengths: list[int | None] = []
                for port in node.element_ports:
                    value = ports[port]
                    if isinstance(value, list):
                        elements[port] = cast(list[object], value)
                        lengths.append(len(elements[port]))
                    else:
                        length = counts.input(document_path, port)
                        lengths.append(length)
                        if length is None and value is _ITERATION_VALUE:
                            binding_reads += 1
                iterations: int | None = None
                sizes: list[int] = []
                if node.element_ports and all(length is not None for length in lengths):
                    sizes = cast(list[int], lengths)
                    if node.binding == "zip":
                        if len(set(sizes)) != 1:
                            problem(document_path, "partner-invalid-bindings")
                            continue
                        iterations = sizes[0]
                    elif node.binding == "cross":
                        iterations = prod(sizes)
                    else:
                        if 0 in sizes and max(sizes):
                            problem(document_path, "partner-invalid-bindings")
                            continue
                        iterations = max(sizes)
                elif node.count_port is not None:
                    count = ports[node.count_port]
                    if type(count) is int and count >= 0:
                        iterations = count
                    elif count is _ITERATION_VALUE:
                        binding_reads += 1
                    elif count is not UNKNOWN:
                        problem(document_path, "partner-invalid-count", node.count_port)
                        continue
                if (
                    node.element_ports
                    and iterations is not None
                    and node.until_source is None
                    and node.max_iterations is not None
                    and iterations > node.max_iterations
                ):
                    problem(document_path, "partner-invalid-bindings")
                    continue
                if iterations == 0:
                    if node.until_source is not None:
                        problem(document_path, "partner-invalid-count", node.count_port or "")
                    continue
                if node.kind == "while":
                    bound = node.max_iterations
                else:
                    bound = iterations
                    if bound is None and node.element_ports and node.until_source is None:
                        bound = node.max_iterations
                if iterations is None or node.kind == "while":
                    for port in node.element_ports:
                        ports[port] = UNKNOWN
                    ports.setdefault("index", UNKNOWN)
                    visit(
                        _Scope.region(node, schemas, ports, UNKNOWN),
                        body_targets,
                        f"{path}[*]/",
                        f"{document_path}/",
                        None if maximum is None or bound is None else maximum * bound,
                        body_requested,
                        (*unbounded_loops, document_path) if bound is None else unbounded_loops,
                    )
                    continue
                state = {port: ports[port] for port in node.state_ports}
                generic = dict(ports)
                generic.update(
                    {
                        port: _ITERATION_VALUE if port in elements else UNKNOWN
                        for port in node.element_ports
                    }
                )
                generic.setdefault("index", _ITERATION_VALUE)
                child = _Scope.region(node, schemas, generic, _ITERATION_VALUE)
                # Invariant selectors share one counted wildcard. Only selectors or
                # nested bounds that read an iteration binding need exact paths.
                start, saved_problems, reads = len(calls), dict(problems), binding_reads
                visit(
                    child,
                    body_targets,
                    f"{path}[*]/",
                    f"{document_path}/",
                    None if maximum is None else maximum * iterations,
                    body_requested,
                    unbounded_loops,
                )
                if binding_reads == reads:
                    continue
                del calls[start:]
                problems.clear()
                problems.update(saved_problems)
                binding_reads = reads
                for index in range(iterations):
                    binding = dict(ports)
                    for position, port in enumerate(node.element_ports):
                        values = elements.get(port)
                        offset = (
                            index // prod(sizes[position + 1 :]) % sizes[position]
                            if node.binding == "cross"
                            else min(index, sizes[position] - 1)
                        )
                        binding[port] = UNKNOWN if values is None else values[offset]
                    binding.update(state)
                    binding.setdefault("index", index)
                    child = _Scope(node.body, schemas, binding, in_region=True)
                    visit(
                        child,
                        body_targets,
                        f"{path}[{index}]/",
                        f"{document_path}/",
                        maximum,
                        body_requested,
                        unbounded_loops,
                    )
                    if binding_reads != reads or any(
                        value["code"] == "partner-executed-selector" for value in problems.values()
                    ):
                        break
                    state = {
                        port: child.output(node.outputs[port].source) for port in node.state_ports
                    }
                continue
            selecting = _SELECTORS.get(node.node_type)
            if selecting is None:
                continue
            schema = schemas[node.node_type]
            inputs: dict[str, object] = {}
            unresolved = False
            for port in selecting:
                if schema.input(port) is None:
                    continue
                value = scope.input(node_id, port)
                if value is UNKNOWN or value is _ITERATION_VALUE:
                    if value is _ITERATION_VALUE:
                        binding_reads += 1
                    problem(document_path, "partner-executed-selector", port)
                    unresolved = True
                else:
                    inputs[port] = value
            provided: dict[str, bool] = {}
            if node.node_type == "dinkster.remote.seedance.video":
                for port in _MEDIA:
                    if schema.input(port) is not None:
                        raw = node.inputs.get(port)
                        provided[port] = isinstance(raw, Link) or bool(literal_value(raw))
                if schema.input("reference_assets") is not None:
                    value = scope.input(node_id, "reference_assets")
                    if (
                        value is UNKNOWN or value is _ITERATION_VALUE
                    ) and "reference_assets" in node.inputs:
                        if value is _ITERATION_VALUE:
                            binding_reads += 1
                        problem(document_path, "partner-executed-selector", "reference_assets")
                        unresolved = True
                    elif value is not UNKNOWN:
                        inputs["reference_assets"] = value
            if maximum is None:
                for loop in unbounded_loops:
                    problem(loop, "partner-unbounded-count")
            if unresolved:
                continue
            calls.append(
                {
                    "id": hashlib.sha256(path.encode("utf-8")).hexdigest(),
                    "path": path,
                    "nodeType": node.node_type,
                    "schemaVersion": schema.version,
                    "inputs": inputs,
                    "providedInputs": provided,
                    "maxInvocations": maximum,
                }
            )

    try:
        visit(_Scope(graph, schemas), targets, "", "", 1)
    except _PlanTooLarge as exc:
        calls.clear()
        problem(str(exc), "partner-plan-too-large")
    return {"calls": calls, "problems": list(problems.values())}
