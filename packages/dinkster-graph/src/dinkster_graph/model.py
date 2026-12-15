"""Graph model: pure data, no IO, no execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, cast

from dinkster_schema import Input, NodeSchema, TypeExpr, elaborate
from dinkster_values import CORE_INT


@dataclass(frozen=True)
class Link:
    """An input driven by another node's output (real output ids, not indexes)."""

    node_id: str
    output_id: str


@dataclass(frozen=True)
class TypedLiteral:
    """A literal input carrying its own runtime type id.

    Plain literals wrap with the DESTINATION input's declared type, so they
    are legal only on runtime-resolvable (concrete or list-of-concrete)
    inputs. A typed literal stamps the type explicitly, letting a frontend
    inline a value into a wildcard/union/variable input - the widget-tap
    lowering case. The emission rule lives frontend-side:
    typed literals are sent ONLY where the destination type does not resolve
    to a runtime type id; on concrete inputs plain literals stay canonical
    (validation warns on redundant stamps)."""

    type_id: str
    value: object


@dataclass(frozen=True)
class AbsentInput:
    """An input whose wire gives nothing, sent by the frontend.

    The editor sends it when a wire's source has no value to give, such as
    a removed member's field or a field under an option that is not chosen.
    The input counts as provided, and the engine resolves it to an absent
    value whose origin is the receiving node's input, so the input's own
    ``on_absent`` policy decides, exactly as for a linked absent value:
    a required input skips the node, an optional one is unconnected."""

    reason: str = ""


def is_link(value: object) -> bool:
    """Whether a stored input entry is a wire rather than a value, including
    a wire that gives nothing."""
    return isinstance(value, (Link, AbsentInput))


def literal_value(value: object) -> object:
    """A stored value without the type stamp a typed literal carries."""
    return value.value if isinstance(value, TypedLiteral) else value


@dataclass(frozen=True)
class GraphNode:
    node_type: str
    inputs: Mapping[str, Link | object] = field(default_factory=dict[str, object])
    output_members: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict[str, tuple[str, ...]]
    )
    """Stored output membership per declared output family: family id ->
    ordered member suffixes. Document state, exactly like inputs - output
    membership is document-determined, never runtime-determined (hazard H10)."""
    slot_variants: Mapping[str, str] = field(default_factory=dict[str, str])
    """Stored dynamic-slot choices: slot id -> active variant key. Document
    state (the frontend materializes the choice on connect); elaboration
    turns the active variant into concrete inputs. Never derived from solved
    or runtime types (hazard H10)."""
    schema_signature: str = ""
    """Recorded source interface for signature-restricted document replacements."""
    automatic_inputs: frozenset[str] = frozenset()
    """Materialized run inputs that were automatic, rather than authored values."""
    fixed_seed_inputs: tuple[str, ...] = ()
    """Seed inputs lowered from outside a frame and not derived per round."""


PORTS_NODE_ID = "$region"
SEEDS_NODE_ID = "$seeds"
REGION_INDEX_PORT_ID = "index"
REGION_INDEX_PORT_TYPE = TypeExpr.concrete(CORE_INT)
"""Inside a region body, ``$region`` reads declared ports and the implicit
zero-based ``index`` of the immediate region. A declared ``index`` port keeps
its existing meaning and shadows the implicit value for compatibility.
``$region`` is reserved and can never be a real node id."""

NODE_ID_FORBIDDEN_CHARS: frozenset[str] = frozenset({"/", "[", "]"})
"""Characters banned in document node ids at every nesting level.

This closes the runtime iteration-id / diagnostic-path grammar: paths are
``segment ("/" segment)*`` where a segment is ``nodeId`` or
``nodeId "[" decimal-index "]"`` (no whitespace). Because node ids can never
contain '/', '[' or ']', stripping occurrence suffixes and splitting nested
paths back into document node ids is mechanical and unambiguous - the same
closure move as banning '<'/'>' in runtime type names."""


def top_level_node_id(runtime_node_id: str) -> str:
    """Recover the document node id at the root of a runtime node path."""
    return runtime_node_id.partition("/")[0].partition("[")[0]


def canonical_document_path(runtime_node_id: str) -> str:
    """Strip runtime region iteration suffixes from every segment of a node path."""
    if "[" not in runtime_node_id:
        return runtime_node_id
    return "/".join(segment.partition("[")[0] for segment in runtime_node_id.split("/"))


def normalize_execution_target(target: str | None) -> str | None:
    """Normalize an authored execution target ('auto' | 'local' | '@machine' | 'machine').

    Returns None for unpinned ('auto' or None), 'local' for local execution,
    or the bare worker/pool identifier with any leading '@' stripped.
    """
    if target is None:
        return None
    stripped = target.strip()
    if not stripped or stripped == "auto":
        return None
    if stripped.startswith("@"):
        name = stripped[1:]
        return name if name and name != "auto" else None
    return stripped


RegionKind = Literal["map", "fold", "while", "repeat"]

BindingMode = Literal["zip", "cross", "broadcast"]


@dataclass(frozen=True)
class RegionOutput:
    """One exported region output.

    ``gather``: collect the body output across iterations into ``list<T>``
    (empty list for zero iterations). ``compact``: gather only present body
    outputs, omitting typed-absent iterations. ``flatten``: collect a list-typed
    body output by concatenating its lists in iteration order into one
    ``list<T>`` (empty list for zero iterations). ``last``: the final iteration's
    body output, or typed absence for zero iterations. ``state``: the final value of
    a state chain - the key of a state-mode output MUST be a declared state
    port, and its source is also what feeds the port on the next iteration.
    """

    source: Link
    """A body node's output (``Link(body_node_id, output_id)``)."""
    mode: Literal["gather", "compact", "state", "flatten", "last"] = "gather"


@dataclass(frozen=True)
class RegionNode:
    """A repetition boundary in the document (DESIGN 3.13).

    One engine primitive under all kinds: expand ``body`` once per binding
    set, with an optional sequential state chain. The kinds are validation
    profiles over that primitive:

    - ``map``: >=1 element ports, no state ports. Iterations are independent
      and may run in parallel.
    - ``fold``: >=1 element ports. Iterations run sequentially and may chain
      through state ports.
    - ``while``: no element ports, >=1 state ports, a ``continue_source``
      (boolean body output checked after each iteration) and a mandatory
      ``max_iterations`` cap.
    - ``repeat``: element ports or a ``count_port``, with optional state and
      post-round ``until_source``. Reaching the count with Until still false
      is a successful limit stop, not a failure.

    Ports are the region's declared interface: every key of ``inputs`` must
    be declared in ``ports`` with the type the BODY sees. An element port
    declared ``T`` expects ``list<T>`` from the outer graph and binds one
    element per iteration (``zip`` binding: all element lists must have equal
    length; ``cross``: the cartesian product of elements; ``broadcast``:
    shorter lists repeat their final element to match the longest). Inputs
    that are neither element nor state ports broadcast unchanged into every
    iteration.
    State ports take their initial value from ``inputs`` and chain through
    the body output named by the state-mode entry in ``outputs``.
    """

    kind: RegionKind
    body: Graph
    ports: Mapping[str, TypeExpr] = field(default_factory=dict[str, TypeExpr])
    inputs: Mapping[str, Link | object] = field(default_factory=dict[str, object])
    element_ports: tuple[str, ...] = ()
    state_ports: tuple[str, ...] = ()
    outputs: Mapping[str, RegionOutput] = field(default_factory=dict[str, RegionOutput])
    binding: BindingMode = "zip"
    cache_policy: Literal["reuse", "rerun"] = "reuse"
    """Body occurrence cache behavior. ``reuse`` preserves ordinary cache and
    single-flight behavior; ``rerun`` invokes every occurrence independently."""
    max_iterations: int | None = None
    """Mandatory cap for ``while``; still-true continuation at the cap fails.
    Optional map/fold binding bound. Repeat uses count_port or list length."""
    continue_source: Link | None = None
    """while only: the body's boolean output deciding whether to iterate."""
    count_port: str | None = None
    """Repeat's INT input giving its number of rounds instead of element lists."""
    until_source: Link | None = None
    """Repeat's boolean body output; true stops after the completed round."""
    execution_target: str | None = None
    """Optional subgraph/region execution target ('auto', 'local', '@machine', '@pool')."""


AnyNode = GraphNode | RegionNode


@dataclass(frozen=True)
class SeedField:
    """A stored seed field whose value is shared independently of node execution."""

    node_id: str
    node_type: str
    input_id: str
    value: int
    context: GraphNode | None = None

    def input(self, schema: NodeSchema) -> Input | None:
        """Resolve the declaration using recorded membership, even without execution."""
        if self.context is None:
            return schema.input(self.input_id)
        return elaborate(
            schema,
            self.context.inputs,
            self.context.output_members,
            self.context.slot_variants,
            formulas=False,
        ).input(self.input_id)


@dataclass(frozen=True)
class Graph:
    nodes: Mapping[str, AnyNode]
    seed_fields: Mapping[str, SeedField] = field(default_factory=dict[str, SeedField])


def snapshot_graph(graph: Graph) -> Graph:
    """A deep, run-scoped, immutable copy of the document.

    GraphNode is frozen, but its inputs/output_members attributes are
    Mappings the caller may have handed us as live dicts - mutating one
    across an await would let a run's topology drift between validation and
    invocation (TOCTOU). The engine snapshots at run() entry and uses only
    the snapshot for elaboration, validation, planning, resolution, and
    invocation. Member sequences are normalized to tuples; every mapping is
    a fresh copy behind a read-only proxy.

    JSON-shaped literal values are recursively copied, including the value
    inside a TypedLiteral. This keeps execution and its fingerprint inputs
    tied to the same snapshot even if the caller mutates the document.
    """

    def copy_literal(value: Link | object) -> Link | object:
        if isinstance(value, Link | AbsentInput):
            return value
        if isinstance(value, TypedLiteral):
            return TypedLiteral(value.type_id, copy_literal(value.value))
        if value is None or isinstance(value, str | int | float | bool):
            return value
        if isinstance(value, list):
            return [copy_literal(item) for item in cast("list[object]", value)]
        if isinstance(value, dict):
            object_value = cast("dict[object, object]", value)
            if not all(isinstance(key, str) for key in object_value):
                raise TypeError("graph literal object keys must be strings")
            return {cast(str, key): copy_literal(item) for key, item in object_value.items()}
        raise TypeError(f"graph literal values must be JSON-shaped, got {type(value).__name__}")

    def copy_node(node: AnyNode) -> AnyNode:
        if isinstance(node, RegionNode):
            return RegionNode(
                kind=node.kind,
                body=snapshot_graph(node.body),
                ports=MappingProxyType(dict(node.ports)),
                inputs=MappingProxyType(
                    {key: copy_literal(value) for key, value in node.inputs.items()}
                ),
                element_ports=tuple(node.element_ports),
                state_ports=tuple(node.state_ports),
                outputs=MappingProxyType(dict(node.outputs)),
                binding=node.binding,
                cache_policy=node.cache_policy,
                max_iterations=node.max_iterations,
                continue_source=node.continue_source,
                count_port=node.count_port,
                until_source=node.until_source,
                execution_target=node.execution_target,
            )
        return GraphNode(
            node_type=node.node_type,
            inputs=MappingProxyType(
                {key: copy_literal(value) for key, value in node.inputs.items()}
            ),
            output_members=MappingProxyType(
                {fam: tuple(members) for fam, members in node.output_members.items()}
            ),
            slot_variants=MappingProxyType(dict(node.slot_variants)),
            schema_signature=node.schema_signature,
            automatic_inputs=frozenset(node.automatic_inputs),
            fixed_seed_inputs=tuple(node.fixed_seed_inputs),
        )

    return Graph(
        nodes=MappingProxyType({node_id: copy_node(node) for node_id, node in graph.nodes.items()}),
        seed_fields=MappingProxyType(
            {
                key: SeedField(
                    source.node_id,
                    source.node_type,
                    source.input_id,
                    source.value,
                    cast(GraphNode, copy_node(source.context))
                    if source.context is not None
                    else None,
                )
                for key, source in graph.seed_fields.items()
            }
        ),
    )


def _region_at_path(graph: Graph, path_segments: tuple[str, ...]) -> RegionNode | None:
    current = graph
    found: RegionNode | None = None
    for idx, seg in enumerate(path_segments):
        node = current.nodes.get(seg)
        if not isinstance(node, RegionNode):
            return None
        found = node
        if idx + 1 < len(path_segments):
            current = node.body
    return found


def resolve_hierarchical_placement(
    hints: Mapping[str, str],
    runtime_node_id: str,
    graph: Graph | None = None,
) -> str | None:
    """Resolve the innermost execution target for ``runtime_node_id``.

    Walks from the full canonical document path up through enclosing region
    prefixes, checking explicit ``hints`` first and ``RegionNode.execution_target``
    second at each scope. An inner ``'auto'`` explicitly clears an outer target.
    """
    doc_path = canonical_document_path(runtime_node_id)
    if not doc_path:
        return None
    segments = tuple(seg for seg in doc_path.split("/") if seg)
    for length in range(len(segments), 0, -1):
        prefix_tuple = segments[:length]
        prefix = "/".join(prefix_tuple)
        if prefix in hints:
            raw = hints[prefix].strip()
            if raw == "auto":
                return None
            return normalize_execution_target(raw)
        if graph is not None:
            region = _region_at_path(graph, prefix_tuple)
            if region is not None and region.execution_target is not None:
                raw_target = region.execution_target.strip()
                if raw_target == "auto":
                    return None
                return normalize_execution_target(raw_target)
    return None
