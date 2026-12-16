"""Read the editor's workflow documents in the engine: facts of a saved document,
and the node shapes and numbers a session write changes. The library never
interprets graphs."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from dinkster_assets import AssetError, AssetRef, LocalAssetRef, is_digest
from dinkster_assets.model import NamedAssetResolver
from dinkster_schema import (
    AssetWidget,
    Choice,
    Described,
    Group,
    Input,
    NodeSchema,
    NumberWidget,
    Row,
    Section,
    TypeChoice,
    Use,
    WidgetRepresentations,
)
from dinkster_schema.flatten import FlattenError, apply_use, flatten_body
from dinkster_values.builtin_types import CORE_INT

if TYPE_CHECKING:
    from .library import ServerLibrary


def workflow_facts(
    data: bytes,
    digest: str,
    schemas: Mapping[str, NodeSchema],
    library: ServerLibrary,
    *,
    node_packs: Mapping[str, str] | None = None,
    include_models: bool = True,
) -> dict[str, object] | None:
    try:
        value: object = json.loads(data)
    except (ValueError, UnicodeError):
        return None
    if not isinstance(value, dict):
        return None
    document = cast("dict[str, object]", value)
    if document.get("format") != "dinkster-workflow" or document.get("formatVersion") != 1:
        return None
    graphs = document.get("graphs")
    environment = document.get("environment", {})
    if not isinstance(graphs, dict) or not isinstance(environment, dict):
        return None
    stamps = cast("dict[str, object]", environment).get("packs", {})
    stamped_nodes = cast("dict[str, object]", environment).get("nodes", {})
    if not isinstance(stamps, dict) or not isinstance(stamped_nodes, dict):
        return None
    used_packs: set[str] = set()
    models: list[dict[str, object]] = []
    for graph_id, raw_graph in cast("dict[str, object]", graphs).items():
        if not isinstance(raw_graph, dict):
            return None
        nodes = cast("dict[str, object]", raw_graph).get("nodes")
        if not isinstance(nodes, dict):
            return None
        for node_id, raw_node in cast("dict[str, object]", nodes).items():
            if not isinstance(raw_node, dict):
                return None
            node = cast("dict[str, object]", raw_node)
            node_type, values = node.get("type"), node.get("values", {})
            schema = schemas.get(node_type) if isinstance(node_type, str) else None
            if not isinstance(node_type, str) or not isinstance(values, dict):
                return None
            if node_type.startswith("#") or node.get("virtual") is True:
                continue
            if schema is None and include_models:
                return None
            raw_stamp = cast("dict[str, object]", stamped_nodes).get(node_type, {})
            if not isinstance(raw_stamp, dict):
                return None
            pack = cast("dict[str, object]", raw_stamp).get("pack")
            if pack is None and node_packs is not None and schema is not None:
                pack = node_packs.get(node_type, "core")
            if not isinstance(pack, str) or not pack:
                return None
            used_packs.add(pack)
            if not include_models:
                continue
            assert schema is not None
            inputs = cast("dict[str, object]", values)
            for spec in schema.inputs:
                widget = spec.widget
                if isinstance(widget, WidgetRepresentations):
                    widget = widget.representations[0].widget
                if not isinstance(widget, AssetWidget) or not widget.kind.startswith("model/"):
                    continue
                selected = inputs.get(spec.id)
                selections: list[tuple[object, list[str | int]]] = [
                    (selected, [graph_id, node_id, spec.id])
                ]
                while selections:
                    selected, location = selections.pop()
                    if isinstance(selected, list):
                        selections.extend(
                            (item, [*location, index])
                            for index, item in reversed(
                                list(enumerate(cast("list[object]", selected)))
                            )
                        )
                        continue
                    if isinstance(selected, dict):
                        wire = cast("dict[str, object]", selected)
                        name, identity = wire.get("name"), wire.get("digest")
                        identity = (
                            identity if isinstance(identity, str) and is_digest(identity) else None
                        )
                    elif isinstance(selected, str):
                        name, identity = selected, None
                    else:
                        continue
                    if not isinstance(name, str) or not name:
                        continue
                    if identity is None and isinstance(library.resolver, NamedAssetResolver):
                        try:
                            ref = library.resolver.bind_name(name, widget.kind)
                            verified = ref.verified() if isinstance(ref, LocalAssetRef) else ref
                            identity = verified.digest if isinstance(verified, AssetRef) else None
                        except (AssetError, OSError):
                            pass
                    models.append(
                        {
                            "location": json.dumps(location),
                            "name": name,
                            "kind": widget.kind,
                            "digest": identity,
                        }
                    )
    packs: list[dict[str, object]] = []
    for pack in sorted(used_packs - {"core"}):
        raw = cast("dict[str, object]", stamps).get(pack, {})
        if not isinstance(raw, dict):
            return None
        stamp = cast("dict[str, object]", raw)
        if any(
            value is not None and (not isinstance(value, str) or not value.strip())
            for value in (
                stamp.get(key) for key in ("version", "artifactDigest", "source", "publisher")
            )
        ):
            return None
        packs.append(
            {
                "pack": pack,
                **{
                    key: stamp.get(key)
                    for key in ("version", "artifactDigest", "source", "publisher")
                },
            }
        )
    pending: list[object] = [document]
    machine_paths = False
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(cast("dict[str, object]", item).values())
        elif isinstance(item, list):
            pending.extend(cast("list[object]", item))
        elif isinstance(item, str) and re.match(r"^(?:/|[A-Za-z]:[\\/]|\\\\|local:)", item):
            machine_paths = True
    return {"digest": digest, "packs": packs, "models": models, "machinePaths": machine_paths}


def is_node_number(path: Sequence[str | int], value: object) -> bool:
    """Whether ``path`` is a node's field in a workflow and ``value`` holds numbers."""
    return (
        len(path) == 6
        and path[0] == "graphs"
        and path[2] == "nodes"
        and path[4] == "values"
        and bool(_numbers(value))
    )


def number_write_refusal(
    before: object,
    after: object,
    schemas: Mapping[str, NodeSchema],
    held: Callable[[tuple[str | int, ...], object], bool],
) -> dict[str, object] | None:
    """Refuse a write that leaves a changed number outside its field's limits.

    A number is refused below ``min``, above ``max``, or, in a whole-number
    field, off ``step`` counted from ``offset`` (``min``, or 0, without one),
    unless it is one of the widget's ``special`` values. Only literal limits are
    judged: one given by a formula or a lookup is not known here, and a step
    whose start is not known gives no grid. Only values
    the write changes are judged, so a stored number still waiting for its
    fix never blocks other edits, and a value the same field held earlier,
    as ``held`` reports, is accepted back, so undo works. A key that more
    than one row could own is refused only when every row refuses it."""
    problems: list[dict[str, object]] = []
    old_nodes = {(graph_id, node_id): node for graph_id, node_id, node in _workflow_nodes(before)}
    for graph_id, node_id, node in _workflow_nodes(after):
        old_node = old_nodes.get((graph_id, node_id))
        schema = schemas.get(cast("str", node.get("type")))
        values = node.get("values")
        # A patch copies only the containers it changes, so most nodes are the same object.
        if old_node is node or schema is None or not isinstance(values, dict):
            continue
        old_values = old_node.get("values") if old_node is not None else None
        if not isinstance(old_values, dict):
            old_values = {}
        for key, value in cast("dict[str, object]", values).items():
            old = cast("dict[str, object]", old_values).get(key, _ABSENT)
            if type(old) is type(value) and old == value:
                continue
            if held(("graphs", graph_id, "nodes", node_id, "values", key), value):
                continue
            numbers = _numbers(value)
            fields = _number_fields(schema, key, cast("dict[str, object]", values))
            if not numbers or not fields:
                continue
            for number in numbers:
                refused = [_limit_problem(widget, whole, number) for widget, whole in fields]
                if all(problem is not None for problem in refused):
                    widget, reason = cast("tuple[NumberWidget, str]", refused[0])
                    literal = dict(widget.numbers())
                    name = schema.display_name or schema.node_type
                    problems.append(
                        {
                            "graph": graph_id,
                            "node": node_id,
                            "field": key,
                            "value": number,
                            "min": literal["min"],
                            "max": literal["max"],
                            "step": literal["step"],
                            "message": f"{name}: {key} = {number} refused. {reason}",
                        }
                    )
    if not problems:
        return None
    return {
        "error": "value-outside-limits",
        "message": " ".join(str(problem["message"]) for problem in problems) + " Nothing stored.",
        "problems": problems,
    }


_ABSENT = object()


def node_shape_refusal(before: object, after: object) -> dict[str, object] | None:
    """Refuse a write that leaves a node the editor's loader would refuse.

    Mirrors the frontend's ``checkNode`` (packages/core/src/format/validate.ts)
    and its rule that a node's key is its id, for every node the write
    changed; with ``before`` None, every node. The graphs and node maps that
    hold nodes must be objects. tests/fixtures/workflow-node-shapes.json holds
    the cases both sides must agree on."""
    problems: list[dict[str, object]] = []

    def refuse(graph: str | None, node: str | None, field: str, message: str) -> None:
        problems.append({"graph": graph, "node": node, "field": field, "message": message})

    graphs = cast("dict[str, object]", after).get("graphs") if isinstance(after, dict) else None
    if not isinstance(graphs, dict):
        refuse(None, None, "graphs", "expected an object")
    else:
        old_graphs = (
            cast("dict[str, object]", before).get("graphs") if isinstance(before, dict) else None
        )
        for graph_id, graph in cast("dict[str, object]", graphs).items():
            nodes = (
                cast("dict[str, object]", graph).get("nodes") if isinstance(graph, dict) else None
            )
            if not isinstance(nodes, dict):
                refuse(
                    graph_id, None, "nodes" if isinstance(graph, dict) else "", "expected an object"
                )
                continue
            old_graph = (
                cast("dict[str, object]", old_graphs).get(graph_id)
                if isinstance(old_graphs, dict)
                else None
            )
            old_nodes = (
                cast("dict[str, object]", old_graph).get("nodes")
                if isinstance(old_graph, dict)
                else None
            )
            if old_nodes is nodes:
                continue
            for node_id, node in cast("dict[str, object]", nodes).items():
                # A patch copies only the containers it changes, so most nodes are the same object.
                if (
                    isinstance(old_nodes, dict)
                    and cast("dict[str, object]", old_nodes).get(node_id) is node
                ):
                    continue
                for field, message in _node_shape_problems(node_id, node):
                    refuse(graph_id, node_id, field, message)
    if not problems:
        return None

    def sentence(problem: dict[str, object]) -> str:
        where = (
            f"Node {problem['node']} in graph {problem['graph']}"
            if problem["node"] is not None
            else f"Graph {problem['graph']}"
            if problem["graph"] is not None
            else "The workflow"
        )
        field = f" {problem['field']}" if problem["field"] else ""
        return f"{where}:{field} {problem['message']}."

    return {
        "error": "node-shape-invalid",
        "message": " ".join(sentence(problem) for problem in problems) + " Nothing stored.",
        "problems": problems,
    }


_CONTROLLER_MODES = frozenset({"fixed", "increment", "decrement", "randomize"})
_NODE_MODES = frozenset({"active", "muted", "bypassed"})
_PREVIEW_MODES = frozenset({"off", "cheap", "quality", "auto"})
_REGION_FIELDS = frozenset(
    {
        "kind",
        "countPort",
        "untilOutput",
        "elementPorts",
        "statePorts",
        "outputRoles",
        "continueOutput",
        "binding",
        "maxIterations",
        "cachePolicy",
        "executionTarget",
    }
)
# JavaScript's \s, which the editor's execution target rule uses.
_JS_WHITESPACE = re.compile(
    "[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]"
)
_SAFE_INTEGER = 2**53 - 1


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_safe_integer(value: object, minimum: int) -> bool:
    return (
        _is_number(value)
        and float(cast("float", value)).is_integer()
        and minimum <= cast("float", value) <= _SAFE_INTEGER
    )


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _is_execution_target(value: object) -> bool:
    return (
        isinstance(value, str) and bool(value) and not _JS_WHITESPACE.search(value) and value != "@"
    )


def _node_shape_problems(key: str, node: object) -> list[tuple[str, str]]:
    if not isinstance(node, dict):
        return [("", "expected an object")]
    fields = cast("dict[str, object]", node)
    problems: list[tuple[str, str]] = []

    def get(name: str) -> object:
        return fields.get(name, _ABSENT)

    if not _is_text(get("id")):
        problems.append(("id", "expected a non-empty string"))
    elif get("id") != key:
        problems.append(("id", f"must equal its key {key!r}"))
    if not _is_text(get("type")):
        problems.append(("type", "expected a non-empty string"))
    if get("virtual") not in (_ABSENT, True):
        problems.append(("virtual", "expected true"))
    if not isinstance(get("values"), dict):
        problems.append(("values", "expected an object"))
    names = get("additionalInputs")
    if names is not _ABSENT:
        if not isinstance(names, list):
            problems.append(("additionalInputs", "expected an array"))
        else:
            items = cast("list[object]", names)
            if not all(_is_text(name) and "\0" not in cast("str", name) for name in items):
                problems.append(("additionalInputs", "expected non-empty names without NUL"))
            elif len(set(cast("list[str]", items))) != len(items):
                problems.append(("additionalInputs", "input names must be unique"))
    controllers = get("controllers")
    if controllers is not _ABSENT:
        if not isinstance(controllers, dict):
            problems.append(("controllers", "expected an object"))
        elif any(
            mode not in _CONTROLLER_MODES
            for mode in cast("dict[str, object]", controllers).values()
        ):
            problems.append(
                ("controllers", f"expected one of {'|'.join(sorted(_CONTROLLER_MODES))}")
            )
    chains = get("numberChains")
    if chains is not _ABSENT:
        if not isinstance(chains, dict):
            problems.append(("numberChains", "expected an object"))
        for state in cast("dict[str, object]", chains).values() if isinstance(chains, dict) else ():
            if not isinstance(state, dict):
                problems.append(("numberChains", "expected an object"))
                continue
            ratio = cast("dict[str, object]", state).get("ratio", _ABSENT)
            if ratio is not _ABSENT and not (
                isinstance(ratio, list)
                and len(cast("list[object]", ratio)) == 2
                and all(
                    _is_number(part) and cast("float", part) > 0
                    for part in cast("list[object]", ratio)
                )
            ):
                problems.append(("numberChains", "ratio expects two finite positive numbers"))
    if get("mode") is not _ABSENT and get("mode") not in _NODE_MODES:
        problems.append(("mode", f"expected one of {'|'.join(sorted(_NODE_MODES))}"))
    dynamic = get("dynamic")
    if dynamic is not _ABSENT:
        if not isinstance(dynamic, dict):
            problems.append(("dynamic", "expected an object"))
        else:
            for state in cast("dict[str, object]", dynamic).values():
                problems.extend(("dynamic", message) for message in _dynamic_problems(state))
    region = get("region")
    if region is not _ABSENT:
        problems.extend(("region", message) for message in _region_problems(region))
    if get("executionTarget") is not _ABSENT and not _is_execution_target(get("executionTarget")):
        problems.append(
            ("executionTarget", "expected a non-empty execution target without whitespace")
        )
    if get("title") is not _ABSENT and not isinstance(get("title"), str):
        problems.append(("title", "expected a string"))
    if get("previews") is not _ABSENT and get("previews") not in _PREVIEW_MODES:
        problems.append(("previews", f"expected one of {'|'.join(sorted(_PREVIEW_MODES))}"))
    if get("ext") is not _ABSENT and not isinstance(get("ext"), dict):
        problems.append(("ext", "expected an object"))
    return problems


def _dynamic_problems(state: object) -> list[str]:
    if not isinstance(state, dict):
        return ["expected an object"]
    fields = cast("dict[str, object]", state)
    problems: list[str] = []
    members = fields.get("members", _ABSENT)
    if members is not _ABSENT:
        if not isinstance(members, list):
            problems.append("members expects an array")
        elif not all(_is_text(member) for member in cast("list[object]", members)):
            problems.append("members expects non-empty strings")
        elif len(set(cast("list[str]", members))) != len(cast("list[str]", members)):
            problems.append("members must be unique")
    if not isinstance(fields.get("selected", ""), str):
        problems.append("selected expects a string")
    options = fields.get("options", _ABSENT)
    if options is not _ABSENT and not (
        isinstance(options, list)
        and all(
            isinstance(option, (str, bool)) or _is_number(option)
            for option in cast("list[object]", options)
        )
    ):
        problems.append("options expects strings, booleans or finite numbers")
    labels = fields.get("memberLabels", _ABSENT)
    if labels is not _ABSENT and not (
        isinstance(labels, dict)
        and all(
            member and _is_text(label)
            for member, label in cast("dict[str, object]", labels).items()
        )
    ):
        problems.append("memberLabels expects non-empty labels by non-empty member id")
    if "seq" in fields and not _is_safe_integer(fields["seq"], 0):
        problems.append("seq expects a safe integer >= 0")
    return problems


def _region_problems(region: object) -> list[str]:
    if not isinstance(region, dict):
        return ["expected an object"]
    fields = cast("dict[str, object]", region)
    problems = [f"unknown region property {key!r}" for key in fields if key not in _REGION_FIELDS]
    if fields.get("kind") not in ("map", "fold", "while", "repeat"):
        problems.append("kind expects 'map'|'fold'|'while'|'repeat'")
    for name in ("countPort", "untilOutput", "continueOutput"):
        if name in fields and not _is_text(fields[name]):
            problems.append(f"{name} expects a non-empty string")
    for name in ("elementPorts", "statePorts"):
        if name not in fields:
            continue
        ports = fields[name]
        if not isinstance(ports, list):
            problems.append(f"{name} expects an array")
        elif not all(_is_text(port) for port in cast("list[object]", ports)):
            problems.append(f"{name} expects non-empty strings")
        elif len(set(cast("list[str]", ports))) != len(cast("list[str]", ports)):
            problems.append(f"{name} must not repeat a port id")
    if "outputRoles" in fields:
        roles = fields["outputRoles"]
        if not isinstance(roles, dict):
            problems.append("outputRoles expects an object")
        else:
            for output, role in cast("dict[str, object]", roles).items():
                if not output:
                    problems.append("outputRoles ids must be non-empty")
                if not isinstance(role, dict):
                    problems.append(f"outputRoles.{output} expects an output role object")
                    continue
                role_fields = cast("dict[str, object]", role)
                kind = role_fields.get("kind")
                if kind in ("gather", "compact", "flatten", "last"):
                    if set(role_fields) != {"kind"}:
                        problems.append(f"outputRoles.{output}: {kind} role accepts only 'kind'")
                elif kind == "state":
                    if not set(role_fields) <= {"kind", "statePort"}:
                        problems.append(
                            f"outputRoles.{output}: state role accepts only 'kind' and 'statePort'"
                        )
                    if not _is_text(role_fields.get("statePort")):
                        problems.append(
                            f"outputRoles.{output}.statePort expects a non-empty string"
                        )
                else:
                    problems.append(
                        f"outputRoles.{output}.kind expects 'gather', 'compact', 'state',"
                        " 'flatten', or 'last'"
                    )
    if "binding" in fields and fields["binding"] not in ("zip", "cross", "broadcast"):
        problems.append("binding expects 'zip', 'cross', or 'broadcast'")
    if "maxIterations" in fields and not _is_safe_integer(fields["maxIterations"], 0):
        problems.append("maxIterations expects a safe integer >= 0")
    if "cachePolicy" in fields and fields["cachePolicy"] not in ("reuse", "rerun"):
        problems.append("cachePolicy expects 'reuse' or 'rerun'")
    if "executionTarget" in fields and not _is_execution_target(fields["executionTarget"]):
        problems.append("executionTarget expects a non-empty execution target without whitespace")
    return problems


def _workflow_nodes(document: object) -> list[tuple[str, str, dict[str, object]]]:
    graphs = (
        cast("dict[str, object]", document).get("graphs") if isinstance(document, dict) else None
    )
    found: list[tuple[str, str, dict[str, object]]] = []
    if not isinstance(graphs, dict):
        return found
    for graph_id, graph in cast("dict[str, object]", graphs).items():
        nodes = cast("dict[str, object]", graph).get("nodes") if isinstance(graph, dict) else None
        if isinstance(nodes, dict):
            for node_id, node in cast("dict[str, object]", nodes).items():
                if isinstance(node, dict):
                    found.append((graph_id, node_id, cast("dict[str, object]", node)))
    return found


def _numbers(value: object) -> list[int | float]:
    items = cast("list[object]", value) if isinstance(value, list) else [value]
    numbers: list[int | float] = []
    for item in items:
        if isinstance(item, dict) and set(cast("dict[str, object]", item)) == {"$int"}:
            item = cast("dict[str, object]", item)["$int"]
            if isinstance(item, str) and re.fullmatch(r"-?[0-9]+", item):
                numbers.append(int(item))
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            numbers.append(item)
    return numbers


def _limit_problem(
    widget: NumberWidget, whole: bool, number: int | float
) -> tuple[NumberWidget, str] | None:
    if number in widget.special:
        return None
    # Only literal limits are known here; a formula or lookup limit gives none.
    literal = dict(widget.numbers())
    low, high = literal["min"], literal["max"]
    explained = f" {widget.reason}" if widget.reason else ""
    if (low is not None and number < low) or (high is not None and number > high):
        if low is not None and high is not None:
            allowed = f"{low} to {high}"
        else:
            allowed = f"at least {low}" if low is not None else f"at most {high}"
        return widget, f"Allowed: {allowed}.{explained}"
    step = literal["step"]
    if whole and isinstance(number, int) and isinstance(step, int):
        # No step grid while its start is not known: an offset or a min given
        # by a formula or a lookup.
        if widget.offset is not None:
            start = literal["offset"]
        elif widget.min is not None:
            start = low
        else:
            start = 0
        if isinstance(start, int) and (number - start) % step:
            return widget, f"Not on the step of {step} from {start}.{explained}"
    return None


def _number_fields(
    schema: NodeSchema, key: str, values: Mapping[str, object]
) -> list[tuple[NumberWidget, bool]]:
    """The number widgets of every row whose flattened id may be ``key`` in a
    node storing ``values``."""
    if not schema.body:
        rows: list[Input] = [spec for spec in schema.inputs if spec.id == key]
    else:
        rows = []
        _find_inputs(schema.body, "", key, {}, values, rows)
    fields: list[tuple[NumberWidget, bool]] = []
    for row in rows:
        widgets = (
            [option.widget for option in row.widget.representations]
            if isinstance(row.widget, WidgetRepresentations)
            else [row.widget]
        )
        element = row.type.element if row.type.kind == "list" else row.type
        whole = element is not None and element.runtime_type_id() == CORE_INT
        fields.extend((widget, whole) for widget in widgets if isinstance(widget, NumberWidget))
    return fields


def _find_inputs(
    rows: Sequence[object],
    prefix: str,
    key: str,
    shared: Mapping[str, object],
    values: Mapping[str, object],
    found: list[Input],
) -> None:
    for row in rows:
        if isinstance(row, (Section, Row)):
            _find_inputs(row.rows, prefix, key, shared, values, found)
            continue
        if isinstance(row, Use):
            row = apply_use(cast("Any", shared[row.id]), row)
        path = prefix + cast("Any", row).id
        if isinstance(row, Input):
            if path == key:
                found.append(row)
        elif not key.startswith(path + "."):
            continue
        elif isinstance(row, Group):
            member, _, inner = key[len(path) + 1 :].partition(".")
            if isinstance(row.value, Input) and not inner:
                found.append(row.value)
            elif row.member is not None:
                _find_inputs(row.member, f"{path}.{member}.", key, {}, values, found)
        elif isinstance(row, Choice):
            inside = {cast("Any", item).id: item for item in row.shared}
            for option in row.options:
                _find_inputs(option.rows, path + ".", key, inside, values, found)
        elif isinstance(row, TypeChoice):
            variants = row.variants or ()
            for rows_inside in (row.rows, *(variant.rows for variant in variants)):
                _find_inputs(rows_inside, path + ".", key, {}, values, found)
        elif isinstance(row, Described):
            # An entry's kind and its own limits live in the stored description,
            # read the way the flattener reads it; a bad description gives no row.
            try:
                flat = flatten_body((row,), {row.id: values.get(path)}, {}, {}, formulas=False)
            except FlattenError:
                continue
            entry_id = row.id + key[len(path) :]
            found.extend(spec for spec in flat.inputs if spec.id == entry_id)
