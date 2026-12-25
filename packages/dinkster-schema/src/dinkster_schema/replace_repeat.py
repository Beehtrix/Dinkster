"""Import-only recipes that replace source loop boundaries with Repeat."""

from __future__ import annotations

import json
import math
from collections.abc import Set
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from .replace import mapping_source_from_wire, predicate_from_wire

if TYPE_CHECKING:
    from .body import BodyRow
    from .model import NodeSchema


def _record(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Repeat recipe objects need string keys")
    data = cast("dict[object, object]", value)
    if any(not isinstance(key, str) for key in data):
        raise ValueError("Repeat recipe objects need string keys")
    return cast("dict[str, Any]", value)


def _object(value: object, required: Set[str], optional: Set[str] = frozenset()) -> dict[str, Any]:
    data = _record(value)
    if not required <= data.keys() <= required | optional:
        raise ValueError(f"Repeat recipe requires {sorted(required)}; permits {sorted(optional)}")
    return data


def _text(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Repeat recipe ids must be non-empty strings")
    return value


def _array(value: object) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError("Repeat recipe members must be arrays")
    return cast("list[Any]", value)


def _json_data(value: object) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in cast("list[object]", value):
            _json_data(item)
        return
    if isinstance(value, dict):
        for item in _record(cast(object, value)).values():
            _json_data(item)
        return
    raise ValueError("Repeat rules must be JSON data with finite numbers")


def _port(value: object, direction: str, nodes: set[str]) -> None:
    data = _object(value, {"node", direction})
    if _text(data["node"]) not in nodes:
        raise ValueError("Repeat recipe refers to an unknown node")
    _text(data[direction])


def _mapping(value: object, helpers: set[str]) -> None:
    data = _object(value, {"kind"}, {"node", "input", "output", "value", "transform"})
    kind = data["kind"]
    if kind == "output":
        _port({key: item for key, item in data.items() if key != "kind"}, "output", helpers)
        return
    if kind == "constant":
        _object(data, {"kind", "value"})
    else:
        _object(data, {"kind", "node", "input"}, {"transform"} if kind == "value" else set())
        if data["node"] not in ("open", "close"):
            raise ValueError("Repeat input mappings name open or close")
        _text(data["input"])
    if "transform" in data:
        transform = _object(data["transform"], {"kind"}, {"map", "factor", "offset", "path"})
        if transform["kind"] == "enumRename":
            _object(transform, {"kind", "map"})
            for target in _record(transform["map"]).values():
                if not isinstance(target, str):
                    raise ValueError("Repeat enum rename targets must be strings")
        elif transform["kind"] == "scale":
            _object(transform, {"kind", "factor"}, {"offset"})
        elif transform["kind"] == "field":
            _object(transform, {"kind", "path"})
        else:
            raise ValueError("unknown Repeat value transform")
    mapping_source_from_wire({key: item for key, item in data.items() if key != "node"})


def _predicate(value: object, sources: dict[str, NodeSchema] | None = None) -> None:
    data = _object(value, {"kind"}, {"node", "input", "value", "of", "type"})
    kind = data["kind"]
    if kind in ("inputConnected", "valuePresent", "valueEquals", "inputTypeIs"):
        extra: set[str] = (
            {"value"} if kind == "valueEquals" else {"type"} if kind == "inputTypeIs" else set()
        )
        _object(data, {"kind", "node", "input", *extra})
        if data["node"] not in ("open", "close"):
            raise ValueError("Repeat predicates name open or close")
        _text(data["input"])
        if kind == "inputTypeIs":
            type_id = _text(data["type"])
            if any(char.isspace() or char in "*," for char in type_id):
                raise ValueError("Repeat type predicates require one concrete type id")
            if sources is not None:
                from .replace import is_materializable_input_path

                if not is_materializable_input_path(sources[data["node"]], data["input"]):
                    raise ValueError("Repeat type predicate names an unknown historical input")
        else:
            predicate_from_wire({key: item for key, item in data.items() if key != "node"})
    elif kind == "always":
        _object(data, {"kind"})
    elif kind in ("all", "any", "not"):
        _object(data, {"kind", "of"})
        children = [data["of"]] if kind == "not" else _array(data["of"])
        for child in children:
            _predicate(child, sources)
    else:
        raise ValueError("unknown Repeat predicate")


def _unique_ids(rows: list[Any]) -> None:
    ids = [_text(_record(row).get("id")) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeat recipe has duplicate port ids")


def _case(value: object) -> None:
    case = _object(value, set(), {"when", "warning", "unsupported", "repeat", "nodes", "links"})
    if "when" in case:
        _predicate(case["when"])
    if "warning" in case:
        _text(case["warning"])
    if "unsupported" in case:
        _object(case, {"unsupported"}, {"when"})
        _text(case["unsupported"])
        return
    if "repeat" not in case:
        raise ValueError("Repeat case needs a recipe or a refusal")
    nodes = _record(case.get("nodes", {}))
    if any(not key or key in ("open", "close", "$repeat", "$index") for key in nodes):
        raise ValueError("Repeat helper ids must not shadow source or frame ids")
    helpers = set(nodes) | {"$index"}
    for node in nodes.values():
        helper = _object(node, {"type", "scope"}, {"values", "inputs"})
        _text(helper["type"])
        if helper["scope"] not in ("body", "outside"):
            raise ValueError("Repeat helper scope is body or outside")
        _record(helper.get("values", {}))
        inputs = _record(helper.get("inputs", {}))
        for source in inputs.values():
            _mapping(source, helpers)
    recipe = _object(
        case["repeat"],
        {"outputs"},
        {"count", "elements", "state", "index", "openOutputs", "closeOutputs", "until"},
    )
    if "count" in recipe:
        _mapping(recipe["count"], helpers)
    elements = _array(recipe.get("elements", []))
    states = _array(recipe.get("state", []))
    _unique_ids(elements + states)
    for element in elements:
        row = _object(element, {"id", "source", "current"})
        _mapping(row["source"], helpers)
        _port(row["current"], "output", {"open"})
    body_helpers = {name for name, helper in nodes.items() if helper["scope"] == "body"}
    for state in states:
        row = _object(state, {"id", "initial", "current", "next"})
        _mapping(row["initial"], helpers)
        _port(row["current"], "output", {"open"})
        if "input" in _record(row["next"]):
            _port(row["next"], "input", {"close"})
        else:
            _port(row["next"], "output", body_helpers)
    for source in _array(recipe.get("index", [])):
        _port(source, "output", {"open"})
    for binding in _array(recipe.get("openOutputs", [])):
        row = _object(binding, {"target", "source"})
        _port(row["target"], "output", {"open"})
        _port(row["source"], "output", body_helpers)
    outside_helpers = {name for name, helper in nodes.items() if helper["scope"] == "outside"}
    for binding in _array(recipe.get("closeOutputs", [])):
        row = _object(binding, {"target", "source"})
        _port(row["target"], "output", {"close"})
        _port(row["source"], "output", outside_helpers)
    outputs = _array(recipe["outputs"])
    _unique_ids(outputs)
    for output in outputs:
        row = _object(output, {"id", "source", "mode"}, {"target", "statePort"})
        source = _object(row["source"], {"node"}, {"input", "output"})
        if "input" in source:
            _port(source, "input", {"close"})
        else:
            _port(source, "output", helpers)
        if row["mode"] not in ("gather", "compact", "flatten", "last", "state"):
            raise ValueError("unknown Repeat result mode")
        if row["mode"] == "state":
            if _text(row.get("statePort")) not in {state["id"] for state in states}:
                raise ValueError("Repeat state output needs a declared carried input")
        elif "statePort" in row:
            raise ValueError("only state outputs name a carried input")
        if "target" in row:
            _port(row["target"], "output", {"close"})
    if "until" in recipe:
        until = _text(recipe["until"])
        if until not in {output["id"] for output in outputs}:
            raise ValueError("Repeat Until must name a declared output")
    if "count" not in recipe and not elements and "until" not in recipe:
        raise ValueError("Repeat needs a count, an element input or Until with an empty limit")
    for link in _array(case.get("links", [])):
        row = _object(link, {"from", "to"})
        _port(row["from"], "output", helpers | {"open", "close", "$repeat"})
        _port(row["to"], "input", set(nodes) | {"$repeat"})


def validate_repeat_rule(value: object) -> None:
    """Reject malformed import recipes before a pack can offer them."""
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Repeat rules must be JSON data with finite numbers") from None
    _json_data(value)
    rule = _object(
        value,
        {"kind", "from", "open", "pairing", "sourceBody", "openBody", "cases"},
        {"note", "fromVersion", "fromSignature"},
    )
    if rule["kind"] != "repeat":
        raise ValueError("not a Repeat import rule")
    for field in ("from", "open", "note", "fromVersion", "fromSignature"):
        if field in rule:
            _text(rule[field])
    if rule["from"] == rule["open"]:
        raise ValueError("Repeat open and close types must differ")
    pairing = _object(rule["pairing"], {"kind"}, {"input", "output"})
    if pairing["kind"] == "dataflow":
        _object(pairing, {"kind"})
    elif pairing["kind"] == "link":
        _object(pairing, {"kind", "input", "output"})
        _text(pairing["input"])
        _text(pairing["output"])
    else:
        raise ValueError("Repeat pairing is dataflow or link")
    for field in ("sourceBody", "openBody"):
        for row in _array(rule[field]):
            _text(_record(row).get("kind"))
    cases = _array(rule["cases"])
    if not cases:
        raise ValueError("Repeat rules need at least one case")
    for case in cases:
        _case(case)
    if cases[-1].get("when", {"kind": "always"}) != {"kind": "always"}:
        raise ValueError("Repeat rules need a final unconditional case")


@dataclass(frozen=True, init=False)
class RepeatReplacementRule:
    """Validated import data, never a migration for saved native documents.

    Recipes use source ids rather than installed runnable loop nodes. Helpers
    are ordinary schema-backed nodes in the body or outside the Repeat frame.
    """

    _json: str

    def __init__(self, wire: object) -> None:
        validate_repeat_rule(wire)
        data = cast("dict[str, Any]", wire)
        from .model import NodeSchema
        from .wire import SCHEMA_WIRE_VERSION, body_row_from_wire

        sources: dict[str, NodeSchema] = {}
        for name, source, rows in (
            ("close", data["from"], data["sourceBody"]),
            ("open", data["open"], data["openBody"]),
        ):
            sources[name] = NodeSchema(
                source,
                body=tuple(
                    cast("BodyRow", body_row_from_wire(row, SCHEMA_WIRE_VERSION)) for row in rows
                ),
            )
        for case in data["cases"]:
            if "when" in case:
                _predicate(case["when"], sources)
        object.__setattr__(self, "_json", json.dumps(data, allow_nan=False, sort_keys=True))

    @property
    def from_type(self) -> str:
        return cast("str", json.loads(self._json)["from"])

    def to_wire(self) -> dict[str, Any]:
        return cast("dict[str, Any]", json.loads(self._json))


def repeat_rule_from_wire(value: object) -> RepeatReplacementRule:
    return RepeatReplacementRule(value)
