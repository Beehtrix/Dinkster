"""Import-only removal rules with explicit wire joins."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from .replace import ReplacementJoin, joins_from_wire

if TYPE_CHECKING:
    from .body import BodyRow


@dataclass(frozen=True)
class JoinReplacementRule:
    """Removal is either a declared safe import or a person's explicit fix."""

    from_type: str
    apply: Literal["automatic", "fix"]
    joins: tuple[ReplacementJoin, ...]
    source_body: tuple[BodyRow, ...]
    from_version: str = ""
    from_signature: str = ""

    def __post_init__(self) -> None:
        from .model import ImportSourceSchema

        if not isinstance(cast(object, self.from_type), str) or not self.from_type:
            raise ValueError("join rule needs a source type")
        if self.apply not in ("automatic", "fix"):
            raise ValueError("join rule apply must be automatic or fix")
        if not isinstance(cast(object, self.joins), tuple) or not isinstance(
            cast(object, self.source_body), tuple
        ):
            raise ValueError("join rule joins and source body must be tuples")
        source = ImportSourceSchema(self.from_type, body=self.source_body)
        outputs = [join.output for join in self.joins]
        if len(set(outputs)) != len(outputs):
            raise ValueError("join rule names an output more than once")
        for join in self.joins:
            if source.input(join.input) is None or source.output(join.output) is None:
                raise ValueError("join rule refers to an undeclared source port")
        for value in (self.from_version, self.from_signature):
            if not isinstance(cast(object, value), str):
                raise ValueError("join rule version and signature must be strings")

    def to_wire(self) -> dict[str, Any]:
        from .wire import SCHEMA_WIRE_VERSION, body_row_to_wire

        wire: dict[str, Any] = {
            "kind": "join",
            "from": self.from_type,
            "apply": self.apply,
            "joins": [{"input": join.input, "output": join.output} for join in self.joins],
            "sourceBody": [body_row_to_wire(row, SCHEMA_WIRE_VERSION) for row in self.source_body],
        }
        if self.from_version:
            wire["fromVersion"] = self.from_version
        if self.from_signature:
            wire["fromSignature"] = self.from_signature
        return wire


def join_rule_from_wire(value: object) -> JoinReplacementRule:
    from .wire import SCHEMA_WIRE_VERSION, body_row_from_wire

    if not isinstance(value, dict):
        raise ValueError("join rule must be an object")
    data = cast("dict[str, Any]", value)
    required = {"kind", "from", "apply", "joins", "sourceBody"}
    if not required <= data.keys() <= required | {"fromVersion", "fromSignature"}:
        raise ValueError("join rule has missing or unknown fields")
    if data["kind"] != "join":
        raise ValueError("not a join import rule")
    rows = data["sourceBody"]
    if not isinstance(rows, list):
        raise ValueError("join rule sourceBody must be an array")
    if any(not isinstance(row, dict) for row in cast("list[object]", rows)):
        raise ValueError("join rule sourceBody must contain schema rows")
    for key in ("fromVersion", "fromSignature"):
        if key in data and (not isinstance(data[key], str) or not data[key]):
            raise ValueError("join rule version and signature must be non-empty strings")
    return JoinReplacementRule(
        from_type=data["from"],
        apply=data["apply"],
        joins=joins_from_wire(data["joins"]),
        source_body=tuple(
            cast("BodyRow", body_row_from_wire(row, SCHEMA_WIRE_VERSION))
            for row in cast("list[Any]", rows)
        ),
        from_version=data.get("fromVersion", ""),
        from_signature=data.get("fromSignature", ""),
    )
