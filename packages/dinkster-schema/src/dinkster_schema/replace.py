"""Declarative node-replacement rules: pack-declared migration data.

Field-for-field mirror of Dinkster-Frontend's ``replace/model.ts`` (the
frontend document loader and backend graph admission execute these rules,
so both use the same shape - we mirror, never dialect). A rule is DATA: a closed
predicate and transform vocabulary, never code, so rules ship inside schemas,
are testable against golden corpora, and are safe on a wire.

Shape: one rule migrates one source node type (``ReplacementRule.from_type``,
``"from"`` on the wire). Its cases are evaluated top-down against the source
node's document state; the FIRST matching case wins. If no case matches, the
source node stays unchanged. Each case names its own target ``to``,
so one predecessor can fan out to different successors under guards - a rule
carried on a successor's schema is deliberately NOT constrained to target
that schema.

Ordinary mappings reference schema interface ids, including paths materialized
by literal target ``slotVariants`` selections. The additive ``inputFamilies`` and
``outputFamilies`` vocabularies map top-level families without spelling member
paths; input families may address helpers, and the planner preserves source
suffixes and authored order. A rule's ``migration`` names its historical
inputs: source inputs that no installed schema declares, such as paths a node
type retired or the inputs of a foreign node it replaces. Cross-schema reference
checks belong to tooling that can see both schemas (``dinkster doctor``); this
module enforces the closed vocabulary itself.

The vocabulary grows additively (merge/split transforms are later additions,
never reinterpretations); unknown kinds reject at construction and at wire
decode, exactly like the frontend's ``isReplacementRule`` validator.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from .body import BodyRow
    from .model import NodeSchema

PredicateKind = Literal[
    "always",
    "inputConnected",
    "inputControlled",
    "inputTypeNotIn",
    "indexedInputUnconnected",
    "outputConnected",
    "valuePresent",
    "valueEquals",
    "not",
    "all",
    "any",
]
TransformKind = Literal["enumRename", "scale", "field", "prefix"]
MappingSourceKind = Literal["copy", "value", "link", "constant"]
InputFamilyMappingKind = Literal["copy", "members", "spread", "indexed"]
OutputFamilyMappingKind = Literal["copy", "members"]

_INPUT_PREDICATES = frozenset(
    {"inputConnected", "inputControlled", "inputTypeNotIn", "valuePresent", "valueEquals"}
)
_COMPOSITE_PREDICATES = frozenset({"not", "all", "any"})
_STRUCTURAL_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _require_json(value: object, where: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be JSON-serializable data") from None


@dataclass(frozen=True)
class ReplacementPredicate:
    """Closed guard vocabulary, evaluated against the source node's document
    state (connections + stored values). ``of`` holds one child for ``not``
    and any number for ``all``/``any`` (encoded to the wire as a single
    object or an array respectively, matching the TS union)."""

    kind: PredicateKind
    input: str = ""
    value: object = None  # valueEquals only; arbitrary JSON (null included)
    of: tuple[ReplacementPredicate, ...] = ()
    output: str = ""
    types: tuple[str, ...] = ()
    prefix: str = ""
    first: int = 0
    count_input: str = ""
    max: int = 0
    default_count: int | None = None

    def __post_init__(self) -> None:
        if self.kind != "indexedInputUnconnected" and (
            self.prefix
            or self.first != 0
            or self.count_input
            or self.max != 0
            or self.default_count is not None
        ):
            raise ValueError(f"{self.kind} predicate carries no indexed-input fields")
        if self.kind == "inputTypeNotIn":
            if not self.types or not all(
                isinstance(type_id, str)  # pyright: ignore[reportUnnecessaryIsInstance]
                and type_id
                and not any(char.isspace() or char in "*," for char in type_id)
                for type_id in self.types
            ):
                raise ValueError("inputTypeNotIn requires one or more concrete type ids")
        elif self.types:
            raise ValueError(f"{self.kind} predicate carries no types")
        if self.kind != "outputConnected" and self.output:
            raise ValueError(f"{self.kind} predicate carries no output id")
        if self.kind in _INPUT_PREDICATES:
            if not self.input:
                raise ValueError(f"{self.kind} predicate requires an input id")
            if self.of:
                raise ValueError(f"{self.kind} predicate carries no children")
        elif self.kind == "indexedInputUnconnected":
            if self.input or self.of:
                raise ValueError(
                    "indexedInputUnconnected predicate carries no input id or children"
                )
            if (
                not isinstance(cast(object, self.prefix), str)
                or _STRUCTURAL_ID.fullmatch(self.prefix) is None
            ):
                raise ValueError("indexedInputUnconnected requires a structural prefix")
            if not isinstance(cast(object, self.count_input), str) or not self.count_input:
                raise ValueError("indexedInputUnconnected requires a countInput id")
            if (
                type(self.first) is not int
                or self.first < 1
                or type(self.max) is not int
                or self.max < self.first
                or self.max > 10000
                or (self.default_count is not None and type(self.default_count) is not int)
            ):
                raise ValueError(
                    "indexedInputUnconnected requires integer bounds 1 <= first <= max <= 10000"
                )
        elif self.kind == "outputConnected":
            if not self.output:
                raise ValueError("outputConnected predicate requires an output id")
            if self.input or self.of:
                raise ValueError("outputConnected predicate carries no input id or children")
        elif self.kind in _COMPOSITE_PREDICATES:
            if self.input:
                raise ValueError(f"{self.kind} predicate carries no input id")
            if self.kind == "not" and len(self.of) != 1:
                raise ValueError("not predicate requires exactly one child")
        elif self.kind == "always":
            if self.input or self.of:
                raise ValueError("always predicate carries no fields")
        else:
            raise ValueError(f"unknown predicate kind: {self.kind!r}")
        if self.kind == "valueEquals":
            _require_json(self.value, "valueEquals.value")
        elif self.value is not None:
            raise ValueError(f"{self.kind} predicate carries no value")

    @classmethod
    def always(cls) -> ReplacementPredicate:
        return cls(kind="always")

    @classmethod
    def input_connected(cls, input_id: str) -> ReplacementPredicate:
        return cls(kind="inputConnected", input=input_id)

    @classmethod
    def input_controlled(cls, input_id: str) -> ReplacementPredicate:
        """Match a document controller on this source input."""
        return cls(kind="inputControlled", input=input_id)

    @classmethod
    def input_type_not_in(cls, input_id: str, *types: str) -> ReplacementPredicate:
        """Match a saved incoming source-output type outside ``types``.

        Missing, wildcard or ambiguous saved types do not match. Installed
        schemas and runtime values never supply a missing saved type.
        """
        return cls(kind="inputTypeNotIn", input=input_id, types=types)

    @classmethod
    def output_connected(cls, output_id: str) -> ReplacementPredicate:
        return cls(kind="outputConnected", output=output_id)

    @classmethod
    def value_present(cls, input_id: str) -> ReplacementPredicate:
        return cls(kind="valuePresent", input=input_id)

    @classmethod
    def value_equals(cls, input_id: str, value: object) -> ReplacementPredicate:
        return cls(kind="valueEquals", input=input_id, value=value)

    @classmethod
    def not_(cls, child: ReplacementPredicate) -> ReplacementPredicate:
        return cls(kind="not", of=(child,))

    @classmethod
    def all_of(cls, *children: ReplacementPredicate) -> ReplacementPredicate:
        return cls(kind="all", of=children)

    @classmethod
    def any_of(cls, *children: ReplacementPredicate) -> ReplacementPredicate:
        return cls(kind="any", of=children)

    @classmethod
    def indexed_input_unconnected(
        cls,
        *,
        prefix: str,
        first: int,
        count_input: str,
        max: int,
        default_count: int | None = None,
    ) -> ReplacementPredicate:
        return cls(
            kind="indexedInputUnconnected",
            prefix=prefix,
            first=first,
            count_input=count_input,
            max=max,
            default_count=default_count,
        )


@dataclass(frozen=True)
class ValueTransform:
    """Closed value-transform vocabulary. ``enumRename``: a source value
    missing from the map is an ERROR (the frontend's semantics - never a
    silent pass-through). ``scale``: ``value * factor + offset``; a
    non-number source is an ERROR. ``field``: the member at ``path`` inside a
    stored object, such as one number of a box; a path the value does not
    hold leaves the target at its default. ``prefix``: fixed text before a
    stored string; a non-string source is an ERROR."""

    kind: TransformKind
    map: tuple[tuple[str, str | bool], ...] = ()
    factor: float = 1.0
    offset: float = 0.0
    path: tuple[str, ...] = ()
    text: str = ""

    def __post_init__(self) -> None:
        if self.kind != "prefix" and self.text:
            raise ValueError(f"{self.kind} carries no text")
        if self.kind != "field" and self.path:
            raise ValueError(f"{self.kind} carries no path")
        if self.kind == "prefix":
            if self.map or self.factor != 1.0 or self.offset != 0.0:
                raise ValueError("prefix carries only text")
            if not isinstance(self.text, str):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError("prefix text must be a string")
        elif self.kind == "field":
            if self.map or self.factor != 1.0 or self.offset != 0.0:
                raise ValueError("field carries only a path")
            # Author data may arrive untyped despite the annotations.
            if not self.path or not all(
                isinstance(key, str) and key  # pyright: ignore[reportUnnecessaryIsInstance]
                for key in self.path
            ):
                raise ValueError("field path is one or more non-empty keys")
        elif self.kind == "enumRename":
            if self.factor != 1.0 or self.offset != 0.0:
                raise ValueError("enumRename carries no factor/offset")
            for source, target in self.map:
                # Author data may arrive untyped despite the annotations.
                if not isinstance(source, str) or not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
                    target, str | bool
                ):
                    raise ValueError("enumRename maps strings to strings or booleans")
        elif self.kind == "scale":
            if self.map:
                raise ValueError("scale carries no map")
            try:
                finite = (
                    type(self.factor) in (int, float)
                    and type(self.offset) in (int, float)
                    and math.isfinite(self.factor)
                    and math.isfinite(self.offset)
                )
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError("scale factor and offset must be finite numbers")
        else:
            raise ValueError(f"unknown transform kind: {self.kind!r}")

    @classmethod
    def enum_rename(cls, mapping: Mapping[str, str | bool]) -> ValueTransform:
        return cls(kind="enumRename", map=tuple(mapping.items()))

    @classmethod
    def scale(cls, factor: float, offset: float = 0.0) -> ValueTransform:
        return cls(kind="scale", factor=factor, offset=offset)

    @classmethod
    def field(cls, *path: str) -> ValueTransform:
        return cls(kind="field", path=path)

    @classmethod
    def prefix(cls, text: str) -> ValueTransform:
        return cls(kind="prefix", text=text)

    def pick(self, value: object) -> tuple[bool, object]:
        """The member at ``path``, and whether the value holds it."""
        for key in self.path:
            if not isinstance(value, Mapping) or key not in value:
                return False, None
            value = cast("Mapping[str, object]", value)[key]
        return True, value


@dataclass(frozen=True)
class MappingSource:
    """What feeds one target input or stored State row. ``copy`` moves the incoming connection
    AND copies the stored value (the workhorse); ``value`` copies only the
    stored value (optionally transformed, never moves links); ``link`` moves
    only the connection; ``constant`` writes a literal. State rows accept values,
    never connections; a connected ``copy`` is rejected by the planner.
    Explicit ``copy`` mappings may retain declared inactive non-family inputs
    in saved documents without selecting their branch. Executable graphs omit
    those inactive inputs and their seed policies."""

    kind: MappingSourceKind
    input: str = ""
    transform: ValueTransform | None = None
    value: object = None  # constant only; arbitrary JSON (null included)

    def __post_init__(self) -> None:
        if self.kind in ("copy", "value", "link"):
            if not self.input:
                raise ValueError(f"{self.kind} mapping requires a source input id")
            if self.value is not None:
                raise ValueError(f"{self.kind} mapping carries no constant value")
            if self.transform is not None and self.kind != "value":
                raise ValueError(f"{self.kind} mapping carries no transform")
        elif self.kind == "constant":
            if self.input or self.transform is not None:
                raise ValueError("constant mapping carries only a value")
            _require_json(self.value, "constant.value")
        else:
            raise ValueError(f"unknown mapping source kind: {self.kind!r}")

    @classmethod
    def copy(cls, input_id: str) -> MappingSource:
        return cls(kind="copy", input=input_id)

    @classmethod
    def from_value(cls, input_id: str, transform: ValueTransform | None = None) -> MappingSource:
        return cls(kind="value", input=input_id, transform=transform)

    @classmethod
    def link(cls, input_id: str) -> MappingSource:
        return cls(kind="link", input=input_id)

    @classmethod
    def constant(cls, value: object) -> MappingSource:
        return cls(kind="constant", value=value)


@dataclass(frozen=True)
class InputFamilyMember:
    """One explicit member created in a dynamic target input family."""

    suffix: str
    inputs: tuple[tuple[str, MappingSource], ...]

    def __post_init__(self) -> None:
        if _STRUCTURAL_ID.fullmatch(self.suffix) is None:
            raise ValueError(f"invalid input family member suffix: {self.suffix!r}")
        input_ids = [input_id for input_id, _ in self.inputs]
        if len(set(input_ids)) != len(input_ids):
            raise ValueError(f"input family member {self.suffix!r} has duplicate input mappings")
        for input_id in input_ids:
            if _STRUCTURAL_ID.fullmatch(input_id) is None:
                raise ValueError(f"invalid input family template input id: {input_id!r}")

    @classmethod
    def build(cls, suffix: str, *, inputs: Mapping[str, MappingSource]) -> InputFamilyMember:
        return cls(suffix=suffix, inputs=tuple(inputs.items()))


@dataclass(frozen=True)
class InputFamilyMapping:
    """A top-level dynamic target-family mapping.

    ``copy`` preserves source-family suffixes by default. ``targetPositions``
    maps authored order to target naming positions. ``members`` creates an
    explicit ordered target member list from ordinary static source inputs.
    ``spread`` makes one member per item of the list stored in
    ``source_input``, in list order; ``member_input`` names the template input
    that takes the item in a group of records and is empty in a group of
    values. Items are stored as given; only the target group's member limit
    drops any.
    """

    kind: InputFamilyMappingKind
    source_family: str = ""
    inputs: tuple[tuple[str, MappingSource], ...] = ()
    members: tuple[InputFamilyMember, ...] = ()
    source_template: tuple[str, ...] = ()
    member_ids: Literal["targetPositions"] | None = None
    source_input: str = ""
    member_input: str = ""
    member_prefix: str = ""
    member_first: int = 0
    source_prefix: str = ""
    source_first: int = 0
    count: int = 0

    def __post_init__(self) -> None:
        if self.member_ids is not None and self.member_ids != "targetPositions":
            raise ValueError("input family member ids must be targetPositions or omitted")
        if self.kind != "spread" and self.source_input:
            raise ValueError(f"{self.kind} input family mapping carries no spread input")
        if self.kind not in ("spread", "indexed") and self.member_input:
            raise ValueError(f"{self.kind} input family mapping carries no member input")
        if self.kind != "indexed" and (
            self.member_prefix
            or self.member_first != 0
            or self.source_prefix
            or self.source_first != 0
            or self.count != 0
        ):
            raise ValueError(f"{self.kind} input family mapping carries no indexed fields")
        if self.kind == "spread":
            if (
                self.source_family
                or self.inputs
                or self.members
                or self.source_template
                or self.member_ids is not None
            ):
                raise ValueError("spread input family mapping carries only its inputs")
            if _STRUCTURAL_ID.fullmatch(self.source_input) is None:
                raise ValueError("spread input family mapping requires a source input id")
            if self.member_input and _STRUCTURAL_ID.fullmatch(self.member_input) is None:
                raise ValueError(f"invalid spread member input id: {self.member_input!r}")
        elif self.kind == "indexed":
            if (
                self.source_family
                or self.inputs
                or self.members
                or self.source_template
                or self.member_ids is not None
                or self.source_input
            ):
                raise ValueError("indexed input family mapping carries only indexed fields")
            if not isinstance(cast(object, self.member_prefix), str) or (
                self.member_prefix and _STRUCTURAL_ID.fullmatch(self.member_prefix) is None
            ):
                raise ValueError("indexed input family mapping requires a structural memberPrefix")
            if (
                not isinstance(cast(object, self.member_input), str)
                or _STRUCTURAL_ID.fullmatch(self.member_input) is None
            ):
                raise ValueError("indexed input family mapping requires a structural memberInput")
            if (
                not isinstance(cast(object, self.source_prefix), str)
                or _STRUCTURAL_ID.fullmatch(self.source_prefix) is None
            ):
                raise ValueError("indexed input family mapping requires a structural sourcePrefix")
            if (
                type(self.member_first) is not int
                or self.member_first < 0
                or type(self.source_first) is not int
                or self.source_first < 0
                or type(self.count) is not int
                or not 1 <= self.count <= 10000
            ):
                raise ValueError(
                    "indexed input family mapping requires non-negative starts and count 1..10000"
                )
            if _STRUCTURAL_ID.fullmatch(f"{self.member_prefix}{self.member_first}") is None:
                raise ValueError(
                    "indexed input family mapping member suffix must be a structural id"
                )
        elif self.kind == "copy":
            if _STRUCTURAL_ID.fullmatch(self.source_family) is None:
                raise ValueError("copy input family mapping requires a source family id")
            if not self.inputs:
                raise ValueError("copy input family mapping requires template input mappings")
            if self.members:
                raise ValueError("copy input family mapping carries no explicit members")
        elif self.kind == "members":
            if (
                self.source_family
                or self.inputs
                or self.source_template
                or self.member_ids is not None
            ):
                raise ValueError("members input family mapping carries only explicit members")
            if not self.members:
                raise ValueError("members input family mapping requires explicit members")
            suffixes = [member.suffix for member in self.members]
            if len(set(suffixes)) != len(suffixes):
                raise ValueError("members input family mapping has duplicate suffixes")
        else:
            raise ValueError(f"unknown input family mapping kind: {self.kind!r}")
        input_ids = [input_id for input_id, _ in self.inputs]
        if len(set(input_ids)) != len(input_ids):
            raise ValueError("copy input family mapping has duplicate input mappings")
        for input_id in input_ids:
            if _STRUCTURAL_ID.fullmatch(input_id) is None:
                raise ValueError(f"invalid input family template input id: {input_id!r}")
        if not isinstance(self.source_template, tuple):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("source template must be a tuple of input ids")
        for input_id in self.source_template:
            if not isinstance(input_id, str) or _STRUCTURAL_ID.fullmatch(input_id) is None:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError("source template requires structural input ids")
        if len(set(self.source_template)) != len(self.source_template):
            raise ValueError("source template has duplicate input ids")
        if self.source_template:
            for _, mapping in self.inputs:
                if mapping.kind != "constant" and mapping.input not in self.source_template:
                    raise ValueError("mapping input is not declared in source template")

    @classmethod
    def copy(
        cls,
        source_family: str,
        *,
        inputs: Mapping[str, MappingSource],
        source_template: Sequence[str] = (),
        member_ids: Literal["targetPositions"] | None = None,
    ) -> InputFamilyMapping:
        if isinstance(source_template, str):
            raise ValueError("source template must be a sequence of input ids, not a string")
        return cls(
            kind="copy",
            source_family=source_family,
            inputs=tuple(inputs.items()),
            source_template=tuple(source_template),
            member_ids=member_ids,
        )

    @classmethod
    def from_members(cls, *members: InputFamilyMember) -> InputFamilyMapping:
        return cls(kind="members", members=members)

    @classmethod
    def spread(cls, source_input: str, *, member_input: str = "") -> InputFamilyMapping:
        return cls(kind="spread", source_input=source_input, member_input=member_input)

    @classmethod
    def indexed(
        cls,
        *,
        member_prefix: str,
        member_first: int,
        member_input: str,
        source_prefix: str,
        source_first: int,
        count: int,
    ) -> InputFamilyMapping:
        return cls(
            kind="indexed",
            member_prefix=member_prefix,
            member_first=member_first,
            member_input=member_input,
            source_prefix=source_prefix,
            source_first=source_first,
            count=count,
        )

    def expand_members(self) -> tuple[InputFamilyMember, ...]:
        if self.kind == "members":
            return self.members
        if self.kind != "indexed":
            raise ValueError(f"{self.kind} input family mapping has no explicit member list")
        return tuple(
            InputFamilyMember(
                suffix=f"{self.member_prefix}{self.member_first + index}",
                inputs=(
                    (
                        self.member_input,
                        MappingSource.copy(f"{self.source_prefix}{self.source_first + index}"),
                    ),
                ),
            )
            for index in range(self.count)
        )


@dataclass(frozen=True)
class OutputFamilyMember:
    """One explicit member created in a dynamic target output family."""

    suffix: str
    output: str

    def __post_init__(self) -> None:
        if (
            not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
                self.suffix, str
            )
            or _STRUCTURAL_ID.fullmatch(self.suffix) is None
        ):
            raise ValueError(f"invalid output family member suffix: {self.suffix!r}")
        if (
            not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
                self.output, str
            )
            or _STRUCTURAL_ID.fullmatch(self.output) is None
        ):
            raise ValueError(f"invalid source output id: {self.output!r}")


@dataclass(frozen=True)
class OutputFamilyMapping:
    """A top-level dynamic target-output-family mapping.

    ``copy`` preserves every source-family suffix and member order.
    ``members`` creates an explicit ordered target member list from ordinary
    static source outputs.
    """

    kind: OutputFamilyMappingKind
    source_family: str = ""
    members: tuple[OutputFamilyMember, ...] = ()

    def __post_init__(self) -> None:
        if self.kind == "copy":
            if _STRUCTURAL_ID.fullmatch(self.source_family) is None:
                raise ValueError("copy output family mapping requires a source family id")
            if self.members:
                raise ValueError("copy output family mapping carries no explicit members")
        elif self.kind == "members":
            if self.source_family:
                raise ValueError("members output family mapping carries only explicit members")
            if not self.members:
                raise ValueError("members output family mapping requires explicit members")
            suffixes = [member.suffix for member in self.members]
            if len(set(suffixes)) != len(suffixes):
                raise ValueError("members output family mapping has duplicate suffixes")
        else:
            raise ValueError(f"unknown output family mapping kind: {self.kind!r}")

    @classmethod
    def copy(cls, source_family: str) -> OutputFamilyMapping:
        return cls(kind="copy", source_family=source_family)

    @classmethod
    def from_members(cls, *members: OutputFamilyMember) -> OutputFamilyMapping:
        return cls(kind="members", members=members)


@dataclass(frozen=True)
class ReplacementNode:
    """One helper node created by a replacement case."""

    type: str
    values: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
                self.type, str
            )
            or not self.type
        ):
            raise ValueError("replacement helper requires a node type")
        keys = [key for key, _ in self.values]
        if len(set(keys)) != len(keys):
            raise ValueError("replacement helper has duplicate value ids")
        for key, value in self.values:
            if not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
                key, str
            ):
                raise ValueError("replacement helper value ids must be strings")
            if any(_STRUCTURAL_ID.fullmatch(segment) is None for segment in key.split(".")):
                raise ValueError("replacement helper has an invalid value id")
            _require_json(value, f"replacement helper value {key!r}")

    @classmethod
    def build(cls, type: str, *, values: Mapping[str, object] | None = None) -> ReplacementNode:
        return cls(type=type, values=tuple((values or {}).items()))


@dataclass(frozen=True)
class ReplacementLink:
    """One internal connection from an output address to an input address."""

    from_address: str  # "from" on the wire (Python keyword)
    to: str


def _address_local_id(address: str, local_ids: frozenset[str], helpers_enabled: bool) -> str | None:
    if (
        not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
            address, str
        )
        or not address
    ):
        raise ValueError(f"invalid replacement address: {address!r}")
    if not helpers_enabled:
        return None
    parts = address.split(":")
    if len(parts) == 1:
        return None
    if (
        len(parts) != 2
        or not parts[0]
        or not parts[1]
        or _STRUCTURAL_ID.fullmatch(parts[0]) is None
        or parts[0] not in local_ids
    ):
        raise ValueError(f"invalid replacement address: {address!r}")
    return parts[0]


@dataclass(frozen=True)
class ReplacementJoin:
    """A source output that forwards its named source input unchanged."""

    input: str
    output: str

    def __post_init__(self) -> None:
        for value in (self.input, self.output):
            if not isinstance(cast(object, value), str) or not value:
                raise ValueError("replacement joins need non-empty input and output ids")


@dataclass(frozen=True)
class IndexedInputChain:
    """Fold source inputs prefix_1..prefix_N through bounded target groups."""

    count_input: str
    min_count: int
    max_count: int
    source_prefix: str
    target_family: str
    target_member: str
    member_prefix: str
    capacity: int

    def __post_init__(self) -> None:
        for value in (
            self.count_input,
            self.source_prefix,
            self.target_family,
            self.target_member,
            self.member_prefix,
        ):
            if not isinstance(cast(object, value), str) or _STRUCTURAL_ID.fullmatch(value) is None:
                raise ValueError("indexed input chain requires structural ids")
        if (
            type(self.min_count) is not int
            or type(self.max_count) is not int
            or not 2 <= self.min_count <= self.max_count <= 1000
            or type(self.capacity) is not int
            or not 2 <= self.capacity <= 512
        ):
            raise ValueError("indexed input chain requires counts 2..1000 and capacity 2..512")


@dataclass(frozen=True)
class ReplacementNotice:
    """Conditional loss notice attached to a replacement case."""

    when: ReplacementPredicate
    text: str
    inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.when), ReplacementPredicate):
            raise ValueError("replacement notice when must be a ReplacementPredicate")
        if not isinstance(cast(object, self.text), str) or not self.text:
            raise ValueError("replacement notice text must be a non-empty string")
        if not isinstance(cast(object, self.inputs), tuple) or any(
            not isinstance(cast(object, input_id), str)
            or any(_STRUCTURAL_ID.fullmatch(part) is None for part in input_id.split("."))
            for input_id in self.inputs
        ):
            raise ValueError("replacement notice inputs must be structural input ids")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("replacement notice inputs must be unique")


@dataclass(frozen=True)
class DiscardInputRange:
    """Inclusive indexed range ``prefix + first`` .. ``prefix + last`` of discarded inputs."""

    prefix: str
    first: int
    last: int

    def __post_init__(self) -> None:
        if (
            not isinstance(cast(object, self.prefix), str)
            or _STRUCTURAL_ID.fullmatch(self.prefix) is None
        ):
            raise ValueError("discard input range requires a structural prefix")
        if (
            type(self.first) is not int
            or self.first < 0
            or type(self.last) is not int
            or self.last < self.first
            or self.last - self.first > 10000
        ):
            raise ValueError("discard input range requires integer bounds 0 <= first <= last")

    def expand(self) -> tuple[str, ...]:
        return tuple(f"{self.prefix}{index}" for index in range(self.first, self.last + 1))


@dataclass(frozen=True)
class ReplacementCase:
    """One guarded migration target. The primary ``to`` node keeps the source
    document id; optional ``nodes`` are helpers addressed as ``localId:port``.
    ``slot_variants`` selects dynamic target constructs by materialized path,
    ``inputs`` maps target input addresses to mapping sources,
    ``input_families`` maps top-level primary or helper families while
    ``output_families`` maps primary-node families, ``links`` wire target nodes
    internally, and ``outputs`` maps
    target output addresses to SOURCE output ids. Unmapped primary/helper
    inputs get declared defaults written explicitly by the frontend planner.
    ``discard_inputs`` names source connections deliberately ignored by a case.
    ``warning_inputs`` names only the discarded inputs explained by ``warning``;
    omitted coverage leaves every discarded wire's generic notice intact.
    A source output referenced by two entries is an error here (fan-in would
    duplicate links); a source output whose live links no entry consumes is
    the frontend's review-forcing warning, not ours to detect (it needs
    document state)."""

    to: str
    when: ReplacementPredicate | None = None
    nodes: tuple[tuple[str, ReplacementNode], ...] | None = None
    inputs: tuple[tuple[str, MappingSource], ...] = ()
    input_families: tuple[tuple[str, InputFamilyMapping], ...] = ()
    output_families: tuple[tuple[str, OutputFamilyMapping], ...] = ()
    links: tuple[ReplacementLink, ...] = ()
    outputs: tuple[tuple[str, str], ...] = ()
    slot_variants: tuple[tuple[str, str], ...] = ()
    warning: str = ""
    discard_inputs: tuple[str, ...] = ()
    discard_input_ranges: tuple[DiscardInputRange, ...] = ()
    warning_inputs: tuple[str, ...] = ()
    notices: tuple[ReplacementNotice, ...] = ()
    joins: tuple[ReplacementJoin, ...] = ()
    indexed_inputs: IndexedInputChain | None = None

    @property
    def all_discard_inputs(self) -> tuple[str, ...]:
        if not self.discard_input_ranges:
            return self.discard_inputs
        expanded: list[str] = list(self.discard_inputs)
        for item in self.discard_input_ranges:
            expanded.extend(item.expand())
        return tuple(expanded)

    def __post_init__(self) -> None:
        if not self.to:
            raise ValueError("replacement case requires a target node type")
        if self.indexed_inputs is not None:
            if not isinstance(cast(object, self.indexed_inputs), IndexedInputChain):
                raise ValueError("indexed_inputs must be an IndexedInputChain")
            if (
                self.nodes is not None
                or self.links
                or self.input_families
                or self.output_families
                or self.joins
                or len(self.outputs) != 1
                or _STRUCTURAL_ID.fullmatch(self.outputs[0][0]) is None
            ):
                raise ValueError("indexed input chain requires one output and no explicit topology")
        if not isinstance(cast("object", self.warning), str):
            raise ValueError("replacement case warning must be a string")
        if not isinstance(cast(object, self.discard_inputs), tuple) or any(
            not isinstance(cast(object, input_id), str)
            or any(_STRUCTURAL_ID.fullmatch(part) is None for part in input_id.split("."))
            for input_id in self.discard_inputs
        ):
            raise ValueError("replacement discarded inputs must be structural input ids")
        if not isinstance(cast(object, self.discard_input_ranges), tuple) or any(
            not isinstance(cast(object, item), DiscardInputRange)
            for item in self.discard_input_ranges
        ):
            raise ValueError(
                "replacement discard_input_ranges must contain DiscardInputRange items"
            )
        all_discarded = self.all_discard_inputs
        if len(set(all_discarded)) != len(all_discarded):
            raise ValueError("replacement discarded inputs must be unique")
        discarded_set = frozenset(all_discarded)
        if not isinstance(cast(object, self.warning_inputs), tuple) or any(
            not isinstance(cast(object, input_id), str) or input_id not in discarded_set
            for input_id in self.warning_inputs
        ):
            raise ValueError("replacement warning inputs must name discarded inputs")
        if len(set(self.warning_inputs)) != len(self.warning_inputs):
            raise ValueError("replacement warning inputs must be unique")
        if not isinstance(cast(object, self.notices), tuple) or any(
            not isinstance(cast(object, notice), ReplacementNotice) for notice in self.notices
        ):
            raise ValueError("replacement notices must contain ReplacementNotice items")
        if any(
            input_id not in discarded_set for notice in self.notices for input_id in notice.inputs
        ):
            raise ValueError("replacement notice inputs must name discarded inputs")
        if any(
            mapping.kind in ("copy", "link") and mapping.input in discarded_set
            for _, mapping in self.inputs
        ) or any(
            mapping.kind in ("copy", "link") and mapping.input in discarded_set
            for _, family_mapping in self.input_families
            if family_mapping.kind in ("members", "indexed")
            for member in family_mapping.expand_members()
            for _, mapping in member.inputs
        ):
            raise ValueError("replacement cannot both map and discard an input connection")
        local_id_list = [local_id for local_id, _ in self.nodes or ()]
        if len(set(local_id_list)) != len(local_id_list):
            raise ValueError(f"case -> {self.to}: duplicate helper local id")
        if any(_STRUCTURAL_ID.fullmatch(local_id) is None for local_id in local_id_list):
            raise ValueError(f"case -> {self.to}: invalid helper local id")
        local_ids = frozenset(local_id_list)
        helpers_enabled = self.nodes is not None
        slot_variant_addresses = [address for address, _ in self.slot_variants]
        if len(set(slot_variant_addresses)) != len(slot_variant_addresses):
            raise ValueError(f"case -> {self.to}: duplicate slot variant address")
        for address, choice in self.slot_variants:
            local_id = _address_local_id(address, local_ids, helpers_enabled)
            path = address.split(":", 1)[1] if local_id is not None else address
            if any(_STRUCTURAL_ID.fullmatch(segment) is None for segment in path.split(".")):
                raise ValueError(f"case -> {self.to}: invalid slot variant path")
            choice_value = cast(object, choice)
            if not isinstance(choice_value, str) or not choice_value:
                raise ValueError(f"case -> {self.to}: slot variant must be a non-empty string")
        target_inputs = [target for target, _ in self.inputs]
        if len(set(target_inputs)) != len(target_inputs):
            raise ValueError(f"case -> {self.to}: duplicate target input mapping")
        for target in target_inputs:
            _address_local_id(target, local_ids, helpers_enabled)
        target_families = [target for target, _ in self.input_families]
        if len(set(target_families)) != len(target_families):
            raise ValueError(f"case -> {self.to}: duplicate target input family mapping")
        for target in target_families:
            local_id = _address_local_id(target, local_ids, helpers_enabled)
            family_id = target.split(":", 1)[1] if local_id is not None else target
            if _STRUCTURAL_ID.fullmatch(family_id) is None:
                raise ValueError(f"case -> {self.to}: invalid target input family id")
        target_output_families = [target for target, _ in self.output_families]
        if len(set(target_output_families)) != len(target_output_families):
            raise ValueError(f"case -> {self.to}: duplicate target output family mapping")
        for target in target_output_families:
            if _STRUCTURAL_ID.fullmatch(target) is None:
                raise ValueError(f"case -> {self.to}: invalid target output family id")
        for link in self.links:
            _address_local_id(link.from_address, local_ids, helpers_enabled)
            _address_local_id(link.to, local_ids, helpers_enabled)
        fed = set(target_inputs)
        for link in self.links:
            if link.to in fed:
                raise ValueError(f"case -> {self.to}: target input {link.to!r} has two feeders")
            fed.add(link.to)
        target_outputs = [target for target, _ in self.outputs]
        if len(set(target_outputs)) != len(target_outputs):
            raise ValueError(f"case -> {self.to}: duplicate target output mapping")
        for target in target_outputs:
            _address_local_id(target, local_ids, helpers_enabled)
        source_outputs = [source for _, source in self.outputs]
        source_outputs.extend(
            member.output
            for _, mapping in self.output_families
            if mapping.kind == "members"
            for member in mapping.members
        )
        source_outputs.extend(join.output for join in self.joins)
        if len(set(source_outputs)) != len(source_outputs):
            raise ValueError(
                f"case -> {self.to}: a source output feeds two target outputs "
                "(fan-in would duplicate links)"
            )
        source_output_families = [
            mapping.source_family for _, mapping in self.output_families if mapping.kind == "copy"
        ]
        if len(set(source_output_families)) != len(source_output_families):
            raise ValueError(
                f"case -> {self.to}: a source output family feeds two target families "
                "(fan-in would duplicate links)"
            )
        edges: dict[str, set[str]] = {}
        for link in self.links:
            source = _address_local_id(link.from_address, local_ids, helpers_enabled) or ""
            target = _address_local_id(link.to, local_ids, helpers_enabled) or ""
            edges.setdefault(source, set()).add(target)
        incoming = dict.fromkeys(("", *local_ids), 0)
        for targets in edges.values():
            for target in targets:
                incoming[target] += 1
        ready = [node for node, count in incoming.items() if count == 0]
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for target in edges.get(node, ()):
                incoming[target] -= 1
                if incoming[target] == 0:
                    ready.append(target)
        if visited != len(incoming):
            raise ValueError(f"case -> {self.to}: internal links must be acyclic")

    @classmethod
    def build(
        cls,
        to: str,
        *,
        when: ReplacementPredicate | None = None,
        nodes: Mapping[str, ReplacementNode] | None = None,
        slot_variants: Mapping[str, str] | None = None,
        inputs: Mapping[str, MappingSource] | None = None,
        input_families: Mapping[str, InputFamilyMapping] | None = None,
        output_families: Mapping[str, OutputFamilyMapping] | None = None,
        links: Sequence[ReplacementLink] = (),
        outputs: Mapping[str, str] | None = None,
        warning: str = "",
        discard_inputs: Sequence[str] = (),
        discard_input_ranges: Sequence[DiscardInputRange] = (),
        warning_inputs: Sequence[str] = (),
        notices: Sequence[ReplacementNotice] = (),
        joins: Sequence[ReplacementJoin] = (),
        indexed_inputs: IndexedInputChain | None = None,
    ) -> ReplacementCase:
        """Ergonomic constructor: plain dicts in, canonical tuples stored."""
        return cls(
            to=to,
            when=when,
            nodes=None if nodes is None else tuple(nodes.items()),
            slot_variants=tuple((slot_variants or {}).items()),
            inputs=tuple((inputs or {}).items()),
            input_families=tuple((input_families or {}).items()),
            output_families=tuple((output_families or {}).items()),
            links=tuple(links),
            outputs=tuple((outputs or {}).items()),
            warning=warning,
            discard_inputs=tuple(discard_inputs),
            discard_input_ranges=tuple(discard_input_ranges),
            warning_inputs=tuple(warning_inputs),
            notices=tuple(notices),
            joins=tuple(joins),
            indexed_inputs=indexed_inputs,
        )

    def expand_indexed_inputs(self, count: object) -> ReplacementCase:
        """Materialize only the saved count, never the declared count range."""
        chain = self.indexed_inputs
        if chain is None:
            return self
        if type(count) is not int or not chain.min_count <= count <= chain.max_count:
            raise ValueError("indexed input count is outside its declared integer range")
        output, source_output = self.outputs[0]
        families: dict[str, InputFamilyMapping] = {}
        nodes: dict[str, ReplacementNode] = {}
        links: list[ReplacementLink] = []
        variants: dict[str, str] = {}
        inputs: dict[str, MappingSource] = {}
        previous = ""
        start = 1
        while start <= count:
            helper = "" if start == 1 else f"batch{start}"
            prefix = f"{helper}:" if helper else ""
            offset = int(bool(helper))
            if helper:
                nodes[helper] = ReplacementNode.build(self.to)
                links.append(
                    ReplacementLink(
                        f"{previous}{output}",
                        f"{prefix}{chain.target_family}.{chain.member_prefix}0",
                    )
                )
            end = min(count + 1, start + chain.capacity - offset)
            families[f"{prefix}{chain.target_family}"] = InputFamilyMapping.from_members(
                *(
                    (InputFamilyMember.build(f"{chain.member_prefix}0", inputs={}),)
                    if helper
                    else ()
                ),
                *(
                    InputFamilyMember.build(
                        f"{chain.member_prefix}{index - start + offset}",
                        inputs={
                            chain.target_member: MappingSource.copy(
                                f"{chain.source_prefix}_{index}"
                            )
                        },
                    )
                    for index in range(start, end)
                ),
            )
            variants.update((f"{prefix}{key}", value) for key, value in self.slot_variants)
            inputs.update((f"{prefix}{key}", value) for key, value in self.inputs)
            previous = prefix
            start = end
        return replace(
            self,
            indexed_inputs=None,
            nodes=tuple(nodes.items()),
            links=tuple(links),
            input_families=tuple(families.items()),
            slot_variants=tuple(variants.items()),
            inputs=tuple(inputs.items()),
            outputs=((f"{previous}{output}", source_output),),
        )

    @property
    def unconditional(self) -> bool:
        return self.when is None or self.when.kind == "always"


@dataclass(frozen=True)
class ReplacementMigration:
    """Historical inputs: source inputs that no installed schema declares."""

    historical_inputs: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
                self.historical_inputs, tuple
            )
            or not self.historical_inputs
        ):
            raise ValueError("replacement migration requires historical input ids")
        if len(set(self.historical_inputs)) != len(self.historical_inputs):
            raise ValueError("replacement migration has duplicate historical input ids")
        for input_id in self.historical_inputs:
            if not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
                input_id, str
            ) or any(_STRUCTURAL_ID.fullmatch(segment) is None for segment in input_id.split(".")):
                raise ValueError(f"invalid historical input id: {input_id!r}")


@dataclass(frozen=True)
class ReplacementRule:
    """One rule migrates one source node type. Cases evaluate top-down,
    first match wins, and a node with no matching case stays unchanged."""

    from_type: str  # "from" on the wire (Python keyword)
    cases: tuple[ReplacementCase, ...] = ()
    note: str = ""  # human note surfaced in diagnostics/review
    migration: ReplacementMigration | None = None
    from_signature: str = ""
    from_version: str = ""
    source_body: tuple[BodyRow, ...] | None = None
    preset_name: str = ""
    preset_category: str = ""
    preset_search_terms: tuple[str, ...] = ()
    preset_searchable: bool = True

    def __post_init__(self) -> None:
        for field_name, value in (
            ("from_signature", self.from_signature),
            ("from_version", self.from_version),
            ("preset_name", self.preset_name),
            ("preset_category", self.preset_category),
        ):
            if not isinstance(value, str):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError(f"replacement rule {field_name} must be a string")
        if not self.from_type:
            raise ValueError("replacement rule requires a source node type")
        if not isinstance(cast(object, self.preset_searchable), bool):
            raise ValueError("preset searchable must be a boolean")
        if not isinstance(cast(object, self.preset_search_terms), tuple) or any(
            not isinstance(cast(object, term), str) or not term for term in self.preset_search_terms
        ):
            raise ValueError("preset search terms must be non-empty strings")
        if self.preset_name and (
            self.source_body is None
            or len(self.cases) != 1
            or not self.cases[0].unconditional
            or self.cases[0].nodes is not None
            or self.cases[0].links
            or self.cases[0].joins
            or self.cases[0].indexed_inputs is not None
        ):
            raise ValueError("a preset requires a source body and one unconditional operation")
        if self.source_body is not None:
            from .model import ImportSourceSchema

            if not isinstance(self.source_body, tuple):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError("replacement rule source_body must be a tuple of schema rows")
            ImportSourceSchema(self.from_type, body=self.source_body)
        if not self.cases and not self.note.strip():
            # A rule without cases migrates nothing; its note is what it says.
            raise ValueError(f"rule for {self.from_type}: a rule without cases needs a note")
        if self.migration is not None and not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]
            self.migration, ReplacementMigration
        ):
            raise ValueError("replacement rule migration must be ReplacementMigration")


# -- wire encoding (exact field names of replace/model.ts) --------------------


def predicate_to_wire(predicate: ReplacementPredicate) -> dict[str, object]:
    wire: dict[str, object] = {"kind": predicate.kind}
    if predicate.kind in _INPUT_PREDICATES:
        wire["input"] = predicate.input
    if predicate.kind == "inputTypeNotIn":
        wire["types"] = list(predicate.types)
    if predicate.kind == "outputConnected":
        wire["output"] = predicate.output
    if predicate.kind == "indexedInputUnconnected":
        wire["prefix"] = predicate.prefix
        wire["first"] = predicate.first
        wire["countInput"] = predicate.count_input
        wire["max"] = predicate.max
        if predicate.default_count is not None:
            wire["defaultCount"] = predicate.default_count
    if predicate.kind == "valueEquals":
        wire["value"] = predicate.value
    if predicate.kind == "not":
        wire["of"] = predicate_to_wire(predicate.of[0])
    elif predicate.kind in ("all", "any"):
        wire["of"] = [predicate_to_wire(child) for child in predicate.of]
    return wire


def transform_to_wire(transform: ValueTransform) -> dict[str, object]:
    if transform.kind == "prefix":
        return {"kind": "prefix", "text": transform.text}
    if transform.kind == "enumRename":
        return {"kind": "enumRename", "map": dict(transform.map)}
    if transform.kind == "field":
        return {"kind": "field", "path": list(transform.path)}
    wire: dict[str, object] = {"kind": "scale", "factor": transform.factor}
    if transform.offset != 0.0:
        wire["offset"] = transform.offset
    return wire


def mapping_source_to_wire(source: MappingSource) -> dict[str, object]:
    wire: dict[str, object] = {"kind": source.kind}
    if source.kind == "constant":
        wire["value"] = source.value
    else:
        wire["input"] = source.input
    if source.transform is not None:
        wire["transform"] = transform_to_wire(source.transform)
    return wire


def input_family_member_to_wire(member: InputFamilyMember) -> dict[str, object]:
    return {
        "suffix": member.suffix,
        "inputs": {target: mapping_source_to_wire(source) for target, source in member.inputs},
    }


def input_family_mapping_to_wire(mapping: InputFamilyMapping) -> dict[str, object]:
    if mapping.kind == "copy":
        wire: dict[str, object] = {
            "kind": "copy",
            "sourceFamily": mapping.source_family,
            "inputs": {target: mapping_source_to_wire(source) for target, source in mapping.inputs},
        }
        if mapping.source_template:
            wire["sourceTemplate"] = {"inputs": list(mapping.source_template)}
        if mapping.member_ids is not None:
            wire["memberIds"] = mapping.member_ids
        return wire
    if mapping.kind == "spread":
        spread: dict[str, object] = {"kind": "spread", "input": mapping.source_input}
        if mapping.member_input:
            spread["member"] = mapping.member_input
        return spread
    if mapping.kind == "indexed":
        return {
            "kind": "indexed",
            "memberPrefix": mapping.member_prefix,
            "memberFirst": mapping.member_first,
            "memberInput": mapping.member_input,
            "sourcePrefix": mapping.source_prefix,
            "sourceFirst": mapping.source_first,
            "count": mapping.count,
        }
    return {
        "kind": "members",
        "members": [input_family_member_to_wire(member) for member in mapping.members],
    }


def output_family_mapping_to_wire(mapping: OutputFamilyMapping) -> dict[str, object]:
    if mapping.kind == "copy":
        return {"kind": "copy", "sourceFamily": mapping.source_family}
    return {
        "kind": "members",
        "members": [
            {"suffix": member.suffix, "output": member.output} for member in mapping.members
        ],
    }


def node_to_wire(node: ReplacementNode) -> dict[str, object]:
    wire: dict[str, object] = {"type": node.type}
    if node.values:
        wire["values"] = dict(node.values)
    return wire


def link_to_wire(link: ReplacementLink) -> dict[str, object]:
    return {"from": link.from_address, "to": link.to}


def joins_from_wire(value: object) -> tuple[ReplacementJoin, ...]:
    if not isinstance(value, list):
        raise ValueError("replacement joins must be an array")
    joins: list[ReplacementJoin] = []
    for entry in cast("list[object]", value):
        if not isinstance(entry, dict):
            raise ValueError("replacement join must name input and output")
        data = cast("dict[str, Any]", entry)
        if set(data) != {"input", "output"}:
            raise ValueError("replacement join must name input and output only")
        joins.append(ReplacementJoin(data["input"], data["output"]))
    if len({join.output for join in joins}) != len(joins):
        raise ValueError("replacement joins must name each output at most once")
    return tuple(joins)


def case_to_wire(case: ReplacementCase) -> dict[str, object]:
    wire: dict[str, object] = {"to": case.to}
    if case.indexed_inputs is not None:
        chain = case.indexed_inputs
        wire["indexedInputs"] = {
            "countInput": chain.count_input,
            "minCount": chain.min_count,
            "maxCount": chain.max_count,
            "sourcePrefix": chain.source_prefix,
            "targetFamily": chain.target_family,
            "targetMember": chain.target_member,
            "memberPrefix": chain.member_prefix,
            "capacity": chain.capacity,
        }
    if case.warning:
        wire["warning"] = case.warning
    if case.discard_inputs:
        wire["discardInputs"] = list(case.discard_inputs)
    if case.discard_input_ranges:
        wire["discardInputRanges"] = [
            {"prefix": item.prefix, "first": item.first, "last": item.last}
            for item in case.discard_input_ranges
        ]
    if case.warning_inputs:
        wire["warningInputs"] = list(case.warning_inputs)
    if case.notices:
        wire["notices"] = [
            {
                "when": predicate_to_wire(notice.when),
                "text": notice.text,
                **({"inputs": list(notice.inputs)} if notice.inputs else {}),
            }
            for notice in case.notices
        ]
    if case.when is not None:
        wire["when"] = predicate_to_wire(case.when)
    if case.nodes is not None:
        wire["nodes"] = {local_id: node_to_wire(node) for local_id, node in case.nodes}
    if case.slot_variants:
        wire["slotVariants"] = dict(case.slot_variants)
    if case.inputs:
        wire["inputs"] = {target: mapping_source_to_wire(source) for target, source in case.inputs}
    if case.input_families:
        wire["inputFamilies"] = {
            target: input_family_mapping_to_wire(mapping) for target, mapping in case.input_families
        }
    if case.output_families:
        wire["outputFamilies"] = {
            target: output_family_mapping_to_wire(mapping)
            for target, mapping in case.output_families
        }
    if case.links:
        wire["links"] = [link_to_wire(link) for link in case.links]
    if case.outputs:
        wire["outputs"] = dict(case.outputs)
    if case.joins:
        wire["joins"] = [{"input": join.input, "output": join.output} for join in case.joins]
    return wire


def rule_to_wire(rule: ReplacementRule) -> dict[str, object]:
    wire: dict[str, object] = {"from": rule.from_type}
    if rule.preset_name:
        wire["preset"] = {
            "name": rule.preset_name,
            "category": rule.preset_category,
            "searchTerms": list(rule.preset_search_terms),
            **({} if rule.preset_searchable else {"searchable": False}),
        }
    if rule.note:
        wire["note"] = rule.note
    if rule.from_signature:
        wire["fromSignature"] = rule.from_signature
    if rule.from_version:
        wire["fromVersion"] = rule.from_version
    if rule.migration is not None:
        wire["migration"] = {"historicalInputs": list(rule.migration.historical_inputs)}
    if rule.source_body is not None:
        from .wire import SCHEMA_WIRE_VERSION, body_row_to_wire

        wire["sourceBody"] = [
            body_row_to_wire(row, SCHEMA_WIRE_VERSION) for row in rule.source_body
        ]
    wire["cases"] = [case_to_wire(case) for case in rule.cases]
    return wire


def predicate_from_wire(wire: Any) -> ReplacementPredicate:
    kind = str(wire["kind"])
    if kind == "inputTypeNotIn":
        types = wire.get("types")
        if not isinstance(types, list):
            raise ValueError("inputTypeNotIn types must be a list")
        return ReplacementPredicate.input_type_not_in(wire["input"], *cast("list[str]", types))
    if kind == "outputConnected":
        return ReplacementPredicate.output_connected(str(wire["output"]))
    if kind == "indexedInputUnconnected":
        expected_keys = {"kind", "prefix", "first", "countInput", "max"}
        if "defaultCount" in wire:
            expected_keys.add("defaultCount")
        if set(wire) != expected_keys:
            raise ValueError("indexedInputUnconnected contains unexpected or missing fields")
        if not isinstance(wire["prefix"], str) or not isinstance(wire["countInput"], str):
            raise ValueError("indexedInputUnconnected prefix and countInput must be strings")
        return ReplacementPredicate.indexed_input_unconnected(
            prefix=wire["prefix"],
            first=wire["first"],
            count_input=wire["countInput"],
            max=wire["max"],
            default_count=wire.get("defaultCount"),
        )
    if kind == "not":
        return ReplacementPredicate(kind="not", of=(predicate_from_wire(wire["of"]),))
    if kind in ("all", "any"):
        children = tuple(predicate_from_wire(child) for child in wire["of"])
        return ReplacementPredicate(kind=kind, of=children)  # pyright: ignore[reportArgumentType]
    if kind in _INPUT_PREDICATES:
        return ReplacementPredicate(
            kind=kind,  # pyright: ignore[reportArgumentType]
            input=str(wire["input"]),
            value=wire["value"] if kind == "valueEquals" else None,
        )
    # Constructor validation rejects unknown kinds.
    return ReplacementPredicate(kind=kind)  # pyright: ignore[reportArgumentType]


def transform_from_wire(wire: Any) -> ValueTransform:
    kind = str(wire["kind"])
    if kind == "prefix":
        return ValueTransform.prefix(wire.get("text"))
    if kind == "enumRename":
        return ValueTransform.enum_rename(wire["map"])
    if kind == "scale":
        return ValueTransform(kind="scale", factor=wire["factor"], offset=wire.get("offset", 0.0))
    if kind == "field":
        path = wire["path"]
        if not isinstance(path, list):
            raise ValueError("field transform path must be a list")
        return ValueTransform.field(*cast("list[str]", path))
    raise ValueError(f"unknown transform kind: {kind!r}")


def mapping_source_from_wire(wire: Any) -> MappingSource:
    if not isinstance(wire, Mapping):
        raise ValueError("mapping source must be an object")
    data = cast("Mapping[str, Any]", wire)
    kind = data.get("kind")
    if not isinstance(kind, str):
        raise ValueError("mapping source kind must be a string")
    if kind not in ("constant", "copy", "value", "link"):
        raise ValueError(f"unknown mapping source kind: {kind!r}")
    expected = {"kind", "value"} if kind == "constant" else {"kind", "input"}
    if kind == "value" and "transform" in data:
        expected.add("transform")
    if set(data) != expected:
        raise ValueError(f"{kind} mapping source contains unexpected fields")
    if kind != "constant" and not isinstance(data["input"], str):
        raise ValueError(f"{kind} mapping source input must be a string")
    transform_wire = data.get("transform")
    return MappingSource(
        kind=kind,  # pyright: ignore[reportArgumentType]  # constructor validates
        input=str(data.get("input", "")),
        transform=None if transform_wire is None else transform_from_wire(transform_wire),
        value=data.get("value") if kind == "constant" else None,
    )


def input_family_member_from_wire(wire: Any) -> InputFamilyMember:
    return InputFamilyMember(
        suffix=str(wire["suffix"]),
        inputs=tuple(
            (str(target), mapping_source_from_wire(source))
            for target, source in wire["inputs"].items()
        ),
    )


def input_family_mapping_from_wire(wire: Any) -> InputFamilyMapping:
    kind = str(wire["kind"])
    if kind == "spread":
        if not set(wire) <= {"kind", "input", "member"} or "input" not in wire:
            raise ValueError("spread input family mapping carries kind, input and member only")
        source_input, member_input = wire["input"], wire.get("member", "")
        if not isinstance(source_input, str) or not isinstance(member_input, str):
            raise ValueError("spread input family mapping ids must be strings")
        if "member" in wire and not member_input:
            raise ValueError("spread member must name a template input")
        return InputFamilyMapping.spread(source_input, member_input=member_input)
    source_template: tuple[str, ...] = ()
    member_ids: Literal["targetPositions"] | None = None
    if "memberIds" in wire:
        if kind != "copy" or wire["memberIds"] != "targetPositions":
            raise ValueError("memberIds requires a copy mapping and targetPositions")
        member_ids = "targetPositions"
    if "sourceTemplate" in wire:
        template = wire["sourceTemplate"]
        if kind != "copy" or not isinstance(template, Mapping):
            raise ValueError("sourceTemplate requires a copy mapping and an object")
        template = cast("Mapping[str, Any]", template)
        if set(template) != {"inputs"}:
            raise ValueError("sourceTemplate carries exactly inputs")
        raw_inputs = template["inputs"]
        if (
            not isinstance(raw_inputs, list)
            or not raw_inputs
            or not all(isinstance(input_id, str) for input_id in cast("list[object]", raw_inputs))
        ):
            raise ValueError("sourceTemplate inputs must be a nonempty string array")
        source_template = tuple(cast("list[str]", raw_inputs))
    if kind == "copy":
        return InputFamilyMapping(
            kind="copy",
            source_family=str(wire["sourceFamily"]),
            inputs=tuple(
                (str(target), mapping_source_from_wire(source))
                for target, source in wire["inputs"].items()
            ),
            source_template=source_template,
            member_ids=member_ids,
        )
    if kind == "members":
        return InputFamilyMapping(
            kind="members",
            members=tuple(input_family_member_from_wire(member) for member in wire["members"]),
        )
    if kind == "indexed":
        if set(wire) != {
            "kind",
            "memberPrefix",
            "memberFirst",
            "memberInput",
            "sourcePrefix",
            "sourceFirst",
            "count",
        }:
            raise ValueError("indexed input family mapping contains unexpected or missing fields")
        if (
            not isinstance(wire["memberPrefix"], str)
            or not isinstance(wire["memberInput"], str)
            or not isinstance(wire["sourcePrefix"], str)
        ):
            raise ValueError("indexed input family mapping string fields must be strings")
        return InputFamilyMapping.indexed(
            member_prefix=wire["memberPrefix"],
            member_first=wire["memberFirst"],
            member_input=wire["memberInput"],
            source_prefix=wire["sourcePrefix"],
            source_first=wire["sourceFirst"],
            count=wire["count"],
        )
    raise ValueError(f"unknown input family mapping kind: {kind!r}")


def output_family_mapping_from_wire(wire: Any) -> OutputFamilyMapping:
    if not isinstance(wire, Mapping):
        raise ValueError("output family mapping must be an object")
    data = cast("Mapping[str, Any]", wire)
    kind = data.get("kind")
    if not isinstance(kind, str):
        raise ValueError("output family mapping kind must be a string")
    if kind == "copy":
        if set(data) != {"kind", "sourceFamily"}:
            raise ValueError(
                "copy output family mapping must contain exactly kind and sourceFamily"
            )
        source_family = data["sourceFamily"]
        if not isinstance(source_family, str):
            raise ValueError("copy output family sourceFamily must be a string")
        return OutputFamilyMapping(kind="copy", source_family=source_family)
    if kind == "members":
        if set(data) != {"kind", "members"}:
            raise ValueError("members output family mapping must contain exactly kind and members")
        members = data["members"]
        if not isinstance(members, list):
            raise ValueError("output family members must be an array")
        decoded: list[OutputFamilyMember] = []
        for raw_member in cast("list[Any]", members):
            if not isinstance(raw_member, Mapping):
                raise ValueError("output family member must contain exactly suffix and output")
            member = cast("Mapping[str, Any]", raw_member)
            if set(member) != {"suffix", "output"}:
                raise ValueError("output family member must contain exactly suffix and output")
            decoded.append(OutputFamilyMember(suffix=member["suffix"], output=member["output"]))
        return OutputFamilyMapping(
            kind="members",
            members=tuple(decoded),
        )
    raise ValueError(f"unknown output family mapping kind: {kind!r}")


def node_from_wire(wire: Any) -> ReplacementNode:
    return ReplacementNode(
        type=wire["type"],
        values=tuple((key, value) for key, value in wire.get("values", {}).items()),
    )


def link_from_wire(wire: Any) -> ReplacementLink:
    return ReplacementLink(from_address=wire["from"], to=wire["to"])


def case_from_wire(wire: Any) -> ReplacementCase:
    when_wire = wire.get("when")
    expected = {
        "to",
        "when",
        "warning",
        "nodes",
        "slotVariants",
        "inputs",
        "inputFamilies",
        "outputFamilies",
        "links",
        "outputs",
        "discardInputs",
        "discardInputRanges",
        "warningInputs",
        "notices",
        "joins",
        "indexedInputs",
    }
    unknown = set(wire) - expected
    if unknown:
        raise ValueError(
            f"replacement case contains unexpected fields: {', '.join(sorted(unknown))}"
        )
    slot_variants_wire = wire.get("slotVariants", {})
    if not isinstance(slot_variants_wire, Mapping):
        raise ValueError("replacement case slotVariants must be an object")
    slot_variants_data = cast("Mapping[object, object]", slot_variants_wire)
    if not all(
        isinstance(address, str) and isinstance(choice, str)
        for address, choice in slot_variants_data.items()
    ):
        raise ValueError(
            "replacement case slotVariants must map string addresses to string choices"
        )
    discarded = wire.get("discardInputs", [])
    if not isinstance(discarded, list):
        raise ValueError("replacement case discardInputs must be an array")
    discard_ranges_wire = wire.get("discardInputRanges", [])
    if not isinstance(discard_ranges_wire, list):
        raise ValueError("replacement case discardInputRanges must be an array")
    discard_ranges: list[DiscardInputRange] = []
    for raw_range in cast("list[object]", discard_ranges_wire):
        if not isinstance(raw_range, Mapping):
            raise ValueError("discardInputRanges items must be objects")
        range_data = cast("Mapping[str, Any]", raw_range)
        if set(range_data) != {"prefix", "first", "last"}:
            raise ValueError("discardInputRanges item must carry prefix, first and last only")
        discard_ranges.append(
            DiscardInputRange(
                prefix=range_data["prefix"],
                first=range_data["first"],
                last=range_data["last"],
            )
        )
    warning_inputs = wire.get("warningInputs", [])
    if not isinstance(warning_inputs, list):
        raise ValueError("replacement case warningInputs must be an array")
    notices_wire = wire.get("notices", [])
    if not isinstance(notices_wire, list):
        raise ValueError("replacement case notices must be an array")
    notices: list[ReplacementNotice] = []
    for raw_notice in cast("list[object]", notices_wire):
        if not isinstance(raw_notice, Mapping):
            raise ValueError("replacement case notices items must be objects")
        notice_data = cast("Mapping[str, Any]", raw_notice)
        if not {"when", "text"} <= set(notice_data) <= {"when", "text", "inputs"}:
            raise ValueError("replacement notice must carry when, text and optional inputs only")
        notice_inputs = notice_data.get("inputs", [])
        if not isinstance(notice_inputs, list):
            raise ValueError("replacement notice inputs must be an array")
        notices.append(
            ReplacementNotice(
                when=predicate_from_wire(notice_data["when"]),
                text=notice_data["text"],
                inputs=tuple(cast("list[str]", notice_inputs)),
            )
        )
    chain = wire.get("indexedInputs")
    indexed = None
    if "indexedInputs" in wire:
        if not isinstance(chain, dict):
            raise ValueError("indexedInputs must be an object")
        chain = cast("dict[str, Any]", chain)
        if set(chain) != {
            "countInput",
            "minCount",
            "maxCount",
            "sourcePrefix",
            "targetFamily",
            "targetMember",
            "memberPrefix",
            "capacity",
        }:
            raise ValueError("invalid indexed input chain fields")
        indexed = IndexedInputChain(
            count_input=chain["countInput"],
            min_count=chain["minCount"],
            max_count=chain["maxCount"],
            source_prefix=chain["sourcePrefix"],
            target_family=chain["targetFamily"],
            target_member=chain["targetMember"],
            member_prefix=chain["memberPrefix"],
            capacity=chain["capacity"],
        )
    return ReplacementCase(
        to=str(wire["to"]),
        indexed_inputs=indexed,
        warning=wire.get("warning", ""),
        discard_inputs=tuple(cast("list[str]", discarded)),
        discard_input_ranges=tuple(discard_ranges),
        warning_inputs=tuple(cast("list[str]", warning_inputs)),
        notices=tuple(notices),
        joins=joins_from_wire(wire.get("joins", [])),
        when=None if when_wire is None else predicate_from_wire(when_wire),
        nodes=(
            tuple((str(local_id), node_from_wire(node)) for local_id, node in wire["nodes"].items())
            if "nodes" in wire
            else None
        ),
        slot_variants=tuple(
            (str(target), str(choice)) for target, choice in slot_variants_data.items()
        ),
        inputs=tuple(
            (str(target), mapping_source_from_wire(source))
            for target, source in wire.get("inputs", {}).items()
        ),
        input_families=tuple(
            (str(target), input_family_mapping_from_wire(mapping))
            for target, mapping in wire.get("inputFamilies", {}).items()
        ),
        output_families=tuple(
            (str(target), output_family_mapping_from_wire(mapping))
            for target, mapping in wire.get("outputFamilies", {}).items()
        ),
        links=tuple(link_from_wire(link) for link in wire.get("links", [])),
        outputs=tuple(
            (str(target), str(source)) for target, source in wire.get("outputs", {}).items()
        ),
    )


def rule_from_wire(wire: Any) -> ReplacementRule:
    source_body = None
    preset_wire: object = wire.get("preset", {})
    if not isinstance(preset_wire, dict):
        raise ValueError("replacement preset must be an object")
    preset = cast("dict[str, Any]", preset_wire)
    if set(preset) - {"name", "category", "searchTerms", "searchable"}:
        raise ValueError("replacement preset contains unknown fields")
    if preset and (not isinstance(preset.get("name"), str) or not preset["name"]):
        raise ValueError("replacement preset requires a name")
    if "searchTerms" in preset and not isinstance(preset["searchTerms"], list):
        raise ValueError("replacement preset searchTerms must be an array")
    if "sourceBody" in wire:
        from .wire import SCHEMA_WIRE_VERSION, body_row_from_wire

        rows = wire["sourceBody"]
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) for row in cast("list[object]", rows)
        ):
            raise ValueError("replacement rule sourceBody must be an array of schema rows")
        source_body = tuple(
            cast("BodyRow", body_row_from_wire(row, SCHEMA_WIRE_VERSION))
            for row in cast("list[dict[str, Any]]", rows)
        )
    for name in ("fromSignature", "fromVersion"):
        if name in wire and (not isinstance(wire[name], str) or not wire[name]):
            raise ValueError(f"replacement rule {name} must be a non-empty string")
    migration = None
    if "migration" in wire:
        migration_wire = wire["migration"]
        if not isinstance(migration_wire, Mapping):
            raise ValueError("replacement migration must be an object")
        migration_data = cast("Mapping[str, Any]", migration_wire)
        if set(migration_data) != {"historicalInputs"}:
            raise ValueError("replacement migration must contain exactly historicalInputs")
        historical_inputs = migration_data["historicalInputs"]
        if not isinstance(historical_inputs, list) or not all(
            isinstance(input_id, str) for input_id in cast("list[Any]", historical_inputs)
        ):
            raise ValueError("replacement migration historicalInputs must be an array of strings")
        migration = ReplacementMigration(tuple(cast("list[str]", historical_inputs)))
    return ReplacementRule(
        from_type=str(wire["from"]),
        note=str(wire.get("note", "")),
        cases=tuple(case_from_wire(case) for case in wire["cases"]),
        migration=migration,
        from_signature=wire.get("fromSignature", ""),
        from_version=wire.get("fromVersion", ""),
        source_body=source_body,
        preset_name=preset.get("name", ""),
        preset_category=preset.get("category", ""),
        preset_search_terms=tuple(preset.get("searchTerms", ())),
        preset_searchable=preset.get("searchable", True),
    )


def removed_node_rules(
    removed: Mapping[str, Sequence[ReplacementRule]],
    served: Mapping[str, str],
    carried: Mapping[str, Sequence[ReplacementRule]],
) -> tuple[dict[str, tuple[ReplacementRule, ...]], tuple[str, ...]]:
    """Each pack's removed-node rules whose source name nothing else claims.

    ``removed`` maps a pack id to its ``[[pack.removed]]`` rules, ``served``
    maps every served node type to its pack, and ``carried`` maps a successor
    node type to the rules its schema carries. A removed name that a pack
    serves, that a carried rule migrates, or that a pack sorting earlier
    already lists is dropped with a problem naming both sides."""
    claims = {
        rule.from_type: f"the rule on {successor!r} already migrates it"
        for successor, rules in carried.items()
        for rule in rules
    }
    claims |= {node_type: f"pack {pack_id!r} serves it" for node_type, pack_id in served.items()}
    kept: dict[str, tuple[ReplacementRule, ...]] = {}
    problems: list[str] = []
    for pack_id in sorted(removed):
        rules: list[ReplacementRule] = []
        for rule in removed[pack_id]:
            if (claim := claims.get(rule.from_type)) is not None:
                problems.append(
                    f"pack {pack_id!r} lists {rule.from_type!r} as removed, but {claim}; "
                    "ignoring the entry"
                )
                continue
            claims[rule.from_type] = f"pack {pack_id!r} already lists it"
            rules.append(rule)
        if rules:
            kept[pack_id] = tuple(rules)
    return kept, tuple(problems)


# -- cross-schema reference checks (tooling: dinkster doctor) ---------------------


@dataclass(frozen=True)
class ReplacementProblem:
    """One invalid static-id reference in a carried replacement rule.

    Machine anchors first (the frontend keys badges/affordances on them),
    human prose alongside: ``carrier`` ships the rule, ``from_type`` is the
    rule's predecessor, ``ref`` is the offending id, and ``target`` is the
    schema the ref was checked against (the predecessor for source-side
    refs, the case's ``to`` for target-side refs)."""

    carrier: str
    from_type: str
    case_index: int
    ref: str
    ref_kind: Literal["input", "output"]
    target: str
    message: str


def problem_to_wire(problem: ReplacementProblem) -> dict[str, object]:
    """The /api/diagnostics entry shape (agreed with Dinkster-Frontend):
    structured anchors plus the human string; growth is additive."""
    return {
        "carrier": problem.carrier,
        "from": problem.from_type,
        "caseIndex": problem.case_index,
        "ref": problem.ref,
        "refKind": problem.ref_kind,
        "target": problem.target,
        "message": problem.message,
    }


def _predicate_refs(predicate: ReplacementPredicate, direction: str) -> tuple[str, ...]:
    if direction == "input" and predicate.kind in _INPUT_PREDICATES:
        return (predicate.input,)
    if direction == "input" and predicate.kind == "indexedInputUnconnected":
        return (
            predicate.count_input,
            *(f"{predicate.prefix}{k}" for k in range(predicate.first, predicate.max + 1)),
        )
    if direction == "output" and predicate.kind == "outputConnected":
        return (predicate.output,)
    refs: list[str] = []
    for child in predicate.of:
        refs.extend(_predicate_refs(child, direction))
    return tuple(refs)


def _check_static_id(
    ref: str,
    static_ids: frozenset[str],
    family_ids: frozenset[str],
    schema_type: str,
    role: str,
) -> str | None:
    if ref in static_ids:
        return None
    if ref in family_ids or any(ref.startswith(fam + ".") for fam in family_ids):
        return (
            f"'{ref}' is a dynamic family {role} of {schema_type}; replacement "
            "rules reference static interface ids only"
        )
    return f"'{ref}' is not a static {role} id of {schema_type}"


@dataclass(frozen=True)
class _Family:
    """A group of a body's own scope, as the rule checks read it."""

    id: str
    template_ids: frozenset[str] | None
    """The member's input ids, or ``None`` when a member holds nested entries."""
    records: bool
    """Whether a member's input id is part of its flattened id."""
    min_members: int
    max_members: int | None
    member_names: tuple[str, ...] | None
    position: Callable[[int], str]
    keys: object
    """The group's naming rule, ``Numbered`` or ``Named``."""
    counted: bool
    """Whether a count formula decides the members, so a key is a position."""


def _input_families(schema: NodeSchema) -> dict[str, _Family]:
    from .body import Count, Group, Named, scope_rows
    from .model import Input, Output

    found: dict[str, _Family] = {}
    for row in scope_rows(schema.body):
        if not isinstance(row, Group) or isinstance(row.value, Output):
            continue
        member = (row.value,) if row.value is not None else tuple(row.member or ())
        flat = list(scope_rows(member))
        keys = row.keys
        assert keys is not None
        found[row.id] = _Family(
            row.id,
            frozenset(item.id for item in flat if isinstance(item, Input))
            if all(isinstance(item, (Input, Output)) for item in flat)
            else None,
            row.value is None,
            row.min_members,
            row.max_members,
            keys.names if isinstance(keys, Named) else None,
            keys.key if not isinstance(keys, Named) else keys.names.__getitem__,
            keys,
            isinstance(row.grows, Count),
        )
    return found


def _output_families(schema: NodeSchema) -> dict[str, _Family]:
    from .body import Count, Group, Named, scope_rows
    from .model import Output

    found: dict[str, _Family] = {}
    for row in scope_rows(schema.body):
        if isinstance(row, Group) and isinstance(row.value, Output):
            keys = row.keys
            assert keys is not None
            found[row.id] = _Family(
                row.id,
                None,
                False,
                row.min_members,
                row.max_members,
                keys.names if isinstance(keys, Named) else None,
                keys.key if not isinstance(keys, Named) else keys.names.__getitem__,
                keys,
                isinstance(row.grows, Count),
            )
    return found


def _naming_differs(
    kind: str, target: _Family, target_type: str, source: _Family, source_type: str
) -> str:
    moved = "value would land on" if kind == "input" else "wire would reach"
    fix = "give the two groups the same naming"
    if kind == "input":
        fix += ', or copy by position with member_ids="targetPositions"'
    return (
        f"{kind} group '{target.id}' of {target_type} names its members differently from "
        f"{kind} group '{source.id}' of {source_type}, so a copied {moved} another member; "
        f"{fix}"
    )


def _body_scope(rows: Sequence[object]) -> list[object]:
    from .body import scope_rows

    return list(scope_rows(cast("Any", tuple(rows))))


def _body_inner(row: object) -> list[tuple[str, list[object]]]:
    """The scopes below a choice or a type choice: (option or variant key, rows)."""
    from .body import Choice, TypeChoice, choice_scope_rows

    if isinstance(row, Choice):
        rows = _body_scope(choice_scope_rows(row))
        return [(option.key, rows) for option in row.options]
    if isinstance(row, TypeChoice):
        own = _body_scope(row.rows)
        if row.variants is None:
            return [("", own)]
        return [(variant.key, [*own, *_body_scope(variant.rows)]) for variant in row.variants]
    return []


def _body_has_choice(rows: Sequence[object]) -> bool:
    from .body import Choice, Group, TypeChoice

    for row in _body_scope(rows):
        if isinstance(row, (Choice, TypeChoice)):
            return True
        if isinstance(row, Group):
            member = (row.value,) if row.value is not None else tuple(row.member or ())
            if _body_has_choice(member):
                return True
    return False


def _has_dynamic_constructs(schema: NodeSchema) -> bool:
    return _body_has_choice(schema.body)


def _dynamic_construct_info(schema: NodeSchema, path: str) -> tuple[frozenset[str], frozenset[str]]:
    kinds: set[str] = set()
    choices: set[str] = set()

    def walk_body(rows: Sequence[object], parts: Sequence[str]) -> None:
        from .body import Choice, TypeChoice

        for row in _body_scope(rows):
            if getattr(row, "id", None) != parts[0]:
                continue
            if len(parts) == 1:
                if isinstance(row, Choice):
                    kinds.add("combo")
                    choices.update(option.key for option in row.options)
                elif isinstance(row, TypeChoice) and row.variants is not None:
                    kinds.add("slot")
                    choices.update(variant.key for variant in row.variants)
            else:
                for _, inner in _body_inner(row):
                    walk_body(inner, parts[1:])

    walk_body(schema.body, path.split("."))
    return frozenset(kinds), frozenset(choices)


def is_materializable_input_path(schema: NodeSchema, path: str) -> bool:
    from .model import Input

    if any(spec.id == path for spec in schema.inputs):
        return True

    def matches_body(rows: Sequence[object], parts: Sequence[str]) -> bool:
        from .body import State, TypeChoice

        for row in _body_scope(rows):
            if getattr(row, "id", None) != parts[0]:
                continue
            if isinstance(row, (Input, State)):
                return len(parts) == 1
            if isinstance(row, TypeChoice) and len(parts) == 1:
                return True
            if len(parts) > 1 and any(
                matches_body(inner, parts[1:]) for _, inner in _body_inner(row)
            ):
                return True
        return False

    return matches_body(schema.body, path.split("."))


def _is_non_family_port_path(
    rows: Sequence[object], path: str, kind: Literal["input", "output"] = "output"
) -> bool:
    from .body import TypeChoice
    from .model import Input, Output

    head, _, tail = path.partition(".")
    for row in _body_scope(rows):
        if getattr(row, "id", None) != head:
            continue
        if kind == "input" and isinstance(row, TypeChoice) and not tail:
            return True
        if isinstance(row, Input if kind == "input" else Output):
            return not tail
        if tail and any(
            _is_non_family_port_path(inner, tail, kind) for _, inner in _body_inner(row)
        ):
            return True
    return False


def validate_replacement_references(
    schemas: Mapping[str, NodeSchema],
) -> tuple[ReplacementProblem, ...]:
    """Cross-schema reference checks for every replacement rule carried by
    ``schemas``. Pure and tolerant of absence: a rule's predecessor or target
    that is not in the mapping is simply unchecked (rules legitimately
    migrate nodes from never-installed packs). Source input references name
    static ids, materializable paths or combo selectors declared in any branch,
    plus the rule's declared historical inputs. Active source
    branches and values are the importer's responsibility. For an installed
    predecessor, source_body describes its historical interface instead of today's schema.
    Source output references name static ids or declared non-family choice paths.
    ``inputFamilies`` additionally checks top-level family ids and static
    template-local input ids. ``outputFamilies`` checks top-level family ids,
    source outputs, and target member bounds. A case with ``slotVariants`` is
    elaborated before checking target paths. Output mappings may also name
    fields of records explicitly created by the case's input families.
    Returns structured problems (``problem_to_wire`` gives the /api/diagnostics shape); empty
    means clean. Doctor surfaces these as errors (code
    ``schema.replacement-invalid``)."""
    from .body import MAX_MEMBERS, State, scope_rows
    from .elaborate import ElaborationError, elaborate
    from .model import ImportSourceSchema

    problems: list[ReplacementProblem] = []
    interfaces: dict[
        tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]],
        tuple[frozenset[str], frozenset[str]],
    ] = {}
    for carrier_type, carrier in schemas.items():
        for rule in carrier.replacements:
            source: NodeSchema | None = schemas.get(rule.from_type)
            if source is not None and rule.source_body is not None:
                source = ImportSourceSchema(rule.from_type, body=rule.source_body)
            for index, case in enumerate(rule.cases):
                if case.indexed_inputs is not None:
                    case = case.expand_indexed_inputs(case.indexed_inputs.max_count)
                where = f"{carrier_type}: rule from {rule.from_type}, case {index} -> {case.to}"

                def add(
                    ref: str,
                    ref_kind: Literal["input", "output"],
                    checked_against: str,
                    detail: str,
                    *,
                    _where: str = where,
                    _index: int = index,
                    _from: str = rule.from_type,
                    _carrier: str = carrier_type,
                ) -> None:
                    problems.append(
                        ReplacementProblem(
                            carrier=_carrier,
                            from_type=_from,
                            case_index=_index,
                            ref=ref,
                            ref_kind=ref_kind,
                            target=checked_against,
                            message=f"{_where}: {detail}",
                        )
                    )

                connection_consumers: dict[str, list[str]] = {}
                for target, mapping in case.inputs:
                    if mapping.kind in ("copy", "link"):
                        connection_consumers.setdefault(mapping.input, []).append(target)
                family_connection_consumers: dict[tuple[str, str], list[str]] = {}
                for target_family, family_mapping in case.input_families:
                    if family_mapping.kind in ("members", "indexed"):
                        for member in family_mapping.expand_members():
                            for target, mapping in member.inputs:
                                if mapping.kind in ("copy", "link"):
                                    connection_consumers.setdefault(mapping.input, []).append(
                                        f"{target_family}.{member.suffix}.{target}"
                                    )
                    else:
                        for target, mapping in family_mapping.inputs:
                            if mapping.kind in ("copy", "link"):
                                family_connection_consumers.setdefault(
                                    (family_mapping.source_family, mapping.input), []
                                ).append(f"{target_family}.*.{target}")
                for source_input, targets in connection_consumers.items():
                    if len(targets) > 1:
                        add(
                            source_input,
                            "input",
                            rule.from_type,
                            f"source input '{source_input}' connection is consumed by multiple "
                            f"target mappings: {', '.join(targets)}",
                        )
                for (source_family, source_input), targets in family_connection_consumers.items():
                    if len(targets) > 1:
                        add(
                            source_input,
                            "input",
                            rule.from_type,
                            "source family input "
                            f"'{source_family}.*.{source_input}' connection "
                            f"is consumed by multiple target mappings: {', '.join(targets)}",
                        )

                if source is not None:
                    src_inputs = frozenset(spec.id for spec in source.inputs)
                    if rule.migration is not None:
                        src_inputs = src_inputs.union(rule.migration.historical_inputs)
                    src_outputs = frozenset(spec.id for spec in source.outputs)
                    src_in_fams = frozenset(_input_families(source))
                    src_out_fams = frozenset(_output_families(source))
                    refs: list[str] = list(case.all_discard_inputs)
                    if case.when is not None:
                        refs.extend(_predicate_refs(case.when, "input"))
                    for notice in case.notices:
                        refs.extend(_predicate_refs(notice.when, "input"))
                    for _, mapping in case.inputs:
                        if mapping.kind != "constant":
                            refs.append(mapping.input)
                    for _, family_mapping in case.input_families:
                        if family_mapping.kind == "spread":
                            refs.append(family_mapping.source_input)
                        if family_mapping.kind not in ("members", "indexed"):
                            continue
                        for member in family_mapping.expand_members():
                            for _, mapping in member.inputs:
                                if mapping.kind != "constant":
                                    refs.append(mapping.input)
                    for ref in refs:
                        if is_materializable_input_path(source, ref) or (
                            "combo" in _dynamic_construct_info(source, ref)[0]
                        ):
                            continue
                        detail = _check_static_id(
                            ref, src_inputs, src_in_fams, rule.from_type, "input"
                        )
                        if detail is not None:
                            add(ref, "input", rule.from_type, detail)
                    source_families = _input_families(source)
                    for _, family_mapping in case.input_families:
                        if family_mapping.kind != "copy":
                            continue
                        # A historical template describes a retired shape, not the current schema.
                        if rule.migration is not None and family_mapping.source_template:
                            continue
                        family = source_families.get(family_mapping.source_family)
                        if family is None:
                            add(
                                family_mapping.source_family,
                                "input",
                                rule.from_type,
                                f"'{family_mapping.source_family}' is not an input family id "
                                f"of {rule.from_type}",
                            )
                            continue
                        template_ids = family.template_ids
                        if template_ids is None:
                            add(
                                family_mapping.source_family,
                                "input",
                                rule.from_type,
                                f"input family '{family_mapping.source_family}' of "
                                f"{rule.from_type} has nested dynamic entries",
                            )
                            continue
                        if (
                            family_mapping.source_template
                            and frozenset(family_mapping.source_template) != template_ids
                        ):
                            add(
                                family_mapping.source_family,
                                "input",
                                rule.from_type,
                                "source template ids do not match the predecessor family",
                            )
                        for _, mapping in family_mapping.inputs:
                            if mapping.kind == "constant":
                                continue
                            if mapping.input not in template_ids:
                                add(
                                    mapping.input,
                                    "input",
                                    rule.from_type,
                                    f"'{mapping.input}' is not a template input id of family "
                                    f"'{family_mapping.source_family}' in {rule.from_type}",
                                )
                    output_refs = [source_output for _, source_output in case.outputs]
                    if case.when is not None:
                        output_refs.extend(_predicate_refs(case.when, "output"))
                    for notice in case.notices:
                        output_refs.extend(_predicate_refs(notice.when, "output"))
                    for source_output in output_refs:
                        if _is_non_family_port_path(source.body, source_output):
                            continue
                        detail = _check_static_id(
                            source_output,
                            src_outputs,
                            src_out_fams,
                            rule.from_type,
                            "output",
                        )
                        if detail is not None:
                            add(source_output, "output", rule.from_type, detail)
                    source_output_families = _output_families(source)
                    for _, family_mapping in case.output_families:
                        if family_mapping.kind == "copy":
                            if family_mapping.source_family not in source_output_families:
                                add(
                                    family_mapping.source_family,
                                    "output",
                                    rule.from_type,
                                    f"'{family_mapping.source_family}' is not an output family "
                                    f"id of {rule.from_type}",
                                )
                            continue
                        for member in family_mapping.members:
                            detail = _check_static_id(
                                member.output,
                                src_outputs,
                                src_out_fams,
                                rule.from_type,
                                "output",
                            )
                            if detail is not None:
                                add(member.output, "output", rule.from_type, detail)
                helper_types = {local_id: node.type for local_id, node in case.nodes or ()}
                effective_input_ids: dict[str, frozenset[str] | None] = {}
                effective_output_ids: dict[str, frozenset[str]] = {}

                def split_target_address(
                    address: str, *, _helpers_enabled: bool = case.nodes is not None
                ) -> tuple[str, str]:
                    if _helpers_enabled and ":" in address:
                        local_id, ref = address.split(":")
                        return local_id, ref
                    return "", address

                schema_types_by_local = {"": case.to, **helper_types}
                choices_by_local: dict[str, dict[str, str]] = {}
                invalid_choice_locals: set[str] = set()
                dynamic_locals = {
                    local_id
                    for local_id, schema_type in schema_types_by_local.items()
                    if (schema := schemas.get(schema_type)) is not None
                    and _has_dynamic_constructs(schema)
                }
                dynamic_locals.update(
                    split_target_address(address)[0] for address, _ in case.input_families
                )
                family_owned_inputs: dict[str, set[str]] = {}
                explicit_records: set[tuple[str, str]] = set()
                for address, choice in case.slot_variants:
                    local_id, ref = split_target_address(address)
                    dynamic_locals.add(local_id)
                    schema_type = schema_types_by_local[local_id]
                    schema = schemas.get(schema_type)
                    if schema is None:
                        continue
                    kinds, valid_choices = _dynamic_construct_info(schema, ref)
                    if not kinds:
                        add(
                            ref,
                            "input",
                            schema_type,
                            f"'{ref}' is not a dynamic construct path of {schema_type}",
                        )
                        invalid_choice_locals.add(local_id)
                    elif choice not in valid_choices:
                        add(
                            ref,
                            "input",
                            schema_type,
                            f"slot variant '{ref}' names unknown choice {choice!r}",
                        )
                        invalid_choice_locals.add(local_id)
                    else:
                        choices_by_local.setdefault(local_id, {})[ref] = choice

                if dynamic_locals:
                    evidence_by_local: dict[str, list[str]] = {}

                    for address, _mapping in case.inputs:
                        local_id, ref = split_target_address(address)
                        evidence_by_local.setdefault(local_id, []).append(ref)
                    for link in case.links:
                        local_id, ref = split_target_address(link.to)
                        evidence_by_local.setdefault(local_id, []).append(ref)
                    for local_id, node in case.nodes or ():
                        evidence_by_local.setdefault(local_id, []).extend(
                            ref for ref, _value in node.values
                        )
                    source_families = {} if source is None else _input_families(source)
                    for target_family_address, family_mapping in case.input_families:
                        local_id, target_family = split_target_address(target_family_address)
                        target_schema = schemas.get(schema_types_by_local[local_id])
                        family = (
                            None
                            if target_schema is None
                            else _input_families(target_schema).get(target_family)
                        )
                        if family is None:
                            continue
                        if family_mapping.kind in ("members", "indexed"):
                            suffixes = tuple(
                                member.suffix for member in family_mapping.expand_members()
                            )
                            if family.records and family.template_ids:
                                explicit_records.update(
                                    (local_id, f"{target_family}.{suffix}") for suffix in suffixes
                                )
                        else:
                            source_family = source_families.get(family_mapping.source_family)
                            member_count = (
                                family.min_members
                                if source_family is None
                                else source_family.min_members
                            )
                            if family_mapping.member_ids == "targetPositions":
                                suffixes = (
                                    family.member_names[:member_count]
                                    if family.member_names is not None
                                    else tuple(
                                        family.position(index) for index in range(member_count)
                                    )
                                )
                            else:
                                suffixes = (
                                    ()
                                    if source_family is None or source_family.member_names is None
                                    else source_family.member_names[:member_count]
                                )
                            if len(suffixes) < member_count:
                                suffixes = (
                                    family.member_names[:member_count]
                                    if family.member_names is not None
                                    else tuple(
                                        family.position(member_index)
                                        for member_index in range(member_count)
                                    )
                                )
                        evidence_by_local.setdefault(local_id, []).extend(
                            f"{target_family}.{suffix}" for suffix in suffixes
                        )
                        template_ids = family.template_ids
                        if template_ids is not None:
                            owned = family_owned_inputs.setdefault(local_id, set())
                            if not family.records:
                                owned.update(f"{target_family}.{suffix}" for suffix in suffixes)
                            else:
                                owned.update(
                                    f"{target_family}.{suffix}.{input_id}"
                                    for suffix in suffixes
                                    for input_id in template_ids
                                )

                    for local_id, schema_type in schema_types_by_local.items():
                        if local_id not in dynamic_locals:
                            continue
                        schema = schemas.get(schema_type)
                        if schema is None:
                            continue
                        if local_id in invalid_choice_locals:
                            effective_input_ids[local_id] = None
                            continue
                        choices = choices_by_local.get(local_id, {})
                        evidence = list(evidence_by_local.get(local_id, ()))
                        key = (schema_type, tuple(evidence), tuple(sorted(choices.items())))
                        cached = interfaces.get(key)
                        if cached is not None:
                            effective_input_ids[local_id], effective_output_ids[local_id] = cached
                            continue
                        try:
                            effective = elaborate(
                                schema,
                                evidence,
                                slot_variants=choices,
                            )
                        except ElaborationError as error:
                            effective_input_ids[local_id] = None
                            detail = str(error)
                            problem_ref = max(
                                (ref for ref in choices if ref in detail),
                                key=len,
                                default=next(iter(choices), schema_type),
                            )
                            add(problem_ref, "input", schema_type, detail)
                        else:
                            input_ids = frozenset(spec.id for spec in effective.inputs)
                            output_ids = frozenset(spec.id for spec in effective.outputs)
                            effective_input_ids[local_id] = input_ids
                            effective_output_ids[local_id] = output_ids
                            interfaces[key] = (input_ids, output_ids)

                def check_target_ref(
                    address: str,
                    ref_kind: Literal["input", "output"],
                    *,
                    allow_family_member: bool = False,
                    allow_state: bool = False,
                    allow_dormant_copy: bool = False,
                    _helpers_enabled: bool = case.nodes is not None,
                    _helper_types: Mapping[str, str] = helper_types,
                    _effective_input_ids: Mapping[str, frozenset[str] | None] = effective_input_ids,
                    _effective_output_ids: Mapping[str, frozenset[str]] = effective_output_ids,
                    _family_owned_inputs: Mapping[str, set[str]] = family_owned_inputs,
                    _records: set[tuple[str, str]] = explicit_records,
                    _primary_type: str = case.to,
                ) -> None:
                    if _helpers_enabled and ":" in address:
                        local_id, ref = address.split(":")
                        schema_type = _helper_types[local_id]
                    else:
                        local_id = ""
                        ref = address
                        schema_type = _primary_type
                    schema = schemas.get(schema_type)
                    if schema is None:
                        return
                    if ref_kind == "input":
                        if allow_state and any(
                            isinstance(row, State) and row.id == ref
                            for row in scope_rows(schema.body)
                        ):
                            return
                        if local_id in _effective_input_ids:
                            selected_inputs = _effective_input_ids[local_id]
                            if selected_inputs is None:
                                if not is_materializable_input_path(schema, ref):
                                    add(
                                        ref,
                                        "input",
                                        schema_type,
                                        f"'{ref}' is not a materializable input path "
                                        f"of {schema_type}",
                                    )
                                return
                            if ref not in selected_inputs:
                                if allow_dormant_copy and _is_non_family_port_path(
                                    schema.body, ref, "input"
                                ):
                                    return
                                add(
                                    ref,
                                    "input",
                                    schema_type,
                                    f"'{ref}' is not an input id of the selected interface "
                                    f"for {schema_type}",
                                )
                            elif not allow_family_member and ref in _family_owned_inputs.get(
                                local_id, set()
                            ):
                                add(
                                    ref,
                                    "input",
                                    schema_type,
                                    f"'{ref}' is owned by an input family mapping for "
                                    f"{schema_type}",
                                )
                            return
                        static_ids = frozenset(spec.id for spec in schema.inputs)
                        family_ids = frozenset(_input_families(schema))
                        role = "input"
                    else:
                        static_ids = _effective_output_ids.get(
                            local_id, frozenset(spec.id for spec in schema.outputs)
                        )
                        if not _is_non_family_port_path(schema.body, ref) and not (
                            allow_family_member and (local_id, ref.rpartition(".")[0]) in _records
                        ):
                            static_ids = frozenset[str]()
                        family_ids = frozenset(_output_families(schema))
                        role = "output"
                    detail = _check_static_id(ref, static_ids, family_ids, schema_type, role)
                    if detail is not None:
                        add(ref, ref_kind, schema_type, detail)

                for target_input, mapping in case.inputs:
                    check_target_ref(
                        target_input,
                        "input",
                        allow_state=mapping.kind != "link",
                        allow_dormant_copy=mapping.kind == "copy",
                    )
                target_schema = schemas.get(case.to)
                if target_schema is not None:
                    for target_family_address, family_mapping in case.input_families:
                        local_id, target_family = split_target_address(target_family_address)
                        family_schema_type = schema_types_by_local[local_id]
                        family_schema = schemas.get(family_schema_type)
                        if family_schema is None:
                            continue
                        target_families = _input_families(family_schema)
                        family = target_families.get(target_family)
                        if family is None:
                            add(
                                target_family_address,
                                "input",
                                family_schema_type,
                                f"'{target_family}' is not an input family id of "
                                f"{family_schema_type}",
                            )
                            continue
                        template_ids = family.template_ids
                        if template_ids is None:
                            add(
                                target_family_address,
                                "input",
                                family_schema_type,
                                f"input family '{target_family}' of "
                                f"{family_schema_type} has nested "
                                "dynamic entries",
                            )
                            continue
                        mappings = (
                            (family_mapping.inputs,)
                            if family_mapping.kind == "copy"
                            else ()
                            if family_mapping.kind == "spread"
                            else tuple(member.inputs for member in family_mapping.expand_members())
                        )
                        for inputs in mappings:
                            for target_input, _ in inputs:
                                if target_input not in template_ids:
                                    add(
                                        target_input,
                                        "input",
                                        family_schema_type,
                                        f"'{target_input}' is not a template input id of "
                                        f"family '{target_family}' in {family_schema_type}",
                                    )
                        if family_mapping.kind == "spread":
                            member_input = family_mapping.member_input
                            if family.records and member_input not in template_ids:
                                add(
                                    member_input or target_family_address,
                                    "input",
                                    family_schema_type,
                                    f"a spread into family '{target_family}' in "
                                    f"{family_schema_type} names no template input of its "
                                    "members to take each item",
                                )
                            elif not family.records and member_input:
                                add(
                                    member_input,
                                    "input",
                                    family_schema_type,
                                    f"family '{target_family}' in {family_schema_type} is a "
                                    "group of values; a spread into it names no member input",
                                )
                        if family_mapping.kind == "copy" and source is not None:
                            source_family = _input_families(source).get(
                                family_mapping.source_family
                            )
                            if source_family is not None:
                                # Kept keys are positions in a counted group.
                                if (
                                    family.counted
                                    and family_mapping.member_ids is None
                                    and family.keys != source_family.keys
                                ):
                                    add(
                                        target_family_address,
                                        "input",
                                        family_schema_type,
                                        _naming_differs(
                                            "input",
                                            family,
                                            family_schema_type,
                                            source_family,
                                            rule.from_type,
                                        ),
                                    )
                                if family.min_members > source_family.min_members:
                                    add(
                                        target_family_address,
                                        "input",
                                        family_schema_type,
                                        f"family '{target_family}' in "
                                        f"{family_schema_type} requires more "
                                        "members than the copied source family guarantees",
                                    )
                                if family.max_members is not None and (
                                    source_family.max_members is None
                                    or source_family.max_members > family.max_members
                                ):
                                    add(
                                        target_family_address,
                                        "input",
                                        family_schema_type,
                                        f"family '{target_family}' in "
                                        f"{family_schema_type} cannot admit "
                                        "every copied source-family member count",
                                    )
                                if family.member_names is not None and (
                                    source_family.member_names is None
                                    or not set(source_family.member_names).issubset(
                                        family.member_names
                                    )
                                ):
                                    add(
                                        target_family_address,
                                        "input",
                                        family_schema_type,
                                        f"family '{target_family}' in "
                                        f"{family_schema_type} cannot admit "
                                        "every copied source-family suffix",
                                    )
                        if (
                            family_mapping.kind in ("members", "indexed")
                            and family.member_names is not None
                        ):
                            for member in family_mapping.expand_members():
                                if member.suffix not in family.member_names:
                                    add(
                                        member.suffix,
                                        "input",
                                        family_schema_type,
                                        f"'{member.suffix}' is not an admitted member name of "
                                        f"family '{target_family}' in {family_schema_type}",
                                    )
                        if family_mapping.kind in ("members", "indexed"):
                            member_count = len(family_mapping.expand_members())
                            if member_count < family.min_members or (
                                family.max_members is not None and member_count > family.max_members
                            ):
                                add(
                                    target_family_address,
                                    "input",
                                    family_schema_type,
                                    f"family '{target_family}' in "
                                    f"{family_schema_type} does not admit "
                                    f"{member_count} explicit members",
                                )
                    target_output_families = _output_families(target_schema)
                    for target_family, family_mapping in case.output_families:
                        family = target_output_families.get(target_family)
                        if family is None:
                            add(
                                target_family,
                                "output",
                                case.to,
                                f"'{target_family}' is not an output family id of {case.to}",
                            )
                            continue
                        if family_mapping.kind == "copy" and source is not None:
                            source_family = _output_families(source).get(
                                family_mapping.source_family
                            )
                            if source_family is not None:
                                if family.keys != source_family.keys:
                                    add(
                                        target_family,
                                        "output",
                                        case.to,
                                        _naming_differs(
                                            "output", family, case.to, source_family, rule.from_type
                                        ),
                                    )
                                if family.min_members > source_family.min_members:
                                    add(
                                        target_family,
                                        "output",
                                        case.to,
                                        f"family '{target_family}' in {case.to} requires more "
                                        "members than the copied source family guarantees",
                                    )
                                if family.max_members is not None and (
                                    source_family.max_members is None
                                    or source_family.max_members > family.max_members
                                ):
                                    add(
                                        target_family,
                                        "output",
                                        case.to,
                                        f"family '{target_family}' in {case.to} cannot admit "
                                        "every copied source-family member count",
                                    )
                        if family_mapping.kind == "members":
                            member_count = len(family_mapping.members)
                            if member_count > MAX_MEMBERS:
                                add(
                                    target_family,
                                    "output",
                                    case.to,
                                    f"family '{target_family}' in {case.to} exceeds the "
                                    f"{MAX_MEMBERS} member budget",
                                )
                            if member_count < family.min_members or (
                                family.max_members is not None and member_count > family.max_members
                            ):
                                add(
                                    target_family,
                                    "output",
                                    case.to,
                                    f"family '{target_family}' in {case.to} does not admit "
                                    f"{member_count} explicit members",
                                )
                for target_output, _ in case.outputs:
                    check_target_ref(target_output, "output", allow_family_member=True)
                for link in case.links:
                    check_target_ref(link.from_address, "output", allow_family_member=True)
                    check_target_ref(link.to, "input", allow_family_member=True)
                for local_id, node in case.nodes or ():
                    for ref, _ in node.values:
                        check_target_ref(f"{local_id}:{ref}", "input")
    return tuple(problems)
