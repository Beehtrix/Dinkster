"""Flattening: a node body tree becomes flat inputs and outputs with dotted ids.

Flattening reads only the declaration and the node's document state: its
stored input values (and which are wired), its stored output members, and its
stored choices. A member's rows are ``<group>.<key>.<row>`` in a group of
records and ``<group>.<key>`` in a group of values; a choice's rows are
``<choice>.<row>``, with the option key left out of the path.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from keyword import iskeyword
from typing import Any, cast

from dinkster_values import effective_video_facts
from dinkster_values.builtin_types import CORE_STRING

from .body import (
    ID_PATTERN,
    MAX_MEMBERS,
    UNSET,
    BodyRow,
    Button,
    Choice,
    Count,
    Described,
    Editor,
    Formula,
    Group,
    Named,
    Note,
    Numbered,
    Option,
    Preview,
    Row,
    Section,
    State,
    TypeChoice,
    Use,
    choice_scope_rows,
    formula_names,
    formula_reads,
    option_rows,
    scope_rows,
    shared_rows,
)
from .formula import UNKNOWN, FormulaScope, FormulaValues, Outcome, parse_formula
from .model import Input, Output, TypeExpr
from .output_descriptors import output_descriptor_entries


class FlattenError(ValueError):
    """The node's document state does not fit its declared body."""


@dataclass(frozen=True)
class InputSite:
    """A flattened input and the scopes a formula on it sees."""

    input: Input
    frames: tuple[_Frame, ...]


@dataclass(frozen=True)
class OutputSite:
    output: Output
    frames: tuple[_Frame, ...]


@dataclass
class Flattened:
    inputs: list[Input]
    outputs: list[Output]
    choices: list[tuple[str, str]]
    members: list[tuple[str, tuple[str, ...]]] = field(
        default_factory=list[tuple[str, tuple[str, ...]]]
    )
    automatic: list[InputSite] = field(default_factory=list["InputSite"])
    sites: list[InputSite] = field(default_factory=list["InputSite"])
    output_sites: list[OutputSite] = field(default_factory=list["OutputSite"])
    type_bindings: dict[str, TypeExpr] = field(default_factory=dict[str, TypeExpr])
    rules: list[Outcome] = field(default_factory=list[Outcome])
    """The outcome of each of the ``rules`` passed in, in order."""


@dataclass(frozen=True)
class SiteEvaluator:
    """Works out formulas in a row's scope and file arguments at input sites."""

    formula: Callable[[Formula, InputSite | OutputSite], Outcome]
    file: Callable[[str, InputSite], object]
    """The picked file of the file field a lookup argument names: its stored
    wire form, None when no file is picked, unknown when a wire feeds it or
    its row is not chosen. ``NOT_A_FILE`` when the name is not a file field."""
    dependencies: Callable[[Formula | str, InputSite | OutputSite], set[str]]
    """Flattened input ids read by a formula or lookup argument at the site."""
    port_dependencies: Callable[[Sequence[BodyRow], str], set[str]]
    """Inputs controlling a declared port's count and ancestors, even when absent."""


NOT_A_FILE = object()


def site_evaluator(
    stored: Mapping[str, object],
    output_members: Mapping[str, Sequence[str]],
    choices: Mapping[str, str],
    chosen: Mapping[str, str],
    *,
    tables: Mapping[str, object] | None,
    derived: Mapping[str, Formula] | None,
    linked: Callable[[object], bool] | None,
    literal: Callable[[object], object] | None,
    in_use: Mapping[str, object],
    file_facts: Mapping[str, Mapping[str, object]] | None = None,
    list_count_of: Callable[[str], int | None] | None = None,
    linked_list_of: Callable[[str], bool | None] | None = None,
    declared_fact_of: Callable[[str, str], object] | None = None,
    known_only: bool = False,
) -> SiteEvaluator:
    """Evaluates a formula in a row's declaration scope, over the stored
    values, the choices ``chosen`` by a walk, and ``in_use`` for unstored
    automatic fields. ``known_only`` keeps a formula that reads any missing
    fact unknown, even when the formula catches it with ``known()``."""
    flattener = _Flattener(
        tuple(stored),
        stored,
        output_members,
        choices,
        Flattened([], [], []),
        tables=dict(tables or {}),
        derived={name: formula.text for name, formula in (derived or {}).items()},
        linked=linked or (lambda _value: False),
        literal=literal or (lambda value: value),
        formulas=True,
        in_use=in_use,
        file_facts=None if known_only else file_facts or {},
        list_count_of=list_count_of,
        linked_list_of=linked_list_of,
        declared_fact_of=declared_fact_of,
        known_only=known_only,
    )
    flattener.chosen = dict(chosen)
    return SiteEvaluator(
        lambda formula, site: flattener.evaluate(formula, site.frames),
        lambda name, site: flattener.file(name, site.frames),
        lambda formula, site: flattener.dependencies(formula, site.frames),
        flattener.port_dependencies,
    )


def member_id(group_path: str, key: str, row: str | None = None) -> str:
    """The flattened id of a member's row (``None`` for a group of values)."""
    return f"{group_path}.{key}" if row is None else f"{group_path}.{key}.{row}"


def flatten_body(
    body: Sequence[BodyRow],
    stored: Mapping[str, object] | Sequence[str],
    output_members: Mapping[str, Sequence[str]],
    choices: Mapping[str, str],
    *,
    tables: Mapping[str, object] | None = None,
    derived: Mapping[str, Formula] | None = None,
    linked: Callable[[object], bool] | None = None,
    literal: Callable[[object], object] | None = None,
    formulas: bool = True,
    in_use: Mapping[str, object] | None = None,
    rules: Sequence[Formula] = (),
    list_count_of: Callable[[str], int | None] | None = None,
    linked_list_of: Callable[[str], bool | None] | None = None,
    declared_fact_of: Callable[[str, str], object] | None = None,
) -> Flattened:
    """Flatten ``body`` against one node's document state.

    ``stored`` is the node's stored input mapping, or only its input ids when
    the values are not at hand; a count or leader formula whose values are
    missing then falls back to the stored members and choices. ``linked``
    tells a wire from a stored value and ``literal`` unwraps a stored value
    that carries its own type. ``formulas=False`` says the mapping holds only
    some values, such as the descriptions of described rows when a worker
    re-checks a run: formulas are then unknown as well. ``in_use`` holds the
    values in use of automatic fields with nothing stored, which formulas read
    in place of their defaults. Each of ``rules`` is worked out in the body's
    scope."""
    flat = Flattened([], [], [])
    values = stored if isinstance(stored, Mapping) else None
    flattener = _Flattener(
        tuple(stored),
        values,
        output_members,
        choices,
        flat,
        tables=dict(tables or {}),
        derived={name: formula.text for name, formula in (derived or {}).items()},
        linked=linked or (lambda _value: False),
        literal=literal or (lambda value: value),
        formulas=formulas,
        in_use=in_use or {},
        list_count_of=list_count_of,
        linked_list_of=linked_list_of,
        declared_fact_of=declared_fact_of,
    )
    flattener.frames.append(_Frame("", tuple(body)))
    flattener.rows(body, "")
    flat.rules = [flattener.evaluate(rule) for rule in rules]
    return flat


@dataclass(frozen=True)
class _Frame:
    """One scope a formula sees: its flattened prefix, its rows, and its member."""

    prefix: str
    rows: tuple[BodyRow | Use, ...]
    index: int | None = None
    key: str | None = None
    hidden: frozenset[str] = frozenset()
    """Names of this scope under the options of its choice that are not chosen."""


_MISSING = object()


class _LazyValues[K, V](Mapping[K, V]):
    """Formula values worked out only when the formula reads them, so an
    automatic value is worked out only for the formulas that read it."""

    def __init__(
        self,
        thunks: Mapping[K, Callable[[], V]],
        on_read: Callable[[K, object], None] | None = None,
    ) -> None:
        self._thunks = thunks
        self._found: dict[K, V] = {}
        self._on_read = on_read

    def __getitem__(self, name: K) -> V:
        if name not in self._thunks:
            if self._on_read is not None:
                self._on_read(name, UNKNOWN)
            raise KeyError(name)
        if name not in self._found:
            self._found[name] = self._thunks[name]()
        value = self._found[name]
        if self._on_read is not None:
            self._on_read(name, value)
        return value

    def __iter__(self) -> Iterator[K]:
        return iter(self._thunks)

    def __len__(self) -> int:
        return len(self._thunks)


def scope_member_type(expr: TypeExpr, member: str) -> TypeExpr:
    if expr.kind == "variable" or (expr.kind == "record" and expr.template_id):
        return replace(expr, template_id=f"{member}:{expr.template_id}")
    return replace(
        expr,
        element=None if expr.element is None else scope_member_type(expr.element, member),
        elements=tuple(scope_member_type(item, member) for item in expr.elements),
    )


def described_ids(body: Sequence[BodyRow], ids: Iterable[str]) -> set[str]:
    """The ids among ``ids`` that store the description of a ``Described`` row."""

    def describes(rows: tuple[BodyRow | Use, ...], parts: list[str]) -> bool:
        for row in scope_rows(rows):
            if not parts or _row_id(row) != parts[0]:
                continue
            if isinstance(row, Described) and len(parts) == 1:
                return True
            if isinstance(row, Group) and row.member is not None and len(parts) >= 3:
                if describes(row.member, parts[2:]):
                    return True
            elif isinstance(row, Choice) and describes(choice_scope_rows(row), parts[1:]):
                return True
            elif isinstance(row, TypeChoice):
                variants = row.variants or ()
                inner = (*row.rows, *(r for variant in variants for r in variant.rows))
                if describes(inner, parts[1:]):
                    return True
        return False

    return {flat_id for flat_id in ids if describes(tuple(body), flat_id.split("."))}


def _key_position(keys: Numbered | Named, key: str) -> int | None:
    """The position the naming rule gives a key, or ``None`` if the rule cannot make it."""
    if isinstance(keys, Named):
        return keys.names.index(key) if key in keys.names else None
    number = key.removeprefix(keys.prefix)
    if number == key and keys.prefix:
        return None
    if not number.isascii() or not number.isdecimal():
        return None
    position = int(number) - keys.start
    if position < 0 or keys.key(position) != key:
        return None
    return position


def apply_use(row: BodyRow, use: Use) -> BodyRow:
    """A shared row as one option places it, with that place's overrides."""
    if isinstance(row, Input):
        changes: dict[str, object] = {}
        if use.label is not UNSET:
            changes["label"] = use.label
        if use.tooltip is not UNSET:
            changes["tooltip"] = use.tooltip
        if use.widget is not UNSET:
            changes["widget"] = use.widget
        if use.on_edit is not UNSET:
            changes["on_edit"] = use.on_edit
        if use.required is not UNSET:
            changes["required"] = use.required
            if use.required:
                changes["default"] = None
        if use.default is not UNSET and use.required is not True:
            changes["default"] = use.default
        return replace(row, **changes)
    if isinstance(row, Choice):
        changes = {}
        if use.label is not UNSET:
            changes["label"] = use.label
        if use.tooltip is not UNSET:
            changes["tooltip"] = use.tooltip
        if use.required is not UNSET:
            changes["required"] = use.required
        if use.only is not None:
            changes["options"] = tuple(o for o in row.options if o.key in use.only)
        if use.default is not UNSET:
            changes["default"] = use.default
        choice = replace(row, **changes)
        if use.inside:
            inner = {item.id: item for item in use.inside}
            choice = replace(
                choice,
                shared=tuple(_use_inside(item, inner) for item in choice.shared),
                options=tuple(
                    replace(option, rows=tuple(_use_inside(item, inner) for item in option.rows))
                    for option in choice.options
                ),
            )
        return choice
    return row


def _use_inside(row: BodyRow | Use, inner: Mapping[str, Use]) -> BodyRow | Use:
    if isinstance(row, (Section, Row)):
        return replace(row, rows=cast("Any", tuple(_use_inside(item, inner) for item in row.rows)))
    if isinstance(row, Use):
        override = inner.get(row.id)
        return row if override is None else _merge_use(row, override)
    override = inner.get(row.id) if not isinstance(row, Row) else None
    return row if override is None else apply_use(row, override)


def _merge_use(place: Use, override: Use) -> Use:
    """An inner ``Use`` over a place that is itself a ``Use``: the inner one wins."""
    return Use(
        place.id,
        label=override.label if override.label is not UNSET else place.label,
        tooltip=override.tooltip if override.tooltip is not UNSET else place.tooltip,
        widget=override.widget if override.widget is not UNSET else place.widget,
        default=override.default if override.default is not UNSET else place.default,
        required=override.required if override.required is not UNSET else place.required,
        on_edit=override.on_edit if override.on_edit is not UNSET else place.on_edit,
        only=override.only if override.only is not None else place.only,
        inside=(*place.inside, *override.inside),
    )


def _has_required_row(group: Group) -> bool:
    """Whether a member has a required input of its own, so the minimum binds."""
    rows = (group.value,) if group.value is not None else group.member or ()
    return any(isinstance(row, Input) and row.required for row in scope_rows(cast("Any", rows)))


def _through_layout(rows: Sequence[BodyRow | Use]) -> list[BodyRow | Use]:
    """A scope's rows with the rows of its sections and Rows in their place."""
    found: list[BodyRow | Use] = []
    for row in rows:
        if isinstance(row, (Section, Row)):
            found.extend(_through_layout(row.rows))
        else:
            found.append(row)
    return found


def _row_id(row: BodyRow | Use) -> str:
    return "" if isinstance(row, Row) else row.id


def _frozen(value: object) -> object:
    """JSON lists as the tuples a declaration holds."""
    if isinstance(value, list):
        return tuple(_frozen(item) for item in cast("list[object]", value))
    return value


class _Flattener:
    def __init__(
        self,
        stored_ids: Sequence[str],
        values: Mapping[str, object] | None,
        output_members: Mapping[str, Sequence[str]],
        choices: Mapping[str, str],
        flat: Flattened,
        *,
        tables: Mapping[str, object],
        derived: Mapping[str, str],
        linked: Callable[[object], bool],
        literal: Callable[[object], object],
        formulas: bool,
        in_use: Mapping[str, object],
        file_facts: Mapping[str, Mapping[str, object]] | None = None,
        list_count_of: Callable[[str], int | None] | None = None,
        linked_list_of: Callable[[str], bool | None] | None = None,
        declared_fact_of: Callable[[str, str], object] | None = None,
        known_only: bool = False,
    ) -> None:
        self.stored_ids = stored_ids
        self.in_use = in_use
        self.formulas = formulas
        self.values = values
        self.output_members = output_members
        self.choices = choices
        self.flat = flat
        self.tables = tables
        self.derived = derived
        self.linked = linked
        self.literal = literal
        # Structural walks leave facts unknown; only automatic sites receive them.
        self.file_facts = file_facts
        self.list_count_of = list_count_of
        self.linked_list_of = linked_list_of
        self.declared_fact_of = declared_fact_of
        self.known_only = known_only
        self.frames: list[_Frame] = []
        self.chosen: dict[str, str] = {}
        self.reading_choices: set[str] = set()

    def discovered(self, path: str) -> list[str]:
        """Member keys the document names under a group, in its order.

        The run's member list for the group comes first and gives the order,
        because a member whose only stored state is a choice or an output has
        no stored input to place it; keys found only in stored ids follow."""
        found: list[str] = list(dict.fromkeys(self.output_members.get(path, ())))
        head = path + "."
        for stored in (*self.stored_ids, *self.choices):
            if stored.startswith(head):
                key = stored[len(head) :].split(".", 1)[0]
                if key and key not in found:
                    found.append(key)
        return found

    def value(
        self,
        flat_id: str,
        defaults: Mapping[str, object],
        frames: Sequence[_Frame] = (),
    ) -> tuple[object, bool]:
        """A stored value as a formula reads it, and whether a wire feeds it."""
        if self.known_only and not self.known_ancestors(flat_id, defaults, frames):
            return UNKNOWN, False
        if self.known_only and (leader := self.choice_leader(flat_id, frames)) is not None:
            if flat_id in self.reading_choices:
                return UNKNOWN, False
            self.reading_choices.add(flat_id)
            try:
                value = self.evaluate(*leader)
            finally:
                self.reading_choices.remove(flat_id)
            chosen = self.chosen.get(flat_id, self.choices.get(flat_id))
            return (value if isinstance(value, str) and value == chosen else UNKNOWN), False
        if flat_id in self.chosen:
            return self.chosen[flat_id], False
        if flat_id in self.choices:
            return self.choices[flat_id], False
        if self.values is None:
            return UNKNOWN, False
        raw = self.values.get(flat_id, _MISSING)
        if raw is _MISSING:
            if flat_id in self.in_use:
                return self.in_use[flat_id], False
            return defaults.get(flat_id), False
        if self.linked(raw):
            return UNKNOWN, True
        return self.literal(raw), False

    def known_ancestors(
        self, flat_id: str, defaults: Mapping[str, object], frames: Sequence[_Frame]
    ) -> bool:
        parts = flat_id.split(".")
        for end in range(1, len(parts)):
            ancestor = ".".join(parts[:end])
            if self.choice_leader(ancestor, frames) is not None:
                if self.value(ancestor, defaults, frames)[0] is UNKNOWN:
                    return False
        return True

    def unchosen(self, rows: tuple[BodyRow | Use, ...], prefix: str) -> set[str]:
        """The names, as a formula in this scope writes them, of rows under an
        option that is not chosen: a formula reads them as unknown."""
        hidden: set[str] = set()
        for row in scope_rows(rows):
            if isinstance(row, Choice):
                path = prefix + row.id
                key = self.chosen.get(path, self.choices.get(path))
                live = option_rows(row, key) if key is not None and row.option(key) else ()
                kept = formula_names(live).names
                every = formula_names(choice_scope_rows(row)).names
                hidden.update(f"{row.id}.{name}" for name in every if name not in kept)
                hidden.update(f"{row.id}.{name}" for name in self.unchosen(live, f"{path}."))
            elif isinstance(row, TypeChoice):
                inner = self.unchosen(row.rows, f"{prefix}{row.id}.")
                hidden.update(f"{row.id}.{name}" for name in inner)
        return hidden

    def defaults(
        self,
        rows: Sequence[BodyRow | Use],
        prefix: str,
        found: dict[str, object],
        shared: Mapping[str, BodyRow] | None = None,
    ) -> None:
        """The default of each field by flattened id, under the chosen options
        and the members the document names, with each ``Use`` override."""
        for row in rows:
            if isinstance(row, Use):
                if shared is not None and row.id in shared:
                    self.defaults((apply_use(shared[row.id], row),), prefix, found)
            elif isinstance(row, (Section, Row)):
                self.defaults(row.rows, prefix, found, shared)
            elif isinstance(row, (Input, State)):
                found[prefix + row.id] = row.default
            elif isinstance(row, Choice):
                path = prefix + row.id
                key = self.chosen.get(path, self.choices.get(path))
                option = None if key is None else row.option(key)
                if option is not None:
                    self.defaults(option.rows, f"{path}.", found, shared_rows(row))
            elif isinstance(row, TypeChoice):
                path = prefix + row.id
                variant = next(
                    (item for item in row.variants or () if item.key == self.choices.get(path)),
                    None,
                )
                rows_here = (*row.rows, *(variant.rows if variant is not None else ()))
                self.defaults(rows_here, f"{path}.", found)
            elif isinstance(row, Group):
                path = prefix + row.id
                for key in self.discovered(path):
                    if row.value is not None:
                        found[member_id(path, key)] = getattr(row.value, "default", None)
                    else:
                        self.defaults(row.member or (), f"{member_id(path, key)}.", found)

    @property
    def at_hand(self) -> bool:
        """Whether stored values are here to work formulas out; a worker
        re-checking a run has only the members and choices the run names."""
        return self.values is not None and self.formulas

    def wired(self, flat_id: str) -> bool:
        if self.values is None or flat_id in self.chosen or flat_id in self.choices:
            return False
        raw = self.values.get(flat_id, _MISSING)
        return raw is not _MISSING and self.linked(raw)

    def names_at(
        self, frames: Sequence[_Frame]
    ) -> tuple[dict[str, str], dict[str, str], set[str], set[str], set[str]]:
        """What a formula in the scope of ``frames`` names: each name's kind,
        its flattened id, the inputs, the unknown names and the file fields."""
        names: dict[str, str] = {}
        where: dict[str, str] = {}
        inputs: set[str] = set()
        unknown: set[str] = set()
        files: set[str] = set()
        for frame in frames:
            found = formula_names(frame.rows)
            hidden = self.unchosen(frame.rows, frame.prefix) | frame.hidden
            for name, kind in found.names.items():
                names[name] = kind
                where[name] = frame.prefix + name
                for held, present in (
                    (inputs, name in found.inputs),
                    (unknown, name in hidden),
                    (files, name in found.assets),
                ):
                    if present:
                        held.add(name)
                    else:
                        held.discard(name)
        return names, where, inputs, unknown, files

    def type_choices_at(self, frames: Sequence[_Frame]) -> frozenset[str]:
        found: set[str] = set()
        for frame in frames:
            own = formula_names(frame.rows)
            found.difference_update(own.names)
            found.update(own.type_choices)
        return frozenset(found)

    def variant_key(self, choice: TypeChoice, path: str) -> str | None:
        return (
            choice.default
            if self.formulas and choice.default is not None and path not in self.stored_ids
            else self.choices.get(path, choice.default)
        )

    def choice_key(self, choice: Choice, path: str, frames: Sequence[_Frame]) -> str | None:
        if choice.leader is None or not self.at_hand:
            return self.choices.get(path)
        self.reading_choices.add(path)
        try:
            outcome = self.evaluate(choice.leader, frames)
        finally:
            self.reading_choices.remove(path)
        if isinstance(outcome, str) and choice.option(outcome) is not None:
            return outcome
        if outcome is None and not choice.required:
            return None
        return choice.options[0].key

    def selected_variant(self, path: str, frames: Sequence[_Frame]) -> object:
        """Read active declaration state without relying on the row traversal order."""

        def placed(
            rows: tuple[BodyRow | Use, ...], shared: dict[str, BodyRow]
        ) -> Iterator[BodyRow]:
            for row in rows:
                if isinstance(row, Use):
                    yield apply_use(shared[row.id], row)
                elif isinstance(row, (Section, Row)):
                    yield from placed(row.rows, shared)
                else:
                    yield row

        def walk(
            rows: tuple[BodyRow | Use, ...], scopes: tuple[_Frame, ...], parts: list[str]
        ) -> object:
            for row in scope_rows(rows):
                if _row_id(row) != parts[0]:
                    continue
                here = scopes[-1].prefix + parts[0]
                if isinstance(row, TypeChoice):
                    key = self.variant_key(row, here)
                    variant = None if key is None else row.variant(key)
                    if variant is None:
                        return UNKNOWN
                    if len(parts) == 1:
                        return key
                    inner = (*row.rows, *variant.rows)
                    return walk(inner, (*scopes, _Frame(f"{here}.", inner)), parts[1:])
                if isinstance(row, Choice) and len(parts) > 1:
                    if here in self.reading_choices:
                        return UNKNOWN
                    key = self.choice_key(row, here, scopes)
                    option = None if key is None else row.option(key)
                    if option is not None:
                        inner = tuple(placed(option.rows, shared_rows(row)))
                        return walk(inner, (*scopes, _Frame(f"{here}.", inner)), parts[1:])
                if isinstance(row, Group) and row.member is not None and len(parts) > 2:
                    members = (
                        self.counted_keys(row, here, scopes)
                        if isinstance(row.grows, Count)
                        else self.discovered(here)
                    )
                    if parts[1] in members:
                        assert row.keys is not None
                        position = _key_position(row.keys, parts[1])
                        return walk(
                            row.member,
                            (
                                *scopes,
                                _Frame(f"{here}.{parts[1]}.", row.member, position, parts[1]),
                            ),
                            parts[2:],
                        )
                return UNKNOWN
            return UNKNOWN

        return walk(frames[0].rows, (frames[0],), path.split("."))

    def choice_leader(
        self, path: str, frames: Sequence[_Frame]
    ) -> tuple[Formula, tuple[_Frame, ...]] | None:
        """A choice's leader and its declaration scope, not its selected key."""
        if not frames:
            return None

        def walk(
            parts: list[str], scopes: tuple[_Frame, ...], rows: tuple[BodyRow | Use, ...]
        ) -> tuple[Formula, tuple[_Frame, ...]] | None:
            for row in scope_rows(rows):
                if _row_id(row) != parts[0]:
                    continue
                here = scopes[-1].prefix + parts[0]
                if isinstance(row, Choice):
                    if len(parts) == 1:
                        return None if row.leader is None else (row.leader, scopes)
                    every = choice_scope_rows(row)
                    key = self.chosen.get(here, self.choices.get(here))
                    live = option_rows(row, key) if key is not None else every
                    hidden = frozenset(
                        formula_names(every).names.keys() - formula_names(live).names.keys()
                    )
                    return walk(
                        parts[1:], (*scopes, _Frame(f"{here}.", every, hidden=hidden)), live
                    )
                if isinstance(row, Group) and row.member is not None and len(parts) > 2:
                    assert row.keys is not None
                    position = _key_position(row.keys, parts[1])
                    return walk(
                        parts[2:],
                        (*scopes, _Frame(f"{here}.{parts[1]}.", row.member, position, parts[1])),
                        row.member,
                    )
                if isinstance(row, TypeChoice) and len(parts) > 1:
                    key = self.choices.get(here)
                    variant = None if key is None else row.variant(key)
                    rows = (*row.rows, *(variant.rows if variant is not None else ()))
                    return walk(parts[1:], (*scopes, _Frame(f"{here}.", rows)), rows)
            return None

        return walk(path.split("."), (frames[0],), frames[0].rows)

    def dependencies(
        self,
        formula: Formula | str,
        frames: Sequence[_Frame],
        seen_choices: frozenset[str] = frozenset(),
    ) -> set[str]:
        names, where, inputs, unknown, files = self.names_at(frames)
        if isinstance(formula, str) and formula in files:
            return {where[formula]} if formula not in unknown else set()
        scope = FormulaScope(
            names=names,
            inputs=frozenset(inputs),
            tables=self.tables,
            derived=self.derived,
            in_member=any(frame.index is not None for frame in frames),
            type_choices=self.type_choices_at(frames),
        )
        reads: set[str] = set()
        paths: set[str] = set()
        for name in formula_reads(Formula(formula) if isinstance(formula, str) else formula, scope):
            if name not in where or name in unknown:
                continue
            flat_id = where[name]
            paths.add(flat_id)
            if names[name].endswith("[]"):
                group, row = flat_id.rsplit(".", 1)
                reads.update(f"{group}.{key}.{row}" for key in self.discovered(group))
            else:
                reads.add(flat_id)
        for flat_id in reads | paths:
            parts = flat_id.split(".")
            for end in range(1, len(parts) + 1):
                path = ".".join(parts[:end])
                if path not in seen_choices and (leader := self.choice_leader(path, frames)):
                    reads.update(self.dependencies(*leader, seen_choices | {path}))
        return reads

    def port_dependencies(self, body: Sequence[BodyRow], port: str) -> set[str]:
        def walk(
            rows: tuple[BodyRow | Use, ...], parts: list[str], frames: tuple[_Frame, ...]
        ) -> tuple[bool, set[str]]:
            found: set[str] = set()
            declared = False
            for row in scope_rows(rows):
                if not parts or _row_id(row) != parts[0]:
                    continue
                path = frames[-1].prefix + _row_id(row)
                if isinstance(row, Group) and len(parts) >= 2:
                    assert row.keys is not None
                    position = _key_position(row.keys, parts[1])
                    if position is None:
                        continue
                    if row.value is not None:
                        present, reads = len(parts) == 2, set[str]()
                        if (
                            present
                            and isinstance(row.value, Output)
                            and isinstance(row.value.list_count, Formula)
                        ):
                            reads.update(
                                self.dependencies(
                                    row.value.list_count,
                                    (*frames, _Frame(f"{path}.", (), position, parts[1])),
                                )
                            )
                    else:
                        member_rows = row.member or ()
                        present, reads = walk(
                            member_rows,
                            parts[2:],
                            (
                                *frames,
                                _Frame(f"{path}.{parts[1]}.", member_rows, position, parts[1]),
                            ),
                        )
                    if present:
                        declared = True
                        found.update(reads)
                        if isinstance(row.grows, Count):
                            found.update(self.dependencies(row.grows.formula, frames))
                elif isinstance(row, Choice) and len(parts) >= 2:
                    for option in row.options:
                        present, reads = walk(
                            option_rows(row, option.key),
                            parts[1:],
                            (*frames, _Frame(f"{path}.", choice_scope_rows(row))),
                        )
                        if present:
                            declared = True
                            found.update(reads)
                            if row.leader is not None:
                                found.update(self.dependencies(row.leader, frames))
                elif isinstance(row, TypeChoice) and len(parts) >= 2:
                    for variant_rows in (
                        (tuple((*row.rows, *variant.rows)) for variant in row.variants or ())
                        if row.variants is not None
                        else (row.rows,)
                    ):
                        present, reads = walk(
                            variant_rows,
                            parts[1:],
                            (*frames, _Frame(f"{path}.", variant_rows)),
                        )
                        declared |= present
                        found.update(reads)
                elif isinstance(row, (Input, Output, State)) and len(parts) == 1:
                    declared = True
                    if isinstance(row, Output) and isinstance(row.list_count, Formula):
                        found.update(self.dependencies(row.list_count, frames))
            return declared, found

        rows = tuple(body)
        return walk(rows, port.split("."), (_Frame("", rows),))[1]

    def file(self, name: str, frames: Sequence[_Frame]) -> object:
        """The stored wire form of the file field ``name`` names in the scope
        of ``frames``: None when no file is picked, unknown when a wire feeds
        it or its row is not chosen, ``NOT_A_FILE`` when it is no file field."""
        if not self.at_hand:
            return UNKNOWN
        _, where, _, unknown, files = self.names_at(frames)
        if name not in files:
            return NOT_A_FILE
        if name in unknown:
            return UNKNOWN
        defaults: dict[str, object] = {}
        self.defaults(frames[0].rows, "", defaults)
        return self.value(where[name], defaults)[0]

    def evaluate(self, formula: Formula, frames: Sequence[_Frame] | None = None) -> Outcome:
        """Work out a formula over stored values and link state, in the scope
        of ``frames`` (by default where the walk stands)."""
        if not self.at_hand:
            return UNKNOWN
        frames = self.frames if frames is None else frames
        names, where, inputs, unknown, files = self.names_at(frames)
        defaults: dict[str, object] = {}
        self.defaults(frames[0].rows, "", defaults)
        member = next((frame for frame in reversed(frames) if frame.index is not None), None)
        values: dict[str, Callable[[], object]] = {}
        wired: dict[str, bool] = {}
        sizes: dict[str, int] = {}
        keys: dict[str, Sequence[str]] = {}
        facts: dict[tuple[str, str], object] = {}
        for name in files - unknown if self.file_facts is not None else ():
            value = self.value(where[name], defaults)[0]
            if not isinstance(value, Mapping):
                continue
            asset = cast("Mapping[str, object]", value)
            if "probe" in asset or "timeline" in asset:
                try:
                    media = effective_video_facts(asset)
                except (ValueError, TypeError, KeyError):
                    continue
                for fact, key in (
                    ("width", "width"),
                    ("height", "height"),
                    ("frames", "frame_count"),
                ):
                    if media.get(key) is not None:
                        facts[fact, name] = media[key]
                for fact in ("fps", "duration"):
                    if media.get(fact) is not None:
                        facts[fact, name] = float(cast(Any, media[fact]))
                facts["kind", name] = "video"
                continue
            digest = asset.get("digest")
            if not isinstance(digest, str):
                continue
            assert self.file_facts is not None
            decoded = self.file_facts.get(digest, {})
            for fact in ("width", "height", "frames", "fps", "duration"):
                if fact in decoded:
                    facts[fact, name] = decoded[fact]
            filename, media_type = asset.get("name"), asset.get("mediaType")
            if isinstance(filename, str):
                facts["filename", name] = filename.replace("\\", "/").rsplit("/", 1)[-1]
            if isinstance(media_type, str) and media_type:
                family = media_type.split("/", 1)[0] if "/" in media_type else ""
                facts["kind", name] = (
                    "3d"
                    if family == "model"
                    else family
                    if family in ("image", "video", "audio", "text")
                    else "file"
                )
        for name, kind in names.items():
            flat_id = where[name]
            if name in unknown:
                # A row under an option that is not chosen is unknown and has no
                # wire; so is a group there, its size and its members' rows.
                if kind not in ("group", "opaque"):
                    values[name] = lambda: UNKNOWN
                if name in inputs:
                    wired[name] = False
            elif kind == "group":
                keys[name] = tuple(self.discovered(flat_id))
                sizes[name] = len(keys[name])
            elif kind.endswith("[]"):
                group_path, row_id = flat_id.rsplit(".", 1)
                values[name] = lambda group_path=group_path, row_id=row_id: tuple(
                    self.value(f"{group_path}.{key}.{row_id}", defaults, frames)[0]
                    for key in self.discovered(group_path)
                )
            else:
                if kind != "opaque":
                    values[name] = lambda flat_id=flat_id: self.value(flat_id, defaults, frames)[0]
                if name in inputs:
                    wired[name] = self.wired(flat_id)
        scope = FormulaScope(
            names=names,
            inputs=frozenset(inputs),
            tables=self.tables,
            derived=self.derived,
            in_member=member is not None,
            type_choices=self.type_choices_at(frames),
        )
        fact_reads: dict[tuple[str, str], Callable[[], object]] = {
            key: lambda value=value: value for key, value in facts.items()
        }
        for name in scope.type_choices:
            path = where[name]
            fact_reads["selected_variant", name] = lambda path=path: self.selected_variant(
                path, frames
            )
        if self.linked_list_of is not None:
            read_list = self.linked_list_of
            for name in inputs - unknown:
                flat_id = where[name]
                fact_reads["linked_list", name] = lambda flat_id=flat_id: (
                    UNKNOWN if (is_list := read_list(flat_id)) is None else is_list
                )
        if self.list_count_of is not None:
            read_count = self.list_count_of
            for name in inputs - unknown:
                flat_id = where[name]
                fact_reads["list_count", name] = lambda flat_id=flat_id: (
                    UNKNOWN if (count := read_count(flat_id)) is None else count
                )
        unresolved = False

        def read(_name: object, value: object) -> None:
            nonlocal unresolved
            if value is UNKNOWN:
                unresolved = True
            elif isinstance(value, tuple):
                for item in cast("tuple[object, ...]", value):
                    read(_name, item)

        def read_scoped(name: str, value: object) -> None:
            if not self.known_ancestors(where[name], defaults, frames):
                read(name, UNKNOWN)
            else:
                read(name, value)

        def declared(name: str, fact: str) -> object:
            if name in unknown or self.declared_fact_of is None:
                value = UNKNOWN
            else:
                value = self.declared_fact_of(where[name], fact)
            # A formula may use known() to select another declared fact, but
            # an unresolved input's membership cannot establish a declaration.
            if self.known_only and (
                name in unknown or not self.known_ancestors(where[name], defaults, frames)
            ):
                read(name, UNKNOWN)
            return value

        result = parse_formula(formula.text, scope).evaluate(
            FormulaValues(
                values=_LazyValues(values, read_scoped if self.known_only else None),
                linked=wired,
                group_sizes=(
                    _LazyValues(
                        {name: lambda size=size: size for name, size in sizes.items()}, read_scoped
                    )
                    if self.known_only
                    else sizes
                ),
                group_keys=(
                    _LazyValues(
                        {name: lambda key=key: key for name, key in keys.items()}, read_scoped
                    )
                    if self.known_only
                    else keys
                ),
                facts=_LazyValues(
                    fact_reads,
                    (lambda fact, value: read_scoped(fact[1], value)) if self.known_only else None,
                ),
                member_index=None if member is None else member.index,
                member_key=None if member is None else member.key,
                declared=declared,
            )
        )
        return UNKNOWN if self.known_only and unresolved else result

    def rows(
        self,
        rows: Sequence[BodyRow | Use],
        prefix: str,
        shared: Mapping[str, BodyRow] | None = None,
        member: str | None = None,
        required: bool = True,
    ) -> None:
        # A scope's rows flatten in one canonical order, by id, so reordering
        # rows or moving one between sections leaves the flat interface and
        # its signature unchanged. Member order is the run's and is kept.
        for row in sorted(_through_layout(rows), key=_row_id):
            if isinstance(row, Use):
                assert shared is not None
                row = apply_use(shared[row.id], row)
            self.row(row, prefix, member, required)

    def row(self, row: BodyRow, prefix: str, member: str | None, required: bool) -> None:
        path = f"{prefix}{row.id}" if not isinstance(row, Row) else prefix
        if isinstance(row, Input):
            if not row.sent:
                return
            spec = replace(row, id=path, required=row.required and required)
            if member is not None:
                spec = replace(spec, type=scope_member_type(spec.type, member))
            self.flat.inputs.append(spec)
            site = InputSite(spec, tuple(self.frames))
            self.flat.sites.append(site)
            if spec.automatic is not None and self.values is not None and path not in self.values:
                self.flat.automatic.append(site)
        elif isinstance(row, Output):
            spec = replace(row, id=path)
            if row.type_from_first is not None:
                keys = self.discovered(row.type_from_first)
                spec = replace(
                    spec,
                    type=scope_member_type(row.type, member_id(row.type_from_first, keys[0]))
                    if keys
                    else row.type,
                    type_from_first=None,
                )
            if member is not None:
                spec = replace(spec, type=scope_member_type(spec.type, member))
            self.flat.outputs.append(spec)
            self.flat.output_sites.append(OutputSite(spec, tuple(self.frames)))
        elif isinstance(row, State):
            if row.part_of_run:
                spec = row.as_input(path)
                self.flat.inputs.append(spec)
                self.flat.sites.append(InputSite(spec, tuple(self.frames)))
        elif isinstance(row, Group):
            self.group(row, path, member, required)
        elif isinstance(row, Choice):
            self.choice(row, path, member, required)
        elif isinstance(row, TypeChoice):
            self.type_choice(row, path, member, required)
        elif isinstance(row, Described):
            self.described(row, path)
        else:
            assert isinstance(row, (Note, Button, Editor, Preview))

    def member_keys(self, group: Group, path: str) -> list[str]:
        assert group.keys is not None
        if isinstance(group.grows, Count):
            return self.counted_keys(group, path)
        if not isinstance(group.grows, str):
            raise FlattenError(
                f"group '{path}' follows a list, and a field that holds a list of assets "
                "is not built yet"
            )
        found = self.discovered(path)
        assert group.keys is not None
        for key in found:
            if _key_position(group.keys, key) is None:
                raise FlattenError(
                    f"group '{path}' has a member key its naming rule cannot make: {key!r}"
                )
        if group.max_members is not None and len(found) > group.max_members:
            raise FlattenError(f"group '{path}' has more than {group.max_members} members")
        if len(found) < group.min_members and _has_required_row(group):
            raise FlattenError(
                f"{path} needs at least {group.min_members} members; the run has {len(found)}"
            )
        if len(found) > MAX_MEMBERS:
            raise FlattenError(f"group '{path}' has {len(found)} members, budget is {MAX_MEMBERS}")
        return found

    def counted_keys(
        self, group: Group, path: str, frames: Sequence[_Frame] | None = None
    ) -> list[str]:
        """The first N keys of the naming rule, N from the count formula.

        When the formula's values are not at hand (a worker re-checking a
        run), the members the run names stand, and must be those keys. A
        formula that fails or reads unknown gives ``min_members``."""
        assert isinstance(group.grows, Count) and group.keys is not None
        if not self.at_hand:
            found = self.discovered(path)
            count = len(found)
        else:
            found = None
            outcome = self.evaluate(group.grows.formula, frames)
            count = outcome if type(outcome) is int and outcome >= 0 else group.min_members
        limit = MAX_MEMBERS if group.max_members is None else group.max_members
        if isinstance(group.keys, Named):
            limit = min(limit, len(group.keys.names))
        count = min(count, limit)
        keys = [
            group.keys.key(index) if isinstance(group.keys, Numbered) else group.keys.names[index]
            for index in range(count)
        ]
        if found is not None and found != keys:
            raise FlattenError(f"group '{path}' members must be its first {count} keys")
        return keys

    def group(self, group: Group, path: str, member: str | None, required: bool) -> None:
        keys = self.member_keys(group, path)
        self.flat.members.append((path, tuple(keys)))
        for position, key in enumerate(keys):
            member_required = required and (
                not group.optional_after_minimum or position < group.min_members
            )
            scope = member_id(path, key) if group.independent_types else member
            if group.value is not None:
                self.frames.append(_Frame(f"{path}.", (), position, key))
                self.row(replace(group.value, id=key), f"{path}.", scope, member_required)
            else:
                assert group.member is not None
                prefix = f"{member_id(path, key)}."
                self.frames.append(_Frame(prefix, group.member, position, key))
                self.rows(group.member, prefix, member=scope, required=member_required)
            self.frames.pop()

    def choice(self, choice: Choice, path: str, member: str | None, required: bool) -> None:
        stored = self.choices.get(path)
        key = self.choice_key(choice, path, self.frames)
        if choice.leader is not None and self.at_hand:
            if stored is not None and stored != key:
                raise FlattenError(f"choice '{path}' is led by a formula; {stored!r} was stored")
        if key is None:
            if choice.required:
                raise FlattenError(f"required choice '{path}' has no stored option")
            return
        option: Option | None = choice.option(key)
        if option is None:
            raise FlattenError(f"choice '{path}' has unknown option {key!r}")
        self.chosen[path] = key
        self.flat.choices.append((path, key))
        shared = shared_rows(choice)
        every = choice_scope_rows(choice)
        kept = formula_names(option_rows(choice, key)).names
        hidden = frozenset(name for name in formula_names(every).names if name not in kept)
        self.frames.append(_Frame(f"{path}.", every, hidden=hidden))
        self.rows(option.rows, f"{path}.", shared, member, required)
        self.frames.pop()

    def described(self, described: Described, path: str) -> None:
        """The description stored under the row's own id, and one row per entry."""
        spec = Input(path, TypeExpr.concrete(CORE_STRING), required=False, hidden=True, pin=False)
        self.flat.inputs.append(spec)
        self.flat.sites.append(InputSite(spec, tuple(self.frames)))
        if self.values is None:
            if any(stored.startswith(path + ".") for stored in self.stored_ids):
                raise FlattenError(f"described rows '{path}' need the stored description")
            return
        raw = self.values.get(path)
        if raw is None:
            entries: tuple[dict[str, object], ...] = ()
        elif self.linked(raw):
            raise FlattenError(f"described '{path}': the description is a stored value, not a wire")
        else:
            try:
                entries = output_descriptor_entries(self.literal(raw))
            except ValueError as error:
                raise FlattenError(f"described '{path}': {error}") from error
        if not described.min_entries <= len(entries) <= described.max_entries:
            raise FlattenError(f"described '{path}' has {len(entries)} entries, outside its bounds")
        ids: set[str] = set()
        labels: set[str] = set()
        for entry in entries:
            entry_id, label, kind_id = entry.get("id"), entry.get("label"), entry.get("kind")
            if (
                not isinstance(entry_id, str)
                or not ID_PATTERN.match(entry_id)
                or iskeyword(entry_id)
            ):
                raise FlattenError(f"described '{path}': entry id {entry_id!r} is not a row id")
            if not isinstance(label, str) or not label.strip() or len(label) > 256 or "\0" in label:
                raise FlattenError(f"described '{path}': entry {entry_id} needs a label")
            if entry_id in ids or label in labels:
                raise FlattenError(f"described '{path}': entry ids and labels must be unique")
            ids.add(entry_id)
            labels.add(label)
            kind = described.kind(kind_id) if isinstance(kind_id, str) else None
            if kind is None:
                raise FlattenError(
                    f"described '{path}': entry {entry_id} has unknown kind {kind_id!r}"
                )
            if described.fixed_ids and entry_id != kind.id:
                raise FlattenError(f"described '{path}': fixed entry ids equal their kind ids")
            flat_id = f"{path}.{entry_id}"
            extra = {
                name: value for name, value in entry.items() if name not in ("id", "label", "kind")
            }
            if isinstance(kind, Output):
                if extra:
                    raise FlattenError(
                        f"described '{path}': output entry {entry_id} takes no fields"
                    )
                spec = replace(kind, id=flat_id, label=label)
                self.flat.outputs.append(spec)
                self.flat.output_sites.append(OutputSite(spec, tuple(self.frames)))
                continue
            changes: dict[str, object] = {"id": flat_id, "label": label}
            if "default" in extra:
                changes["default"] = _frozen(extra.pop("default"))
            if extra:
                widget = kind.widget
                names: set[str] = (
                    {item.name for item in fields(widget)} if is_dataclass(widget) else set()
                )
                unknown = sorted(set(extra) - names)
                if unknown:
                    raise FlattenError(
                        f"described '{path}': entry {entry_id} has fields its widget lacks: "
                        f"{', '.join(unknown)}"
                    )
                try:
                    changes["widget"] = replace(
                        cast("Any", widget),
                        **{name: _frozen(value) for name, value in extra.items()},
                    )
                except (TypeError, ValueError) as error:
                    raise FlattenError(f"described '{path}': entry {entry_id}: {error}") from error
            try:
                spec = replace(kind, **changes)
                self.flat.inputs.append(spec)
                self.flat.sites.append(InputSite(spec, tuple(self.frames)))
            except (TypeError, ValueError) as error:
                raise FlattenError(f"described '{path}': entry {entry_id}: {error}") from error

    def type_choice(
        self, choice: TypeChoice, path: str, member: str | None, required: bool
    ) -> None:
        if choice.variants is None:
            assert choice.type is not None
            spec = Input(
                path,
                choice.type,
                required=False,
                tooltip=choice.tooltip,
                label=choice.label,
                accepts_edits=choice.accepts_edits,
            )
            self.flat.inputs.append(spec)
            self.flat.sites.append(InputSite(spec, tuple(self.frames)))
            if path in self.stored_ids:
                self.frames.append(_Frame(f"{path}.", choice.rows))
                self.rows(choice.rows, f"{path}.", member=member, required=required)
                self.frames.pop()
            return
        key = self.variant_key(choice, path)
        if key is None:
            if choice.required:
                raise FlattenError(f"required type choice '{path}' has no stored variant")
            return
        variant = choice.variant(key)
        if variant is None:
            raise FlattenError(f"type choice '{path}' has unknown variant {key!r}")
        if choice.type_variable:
            variable = (
                scope_member_type(TypeExpr.variable(choice.type_variable), member)
                if member
                else TypeExpr.variable(choice.type_variable)
            )
            previous = self.flat.type_bindings.get(variable.template_id)
            if previous is not None and previous != variant.type:
                raise FlattenError(
                    f"type choice '{path}' conflicts with variable '{variable.template_id}'"
                )
            self.flat.type_bindings[variable.template_id] = variant.type
        self.flat.choices.append((path, key))
        spec = Input(
            path,
            variant.type,
            required=True,
            tooltip=choice.tooltip,
            label=choice.label,
            accepts_edits=choice.accepts_edits or variant.accepts_edits,
        )
        self.flat.inputs.append(spec)
        self.flat.sites.append(InputSite(spec, tuple(self.frames)))
        rows = (*choice.rows, *variant.rows)
        self.frames.append(_Frame(f"{path}.", rows))
        self.rows(rows, f"{path}.", member=member, required=required)
        self.frames.pop()
