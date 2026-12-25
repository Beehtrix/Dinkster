"""Scalar admission and compiler-only boundaries for driven numeric taps."""

from typing import cast

from dinkster_schema import Input, NodeSchema, NumberWidget, Output, TypeExpr
from dinkster_values import CORE_BOOLEAN, CORE_FLOAT, CORE_INT, DICT_TYPE

# Graph JSON cannot carry unsafe integers inside a typed literal. Keep this
# limit on conversions only: an INT travelling as INT retains its full range.
MAX_SAFE_INTEGER = 2**53 - 1
NUMERIC_TYPES = (CORE_INT, CORE_FLOAT)
NUMERIC_OPERATIONS = {
    name: NodeSchema(
        name,
        body=(
            Input("value", TypeExpr.concrete(target)),
            Input("limits", TypeExpr.concrete(DICT_TYPE), required=False),
            Output("result", TypeExpr.concrete(target)),
        ),
    )
    for name, target in (("$toInt", CORE_INT), ("$toFloat", CORE_FLOAT))
}


def numeric_conversion(source: str, expected: TypeExpr) -> bool:
    return (
        expected.kind == "concrete"
        and expected.types[0] in NUMERIC_TYPES
        and source in NUMERIC_TYPES
        and source != expected.types[0]
    )


def bool_numeric_mismatch(source: str, expected: TypeExpr) -> bool:
    return expected.kind == "concrete" and (
        (source == CORE_BOOLEAN and expected.types[0] in NUMERIC_TYPES)
        or (source in NUMERIC_TYPES and expected.types[0] == CORE_BOOLEAN)
    )


def convert_number(value: object, spec: Input, limits: object = None) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a numeric scalar")
    if not -MAX_SAFE_INTEGER <= value <= MAX_SAFE_INTEGER:
        raise ValueError("numeric conversion exceeds the safe integer range")
    result = int(value) if spec.type.types[0] == CORE_INT else float(value)
    widget = spec.widget
    if isinstance(widget, NumberWidget):
        low, high = widget.min, widget.max
        if result in widget.special:
            return result
    elif isinstance(limits, dict):
        bounds = cast(dict[str, object], limits)
        low, high = bounds.get("min"), bounds.get("max")
        special = bounds.get("special")
        if isinstance(special, list) and result in special:
            return result
    else:
        return result
    if (isinstance(low, (int, float)) and result < low) or (
        isinstance(high, (int, float)) and result > high
    ):
        raise ValueError("numeric conversion exceeds the input limits")
    return result
