"""Freeze the arithmetic that actually converted a development position to a root."""

import ast
import math
import operator
from collections.abc import Callable, Sequence
from functools import lru_cache
from types import FrameType
from typing import Any, TypeGuard

from .selectors import select

# The frozen representation contains only numeric literals, x/y, and these operations.
BINARY = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}
AST_BINARY: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
}
ROUNDING: dict[str, Callable[[float], int]] = {
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "int": int,
}


def _finite_number(value: object) -> TypeGuard[int | float]:
    # Only plain Python numbers have the arithmetic semantics this readout freezes.
    # pylint: disable-next=unidiomatic-typecheck
    return type(value) is int or (type(value) is float and math.isfinite(value))


@lru_cache(maxsize=256)
def _expression(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


def bind_input_cell(source: str, frame: FrameType, point: tuple) -> tuple | None:
    """Replace the observed position and finite scalar operands in a cell expression."""

    def lookup(name: str) -> Any:
        return frame.f_locals.get(
            name, frame.f_globals.get(name, frame.f_builtins.get(name))
        )

    def bind(node: ast.expr) -> Any:
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            index = node.slice.value
            if (
                isinstance(index, int)
                and not isinstance(index, bool)
                and index in (0, 1)
            ):
                vector = select(frame.f_locals, ast.unparse(node.value))
                if (
                    type(vector) in (tuple, list)
                    and len(vector) == 2
                    and all(_finite_number(v) for v in vector)
                    and tuple(vector) == point
                ):
                    return ("x", "y")[index]
        if isinstance(node, (ast.Name, ast.Constant)):
            value = lookup(node.id) if isinstance(node, ast.Name) else node.value
            if _finite_number(value):
                return value
        if isinstance(node, ast.BinOp) and type(node.op) in AST_BINARY:
            return AST_BINARY[type(node.op)], bind(node.left), bind(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = bind(node.operand)
            return ("neg", operand) if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
            func = node.func
            if isinstance(func, ast.Name):
                target = lookup(func.id)
            elif (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and lookup(func.value.id) is math
            ):
                target = getattr(math, func.attr, None)
            else:
                raise ValueError
            for name, known in ROUNDING.items():
                if target is known:
                    return name, bind(node.args[0])
        raise ValueError

    expr = _expression(source)
    if not isinstance(expr, ast.Tuple) or len(expr.elts) != 2:
        return None
    try:
        return tuple(bind(node) for node in expr.elts)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError):
        return None


def frozen_axis(raw) -> tuple | str | float | int:
    """Validate a saved expression and make it hashable after a JSON round trip."""
    if _finite_number(raw):
        return raw
    if isinstance(raw, str) and raw in ("x", "y"):
        return raw
    if isinstance(raw, (tuple, list)) and raw and isinstance(raw[0], str):
        op, *args = raw
        if (op in BINARY and len(args) == 2) or (
            (op == "neg" or op in ROUNDING) and len(args) == 1
        ):
            return (op, *(frozen_axis(arg) for arg in args))
    raise ValueError("Invalid frozen grid input operation")


@lru_cache(maxsize=256)
def axis_function(expr) -> Callable[[Sequence], float]:
    """Evaluate the frozen operations in their observed Python order."""
    if expr == "x":
        return operator.itemgetter(0)
    if expr == "y":
        return operator.itemgetter(1)
    if not isinstance(expr, tuple):
        return lambda _point: expr
    op, *args = expr
    first = axis_function(args[0])
    if op in BINARY:
        second = axis_function(args[1])
        return lambda point: BINARY[op](first(point), second(point))
    operation = operator.neg if op == "neg" else ROUNDING[op]
    return lambda point: operation(first(point))
