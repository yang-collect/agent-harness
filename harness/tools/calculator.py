"""Evaluate numeric arithmetic with a restricted set of Python AST nodes."""

import ast
import math
import operator
from typing import Annotated

from langchain.tools import ToolException, tool
from pydantic import Field

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        value = _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolException("Exponent magnitude must be at most 1000.")
        value = _BINARY_OPERATORS[type(node.op)](left, right)
    else:
        raise ToolException(
            "Use numeric literals, parentheses and arithmetic operators."
        )

    if isinstance(value, int) and value.bit_length() <= 4096:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ToolException(
        "Arithmetic values must be finite real numbers within the supported range."
    )


@tool
def calculate(
    expression: Annotated[str, Field(min_length=1, max_length=512)],
) -> int | float:
    """Evaluate a numeric expression using parentheses and +, -, *, /, //, %, or **."""
    try:
        return _evaluate(ast.parse(expression.strip(), mode="eval").body)
    except SyntaxError as error:
        raise ToolException("Invalid arithmetic expression.") from error
    except ArithmeticError as error:
        raise ToolException(f"Arithmetic error: {error}") from error


calculate.handle_tool_error = True
