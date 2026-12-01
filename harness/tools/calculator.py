"""使用受限的 Python AST 节点集合求值数值算术表达式。"""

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
    """递归求值 AST 节点，遇到不支持的语法时抛出 ToolException。"""
    # 用 type() 精确匹配而非 isinstance，避免把 bool 等 int 子类当作数字。
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        value = _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        # 限制指数规模，防止 ** 运算瞬间产生天文数字般的中间结果。
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolException("Exponent magnitude must be at most 1000.")
        value = _BINARY_OPERATORS[type(node.op)](left, right)
    else:
        raise ToolException(
            "Use numeric literals, parentheses and arithmetic operators."
        )

    # 限制整数的二进制位数，防止结果膨胀到难以传输和序列化。
    if isinstance(value, int) and value.bit_length() <= 4096:
        return value
    # 浮点结果必须有限，拒绝 inf 和 nan。
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ToolException(
        "Arithmetic values must be finite real numbers within the supported range."
    )


@tool
def calculate(
    expression: Annotated[str, Field(min_length=1, max_length=512)],
) -> int | float:
    """计算数值表达式，支持括号以及 +、-、*、/、//、%、** 运算符。"""
    try:
        return _evaluate(ast.parse(expression.strip(), mode="eval").body)
    except SyntaxError as error:
        raise ToolException("Invalid arithmetic expression.") from error
    except ArithmeticError as error:
        raise ToolException(f"Arithmetic error: {error}") from error


# 把 ToolException 的消息作为工具结果返回给模型，而不是向调用方抛出异常。
calculate.handle_tool_error = True
