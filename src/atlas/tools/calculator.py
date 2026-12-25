import ast
import operator
from collections.abc import Callable

from langchain_core.tools import tool

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
MAX_EXPONENT = 100


def _evaluate(node: ast.expr) -> float:
    """Walk the parsed expression tree, allowing only numbers and arithmetic."""
    value = node.value if isinstance(node, ast.Constant) else None
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"Exponent too large (max {MAX_EXPONENT})")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError(f"Not allowed in a calculation: {ast.unparse(node)}")


@tool(parse_docstring=True)
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly.

    Use this for any maths instead of working it out yourself. Supports
    + - * / // ** and brackets. No variables, units or functions.
    % means remainder (modulo), not percent: write percentages as decimals,
    e.g. 18% of 2450 is "2450 * 0.18".

    Args:
        expression: The expression to evaluate, e.g. "(1500 * 0.18) / 12".
    """
    tree = ast.parse(expression, mode="eval")
    result = _evaluate(tree.body)
    return str(int(result)) if result.is_integer() else str(result)
