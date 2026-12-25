"""Safe arithmetic calculator based on Python's abstract syntax tree."""

import ast
import math
import operator

from langchain_core.tools import tool

MAX_LENGTH = 200
MAX_EXPONENT = 1000
MAX_MAGNITUDE = 1e100

BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.AST) -> int | float:
    """Recursively evaluate a whitelisted syntax tree node."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        result = node.value
    elif isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        result = UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError("Exponent is too large.")
        result = BINARY_OPERATORS[type(node.op)](left, right)
    else:
        raise ValueError(
            "Only numbers, + - * / ** and parentheses are allowed."
        )
    if isinstance(result, complex):
        raise ValueError("The result is not a real number.")
    if not abs(result) <= MAX_MAGNITUDE:  # also rejects inf and nan
        raise ValueError("The number is too large.")
    return result


def safe_calculate(expression: str) -> int | float:
    """Validate and evaluate an arithmetic expression.

    Raises:
        ValueError: If the expression is invalid or unsafe.
        ZeroDivisionError: If it divides by zero.
    """
    expression = expression.strip().replace("^", "**")
    if not expression or len(expression) > MAX_LENGTH:
        raise ValueError(f"Expression must be 1-{MAX_LENGTH} characters.")
    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate(tree.body)
    except (SyntaxError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid or oversized expression.") from exc
    if isinstance(result, float) and math.isfinite(result):
        result = int(result) if result.is_integer() else result
    return result


@tool
def calculator(expression: str) -> str:
    """Evaluate arithmetic, for example "(250 * 4) + 150".

    Supports + - * / ** ^ and parentheses. Write numbers without commas
    or units, and percentages as a fraction (15% of 80 is 0.15 * 80).
    """
    try:
        return f"{expression} = {safe_calculate(expression)}"
    except ZeroDivisionError:
        return "Error: division by zero is not allowed."
    except ValueError as exc:
        return f"Error: {exc}"
