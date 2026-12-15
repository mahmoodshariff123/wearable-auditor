"""
calculator.py - the tool Claude gets in detector (c): exact arithmetic.

Language models are good readers but unreliable at adding long columns in
their heads. This tool lets Claude check averages, sums and strides exactly.
(The same calculator as in my Report Auditor project.)

Safety: Claude's text is NEVER run as Python. Each expression is parsed into
a syntax tree and only numbers, + - * / **, brackets and a few named
functions (round, abs, sum, min, max) are allowed. Anything else (names,
attributes, imports, strings) is refused.
"""

import ast
import math
import operator
import re

MAX_LENGTH = 400
MAX_EXPRESSIONS = 40
FUNCTIONS = {"round": round, "abs": abs, "sum": sum, "min": min, "max": max}
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.Pow: operator.pow}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class CalcError(Exception):
    pass


def _eval(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 10 or abs(left) > 1e9):
            raise CalcError("power too large")
        if isinstance(node.op, ast.Div) and right == 0:
            raise CalcError("division by zero")
        return BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e) for e in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS \
            and not node.keywords:
        return FUNCTIONS[node.func.id](*[_eval(a) for a in node.args])
    raise CalcError(f"not allowed: {type(node).__name__}")


def evaluate(expression):
    """'1,234.5 - 700.1' -> 534.4. Raises CalcError for anything that isn't arithmetic."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalcError("empty expression")
    if len(expression) > MAX_LENGTH:
        raise CalcError("expression too long")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expression)     # 1,234.5 -> 1234.5
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        raise CalcError("not a valid arithmetic expression") from None
    result = _eval(tree.body)
    if isinstance(result, list) or not math.isfinite(result):
        raise CalcError("result is not a single number")
    return round(result, 6)


def run(expressions):
    """Evaluate a list of expressions. Returns (text for Claude, is_error)."""
    if not isinstance(expressions, list) or not expressions:
        return "Error: send a non-empty list of expressions.", True
    batch = expressions[:MAX_EXPRESSIONS]
    lines, failures = [], 0
    for i, expression in enumerate(batch, start=1):
        try:
            lines.append(f"{i}. {expression} = {format_number(evaluate(expression))}")
        except (CalcError, TypeError, ValueError, OverflowError) as error:
            failures += 1
            lines.append(f"{i}. {expression} -> error: {error}")
    if len(expressions) > MAX_EXPRESSIONS:
        lines.append(f"(only the first {MAX_EXPRESSIONS} expressions were evaluated)")
    return "\n".join(lines), failures == len(batch)


def format_number(x):
    x = round(x, 6)
    return str(int(x)) if float(x).is_integer() else repr(x)
