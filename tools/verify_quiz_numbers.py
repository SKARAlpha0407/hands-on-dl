"""Recompute every number in the quizzes.

    python tools/verify_quiz_numbers.py                        all quizzes
    python tools/verify_quiz_numbers.py 04-gradient-descent    one lesson

Each question in src/content/quizzes/*.json can have a "verify" expression. For a
numeric question it must give the answer, within the question's tolerance. For any other
question it must be true.

Expressions may use numbers, lists, comparisons, comprehensions, `math`, `np`, and a few
built-in functions. They are walked node by node and never reach eval(), so a quiz file
cannot open files, import modules or touch Python's internals.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import math
import numbers
import operator
import signal
import sys
import threading
import types
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SECONDS = 5  # for one expression
MAX_BITS = 10_000  # so that 9**9**9 is refused instead of never finishing


class NotAllowed(Exception):
    """The expression uses something that a check does not need."""


BUILTINS: dict[str, Callable] = {
    function.__name__: function
    for function in (
        *(abs, all, any, bool, enumerate, float, int, len, list, max, min),
        *(range, reversed, round, set, sorted, sum, tuple, zip),
    )
}

# Functions that read, write or run something. Private names are refused separately.
NUMPY_REFUSED = {
    *("load", "save", "savez", "savez_compressed", "loadtxt", "savetxt"),
    *("genfromtxt", "fromfile", "fromregex", "memmap", "DataSource", "open_memmap"),
    *("info", "show_config", "show_runtime", "get_include", "test"),
    *("frompyfunc", "vectorize", "fromfunction", "apply_along_axis"),
    *("apply_over_axes", "piecewise", "setbufsize", "seterrcall", "from_dlpack"),
}
NUMPY_MODULES = {"linalg", "random", "fft"}
ARRAY_REFUSED = {
    *("tofile", "dump", "dumps", "data", "ctypes", "base", "setflags", "setfield"),
    *("getfield", "newbyteorder", "byteswap", "bit_generator"),
}
# What an attribute may be read from. Strings are left out: "{0.x}".format(y) escapes.
VALUES = (
    *(np.ndarray, np.generic, np.dtype, np.random.Generator),
    *(numbers.Number, tuple, list),
)
RESULTS = ("linalg", "_linalg")  # named results, such as np.linalg.svd(a).S

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.MatMult: operator.matmul,
}
UNARY = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}
COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def power(base, exponent):
    whole = isinstance(base, int) and isinstance(exponent, int)
    if whole and abs(base).bit_length() * abs(exponent) > MAX_BITS:
        raise NotAllowed("the power is too large to compute")
    return base**exponent


class Evaluator:
    """Computes the value of a parsed expression, one allowed node at a time."""

    def __init__(self) -> None:
        self.names: dict[str, object] = {**BUILTINS, "np": np, "math": math}
        self.names["numpy"] = np
        self.names["pow"] = power

    def value(self, node: ast.AST):
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise NotAllowed(f"{type(node).__name__} is not allowed in a check")
        return method(node)

    def visit_Expression(self, node: ast.Expression):
        return self.value(node.body)

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, bytes) or node.value is Ellipsis:
            raise NotAllowed(f"{node.value!r} is not allowed in a check")
        return node.value

    def visit_Name(self, node: ast.Name):
        if node.id not in self.names:
            raise NotAllowed(f'"{node.id}" is not a known name')
        return self.names[node.id]

    def visit_BinOp(self, node: ast.BinOp):
        left, right = self.value(node.left), self.value(node.right)
        if isinstance(node.op, ast.Pow):
            return power(left, right)
        if type(node.op) not in BINARY:
            raise NotAllowed(f"{type(node.op).__name__} is not allowed in a check")
        if isinstance(left, str) or isinstance(right, str):
            raise NotAllowed("arithmetic with text is not allowed in a check")
        return BINARY[type(node.op)](left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp):
        return UNARY[type(node.op)](self.value(node.operand))

    def visit_BoolOp(self, node: ast.BoolOp):
        stop = isinstance(node.op, ast.Or)
        for part in node.values:
            result = self.value(part)
            if bool(result) is stop:
                break
        return result

    def visit_Compare(self, node: ast.Compare):
        left, result = self.value(node.left), True
        for kind, part in zip(node.ops, node.comparators, strict=True):
            if type(kind) not in COMPARE:
                raise NotAllowed("use == instead of is")
            right = self.value(part)
            result = COMPARE[type(kind)](left, right)
            if len(node.ops) > 1 and not result:
                break
            left = right
        return result

    def visit_IfExp(self, node: ast.IfExp):
        return self.value(node.body if self.value(node.test) else node.orelse)

    def visit_List(self, node: ast.List):
        return self._items(node.elts)

    def visit_Tuple(self, node: ast.Tuple):
        return tuple(self._items(node.elts))

    def visit_Set(self, node: ast.Set):
        return set(self._items(node.elts))

    def _items(self, nodes: Sequence[ast.expr]) -> list:
        items = []
        for node in nodes:
            if isinstance(node, ast.Starred):
                items += self.value(node.value)
            else:
                items.append(self.value(node))
        return items

    def visit_Subscript(self, node: ast.Subscript):
        return self.value(node.value)[self.value(node.slice)]

    def visit_Slice(self, node: ast.Slice):
        parts = (node.lower, node.upper, node.step)
        return slice(*(None if part is None else self.value(part) for part in parts))

    def visit_ListComp(self, node: ast.ListComp):
        return list(self._loop(node.elt, node.generators))

    def visit_GeneratorExp(self, node: ast.GeneratorExp):
        return list(self._loop(node.elt, node.generators))

    def _loop(self, item: ast.expr, loops: Sequence[ast.comprehension]) -> Iterator:
        if not loops:
            yield self.value(item)
            return
        loop, *rest = loops
        before = dict(self.names)
        for element in self.value(loop.iter):
            self._bind(loop.target, element)
            if all(self.value(test) for test in loop.ifs):
                yield from self._loop(item, rest)
        self.names = before

    def _bind(self, target: ast.expr, value) -> None:
        if isinstance(target, ast.Name):
            self.names[target.id] = value
        elif isinstance(target, ast.Tuple):
            for part, element in zip(target.elts, value, strict=True):
                self._bind(part, element)
        else:
            raise NotAllowed("a loop may only fill plain names")

    def visit_Attribute(self, node: ast.Attribute):
        owner, name = self.value(node.value), node.attr
        if name.startswith("_"):
            raise NotAllowed(f"{name} is private")
        if isinstance(owner, types.ModuleType):
            if owner is np and name in NUMPY_REFUSED:
                raise NotAllowed(f"np.{name} is not allowed in a check")
            found = getattr(owner, name)
            is_module = isinstance(found, types.ModuleType)
            if is_module and not (owner is np and name in NUMPY_MODULES):
                raise NotAllowed(f"{name} is not allowed in a check")
            return found
        named = type(owner).__module__.rpartition(".")[2] in RESULTS
        if not (isinstance(owner, VALUES) or named) or name in ARRAY_REFUSED:
            raise NotAllowed(f".{name} is not allowed in a check")
        return getattr(owner, name)

    def visit_Call(self, node: ast.Call):
        function = self.value(node.func)
        arguments = self._items(node.args)
        options = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                raise NotAllowed("** in a call is not allowed in a check")
            options[keyword.arg] = self.value(keyword.value)
        return function(*arguments, **options)


@contextlib.contextmanager
def time_limit(seconds: int) -> Iterator[None]:
    """Stop an expression that does not finish. Needs a Unix main thread."""
    main_thread = threading.current_thread() is threading.main_thread()
    if not hasattr(signal, "SIGALRM") or not main_thread:
        yield
        return

    def stop(*_args):
        raise TimeoutError(f"it did not finish within {seconds} s")

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def evaluate(expression: str):
    """The value of a "verify" expression. Raises when it is broken or not allowed."""
    tree = ast.parse(expression.strip(), mode="eval")
    with time_limit(SECONDS), warnings.catch_warnings():
        # A division by zero must not turn into a quiet inf or nan.
        warnings.simplefilter("error")
        return Evaluator().value(tree)


def as_number(value) -> float:
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"it gives {value!r}, which is not one number")
    if not math.isfinite(value):
        raise ValueError(f"it gives {value}")
    return value


def as_truth(value) -> bool:
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"it gives {value!r}, and it must be True or False")
    return bool(value)


def is_literal(expression: str) -> bool:
    """True for "0.25" or "True", which repeat an answer and prove nothing."""
    node = ast.parse(expression.strip(), mode="eval").body
    while isinstance(node, ast.UnaryOp):
        node = node.operand
    return isinstance(node, ast.Constant)


def check_question(question: dict) -> tuple[str | None, str | None]:
    """(what is wrong, what is suspicious) with one question."""
    numeric = question.get("type") == "numeric"
    expression = question.get("verify")
    if expression is None:
        return ('it is numeric, but has no "verify"' if numeric else None), None
    if not isinstance(expression, str) or not expression.strip():
        return '"verify" must be an expression in quotes', None
    try:
        value = evaluate(expression)
        if not numeric:
            true = as_truth(value)
            problem = None if true else f"verify is false: {expression}"
        else:
            got, answer = as_number(value), question["answer"]
            tolerance = question["tolerance"]
            # The last term forgives rounding in the subtraction itself.
            slack = tolerance + 1e-9 * max(abs(got), abs(answer))
            problem = None
            if abs(got - answer) > slack:
                problem = (
                    f"the answer is {answer} (within {tolerance}), "
                    f"but verify gives {got:.10g}: {expression}"
                )
    except KeyError as error:
        return f"it has no {error}", None
    except Exception as error:  # whatever an expression can raise is worth showing
        reason = str(error) or type(error).__name__
        return f"verify does not work: {reason}: {expression}", None

    note = None
    if is_literal(expression):
        note = f"verify only repeats the answer: {expression}"
    elif numeric and answer and tolerance >= abs(answer):
        note = f"a tolerance of {tolerance} also accepts 0 for the answer {answer}"
    return problem, note


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_quiz_numbers.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = parser.add_argument
    add("lessons", nargs="*", help="lesson ids, numbers or paths (default: all)")
    add("--strict", action="store_true", help="notes also make the command fail")
    args = parser.parse_args(argv)

    folder = root / "src" / "content" / "quizzes"
    paths = sorted(folder.glob("*.json"))
    if args.lessons:
        wanted = {Path(text).name.removesuffix(".json") for text in args.lessons}
        known = {path.stem for path in paths} | {path.stem[:2] for path in paths}
        if missing := sorted(wanted - known):
            parser.error(f"no quiz in {folder} matches {', '.join(missing)}")
        paths = [path for path in paths if {path.stem, path.stem[:2]} & wanted]
    if not paths:
        print("There are no quizzes in src/content/quizzes.", file=sys.stderr)
        return 1

    problems = notes = checked = 0
    for path in paths:
        try:
            quiz = json.loads(path.read_text(encoding="utf-8"))
            questions = [*quiz["checks"], *quiz["questions"]]
        except (ValueError, KeyError, TypeError) as error:
            print(f"wrong   {path.name}: it is not a quiz: {error!r}")
            problems += 1
            continue
        for question in questions:
            problem, note = check_question(question)
            checked += "verify" in question
            label = f"{path.stem} {question.get('id')}"
            if problem:
                print(f"wrong   {label}: {problem}")
                problems += 1
            if note:
                print(f"note    {label}: {note}")
                notes += 1
    print(
        f"{checked} expressions in {len(paths)} quizzes: "
        f"{problems} wrong, {notes} notes."
    )
    return 1 if problems or (args.strict and notes) else 0


if __name__ == "__main__":
    sys.exit(main())
