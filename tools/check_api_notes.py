"""Run the code in docs/API-NOTES.md, and compare what it prints with what it says.

    python tools/check_api_notes.py pytorch
    python tools/check_api_notes.py tensorflow --section 14
    python tools/check_api_notes.py both      blocks that use the two together

Checked are, with every warning switched on: the blocks of a section, run one after the
other; the comment behind each print(); the messages of the error blocks; the tables of
old code; and the table of silent differences. Blocks that need an Apple GPU are left
out on other computers. --tolerance 0.01 forgives the last digits of decimal numbers,
which differ from one processor to the next. Exit code 1 means that a line is wrong, or
that there was nothing to check.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import importlib.util
import inspect
import io
import logging
import math
import os
import re
import sys
import tempfile
import tokenize
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHORT = {"pytorch": "pt", "tensorflow": "tf", "both": "both"}
TITLES = {"pytorch": "PyTorch", "tensorflow": "TensorFlow"}

# How to look up each row of the "Defaults" table in section 22, by the name in its
# first column. d(function, name) is the default value of a parameter.
DEFAULTS = {
    "Integer literal dtype": (
        "str(torch.tensor([1]).dtype).split('.')[-1]",
        "tf.constant([1]).dtype.name",
    ),
    "Image layout": (
        "'NCHW' if nn.Conv2d(3, 1, 1)(torch.ones(2, 3, 5, 5)).shape == (2, 1, 5, 5) "
        "else '?'",
        "{'channels_last': 'NHWC'}[keras.config.image_data_format()]",
    ),
    "Dense / linear weights": (
        "'U(-1/sqrt(fan_in), 1/sqrt(fan_in))' if abs(nn.Linear(4000, 500).weight.abs()"
        ".max().item() - 4000**-0.5) < 1e-5 else '?'",
        "d(layers.Dense, 'kernel_initializer')",
    ),
    "Dense / linear bias": (
        "'uniform' if nn.Linear(4, 4).bias.abs().min() > 0 else '?'",
        "d(layers.Dense, 'bias_initializer')",
    ),
    "Embedding weights": (
        "'N(0, 1)' if abs(nn.Embedding(5000, 64).weight.std().item() - 1) < 0.02 "
        "else '?'",
        "(lambda e: (e.build(None), 'U(-0.05, 0.05)' if 0.0499 < abs(e.embeddings"
        ".numpy()).max() <= 0.05 else '?')[1])(layers.Embedding(5000, 64))",
    ),
    "LSTM forget-gate bias": (
        "(lambda b: 'uniform' if b.abs().max() < 0.13 and b.abs().min() > 0 else '?')"
        "(nn.LSTM(64, 64).bias_ih_l0[64:128])",
        "'1' if d(layers.LSTM, 'unit_forget_bias') else '?'",
    ),
    "LSTM recurrent weights": (
        "'uniform' if 0.12 < nn.LSTM(64, 64).weight_hh_l0.abs().max() <= 0.125 "
        "else '?'",
        "d(layers.LSTM, 'recurrent_initializer')",
    ),
    "BatchNorm momentum": (
        "d(nn.BatchNorm2d, 'momentum')",
        "d(layers.BatchNormalization, 'momentum')",
    ),
    "BatchNorm epsilon": (
        "d(nn.BatchNorm2d, 'eps')",
        "d(layers.BatchNormalization, 'epsilon')",
    ),
    "LayerNorm epsilon": (
        "d(nn.LayerNorm, 'eps')",
        "d(layers.LayerNormalization, 'epsilon')",
    ),
    "SGD learning rate": (
        "d(torch.optim.SGD, 'lr')",
        "d(keras.optimizers.SGD, 'learning_rate')",
    ),
    "Adam epsilon": (
        "d(torch.optim.Adam, 'eps')",
        "d(keras.optimizers.Adam, 'epsilon')",
    ),
    "AdamW weight decay": (
        "d(torch.optim.AdamW, 'weight_decay')",
        "d(keras.optimizers.AdamW, 'weight_decay')",
    ),
    "RMSprop learning rate": (
        "d(torch.optim.RMSprop, 'lr')",
        "d(keras.optimizers.RMSprop, 'learning_rate')",
    ),
    "RMSprop smoothing": (
        "d(torch.optim.RMSprop, 'alpha')",
        "d(keras.optimizers.RMSprop, 'rho')",
    ),
    "Adagrad starting accumulator": (
        "d(torch.optim.Adagrad, 'initial_accumulator_value')",
        "d(keras.optimizers.Adagrad, 'initial_accumulator_value')",
    ),
    "LeakyReLU slope (layer)": (
        "d(nn.LeakyReLU, 'negative_slope')",
        "d(layers.LeakyReLU, 'negative_slope')",
    ),
    "leaky_relu slope (function)": (
        "d(F.leaky_relu, 'negative_slope')",
        "d(keras.activations.leaky_relu, 'negative_slope')",
    ),
    "GELU (activation)": (
        "'exact' if d(nn.GELU, 'approximate') == 'none' else '?'",
        "'exact' if d(keras.activations.gelu, 'approximate') is False "
        "and keras.activations.get('gelu') is keras.activations.gelu else '?'",
    ),
    # At 1, the exact value is 0.841345 and the approximation gives 0.841192.
    "gelu (function)": (
        "{0.84134: 'exact', 0.84119: 'approximate'}"
        "[round(F.gelu(torch.tensor(1.0)).item(), 5)]",
        "{0.84134: 'exact', 0.84119: 'approximate'}"
        "[round(float(keras.ops.gelu(np.float32(1))), 5)]",
    ),
    "Conv padding": (
        "d(nn.Conv2d, 'padding')",
        "d(layers.Conv2D, 'padding')",
    ),
    "Batch size": (
        "d(torch.utils.data.DataLoader, 'batch_size')",
        "(lambda m: (m.compile('sgd', 'mse'), m.fit(np.zeros((96, 2)), "
        "np.zeros((96, 1)), verbose=0), 96 // int(m.optimizer.iterations.numpy()))[2])"
        "(keras.Sequential([keras.Input((2,)), layers.Dense(1)]))",
    ),
    "Shuffling": (
        "'off' if [b.item() for b, in torch.utils.data.DataLoader(torch.utils.data"
        ".TensorDataset(torch.arange(50)))] == list(range(50)) else '?'",
        "'on' if d(keras.Model.fit, 'shuffle') is True else '?'",
    ),
    "Standard deviation of [1, 2, 3, 4]": (
        "round(torch.tensor([1.0, 2, 3, 4]).std().item(), 4)",
        "round(float(tf.math.reduce_std([1.0, 2, 3, 4])), 4)",
    ),
    "RNN output": (
        "'all steps' if nn.LSTM(3, 5)(torch.ones(7, 2, 3))[0].shape == (7, 2, 5) "
        "else '?'",
        "'last step' if layers.LSTM(5)(np.ones((2, 7, 3))).shape == (2, 5) else '?'",
    ),
    "RNN input order": (
        "'(time, batch, features)' if d(nn.RNNBase, 'batch_first') is False else '?'",
        "'(batch, time, features)' if layers.LSTM(5, return_sequences=True)("
        "np.ones((2, 7, 3))).shape == (2, 7, 5) else '?'",
    ),
    "Attention weights returned": (
        "tuple(nn.MultiheadAttention(8, 2, batch_first=True)("
        "*[torch.ones(1, 4, 8)] * 3)[1].shape)",
        "tuple(layers.MultiHeadAttention(2, 4)(np.ones((1, 4, 8)), "
        "np.ones((1, 4, 8)), return_attention_scores=True)[1].shape)",
    ),
    "Image resize antialias": (
        "d(__import__('torchvision.transforms.v2', fromlist=['Resize']).Resize, "
        "'antialias')",
        "d(keras.ops.image.resize, 'antialias')",
    ),
}


def d(function, name):
    """The default value of a parameter, of a function or of a class."""
    target = function.__init__ if inspect.isclass(function) else function
    return inspect.signature(target).parameters[name].default


# --- Reading the notes ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Block:
    section: str
    kind: str  # "pt", "tf-error", ... or "" for plain text
    code: str
    line: int  # of the first line inside the fence


@dataclasses.dataclass(frozen=True)
class Row:
    section: str
    heading: str  # the "###" above the table
    cells: list[str]
    line: int


def read_notes(text: str) -> tuple[list[Block], list[Row]]:
    blocks: list[Block] = []
    rows: list[Row] = []
    section = heading = ""
    lines = text.split("\n")
    number = 0
    while number < len(lines):
        line = lines[number]
        number += 1
        if line.startswith("## "):
            section, heading = line[3:], ""
        elif line.startswith("### "):
            heading = line[4:]
        elif line.startswith("|"):
            cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
            if not set("".join(cells)) <= set("-: "):
                rows.append(Row(section, heading, cells, number))
        elif fence := re.match(r"```(\S*)[ \t]*(.*)$", line):
            end = lines.index("```", number)
            code = "\n".join(lines[number:end])
            kind = fence[2] if fence[1] == "python" else ""
            blocks.append(Block(section, kind, code, number + 1))
            number = end + 1
    return blocks, rows


# --- Comparing -----------------------------------------------------------------------

DECIMAL = r"-?\d+(?:\.\d*(?:e[+-]?\d+)?|e[+-]?\d+)"


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\x1b\[[0-9;]*m", "", text)).strip()


def matches(expected: str, got: str, tolerance: float) -> bool:
    """True when they say the same. "..." in the notes stands for anything."""
    pattern, numbers = "", []
    for part in re.split(r"(\[\.\.\.\]|\.\.\.)", squeeze(expected)):
        if part in ("[...]", "..."):
            pattern += ".*?"
        elif not tolerance:
            pattern += re.escape(part)
        else:
            for piece in re.split(f"({DECIMAL})", part):
                if re.fullmatch(DECIMAL, piece):
                    numbers.append(float(piece))
                    pattern += f"({DECIMAL})"
                else:
                    pattern += re.escape(piece)
    found = re.fullmatch(pattern, squeeze(got), flags=re.DOTALL)
    return found is not None and all(
        math.isclose(float(is_now), was, rel_tol=tolerance, abs_tol=tolerance / 10)
        for is_now, was in zip(found.groups(), numbers)
    )


def expected_outputs(source: str) -> dict[int, tuple[int, str]]:
    """The output the notes promise for each print(), by its first line of code.

    It is the comment behind the call, or the comment "# -> ..." below it, which goes on
    in the lines that start with "#  ".
    """
    comments = {
        token.start[0]: token.string[1:].strip()
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    }
    lines = source.splitlines()
    promised = {}
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print"):
            continue
        after = node.end_lineno + 1
        if comments.get(after, "").startswith("->"):
            text = comments[after][2:]
            while lines[after : after + 1] and lines[after].strip().startswith("#  "):
                after += 1
                text += " " + comments[after]
        else:
            text = comments.get(node.end_lineno, "")
        promised[node.lineno] = (node.end_lineno, text.split(" -- ")[0].strip())
    return promised


class LogRecorder(logging.Handler):
    """TensorFlow and Keras warn through logging, not through warnings."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class Checker:
    def __init__(self, framework: str, text: str, section: str, tolerance: float):
        self.framework, self.short = framework, SHORT[framework]
        self.tolerance = tolerance
        self.blocks, self.rows = read_notes(text)
        self.wanted = lambda title: not section or title.startswith(f"{section}.")
        preludes = {b.kind: b.code for b in self.blocks if b.kind.endswith("-prelude")}
        kinds = ["tf", "pt"] if framework == "both" else [self.short]
        self.prelude = "\n".join(preludes[f"{kind}-prelude"] for kind in kinds)
        self.folder = Path(tempfile.mkdtemp(prefix="hodl-notes-"))
        self.counts = dict.fromkeys(
            ["blocks", "outputs", "errors", "old", "defaults"], 0
        )
        self.wrong = self.left_out = 0
        self.log = LogRecorder()
        self.keras = self.torch = None
        if framework != "pytorch":
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            import keras

            self.keras = keras
            for name in ("tensorflow", "absl"):
                logging.getLogger(name).addHandler(self.log)
                logging.getLogger(name).propagate = False
        if framework != "tensorflow":
            import torch

            self.torch = torch
        self.names: dict = {}
        exec(self.prelude, self.names)

    def fail(self, line: int, message: str) -> None:
        self.wrong += 1
        print(f"docs/API-NOTES.md:{line}: {message}")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            text = message.replace("%", "%25").replace("\n", "%0A")
            print(f"::error file=docs/API-NOTES.md,line={line}::{text}")

    def needs_apple(self, code: str, answer: str = "") -> bool:
        """Code that moves things to "mps", or that promises to print it.

        It is left out, and counted, where there is no Apple GPU. Code that falls back
        to the processor by itself can run anywhere.
        """
        fixed = re.search(r'\("mps"\)|#.*\bmps\b', code) or "mps" in answer
        if not fixed or not self.torch:
            return False
        missing = not self.torch.backends.mps.is_available()
        self.left_out += missing
        return missing

    def reset(self) -> None:
        self.log.messages.clear()
        if self.keras:
            self.keras.config.set_dtype_policy("float32")
            self.keras.backend.clear_session()

    def run_module(self, source: str, name: str, record=None) -> Path:
        path = self.folder / f"{name}.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        if record:
            module.print = record
        spec.loader.exec_module(module)
        return path

    def check_sections(self) -> None:
        sections: dict[str, list[Block]] = {}
        for block in self.blocks:
            if block.kind == self.short and self.wanted(block.section):
                if not self.needs_apple(block.code):
                    sections.setdefault(block.section, []).append(block)
        for title, blocks in sections.items():
            self.reset()
            # Blank lines keep every line where it is in the notes, after the prelude.
            source = self.prelude + "\n"
            offset = source.count("\n")
            for block in blocks:
                gap = block.line - 1 - (source.count("\n") - offset)
                source += "\n" * gap + block.code + "\n"
            self.counts["blocks"] += len(blocks)
            printed: dict[int, list[str]] = {}

            def record(*values, printed=printed, **_) -> None:
                line = inspect.currentframe().f_back.f_lineno
                printed.setdefault(line, []).append(" ".join(map(str, values)))

            number = title.split(".")[0]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    self.run_module(source, f"section_{number}_{self.short}", record)
                except Exception as error:
                    frames = traceback.extract_tb(error.__traceback__)
                    own = [f.lineno for f in frames if str(self.folder) in f.filename]
                    where = own[-1] - offset if own else blocks[0].line
                    self.fail(where, f"{type(error).__name__}: {str(error)[:400]}")
            for each in {(w.category.__name__, str(w.message)[:300]) for w in caught}:
                self.fail(blocks[0].line, f"section {number} warns: {': '.join(each)}")
            for message in dict.fromkeys(self.log.messages):
                # Many small models in one process make TensorFlow say this.
                if "triggered tf.function retracing" not in message:
                    self.fail(blocks[0].line, f"section {number} logs: {message[:300]}")
            for line, (end, promise) in expected_outputs(source).items():
                self.counts["outputs"] += 1
                got = " ; ".join(printed.get(line, printed.get(end, ["(never ran)"])))
                if not promise or not matches(promise, got, self.tolerance):
                    message = f"it prints {squeeze(got)[:600]!r}, not {promise!r}"
                    self.fail(line - offset, message)

    def check_errors(self) -> None:
        kinds = (f"{self.short}-error", f"{self.short}-warns")
        for block, answer in zip(self.blocks, self.blocks[1:]):
            if block.kind not in kinds or not self.wanted(block.section):
                continue
            if self.needs_apple(block.code, answer.code):
                continue
            self.reset()
            self.counts["errors"] += 1
            got = ""
            silent = io.StringIO()
            with (
                warnings.catch_warnings(record=True) as caught,
                contextlib.redirect_stdout(silent),
                contextlib.redirect_stderr(silent),
            ):
                warnings.simplefilter("always")
                try:
                    source = f"{self.prelude}\n{block.code}\n"
                    self.run_module(source, f"line_{block.line}_{self.short}")
                except Exception as error:
                    got = f"{type(error).__name__}: {error}"
            if block.kind.endswith("warns") and not got and caught:
                got = f"{caught[0].category.__name__}: {caught[0].message}"
            if not matches(answer.code, got or "(nothing happened)", self.tolerance):
                expected = squeeze(answer.code)[:600]
                message = f"it says {squeeze(got)[:600]!r}, not {expected!r}"
                self.fail(block.line, message)

    def check_old_code(self) -> None:
        for row in self.rows:
            is_table = "old code" in row.heading.lower()
            mine = is_table and row.heading.startswith(TITLES[self.framework])
            if (
                not mine
                or row.cells[0].startswith("Old")
                or not self.wanted(row.section)
            ):
                continue
            code = re.fullmatch(r"`(.+)`", row.cells[0])[1].replace(r"\|", "|")
            if self.needs_apple(code):
                continue
            self.reset()
            self.counts["old"] += 1
            wanted = row.cells[1].strip("`")
            got, message = self.outcome(code)
            if got != wanted:
                self.fail(row.line, f"{code}: {got}, not {wanted}. {message[:200]}")

    def outcome(self, code: str) -> tuple[str, str]:
        """What a line of old code does: an error, a warning, or "works silently"."""
        folder = tempfile.mkdtemp(dir=self.folder) + "/"
        names = {**self.names, "tmp": folder, "tempfile": tempfile}
        if self.keras:
            small = "keras.Sequential([keras.Input((3,)), layers.Dense(1)])"
            exec(f"model = {small}", names)
            if "lite_file" in code:
                names["lite_file"] = f"{folder}m.tflite"
                exec("model.export(lite_file, format='litert', verbose=False)", names)
        else:
            exec(
                "import torchvision\nmodel = nn.Linear(2, 2)\n"
                "opt = torch.optim.SGD(model.parameters(), 0.1)",
                names,
            )
        self.log.messages.clear()
        errors = io.StringIO()
        with (
            warnings.catch_warnings(record=True) as caught,
            contextlib.redirect_stderr(errors),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            warnings.simplefilter("always")
            try:
                try:
                    eval(compile(code, "old code", "eval"), names)
                except SyntaxError:
                    exec(code, names)
            except Exception as error:
                return type(error).__name__, str(error)
        if caught:
            return caught[0].category.__name__, str(caught[0].message)
        if self.log.messages or errors.getvalue():
            return "log warning", (self.log.messages or [errors.getvalue()])[0]
        return "works silently", ""

    def check_defaults(self) -> None:
        column = 1 if self.framework == "pytorch" else 2
        names = {**self.names, "d": d}
        if self.torch:
            exec("import torchvision", names)
        for row in self.rows:
            if not row.heading.startswith("Defaults") or not self.wanted(row.section):
                continue
            what = row.cells[0]
            if what == "What":
                continue
            self.counts["defaults"] += 1
            if what not in DEFAULTS:
                self.fail(row.line, f'no check for "{what}". Add one to DEFAULTS.')
                continue
            cell = row.cells[column]
            wanted = quoted[1] if (quoted := re.match(r"`([^`]*)`", cell)) else cell
            try:
                got = str(eval(DEFAULTS[what][column - 1], names))
            except Exception as error:
                got = f"{type(error).__name__}: {error}"
            if got != wanted:
                self.fail(row.line, f"{what}: {got!r}, not {wanted!r}")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="check_api_notes.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("framework", choices=list(SHORT))
    parser.add_argument("--section", default="", metavar="N", help="only section N")
    parser.add_argument("--tolerance", type=float, default=0, metavar="T")
    parser.add_argument("--notes", type=Path, default=ROOT / "docs" / "API-NOTES.md")
    args = parser.parse_args()

    text = args.notes.read_text(encoding="utf-8")
    checker = Checker(args.framework, text, args.section, args.tolerance)
    checker.check_sections()
    if args.framework != "both":
        checker.check_errors()
        checker.check_old_code()
        checker.check_defaults()
    checked = ", ".join(f"{count} {name}" for name, count in checker.counts.items())
    print(f"{args.framework}: checked {checked}. {checker.wrong} wrong.")
    if checker.left_out:
        print(f"Left out, because they need an Apple GPU: {checker.left_out}.")
    if not any(checker.counts.values()):
        print("There was nothing to check.", file=sys.stderr)
        return 1
    return 1 if checker.wrong else 0


if __name__ == "__main__":
    sys.exit(main())
