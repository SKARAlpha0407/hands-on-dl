"""Runs learner code inside Pyodide, in the shared web worker.

`run(code, tests, emit)` executes the code in a new `__main__` module, streams what
it prints and draws through `emit`, optionally runs the tests, and returns a JSON
string. It never raises for a mistake in the learner's code. It needs nothing from
Pyodide, so tests/unit/pyodide-harness.test.ts can also run it in ordinary Python.
"""

import ast
import builtins
import importlib.util
import io
import json
import linecache
import os
import sys
import time
import traceback
import types
import warnings

CODE_FILE = "your_code.py"
TEST_FILE = "checks.py"
MAX_CHARS = 100_000
MAX_LINES = 2_000
MAX_FIGURES = 12
MAX_TRACE_LINES = 40
# Every run shares these modules, so a slip such as `plt.title = "Loss"` or
# `np.mean = 0.5` would break the runs after it. See keep_libraries().
SHARED = (
    "math",
    "random",
    "numpy",
    "numpy.random",
    "numpy.linalg",
    "matplotlib",
    "matplotlib.pyplot",
)
KEPT = {}  # name of a shared module -> its public contents, as they were imported
STALE = (
    "An earlier run changed something that all runs share. Reload this page to start "
    "afresh. Your code is saved."
)
DESKTOP_ONLY = {
    "torch": "PyTorch",
    "torchvision": "PyTorch",
    "tensorflow": "TensorFlow",
    "keras": "Keras",
}


class OutputLimit(BaseException):
    """Not an Exception, so a learner's `except Exception` cannot swallow it."""


class Stream(io.TextIOBase):
    """A text stream that hands over whole lines, and partial ones when time passes."""

    def __init__(self, kind, send, budget):
        self.kind, self.send, self.budget = kind, send, budget
        self.pending, self.last = "", 0.0

    def writable(self):
        return True

    def write(self, text):
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        room = max(0, self.budget["chars"])
        self.budget["chars"] -= len(text)
        self.budget["lines"] -= text.count("\n")
        self.pending += text[:room]
        now = time.monotonic()
        if "\n" in text or now - self.last > 0.05:
            self.last = now
            self.flush()
        if self.budget["chars"] < 0 or self.budget["lines"] < 0:
            self.flush()
            raise OutputLimit
        return len(text)

    def flush(self):
        if self.pending:
            text, self.pending = self.pending, ""
            self.send(self.kind, text)


def prepare():
    """Import slow libraries before the clock of the first run starts."""
    restore_libraries()  # a library that is imported now may use one from before
    if importlib.util.find_spec("numpy"):
        importlib.import_module("numpy.random")  # NumPy loads this part only on demand
    if importlib.util.find_spec("matplotlib"):
        install_backend(lambda: None)
        importlib.import_module("matplotlib.pyplot")
    keep_libraries()


def run(code, tests, emit):
    """Execute `code`, then `tests` when given. Returns the outcome as JSON."""
    result = {"ok": True, "error": None, "limit": None, "tests": None, "seconds": 0.0}
    budget = {"chars": MAX_CHARS, "lines": MAX_LINES}
    out, err = Stream("stdout", emit, budget), Stream("stderr", emit, budget)
    figures = {"count": 0, "full": False, "muted": False}

    def show(*_args, **_kwargs):
        if figures["muted"]:
            return close_figures()
        out.flush()
        return send_figures(emit, figures)

    module = types.ModuleType("__main__")
    previous = sys.modules.get("__main__"), sys.stdout, sys.stderr, builtins.input
    sys.modules["__main__"] = module
    sys.stdout, sys.stderr, builtins.input = out, err, no_input
    remember_source(CODE_FILE, code)
    started = time.perf_counter()
    try:
        try:
            reset_libraries()
        except Exception:  # noqa: BLE001 - not the fault of the code that runs now
            raise RuntimeError(STALE) from None
        install_backend(show)
        started = time.perf_counter()
        with warnings.catch_warnings():
            try:
                # Running the learner's own code, in their own browser, is the job.
                exec(compile(code, CODE_FILE, "exec"), module.__dict__)  # noqa: S102
            except SystemExit:
                pass
            show()
            result["seconds"] = time.perf_counter() - started
            if tests is not None:
                out.flush()
                err.flush()
                figures["muted"] = True
                result["tests"] = run_tests(tests, module.__dict__)
    except OutputLimit:
        result.update(ok=False, limit="figures" if figures["full"] else "output")
    except BaseException as error:  # noqa: BLE001 - every mistake must be shown
        result.update(ok=False, error=describe(error))
    finally:
        out.budget = err.budget = {"chars": MAX_CHARS, "lines": MAX_LINES}
        out.flush()
        err.flush()
        if not result["seconds"]:
            result["seconds"] = time.perf_counter() - started
        main, sys.stdout, sys.stderr, builtins.input = previous
        if main is not None:
            sys.modules["__main__"] = main
        module.__dict__.clear()
        restore_libraries()  # or closing the figures could fail
        close_figures()
    return json.dumps(result)


def run_tests(source, namespace):
    """Run every top-level `test_*` function, in the order it is written."""
    remember_source(TEST_FILE, source)
    tree = ast.parse(source, TEST_FILE)
    cases = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]

    def define():
        exec(compile(tree, TEST_FILE, "exec"), namespace)  # noqa: S102

    setup = capture(define)["error"]
    setup_error = describe(setup) if setup else None
    results = []
    for node in cases:
        label = ast.get_docstring(node) or node.name[5:].replace("_", " ").capitalize()
        entry = {"name": node.name, "label": " ".join(label.split())}
        if setup_error:
            entry.update(passed=False, error=setup_error, printed="")
        else:
            outcome = capture(namespace[node.name])
            error = outcome["error"]
            entry.update(
                passed=error is None,
                error=describe(error) if error else None,
                printed=outcome["text"] if error else "",
            )
        results.append(entry)
    return results


def capture(function):
    """Call `function` with its printing kept aside. Returns the text and any error."""
    parts = []
    budget = {"chars": 4_000, "lines": 100}
    stream = Stream("stdout", lambda _kind, text: parts.append(text), budget)
    before = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = stream
    error = None
    try:
        function()
    except OutputLimit:
        # A chatty function is not a wrong one, but the check cannot finish.
        error = RuntimeError("Your code printed too much while it was being checked.")
    except SystemExit:
        error = RuntimeError("Your code called exit() while it was being checked.")
    except BaseException as caught:  # noqa: BLE001 - reported with the check
        error = caught
    finally:
        sys.stdout, sys.stderr = before
        stream.flush()
        close_figures()
    return {"text": "".join(parts), "error": error}


def describe(error):
    """The parts of an exception that help someone fix their own code."""
    trimmed = traceback.TracebackException.from_exception(error)
    line = learner_line(trimmed)
    trim(trimmed, set())
    text = "".join(trimmed.format()).rstrip().splitlines()
    if len(text) > MAX_TRACE_LINES:
        half = MAX_TRACE_LINES // 2
        text = [*text[:half], "  ...", *text[-half:]]
    kind = type(error).__name__
    message = str(error)
    if isinstance(error, SyntaxError):
        message = error.msg or message
    elif isinstance(error, KeyError) and error.args:
        message = f"{error.args[0]!r} is not a key in the dictionary"
    elif isinstance(error, AssertionError) and not message:
        message = failed_assert(error)
    return {
        "type": kind,
        "message": message.strip(),
        "line": line,
        "trace": "\n".join(text),
        "note": explain(error),
    }


def learner_line(trace):
    """The deepest line of the learner's own code that was running, if any."""
    if getattr(trace, "filename", None) == CODE_FILE and trace.lineno:
        return int(trace.lineno)  # a SyntaxError points at a line without running it
    lines = [frame.lineno for frame in trace.stack if frame.filename == CODE_FILE]
    return lines[-1] if lines else None


def trim(trace, seen):
    """Drop frames of this file and of libraries, here and in chained exceptions."""
    if trace is None or id(trace) in seen:
        return
    seen.add(id(trace))
    if trace.stack is not None:
        kept = [f for f in trace.stack if f.filename in (CODE_FILE, TEST_FILE)]
        trace.stack = traceback.StackSummary.from_list(kept) if kept else None
    trim(trace.__cause__, seen)
    trim(trace.__context__, seen)
    for inner in getattr(trace, "exceptions", None) or []:
        trim(inner, seen)


def failed_assert(error):
    """An assert without a message says nothing, so quote the condition instead."""
    frames = traceback.extract_tb(error.__traceback__)
    lineno = frames[-1].lineno if frames else None
    source = "".join(linecache.getlines(frames[-1].filename)) if frames else ""
    try:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assert) and node.lineno == lineno:
                return f"This should be true: `{ast.unparse(node.test)}`"
    except SyntaxError:
        pass
    return "A check in the code was not true."


def explain(error):
    if isinstance(error, ModuleNotFoundError):
        root = (error.name or "").split(".")[0]
        if root in DESKTOP_ONLY:
            return (
                f"{DESKTOP_ONLY[root]} does not run in the browser. These exercises "
                "use NumPy. Run this lesson's lab on your own computer to use "
                f"{DESKTOP_ONLY[root]}."
            )
        return (
            f'"{root}" is not available here. In the browser you can use NumPy, '
            "Matplotlib and Python's standard library."
        )
    return None


def no_input(prompt=""):
    raise RuntimeError(
        "input() cannot ask for text here. Put the value in your code instead."
    )


def remember_source(name, source):
    """Lets tracebacks and warnings quote lines of code that is not in a file."""
    lines = [f"{line}\n" for line in source.split("\n")]
    linecache.cache[name] = (len(source), None, lines, name)


def keep_libraries():
    """Remember what the shared modules hold, before a learner's code can change it."""
    for name in SHARED:
        if name in sys.modules and name not in KEPT:
            contents = vars(sys.modules[name])
            KEPT[name] = {k: v for k, v in contents.items() if not k.startswith("_")}


def restore_libraries():
    """Put back every public name that an earlier run replaced or deleted."""
    for name, contents in KEPT.items():
        vars(sys.modules[name]).update(contents)


def reset_libraries():
    """Undo changes and settings that an earlier run may have left behind."""
    restore_libraries()
    random = sys.modules.get("random")
    if random:
        random.seed()
    numpy = sys.modules.get("numpy")
    if numpy:
        numpy.random.seed()
        numpy.seterr(divide="warn", over="warn", under="ignore", invalid="warn")
        numpy.set_printoptions(
            precision=8,
            threshold=1000,
            edgeitems=3,
            linewidth=75,
            suppress=False,
            nanstr="nan",
            infstr="inf",
            formatter=None,
            sign="-",
            floatmode="maxprec",
        )
    matplotlib = sys.modules.get("matplotlib")
    if matplotlib:
        close_figures()
        matplotlib.rcdefaults()
        matplotlib.rcParams["backend"] = f"module://{BACKEND}"


BACKEND = "hodl_backend"


def install_backend(show):
    """A tiny Matplotlib backend whose `plt.show()` sends the figures to the page."""
    os.environ["MPLBACKEND"] = f"module://{BACKEND}"
    backend = sys.modules.get(BACKEND) or types.ModuleType(BACKEND)

    def __getattr__(name):
        # Matplotlib is imported only when the learner's code asks for it. pyplot then
        # copies this module's contents, so the classes have to be stored in it.
        if name not in ("FigureCanvas", "FigureManager"):
            raise AttributeError(name)
        from matplotlib.backends import backend_agg

        backend.FigureCanvas = backend_agg.FigureCanvasAgg
        backend.FigureManager = backend_agg.FigureManagerBase
        return vars(backend)[name]

    # pyplot keeps the first `show` it sees, so that one looks up the current run's.
    backend.__getattr__ = __getattr__
    backend.current_show = show
    backend.show = lambda *args, **kwargs: backend.current_show(*args, **kwargs)
    sys.modules[BACKEND] = backend


def close_figures():
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot:
        pyplot.close("all")


def send_figures(emit, state):
    pyplot = sys.modules.get("matplotlib.pyplot")
    if not pyplot:
        return
    for number in pyplot.get_fignums():
        figure = pyplot.figure(number)
        if state["count"] >= MAX_FIGURES:
            state["full"] = True
            raise OutputLimit
        state["count"] += 1
        buffer = io.BytesIO()
        # Twice the size it is shown at, so it stays sharp on dense screens.
        scale = 2
        figure.savefig(
            buffer,
            format="png",
            dpi=figure.dpi * scale,
            bbox_inches="tight",
            facecolor="white" if figure.get_facecolor()[3] == 0 else "auto",
        )
        png = buffer.getvalue()
        width = int.from_bytes(png[16:20], "big") // scale
        height = int.from_bytes(png[20:24], "big") // scale
        emit("figure", png, width, height, figure_alt(figure))
        pyplot.close(figure)


def figure_alt(figure):
    """Describe a figure from its own titles, axis labels and legend."""
    parts = []
    if figure.get_suptitle():
        parts.append(f"{figure.get_suptitle()}.")
    for axes in figure.axes:
        if axes.get_label() == "<colorbar>":
            continue
        title = axes.get_title() or axes.get_title("left") or axes.get_title("right")
        if title:
            parts.append(f"{title}.")
        labels = [
            f"{side} axis: {text}"
            for side, text in (
                ("horizontal", axes.get_xlabel()),
                ("vertical", axes.get_ylabel()),
            )
            if text
        ]
        if labels:
            parts.append(f"{', '.join(labels).capitalize()}.")
        legend = axes.get_legend()
        names = [t.get_text() for t in legend.get_texts()] if legend else []
        if names:
            parts.append(f"Legend: {', '.join(names)}.")
    text = " ".join(" ".join(parts).split())
    if not text:
        return "Plot drawn by your code. It has no title or axis labels."
    return f"Plot drawn by your code. {text[:400]}"


for standard in ("math", "random"):  # these are here without a download
    importlib.import_module(standard)
keep_libraries()
