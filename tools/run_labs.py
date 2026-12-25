"""Run labs, and keep what every region printed and drew.

    python tools/run_labs.py 04-gradient-descent       full run, both frameworks
    python tools/run_labs.py 04 --framework pytorch --smoke --show
    python tools/run_labs.py --shard 1/4 --smoke       a quarter of all labs, for CI
    python tools/run_labs.py --check-fresh             compare outputs with the code

A full run writes labs/outputs/<framework>/<id>.json and the figures next to it. The
lesson pages read those files. A smoke run (--smoke, or HODL_SMOKE=1) writes nothing,
unless --out names a folder.

--check-fresh runs no lab. Every output stores the sha256 of the code that made it, and
one of its own contents, so changed code and edited outputs both show up.

Every lab runs in its own process, behind the semaphore in tools/withlock.py. That
process executes the file one region at a time, with its real line numbers.
"""

from __future__ import annotations
import __future__ as future

import argparse
import ast
import contextlib
import ctypes
import dataclasses
import faulthandler
import hashlib
import importlib.metadata
import json
import linecache
import os
import platform
import re
import shutil
import signal
import site
import subprocess
import sys
import sysconfig
import tempfile
import time
import traceback
import types
import warnings
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
FRAMEWORKS = {"pytorch": "torch", "tensorflow": "tensorflow"}
BUDGET = {"full": 90, "smoke": 20}  # seconds, from docs/CONTRACT.md
LOCK = ("heavy", 2)

LESSON_ID = re.compile(r"\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*")

# The versions a page may quote, by import name. The first ones matter most.
LIBRARIES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "tensorflow": "tensorflow",
    "keras": "keras",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "onnxscript": "onnxscript",
    "ai_edge_litert": "ai-edge-litert",
}


class LabError(Exception):
    """Something is wrong with a lab file or its output. The message says where."""


# --- Reading a lab -------------------------------------------------------------------

# The same rules as parseRegions() in src/lib/labs.ts, which shows the code on the page.
REGION_START = re.compile(r"# region\b\s*(.*?)\s*")
REGION_END = re.compile(r"# endregion\b.*")
REGION_NAME = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


@dataclasses.dataclass(frozen=True)
class Lab:
    framework: str
    id: str
    path: Path

    @property
    def name(self) -> str:
        return f"{self.framework}/{self.id}"

    @property
    def shown(self) -> str:
        return f"labs/{self.framework}/{self.id}.py"


@dataclasses.dataclass(frozen=True)
class Region:
    name: str
    start: int  # line of "# region"
    end: int  # line of "# endregion"


def find_labs(root: Path, framework: str | None = None) -> list[Lab]:
    """Every lab on disk, by lesson and then framework."""
    labs = [
        Lab(name, path.stem, path)
        for name in FRAMEWORKS
        if framework in (None, name)
        for path in (root / "labs" / name).glob("*.py")
        if LESSON_ID.fullmatch(path.stem)
    ]
    return sorted(labs, key=lambda lab: (lab.id, lab.framework))


def parse_regions(source: str, name: str) -> list[Region]:
    """The regions of a lab, in order. Raises LabError on anything malformed."""
    regions: list[Region] = []
    opened: tuple[str, int] | None = None
    for number, line in enumerate(source.splitlines(), start=1):
        if match := REGION_START.fullmatch(line):
            region = match[1]
            if opened:
                raise LabError(
                    f'{name}:{number}: region "{region}" starts inside region '
                    f'"{opened[0]}". Regions cannot nest.'
                )
            if not REGION_NAME.fullmatch(region):
                raise LabError(
                    f'{name}:{number}: "{region}" is not a region name. Use '
                    'lower-case words, such as "train".'
                )
            if any(region == known.name for known in regions):
                raise LabError(
                    f'{name}:{number}: there are two regions called "{region}".'
                )
            opened = region, number
        elif REGION_END.fullmatch(line):
            if not opened:
                raise LabError(f'{name}:{number}: "# endregion" without a region.')
            regions.append(Region(*opened, number))
            opened = None
    if opened:
        raise LabError(f'{name}:{opened[1]}: region "{opened[0]}" is never closed.')
    if not regions:
        raise LabError(f'{name}: it has no "# region <name>" lines.')
    return regions


def split_steps(
    tree: ast.Module, regions: Sequence[Region], name: str
) -> list[tuple[str | None, list[ast.stmt]]]:
    """Group the top-level statements by region. None stands for the code in between."""
    steps: list[tuple[str | None, list[ast.stmt]]] = []
    for region in regions:
        steps += [(None, []), (region.name, [])]
    steps.append((None, []))

    for node in tree.body:
        decorators = getattr(node, "decorator_list", [])
        first = min([node.lineno, *(d.lineno for d in decorators)])
        last = node.end_lineno or first
        index = 0
        for region in regions:
            for marker in (region.start, region.end):
                if first < marker <= last:
                    raise LabError(
                        f"{name}:{marker}: this region marker is in the middle of the "
                        f"statement that starts on line {first}."
                    )
                index += marker < first
        steps[index][1].append(node)
    for region, nodes in steps:
        if region and not nodes:
            raise LabError(f'{name}: region "{region}" has no code in it.')
    return [step for step in steps if step[1]]


def imported_modules(tree: ast.AST) -> set[str]:
    """Top-level names of everything the code imports: {"torch", "numpy"}."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def source_hash(raw: bytes) -> str:
    """sha256 of the code. Line endings do not count: git may change them."""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def lint_lab(lab: Lab) -> list[str]:
    """Contract rules that a lab can break and still run."""
    source = lab.path.read_text(encoding="utf-8")
    regions = [region.name for region in parse_regions(source, lab.shown)]
    notes = []
    if regions[-1] != "checks":
        notes.append('the last region must be "checks", with the asserts')
    for other in FRAMEWORKS:
        twin = lab.path.parent.parent / other / lab.path.name
        if other == lab.framework or not twin.exists():
            continue
        twin_source = twin.read_text(encoding="utf-8")
        with contextlib.suppress(LabError):  # reported when the twin itself runs
            names = [r.name for r in parse_regions(twin_source, twin.name)]
            if names != regions:
                notes.append(
                    f"its regions are {', '.join(regions)}, but the {other} lab has "
                    f"{', '.join(names)}"
                )
    return notes


# --- Cleaning the output -------------------------------------------------------------

TERMINAL_TOKEN = re.compile(
    r"\x1b\[([0-9;?]*)[ -/]*([@-~])"  # 1, 2: a command, such as "erase the line"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # a title or a link
    r"|\x1b.?"
    r"|(\x08+)"  # 3: backspaces
    r"|([^\x00-\x08\x0b-\x1f\x7f\n]+)"  # 4: text
    r"|(.)",  # 5: a line break or another control character
    re.DOTALL,
)
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def render_terminal(text: str) -> str:
    """What a terminal ends up showing. A progress bar becomes its last state."""
    if not CONTROL.search(text):
        return text
    lines: list[list[str]] = [[]]
    row = column = 0
    for match in TERMINAL_TOKEN.finditer(text):
        count, command, backspaces, run, other = match.groups()
        line = lines[row]
        if run:
            line.extend(" " * (column - len(line)))
            line[column : column + len(run)] = run
            column += len(run)
        elif backspaces:
            column = max(0, column - len(backspaces))
        elif other == "\r":
            column = 0
        elif other == "\n":
            row, column = row + 1, 0
            if row == len(lines):
                lines.append([])
        elif command:
            steps = int(count) if count.isdecimal() else 0
            if command == "A":
                row = max(0, row - max(1, steps))
            elif command == "B":
                row = min(len(lines) - 1, row + max(1, steps))
            elif command == "C":
                column += max(1, steps)
            elif command == "D":
                column = max(0, column - max(1, steps))
            elif command == "G":
                column = max(1, steps) - 1
            elif command == "K" and steps == 0:
                del line[column:]
            elif command == "K" and steps == 1:
                line[:column] = " " * column
            elif command == "K":
                line.clear()
    return "\n".join("".join(line) for line in lines)


def path_rules(root: Path) -> list[tuple[re.Pattern[str], str]]:
    """Patterns for places on this computer, and what a reader sees in their place."""

    def places(*paths: str | Path) -> str:
        spellings = {str(p) for path in paths for p in (path, os.path.realpath(path))}
        spellings |= {quote(spelling) for spelling in spellings}
        spellings -= {"/", "."}
        return "|".join(re.escape(p) for p in sorted(spellings, key=len, reverse=True))

    # A path starts and ends here: "data/tmp" is not "/tmp", and "/a/bc" is not "/a/b".
    start, end = r"(?<![\w.~-])", r"(?![\w.-])"
    here = f"{start}(?:{places(root)})"
    temp = f"{start}(?:{places(tempfile.gettempdir(), '/tmp')})"
    packages = f"{start}(?:{places(*site.getsitepackages())})"
    library = f"{start}(?:{places(sysconfig.get_path('stdlib'))})"
    rules = [
        (f"{packages}{end}", "site-packages"),
        (f"{library}{end}", "python"),
        (f"{here}/", ""),
        (f"{here}{end}", "."),
        (r"[^\s\"'<>(,=]*/site-packages/", "site-packages/"),
        # tempfile adds a random name, which would differ in every run.
        (f"{temp}/tmp[a-z0-9_]{{8}}{end}", "<temp>"),
        (f"{temp}{end}", "<temp>"),
        (f"{start}(?:{places(Path.home())}){end}", "~"),
        (rf"{start}/(?:Users|home)/[^/\s\"']+", "~"),
    ]
    return [(re.compile(pattern), shown) for pattern, shown in rules]


def clean(text: str, rules: Iterable[tuple[re.Pattern[str], str]]) -> str:
    """Remove what belongs to one computer or one run, and nothing else."""
    text = render_terminal(text)
    for pattern, shown in rules:
        text = pattern.sub(shown, text)
    text = re.sub(r"\bat 0x[0-9a-fA-F]+", "at 0x...", text)
    text = re.sub(r"\b0x[0-9a-fA-F]{9,16}\b", "0x...", text)
    text = "\n".join(line.rstrip() for line in text.split("\n")).rstrip("\n")
    return f"{text}\n" if text.strip() else ""


# --- Inside the lab's own process ----------------------------------------------------

BACKEND = "hodl_lab_backend"
MAX_FIGURE_WIDTH = 1600  # pixels: twice the widest a page shows
DEPRECATED = re.compile(r"deprecat|will be removed|considered legacy", re.IGNORECASE)


class Recorder:
    """Collects the text, figures and warnings of a running lab."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.region: str | None = None
        self.figures: dict[str | None, list[dict]] = {}
        self.warnings: list[dict] = []
        self.notes: list[str] = []
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        self.file = os.open(folder / "stdout.txt", flags)

    def start(self) -> None:
        # Replacing the descriptor also catches what C++ code and child processes print.
        sys.stdout.flush()
        os.dup2(self.file, 1)
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        self._watch_warnings()
        self._install_backend()

    def position(self) -> int:
        sys.stdout.flush()
        ctypes.CDLL(None).fflush(None)
        return os.fstat(self.file).st_size

    def text(self, start: int, end: int) -> str:
        return os.pread(self.file, end - start, start).decode("utf-8", "replace")

    def _watch_warnings(self) -> None:
        show = warnings.showwarning

        def record(message, category, filename, lineno, file=None, line=None):
            text = " ".join(str(message).split())
            old = (DeprecationWarning, PendingDeprecationWarning, FutureWarning)
            self.warnings.append(
                {
                    "kind": category.__name__,
                    "text": text,
                    "where": f"{filename}:{lineno}",
                    "deprecated": issubclass(category, old)
                    or bool(DEPRECATED.search(text)),
                }
            )
            show(message, category, filename, lineno, file, line)

        warnings.showwarning = record

    def _install_backend(self) -> None:
        """A Matplotlib backend whose plt.show() saves the figures."""
        backend = types.ModuleType(BACKEND)
        recorder = self

        def load(name: str):
            # Matplotlib is loaded only if the lab asks for it.
            if name not in ("FigureCanvas", "FigureManager"):
                raise AttributeError(name)
            from matplotlib.backends import backend_agg

            class Manager(backend_agg.FigureManagerBase):
                def show(self):
                    recorder.save(self.canvas.figure)

            backend.FigureCanvas = backend_agg.FigureCanvasAgg
            backend.FigureManager = Manager
            return vars(backend)[name]

        backend.__getattr__ = load
        backend.show = lambda *_args, **_kwargs: self.save_all()
        sys.modules[BACKEND] = backend

    def save_all(self) -> None:
        pyplot = sys.modules["matplotlib.pyplot"]
        for number in pyplot.get_fignums():
            self.save(pyplot.figure(number))

    def save(self, figure) -> None:
        saved = self.figures.setdefault(self.region, [])
        name = f"{self.region or 'outside'}-{len(saved) + 1}.png"
        scale = min(2.0, MAX_FIGURE_WIDTH / (figure.get_figwidth() * figure.dpi))
        path = self.folder / name
        figure.savefig(
            path,
            format="png",
            dpi=figure.dpi * scale,
            bbox_inches="tight",
            facecolor="white" if figure.get_facecolor()[3] == 0 else "auto",
            metadata={"Software": None},
        )
        alt = describe_figure(figure)
        if not alt:
            self.notes.append(
                f"the figure {name} has no title or axis labels, so there is nothing "
                "to tell people who cannot see it"
            )
            alt = f'A figure from the "{self.region}" part of the lab.'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        text = round(smallest_text(figure) * figure.dpi * scale / 72, 1)
        saved.append({"file": name, "alt": alt, "sha256": digest, "text_px": text})
        sys.modules["matplotlib.pyplot"].close(figure)

    def check_figures(self) -> None:
        """Called at the end: a figure that was never shown is a figure nobody sees."""
        pyplot = sys.modules.get("matplotlib.pyplot")
        if not pyplot:
            return
        import matplotlib

        name = matplotlib.get_backend()
        if name.removeprefix("module://") != BACKEND:
            raise LabError(
                f'the lab switched Matplotlib to "{name}", so its figures were not '
                "captured. Remove matplotlib.use() or plt.switch_backend()."
            )
        if left := len(pyplot.get_fignums()):
            self.notes.append(f"{left} figure(s) were drawn without plt.show()")


def smallest_text(figure) -> float:
    """The size in points of the smallest text in a figure, or 0 without any.

    The page works out from it how narrow it may show the picture. An exponent is
    smaller, as in any formula, and does not count.
    """
    from matplotlib.text import Text

    sizes = [
        text.get_fontsize()
        for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip()
    ]
    return min(sizes, default=0)


def describe_figure(figure) -> str:
    """Alternative text, from the words that are in the figure.

    A lab can say it better with figure.set_label("Loss falls from 2.3 to 0.1").
    """
    parts: list[str] = []

    def add(text: str) -> None:
        text = " ".join(text.split())
        if text and text not in seen:
            seen.add(text)
            parts.append(text if text[-1] in ".?!" else f"{text}.")

    seen: set[str] = set()
    add(str(figure.get_label()))
    add(figure.get_suptitle())
    panels = [axes for axes in figure.axes if axes.get_label() != "<colorbar>"]
    if len(panels) > 1 and any(axes.get_title() for axes in panels):
        add(f"{len(panels)} panels")
    for axes in panels:
        for side in ("center", "left", "right"):
            add(axes.get_title(side))
        labels = [
            f"{name} axis: {label}"
            for name, label in (
                ("horizontal", axes.get_xlabel()),
                ("vertical", axes.get_ylabel()),
            )
            if label
        ]
        if labels:
            joined = ", ".join(labels)
            add(joined[0].upper() + joined[1:])
        legend = axes.get_legend()
        names = [text.get_text() for text in legend.get_texts()] if legend else []
        if names:
            add(f"Legend: {', '.join(names)}")
    text = " ".join(parts)
    if len(text) > 400:
        text = f"{text[:400].rsplit(' ', 1)[0]} ..."
    return text


def used_gpu() -> str | None:
    """The pages say "on a CPU", so a run that used anything else must not count."""
    torch = sys.modules.get("torch")
    if not hasattr(torch, "backends") or not hasattr(torch, "cuda"):
        return None
    if torch.cuda.is_available() and torch.cuda.memory_reserved() > 0:
        return "CUDA"
    # The driver holds about 0.4 MB before any tensor is placed on the Apple GPU.
    mps = torch.backends.mps.is_available()
    if mps and torch.mps.driver_allocated_memory() > 1_000_000:
        return "the Apple GPU"
    return None


def format_error(error: BaseException) -> str:
    """The real traceback, without the frames of this file."""
    frame = error.__traceback__
    while frame and frame.tb_frame.f_code.co_filename == __file__:
        frame = frame.tb_next
    return "".join(traceback.format_exception(type(error), error, frame))


def run_worker(lab: Lab, root: Path, folder: Path, limit: float) -> int:
    """Execute one lab in this process, and leave result.json or error.json behind."""
    raw = lab.path.read_bytes()
    filename = str(lab.path)
    source = raw.decode("utf-8")
    recorder = Recorder(folder)
    rules = path_rules(root)
    regions: dict[str, dict] = {}
    outside = ""

    def fail(message: str) -> int:
        report = {"region": recorder.region, "message": message, "printed": ""}
        if recorder.region:
            printed = clean(recorder.text(began, recorder.position()), rules)
            report["printed"] = "\n".join(printed.splitlines()[-15:])
        write_json(folder / "error.json", report)
        return 1

    hang = (folder / "hang.txt").open("w", encoding="utf-8")
    faulthandler.dump_traceback_later(limit, exit=True, file=hang)

    # The lab is __main__, as if it had been started by hand. Keep the old one alive.
    module = types.ModuleType("__main__")
    module.__file__ = filename
    previous_main = sys.modules["__main__"]
    sys.modules["__main__"] = module
    sys.argv = [filename]
    sys.path[0] = str(lab.path.parent)
    linecache.cache[filename] = (len(raw), None, source.splitlines(True), filename)

    began = 0
    recorder.start()
    started = time.perf_counter()
    try:
        tree = ast.parse(source, filename)
        steps = split_steps(tree, parse_regions(source, lab.shown), lab.shown)
        # "from __future__" has to reach every step, not only the first.
        flags = compile(tree, filename, "exec", dont_inherit=True).co_flags
        flags &= sum(getattr(future, n).compiler_flag for n in future.all_feature_names)
        for region, nodes in steps:
            recorder.region = region
            (folder / "region.txt").write_text(region or "", encoding="utf-8")
            began, clock = recorder.position(), time.perf_counter()
            code = compile(
                ast.Module(nodes, []), filename, "exec", flags, dont_inherit=True
            )
            exec(code, module.__dict__)
            seconds = time.perf_counter() - clock
            printed = clean(recorder.text(began, recorder.position()), rules)
            if region:
                figures = recorder.figures.get(region, [])
                regions[region] = {
                    "stdout": printed,
                    "figures": figures,
                    "seconds": round(seconds, 2),
                }
            else:
                outside += printed
            if gpu := used_gpu():
                raise LabError(
                    f"the lab ran on {gpu}. Captured labs must stay on the CPU: the "
                    "pages say so, and the numbers differ."
                )
        seconds = time.perf_counter() - started
        recorder.region = None  # what follows is about the lab as a whole
        recorder.check_figures()
        # Keras loads scikit-learn by itself, so sys.modules would list too much.
        used = imported_modules(tree)
        if "keras" in used and "tensorflow" in sys.modules:
            used.add("tensorflow")
        versions = {
            package: importlib.metadata.version(package)
            for name, package in LIBRARIES.items()
            if name in used
        }
        if not versions:
            raise LabError("the lab imports none of the libraries it is about.")
    except LabError as error:
        return fail(str(error))
    except SystemExit:
        return fail("the lab called exit(), so the rest of it never ran.")
    except BaseException as error:  # every mistake in a lab has to be reported
        return fail(clean(format_error(error), rules))

    notes = recorder.notes
    if FRAMEWORKS[lab.framework] not in versions:
        notes.append(f"it never imports {FRAMEWORKS[lab.framework]}")
    if outside or recorder.figures.get(None):
        notes.append(
            "something is printed or drawn outside every region: no page has it"
        )
    if any("Downloading data from" in part["stdout"] for part in regions.values()):
        notes.append("it printed a download. Run it again, now that the data is here")
    for entry in recorder.warnings:
        entry.update(
            text=clean(entry["text"], rules).strip(),
            where=clean(entry["where"], rules).strip(),
        )
    write_json(
        folder / "result.json",
        {
            "source_sha256": source_hash(raw),
            "python": platform.python_version(),
            "versions": versions,
            "seconds": round(seconds, 1),
            "regions": regions,
            "warnings": recorder.warnings,
            "notes": notes,
            "peak_mb": peak_memory(),
        },
    )
    del previous_main
    return 0


def peak_memory() -> int:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10))


# --- Starting labs, and collecting the results ---------------------------------------


@dataclasses.dataclass
class Outcome:
    lab: Lab
    error: str | None = None
    result: dict = dataclasses.field(default_factory=dict)
    notes: list[str] = dataclasses.field(default_factory=list)


class Runner:
    def __init__(self, root: Path, smoke: bool, limit: float, lock, out: Path | None):
        self.root, self.smoke, self.limit = root, smoke, limit
        self.lock, self.out = lock, out
        self.live: set[subprocess.Popen] = set()

    def run(self, lab: Lab) -> Outcome:
        outcome = Outcome(lab)
        try:
            raw = lab.path.read_bytes()
            tree = ast.parse(raw, lab.shown)
            split_steps(tree, parse_regions(raw.decode("utf-8"), lab.shown), lab.shown)
            outcome.notes += lint_lab(lab)
        except (LabError, UnicodeDecodeError) as error:
            outcome.error = str(error)
            return outcome
        except SyntaxError as error:
            outcome.error = "".join(traceback.format_exception_only(error)).rstrip()
            return outcome
        with tempfile.TemporaryDirectory(prefix="hodl-lab-") as folder:
            self._start(lab, Path(folder), outcome)
            if not outcome.error and self.out:
                self._save(outcome, Path(folder), self.out)
        return outcome

    def _start(self, lab: Lab, folder: Path, outcome: Outcome) -> None:
        command = [
            *(sys.executable, __file__, "--worker", lab.framework, lab.id),
            *("--root", str(self.root), "--folder", str(folder)),
            *("--timeout", str(self.limit)),
        ]
        if self.lock:
            name, slots = self.lock
            withlock = str(Path(__file__).with_name("withlock.py"))
            command = [sys.executable, withlock, name, str(slots), "--", *command]
        process = subprocess.Popen(
            command,
            cwd=self.root,
            env=lab_environment(self.root, self.smoke),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self.live.add(process)
        try:
            log = process.communicate()[1].decode("utf-8", "replace")
        finally:
            self.live.discard(process)
        log = clean(log, path_rules(self.root))
        result = read_json(folder / "result.json")
        if process.returncode or result is None:
            outcome.error = explain_failure(process.returncode, folder, log, self)
            return

        outcome.result = result
        outcome.notes += result.pop("notes")
        found = result.pop("warnings")
        for entry in found:
            kind = "deprecated: " if entry["deprecated"] else ""
            outcome.notes.append(
                f"{kind}{entry['kind']} at {entry['where']}: {entry['text']}"
            )
        # TensorFlow logs some deprecations instead of raising a Python warning.
        for line in log.splitlines():
            known = "Warning: " in line or any(line.strip() in e["text"] for e in found)
            if DEPRECATED.search(line) and not known:
                outcome.notes.append(f"deprecated: {line.strip()}")
        # CI machines vary a lot in speed, so ci.yml allows more time than the contract.
        scale = float(os.environ.get("HODL_BUDGET_SCALE", "1"))
        # A lab without a quick mode does its full run even here.
        quick = self.smoke and b"HODL_SMOKE" in lab.path.read_bytes()
        budget = BUDGET["smoke" if quick else "full"] * scale
        if result["seconds"] > budget:
            outcome.notes.append(
                f"over budget: it took {result['seconds']} s, "
                f"and the limit is {budget:g} s"
            )
        if source_hash(lab.path.read_bytes()) != result["source_sha256"]:
            outcome.notes.append("the file changed during the run, so run it again")

    def _save(self, outcome: Outcome, folder: Path, out: Path) -> None:
        lab, result = outcome.lab, outcome.result
        target = out / lab.framework / f"{lab.id}.json"
        if self.smoke and (read_json(target) or {"smoke": True}).get("smoke") is False:
            outcome.notes.append(f"{target} holds a full run, so it was left alone")
            return
        data = {
            "id": lab.id,
            "framework": lab.framework,
            "source": lab.shown,
            "source_sha256": result["source_sha256"],
            "smoke": self.smoke,
            "python": result["python"],
            "versions": result["versions"],
            "seconds": result["seconds"],
            "regions": result["regions"],
        }
        data["output_sha256"] = output_hash(data)

        # Figures first: if this stops halfway, --check-fresh sees the difference.
        figures = target.with_suffix("")
        names = {f["file"] for r in data["regions"].values() for f in r["figures"]}
        if names:
            figures.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            shutil.copyfile(folder / name, figures / name)
        for old in figures.glob("*.png"):
            if old.name not in names:
                old.unlink()
        if figures.is_dir() and not any(figures.iterdir()):
            figures.rmdir()
        write_json(target, data)

    def stop(self) -> None:
        """Stop the labs that this process started, with everything they started."""
        for process in list(self.live):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)


def lab_environment(root: Path, smoke: bool) -> dict[str, str]:
    env = {
        **os.environ,
        # Downloads go to data/, and personal Keras settings do not leak in.
        "KERAS_HOME": str(root / "data" / "keras"),
        "TORCH_HOME": str(root / "data" / "torch"),
        "MPLBACKEND": f"module://{BACKEND}",
        "PYTHONHASHSEED": "0",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "-1",
        # Tables such as model.summary() fit themselves to the terminal.
        "COLUMNS": "80",
        "LINES": "24",
    }
    # A full run must not turn into a smoke run because of a forgotten variable.
    env.pop("HODL_SMOKE", None)
    env.pop("KERAS_BACKEND", None)
    if smoke:
        env["HODL_SMOKE"] = "1"
    return env


def explain_failure(code: int, folder: Path, log: str, runner: Runner) -> str:
    region = folder / "region.txt"
    name = region.read_text(encoding="utf-8") if region.exists() else ""
    if error := read_json(folder / "error.json"):
        parts = [f'in region "{error["region"]}"'] if error["region"] else []
        if error["printed"]:
            parts.append(f"It had printed:\n{indent(error['printed'])}")
        return "\n".join([*parts, error["message"].rstrip()])
    where = f' in region "{name}"' if name else ""
    hang = folder / "hang.txt"
    if hang.exists() and (trace := hang.read_text(encoding="utf-8")):
        lines = [line for line in trace.splitlines() if Path(__file__).name not in line]
        trace = clean("\n".join(lines), path_rules(runner.root))
        return f"stopped{where} after {runner.limit:g} s. It was here:\n{indent(trace)}"
    # withlock.py passes a signal on as an exit code: -9 arrives as 247.
    number = -code if code < 0 else 256 - code if code > 224 else 0
    if number:
        try:
            label = signal.Signals(number).name
        except ValueError:
            label = f"signal {number}"
        hint = (
            " Often that means the computer ran out of memory." if number == 9 else ""
        )
        reason = f"the process was killed{where} by {label}.{hint}"
    else:
        reason = f"the process ended{where} with exit code {code} and no result."
    tail = "\n".join(log.splitlines()[-20:])
    return f"{reason}\n{indent(tail)}" if tail else reason


def lock_is_held(name: str) -> bool:
    """True when this command was itself started through withlock.py.

    Taking a second slot from inside the first could then wait forever.
    """
    command = ["ps", "-axo", "pid=,ppid=,command="]
    try:
        table = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    processes = {}
    for line in table.stdout.splitlines():
        pid, parent, text = [*line.split(None, 2), ""][:3]
        processes[int(pid)] = int(parent), text
    pid = os.getpid()
    while pid in processes:
        pid, text = processes[pid]
        if re.search(rf"withlock\.py\s+{re.escape(name)}\s", text):
            return True
        if pid <= 1:
            break
    return False


# --- Outputs on disk -----------------------------------------------------------------


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f".{path.name}.{os.getpid()}")
    draft.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(draft, path)


def output_hash(data: dict) -> str:
    """sha256 of an output file's contents, whatever its indentation."""
    kept = {key: value for key, value in data.items() if key != "output_sha256"}
    text = json.dumps(kept, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def pinned_versions(root: Path) -> dict[str, str]:
    """{"torch": "2.16.0", ...} from requirements.txt."""
    path = root / "requirements.txt"
    if not path.exists():
        return {}
    pins = re.findall(
        r"^([A-Za-z0-9._-]+)==([^\s;#]+)", path.read_text(encoding="utf-8"), re.M
    )
    return {name.lower().replace("_", "-"): version for name, version in pins}


def stale_reasons(lab: Lab, root: Path, pins: dict[str, str]) -> list[str]:
    """Why the committed output of a lab cannot be trusted. Empty when it can."""
    target = root / "labs" / "outputs" / lab.framework / f"{lab.id}.json"
    if not target.exists():
        return ["it has never been run: there is no output"]
    data = read_json(target)
    if data is None:
        return ["its output is not valid JSON"]
    if data.get("output_sha256") != output_hash(data):
        return ["its output was changed by something other than this tool"]
    reasons = []
    if data["smoke"]:
        reasons.append("its output comes from a smoke run")
    if (data["framework"], data["id"]) != (lab.framework, lab.id):
        reasons.append(f"its output belongs to {data['framework']}/{data['id']}")
    raw = lab.path.read_bytes()
    if data["source_sha256"] != source_hash(raw):
        reasons.append("the code has changed since its output was captured")
    for package, version in data["versions"].items():
        pin = pins.get(package)
        if pin and version.split("+")[0] != pin:
            reasons.append(
                f"its output is from {package} {version}, "
                f"and requirements.txt has {pin}"
            )
    folder = target.with_suffix("")
    expected = {
        figure["file"]: figure["sha256"]
        for region in data["regions"].values()
        for figure in region["figures"]
    }
    found = {path.name: path for path in folder.glob("*.png")}
    for name in sorted(expected.keys() | found.keys()):
        if name not in found:
            reasons.append(f"the figure {name} is missing")
        elif name not in expected:
            reasons.append(f"the figure {name} is not part of the output")
        elif hashlib.sha256(found[name].read_bytes()).hexdigest() != expected[name]:
            reasons.append(f"the figure {name} is not the one that was captured")
    return reasons


def orphans(root: Path, frameworks: Iterable[str]) -> list[str]:
    """Outputs whose lab is gone."""
    left = []
    for framework in frameworks:
        folder = root / "labs" / "outputs" / framework
        known = {lab.id for lab in find_labs(root, framework)}
        for path in sorted(folder.glob("*")):
            if path.name.startswith("."):
                continue
            if (path.is_dir() or path.suffix == ".json") and path.stem not in known:
                left.append(path.relative_to(root).as_posix())
    return left


def check_fresh(labs: Sequence[Lab], root: Path, frameworks: Iterable[str]) -> int:
    pins = pinned_versions(root)
    stale = {
        lab: reasons for lab in labs if (reasons := stale_reasons(lab, root, pins))
    }
    left = orphans(root, frameworks)
    for lab, reasons in stale.items():
        print(f"stale   {lab.name}")
        for reason in reasons:
            print(f"        {reason}")
    for path in left:
        print(f"orphan  {path}: its lab does not exist. Delete it.")
    print(f"{len(labs) - len(stale)} of {plural(len(labs), 'lab')} up to date.")
    if stale:
        ids = " ".join(dict.fromkeys(lab.id for lab in stale))
        print(f"To fix: .venv/bin/python tools/run_labs.py {ids}")
    return 1 if stale or left else 0


# --- Command line --------------------------------------------------------------------


def indent(text: str) -> str:
    return "\n".join(f"  {line}" for line in text.rstrip().splitlines())


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def parse_shard(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)/(\d+)", text)
    if not match or not 1 <= int(match[1]) <= int(match[2]):
        raise argparse.ArgumentTypeError(f'"{text}" must look like 1/4, up to 4/4')
    return int(match[1]), int(match[2])


def select_labs(labs: Sequence[Lab], wanted: Sequence[str]) -> list[Lab]:
    """Labs by id (04-gradient-descent), number (04), name (pytorch/04) or path."""
    if not wanted:
        return list(labs)
    chosen: set[Lab] = set()
    for text in wanted:
        *folders, stem = text.removesuffix(".py").split("/")
        framework = folders[-1] if folders and folders[-1] in FRAMEWORKS else None
        found = {
            lab
            for lab in labs
            if (lab.id == stem or lab.id.startswith(f"{stem}-"))
            and framework in (None, lab.framework)
        }
        if not found:
            known = ", ".join(dict.fromkeys(lab.id for lab in labs)) or "none"
            raise LabError(f'no lab matches "{text}". Labs here: {known}.')
        chosen |= found
    return [lab for lab in labs if lab in chosen]


def report(outcome: Outcome, show: bool) -> None:
    lab, result = outcome.lab, outcome.result
    if outcome.error:
        print(f"FAILED  {lab.name}\n{indent(outcome.error)}", flush=True)
    else:
        figures = sum(len(region["figures"]) for region in result["regions"].values())
        print(
            f"ok      {lab.name:<44}{result['seconds']:>6.1f} s  "
            f"{plural(figures, 'figure')}, {result['peak_mb']} MB at most",
            flush=True,
        )
    for note in dict.fromkeys(outcome.notes):
        print(f"  note  {note}", flush=True)
    if show and not outcome.error:
        for name, region in result["regions"].items():
            print(f"  --- {name} ({region['seconds']} s)")
            if region["stdout"]:
                print(indent(region["stdout"]))
            for figure in region["figures"]:
                print(f"  [figure {figure['file']}] {figure['alt']}")
        print(flush=True)


def run_all(
    labs: Sequence[Lab], runner: Runner, jobs: int, show: bool
) -> list[Outcome]:
    outcomes = []
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        for done in as_completed([pool.submit(runner.run, lab) for lab in labs]):
            outcomes.append(done.result())
            report(outcomes[-1], show)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        runner.stop()
        raise
    pool.shutdown()
    return outcomes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_labs.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = parser.add_argument
    add("labs", nargs="*", help="04-gradient-descent, 04, pytorch/04 or a path")
    add("--framework", choices=list(FRAMEWORKS), help="default: both")
    add("--smoke", action="store_true", help="short run (sets HODL_SMOKE=1)")
    add("--shard", type=parse_shard, metavar="I/N", help="every Nth lab, from the Ith")
    add("--check-fresh", action="store_true", help="run nothing, compare hashes")
    add("--list", action="store_true", help="print the chosen labs and stop")
    add("--show", action="store_true", help="also print what each region printed")
    add("--out", type=Path, metavar="DIR", help="write here, not to labs/outputs")
    add("--strict", action="store_true", help="notes also make the command fail")
    add("--jobs", type=int, default=2, metavar="N", help="labs at a time (default 2)")
    add("--timeout", type=float, metavar="S", help="stop a lab after this many seconds")
    return parser


def main(argv: Sequence[str] | None = None, root: Path = ROOT, lock=LOCK) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    smoke = args.smoke or os.environ.get("HODL_SMOKE") == "1"
    everything = find_labs(root, args.framework)
    if not everything:
        print("There are no labs in labs/pytorch or labs/tensorflow.", file=sys.stderr)
        return 1
    try:
        labs = select_labs(everything, args.labs)
    except LabError as error:
        parser.error(str(error))
    if args.shard:
        part, parts = args.shard
        labs = labs[part - 1 :: parts]
    if args.list:
        print("\n".join(lab.name for lab in labs))
        return 0
    if not labs and not args.labs:
        # Only lessons that were asked for by name may leave a shard empty.
        print(
            f"Shard {part}/{parts} holds none of the {plural(len(everything), 'lab')}, "
            "so this would check nothing.",
            file=sys.stderr,
        )
        return 1
    if args.check_fresh:
        partial = args.labs or args.shard
        frameworks = [args.framework] if args.framework else list(FRAMEWORKS)
        return check_fresh(labs, root, [] if partial else frameworks)

    out = args.out or (None if smoke else root / "labs" / "outputs")
    limit = args.timeout or 5 * BUDGET["smoke" if smoke else "full"]
    if lock and lock_is_held(lock[0]):
        lock, args.jobs = None, 1
    runner = Runner(root, smoke, limit, lock, out)
    print(
        f"{'Smoke' if smoke else 'Full'} run of {plural(len(labs), 'lab')}.", flush=True
    )
    try:
        outcomes = run_all(labs, runner, max(1, args.jobs), args.show)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130

    failed = sorted(o.lab.name for o in outcomes if o.error)
    noted = sorted(o.lab.name for o in outcomes if o.notes and not o.error)
    print(f"{len(labs) - len(failed)} of {plural(len(labs), 'lab')} ran to the end.")
    if failed:
        print(f"Failed: {', '.join(failed)}")
    if noted:
        print(f"With notes: {', '.join(noted)}")
    return 1 if failed or (args.strict and noted) else 0


def worker_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("framework")
    parser.add_argument("id")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args(argv)
    path = args.root / "labs" / args.framework / f"{args.id}.py"
    lab = Lab(args.framework, args.id, path)
    return run_worker(lab, args.root, args.folder, args.timeout)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.exit(worker_main(sys.argv[2:]))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
