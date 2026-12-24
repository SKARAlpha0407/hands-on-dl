"""Prove that the in-browser exercises in labs/browser/ work.

    python tools/check_browser_exercises.py                        all of them
    python tools/check_browser_exercises.py 04-gradient-descent    one lesson
    python tools/check_browser_exercises.py labs/browser/04-gradient-descent/slope.py

For an exercise: the solution passes every test, and the starter runs without an error
but fails at least one test. For a demo: the code runs without an error. Both use only
NumPy, Matplotlib and the standard library, and finish within the time limit.

The code runs in this computer's Python, through the src/lib/pyodide/harness.py that the
browser uses too. The browser has a newer Python (3.14) and an older Matplotlib (3.10).
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "src" / "lib" / "pyodide" / "harness.py"
LIMIT = 3.0  # seconds, from docs/CONTRACT.md
GIVE_UP = 30.0  # seconds for one file, start-up included

LESSON_ID = re.compile(r"\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*")
EXERCISE_NAME = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
LIBRARIES = {"numpy", "matplotlib"}
# Part of the standard library, but missing or useless inside a browser.
NOT_IN_BROWSER = {
    "multiprocessing",
    "subprocess",
    "threading",
    "concurrent",
    "socket",
    "urllib",
    "http",
    "tkinter",
    "curses",
    "readline",
    "sqlite3",
    "ssl",
}


class FormatError(Exception):
    """The file does not follow the exercise format in docs/CONTRACT.md."""


# --- The file format -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Exercise:
    title: str
    prompt: str
    hint: str | None
    starter: str
    solution: str | None
    tests: str | None


KEYS = ("title", "prompt", "hint")
SECTIONS = ("starter", "solution", "tests")
# JavaScript and Python disagree about what counts as white space, so it is spelled out.
SPACE = " \t\n\f\v"
HEADER = re.compile(r"[ \t\n\f\v]*(\"\"\"|''')(.*?)\1", re.DOTALL)
MARKER = re.compile(r"# ---[ \t\f\v]*(.*?)[ \t\f\v]*---[ \t\f\v]*")


def parse_exercise(source: str) -> Exercise:
    """The same rules as parseExercise() in src/lib/exercise.ts."""
    text = source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    header = HEADER.match(text)
    if not header:
        raise FormatError(
            'it must start with a docstring that has "title:" and "prompt:" lines.'
        )
    meta = parse_header(header[2])

    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text[header.end() :].split("\n"):
        if marker := MARKER.fullmatch(line):
            name = marker[1]
            if name not in SECTIONS:
                raise FormatError(
                    f'unknown section "{name}". Use {", ".join(SECTIONS)}.'
                )
            if name in sections:
                raise FormatError(f'there are two "{name}" sections.')
            if any(SECTIONS.index(s) > SECTIONS.index(name) for s in sections):
                raise FormatError(
                    f'the "{name}" section is out of order. Use {", ".join(SECTIONS)}.'
                )
            current = sections[name] = []
        elif current is not None:
            current.append(line)
        elif line.strip(SPACE):
            raise FormatError(
                f'"{line.strip(SPACE)}" comes before the "# --- starter ---" line.'
            )

    bodies: dict[str, str | None] = dict.fromkeys(SECTIONS)
    for name, lines in sections.items():
        code = re.sub(r"\A(?:[ \t]*\n)+", "", "\n".join(lines)).rstrip(SPACE)
        if not code:
            raise FormatError(f'the "{name}" section is empty.')
        bodies[name] = f"{code}\n"
    if not bodies["starter"]:
        raise FormatError('there is no "# --- starter ---" section.')
    if bodies["tests"] and not bodies["solution"]:
        raise FormatError("it has tests but no solution.")
    if bodies["solution"] and not bodies["tests"]:
        raise FormatError("it has a solution but no tests.")
    if bodies["tests"] and not re.search(
        r"^def test_\w+\([ \t\n\f\v]*\)", bodies["tests"], re.MULTILINE | re.ASCII
    ):
        raise FormatError('the tests section has no "def test_...():" function.')
    for key in ("title", "prompt"):
        if key not in meta:
            raise FormatError(f'the docstring has no "{key}:" line.')
    return Exercise(meta["title"], meta["prompt"], meta.get("hint"), **bodies)


def parse_header(text: str) -> dict[str, str]:
    """`key: value` lines. A line without a known key continues the value above it."""
    meta: dict[str, str] = {}
    key = None
    for line in filter(None, (raw.strip(SPACE) for raw in text.split("\n"))):
        match = re.fullmatch(r"([a-z]+):[ \t\f\v]*(.*)", line)
        if match and match[1] in KEYS:
            key = match[1]
            if key in meta:
                raise FormatError(f'the docstring has two "{key}:" lines.')
            meta[key] = match[2]
        elif key:
            meta[key] = f"{meta[key]} {line}".strip(SPACE)
        else:
            raise FormatError(
                f'the docstring must start with "title:", but starts with "{line}".'
            )
    for name, value in meta.items():
        if not value:
            raise FormatError(f'"{name}:" is empty.')
    return meta


def forbidden_imports(code: str, section: str) -> list[str]:
    problems = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "."]
        else:
            continue
        for name in names:
            module = name.split(".")[0]
            if module in LIBRARIES:
                continue
            if module not in sys.stdlib_module_names:
                problems.append(
                    f"the {section} imports {module or 'a local file'}. Exercises may "
                    "use NumPy, Matplotlib and the standard library."
                )
            elif module in NOT_IN_BROWSER:
                problems.append(
                    f"the {section} imports {module}, which does not work in a browser."
                )
    return problems


# --- Running one file, in a process of its own ---------------------------------------


def run_worker(path: Path) -> None:
    """Run every part of one exercise and print what happened as JSON."""
    spec = importlib.util.spec_from_file_location("harness", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    for name in harness.DESKTOP_ONLY:
        sys.modules[name] = None  # not importable, as in the browser
    harness.prepare()
    exercise = parse_exercise(path.read_text(encoding="utf-8"))

    def run(code: str, tests: str | None) -> dict:
        events: list[list] = []

        def emit(kind, value, *rest):
            is_text = isinstance(value, str)
            events.append([kind, value if is_text else "", *rest[2:]])

        # A busy computer can make one run slow, so a slow one gets a second chance.
        for _attempt in range(2):
            events.clear()
            started = time.perf_counter()
            result = json.loads(harness.run(code, tests, emit))
            result["wall"] = time.perf_counter() - started
            if result["wall"] <= LIMIT:
                break
        result["stdout"] = "".join(e[1] for e in events if e[0] == "stdout")
        result["stderr"] = "".join(e[1] for e in events if e[0] == "stderr")
        result["figures"] = [e[2] for e in events if e[0] == "figure"]
        return result

    runs = {"starter": run(exercise.starter, exercise.tests)}
    if exercise.solution:
        runs["solution"] = run(exercise.solution, exercise.tests)
    print(json.dumps(runs))


@dataclasses.dataclass
class Report:
    path: Path
    kind: str = "exercise"
    problems: list[str] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)
    summary: str = ""


def check(path: Path) -> Report:
    report = Report(path)
    try:
        exercise = parse_exercise(path.read_text(encoding="utf-8"))
        for section in SECTIONS:
            code = getattr(exercise, section)
            if code:
                report.problems += forbidden_imports(code, section)
    except FormatError as error:
        report.problems.append(str(error))
    except SyntaxError as error:
        line = (error.text or "").strip()
        report.problems.append(
            f"the {section} is not valid Python: {error.msg}: {line}"
        )
    if not LESSON_ID.fullmatch(path.parent.name):
        report.problems.append(f'"{path.parent.name}" is not a lesson id.')
    if not EXERCISE_NAME.fullmatch(path.stem):
        report.problems.append(f'"{path.stem}" is not an exercise name: use a-z, 0-9.')
    if report.problems:
        return report
    report.kind = "exercise" if exercise.tests else "demo"

    # Files that an exercise writes land in a folder that disappears.
    with tempfile.TemporaryDirectory(prefix="hodl-exercise-") as folder:
        try:
            process = subprocess.run(
                [sys.executable, __file__, "--worker", str(path.resolve())],
                cwd=folder,
                env={**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "1"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=GIVE_UP,
            )
        except subprocess.TimeoutExpired:
            report.problems.append(
                f"it was still running after {GIVE_UP:g} s. Is there an endless loop?"
            )
            return report
    if process.returncode:
        tail = "\n".join(process.stderr.splitlines()[-15:])
        report.problems.append(f"it stopped Python itself:\n{tail}")
        return report
    judge(exercise, json.loads(process.stdout.splitlines()[-1]), report)
    return report


def judge(exercise: Exercise, runs: dict[str, dict], report: Report) -> None:
    """Compare what happened with what the contract asks for."""
    for name, run in runs.items():
        if run["error"]:
            report.problems.append(f"the {name} crashes:\n{run['error']['trace']}")
        elif run["limit"]:
            report.problems.append(
                f"the {name} prints or draws more than a page can show"
            )
        if run["wall"] > LIMIT:
            report.problems.append(
                f"the {name} took {run['wall']:.1f} s, and the limit is {LIMIT:g} s"
            )
        if run["stderr"].strip():
            report.notes.append(f"the {name} shows a warning:\n{run['stderr'].strip()}")
        if any("It has no title or axis labels" in alt for alt in run["figures"]):
            report.notes.append(f"the {name} draws a figure without a title or labels")
    slowest = max(run["wall"] for run in runs.values())
    report.summary = f"{slowest:.2f} s"

    if not exercise.tests:
        run = runs["starter"]
        if not run["stdout"].strip() and not run["figures"] and not report.problems:
            report.notes.append("the demo prints nothing and draws nothing")
        return

    results = runs["solution"]["tests"] or []
    for test in results:
        if not test["passed"]:
            trace = test["error"]["trace"]
            message = test["error"]["message"]
            report.problems.append(
                f'the solution fails "{test["label"]}": {message}\n{trace}'
            )
    started = runs["starter"]["tests"] or []
    failed = [test for test in started if not test["passed"]]
    if started and not failed:
        report.problems.append(
            "the starter already passes every test, so there is nothing to do"
        )
    for test in failed:
        if test["error"]["type"] != "AssertionError":
            report.notes.append(
                f'with the starter, "{test["label"]}" ends in a '
                f"{test['error']['type']}, not in an assert that says what is missing"
            )
    names = [node.name for node in ast.parse(exercise.tests).body if is_test(node)]
    if len(names) != len(set(names)):
        report.problems.append(
            "two tests have the same name, so one of them never runs"
        )
    report.summary = (
        f"{len(results)} tests, the starter fails {len(failed)}, {report.summary}"
    )


def is_test(node: ast.stmt) -> bool:
    return isinstance(node, ast.FunctionDef) and node.name.startswith("test_")


# --- Command line --------------------------------------------------------------------


def select(root: Path, wanted: Sequence[str]) -> list[Path]:
    base = root / "labs" / "browser"
    every = sorted(base.glob("*/*.py"))
    if not wanted:
        return every
    chosen: set[Path] = set()
    for text in wanted:
        name = text.removesuffix(".py").removeprefix("labs/browser/").rstrip("/")
        found = {
            path
            for path in every
            if name
            in (
                path.parent.name,
                path.parent.name[:2],
                f"{path.parent.name}/{path.stem}",
            )
            or path.resolve() == Path(text).resolve()
        }
        if not found:
            raise FormatError(f'no exercise matches "{text}" in labs/browser.')
        chosen |= found
    return sorted(chosen)


def indent(text: str) -> str:
    return text.rstrip().replace("\n", "\n          ")


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        prog="check_browser_exercises.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = parser.add_argument
    add(
        "exercises",
        nargs="*",
        help="a lesson id, 04, 04-gradient-descent/slope, a path",
    )
    add("--strict", action="store_true", help="notes also make the command fail")
    add("--jobs", type=int, default=4, metavar="N", help="files at a time (default 4)")
    args = parser.parse_args(argv)
    try:
        paths = select(root, args.exercises)
    except FormatError as error:
        parser.error(str(error))
    if not paths:
        print("There are no exercises in labs/browser.", file=sys.stderr)
        return 1

    failed = noted = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for report in pool.map(check, paths):
            name = f"{report.path.parent.name}/{report.path.stem}"
            state = "FAILED" if report.problems else "ok"
            print(f"{state:<8}{name:<44}{report.kind}  {report.summary}".rstrip())
            for problem in report.problems:
                print(f"  wrong   {indent(problem)}")
            for note in report.notes:
                print(f"  note    {indent(note)}")
            failed += bool(report.problems)
            noted += bool(report.notes and not report.problems)
    print(
        f"{len(paths) - failed} of {len(paths)} files are correct, {noted} with notes."
    )
    return 1 if failed or (args.strict and noted) else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run_worker(Path(sys.argv[2]))
    else:
        sys.exit(main())
