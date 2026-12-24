"""Gives every assignment test the `impl` fixture: the learner's file, as a module.

pytest assignments/04-gradient-descent --framework pytorch               your code
pytest assignments/04-gradient-descent --framework pytorch --solution    our answer
pytest assignments --framework pytorch --check-starters                  for CI
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import pytest

FRAMEWORKS = {"pytorch": "PyTorch", "tensorflow": "TensorFlow"}
LIMIT = 30  # seconds for one assignment, from docs/CONTRACT.md
STATE = pytest.StashKey[dict]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("assignments", "Hands on DL assignments")
    group.addoption(
        "--framework",
        choices=list(FRAMEWORKS),
        help="which version of your code to test",
    )
    group.addoption(
        "--solution",
        action="store_true",
        help="test the finished solution, not your starter file",
    )
    group.addoption(
        "--check-starters",
        action="store_true",
        help="for authors: pass when every starter loads, and fails helpfully",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.stash[STATE] = {
        "unfinished": {},  # test id -> the friendly message
        "crashed": {},  # test id -> an error that does not explain itself
        "unloadable": set(),
        "seconds": defaultdict(float),
        "outcomes": defaultdict(list),
        "shown": set(),
    }
    if config.getoption("framework") == "tensorflow":
        # Set before the first import, or TensorFlow fills the screen at start-up.
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    if config.getoption("solution") and config.getoption("check_starters"):
        raise pytest.UsageError("Use --solution or --check-starters, not both.")
    uses_impl = any("impl" in getattr(item, "fixturenames", ()) for item in items)
    if uses_impl and not config.getoption("framework"):
        raise pytest.UsageError(
            "Say which version of your code to test: add --framework pytorch or "
            "--framework tensorflow."
        )


def code_file(folder: Path, config: pytest.Config) -> Path:
    kind = "solution" if config.getoption("solution") else "starter"
    return folder / f"{kind}_{config.getoption('framework')}.py"


def shown(path: Path, config: pytest.Config) -> str:
    try:
        return path.relative_to(config.rootpath).as_posix()
    except ValueError:
        return str(path)


@pytest.fixture(scope="module")
def impl(request: pytest.FixtureRequest):
    """The module under test: starter_<framework>.py, or solution_ with --solution."""
    config = request.config
    path = code_file(request.path.parent, config)
    name = shown(path, config)
    if not path.exists():
        pytest.fail(f"{name} does not exist.", pytrace=False)

    lesson = re.sub(r"\W", "_", path.parent.name)
    module_name = f"assignment_{lesson}_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses and pickle look it up here
    try:
        spec.loader.exec_module(module)
    except BaseException as error:
        sys.modules.pop(module_name, None)
        if isinstance(error, KeyboardInterrupt):
            raise
        config.stash[STATE]["unloadable"].add(name)
        pytest.fail(explain_import(error, path, name, config), pytrace=False)
    yield module
    sys.modules.pop(module_name, None)


def explain_import(error: BaseException, path: Path, name: str, config) -> str:
    """Why the learner's file could not even be loaded."""
    framework = FRAMEWORKS[config.getoption("framework")]
    if isinstance(error, ModuleNotFoundError):
        return (
            f"{name} needs the package {error.name!r}, which is not installed here.\n"
            f"Install everything for {framework} with: pip install -r requirements.txt"
        )
    if isinstance(error, NotImplementedError):
        return (
            f"{name} raises NotImplementedError while it loads, outside any function.\n"
            "Finish that line first: nothing can be tested before the file loads."
        )
    frames = error.__traceback__
    while frames and Path(frames.tb_frame.f_code.co_filename) != path:
        frames = frames.tb_next
    details = "".join(traceback.format_exception(type(error), error, frames))
    return f"{name} could not be loaded, so nothing was tested.\n\n{details.rstrip()}"


# --- Friendly messages ---------------------------------------------------------------


def explain_unfinished(error: BaseException, path: Path, config) -> str | None:
    """A message for a `raise NotImplementedError` in the learner's own file."""
    frames = [
        frame
        for frame in traceback.extract_tb(error.__traceback__)
        if Path(frame.filename) == path
    ]
    # Raised by a library that the learner called: a real problem, so show it in full.
    if not frames or not (frames[-1].line or "").startswith("raise"):
        return None
    frame = frames[-1]
    name = f"{frame.name}() in {shown(path, config)}, line {frame.lineno}"
    advice = written_advice(path, frame.lineno) or str(error).strip()
    return f"Not written yet: {name}." + (f"\nWhat to do: {advice}" if advice else "")


def written_advice(path: Path, line: int) -> str | None:
    """The text in `raise NotImplementedError("...")`. Keras wraps it in its own."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Raise) and node.lineno == line:
            arguments = getattr(node.exc, "args", [])
            if arguments and isinstance(arguments[0], ast.Constant):
                return str(arguments[0].value).strip()
    return None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    report = yield
    if "impl" not in getattr(item, "fixturenames", ()):
        return report
    config, state = item.config, item.config.stash[STATE]
    lesson = item.path.parent.name
    state["seconds"][lesson] += call.duration
    if report.when == "call" or report.failed:
        state["outcomes"][lesson].append(report.outcome)
    if not report.failed:
        return report

    error = call.excinfo.value
    helpful = isinstance(error, AssertionError | pytest.fail.Exception)
    if isinstance(error, NotImplementedError):
        path = code_file(item.path.parent, config)
        if message := explain_unfinished(error, path, config):
            state["unfinished"][item.nodeid] = report.longrepr = message
            helpful = "What to do:" in message
    if not helpful:
        state["crashed"][item.nodeid] = f"{type(error).__name__}: {error}".strip(": ")
    elif config.getoption("check_starters"):
        # An unfinished starter is meant to fail, so do not paint the screen red.
        report.outcome, report.wasxfail = "skipped", "not finished yet"

    # When a file does not load, every test in it has the same thing to say.
    if report.when == "setup" and (
        item.nodeid in state["unfinished"] or isinstance(error, pytest.fail.Exception)
    ):
        message = state["unfinished"].get(item.nodeid, str(error))
        repeated = message in state["shown"]
        report.longrepr = "The same problem as above." if repeated else message
        state["shown"].add(message)
    return report


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    state = config.stash[STATE]
    write = terminalreporter.write_line
    unfinished = state["unfinished"]
    if unfinished and not config.getoption("check_starters"):
        total = sum(len(outcomes) for outcomes in state["outcomes"].values())
        terminalreporter.section("what is left to do")
        write(
            f"{len(unfinished)} of {total} tests are waiting for code that you write."
        )
        for message in dict.fromkeys(unfinished.values()):
            write(f"- {message.splitlines()[0].removeprefix('Not written yet: ')}")
        write("Fill in the first one and run the same command again.")
    for lesson, seconds in state["seconds"].items():
        if seconds > LIMIT:
            write(
                f"{lesson} took {seconds:.0f} s. The limit is {LIMIT} s.", yellow=True
            )
    if config.getoption("check_starters") and not config.option.collectonly:
        problems = starter_problems(state)
        terminalreporter.section("starters")
        for problem in problems:
            write(problem, red=True)
        write(f"Starters checked: {len(state['outcomes'])}. Problems: {len(problems)}.")


def starter_problems(state: dict) -> list[str]:
    """What is wrong with the starters, seen by someone who has not begun yet."""
    problems = [f"{name} does not load" for name in sorted(state["unloadable"])]
    for lesson, outcomes in state["outcomes"].items():
        if "failed" not in outcomes:
            problems.append(f"{lesson}: the starter passes every test")
    for test, error in state["crashed"].items():
        problems.append(f"{test}: it ends in an unexplained {error}")
    if not state["outcomes"]:
        problems.append("no test uses the impl fixture")
    return problems


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    ran = exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED)
    if ran and session.config.getoption("check_starters"):
        failed = bool(starter_problems(session.config.stash[STATE]))
        session.exitstatus = pytest.ExitCode(int(failed))
