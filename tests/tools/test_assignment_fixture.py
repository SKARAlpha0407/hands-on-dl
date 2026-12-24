"""assignments/conftest.py, tested by running pytest on small assignments."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CONFTEST = Path(__file__).resolve().parents[2] / "assignments" / "conftest.py"
UNFINISHED = """\
def double(x):
    raise NotImplementedError("Return two times x.")


def triple(x):
    raise NotImplementedError


def library():
    return int.from_bytes(None)
"""
FINISHED = """\
from dataclasses import dataclass


@dataclass
class Box:
    x: int = 1


def double(x):
    return 2 * x
"""
TESTS = '''\
def test_double(impl):
    """Doubles a number."""
    assert impl.double(2) == 4
'''


@pytest.fixture
def assignments(tmp_path):
    folder = tmp_path / "assignments"
    folder.mkdir()
    shutil.copy(CONFTEST, folder)
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\naddopts = ["--import-mode=importlib"]\n'
    )
    return folder


def add(assignments, starter, tests=TESTS, name="01-first"):
    folder = assignments / name
    folder.mkdir()
    (folder / "starter_pytorch.py").write_text(starter)
    (folder / "solution_pytorch.py").write_text(FINISHED)
    (folder / "test_assignment.py").write_text(tests)


def run(assignments, *arguments, target="assignments"):
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", target, *arguments],
        cwd=assignments.parent,
        env={**os.environ, "COLUMNS": "100"},
        capture_output=True,
        text=True,
    )
    return done.returncode, done.stdout + done.stderr


def test_unfinished_starter_says_what_to_write(assignments):
    add(assignments, UNFINISHED)
    code, shown = run(
        assignments, "--framework", "pytorch", target="assignments/01-first"
    )
    assert code == 1
    assert (
        "Not written yet: double() in assignments/01-first/starter_pytorch.py, line 2."
        "\nWhat to do: Return two times x."
    ) in shown
    assert "1 of 1 tests are waiting for code that you write." in shown
    assert "Traceback" not in shown
    assert "raise NotImplementedError" not in shown


def test_solution_passes_and_one_file_can_hold_many_assignments(assignments):
    add(assignments, UNFINISHED)
    add(assignments, UNFINISHED, name="02-second")
    code, shown = run(assignments, "--framework", "pytorch", "--solution")
    assert code == 0, shown
    assert "2 passed" in shown
    assert "left to do" not in shown


def test_a_framework_is_required(assignments):
    add(assignments, FINISHED)
    code, shown = run(assignments)
    assert code == 4
    assert "add --framework pytorch or --framework tensorflow" in shown


def test_a_missing_file_is_named(assignments):
    add(assignments, FINISHED)
    code, shown = run(assignments, "--framework", "tensorflow")
    assert code == 1
    assert "assignments/01-first/starter_tensorflow.py does not exist." in shown


@pytest.mark.parametrize(
    ("starter", "message"),
    [
        ("def f(:\n", "SyntaxError"),
        ("x = 1\ny = x + z\n", 'starter_pytorch.py", line 2'),
        ("import not_installed_here\n", "needs the package 'not_installed_here'"),
        ("raise NotImplementedError\n", "while it loads"),
        ("exit()\n", "SystemExit"),
    ],
)
def test_a_file_that_does_not_load(assignments, starter, message):
    add(assignments, starter, TESTS + "\n\ndef test_again(impl):\n    pass\n")
    code, shown = run(assignments, "--framework", "pytorch")
    assert code == 1
    assert message in shown
    assert "importlib" not in shown
    assert "The same problem as above." in shown
    code, shown = run(assignments, "--framework", "pytorch", "--check-starters")
    assert code == 1
    assert "starter_pytorch.py does not load" in shown


def test_an_error_inside_a_library_is_shown_in_full(assignments):
    add(assignments, UNFINISHED, "def test_library(impl):\n    impl.library()\n")
    _code, shown = run(assignments, "--framework", "pytorch")
    assert "TypeError" in shown
    assert "return int.from_bytes(None)" in shown


@pytest.mark.parametrize(
    ("starter", "tests", "problem"),
    [
        (UNFINISHED, TESTS, None),
        ("def double(x):\n    return 0\n", TESTS, None),
        (FINISHED, TESTS, "01-first: the starter passes every test"),
        (UNFINISHED, TESTS.replace("double(2)", "triple(2)"), "NotImplementedError"),
        ("def double(x):\n    pass\n", TESTS.replace(" ==", " + 1 =="), "TypeError"),
    ],
)
def test_check_starters(assignments, starter, tests, problem):
    add(assignments, starter, tests)
    code, shown = run(assignments, "--framework", "pytorch", "--check-starters")
    if problem is None:
        assert code == 0, shown
        assert "Problems: 0." in shown
    else:
        assert code == 1
        assert problem in shown
