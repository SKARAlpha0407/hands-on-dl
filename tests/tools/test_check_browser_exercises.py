"""tools/check_browser_exercises.py"""

import dataclasses
import json
import random
import shutil
import subprocess
from pathlib import Path

import check_browser_exercises as tool
import pytest

PROJECT = Path(__file__).resolve().parents[2]
HEAD = '"""\ntitle: Double\nprompt: Finish `double`.\nhint: Times two.\n"""\n'
STARTER = "# --- starter ---\nimport numpy as np\n\n\ndef double(x):\n    return x\n"
SOLUTION = (
    "# --- solution ---\nimport numpy as np\n\n\ndef double(x):\n    return 2 * x\n"
)
TESTS = (
    "# --- tests ---\ndef test_two():\n"
    '    "Two becomes four"\n    assert double(np.array(2)) == 4, "expected 4"\n'
)
EXERCISE = HEAD + STARTER + SOLUTION + TESTS
DEMO = (
    HEAD + "# --- starter ---\nimport matplotlib.pyplot as plt\n\n"
    'plt.plot([1, 2])\nplt.title("Line")\nplt.show()\n'
)


def check(root, source, name="double"):
    path = root / "labs" / "browser" / "01-first" / f"{name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return tool.check(path)


def test_a_correct_exercise_and_demo_pass(tmp_path, capsys):
    report = check(tmp_path, EXERCISE)
    assert (report.kind, report.problems, report.notes) == ("exercise", [], [])
    report = check(tmp_path, DEMO, "line")
    assert (report.kind, report.problems, report.notes) == ("demo", [], [])
    assert tool.main([], root=tmp_path) == 0
    assert "2 of 2 files are correct" in capsys.readouterr().out
    assert tool.main(["01-first/line"], root=tmp_path) == 0
    assert "1 of 1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        tool.main(["02"], root=tmp_path)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (EXERCISE.replace("2 * x", "3 * x"), 'solution fails "Two becomes four"'),
        (EXERCISE.replace("return x\n", "return x + x\n"), "already passes every test"),
        (EXERCISE.replace("return x\n", "return x\n\n\n1 / 0\n"), "starter crashes"),
        (EXERCISE.replace("import numpy as np", "import torch", 1), "imports torch"),
        (
            EXERCISE.replace("import numpy as np", "import sklearn", 1),
            "imports sklearn",
        ),
        (
            EXERCISE.replace("import numpy as np", "import socket", 1),
            "work in a browser",
        ),
        (EXERCISE.replace("return x\n", "return x)\n"), "starter is not valid Python"),
        (HEAD + STARTER + TESTS, "tests but no solution"),
        (DEMO + "while True:\n    print(1)\n", "more than a page can show"),
        (DEMO + "import os\nos._exit(3)\n", "stopped Python itself"),
    ],
)
def test_problems_are_found(tmp_path, source, message):
    report = check(tmp_path, source)
    assert message in "\n".join(report.problems)
    assert tool.main([], root=tmp_path) == 1


def test_slow_and_endless_code(tmp_path, monkeypatch):
    slow = DEMO + "import time\ntime.sleep(3.2)\n"
    assert "the limit is 3 s" in check(tmp_path, slow).problems[0]
    monkeypatch.setattr(tool, "GIVE_UP", 2.0)
    endless = check(tmp_path, DEMO + "while True:\n    pass\n")
    assert "endless loop" in endless.problems[0]


@pytest.mark.parametrize(
    ("source", "note"),
    [
        (DEMO.replace('plt.title("Line")\n', ""), "without a title"),
        (HEAD + "# --- starter ---\nx = 1\n", "prints nothing"),
        (
            HEAD + "# --- starter ---\nimport numpy as np\nnp.log(0)\n",
            "shows a warning",
        ),
        (EXERCISE.replace("return x\n", "return None + x\n"), "ends in a TypeError"),
    ],
)
def test_notes_only_fail_in_strict_mode(tmp_path, source, note):
    report = check(tmp_path, source)
    assert not report.problems
    assert note in "\n".join(report.notes)
    assert tool.main([], root=tmp_path) == 0
    assert tool.main(["--strict"], root=tmp_path) == 1


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_files_are_read_as_the_site_reads_them():
    """parse_exercise() must agree with parseExercise() in src/lib/exercise.ts."""
    sources = [
        EXERCISE,
        DEMO,
        EXERCISE.replace("\n", "\r\n"),
        EXERCISE.replace("Finish `double`.", "Finish\n  it: now."),
        "x = 1\n",
        STARTER,
        HEAD,
        HEAD + "y = 1\n" + STARTER,
        HEAD + STARTER + STARTER,
        HEAD + SOLUTION + STARTER + TESTS,
        HEAD + STARTER + SOLUTION,
        HEAD + STARTER + TESTS,
        HEAD + STARTER + SOLUTION + "# --- tests ---\nassert True\n",
        HEAD + "# --- startr ---\nx = 1\n",
        HEAD + "# --- starter ---\n\n",
        HEAD.replace("title: Double\n", "") + STARTER,
        HEAD.replace("prompt: Finish `double`.\n", "") + STARTER,
        HEAD.replace("title: Double", "title:") + STARTER,
        HEAD.replace("hint:", "title:") + STARTER,
        HEAD.replace("title:", "Title:") + STARTER,
    ]
    # And files with lines lost, doubled, moved and damaged, the same ones every time.
    chance = random.Random(0)
    damage = [
        "",
        " ",
        "\t",
        "# ---",
        "# --- tests ---",
        "hint: x",
        '"""',
        "\ufeff",
        "é:",
    ]
    for _ in range(1000):
        lines = EXERCISE.split("\n")
        for _ in range(chance.randint(1, 3)):
            place = chance.randrange(len(lines))
            line = lines.pop(place)
            change = chance.randrange(4)
            if change == 1:
                lines[place:place] = [line, line]
            elif change == 2:
                lines.insert(chance.randrange(len(lines) + 1), line)
            elif change == 3:
                cut = chance.randint(0, len(line))
                lines.insert(place, line[:cut] + chance.choice(damage) + line[cut:])
        sources.append("\n".join(lines))
    names = ["mse", "mean-squared", "a_b", "a--b", "-a", "Mse", "a b", "é", "a1", "a\n"]
    script = """
import { readFileSync } from 'node:fs';
import { EXERCISE_NAME, parseExercise } from './src/lib/exercise.ts';
const [sources, names] = JSON.parse(readFileSync(0, 'utf8'));
const read = (s) => { try { return parseExercise(s, 'x'); }
  catch (e) { return e.message; } };
console.log(JSON.stringify({
  read: sources.map(read), names: names.map((name) => EXERCISE_NAME.test(name)),
}));"""
    done = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps([sources, names]),  # too long for an argument
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr

    def read(source):
        try:
            return dataclasses.asdict(tool.parse_exercise(source))
        except tool.FormatError as error:
            return f"x: {error}"

    site = json.loads(done.stdout)
    for source, expected in zip(sources, site["read"], strict=True):
        assert read(source) == expected, source
    # Most of the damage must be of the kind that is noticed, or this proves little.
    assert sum(isinstance(result, str) for result in site["read"]) > 200
    assert [bool(tool.EXERCISE_NAME.fullmatch(name)) for name in names] == site["names"]
