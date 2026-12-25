"""tools/run_labs.py, tested with small labs that need only NumPy and Matplotlib."""

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import run_labs
from run_labs import LabError, clean, parse_regions, path_rules, render_terminal

PROJECT = Path(__file__).resolve().parents[2]

GOOD = '''\
# %% [markdown]
# # A lab

# %%
from __future__ import annotations

import os

SMOKE = os.environ.get("HODL_SMOKE") == "1"

# %%
# region data
import numpy as np

x = np.arange(3)
print("x is", x, "smoke" if SMOKE else "full")
# endregion

# %%
# region plot
import matplotlib.pyplot as plt

for scale in (1, 2):
    plt.figure()
    plt.plot(x, scale * x, label="line")
    plt.title(f"Slope {scale}")
    plt.xlabel("x")
    plt.legend()
plt.show()
# endregion

# %%
# region checks
def later(value: NotDefinedAnywhere) -> None:
    """Works only if the __future__ import reaches this region too."""


assert x.sum() == 3
# endregion
'''


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A folder with one good lab for each framework."""
    monkeypatch.delenv("HODL_SMOKE", raising=False)
    for framework in run_labs.FRAMEWORKS:
        write_lab(tmp_path, GOOD, framework=framework)
    return tmp_path


def write_lab(root, source, name="01-first", framework="pytorch"):
    path = root / "labs" / framework / f"{name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def region(code, name="work"):
    checks = "# region checks\nassert True\n# endregion\n"
    return f"import numpy\n# region {name}\n{code}\n# endregion\n{checks}"


def run(root, *arguments, lock=None):
    return run_labs.main(list(arguments), root=root, lock=lock)


def output(root, framework="pytorch", name="01-first"):
    path = root / "labs" / "outputs" / framework / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


# --- Captured output -----------------------------------------------------------------


def test_full_run_captures_text_and_figures_per_region(project, capsys):
    assert run(project) == 0
    data = output(project)
    assert list(data["regions"]) == ["data", "plot", "checks"]
    assert data["regions"]["data"]["stdout"] == "x is [0 1 2] full\n"
    assert data["regions"]["data"]["figures"] == []
    figures = data["regions"]["plot"]["figures"]
    assert [figure["file"] for figure in figures] == ["plot-1.png", "plot-2.png"]
    assert figures[1]["alt"] == "Slope 2. Horizontal axis: x. Legend: line."
    folder = project / "labs/outputs/pytorch/01-first"
    assert (folder / "plot-1.png").read_bytes().startswith(b"\x89PNG")
    assert data["smoke"] is False
    assert data["seconds"] > 0
    assert set(data["versions"]) == {"numpy", "matplotlib"}
    assert run(project, "--check-fresh") == 0
    assert "2 of 2 labs up to date" in capsys.readouterr().out


def test_figures_are_the_same_in_every_run(project):
    run(project, "--framework", "pytorch")
    first = output(project)["regions"]
    run(project, "--framework", "pytorch")
    second = output(project)["regions"]
    assert first["plot"]["figures"] == second["plot"]["figures"]


def test_output_of_child_processes_is_captured_in_order(tmp_path):
    code = 'import os\nprint("before")\nos.system("echo child")\nprint("after")'
    write_lab(tmp_path, region(code))
    assert run(tmp_path) == 0
    assert output(tmp_path)["regions"]["work"]["stdout"] == "before\nchild\nafter\n"


def test_output_has_no_trace_of_this_computer(tmp_path):
    code = """\
import os, sys, tempfile
print(os.getcwd(), os.path.abspath("data/x.npy"))
print(numpy.__file__)
print(os.path.join(tempfile.mkdtemp(), "model.pt"))
print(os.path.expanduser("~/.keras"), object())
for step in range(3):
    print(f"\\r\\x1b[1mstep {step}\\x1b[0m", end="")
print(" done", hex(255))"""
    write_lab(tmp_path, region(code))
    assert run(tmp_path) == 0
    assert output(tmp_path)["regions"]["work"]["stdout"].splitlines() == [
        ". data/x.npy",
        "site-packages/numpy/__init__.py",
        "<temp>/model.pt",
        "~/.keras <object object at 0x...>",
        "step 2 done 0xff",
    ]


def test_a_lab_runs_as_main(tmp_path):
    code = """\
import pickle, sys
from dataclasses import dataclass

@dataclass
class Point:
    x: int

print(pickle.loads(pickle.dumps(Point(3))), __name__, len(sys.argv))"""
    write_lab(tmp_path, region(code))
    assert run(tmp_path) == 0
    assert output(tmp_path)["regions"]["work"]["stdout"] == "Point(x=3) __main__ 1\n"


# --- Smoke runs ----------------------------------------------------------------------


def test_smoke_run_writes_nothing_and_shows_the_output(project, capsys):
    assert run(project, "01", "--smoke", "--show") == 0
    assert not (project / "labs/outputs").exists()
    shown = capsys.readouterr().out
    assert "x is [0 1 2] smoke" in shown
    assert "[figure plot-1.png] Slope 1." in shown


def test_smoke_run_never_replaces_a_full_run(project, capsys, monkeypatch):
    run(project)
    before = output(project)
    run(project, "--smoke", "--out", str(project / "labs/outputs"))
    assert output(project) == before
    assert "was left alone" in capsys.readouterr().out
    run(project, "--smoke", "--out", str(project / "elsewhere"))
    kept = json.loads((project / "elsewhere/pytorch/01-first.json").read_text())
    assert kept["smoke"] is True


def test_personal_settings_do_not_change_a_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "torch")
    monkeypatch.setenv("COLUMNS", "200")
    code = "import os\nfor k in ('KERAS_BACKEND', 'KERAS_HOME', 'COLUMNS'):\n"
    write_lab(tmp_path, region(f"{code}    print(os.environ.get(k))"))
    assert run(tmp_path) == 0
    text = output(tmp_path)["regions"]["work"]["stdout"]
    assert text == "None\ndata/keras\n80\n"


def test_a_download_in_the_output_is_reported(tmp_path, capsys):
    write_lab(tmp_path, region('print("Downloading data from https://example.org")'))
    assert "printed a download" in notes(tmp_path, capsys)[1]


def test_the_environment_variable_also_means_smoke(project, monkeypatch, capsys):
    monkeypatch.setenv("HODL_SMOKE", "1")
    assert run(project) == 0
    assert "Smoke run of 2 labs" in capsys.readouterr().out
    assert not (project / "labs/outputs").exists()


# --- Failures ------------------------------------------------------------------------


def test_traceback_has_the_real_line_and_no_runner_frames(tmp_path, capsys):
    source = region(
        'def f(a):\n    return a.reshape(5)\nprint("hello")\nf(numpy.ones(3))'
    )
    path = write_lab(tmp_path, source)
    assert run(tmp_path) == 1
    shown = capsys.readouterr().out
    lines = source.splitlines()
    for text in ("return a.reshape(5)", "f(numpy.ones(3))"):
        number = next(i for i, line in enumerate(lines, 1) if line.strip() == text)
        assert f'File "labs/pytorch/{path.name}", line {number}' in shown
        assert text in shown
    assert 'in region "work"' in shown
    assert "hello" in shown
    assert "ValueError: cannot reshape array of size 3 into shape (5,)" in shown
    assert "run_labs.py" not in shown
    assert not (tmp_path / "labs/outputs").exists()


def test_a_failed_run_keeps_the_last_good_output(project):
    run(project)
    before = output(project)
    write_lab(project, GOOD.replace("== 3\n", "== 4\n"))
    assert run(project, "pytorch/01") == 1
    assert output(project) == before


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (region("def f(:"), "SyntaxError"),
        (region("exit()"), "called exit()"),
        (
            region(
                "import matplotlib; matplotlib.use('agg')\nimport matplotlib.pyplot"
            ),
            "agg",
        ),
        ("x = 1\n", 'has no "# region <name>" lines'),
        ("# region a\nx = [\n# endregion\n]\n", "in the middle of the statement"),
        ("# region a\n# only a comment\n# endregion\n", 'region "a" has no code'),
        ("# region a\nprint(1)\n# endregion\n", "imports none of the libraries"),
    ],
)
def test_broken_labs_are_explained(tmp_path, capsys, source, message):
    write_lab(tmp_path, source)
    assert run(tmp_path) == 1
    shown = capsys.readouterr().out
    assert message in shown
    assert 'in region "checks"' not in shown


def test_a_lab_that_hangs_is_stopped_where_it_hangs(tmp_path, capsys):
    write_lab(tmp_path, region("import time\ntime.sleep(60)"))
    started = time.monotonic()
    assert run(tmp_path, "--timeout", "2") == 1
    assert time.monotonic() - started < 20
    shown = capsys.readouterr().out
    assert 'stopped in region "work" after 2 s' in shown
    assert re.search(r'01-first\.py", line 4', shown)


def test_a_killed_lab_is_recognised_through_the_semaphore(tmp_path, capsys):
    code = "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)"
    write_lab(tmp_path, region(code))
    assert run(tmp_path, lock=("pytools-test", 1)) == 1
    assert 'killed in region "work" by SIGKILL' in capsys.readouterr().out


# --- Notes ---------------------------------------------------------------------------


def notes(root, capsys, *arguments):
    code = run(root, *arguments)
    lines = capsys.readouterr().out.splitlines()
    return code, "\n".join(line for line in lines if line.startswith("  note"))


def test_deprecations_are_reported_and_strict_fails(tmp_path, capsys):
    code = """\
import sys, warnings
warnings.warn("use new_name", DeprecationWarning)
warnings.warn("old_name will be removed", UserWarning)
warnings.warn("shapes differ", UserWarning)
print("WARNING:tensorflow: is_gpu_available is deprecated", file=sys.stderr)"""
    write_lab(tmp_path, region(code))
    status, found = notes(tmp_path, capsys)
    assert status == 0
    assert "deprecated: DeprecationWarning at labs/pytorch/01-first.py:4" in found
    assert "deprecated: UserWarning" in found
    assert "UserWarning at labs/pytorch/01-first.py:6: shapes differ" in found
    assert "deprecated: WARNING:tensorflow: is_gpu_available" in found
    assert run(tmp_path, "--strict") == 1


def test_a_slow_lab_is_reported(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(run_labs.BUDGET, "full", 0.05)
    write_lab(tmp_path, region("import time\ntime.sleep(0.2)"))
    status, found = notes(tmp_path, capsys, "--timeout", "30")
    assert status == 0
    assert "over budget" in found


@pytest.mark.parametrize("has_quick_mode", [True, False])
def test_the_quick_limit_is_for_labs_with_a_quick_mode(
    tmp_path, capsys, monkeypatch, has_quick_mode
):
    monkeypatch.setitem(run_labs.BUDGET, "smoke", 0.05)
    mode = 'import os\nos.environ.get("HODL_SMOKE")\n' if has_quick_mode else ""
    write_lab(tmp_path, region(mode + "import time\ntime.sleep(0.2)"))
    assert run(tmp_path, "--smoke", "--timeout", "60") == 0
    assert ("over budget" in capsys.readouterr().out) == has_quick_mode


def test_contract_rules_are_reported(tmp_path, capsys):
    code = "import matplotlib.pyplot as plt\nplt.plot([1])\nplt.show()\nplt.plot([2])"
    source = region(code).replace("region checks", "region end") + "print('loose')\n"
    write_lab(tmp_path, source)
    write_lab(tmp_path, GOOD, framework="tensorflow")
    _status, found = notes(tmp_path, capsys, "--framework", "pytorch")
    for text in (
        'the last region must be "checks"',
        "but the tensorflow lab has data, plot, checks",
        "work-1.png has no title or axis labels",
        "1 figure(s) were drawn without plt.show()",
        "outside every region",
        "it never imports torch",
    ):
        assert text in found


# --- Freshness -----------------------------------------------------------------------


def edit(root, change):
    path = root / "labs/outputs/pytorch/01-first.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    data["output_sha256"] = run_labs.output_hash(data)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    root = tmp_path_factory.mktemp("finished")
    for framework in run_labs.FRAMEWORKS:
        write_lab(root, GOOD, framework=framework)
    run_labs.main([], root=root, lock=None)
    return root


@pytest.fixture
def fresh(finished, tmp_path):
    """A copy of a project whose labs have all been run."""
    return shutil.copytree(finished, tmp_path / "project")


FIGURES = "labs/outputs/pytorch/01-first"
JSON = "labs/outputs/pytorch/01-first.json"
LAB = "labs/pytorch/01-first.py"


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        (lambda r: (r / LAB).write_text(GOOD + "\n# more\n"), "the code has changed"),
        (lambda r: (r / JSON).unlink(), "never been run"),
        (lambda r: (r / JSON).write_text("{"), "not valid JSON"),
        (
            lambda r: (r / JSON).write_text(
                (r / JSON).read_text().replace("full", "best")
            ),
            "changed by something other than this tool",
        ),
        (lambda r: edit(r, lambda d: d.update(smoke=True)), "a smoke run"),
        (lambda r: edit(r, lambda d: d.update(id="02-other")), "belongs to"),
        (lambda r: (r / FIGURES / "plot-1.png").unlink(), "plot-1.png is missing"),
        (
            lambda r: (r / FIGURES / "plot-1.png").write_bytes(b""),
            "not the one that was",
        ),
        (
            lambda r: (r / FIGURES / "old-1.png").write_bytes(b""),
            "not part of the output",
        ),
        (
            lambda r: (r / "requirements.txt").write_text("numpy==1.0.0\n"),
            "and requirements.txt has 1.0.0",
        ),
        (lambda r: (r / "labs/tensorflow/01-first.py").unlink(), "orphan"),
    ],
)
def test_check_fresh_finds(fresh, capsys, spoil, reason):
    assert run(fresh, "--check-fresh") == 0
    spoil(fresh)
    assert run(fresh, "--check-fresh") == 1
    assert reason in capsys.readouterr().out


def test_check_fresh_ignores_line_endings_and_indentation(fresh):
    lab, data = fresh / LAB, fresh / JSON
    lab.write_bytes(lab.read_bytes().replace(b"\n", b"\r\n"))
    data.write_text(json.dumps(json.loads(data.read_text())), encoding="utf-8")
    assert run(fresh, "--check-fresh") == 0


def test_a_new_run_removes_figures_that_are_gone(fresh):
    write_lab(fresh, GOOD.replace("(1, 2)", "(1,)"))
    assert run(fresh, "pytorch/01") == 0
    assert [path.name for path in (fresh / FIGURES).iterdir()] == ["plot-1.png"]
    assert run(fresh, "--check-fresh") == 0


# --- Choosing labs -------------------------------------------------------------------


def names(root, capsys, *arguments):
    assert run(root, "--list", *arguments) == 0
    return capsys.readouterr().out.split()


def test_selection_and_shards(tmp_path, capsys):
    for name in ("01-a", "02-b", "03-c", "04-d", "05-e"):
        for framework in run_labs.FRAMEWORKS:
            write_lab(tmp_path, GOOD, name, framework)
    write_lab(tmp_path, "not a lab", "helpers")
    everything = names(tmp_path, capsys)
    assert len(everything) == 10
    assert names(tmp_path, capsys, "02", "labs/pytorch/04-d.py") == [
        "pytorch/02-b",
        "tensorflow/02-b",
        "pytorch/04-d",
    ]
    assert len(names(tmp_path, capsys, "--framework", "tensorflow")) == 5
    shards = [names(tmp_path, capsys, "--shard", f"{i}/3") for i in (1, 2, 3)]
    assert sorted(sum(shards, [])) == sorted(everything)
    with pytest.raises(SystemExit):
        run(tmp_path, "--list", "09")
    for shard in ("0/3", "4/3", "x"):
        with pytest.raises(SystemExit):
            run(tmp_path, "--list", "--shard", shard)


def test_no_labs_is_not_a_success(tmp_path):
    assert run(tmp_path, "--check-fresh") == 1


def test_an_empty_shard_is_not_a_success_unless_lessons_were_named(tmp_path, capsys):
    write_lab(tmp_path, GOOD, "01-a")
    for mode in ("--smoke", "--check-fresh"):
        assert run(tmp_path, "--shard", "2/3", mode) == 1
        assert "Shard 2/3 holds none of the 1 lab" in capsys.readouterr().err
    assert run(tmp_path, "--shard", "2/3", "--smoke", "01-a") == 0


def test_the_semaphore_is_not_taken_twice():
    code = "import run_labs; print(run_labs.lock_is_held('pytools-test'))"
    command = [sys.executable, "-c", code]
    lock = [sys.executable, "withlock.py", "pytools-test", "1", "--"]
    for prefix, expected in (([], "False"), (lock, "True")):
        done = subprocess.run(
            [*prefix, *command], cwd=PROJECT / "tools", capture_output=True, text=True
        )
        assert done.stdout.strip() == expected, done.stderr


# --- Text ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("plain\n  text\t1\n", "plain\n  text\t1\n"),
        ("10%\r50%\r100%\n", "100%\n"),
        ("long line\rab\n", "abng line\n"),
        ("long line\r\x1b[Kab\n", "ab\n"),
        ("abc\b\bX\n", "aXc\n"),
        ("\x1b[1m\x1b[32mgreen\x1b[0m\n", "green\n"),
        ("one\ntwo\x1b[A\rONE\x1b[B\n", "ONE\ntwo\n"),
        ("a\r\nb\r\n", "a\nb\n"),
        ("x\x1b[2Ky\n", " y\n"),
    ],
)
def test_render_terminal(raw, shown):
    assert render_terminal(raw) == shown


def test_clean_leaves_ordinary_text_alone(tmp_path):
    rules = path_rules(tmp_path / "Hands on DL")
    text = "loss/step 0.5 at 0.1, mask 0xff, a/tmp/b, 3/4, shape (2, 3)\n"
    assert clean(text, rules) == text
    here = tmp_path / "Hands on DL"
    assert clean(f"{here}/data {here} {here}-2\n", rules).startswith("data . ")
    assert (
        clean(f"file://{str(here).replace(' ', '%20')}/a.py", rules) == "file://a.py\n"
    )
    assert clean("/Users/someone/x /home/else/y", rules) == "~/x ~/y\n"
    assert clean(" \n\n", rules) == ""


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("# region a\n# region b\n", 'lab:2: region "b" starts inside region "a"'),
        ("x = 1\n# region a\n", 'lab:2: region "a" is never closed'),
        ("# endregion\n", 'lab:1: "# endregion" without a region'),
        (
            "# region a\n# endregion\n# region a\n",
            'lab:3: there are two regions called "a"',
        ),
        ("# region\n# endregion\n", 'lab:1: "" is not a region name'),
    ],
)
def test_malformed_regions(source, message):
    with pytest.raises(LabError, match=re.escape(message)):
        parse_regions(source, "lab")


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_site_accepts_what_this_tool_writes(fresh):
    """src/lib/labs.ts shows an output only while it belongs to the code on disk."""
    script = """
import { getOutput, outputProblem } from './src/lib/labs.ts';
const [root, regions] = JSON.parse(process.argv[1]);
console.log(JSON.stringify({
  run: getOutput('pytorch', '01-first', root),
  problems: regions.map((name) => outputProblem('pytorch', '01-first', name, root)),
}));"""

    def ask():
        question = json.dumps([str(fresh), ["data", "plot"]])
        command = ["node", "--input-type=module", "-e", script, question]
        done = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    answer = ask()
    assert answer["problems"] == [None, None]
    written = output(fresh)
    assert answer["run"]["source_sha256"] == written["source_sha256"]
    assert answer["run"]["versions"] == written["versions"]
    for name, part in written["regions"].items():
        shown = answer["run"]["regions"][name]
        assert shown["stdout"] == part["stdout"]
        figures = [
            {"file": f["file"], "alt": f["alt"], "textPx": f["text_px"] or None}
            for f in part["figures"]
        ]
        assert shown["figures"] == figures

    (fresh / LAB).write_bytes(GOOD.replace("\n", "\r\n").encode())
    assert ask()["problems"] == [None, None]
    (fresh / LAB).write_text(GOOD.replace("arange(3)", "arange(3.0)"))
    assert "has changed since" in ask()["problems"][0]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_regions_are_read_as_the_site_reads_them():
    """parse_regions() and parseRegions() in src/lib/labs.ts must never disagree."""
    sources = [
        GOOD,
        "# region a-b\nx\n# endregion a-b\n# region c_1  \ny\n#  region d\n# endregion",
        "# regional\n# region a\n # endregion\n# endregion\n",
        "# region a\n# region b\n",
        "# region Big\n",
        "# region a\n",
    ]
    script = """
import { parseRegions } from './src/lib/labs.ts';
const read = (s) => { try { return [...parseRegions(s, 'lab').keys()]; }
  catch (e) { return e.message; } };
console.log(JSON.stringify(JSON.parse(process.argv[1]).map(read)));"""
    done = subprocess.run(
        ["node", "--input-type=module", "-e", script, json.dumps(sources)],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr

    def read(source):
        try:
            return [found.name for found in parse_regions(source, "lab")]
        except LabError as error:
            return str(error)

    assert json.loads(done.stdout) == [read(source) for source in sources]
