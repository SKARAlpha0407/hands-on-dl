"""tools/build_notebooks.py"""

import ast
import json

import build_notebooks
import nbformat
import pytest

LAB = """\
# %% [markdown]
# # A lab
# With $a < b$ and `code`.

# %%
import os

# %%
# region data
import numpy as np
from PIL import Image

# !ls
x = np.arange(3)

# %%
print(x)
# endregion

# %%
# region checks
assert x.sum() == 3
# endregion
"""
REQUIREMENTS = (
    "# pins\ntorch==2.16.0\ntensorflow==2.22.1\nkeras==3.16.0\nnumpy==2.4.6\n"
    "scikit-learn==1.9.1\n"
)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "requirements.txt").write_text(REQUIREMENTS)
    for framework in ("pytorch", "tensorflow"):
        folder = tmp_path / "labs" / framework
        folder.mkdir(parents=True)
        (folder / "01-first.py").write_text(LAB)
    return tmp_path


def build(root, *arguments):
    return build_notebooks.main(list(arguments), root=root)


def notebook(root, framework="pytorch"):
    return root / "public" / "notebooks" / framework / "01-first.ipynb"


def test_notebook_has_the_code_without_the_markers(project):
    assert build(project) == 0
    book = nbformat.read(notebook(project), as_version=4)
    nbformat.validate(book)
    kinds = [cell.cell_type for cell in book.cells]
    assert kinds == ["code", "markdown", "code", "code", "code", "code"]
    assert book.cells[1].source == "# A lab\nWith $a < b$ and `code`."
    # A comment stays a comment: the notebook runs what the lab ran.
    assert book.cells[3].source == (
        "import numpy as np\nfrom PIL import Image\n\n# !ls\nx = np.arange(3)"
    )
    assert book.cells[4].source == "print(x)"
    assert not any("region" in cell.source for cell in book.cells)
    assert all(not cell.get("outputs") for cell in book.cells)


@pytest.mark.parametrize(
    ("framework", "packages"),
    [
        ("pytorch", "torch==2.16.0 numpy==2.4.6"),
        ("tensorflow", "tensorflow==2.22.1 keras==3.16.0 numpy==2.4.6"),
    ],
)
def test_first_cell_installs_only_on_colab(project, framework, packages):
    build(project)
    first = nbformat.read(notebook(project, framework), as_version=4).cells[0]
    lines = first.source.splitlines()
    assert lines[-2:] == [
        'if "google.colab" in sys.modules:',
        f"    %pip install --quiet {packages}",
    ]
    ast.parse("\n".join([*lines[:-1], "    pass"]))


def test_the_onnx_exporter_brings_what_it_needs(project):
    pins = project / "requirements.txt"
    pins.write_text(REQUIREMENTS + "onnx==1.24.0\nonnxscript==0.7.2\n")
    lab = project / "labs" / "pytorch" / "01-first.py"
    lab.write_text(LAB.replace("print(x)", "print(x, torch.onnx.export)"))
    build(project)
    first = nbformat.read(notebook(project), as_version=4).cells[0].source
    assert first.endswith(
        "torch==2.16.0 numpy==2.4.6 onnx==1.24.0 onnxscript==0.7.2"
    ), first
    others = nbformat.read(notebook(project, "tensorflow"), as_version=4).cells[0]
    assert "onnx" not in others.source


def test_rebuilds_are_identical(project, capsys):
    build(project)
    first = notebook(project).read_bytes()
    ids = [cell["id"] for cell in json.loads(first)["cells"]]
    assert ids == ["setup", "cell-01", "cell-02", "cell-03", "cell-04", "cell-05"]
    notebook(project).unlink()
    build(project)
    assert notebook(project).read_bytes() == first
    capsys.readouterr()
    build(project)
    assert capsys.readouterr().out == "2 of 2 notebooks unchanged.\n"


def test_check_finds_missing_stale_and_orphaned_notebooks(project, capsys):
    assert build(project, "--check") == 1
    assert "missing public/notebooks/pytorch/01-first.ipynb" in capsys.readouterr().out
    assert not notebook(project).exists()
    build(project)
    assert build(project, "--check") == 0

    lab = project / "labs/pytorch/01-first.py"
    lab.write_text(LAB + "# %%\nprint('more')\n")
    capsys.readouterr()
    assert build(project, "--check") == 1
    assert "stale   public/notebooks/pytorch" in capsys.readouterr().out

    lab.unlink()
    other = notebook(project).with_name("02-handmade.ipynb")
    other.write_text("{}")
    assert build(project, "--check") == 1
    assert "orphan  public/notebooks/pytorch/01-first" in capsys.readouterr().out
    assert build(project) == 0
    assert not notebook(project).exists()
    assert other.exists(), "only notebooks built by the tool may be removed"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (LAB.replace("import os", "import pandas"), "imports pandas, which is not in"),
        (
            LAB.replace("print(x)", "for i in x:\n# %%\n    print(i)"),
            "splits a statement",
        ),
        (LAB.replace("import os", "import os os"), "01-first.py:6"),
        (LAB.replace("# region checks", "# region data"), "two regions called"),
    ],
)
def test_labs_that_cannot_become_notebooks(project, capsys, source, message):
    (project / "labs/pytorch/01-first.py").write_text(source)
    assert build(project) == 1
    assert message in capsys.readouterr().out
    assert notebook(project, "tensorflow").exists()
