"""Turn the labs into notebooks that learners can download or open in Colab.

    python tools/build_notebooks.py                    build what changed
    python tools/build_notebooks.py 04-gradient-descent
    python tools/build_notebooks.py --check            write nothing, fail if stale

labs/<framework>/<id>.py becomes public/notebooks/<framework>/<id>.ipynb: the same code,
without the region markers, after a first cell that installs the course's versions on
Colab. The same lab always gives the same bytes, so a rebuild makes no noise in git.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Sequence
from pathlib import Path

import jupytext
import nbformat
from run_labs import (
    FRAMEWORKS,
    LIBRARIES,
    REGION_END,
    REGION_START,
    ROOT,
    Lab,
    LabError,
    find_labs,
    imported_modules,
    parse_regions,
    pinned_versions,
    plural,
    select_labs,
)

GENERATOR = "tools/build_notebooks.py"

# What a framework needs even when a lab does not import it by name.
NEEDED = {"pytorch": {"torch"}, "tensorflow": {"tensorflow", "keras"}}
# Not in requirements.txt by name, but always installed by a package that is.
BROUGHT_ALONG = {"PIL", "scipy", "IPython"}

SETUP = """\
# On Google Colab, this installs the versions that the course was tested with.
# Anywhere else it does nothing: there, use the course's requirements.txt.
# If Colab asks you to restart the session, do that, and then run every cell again.
import sys

if "google.colab" in sys.modules:
    %pip install --quiet {packages}"""


def requirements(lab: Lab, tree: ast.AST, pins: dict[str, str]) -> list[str]:
    """Pinned packages for what this lab imports, such as "torch==2.16.0"."""
    modules = imported_modules(tree) | NEEDED[lab.framework]
    # torch.onnx.export() loads these two by itself, so a lab never imports them.
    if any(isinstance(n, ast.Attribute) and n.attr == "onnx" for n in ast.walk(tree)):
        modules |= {"onnx", "onnxscript"}
    names = []
    for module in modules - set(sys.stdlib_module_names) - BROUGHT_ALONG:
        package = LIBRARIES.get(module, module).lower().replace("_", "-")
        if package not in pins:
            raise LabError(
                f"{lab.shown}: it imports {module}, which is not in requirements.txt."
            )
        names.append(package)
    order = [*LIBRARIES.values(), *sorted(names)]
    return [f"{name}=={pins[name]}" for name in sorted(names, key=order.index)]


def without_markers(source: str) -> str:
    """The code of a cell without its region lines and the gaps they leave."""
    lines = [
        line
        for line in source.split("\n")
        if not REGION_START.fullmatch(line) and not REGION_END.fullmatch(line)
    ]
    return "\n".join(lines).strip("\n")


def convert(lab: Lab, pins: dict[str, str]) -> str:
    """The text of the notebook for one lab."""
    source = lab.path.read_text(encoding="utf-8")
    parse_regions(source, lab.shown)
    try:
        tree = ast.parse(source, lab.shown)
    except SyntaxError as error:
        raise LabError(f"{lab.shown}:{error.lineno}: {error.msg}") from error

    # Without this option, "# !ls" in a lab would become a live command.
    options = {"extension": ".py", "format_name": "percent", "comment_magics": False}
    setup = SETUP.format(packages=" ".join(requirements(lab, tree, pins)))
    cells = [("code", setup)]
    for cell in jupytext.reads(source, fmt=options).cells:
        text = without_markers(cell.source)
        if not text.strip():
            continue
        if cell.cell_type == "code":
            try:
                ast.parse(text)
            except SyntaxError as error:
                line = text.split("\n")[(error.lineno or 1) - 1]
                raise LabError(
                    f'{lab.shown}: a "# %%" line splits a statement near "{line}", so '
                    "that cell cannot run by itself."
                ) from error
        cells.append((cell.cell_type, text))

    make = {
        "code": nbformat.v4.new_code_cell,
        "markdown": nbformat.v4.new_markdown_cell,
        "raw": nbformat.v4.new_raw_cell,
    }
    notebook = nbformat.v4.new_notebook(
        # nbformat gives every cell a random id. These stay the same in every build.
        cells=[
            make[kind](text, id=f"cell-{number:02d}" if number else "setup")
            for number, (kind, text) in enumerate(cells)
        ],
        metadata={
            "generated_by": GENERATOR,
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    nbformat.validate(notebook)
    return nbformat.writes(notebook).rstrip("\n") + "\n"


def leftovers(folder: Path, labs: Sequence[Lab]) -> list[Path]:
    """Notebooks that this tool built from a lab that no longer exists."""
    known = {lab.name for lab in labs}
    return [
        path
        for framework in FRAMEWORKS
        for path in sorted((folder / framework).glob("*.ipynb"))
        if f"{framework}/{path.stem}" not in known
        and f'"generated_by": "{GENERATOR}"' in path.read_text(encoding="utf-8")
    ]


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        prog="build_notebooks.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("labs", nargs="*", help="04-gradient-descent, 04 or pytorch/04")
    parser.add_argument("--framework", choices=list(FRAMEWORKS), help="default: both")
    parser.add_argument("--check", action="store_true", help="write nothing")
    args = parser.parse_args(argv)

    everything = find_labs(root)
    chosen = find_labs(root, args.framework)
    if not chosen:
        print("There are no labs to convert.", file=sys.stderr)
        return 1
    try:
        labs = select_labs(chosen, args.labs)
    except LabError as error:
        parser.error(str(error))

    folder = root / "public" / "notebooks"
    pins = pinned_versions(root)
    broken = changed = 0
    for lab in labs:
        path = folder / lab.framework / f"{lab.id}.ipynb"
        try:
            text = convert(lab, pins)
        except LabError as error:
            print(f"FAILED  {error}")
            broken += 1
            continue
        # Bytes, so that Windows does not turn line endings into something else.
        if path.exists() and path.read_bytes() == text.encode():
            continue
        changed += 1
        state = "stale" if path.exists() else "missing"
        print(f"{state if args.check else 'built':<8}{path.relative_to(root)}")
        if not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())

    old = [] if args.labs else leftovers(folder, everything)
    for path in old:
        print(f"{'orphan' if args.check else 'removed':<8}{path.relative_to(root)}")
        if not args.check:
            path.unlink()

    print(
        f"{len(labs) - changed - broken} of {plural(len(labs), 'notebook')} unchanged."
    )
    if args.check and (changed or old):
        print("To fix: .venv/bin/python tools/build_notebooks.py")
        return 1
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
