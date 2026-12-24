"""Run the cheatsheet, and keep what every snippet printed.

    python labs/cheatsheet/run.py          run it, write outputs/
    python labs/cheatsheet/run.py --check  only compare hashes

The cheatsheet and setup pages read the code from the files here
and what it printed from outputs/. This borrows the runner of the
labs, tools/run_labs.py, so the same rules hold: one process per
framework behind the memory lock, no deprecation warnings, and an
output that is refused as soon as the code changes.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUTPUTS = HERE / "outputs"
sys.path.insert(0, str(ROOT / "tools"))

import run_labs  # noqa: E402

FRAMEWORKS = tuple(run_labs.FRAMEWORKS)
LAB = "00-cheatsheet"
SETUP = "check_setup"


def stage(root: Path) -> None:
    """Lay the files out the way the lab runner expects them."""
    for framework in FRAMEWORKS:
        folder = root / "labs" / framework
        folder.mkdir(parents=True)
        source = HERE / f"cheatsheet_{framework}.py"
        shutil.copy(source, folder / f"{LAB}.py")
    shutil.copy(ROOT / "requirements.txt", root)


def check() -> int:
    """Is every output the output of the code as it is now?"""
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        stage(root)
        for framework in FRAMEWORKS:
            source = OUTPUTS / f"{framework}.json"
            if source.exists():
                target = (
                    root / "labs" / "outputs" / framework
                )
                target.mkdir(parents=True)
                shutil.copy(
                    source, target / f"{LAB}.json"
                )
        code = run_labs.main(["--check-fresh"], root=root)
    raw = (HERE / f"{SETUP}.py").read_bytes()
    kept = (
        run_labs.read_json(OUTPUTS / f"{SETUP}.json")
        or {}
    )
    if kept.get("source_sha256") != run_labs.source_hash(
        raw
    ):
        print(
            f"{SETUP}.py has changed since its output was kept."
        )
        return 1
    return code


def run_cheatsheet(framework: str | None) -> int:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        stage(root)
        only = (
            ["--framework", framework]
            if framework
            else []
        )
        code = run_labs.main(
            ["--strict", *only], root=root
        )
        if code:
            return code
        OUTPUTS.mkdir(exist_ok=True)
        for one in (
            [framework] if framework else FRAMEWORKS
        ):
            made = (
                root
                / "labs"
                / "outputs"
                / one
                / f"{LAB}.json"
            )
            shutil.copy(made, OUTPUTS / f"{one}.json")
            print(
                f"Wrote labs/cheatsheet/outputs/{one}.json"
            )
    return 0


def run_setup() -> int:
    """check_setup.py loads both frameworks in one process."""
    path = HERE / f"{SETUP}.py"
    name, slots = run_labs.LOCK
    lock = [
        str(ROOT / "tools" / "withlock.py"),
        name,
        str(slots),
    ]
    done = subprocess.run(
        [
            sys.executable,
            *lock,
            "--",
            sys.executable,
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    print(done.stdout, end="")
    if done.returncode:
        print(done.stderr, file=sys.stderr)
        return done.returncode
    raw = path.read_bytes()
    kept = {
        "source_sha256": run_labs.source_hash(raw),
        "stdout": done.stdout,
    }
    text = json.dumps(kept, indent=2, ensure_ascii=False)
    target = OUTPUTS / f"{SETUP}.json"
    target.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote labs/cheatsheet/outputs/{SETUP}.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--framework", choices=FRAMEWORKS)
    args = parser.parse_args()
    if args.check:
        return check()
    return run_cheatsheet(args.framework) or run_setup()


if __name__ == "__main__":
    sys.exit(main())
