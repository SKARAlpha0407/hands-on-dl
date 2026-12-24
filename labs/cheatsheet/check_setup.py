"""Is this computer ready for the course?

    python check_setup.py

Looks up the versions, then lets PyTorch and TensorFlow each take
one step of gradient descent. The answer is known in advance: from
w = 3, a step of 0.1 on (w - 1) ** 2 lowers the loss from 4 to 2.56.
"""

import importlib.metadata
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

WANTED = {
    "numpy": "2.4.6",
    "torch": "2.16.0",
    "tensorflow": "2.22.1",
}
NAMES = {"numpy": "NumPy", "torch": "PyTorch"}
NAMES["tensorflow"] = "TensorFlow"


def numpy_works():
    import numpy as np

    return bool(
        np.isclose((np.arange(3) @ np.arange(3)), 5)
    )


def torch_works():
    import torch

    w = torch.tensor(3.0, requires_grad=True)
    ((w - 1) ** 2).backward()
    return (
        abs((w - 0.1 * w.grad - 1).item() ** 2 - 2.56)
        < 1e-4
    )


def tensorflow_works():
    import tensorflow as tf

    w = tf.Variable(3.0)
    with tf.GradientTape() as tape:
        loss = (w - 1) ** 2
    w.assign_sub(0.1 * tape.gradient(loss, w))
    return abs(float((w - 1) ** 2) - 2.56) < 1e-4


CHECKS = {"numpy": numpy_works, "torch": torch_works}
CHECKS["tensorflow"] = tensorflow_works


def report(package):
    """One line about a package, and whether it is usable."""
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        command = f"python -m pip install {package}=={WANTED[package]}"
        return f"missing. Run: {command}", False
    try:
        right = CHECKS[package]()
    except Exception as error:
        return (
            f"{version}, but it does not start: {error}",
            False,
        )
    if not right:
        return (
            f"{version}, but its answer is wrong",
            False,
        )
    note = "ok"
    if version.split("+")[0] != WANTED[package]:
        note = f"ok, although the course was run with {WANTED[package]}"
    return f"{version}  {note}", True


def main():
    python = ".".join(map(str, sys.version_info[:3]))
    good = sys.version_info[:2] == (3, 11)
    note = (
        "ok"
        if good
        else "the course was run with Python 3.11"
    )
    print(f"{'Python':<11} {python}  {note}")

    ready = {}
    for package in WANTED:
        text, ready[package] = report(package)
        print(f"{NAMES[package]:<11} {text}")

    if all(ready.values()):
        print(
            "Everything works. Lesson 0 is waiting for you."
        )
    elif ready["numpy"] and (
        ready["torch"] or ready["tensorflow"]
    ):
        print(
            "One framework works, which is enough to start."
        )
    else:
        print(
            "Not ready yet. Fix the lines above, then run this again."
        )
    return 0 if all(ready.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
