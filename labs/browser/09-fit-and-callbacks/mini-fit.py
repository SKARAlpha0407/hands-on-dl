"""
title: A fit of your own
prompt: Finish `fit`. Run one epoch at a time and keep each loss. After each epoch
    call every hook with the epoch number (from 0) and the loss. If any hook returns
    True, stop after that epoch.
hint: Ask all hooks first, then decide: `answers = [hook(epoch, loss) for hook in
    hooks]`, then `if any(answers): break`.
"""


# --- starter ---
def fit(run_epoch, epochs, hooks=()):
    losses = []
    for epoch in range(epochs):
        losses.append(run_epoch())
        pass  # your code here: call the hooks, and stop if one asks
    return losses


fake = iter([9.0, 5.0, 3.0, 2.0, 1.5])  # stands in for real training


def report(epoch, loss):
    print(f"epoch {epoch}: loss {loss}")


def good_enough(epoch, loss):
    return loss < 4


print(fit(lambda: next(fake), 5, [report, good_enough]))


# --- solution ---
def fit(run_epoch, epochs, hooks=()):
    losses = []
    for epoch in range(epochs):
        losses.append(run_epoch())
        answers = [hook(epoch, losses[-1]) for hook in hooks]
        if any(answers):
            break
    return losses


fake = iter([9.0, 5.0, 3.0, 2.0, 1.5])  # stands in for real training


def report(epoch, loss):
    print(f"epoch {epoch}: loss {loss}")


def good_enough(epoch, loss):
    return loss < 4


print(fit(lambda: next(fake), 5, [report, good_enough]))


# --- tests ---
def run(values):
    it = iter(values)
    return lambda: next(it)


def test_hooks_are_called():
    "Every hook hears about every epoch"
    seen = []
    fit(run([3.0, 2.0]), 2, [lambda e, x: seen.append((e, x))])
    assert seen == [(0, 3.0), (1, 2.0)], "Call each hook with (epoch, loss)."


def test_stops():
    "A hook that returns True ends the run"
    got = fit(run([3.0, 2.0, 1.0]), 3, [lambda e, x: e == 1])
    assert got == [3.0, 2.0], "Stop after the epoch in which a hook returned True."


def test_no_early_break():
    "A later hook still hears about the last epoch"
    seen = []
    fit(run([3.0, 2.0]), 2, [lambda e, x: True, lambda e, x: seen.append(e)])
    assert seen == [0], "Call every hook first, then decide whether to stop."


def test_no_hooks():
    "Without hooks, every epoch runs"
    assert fit(run([3.0, 2.0, 1.0]), 3) == [3.0, 2.0, 1.0], "Return all the losses."
