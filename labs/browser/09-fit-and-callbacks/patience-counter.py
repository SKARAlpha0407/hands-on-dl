"""
title: Count your patience
prompt: Finish `update`. An epoch improves if its loss is below `best - min_delta`.
    Then keep the loss and the epoch, and start the count again. Otherwise count one
    more. Return True when the count reaches `patience`.
hint: Compare with `self.best - self.min_delta`. Reset `self.waited` to 0 on an
    improvement, and add 1 otherwise.
"""


# --- starter ---
class Patience:
    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch = float("inf"), None
        self.waited, self.epoch = 0, -1

    def update(self, loss):
        self.epoch += 1
        return False  # your code here


watch = Patience(patience=2)
for loss in [0.9, 0.6, 0.7, 0.65, 0.4]:
    stop = watch.update(loss)
    print(loss, "stop" if stop else "go on")
    if stop:
        break
print("best:", watch.best, "in epoch", watch.best_epoch)


# --- solution ---
class Patience:
    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_epoch = float("inf"), None
        self.waited, self.epoch = 0, -1

    def update(self, loss):
        self.epoch += 1
        if loss < self.best - self.min_delta:
            self.best, self.best_epoch, self.waited = loss, self.epoch, 0
        else:
            self.waited += 1
        return self.waited >= self.patience


watch = Patience(patience=2)
for loss in [0.9, 0.6, 0.7, 0.65, 0.4]:
    stop = watch.update(loss)
    print(loss, "stop" if stop else "go on")
    if stop:
        break
print("best:", watch.best, "in epoch", watch.best_epoch)


# --- tests ---
def feed(watch, losses):
    for i, loss in enumerate(losses):
        if watch.update(loss):
            return i


def test_stops_in_time():
    "It stops after `patience` epochs without improvement"
    got = feed(Patience(2), [0.9, 0.6, 0.7, 0.65, 0.4])
    assert got is not None, "It never stopped. Count the epochs without improvement."
    assert got == 3, f"Expected to stop at epoch 3, not {got}."


def test_count_starts_again():
    "An improvement starts the count again"
    assert feed(Patience(2), [5, 6, 4, 5, 3, 4]) is None, "Reset the count to 0."


def test_remembers_the_best():
    "The best loss and its epoch are kept"
    w = Patience(3)
    feed(w, [0.9, 0.5, 0.8])
    assert (w.best, w.best_epoch) == (0.5, 1), "Keep best and best_epoch."


def test_min_delta():
    "A tiny gain does not count"
    assert feed(Patience(2, 0.1), [1.0, 0.95, 0.92]) == 2, (
        "Improve means: loss < best - min_delta."
    )


def test_a_tie_is_no_gain():
    "The same loss again is not an improvement"
    assert feed(Patience(2), [1.0, 1.0, 1.0]) == 2, "Use <, not <=."
