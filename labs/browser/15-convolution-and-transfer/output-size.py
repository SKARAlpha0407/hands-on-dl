"""
title: Output size and receptive field
prompt: For each layer `(k, p, s)`, update the width with floor((n + 2p - k) / s) +
    1. The receptive field starts at 1 and grows by (k - 1) times the jump, where
    the jump starts at 1 and is multiplied by s after each layer. Return both.
hint: Update the field with the old jump first, then multiply the jump by the
    stride. `//` rounds down.
"""


# --- starter ---
def output_and_field(n, layers):
    field, jump = 1, 1
    for k, p, s in layers:
        pass  # your code here: update n, field and jump
    return n, field


layers = [(3, 1, 1), (2, 0, 2), (3, 1, 1), (2, 0, 2)]  # (size k, padding p, stride s)
print(output_and_field(20, layers))


# --- solution ---
def output_and_field(n, layers):
    field, jump = 1, 1
    for k, p, s in layers:
        n = (n + 2 * p - k) // s + 1
        field = field + (k - 1) * jump
        jump = jump * s
    return n, field


layers = [(3, 1, 1), (2, 0, 2), (3, 1, 1), (2, 0, 2)]  # (size k, padding p, stride s)
print(output_and_field(20, layers))


# --- tests ---
def test_one_layer():
    "A 3 by 3 filter without padding takes 5 to 3"
    n, field = output_and_field(5, [(3, 0, 1)])
    assert n == 3, f"(5 + 0 - 3) // 1 + 1 is 3, not {n}. Update n in the loop."
    assert field == 3, f"One 3 by 3 filter sees 3 cells across, not {field}."


def test_rounding_down():
    "A position that does not fit is dropped"
    n = output_and_field(6, [(3, 0, 2)])[0]
    assert n == 2, f"(6 - 3) // 2 + 1 is 2, not {n}. Round down, then add 1."


def test_the_jump_makes_later_layers_see_more():
    "After pooling, a filter covers twice as many input cells"
    n, field = output_and_field(20, [(3, 1, 1), (2, 0, 2), (3, 1, 1), (2, 0, 2)])
    assert n == 5, f"The width goes 20, 20, 10, 10, 5, not {n}."
    assert field == 10, f"Field 3, 4, 8, 10. You got {field}: use the old jump first."
