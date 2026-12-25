"""
title: Count the parameters
prompt: Finish `count_parameters` for any list of layer sizes. The list `[2, 16, 2]`
    means 2 inputs, 16 hidden units and 2 scores. Before you run it, guess how many
    `[64, 32, 10]` has. That is the network that read digits in lesson 0.
hint: Go through the neighbours in the list, such as 2 and 16, then 16 and 2. Each pair
    is one layer. Every unit in it has one weight for each input, and one bias.
"""


# --- starter ---
def count_parameters(sizes):
    total = 0
    # your code here: add up the weights and the biases of every layer
    return total


for sizes in ([2, 2], [2, 16, 2], [2, 16, 16, 16, 2], [64, 32, 10]):
    print(sizes, "->", count_parameters(sizes))


# --- solution ---
def count_parameters(sizes):
    total = 0
    for inputs, units in zip(sizes[:-1], sizes[1:]):
        total += inputs * units + units  # weights, then one bias for each unit
    return total


for sizes in ([2, 2], [2, 16, 2], [2, 16, 16, 16, 2], [64, 32, 10]):
    print(sizes, "->", count_parameters(sizes))


# --- tests ---
def test_a_single_layer():
    "[2, 2] has 4 weights and 2 biases"
    found = count_parameters([2, 2])
    assert found != 0, "The total is still 0. Add up inputs times units for each layer."
    assert found != 4, "4 is the number of weights. Each unit has a bias as well."
    assert found != 8, "Only units have a bias. The inputs do not, so 2 of them, not 4."
    assert found == 6, f"4 weights and 2 biases make 6, not {found}."


def test_one_hidden_layer():
    "[2, 16, 2] has 82"
    found = count_parameters([2, 16, 2])
    assert found != 48, (
        "48 is the first layer alone. Go on to the last size in the list."
    )
    assert found == 82, f"48 in the first layer and 34 in the second, not {found}."


def test_many_layers():
    "It works for a list of any length"
    found = count_parameters([2, 16, 16, 16, 2])
    assert found == 626, f"The stack of four layers in the lab has 626, not {found}."


def test_the_digit_network():
    "[64, 32, 10] has 2,410"
    found = count_parameters([64, 32, 10])
    assert found == 2410, (
        f"2,080 in the first layer and 330 in the second, not {found}."
    )
