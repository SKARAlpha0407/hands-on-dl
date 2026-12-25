"""
title: Take away the average, without a loop
prompt: Finish `centre_columns`, which subtracts from every column its own average.
    Then finish `centre_rows`, which subtracts from every row its own average. Look at
    the shapes before you subtract.
hint: The averages of the columns have shape (3,), and that lines up with (3, 3) from
    the right. The averages of the rows have shape (3,) as well, but they belong to
    axis 0. `keepdims=True` keeps them as a column, (3, 1).
"""

# --- starter ---
import numpy as np

# Three hikers (rows) and their minutes on three trails (columns).
minutes = np.array(
    [
        [30.0, 50.0, 100.0],
        [40.0, 60.0, 110.0],
        [50.0, 100.0, 120.0],
    ]
)


def centre_columns(table):
    return table  # your code here


def centre_rows(table):
    return table  # your code here


print("averages of the columns:", minutes.mean(axis=0))
print("averages of the rows:   ", minutes.mean(axis=1))
print(centre_columns(minutes))
print(centre_rows(minutes))


# --- solution ---
import numpy as np

# Three hikers (rows) and their minutes on three trails (columns).
minutes = np.array(
    [
        [30.0, 50.0, 100.0],
        [40.0, 60.0, 110.0],
        [50.0, 100.0, 120.0],
    ]
)


def centre_columns(table):
    return table - table.mean(axis=0)


def centre_rows(table):
    return table - table.mean(axis=1, keepdims=True)


print("averages of the columns:", minutes.mean(axis=0))
print("averages of the rows:   ", minutes.mean(axis=1))
print(centre_columns(minutes))
print(centre_rows(minutes))


# --- tests ---
def test_columns_average_zero():
    "After centre_columns, every column has an average of 0"
    result = np.asarray(centre_columns(minutes))
    assert not np.allclose(result, minutes), "The table did not change."
    assert not np.allclose(result, minutes - minutes.mean()), (
        "This subtracts one average of the whole table. Use axis=0 for the columns."
    )
    averages = result.mean(axis=0)
    assert np.allclose(averages, 0), f"The columns average {np.round(averages, 1)}."


def test_first_hiker_by_hand():
    "On the first trail, 30 minutes become 30 - 40 = -10"
    value = np.asarray(centre_columns(minutes))[0, 0]
    assert np.isclose(value, -10), f"It should be -10, but it is {value:.4g}."


def test_rows_average_zero():
    "After centre_rows, every row has an average of 0"
    result = np.asarray(centre_rows(minutes))
    assert not np.allclose(result, minutes), "The table did not change."
    assert not np.allclose(result, minutes - minutes.mean(axis=1)), (
        "No error, but the averages went to the wrong hikers. A shape of (3,) lines up "
        "with the columns. Keep the axis with keepdims=True."
    )
    averages = result.mean(axis=1)
    assert np.allclose(averages, 0), f"The rows average {np.round(averages, 1)}."


def test_other_shapes():
    "Both work for a table of 2 rows and 5 columns"
    wide = np.arange(10.0).reshape(2, 5) ** 2
    assert np.shape(centre_columns(wide)) == (2, 5), "The shape should stay (2, 5)."
    assert np.allclose(centre_columns(wide).mean(axis=0), 0), (
        "The columns of the wider table do not average 0."
    )
    assert np.allclose(centre_rows(wide).mean(axis=1), 0), (
        "The rows of the wider table do not average 0."
    )


def test_input_is_left_alone():
    "The table you pass in keeps its values"
    table = np.arange(6.0).reshape(2, 3)
    centre_columns(table)
    centre_rows(table)
    assert np.allclose(table, np.arange(6.0).reshape(2, 3)), (
        "Your code changed its input. Return a new table instead of using -=."
    )
