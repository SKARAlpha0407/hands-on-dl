"""Walk the record backwards, in TensorFlow: our answer."""

import tensorflow as tf

FORWARD = {
    "matmul": lambda a, b: a @ b,
    "add": lambda a, b: a + b,
    "multiply": lambda a, b: a * b,
    "relu": lambda z: tf.nn.relu(z),
    "mean": lambda z: tf.reduce_mean(z),
}


def forward(record, inputs):
    """Run the record and return every value by name. Use it as it is.

    One step of a record looks like this: ("add", ("p1", "b1"), "z1"). It says which
    operation ran, which values it read, and the name of the value that it made.
    """
    values = dict(inputs)
    for op, names, result in record:
        values[result] = FORWARD[op](*(values[name] for name in names))
    return values


def unbroadcast(grad, shape):
    """Add up `grad` until it has `shape`, the shape of a value that was spread out.

    A bias of shape (3,) that was added to 4 rows was used 4 times, so its gradient is
    the sum over those rows. Handle axes that were added in front, as when (3,) is
    spread to (4, 3). Handle axes of length 1 that were stretched, as when (4, 1) is
    spread to (4, 3).
    """
    while len(grad.shape) > len(shape):
        grad = tf.reduce_sum(grad, axis=0)
    for axis, size in enumerate(shape):
        if size == 1:
            grad = tf.reduce_sum(grad, axis=axis, keepdims=True)
    return grad


def local_rule(op, inputs, upstream):
    """Pass the blame back through one operation.

    `inputs` is a list with the tensors that the operation read. `upstream` is the
    gradient of the loss for the result of the operation. Return a tuple with one
    gradient for each input, in the same order, each in the shape of its input.

    The operations: "matmul" (two tables), "add" and "multiply" (entry by entry, either
    input may be spread out), "relu" (slope 0 where the input is 0 or less) and "mean"
    (of all entries). Raise a ValueError for any other name.
    """
    if op == "matmul":
        a, b = inputs
        return upstream @ tf.transpose(b), tf.transpose(a) @ upstream
    if op == "add":
        return tuple(unbroadcast(upstream, value.shape) for value in inputs)
    if op == "multiply":
        a, b = inputs
        return unbroadcast(upstream * b, a.shape), unbroadcast(upstream * a, b.shape)
    if op == "relu":
        (z,) = inputs
        return (upstream * tf.cast(z > 0, z.dtype),)
    if op == "mean":
        (z,) = inputs
        return (upstream * tf.ones_like(z) / z.shape.num_elements(),)
    raise ValueError(f"there is no rule for the operation {op!r}")


def backward(record, values, output):
    """The gradient of `values[output]` for every value, as a dictionary by name.

    `values` is what `forward` returned, and `values[output]` is a single number. Walk
    the record from its last step to its first, and call `local_rule` at most once for
    each step. A value that never reaches the output gets a gradient of zeros in its own
    shape. Do not change `values`.
    """
    grads = {name: tf.zeros_like(value) for name, value in values.items()}
    grads[output] = tf.ones_like(values[output])
    for op, names, result in reversed(record):
        inputs = [values[name] for name in names]
        for name, part in zip(names, local_rule(op, inputs, grads[result])):
            grads[name] = grads[name] + part
    return grads
