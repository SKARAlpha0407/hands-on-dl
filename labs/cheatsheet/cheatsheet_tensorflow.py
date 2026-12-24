# %% [markdown]
# # The TensorFlow half of the cheatsheet
# Every block between "region" and "endregion" is on the
# cheatsheet page, next to its twin in cheatsheet_pytorch.py.
# After a change, run labs/cheatsheet/run.py.

# %%
import os

os.environ.setdefault(
    "TF_CPP_MIN_LOG_LEVEL", "2"
)  # fewer start-up messages

# %%
# region imports
import keras
import numpy as np
import tensorflow as tf
from keras import layers

print(tf.__version__, keras.__version__)
# endregion

# %%
import tempfile

os.chdir(
    tempfile.mkdtemp()
)  # the files saved below go here

# %%
# region seed
# Python, NumPy and TensorFlow in one call
keras.utils.set_random_seed(0)

print(tf.random.uniform((2,)))
# endregion

# %%
# region device
print(len(tf.config.list_physical_devices("GPU")), "GPUs")

# TensorFlow uses a GPU by itself when it finds one.
layer = layers.Dense(1)
batch = tf.zeros((2, 4))
print(layer(batch).shape)
# endregion

# %%
# region create
x = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
zeros = tf.zeros((2, 3))
steps = tf.range(0, 10, 2)

print(x.shape, x.dtype)
print(steps)
# endregion

# %%
# region reshape
x = tf.reshape(tf.range(6.0), (2, 3))

print(tf.reshape(x, [-1]).shape)  # flatten
print(tf.expand_dims(x, 0).shape)  # add an axis
print(tf.transpose(x).shape)  # reverse the axes
print(tf.concat([x, x], axis=0).shape)  # join rows
# endregion

# %%
# region reduce
x = tf.constant([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])

print(tf.reduce_sum(x, axis=0))  # one number per column
print(tf.reduce_mean(x, axis=1, keepdims=True).shape)
print(tf.argmax(x, axis=1))  # position of the largest
# endregion

# %%
# region convert
array = np.array([1, 2, 3])  # int64
x = tf.cast(array, tf.float32)

print(x.dtype)
print(x.numpy())
print(float(tf.reduce_sum(x)))  # one plain Python number
# endregion

# %%
# region gradient
w = tf.Variable(3.0)
with (
    tf.GradientTape() as tape
):  # records what you compute
    loss = (w - 1) ** 2

print(tape.gradient(loss, w))
# A fresh value every time: nothing to clear.
# endregion

# %%
# region sequential
model = keras.Sequential(
    [
        keras.Input((4,)),  # inputs, without the batch
        layers.Dense(16, activation="relu"),
        layers.Dense(3),  # raw scores for 3 classes
    ]
)

print(model(tf.zeros((2, 4))).shape)
print(model.count_params())
# endregion


# %%
# region model-class
class Net(keras.Model):
    def __init__(self, hidden=16):
        super().__init__()  # must come first
        self.hidden = layers.Dense(
            hidden, activation="relu"
        )
        self.out = layers.Dense(3)

    def call(self, x):
        return self.out(self.hidden(x))


model = Net()
print(model(tf.zeros((2, 4))).shape)
# endregion

# %%
# region batches
rng = np.random.default_rng(0)
features = rng.normal(size=(600, 4)).astype("float32")
labels = features[:, :3].argmax(axis=1)  # 0, 1 or 2

data = tf.data.Dataset.from_tensor_slices(
    (features, labels)
)
loader = (
    data.shuffle(600).batch(32).prefetch(tf.data.AUTOTUNE)
)

xb, yb = next(iter(loader))
print(xb.shape, yb.dtype, len(loader))
# endregion

# %%
# region loss-classes
scores = tf.constant([[2.0, 0.0, -1.0]])
answer = tf.constant([0])  # class numbers

# Say from_logits=True, or raw scores are read as chances.
loss_fn = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True
)
print(round(float(loss_fn(answer, scores)), 4))
# endregion

# %%
# region loss-yes-no
score = tf.constant([1.5, -0.5])
answer = tf.constant([1.0, 0.0])

loss_fn = keras.losses.BinaryCrossentropy(
    from_logits=True
)
print(round(float(loss_fn(answer, score)), 4))
# endregion

# %%
# region loss-number
prediction = tf.constant([2.0, 4.0])
answer = tf.constant([3.0, 2.0])

print(keras.losses.MeanSquaredError()(answer, prediction))
print(
    keras.losses.MeanAbsoluteError()(answer, prediction)
)
# endregion

# %%
# region train
keras.utils.set_random_seed(0)
model = keras.Sequential(
    [
        keras.Input((4,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(3),
    ]
)
model.compile(
    optimizer=keras.optimizers.Adam(0.01),
    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=["accuracy"],
)

history = model.fit(features, labels, epochs=5, verbose=0)
for epoch, loss in enumerate(history.history["loss"]):
    print(epoch + 1, round(loss, 3))  # epoch average
# endregion

# %%
# region evaluate
test_x = rng.normal(size=(200, 4)).astype("float32")
test_y = test_x[:, :3].argmax(axis=1)

# Dropout and batch norm switch over by themselves.
result = model.evaluate(
    test_x, test_y, verbose=0, return_dict=True
)

print(f"{result['accuracy']:.2f}")
# endregion

# %%
# region predict
chances = keras.ops.softmax(
    model.predict(test_x[:1], verbose=0)
)

print(
    float(tf.reduce_sum(chances)) > 0.999
)  # add up to 1
print(
    tf.argmax(chances, axis=1).shape
)  # one class per row
# endregion

# %%
# region dropout
keras.utils.set_random_seed(0)
drop = layers.Dropout(0.5)

print(drop(tf.ones((1, 6)), training=True).numpy())
print(
    drop(tf.ones((1, 6))).numpy()
)  # not training: untouched
# endregion

# %%
# region weight-decay
optimizer = keras.optimizers.AdamW(
    learning_rate=1e-3, weight_decay=0.01
)

print(optimizer.weight_decay)
# endregion

# %%
# region schedule
schedule = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.1, decay_steps=100
)
optimizer = keras.optimizers.SGD(schedule)

# Counts batches, not epochs. No call in your loop.
print(round(float(schedule(50)), 3))
# endregion

# %%
# region clip
a, b = keras.Variable([0.0]), keras.Variable([0.0])

# clipnorm, without "global_", clips each tensor by itself.
optimizer = keras.optimizers.SGD(1.0, global_clipnorm=1.0)
optimizer.apply_gradients(
    [(tf.constant([3.0]), a), (tf.constant([4.0]), b)]
)
print(a.numpy(), b.numpy())  # length 5 became length 1
# endregion

# %%
# region early-stopping
stopper = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
)
history = model.fit(
    features,
    labels,
    validation_split=0.2,
    epochs=200,
    callbacks=[stopper],
    verbose=0,
)

print(len(history.history["loss"]) < 200)  # stopped early
# endregion

# %%
# region convolution
images = tf.zeros((2, 32, 32, 3))  # batch, h, w, channels

conv = layers.Conv2D(
    8, 3, padding="same", activation="relu"
)
pool = layers.MaxPooling2D(2)
print(pool(conv(images)).shape)
# endregion

# %%
# region embedding
words = tf.constant(
    [[1, 2, 3], [4, 5, 0]]
)  # 0 is padding

embed = layers.Embedding(input_dim=10, output_dim=8)
print(embed(words).shape)  # batch, words, features
# endregion

# %%
# region lstm
sequence = tf.zeros((2, 5, 8))  # batch, steps, features

lstm = layers.LSTM(
    16, return_sequences=True, return_state=True
)
every_step, last, cell = lstm(sequence)
print(every_step.shape, last.shape)
# endregion

# %%
# region attention
tokens = tf.random.normal((1, 4, 8))

attention = layers.MultiHeadAttention(
    num_heads=2, key_dim=4
)
out, weights = attention(
    tokens,
    tokens,
    use_causal_mask=True,
    return_attention_scores=True,
)  # in attention_mask, True means may look
print(
    out.shape, float(tf.reduce_sum(weights[0, 0, 0, 1:]))
)
# endregion

# %%
# region save
model.save("model.keras")  # layers, weights, optimiser

copy = keras.models.load_model("model.keras")

print(np.array_equal(copy(test_x), model(test_x)))
# endregion

# %%
# region freeze
model.layers[0].trainable = False

# Compile again, or fit keeps training the frozen layer.
model.compile(optimizer="adam", loss=model.loss)
print(
    sum(
        int(np.prod(v.shape))
        for v in model.trainable_variables
    )
)
# endregion

# %%
# region defaults
import inspect


def default(function, name):
    return (
        inspect.signature(function)
        .parameters[name]
        .default
    )


dense = layers.Dense(4)
dense.build((None, 4))
print("Whole numbers:", tf.constant([1]).dtype.name)
layout = keras.config.image_data_format()
print("Image layout:", layout.replace("_", " "))
bias = dense.bias.numpy()
print(
    "Starting bias:", "random" if bias.any() else "zeros"
)
run = model.fit(
    np.zeros((320, 4)), np.zeros(320), verbose=0
)
print("Batch size:", 320 // run.params["steps"])
print(
    "Shuffling:",
    "on" if default(model.fit, "shuffle") else "off",
)
print(
    "Batch norm momentum:",
    layers.BatchNormalization().momentum,
)
print(
    "Layer norm epsilon:",
    layers.LayerNormalization().epsilon,
)
print(
    "SGD learning rate:",
    default(keras.optimizers.SGD, "learning_rate"),
)
print(
    "Adam epsilon:",
    default(keras.optimizers.Adam, "epsilon"),
)
print(
    "AdamW weight decay:",
    default(keras.optimizers.AdamW, "weight_decay"),
)
print(
    "LeakyReLU slope:",
    round(layers.LeakyReLU().negative_slope, 3),
)
sizes = layers.LSTM(1)(tf.zeros((1, 3, 1))).shape
print("LSTM returns:", {2: "the last step"}[len(sizes)])
spread = tf.math.reduce_std([1.0, 2.0, 3.0, 4.0])
print(
    "Standard deviation of 1, 2, 3, 4:", f"{spread:.3f}"
)
# endregion

# %%
# region checks
assert result["accuracy"] > 0.85
assert np.allclose(
    [a.numpy()[0], b.numpy()[0]], [-0.6, -0.8]
)
# endregion
