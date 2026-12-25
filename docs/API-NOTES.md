# API notes: what is true in the versions we installed

For lesson and lab writers. Everything here was run on 23 and 24 December 2026, except the few lines that say *not run*.
`tools/check_api_notes.py` runs it again, here and in CI. Versions: Python
3.11, **torch 2.16.0, torchvision 0.29.2, tensorflow 2.22.1, keras 3.16.0, numpy 2.4.6**, on an Apple M2 (macOS). If your memory
disagrees with this file, run the snippet before you trust your memory.

How to read it:

- Every block marked `pt` or `tf` was executed with all warnings switched on, and raised none. The comment after a
  `print` is the real output; `# ->` on the next line means the same. Text after ` -- ` is my note, not output. `...` means
  "shortened", and ` ; ` separates the outputs of a loop.
- Blocks inside one numbered section build on each other. All of them start from the two setup blocks in section 1.
- Blocks marked `tf-warns` run, and Keras prints the warning that follows them.

Sections: 1 setup, 2 tensors, 3 gradients, 4 models, 5 data, 6 training loops, 7 metrics, 8 optimisers, 9 initialisers,
10 normalisation and dropout, 11 convolutions, 12 pretrained models, 13 embeddings and RNNs, 14 attention masks,
15 mixed precision, 16 compiling, 17 saving, 18 exporting, 19 quantisation, 20 seeds, 21 Apple GPU,
22 silent differences, 23 old code, 24 errors, 25 sources.

## 0. Read this first

**Things people remember wrongly**

1. `torch.jit.script`, `torch.jit.trace`, `torch.jit.save` and `torch.jit.load` are **gone** in 2.16. They raise
   `AttributeError`. Use `torch.compile` for speed and `torch.export` to save a graph.
2. `torch.load` defaults to `weights_only=True`. It loads a `state_dict`, and refuses a whole pickled model.
3. Boolean attention masks mean **opposite things**, even inside PyTorch. `nn.MultiheadAttention`: `True` = blocked.
   `F.scaled_dot_product_attention` and Keras: `True` = may attend. See section 14.
4. PyTorch losses take `(prediction, target)`. Keras losses take `(target, prediction)`.
5. In Keras, `Adam(weight_decay=...)` is already AdamW. In PyTorch it is the older L2 kind. See section 8.
6. Batch norm `momentum` means opposite things. PyTorch `0.1` equals Keras `0.9`, and the Keras default is `0.99`.
7. `tf.keras` **is** Keras 3. Write `import keras`, not `from tensorflow.keras import ...`.
8. `model.save("folder")` and `save_format=` raise errors in Keras 3. Save to `model.keras`; use `model.export()` for
   SavedModel and LiteRT.
9. The new `torch.onnx.export` needs the `onnxscript` package and writes **two** files, `model.onnx` and `model.onnx.data`.
   `tf.lite.Interpreter` is deprecated in favour of the `ai-edge-litert` package. Both packages are in `requirements.txt`.
10. `torch.ao.quantization` is deprecated in favour of `torchao`, which is not installed.
11. Keras recurrent layers do not pass a padding mask on. In 3.16, a **second** LSTM after `Embedding(mask_zero=True)`
    reads the padding as if it were data, and you get a warning, not an error. See section 13.
12. `model.fit(tf_dataset)` warns every time unless you add `shuffle=False`.
13. torchvision's own image reading (`torchvision.io.read_image`, `decode_image`) is deprecated since 0.29. Open images
    with Pillow and convert with `v2.ToImage()`.

**What cannot run in this environment**

| Missing package | What fails without it | Exact message |
|---|---|---|
| `tf2onnx` | `model.export("m.onnx", format="onnx")` | `ImportError: This requires the tf2onnx module. You can install it via` `pip install tf2onnx` |
| `torchao` | Current PyTorch quantisation | not installed |
| `tensorboard` | `from torch.utils.tensorboard import SummaryWriter` | `ModuleNotFoundError: No module named 'tensorboard'` |
| `tensorboard` | `fit` with `keras.callbacks.TensorBoard` | `TBNotInstalledError: TensorBoard is not installed, missing implementation for tf.summary.scalar.` ... |
| `torchmetrics`, `torchcodec` | Ready-made PyTorch metrics, image and video decoding | not installed |

TensorFlow stopped installing TensorBoard by default in 2.21, so a learner who follows an older tutorial will hit this too.

## 1. Setup

```python pt-prelude
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
```

```python tf-prelude
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # before importing tensorflow

import keras
import numpy as np
import tensorflow as tf
from keras import layers
```

- `import keras` is Keras 3 with TensorFlow as its engine. `tf.keras.layers.Dense is keras.layers.Dense` is `True`.
- Keras reads `~/.keras/keras.json` and the `KERAS_BACKEND` variable. The default engine is TensorFlow.
- Loading PyTorch and TensorFlow in the same process works here. Labs should still use one each, to save memory.
- TensorFlow may print an `E0000 ... use_unbounded_threadpool ...` line on stderr. I saw it in one run out of about ten. It was
  harmless, and it does not go to stdout.

## 2. Tensors and dtypes

```python pt
x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(x.shape, x.dtype)  # torch.Size([2, 3]) torch.float32
print(torch.tensor([1, 2]).dtype)  # torch.int64
print(x.sum(dim=0))  # tensor([5., 7., 9.])
print(x.mean(dim=1, keepdim=True).shape)  # torch.Size([2, 1])
print(x.reshape(3, 2).shape, x.mT.shape)  # torch.Size([3, 2]) torch.Size([3, 2])

# NumPy defaults to float64, and PyTorch keeps it. Layers are float32, so convert.
data = np.zeros((4, 3))
print(torch.from_numpy(data).dtype)  # torch.float64
print(torch.from_numpy(data).to(torch.float32).dtype)  # torch.float32

# from_numpy shares memory with the array; torch.tensor copies.
shared, copied = torch.from_numpy(data), torch.tensor(data)
data[0, 0] = 7
print(shared[0, 0].item(), copied[0, 0].item())  # 7.0 0.0

# Mixed dtypes are promoted, and tensors can be changed in place.
print((torch.tensor([1, 2]) + torch.tensor([0.5, 0.5])).dtype)  # torch.float32
x[0, 0] = 9.0
print(x[0])  # tensor([9., 2., 3.])
```

```python tf
x = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(x.shape, x.dtype)  # (2, 3) <dtype: 'float32'>
print(tf.constant([1, 2]).dtype)  # <dtype: 'int32'>  -- PyTorch gives int64
print(tf.reduce_sum(x, axis=0).numpy())  # [5. 7. 9.]
print(tf.reduce_mean(x, axis=1, keepdims=True).shape)  # (2, 1)
print(tf.reshape(x, (3, 2)).shape, tf.transpose(x).shape)  # (3, 2) (3, 2)
print(tf.constant(np.zeros(3)).dtype)  # <dtype: 'float64'>

# TensorFlow never promotes dtypes for you. Cast by hand.
print((tf.cast(tf.constant([1, 2]), tf.float32) + 0.5).numpy())  # [1.5 2.5]

# Tensors cannot be changed. A Variable can.
v = tf.Variable([1.0, 2.0])
v[0].assign(9.0)
print(v.numpy())  # [9. 2.]

# Integer mean differs between the two TensorFlow APIs.
print(tf.reduce_mean(tf.range(4)).numpy())  # 1  -- integer in, integer out
print(keras.ops.mean(keras.ops.arange(4)).numpy())  # 1.5

# Keras layers cast NumPy float64 input to float32 for you.
print(layers.Dense(1)(np.zeros((2, 3))).dtype)  # <dtype: 'float32'>
```

- `x.T` on anything but a 2-D tensor warns in PyTorch. Use `x.mT` (swap the last two axes) or `permute`.
- `torch.arange(3).mean()` raises: integer tensors have no mean in PyTorch. Call `.float()` first.
- scikit-learn data sets are `float64`. In PyTorch, forgetting to convert gives error 3 in section 24.

## 3. Autograd and GradientTape

```python pt
w = torch.tensor(3.0, requires_grad=True)
(w**2).backward()
print(w.grad)  # tensor(6.)
(w**2).backward()
print(w.grad)  # tensor(12.)  -- gradients add up until you clear them
w.grad = None

# Gradient as a return value, without touching .grad
(grad,) = torch.autograd.grad(w**3, w)
print(grad)  # tensor(27.)

with torch.no_grad():
    print((w * 2).requires_grad)  # False
with torch.inference_mode():  # preferred for evaluation
    print((w * 2).requires_grad)  # False
print((w * 2).detach().requires_grad)  # False
```

```python tf
w = tf.Variable(3.0)
with tf.GradientTape() as tape:
    y = w**2
print(tape.gradient(y, w).numpy())
# -> 6.0  -- a fresh value every time, nothing accumulates

# Variables are watched for you. Constants are not.
c = tf.constant(3.0)
with tf.GradientTape() as tape:
    y = c**2
print(tape.gradient(y, c))  # None
with tf.GradientTape() as tape:
    tape.watch(c)
    y = c**2
print(tape.gradient(y, c).numpy())  # 6.0

# One tape, one gradient call, unless you ask for persistent=True.
with tf.GradientTape(persistent=True) as tape:
    y = w**2
    z = w**3
print(tape.gradient(y, w).numpy(), tape.gradient(z, w).numpy())  # 6.0 27.0
```

- PyTorch: `optimizer.zero_grad()` sets gradients to `None` by default (`set_to_none=True`), not to zero.
- TensorFlow: a gradient of `None` means "not connected". Keras then warns `Gradients do not exist for variables ...`.
- `loss.item()` is the right way to get a Python number. `float(loss)` works but warns while `loss` still needs a gradient.

## 4. Building models

```python pt
sequential = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 2))


class Net(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()  # must come first
        self.hidden = nn.Linear(3, hidden)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x):
        return self.out(F.relu(self.hidden(x)))


model = Net()
print(model(torch.randn(5, 3)).shape)
# -> torch.Size([5, 2])  -- call model(x), never model.forward(x)
print(sum(p.numel() for p in model.parameters()))  # 50
# Layers kept in a list must be in nn.ModuleList, or PyTorch cannot see their weights.
blocks = nn.ModuleList([nn.Linear(3, 3) for _ in range(2)])
print(len(list(blocks.parameters())))  # 4
```

```python tf
sequential = keras.Sequential(
    [keras.Input((3,)), layers.Dense(8, activation="relu"), layers.Dense(2)]
)
print(sequential.count_params())  # 50

# Functional: for branches, several inputs, or skip connections
inputs = keras.Input((3,))
hidden = layers.Dense(8, activation="relu")(inputs)
functional = keras.Model(inputs, layers.Dense(2)(hidden))
print(functional.output_shape)  # (None, 2)


# Subclass: for full control. The decorator and get_config make it loadable.
@keras.saving.register_keras_serializable()
class Net(keras.Model):
    def __init__(self, hidden=8, **kwargs):
        super().__init__(**kwargs)
        self.units = hidden
        self.hidden = layers.Dense(hidden, activation="relu")
        self.out = layers.Dense(2)

    def call(self, x):
        return self.out(self.hidden(x))

    def get_config(self):
        return {**super().get_config(), "hidden": self.units}


model = Net()
print(model(np.zeros((5, 3))).shape)  # (5, 2)

# On symbolic inputs use keras.ops, not tf functions.
total = keras.Model(inputs, keras.ops.sum(inputs, axis=-1))
print(total(np.ones((1, 3))).numpy())  # [3.]
```

- PyTorch asks for input and output sizes. Keras asks for output size only and learns the input size on first use.
- Start a `Sequential` with `keras.Input(shape)`. Without it the model has no weights until it sees data, so `summary()`
  shows `0 (unbuilt)`.
- `Dense` has an `activation=` argument. `nn.Linear` does not; add `nn.ReLU()`.
- A custom layer that contains other layers should build them in `build()`. Saving and loading works without it, but
  Keras warns that the layer "has unbuilt state".

## 5. Data

```python pt
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split
from torchvision.datasets import FakeData
from torchvision.transforms import v2


class Squares(Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, i):
        return torch.tensor([float(i)]), i * i


xb, yb = next(iter(DataLoader(Squares(), batch_size=4)))
print(xb.shape, yb)  # torch.Size([4, 1]) tensor([0, 1, 4, 9])

data = TensorDataset(torch.randn(10, 3), torch.arange(10))
train, valid = random_split(
    data, [0.8, 0.2], generator=torch.Generator().manual_seed(0)
)
print(len(train), len(valid))  # 8 2
loader = DataLoader(train, batch_size=4, shuffle=True)
print(len(loader), loader.num_workers)  # 2 0

# Image pipeline. This replaces transforms.ToTensor().
to_tensor = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),  # 0..255 becomes 0..1
        v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ]
)
image, label = FakeData(size=4, image_size=(3, 32, 32), transform=to_tensor)[0]
print(image.shape, image.dtype)  # torch.Size([3, 32, 32]) torch.float32
```

```python tf
features, targets = np.arange(10, dtype="float32")[:, None], np.arange(10)
ds = (
    tf.data.Dataset.from_tensor_slices((features, targets))
    .shuffle(buffer_size=10, seed=0)  # use the whole data set size when it fits
    .batch(4)
    .prefetch(tf.data.AUTOTUNE)
)
print(len(ds))  # 3
xb, yb = next(iter(ds))
print(xb.shape, yb.shape)  # (4, 1) (4,)


def double(x, y):
    return x * 2, y


scaled = ds.map(double, num_parallel_calls=tf.data.AUTOTUNE)
print(scaled.element_spec[0].shape)  # (None, 1)
```

- `DataLoader` defaults to `batch_size=1` and no shuffling. `model.fit` on arrays defaults to batches of 32, shuffled.
- `fit` cannot shuffle a `tf.data` data set, and its default `shuffle=True` makes it warn every time. Write
  `model.fit(ds, shuffle=False)` and shuffle in the pipeline: `shuffle`, then `batch`, then `prefetch`. If you use `cache()`,
  put it before `shuffle`.
- A `tf.data` data set must already be batched. `batch_size=` does nothing for it, and `validation_split=` raises.
- `num_workers > 0` on macOS starts new Python processes, so the script needs `if __name__ == "__main__":`. Without it you get
  `RuntimeError: DataLoader worker (pid(s) ...) exited unexpectedly`. Labs should keep `num_workers=0`. `pin_memory=True` only helps CUDA; on an Apple GPU it warns.
- `keras.utils.PyDataset` is the current name for a Python-side data source. `keras.utils.Sequence` is the same class.

## 6. Training loops

```python pt
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(256, 3)
y = (X.sum(dim=1) > 0).long()  # class numbers: int64, shape (N,)
train_loader = DataLoader(TensorDataset(X[:200], y[:200]), batch_size=32, shuffle=True)
valid_loader = DataLoader(TensorDataset(X[200:], y[200:]), batch_size=32)

model = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 2))  # raw scores out
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

for epoch in range(10):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)  # (prediction, target)
        loss.backward()
        optimizer.step()

    model.eval()
    total, correct = 0.0, 0
    with torch.inference_mode():
        for xb, yb in valid_loader:
            scores = model(xb)
            total += loss_fn(scores, yb).item() * len(yb)  # weight by batch size
            correct += (scores.argmax(dim=1) == yb).sum().item()

print(total / 56 < 0.3, correct / 56 > 0.9)  # True True
```

```python tf
keras.utils.set_random_seed(0)
X = np.random.default_rng(0).normal(size=(256, 3)).astype("float32")
y = (X.sum(axis=1) > 0).astype("int64")

model = keras.Sequential(
    [keras.Input((3,)), layers.Dense(16, activation="relu"), layers.Dense(2)]
)
model.compile(
    optimizer=keras.optimizers.Adam(1e-2),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),  # raw scores
    metrics=["accuracy"],
)
history = model.fit(X, y, epochs=10, validation_split=0.2, verbose=0)
print(sorted(history.history))  # ['accuracy', 'loss', 'val_accuracy', 'val_loss']
result = model.evaluate(X, y, verbose=0, return_dict=True)
print(result["accuracy"] > 0.9)  # True

# The same thing by hand
loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
optimizer = keras.optimizers.Adam(1e-2)


@tf.function  # leave this off while debugging
def train_step(xb, yb):
    with tf.GradientTape() as tape:
        loss = loss_fn(yb, model(xb, training=True))  # (target, prediction)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss


for xb, yb in tf.data.Dataset.from_tensor_slices((X, y)).batch(32):
    loss = train_step(xb, yb)
print(loss.numpy() < 0.3)  # True
```

- Class numbers go with `CrossEntropyLoss` and `SparseCategoricalCrossentropy`. One-hot rows go with
  `CategoricalCrossentropy`. PyTorch's `CrossEntropyLoss` accepts one-hot rows too, if they are floats.
- Two outputs or one? For yes/no problems use one output with `BCEWithLogitsLoss` (float targets, same shape as the
  scores) or `BinaryCrossentropy(from_logits=True)`.
- `history.history["loss"]` is the average **during** the epoch, while the weights were changing. Validation loss is
  measured after it. That is why validation loss is often lower in the first epochs.
- `model.compile(..., run_eagerly=True)` makes Keras run line by line, so `print` and the debugger work inside `call`.
- Automatic conversion of Python `if` and `for` to graph code is **off** inside `call()` in Keras 3 (it still works in your
  own `@tf.function`). Use `keras.ops.cond` or `keras.ops.where`.
- Customising `fit`: override `train_step`, and call `self.compute_loss(y=y, y_pred=y_pred)`.

## 7. Metrics

```python pt
scores = torch.tensor([[2.0, 0.0], [0.0, 1.0], [3.0, 1.0]])
labels = torch.tensor([0, 1, 1])
predicted = scores.argmax(dim=1)
print((predicted == labels).float().mean().item())  # 0.6666666865348816

# Confusion matrix, rows = truth, columns = prediction
matrix = torch.zeros(2, 2, dtype=torch.long)
matrix.index_put_((labels, predicted), torch.tensor(1), accumulate=True)
print(matrix.tolist())  # [[1, 0], [1, 1]]

# Averaging batch averages is wrong when the last batch is smaller.
squared = torch.tensor([1.0, 1.0, 1.0, 1.0, 121.0])
batches = squared.split(4)
print(torch.stack([b.mean() for b in batches]).mean().item())  # 61.0  -- wrong
print((sum(b.sum() for b in batches) / 5).item())  # 25.0  -- right
```

```python tf
metric = keras.metrics.SparseCategoricalAccuracy()
metric.update_state([0, 1], [[2.0, 0.0], [0.0, 1.0]])
metric.update_state([1], [[3.0, 1.0]])
print(float(metric.result()))  # 0.6666666865348816
metric.reset_state()  # reset_states() is gone

# fit weights each batch by its size, so it reports 25, not 61.
zero = keras.Sequential(
    [keras.Input((1,)), layers.Dense(1, kernel_initializer="zeros")]
)
zero.compile(loss="mse")
targets = np.array([1.0, 1.0, 1.0, 1.0, 11.0])
print(zero.evaluate(np.zeros((5, 1)), targets, batch_size=4, verbose=0))  # 25.0

# With one raw score, "accuracy" compares with 0.5. The right cut for raw scores is 0.
one = keras.Sequential([keras.Input((1,)), layers.Dense(1, kernel_initializer="ones")])
bce = keras.losses.BinaryCrossentropy(from_logits=True)
xs, ys = np.array([[0.3], [-0.3]]), np.array([1, 0])
one.compile(loss=bce, metrics=["accuracy"])
print(one.evaluate(xs, ys, verbose=0, return_dict=True)["accuracy"])  # 0.5  -- wrong
one.compile(loss=bce, metrics=[keras.metrics.BinaryAccuracy(threshold=0.0)])
print(one.evaluate(xs, ys, verbose=0, return_dict=True)["binary_accuracy"])  # 1.0
```

- `torchmetrics` is not installed. For precision, recall and AUC in PyTorch labs, use `sklearn.metrics`.
- `metrics=["accuracy"]` picks the right accuracy from the shape of the target and output. It cannot know about raw scores.

## 8. Optimisers and schedules

```python pt
def one_step(make, grad, **options):
    p = torch.tensor([1.0], requires_grad=True)
    opt = make([p], lr=0.1, **options)
    p.grad = torch.tensor([grad])
    opt.step()
    return round(p.item(), 4)


# Zero gradient, so only weight decay moves the weight.
print(one_step(torch.optim.Adam, 0.0, weight_decay=0.1))
# -> 0.9  -- L2 mixed into the gradient, then rescaled
print(one_step(torch.optim.AdamW, 0.0, weight_decay=0.1))  # 0.99  -- true weight decay
print(one_step(torch.optim.Adam, 1e-7))  # 0.9091  -- tiny gradient, epsilon matters

# No weight decay on biases and norm layers
model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
decay = [p for p in model.parameters() if p.ndim >= 2]
no_decay = [p for p in model.parameters() if p.ndim < 2]
optimizer = torch.optim.AdamW(
    [
        {"params": decay, "weight_decay": 0.01},
        {"params": no_decay, "weight_decay": 0.0},
    ],
    lr=1.0,
)

# Three warm-up steps, then cosine. optimizer.step() comes before scheduler.step().
warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=3)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=7)
schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [3])
rates = []
for _ in range(6):
    rates.append(round(schedule.get_last_lr()[0], 3))
    optimizer.step()
    schedule.step()
print(rates)  # [0.1, 0.4, 0.7, 1.0, 0.95, 0.812]

# Clip the combined length of all gradients, between backward() and step().
model(torch.randn(2, 4)).sum().backward()
norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

```python tf
def one_step(make, grad, **options):
    v = keras.Variable([1.0])
    opt = make(learning_rate=0.1, **options)
    opt.apply_gradients([(tf.constant([grad]), v)])
    return round(float(v.numpy()[0]), 4)


print(one_step(keras.optimizers.Adam, 0.0, weight_decay=0.1))
# -> 0.99  -- already decoupled, unlike PyTorch
print(one_step(keras.optimizers.AdamW, 0.0, weight_decay=0.1))  # 0.99
print(one_step(keras.optimizers.Adam, 1e-7))  # 0.9969  -- PyTorch gives 0.9091

# No weight decay on biases and norm layers. Call this before the first step.
optimizer = keras.optimizers.AdamW(1e-3, weight_decay=0.01)
optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])

# Schedules count optimiser steps (batches), not epochs.
schedule = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.1, decay_steps=7, warmup_target=1.0, warmup_steps=3
)
print([round(float(schedule(i)), 3) for i in range(6)])
# -> [0.1, 0.4, 0.7, 1.0, 0.95, 0.812]
optimizer = keras.optimizers.Adam(schedule)

# global_clipnorm is PyTorch's clip_grad_norm_. clipnorm clips each tensor by itself.
for option in ("global_clipnorm", "clipnorm"):
    a, b = keras.Variable([0.0]), keras.Variable([0.0])
    opt = keras.optimizers.SGD(1.0, **{option: 1.0})
    opt.apply_gradients([(tf.constant([3.0]), a), (tf.constant([4.0]), b)])
    print(option, a.numpy(), b.numpy())
    # -> global_clipnorm [-0.6] [-0.8] ; clipnorm [-1.] [-1.]
```

- PyTorch: `optimizer.param_groups[0]["lr"] = 0.01` changes the rate by hand. Keras: `optimizer.learning_rate = 0.01`.
- `ReduceLROnPlateau` exists in both. PyTorch: `scheduler.step(valid_loss)`. Keras: a callback.
- Both have `Muon` now. PyTorch's version accepts 2-D weights only.
- Keras `EarlyStopping` has `patience=0` and `restore_best_weights=False` by default. Set both.
- Adam's formula differs slightly: Keras adds epsilon before correcting for the early steps, PyTorch after. You notice only
  when gradients are tiny. RMSprop differs in the same spirit: epsilon is inside the square root in Keras.
- SGD momentum differs when the rate changes mid-run. PyTorch multiplies the stored velocity by the *current* rate. Keras
  stores steps that already include the *old* rate.

## 9. Initialisers

```python pt
torch.manual_seed(0)
layer = nn.Linear(1000, 500)
print(round(layer.weight.abs().max().item(), 4), round(1000**-0.5, 4))  # 0.0316 0.0316
print(layer.bias.abs().max().item() > 0)  # True  -- biases are random too

nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")  # He, for ReLU
nn.init.zeros_(layer.bias)
print(round(layer.weight.std().item(), 3), round((2 / 1000) ** 0.5, 3))  # 0.045 0.045


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)  # what Keras does by default
        nn.init.zeros_(module.bias)


net = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1)).apply(init_weights)
print(net[0].bias.tolist())  # [0.0, 0.0, 0.0, 0.0]
```

```python tf
keras.utils.set_random_seed(0)
layer = layers.Dense(500)
layer.build((None, 1000))
print(round(float(abs(layer.kernel.numpy()).max()), 4), round((6 / 1500) ** 0.5, 4))
# -> 0.0632 0.0632
print(float(abs(layer.bias.numpy()).max()))  # 0.0

he = layers.Dense(500, kernel_initializer="he_normal")
he.build((None, 1000))
print(round(float(he.kernel.numpy().std()), 3))  # 0.045
like_torch = keras.initializers.VarianceScaling(1 / 3, "fan_in", "uniform")
```

- PyTorch's default is `kaiming_uniform_(a=sqrt(5))`, which works out to a uniform range of `1/sqrt(fan_in)`. It is not the
  He initialiser from the paper. Keras uses Glorot (also called Xavier) uniform.
- Names without the trailing underscore (`nn.init.xavier_uniform`) are deprecated.
- `VarianceScaling(1/3, "fan_in", "uniform")` gives Keras the PyTorch weight range. It does not randomise the bias.

## 10. Normalisation, dropout, and train or eval mode

```python pt
batch = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
norm = nn.BatchNorm1d(1)
norm(batch)  # new modules start in training mode
print(norm.running_mean.item())  # 0.25  -- 0.9 * 0 + 0.1 * 2.5
print(round(norm.running_var.item(), 4))  # 1.0667  -- uses the N-1 variance, 1.6667

torch.manual_seed(0)
drop = nn.Dropout(0.5)
print(drop(torch.ones(6)))
# -> tensor([0., 0., 2., 0., 0., 0.])  -- survivors are scaled up
drop.eval()
print(drop(torch.ones(6)))  # tensor([1., 1., 1., 1., 1., 1.])

# Freezing weights does not freeze the running averages. eval() does.
norm.requires_grad_(False)
norm(batch)
print(round(norm.running_mean.item(), 3))  # 0.475  -- still moving
norm.eval()
norm(batch)
print(round(norm.running_mean.item(), 3))  # 0.475
```

```python tf
batch = np.array([[1.0], [2.0], [3.0], [4.0]], "float32")
norm = layers.BatchNormalization()
norm(batch, training=True)
print(round(float(norm.moving_mean.numpy()[0]), 4))  # 0.025  -- 0.99 * 0 + 0.01 * 2.5
print(round(float(norm.moving_variance.numpy()[0]), 4))
# -> 1.0025  -- uses the N variance, 1.25

keras.utils.set_random_seed(0)
drop = layers.Dropout(0.5)
print(drop(np.ones((1, 4), "float32")).numpy())
# -> [[1. 1. 1. 1.]]  -- a plain call is inference
print(sorted(set(drop(np.ones((1, 99), "float32"), training=True).numpy()[0].tolist())))
# -> [0.0, 2.0]

# trainable = False freezes batch norm completely, even with training=True.
norm.trainable = False
norm(batch, training=True)
print(round(float(norm.moving_mean.numpy()[0]), 4))  # 0.025
```

- **PyTorch**: mode is stored in the model. New modules are in training mode. You call `model.train()` and `model.eval()`.
- **Keras**: mode is an argument. `fit` passes `training=True`; `evaluate`, `predict` and `model(x)` do not.
- `eval()` and `inference_mode()` do different jobs: the first changes dropout and batch norm, the second turns off
  gradient tracking. Evaluation needs both.
- `nn.BatchNorm1d` in training mode fails on a batch of one. Use `drop_last=True` if the last batch can be that small.
- With the Keras default of 0.99, the running averages need a few hundred steps to settle. In short runs, validation can look
  terrible while training looks fine. Use `momentum=0.9` in small labs.

## 11. Convolutions and image layout

```python pt
images = torch.ones(2, 3, 32, 32)  # batch, channels, height, width
conv = nn.Conv2d(3, 8, kernel_size=3, padding="same")
print(conv(images).shape, conv.weight.shape)
# -> torch.Size([2, 8, 32, 32]) torch.Size([8, 3, 3, 3])
print(nn.Conv2d(3, 8, 3)(images).shape)
# -> torch.Size([2, 8, 30, 30])  -- default is no padding
print(nn.Conv2d(3, 8, 3, stride=2, padding=1)(images).shape)
# -> torch.Size([2, 8, 16, 16])
print(nn.Flatten()(images).shape)  # torch.Size([2, 3072])

photo = torch.zeros(32, 32, 3)  # height, width, channels, as Pillow and Matplotlib use
print(photo.permute(2, 0, 1).unsqueeze(0).shape)  # torch.Size([1, 3, 32, 32])
```

```python tf
images = np.ones((2, 32, 32, 3), "float32")  # batch, height, width, channels
conv = layers.Conv2D(8, 3, padding="same")
print(conv(images).shape, conv.kernel.shape)  # (2, 32, 32, 8) (3, 3, 3, 8)
print(layers.Conv2D(8, 3)(images).shape)  # (2, 30, 30, 8)
print(layers.Conv2D(8, 3, strides=2, padding="same")(images).shape)  # (2, 16, 16, 8)
print(layers.Flatten()(images).shape)  # (2, 3072)
```

**`"same"` with stride 2 is not PyTorch's `padding=1`.** Keras puts the extra row at the bottom and right. The output shape
matches, the numbers do not. PyTorch refuses `padding="same"` with a stride. Pad by hand to match:

```python both
x = np.arange(36, dtype="float32").reshape(1, 6, 6, 1)
k = layers.Conv2D(
    1, 3, strides=2, padding="same", use_bias=False, kernel_initializer="ones"
)
print(k(x).numpy()[0, 0, :, 0])  # [63. 81. 63.]

nchw = torch.from_numpy(x).permute(0, 3, 1, 2)
ones = torch.ones(1, 1, 3, 3)
print(F.conv2d(nchw, ones, stride=2, padding=1)[0, 0, 0])  # tensor([14., 30., 42.])
print(F.conv2d(F.pad(nchw, (0, 1, 0, 1)), ones, stride=2)[0, 0, 0])
# -> tensor([63., 81., 63.])
```

- Average pooling with padding: PyTorch counts the padded zeros (`count_include_pad=True`), Keras does not.
- A channels-first model cannot take a channels-last array. The error names the wrong channel count (error 2) or, in Keras,
  a "zero or negative" output size (error 18).

## 12. Pretrained models

```python pt
from torchvision.models import ResNet18_Weights, resnet18

weights = ResNet18_Weights.DEFAULT
print(weights, weights.meta["_file_size"])  # ResNet18_Weights.IMAGENET1K_V1 44.661
preprocess = weights.transforms()  # the matching resize, crop and normalise
print(preprocess(torch.zeros(3, 300, 400, dtype=torch.uint8)).shape)
# -> torch.Size([3, 224, 224])
print(len(weights.meta["categories"]))  # 1000

model = resnet18(weights=None)  # weights=weights downloads the 44.7 MB file
model.requires_grad_(False)
model.fc = nn.Linear(model.fc.in_features, 5)  # new layers are trainable
print(sum(p.numel() for p in model.parameters() if p.requires_grad))  # 2565
print(model(torch.randn(2, 3, 224, 224)).shape)  # torch.Size([2, 5])
```

```python tf
base = keras.applications.MobileNetV2(
    weights=None,  # "imagenet" downloads the weights
    input_shape=(96, 96, 3),
    include_top=False,
    pooling="avg",
)
base.trainable = False
inputs = keras.Input((96, 96, 3))  # pixels 0..255
x = keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base(x, training=False)  # keep batch norm in inference mode, also when fine-tuning
model = keras.Model(inputs, layers.Dense(5)(x))
print(sum(int(np.prod(v.shape)) for v in model.trainable_variables))  # 6405

white = np.full((1, 1, 1, 3), 255.0, "float32")
for name in ("mobilenet_v2", "mobilenet_v3", "efficientnet", "resnet", "vgg16"):
    pixel = getattr(keras.applications, name).preprocess_input(white.copy())[0, 0, 0]
    print(name, pixel.round(1).tolist()[0])  # first channel
    # -> mobilenet_v2 1.0 ; mobilenet_v3 255.0 ; efficientnet 255.0
    #    ; resnet 151.1... ; vgg16 151.1...
```

White pixels (255) become:

| Keras model | after `preprocess_input` | meaning |
|---|---|---|
| `mobilenet_v2`, `resnet_v2`, `inception_v3` | 1.0 | scaled to -1..1 |
| `mobilenet_v3`, `efficientnet`, `convnext` | 255.0 | unchanged, the model rescales inside |
| `resnet`, `vgg16` | 151.1, 138.2, 131.3 | BGR order, ImageNet mean subtracted |

- Feeding 0..1 pixels to a Keras model that expects 0..255 raises no error, so check the range yourself.
- `resnet18(pretrained=True)` is deprecated. Use `weights=`.
- In PyTorch, freezing with `requires_grad_(False)` leaves batch norm averages moving. Also call `model.eval()` on the
  frozen part, after every `model.train()`.
- After changing `trainable` in Keras, call `compile` again. Without it the change has no effect on training: a layer frozen after
  `fit` kept moving, and an unfrozen one stayed still.
- **Not checked:** the torchvision download itself. `keras.applications.VGG16(weights="imagenet")` was loaded from an
  existing local file (553 MB) and its 1,000 outputs summed to 1.

## 13. Embeddings and recurrent layers

```python pt
ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
embed = nn.Embedding(num_embeddings=10, embedding_dim=8, padding_idx=0)
print(embed(ids).shape, embed.weight[0].abs().sum().item())  # torch.Size([2, 3, 8]) 0.0

lstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)  # default is time first
out, (h, c) = lstm(embed(ids))
print(out.shape, h.shape)  # torch.Size([2, 3, 16]) torch.Size([1, 2, 16])
print(torch.equal(out[:, -1], h[0]))  # True

# Sequences of different length: pack them so padding is ignored.
packed = nn.utils.rnn.pack_padded_sequence(
    embed(ids), lengths=torch.tensor([3, 2]), batch_first=True
)
_, (h, _) = lstm(packed)
short, _ = lstm(embed(ids[1:, :2]))
print(torch.allclose(h[0, 1], short[0, -1], atol=1e-6))  # True
```

```python tf
ids = np.array([[1, 2, 3], [4, 5, 0]])
embed = layers.Embedding(input_dim=10, output_dim=8)
print(embed(ids).shape)  # (2, 3, 8)

last = layers.LSTM(16)(embed(ids))
print(last.shape)  # (2, 16)  -- last step only
out, h, c = layers.LSTM(16, return_sequences=True, return_state=True)(embed(ids))
print(out.shape, h.shape)  # (2, 3, 16) (2, 16)

# mask_zero=True marks id 0 as padding. Pooling and attention layers respect the mark.
masked = layers.Embedding(input_dim=10, output_dim=8, mask_zero=True)
print(masked.compute_mask(ids).numpy().tolist())
# -> [[True, True, True], [True, True, False]]
model = keras.Sequential([masked, layers.GlobalAveragePooling1D()])
print(np.allclose(model(ids)[1], model(ids[1:, :2])[0], atol=1e-6))  # True
```

**Padding and recurrent layers in Keras 3.16.** With `Embedding(mask_zero=True)`, the first LSTM skips padding correctly, but it does
not hand the mask to the next layer. A second LSTM then reads the padding, and the result changes (I compared a padded sequence with
the same sequence unpadded: equal with one LSTM, different with two). Pass the mask to every recurrent layer yourself:

```python tf-warns
ids = np.array([[1, 2, 3], [4, 5, 0]])
inputs = keras.Input((None,), dtype="int32")
real = keras.ops.not_equal(inputs, 0)
x = layers.Embedding(10, 8)(inputs)
x = layers.LSTM(16, return_sequences=True)(x, mask=real)
x = layers.LSTM(16)(x, mask=real)
model = keras.Model(inputs, x)
assert np.allclose(model(ids)[1], model(ids[1:, :2])[0], atol=1e-6)
```
```text
UserWarning: Layer 'lstm' (of type LSTM) was passed an input with a mask attached to it. However, this layer does not support masking and will therefore destroy the mask information. Downstream layers will not see the mask.
```

The warning appears for every recurrent layer that gets a mask, even when the result is right, as it is here. `Conv1D` loses the mask in
the same way. Setting `layer.supports_masking = True` silences it but is lost when the model is saved and loaded, so do not teach that.

- PyTorch's `padding_idx` only keeps that row at zero. It does **not** tell the LSTM to skip padding. Pack instead.
- To stack Keras recurrent layers, every layer except the last needs `return_sequences=True`.
- `nn.LSTM(dropout=...)` acts between stacked layers only, and warns if there is one layer. Keras `dropout=` acts on the input.
- PyTorch has two bias vectors per gate, Keras one. That is why parameter counts differ: for 8 inputs and 16 units, 1,664
  against 1,600.

## 14. Attention and masks

**A mask with the wrong meaning raises no error in either library. The model trains, and learns the wrong thing.**

| Function | `True` in a boolean mask means |
|---|---|
| `nn.MultiheadAttention(attn_mask=...)` | this position is **blocked** |
| `nn.MultiheadAttention(key_padding_mask=...)` | this token is padding, **ignore** it |
| `nn.TransformerEncoder(src_key_padding_mask=...)` | this token is padding, **ignore** it |
| `F.scaled_dot_product_attention(attn_mask=...)` | this position **may be attended to** |
| `keras.layers.MultiHeadAttention(attention_mask=...)` | this position **may be attended to** |
| `keras.layers.Embedding(mask_zero=True)` | this token is **real** |

```python pt
torch.manual_seed(0)
x = torch.randn(1, 4, 8)  # batch, tokens, features
keep = torch.ones(4, 4, dtype=torch.bool).tril()  # True = may look

# The function: True = may attend.
masked = F.scaled_dot_product_attention(x, x, x, attn_mask=keep)
causal = F.scaled_dot_product_attention(x, x, x, is_causal=True)
print(torch.allclose(masked, causal))  # True

# The layer: True = blocked, so invert.
attention = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
out, weights = attention(x, x, x, attn_mask=~keep)
print(weights.shape)  # torch.Size([1, 4, 4])  -- averaged over the heads
print(weights[0].triu(1).abs().sum().item())  # 0.0  -- nobody looks ahead

# Padding: True = ignore this token.
padding = torch.tensor([[False, False, False, True]])
_, weights = attention(x, x, x, key_padding_mask=padding)
print(weights[0, :, 3].tolist())  # [0.0, 0.0, 0.0, 0.0]

block = nn.TransformerEncoderLayer(
    d_model=8, nhead=2, dim_feedforward=16, batch_first=True, norm_first=True
)
encoder = nn.TransformerEncoder(block, num_layers=2, enable_nested_tensor=False)
print(encoder(x, mask=~keep, src_key_padding_mask=padding).shape)
# -> torch.Size([1, 4, 8])
```

```python tf
keras.utils.set_random_seed(0)
x = np.random.default_rng(0).normal(size=(1, 4, 8)).astype("float32")
keep = np.tril(np.ones((1, 4, 4), bool))  # True = may look

attention = layers.MultiHeadAttention(num_heads=2, key_dim=4)  # key_dim is per head
out, weights = attention(x, x, attention_mask=keep, return_attention_scores=True)
print(weights.shape)  # (1, 2, 4, 4)  -- one map per head
print(float(np.triu(weights[0, 0], 1).sum()))  # 0.0
causal = attention(x, x, use_causal_mask=True)
print(np.allclose(out, causal, atol=1e-6))  # True

# Padding: True = real token. Shape (batch, 1, tokens) spreads over all queries.
real = np.array([[True, True, True, False]])
_, weights = attention(
    x, x, attention_mask=real[:, None, :], return_attention_scores=True
)
print(weights[0, 0, :, 3].numpy().tolist())  # [0.0, 0.0, 0.0, 0.0]
```

- `nn.MultiheadAttention(8, 2)` splits 8 features into 2 heads of 4. The Keras match is `num_heads=2, key_dim=4`.
- PyTorch argument order is `(query, key, value)`. Keras is `(query, value, key=None)`.
- `is_causal=True` on `nn.MultiheadAttention` is only a hint: it still needs `attn_mask`, and raises without it. On
  `F.scaled_dot_product_attention` it is enough on its own, and passing both raises.
- `F.scaled_dot_product_attention` applies `dropout_p` even in eval mode. Pass `self.p if self.training else 0.0`.
- If a row has every position blocked, `nn.MultiheadAttention` returns `nan`, `F.scaled_dot_product_attention` returns zeros, and
  Keras returns ordinary numbers that mean nothing.
- Use `batch_first=True` everywhere. For `TransformerEncoder`, pass `enable_nested_tensor=False` with `norm_first=True`, or
  PyTorch warns.
- Do not mix a boolean `key_padding_mask` with the float mask from `generate_square_subsequent_mask`. That is deprecated.

## 15. Mixed precision

```python pt
model = nn.Linear(4, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
x, y = torch.randn(8, 4), torch.randn(8, 1)

with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    pred = model(x)
print(pred.dtype, model.weight.dtype)  # torch.bfloat16 torch.float32

# float16 needs loss scaling. bfloat16 does not. backward() goes outside autocast.
device = "mps" if torch.backends.mps.is_available() else "cpu"
model, x, y = model.to(device), x.to(device), y.to(device)
scaler = torch.amp.GradScaler(device)
with torch.autocast(device_type=device, dtype=torch.float16):
    loss = F.mse_loss(model(x).float(), y)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad()
print(torch.finfo(torch.float16).max)  # 65504.0
print(torch.tensor(1e-8, dtype=torch.float16).item())
# -> 0.0  -- why small gradients vanish
```

```python tf
keras.config.set_dtype_policy("mixed_float16")
model = keras.Sequential(
    [
        keras.Input((4,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, dtype="float32"),  # keep the output in float32
    ]
)
hidden = model.layers[0]
print(hidden.compute_dtype, hidden.variable_dtype)  # float16 float32
model.compile(optimizer="sgd", loss="mse")
print(type(model.optimizer).__name__)  # LossScaleOptimizer
model.fit(np.zeros((8, 4)), np.zeros((8, 1)), verbose=0)
keras.config.set_dtype_policy("float32")  # global setting, so put it back
```

- Spelling: `torch.autocast(device_type=...)` and `torch.amp.GradScaler(device)`. The `torch.cuda.amp` versions are deprecated.
- Set the Keras policy **before** you create layers. `compile` adds loss scaling for `mixed_float16` by itself. In a custom
  loop, wrap the optimiser in `keras.optimizers.LossScaleOptimizer` and call `optimizer.scale_loss(loss)`.
- On a CPU this saves nothing you will notice. Do not promise a speed-up in a CPU lab.

## 16. Compiling for speed

```python pt
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
x = torch.randn(3, 4)
before = model(x)
model.compile()  # in place, so state_dict keys stay the same
print(torch.allclose(model(x), before, atol=1e-6))  # True
print(list(model.state_dict())[0])  # 0.weight

wrapped = torch.compile(model)  # returns a wrapper with renamed keys
print(list(wrapped.state_dict())[0])  # _orig_mod.0.weight
```

```python tf
@tf.function
def add(a, b):
    return a + b


add(tf.constant(1.0), tf.constant(2.0))
add(tf.constant(3.0), tf.constant(4.0))  # same shapes and dtypes: no new trace
print(add.experimental_get_tracing_count())  # 1

model = keras.Sequential([keras.Input((4,)), layers.Dense(1)])
model.compile(optimizer="sgd", loss="mse")
print(model.jit_compile, model.run_eagerly)  # False False
model.compile(optimizer="sgd", loss="mse", jit_compile=True)
model.fit(np.zeros((8, 4)), np.zeros((8, 1)), verbose=0)
```

- The first call after `torch.compile` is slow: 2 to 3 seconds here, even for a tiny model. A tiny model never earns that back.
- `fit` already runs as a graph. `jit_compile="auto"`, the default, turns XLA on only when TensorFlow sees a GPU.
- `print` inside a `tf.function` runs only while tracing. Use `tf.print` for every call.
- A script that builds many small Keras models logs `... triggered tf.function retracing. Tracing is expensive ...` on stderr. It is
  harmless there.

## 17. Saving and loading

```python pt
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
model = nn.Linear(3, 2)
optimizer = torch.optim.AdamW(model.parameters())

torch.save(model.state_dict(), folder / "model.pt")
restored = nn.Linear(3, 2)  # build the same architecture first
print(restored.load_state_dict(torch.load(folder / "model.pt")))
# -> <All keys matched successfully>
restored.eval()

# Checkpoint to resume training
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "epoch": 3,
}
torch.save(checkpoint, folder / "checkpoint.pt")
loaded = torch.load(folder / "checkpoint.pt", map_location="cpu")
optimizer.load_state_dict(loaded["optimizer"])
print(loaded["epoch"])  # 3
```

```python tf
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
model = keras.Sequential([keras.Input((3,)), layers.Dense(2)])
model.compile(optimizer="adam", loss="mse")
model.fit(np.zeros((8, 3)), np.zeros((8, 2)), verbose=0)

model.save(folder / "model.keras")  # architecture, weights, optimiser state
restored = keras.models.load_model(folder / "model.keras")
x = np.ones((1, 3))
print(np.allclose(restored(x), model(x)))  # True

model.save_weights(folder / "model.weights.h5")  # the name must end like this
model.load_weights(folder / "model.weights.h5")

best = keras.callbacks.ModelCheckpoint(
    folder / "best.keras", monitor="val_loss", save_best_only=True
)

model.export(folder / "served", verbose=False)  # SavedModel, for inference only
served = tf.saved_model.load(folder / "served")
print(served.serve(np.ones((1, 3), "float32")).shape)  # (1, 2)
```

- Never teach `torch.save(model)`. It pickles the class, and `torch.load` refuses it by default (`UnpicklingError: Weights only
  load failed`). Only use `weights_only=False` on a file you made yourself: unpickling can run any code.
- `keras.models.load_model` cannot read a SavedModel folder. Use `tf.saved_model.load` or `layers.TFSMLayer(path, call_endpoint="serve")`.
- `.h5` for whole models still works, and logs that the format is legacy.
- A `.keras` file does not store your Python class. Import and register it first (section 4).
- Saving a compiled model that was never trained makes `load_model` warn `Skipping variable loading for optimizer`. It is harmless.

## 18. Exporting: torch.export, ONNX, LiteRT

```python pt
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
example = (torch.randn(2, 4),)
batch = torch.export.Dim("batch")
program = torch.export.export(model, example, dynamic_shapes=({0: batch},))
torch.export.save(program, folder / "model.pt2")
loaded = torch.export.load(folder / "model.pt2")
print(loaded.module()(torch.randn(7, 4)).shape)  # torch.Size([7, 2])
```

```python tf
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
model = keras.Sequential(
    [keras.Input((784,)), layers.Dense(128, activation="relu"), layers.Dense(10)]
)
model.export(folder / "model.tflite", format="litert", verbose=False)
model.export(
    folder / "small.tflite",
    format="litert",
    verbose=False,
    optimizations=[tf.lite.Optimize.DEFAULT],  # 8-bit weights
)
sizes = [(folder / f).stat().st_size // 1000 for f in ("model.tflite", "small.tflite")]
print(sizes)  # [407, 104]  -- kilobytes
```

**ONNX from PyTorch.** The exporter needs `onnxscript`, and ONNX Runtime runs the file without PyTorch:

```python pt
import onnxruntime

torch.onnx.export(
    model,
    example,
    folder / "model.onnx",
    input_names=["x"],
    output_names=["scores"],
    dynamic_shapes=({0: "batch"},),
    verbose=False,  # or it prints eight lines of progress
)
session = onnxruntime.InferenceSession(
    folder / "model.onnx", providers=["CPUExecutionProvider"]
)
print(session.get_inputs()[0].shape)  # ['batch', 4]
x = torch.randn(7, 4)
scores = session.run(["scores"], {"x": x.numpy()})[0]
print(np.allclose(scores, model(x).detach().numpy(), atol=1e-6))  # True
print(sorted(path.name for path in folder.glob("model.onnx*")))
# -> ['model.onnx', 'model.onnx.data']
```

- The default is `dynamo=True`, with `dynamic_shapes`. `dynamic_axes` belongs to the old exporter: it still works, with a
  `UserWarning` and a `DeprecationWarning`. Without either, the file only accepts the batch size of the example.
- The weights go to `model.onnx.data`. Without that file ONNX Runtime refuses to load the model: `External data path does not
  exist`. Ship both, or pass `external_data=False` for one file. For a very small model, such as this one, the `.data` file is
  empty, and the weights are in `model.onnx`.
- `dynamo=False` still gives a file that ONNX Runtime agrees with (largest difference 1e-7 in my test), but it raises a
  `DeprecationWarning`. Do not build a lesson on it.

**ONNX from Keras** needs `tf2onnx`, and a model that has been called at least once (otherwise `ValueError: The model provided has
never called.`).

**Running a `.tflite` file.** LiteRT is the new name for TensorFlow Lite. The supported way is the `ai-edge-litert` package:

```python tf
from ai_edge_litert.interpreter import Interpreter

x = np.random.default_rng(0).normal(size=(5, 784)).astype("float32")
interpreter = Interpreter(model_path=folder / "model.tflite")
place = interpreter.get_input_details()[0]["index"]
interpreter.resize_tensor_input(place, x.shape)  # without this, one row at a time
interpreter.allocate_tensors()
interpreter.set_tensor(place, x)
interpreter.invoke()
scores = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
print(scores.shape)  # (5, 10)
print(np.allclose(scores, model.predict(x, verbose=0), atol=1e-4))  # True
```

- A new interpreter expects a batch of one, even when the Keras model takes any batch. Five rows without
  `resize_tensor_input` raise `ValueError: Cannot set tensor: Dimension mismatch. Got 5 but expected 1 for dimension 0 of input 0.`
- The largest difference from Keras was 2e-06 here, and 0.03 for the 8-bit file, on scores of a model that was not trained.
- It prints `INFO: Created TensorFlow Lite XNNPACK delegate for CPU.` on stderr. That is no error.
- The same calls on `tf.lite.Interpreter` still run, with a deprecation `UserWarning` that says it was scheduled for deletion in
  TF 2.20. It is still there in 2.22.1. Do not rely on it.

## 19. Quantisation

```python pt
# Core PyTorch has no current high-level tool. Teach the arithmetic by hand:
torch.manual_seed(0)
weights = nn.Linear(256, 256).weight.detach()
scale = weights.abs().max() / 127
stored = (weights / scale).round().clamp(-127, 127).to(torch.int8)
restored = stored.to(torch.float32) * scale
print(weights.nbytes, stored.nbytes)  # 262144 65536
print(((weights - restored).abs().max() <= scale / 2 + 1e-7).item())  # True
```

```python tf
keras.utils.set_random_seed(0)
model = keras.Sequential(
    [keras.Input((784,)), layers.Dense(128, activation="relu"), layers.Dense(10)]
)
x = np.random.default_rng(0).normal(size=(5, 784)).astype("float32")
before = model.predict(x, verbose=0)
model.quantize("int8", verbose=False)  # changes the model in place
after = model.predict(x, verbose=0)
print(model.layers[0].kernel.dtype)  # int8
print(float(abs(before - after).max()) < 0.1)  # True
```

- `torch.ao.quantization.quantize_dynamic` still runs with a `DeprecationWarning`. Its replacement is `torchao`:
  `quantize_(model, Int8DynamicActivationInt8WeightConfig())`, imported from `torchao.quantization`. *(From the docs, not run.)*
- The deprecation text says "will be removed in 2.10". We are on 2.16 and it is still there. Do not quote that number.
- Other Keras modes in 3.16: `"int4"`, `"float8"`, `"ternary"`, `"gptq"`, `"awq"`. Only `"int8"` was run. Saving a quantised
  model to `.keras` and loading it back works; the file went from 422 KB to 119 KB.

## 20. Seeds and repeatable runs

```python pt
import random

seed = 0
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)  # CPU and GPU
a = torch.randn(2)
torch.manual_seed(seed)
print(torch.equal(a, torch.randn(2)))  # True
torch.use_deterministic_algorithms(True)  # raise if an operation cannot repeat exactly
torch.use_deterministic_algorithms(False)
```

```python tf
keras.utils.set_random_seed(0)  # Python, NumPy and TensorFlow in one call
a = keras.random.normal((2,)).numpy()
keras.utils.set_random_seed(0)
print(np.array_equal(a, keras.random.normal((2,)).numpy()))  # True

# An integer seed gives the same numbers on every call. A SeedGenerator moves on.
print(
    float(keras.random.uniform((), seed=1)) == float(keras.random.uniform((), seed=1))
)
# -> True
gen = keras.random.SeedGenerator(1)
print(
    float(keras.random.uniform((), seed=gen))
    == float(keras.random.uniform((), seed=gen))
)
# -> False
```

- The same PyTorch seed gives **different** numbers on the CPU and on an Apple GPU. Labs that quote numbers must run on the CPU.
- Give `DataLoader` and `random_split` a `generator=torch.Generator().manual_seed(0)` so data order does not depend on how
  many random numbers the model used.
- For strict TensorFlow repeats, call `tf.config.experimental.enable_op_determinism()` once at the start. It also turns off
  automatic XLA.
- Seeds do not carry over between libraries, versions or machines. Say "about 0.97", not "0.9712", unless it comes from `labs/outputs`.

## 21. Apple GPU

```python pt
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = nn.Linear(4, 2).to(device)
x = torch.randn(3, 4, device=device)
print(model(x).detach().cpu().numpy().shape)  # (3, 2)

# Works for CUDA, Apple and others alike
accelerator = torch.accelerator.current_accelerator()
print(accelerator if torch.accelerator.is_available() else "cpu")  # mps  -- on this Mac
```

```python tf
print(tf.config.list_physical_devices("GPU"))  # []
```

- PyTorch: works out of the box. No `float64` on the GPU, so convert NumPy data first. `torch.compile` and `autocast` ran on `mps`.
- A few operations are missing (`torch.ormqr`, for example, raises `NotImplementedError`). The message suggests setting
  `PYTORCH_ENABLE_MPS_FALLBACK=1` to run them on the CPU.
- **TensorFlow 2.22 runs on the CPU on a Mac.** Apple's `tensorflow-metal` plug-in was last released in January 2025 (1.2.0). Its
  table stops at TensorFlow 2.18, and users report that 2.20 broke it. Do not tell learners to install it.
- Keras can use the Apple GPU through PyTorch. With `KERAS_BACKEND=torch` set before `import keras`, `fit` ran on `mps:0`. NumPy
  2.4 printed `DeprecationWarning`s from inside Keras while it ran, so treat this as a side note, not as lab code.

## 22. Differences that change results without an error

### Defaults that differ

| What | PyTorch | TensorFlow / Keras |
|---|---|---|
| Integer literal dtype | `int64` | `int32` |
| Image layout | `NCHW` | `NHWC` |
| Dense / linear weights | `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` | `glorot_uniform` |
| Dense / linear bias | `uniform`, same range as the weights | `zeros` |
| Embedding weights | `N(0, 1)` | `U(-0.05, 0.05)`, about 35 times smaller |
| LSTM forget-gate bias | `uniform` | `1` |
| LSTM recurrent weights | `uniform` | `orthogonal` |
| BatchNorm momentum | `0.1`, the share of the **new** value | `0.99`, the share of the **old** value |
| BatchNorm epsilon | `1e-05` | `0.001` |
| LayerNorm epsilon | `1e-05` | `0.001` |
| SGD learning rate | `0.001` | `0.01` |
| Adam epsilon | `1e-08` | `1e-07` |
| AdamW weight decay | `0.01` | `0.004` |
| RMSprop learning rate | `0.01` | `0.001` |
| RMSprop smoothing | `0.99` (`alpha`) | `0.9` (`rho`) |
| Adagrad starting accumulator | `0` | `0.1` |
| LeakyReLU slope (layer) | `0.01` | `0.3` |
| leaky_relu slope (function) | `0.01` | `0.2` |
| GELU (activation) | `exact` | `exact`, also as `activation="gelu"` |
| gelu (function) | `exact` (`F.gelu`) | `approximate` (`keras.ops.gelu`), unless you pass `approximate=False` |
| Conv padding | `0` | `valid`, the same thing |
| Batch size | `1` (`DataLoader`) | `32` (`fit`) |
| Shuffling | `off` | `on` for arrays, ignored for `tf.data` |
| Standard deviation of [1, 2, 3, 4] | `1.291`, divides by N-1 | `1.118`, divides by N |
| RNN output | `all steps` | `last step` |
| RNN input order | `(time, batch, features)` | `(batch, time, features)` |
| Attention weights returned | `(1, 4, 4)`, averaged over heads | `(1, 2, 4, 4)`, one map per head |
| Image resize antialias | `True` (`v2.Resize`) | `False` (`keras.ops.image.resize`) |

To make a Keras model behave like a PyTorch one, set at least: `BatchNormalization(momentum=0.9, epsilon=1e-5)`,
`LayerNormalization(epsilon=1e-5)`, the optimiser's rate, epsilon and weight decay, and the padding.

### Softmax: inside the loss or outside

PyTorch's `CrossEntropyLoss` always applies softmax. Keras losses assume you already did, unless you say `from_logits=True`.
Getting it wrong never raises an error, and these mistakes are silent:

- **PyTorch:** a softmax layer before `CrossEntropyLoss`. Softmax runs twice, and the model learns slowly.
- **Keras:** no softmax in the model and no `from_logits=True` in the loss. The raw scores are read as probabilities.

The opposite mistake in Keras is caught: when a softmax layer feeds a loss with `from_logits=True`, Keras 3.16 warns and uses the
raw scores, so the loss is right. It only sees this while the loss gets its input straight from the model, as in `fit` or
`loss(y, model(x))`. Numbers that come from `model.predict` are plain arrays, so there softmax runs twice without a word.

```python pt
scores, target = torch.tensor([[2.0, 0.0, -1.0]]), torch.tensor([0])
print(round(F.cross_entropy(scores, target).item(), 4))  # 0.1698  -- right
print(round(F.cross_entropy(scores.softmax(dim=1), target).item(), 4))
# -> 0.6578  -- softmax twice

# Comparing (N, 1) with (N,) silently compares every pair. PyTorch only warns.
prediction, truth = torch.arange(4.0).reshape(4, 1), torch.arange(4.0)
print(F.mse_loss(prediction.squeeze(1), truth).item())  # 0.0  -- without squeeze: 2.5

# Class weights: the mean divides by the sum of the weights.
scores, labels = torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.tensor([0, 1])
print(round(F.cross_entropy(scores, labels, weight=torch.tensor([1.0, 3.0])).item(), 4))
# -> 0.5982
```

```python tf
SCCE = keras.losses.SparseCategoricalCrossentropy
scores, target = np.array([[2.0, 0.0, -1.0]], "float32"), np.array([0])
probs = np.array(keras.ops.softmax(scores))
print(round(float(SCCE(from_logits=True)(target, scores)), 4))  # 0.1698  -- right
print(round(float(SCCE()(target, probs)), 4))  # 0.1698  -- right
print(round(float(SCCE(from_logits=True)(target, probs)), 4))
# -> 0.6578  -- softmax twice
print(round(float(SCCE()(np.array([1]), scores)), 2))  # 16.12  -- no softmax at all

# Keras lines up (N, 1) with (N,) for you.
prediction, truth = np.arange(4.0).reshape(4, 1), np.arange(4.0)
print(float(keras.losses.MeanSquaredError()(truth, prediction)))  # 0.0

# Class weights: the mean divides by the batch size.
model = keras.Sequential(
    [keras.Input((2,)), layers.Dense(2, kernel_initializer="identity")]
)
model.compile(optimizer=keras.optimizers.SGD(0.0), loss=SCCE(from_logits=True))
xs, ys = np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([0, 1])
log = model.fit(xs, ys, class_weight={0: 1.0, 1: 3.0}, verbose=0)
print(round(log.history["loss"][0], 4))  # 1.1964
```

The mistake that Keras catches:

```python tf-warns
loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model = keras.Sequential([keras.Input((3,)), layers.Activation("softmax")])
value = loss(np.array([0]), model(np.array([[2.0, 0.0, -1.0]], "float32")))
assert round(float(value), 4) == 0.1698  # right all the same
```
```text
UserWarning: "`sparse_categorical_crossentropy` received `from_logits=True`, but the `output` argument was produced by a Softmax activation and thus does not represent logits. Was this intended?
```

A loss stuck near 16.12 in Keras is a strong hint of missing `from_logits=True`: it is `-ln(1e-7)`, the smallest probability Keras allows.

### Copying weights between the two

```python both
# Dense kernels are transposed. Conv kernels go from (out, in, h, w) to (h, w, in, out).
torch.manual_seed(0)
conv, fc = nn.Conv2d(3, 4, 3), nn.Linear(4 * 6 * 6, 2)
k_conv, k_fc = layers.Conv2D(4, 3), layers.Dense(2)
k_model = keras.Sequential(
    [
        keras.Input((8, 8, 3)),
        k_conv,
        layers.Permute(
            (3, 1, 2)
        ),  # back to channels first, so Flatten gives the same order
        layers.Flatten(),
        k_fc,
    ]
)
numpy = lambda t: t.detach().numpy()
k_conv.set_weights([numpy(conv.weight).transpose(2, 3, 1, 0), numpy(conv.bias)])
k_fc.set_weights([numpy(fc.weight).T, numpy(fc.bias)])

images = torch.randn(2, 3, 8, 8)
ours = numpy(fc(conv(images).flatten(1)))
theirs = k_model(images.permute(0, 2, 3, 1).numpy()).numpy()
print(np.allclose(ours, theirs, atol=1e-5))  # True
```

### Regularisation

Keras `kernel_regularizer=keras.regularizers.L2(c)` adds `c * sum(w**2)` to the loss, so its gradient is `2 * c * w`. PyTorch's
`weight_decay=d` adds `d * w`. They match when `d = 2 * c`, for plain SGD only.

```python both
start = np.array([[2.0]], "float32")
w = torch.tensor(start, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1, weight_decay=0.2)
(w * 0).sum().backward()
opt.step()

dense = layers.Dense(1, use_bias=False, kernel_regularizer=keras.regularizers.L2(0.1))
model = keras.Sequential([keras.Input((1,)), dense])
dense.set_weights([start])
model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")
model.fit(np.zeros((1, 1)), np.zeros((1, 1)), verbose=0)
print(round(w.item(), 4), round(float(dense.kernel.numpy()[0, 0]), 4))  # 1.96 1.96
```

## 23. Old code and what happens to it now

"Works silently" means no error and no warning, so you will not notice you are using it.

### PyTorch: old code

| Old | Today | Write this instead |
|---|---|---|
| `torch.jit.script(model)` | `AttributeError` | `torch.compile` for speed, `torch.export.export` to save |
| `torch.jit.trace(model, torch.ones(1, 2))` | `AttributeError` | the same |
| `torch.jit.load("model.pt")` | `AttributeError` | re-export with `torch.export` |
| `torch.cuda.amp.autocast()` | `FutureWarning` | `torch.autocast(device_type="cuda")` |
| `torch.cuda.amp.GradScaler()` | `FutureWarning` | `torch.amp.GradScaler("cuda")` |
| `torch.ao.quantization.quantize_dynamic(nn.Sequential(nn.Linear(2, 2)))` | `DeprecationWarning` | `torchao` |
| `torchvision.models.resnet18(pretrained=False)` | `UserWarning` | `resnet18(weights=None)` or `weights=ResNet18_Weights.DEFAULT` |
| `from torchvision.transforms import v2; v2.ToTensor()` | `UserWarning` | `v2.ToImage()` then `v2.ToDtype(torch.float32, scale=True)` |
| `torchvision.transforms.ToTensor()` | `works silently` | the same v2 pair |
| `from torchvision.io import decode_image; decode_image(torch.zeros(1))` | `RuntimeError` | `PIL.Image.open` then `v2.ToImage()` |
| `torchvision.io.read_video("a.mp4")` | `AttributeError` | `torchcodec` |
| `torch.optim.lr_scheduler.ReduceLROnPlateau(opt, verbose=True)` | `TypeError` | print `scheduler.get_last_lr()` |
| `torch.optim.lr_scheduler.StepLR(opt, 1).get_lr()` | `UserWarning` | `get_last_lr()` |
| `nn.init.xavier_uniform(torch.ones(2, 2))` | `FutureWarning` | `nn.init.xavier_uniform_` |
| `nn.utils.clip_grad_norm([torch.ones(1)], 1.0)` | `FutureWarning` | `nn.utils.clip_grad_norm_` |
| `nn.utils.weight_norm(nn.Linear(2, 2))` | `FutureWarning` | `nn.utils.parametrizations.weight_norm` |
| `nn.MSELoss(size_average=False)` | `UserWarning` | `nn.MSELoss(reduction="sum")` |
| `nn.Softmax()(torch.ones(2, 2))` | `UserWarning` | `nn.Softmax(dim=1)` |
| `torch.autograd.Variable(torch.ones(1))` | `works silently` | plain tensors |
| `model.weight.data` | `works silently` | `with torch.no_grad():` or `.detach()` |
| `torch.set_default_tensor_type(torch.FloatTensor)` | `UserWarning` | `torch.set_default_dtype(torch.float32)` |
| `torch.meshgrid(torch.arange(2), torch.arange(2))` | `UserWarning` | add `indexing="ij"` |
| `torch.range(0, 3)` | `UserWarning` | `torch.arange(0, 4)` |
| `torch.qr(torch.eye(2))` | `RuntimeError` | `torch.linalg.qr` |
| `torch.ones(2, 3, 4).T` | `UserWarning` | `.mT` or `.permute(...)` |
| `torch.tensor(torch.ones(1))` | `UserWarning` | `x.detach().clone()` |
| `torch.has_mps` | `UserWarning` | `torch.backends.mps.is_available()` |
| `F.upsample(torch.ones(1, 1, 2, 2), scale_factor=2)` | `UserWarning` | `F.interpolate` |
| `iter(torch.utils.data.DataLoader([1])).next()` | `AttributeError` | `next(iter(loader))` |
| `torch.testing.assert_allclose(torch.ones(1), torch.ones(1))` | `FutureWarning` | `torch.testing.assert_close` |

Two more that matter for old files. `torch.load` refuses checkpoints saved before PyTorch 1.6 unless you pass `weights_only=False`; load
once that way and save again. It also refuses TorchScript archives, with or without that argument: `RuntimeError: TorchScript archives
are no longer supported by torch.load. ...`

### TensorFlow and Keras: old code

`model` is a small `Sequential`, `tmp` a folder, `lite_file` a `.tflite` file.

| Old | Today | Write this instead |
|---|---|---|
| `tf.Session()` | `AttributeError` | nothing, code runs directly |
| `tf.placeholder(tf.float32)` | `AttributeError` | function arguments or `keras.Input` |
| `tf.contrib` | `AttributeError` | gone |
| `tf.estimator` | `AttributeError` | Keras |
| `keras.optimizers.Adam(lr=0.1)` | `ValueError` | `Adam(learning_rate=0.1)` |
| `keras.optimizers.Adam(decay=0.1)` | `UserWarning` | a schedule from `keras.optimizers.schedules`. The argument is **ignored** |
| `keras.optimizers.legacy.Adam()` | `ImportError` | `keras.optimizers.Adam()` |
| `layers.Dense(1, input_shape=(3,))` | `UserWarning` | `keras.Input((3,))` as the first item |
| `layers.LeakyReLU(alpha=0.1)` | `UserWarning` | `negative_slope=0.1` |
| `layers.Embedding(10, 4, input_length=3)` | `UserWarning` | remove `input_length` |
| `layers.BatchNormalization(fused=True)` | `ValueError` | remove `fused` |
| `layers.CuDNNLSTM(3)` | `AttributeError` | `layers.LSTM` |
| `layers.LSTM(3, time_major=True)` | `ValueError` | put the batch first |
| `layers.experimental` | `AttributeError` | `layers.Rescaling`, `layers.RandomFlip` and friends |
| `model.save(tmp + "folder")` | `ValueError` | `model.save("m.keras")` or `model.export("folder")` |
| `model.save(tmp + "m", save_format="tf")` | `ValueError` | the same |
| `model.save(tmp + "m.h5")` | `log warning` | `model.save("m.keras")` |
| `model.save_weights(tmp + "w.h5")` | `ValueError` | a name ending in `.weights.h5` |
| `model.predict_classes` | `AttributeError` | `model.predict(x).argmax(axis=1)` |
| `model.fit_generator` | `AttributeError` | `model.fit` |
| `keras.metrics.Accuracy().reset_states` | `AttributeError` | `reset_state` |
| `keras.losses.MeanSquaredError(reduction="auto")` | `ValueError` | leave `reduction` out |
| `keras.backend.sum(tf.ones(2))` | `AttributeError` | `keras.ops.sum` |
| `keras.preprocessing.text` | `AttributeError` | `layers.TextVectorization` |
| `tf.keras.preprocessing.text.Tokenizer()` | `works silently` | `layers.TextVectorization` |
| `tf.keras.preprocessing.image.ImageDataGenerator()` | `works silently` | `keras.utils.image_dataset_from_directory` and `layers.Random...` |
| `keras.utils.np_utils` | `AttributeError` | `keras.utils.to_categorical` |
| `keras.optimizers.SGD().minimize` | `AttributeError` | `GradientTape` and `apply_gradients` |
| `keras.callbacks.ModelCheckpoint("a.keras", period=1)` | `TypeError` | `save_freq="epoch"` |
| `tf.test.is_gpu_available()` | `log warning` | `tf.config.list_physical_devices("GPU")` |
| `tf.lite.Interpreter(model_path=lite_file)` | `UserWarning` | `ai_edge_litert.interpreter.Interpreter` |

## 24. Twenty-five beginner errors, with the text you see today

Each one was triggered, and the text is copied from the exception. Many differ from the wording in older answers online.
`[...]` marks a cut.

### PyTorch

**1. Wrong input size for a linear layer.** Often after `Flatten`. The first shape is what arrived, the second is the layer.

```python pt-error
net = nn.Sequential(nn.Conv2d(1, 8, 3), nn.Flatten(), nn.Linear(100, 10))
net(torch.randn(4, 1, 28, 28))
```
```text
RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (4x5408 and 100x10)
```
Fix: `nn.Linear(5408, 10)`.

**2. Channels in the wrong place.**

```python pt-error
nn.Conv2d(3, 8, 3)(torch.randn(1, 32, 32, 3))
```
```text
RuntimeError: Given groups=1, weight of size [8, 3, 3, 3], expected input[1, 32, 32, 3] to have 3 channels, but got 32 channels instead
```
Fix: `x.permute(0, 3, 1, 2)`.

**3. NumPy's float64 reaches a float32 layer.**

```python pt-error
nn.Linear(3, 1)(torch.from_numpy(np.zeros((2, 3))))
```
```text
RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float
```
Fix: `.to(torch.float32)`.

**4. Class labels stored as floats.**

```python pt-error
F.cross_entropy(torch.randn(2, 3), torch.tensor([1.0, 2.0]))
```
```text
RuntimeError: expected target dtype to be Long or Byte, but got Float
```
Fix: `labels.long()`.

**5. A label larger than the number of outputs.** Labels start at 0, so three outputs allow 0, 1 and 2.

```python pt-error
F.cross_entropy(torch.randn(2, 3), torch.tensor([1, 3]))
```
```text
IndexError: Target 3 is out of bounds.
```

**6. Binary targets with a different shape.**

```python pt-error
nn.BCEWithLogitsLoss()(torch.randn(2, 1), torch.tensor([1.0, 0.0]))
```
```text
ValueError: Target size (torch.Size([2])) must be the same as input size (torch.Size([2, 1]))
```
Fix: `target.unsqueeze(1)`.

**7. Calling `backward()` twice on one graph.** Usually a loss kept from the previous step.

```python pt-error
w = torch.ones(2, requires_grad=True)
loss = (w**2).sum()
loss.backward()
loss.backward()
```
```text
RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```
Fix: compute the loss again. `retain_graph=True` is rarely the right answer.

**8. Nothing to differentiate.** Frozen weights, a `detach()`, or a loss computed under `no_grad`.

```python pt-error
(torch.ones(2) ** 2).sum().backward()
```
```text
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

**9. Updating a weight by hand outside `no_grad`.**

```python pt-error
w = torch.ones(2, requires_grad=True)
w -= 0.1
```
```text
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
```
Fix: `with torch.no_grad(): w -= 0.1`.

**10. Plotting a tensor that still tracks gradients.**

```python pt-error
torch.ones(2, requires_grad=True).numpy()
```
```text
RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
```

**11. Model and data on different devices.** This text is for an Apple GPU.

```python pt-error
nn.Linear(4, 4).to("mps")(torch.randn(2, 4))
```
```text
RuntimeError: Tensor for argument input is on cpu but expected on mps
```
Fix: `x = x.to(device)`.

**12. Layers in a plain Python list.**

```python pt-error
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [nn.Linear(2, 2)]


torch.optim.SGD(Net().parameters(), lr=0.1)
```
```text
ValueError: optimizer got an empty parameter list
```
Fix: `nn.ModuleList([...])`. If the model has other layers too, there is **no error**: the listed layers never train.

**13. Forgetting `super().__init__()`.**

```python pt-error
class Net(nn.Module):
    def __init__(self):
        self.layer = nn.Linear(2, 2)


Net()
```
```text
AttributeError: cannot assign module before Module.__init__() call
```

**14. Loading weights into a different architecture.**

```python pt-error
nn.Linear(2, 2).load_state_dict(nn.Linear(3, 2).state_dict())
```
```text
RuntimeError: Error(s) in loading state_dict for Linear:
	size mismatch for weight: copying a param with shape torch.Size([2, 3]) from checkpoint, the shape in current model is torch.Size([2, 2]).
```

### TensorFlow and Keras

**15. Mixing integers and floats.**

```python tf-error
tf.constant([1, 2]) + tf.constant([1.5, 2.5])
```
```text
InvalidArgumentError: cannot compute AddV2 as input #1(zero-based) was expected to be a int32 tensor but is a float tensor [Op:AddV2] name:
```
Fix: `tf.cast(x, tf.float32)`.

**16. Changing a tensor in place.**

```python tf-error
t = tf.constant([1, 2])
t[0] = 5
```
```text
TypeError: 'tensorflow.python.framework.ops.EagerTensor' object does not support item assignment
```
Fix: `tf.Variable` and `v[0].assign(5)`, or `tf.where`.

**17. Data with the wrong number of features.**

```python tf-error
model = keras.Sequential([keras.Input((3,)), layers.Dense(1)])
model(np.zeros((2, 4), "float32"))
```
```text
ValueError: Exception encountered when calling Sequential.call().

Input 0 with name 'None' of layer 'dense' is incompatible with the layer: expected axis -1 of input shape to have value 3, but received input with shape (2, 4)

Arguments received by Sequential.call():
  • inputs=tf.Tensor(shape=(2, 4), dtype=float32)
  • training=None
  • mask=None
```

**18. Channels first in a channels-last library.** Height is read as 3, so nothing is left after the convolution.

```python tf-error
keras.Sequential([keras.Input((3, 32, 32)), layers.Conv2D(4, 5)])
```
```text
ValueError: Computed output size would be zero or negative. Received `inputs shape=(None, 3, 32, 32)`, `kernel shape=(5, 5, 32, 4)`, `dilation_rate=[1 1]`, `strides=(1, 1)`, `padding=valid`.
```
Fix: `np.transpose(x, (0, 2, 3, 1))`.

**19. Images without a channel axis.**

```python tf-error
layers.Conv2D(4, 3)(np.zeros((2, 28, 28), "float32"))
```
```text
ValueError: Input 0 with name 'None' of layer 'conv2d' is incompatible with the layer: expected min_ndim=4, found ndim=3. Full shape received: (2, 28, 28)
```
Fix: `x[..., None]`.

**20. Integer labels with the one-hot loss.**

```python tf-error
model = keras.Sequential([keras.Input((3,)), layers.Dense(3, activation="softmax")])
model.compile(optimizer="sgd", loss="categorical_crossentropy")
model.fit(np.zeros((4, 3)), np.array([0, 1, 2, 1]), verbose=0)
```
```text
ValueError: Error when computing loss for output 'categorical_crossentropy'. Received target shape (4,) and prediction shape (4, 3).
Arguments `target` and `output` must have the same rank (ndim). Received: target.shape=(4,), output.shape=(4, 3)
```
Fix: `sparse_categorical_crossentropy`.

**21. A label larger than the number of outputs.** Inside `fit` this line comes at the end of a long `Graph execution error`.

```python tf-error
loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
loss(np.array([3]), np.zeros((1, 3), "float32"))
```
```text
InvalidArgumentError: [...] Received a label value of 3 which is outside the valid range of [0, 3).  Label values: 3 [...]
```

**22. Training before `compile`.**

```python tf-error
model = keras.Sequential([keras.Input((3,)), layers.Dense(1)])
model.fit(np.zeros((4, 3)), np.zeros((4, 1)))
```
```text
ValueError: You must call `compile()` before using the model.
```

**23. A TensorFlow function on a Keras input.**

```python tf-error
tf.reduce_sum(keras.Input((3,)))
```
```text
ValueError: A KerasTensor cannot be used as input to a TensorFlow function. A KerasTensor is a symbolic placeholder for a shape and dtype, used when constructing Keras Functional models or Keras Functions. You can only use it as input to a Keras layer or a Keras operation (from the namespaces `keras.layers` and `keras.ops`). [...]
```
Fix: `keras.ops.sum`.

**24. Forgetting to batch a `tf.data` data set.**

```python tf-error
model = keras.Sequential([keras.Input((3,), name="features"), layers.Dense(1)])
model.compile(optimizer="sgd", loss="mse")
ds = tf.data.Dataset.from_tensor_slices((np.zeros((4, 3)), np.zeros((4, 1))))
model.fit(ds, verbose=0)
```
```text
ValueError: Exception encountered when calling Sequential.call().

Invalid input shape for input Tensor([...]) with name 'features' and path ''. Expected shape (None, 3), but input has incompatible shape (3,)
[...]
```
Fix: `ds.batch(32)`.

**25. Using a gradient tape twice.**

```python tf-error
w = tf.Variable(3.0)
with tf.GradientTape() as tape:
    y = w**2
tape.gradient(y, w)
tape.gradient(y, w)
```
```text
RuntimeError: A non-persistent GradientTape can only be used to compute one set of gradients (or jacobians)
```
Fix: ask for all gradients in one call, `tape.gradient(y, [a, b])`, or use `persistent=True`.

### Mistakes that raise nothing

These cost beginners the most time, so lessons should name them: applying softmax before `CrossEntropyLoss`; leaving out
`from_logits=True`; forgetting `optimizer.zero_grad()`; forgetting `model.eval()`; comparing `(N, 1)` with `(N,)` in PyTorch (a
warning only); passing an attention mask with the wrong meaning; swapping the two arguments of a loss when moving between
libraries; not shuffling a `DataLoader`; and feeding a pretrained model pixels in the wrong range.

## 25. Sources

Opened on 23 December 2026. Used where running code could not settle the question.

- PyTorch 2.16.0 release notes: <https://github.com/pytorch/pytorch/releases/tag/v2.16.0>
- `torch.onnx.export`: <https://docs.pytorch.org/docs/2.16/onnx_export.html>
- Mask meaning, function: <https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html>
- Mask meaning, layer: <https://docs.pytorch.org/docs/2.16/generated/torch.nn.MultiheadAttention.html>
- Apple GPU notes: <https://docs.pytorch.org/docs/2.16/notes/mps.html>
- `torchao` quantisation API: <https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html>
- TensorFlow 2.22.0 release notes: <https://github.com/tensorflow/tensorflow/releases/tag/v2.22.0>
- Moving to Keras 3: <https://keras.io/guides/migrating_to_keras_3/>
- Keras `MultiHeadAttention`: <https://keras.io/api/layers/attention_layers/multi_head_attention/>
- Moving from TensorFlow Lite to LiteRT: <https://developers.google.com/edge/litert/migration>
- `tensorflow-metal` versions: <https://pypi.org/project/tensorflow-metal/>
- Reports that TensorFlow 2.20 broke `tensorflow-metal` (user forum): <https://developer.apple.com/forums/thread/802833>
