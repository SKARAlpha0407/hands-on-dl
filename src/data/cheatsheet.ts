/**
 * The order and the words of the cheatsheet. The code is in labs/cheatsheet/cheatsheet_pytorch.py and
 * cheatsheet_tensorflow.py, in the regions named here, and what it printed is in labs/cheatsheet/outputs/.
 * Every claim in a note is either shown by those outputs or by a block that CI runs in docs/API-NOTES.md.
 */
export interface Topic { region: string; title: string; /** What to watch out for. Names from code go in `backticks`. */ note?: string }
export interface Section { id: string; title: string; topics: Topic[] }

export const cheatsheet: readonly Section[] = [
  {
    id: 'start', title: 'Start a program', topics: [
      { region: 'imports', title: 'Imports', note: 'Keras is the library you build models with, and here it runs on TensorFlow. Write `import keras`, not `from tensorflow.keras`.' },
      { region: 'seed', title: 'Repeat a run', note: 'The same seed gives different numbers in the two frameworks.' },
      { region: 'device', title: 'Use a graphics card', note: 'On a Mac, PyTorch can use the Apple chip: its device is called `"mps"`. TensorFlow uses the processor there.' },
    ],
  },
  {
    id: 'tensors', title: 'Tensors', topics: [
      { region: 'create', title: 'Make a tensor', note: 'Whole numbers become `int64` in PyTorch and `int32` in TensorFlow.' },
      { region: 'reshape', title: 'Change the shape' },
      { region: 'reduce', title: 'Sum, average, largest', note: 'PyTorch says `dim`, TensorFlow says `axis`. The numbered axis is the one that disappears.' },
      { region: 'convert', title: 'To and from NumPy', note: 'NumPy makes `float64` by default, and PyTorch keeps it. Layers want `float32`.' },
    ],
  },
  {
    id: 'gradients', title: 'Gradients', topics: [
      { region: 'gradient', title: 'The slope of a loss', note: 'PyTorch adds to the old gradient until you clear it. A TensorFlow tape hands you a new one each time.' },
    ],
  },
  {
    id: 'models', title: 'Models', topics: [
      { region: 'sequential', title: 'A stack of layers', note: 'PyTorch asks for inputs and outputs of every layer. Keras works out the inputs.' },
      { region: 'model-class', title: 'A model of your own', note: 'You write `forward` in PyTorch and `call` in Keras. In both, use the model like a function: `model(x)`.' },
      { region: 'freeze', title: 'Freeze a layer', note: 'With batch norm in the frozen part, PyTorch also needs `eval()` on it, or its running averages keep moving.' },
    ],
  },
  {
    id: 'data', title: 'Data', topics: [
      { region: 'batches', title: 'Shuffled batches', note: 'Shuffle before you batch. Later sections use these variables.' },
    ],
  },
  {
    id: 'losses', title: 'Losses', topics: [
      { region: 'loss-classes', title: 'One of several classes', note: 'PyTorch takes `(scores, answer)`, Keras takes `(answer, scores)`. Neither model should end in softmax here.' },
      { region: 'loss-yes-no', title: 'Yes or no' },
      { region: 'loss-number', title: 'A number' },
    ],
  },
  {
    id: 'training', title: 'Training', topics: [
      { region: 'train', title: 'The training loop', note: 'The printed losses differ in kind: the last batch in PyTorch, the average of the epoch in Keras.' },
      { region: 'evaluate', title: 'Score on new data', note: 'In PyTorch you switch the mode yourself, and back with `model.train()`.' },
      { region: 'predict', title: 'From scores to a class' },
      { region: 'schedule', title: 'Lower the learning rate over time' },
      { region: 'clip', title: 'Limit the size of a gradient' },
      { region: 'early-stopping', title: 'Stop when it no longer helps', note: 'PyTorch has no ready-made version. This one runs on five made-up validation losses.' },
    ],
  },
  {
    id: 'overfitting', title: 'Against overfitting', topics: [
      { region: 'dropout', title: 'Dropout', note: 'What survives is scaled up, so that the total stays about the same.' },
      { region: 'weight-decay', title: 'Weight decay', note: 'Use `AdamW`. In PyTorch, `weight_decay` on plain `Adam` means something else.' },
    ],
  },
  {
    id: 'layers', title: 'Layers for pictures and text', topics: [
      { region: 'convolution', title: 'Convolution', note: 'Channels come first in PyTorch and last in Keras.' },
      { region: 'embedding', title: 'Words as vectors' },
      { region: 'lstm', title: 'A recurrent layer', note: 'Keras returns only the last step unless you ask for all of them.' },
      { region: 'attention', title: 'Attention', note: 'A mask means the opposite in these two layers: `True` is blocked in PyTorch and allowed in Keras. A mistake raises no error.' },
    ],
  },
  {
    id: 'saving', title: 'Save and load', topics: [
      { region: 'save', title: 'A trained model', note: 'PyTorch saves the weights, so you build the same model first. Keras saves the layers as well.' },
    ],
  },
];
