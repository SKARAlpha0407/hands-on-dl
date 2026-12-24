/**
 * Guided experiments. tests/unit/game-playground.test.ts trains every one of them with several
 * different points and weights and checks that what the text promises is what happens.
 */
import { DEFAULTS, type Config } from './config';

export interface Experiment {
  id: string;
  title: string;
  /** What is set up, and what to look for. */
  before: string;
  /** What you will have seen, why, and what to change next. */
  after: string;
  config: Config;
}

const setup = (changes: Partial<Config>): Config => ({ ...DEFAULTS, ...changes });

export const EXPERIMENTS: readonly Experiment[] = [
  {
    id: 'line',
    title: 'One straight shoreline',
    before: 'There is no hidden layer here, so the shoreline can only be a straight line. Can a straight line split these four corners?',
    after: 'It cannot. The loss stays close to 0.69, which is what a network scores when it answers 50% everywhere. Add a layer, give it 4 neurons, and run it again.',
    config: setup({ data: 'corners', hidden: [] }),
  },
  {
    id: 'clue',
    title: 'A better clue',
    before: 'The same four corners, still without a hidden layer, but with one more input: x₁ times x₂. That product is positive in two opposite corners and negative in the other two.',
    after: 'About 50 epochs are enough. Finding helpful inputs by hand is called feature engineering. A hidden layer learns combinations like this one by itself.',
    config: setup({ data: 'corners', hidden: [], features: ['x1', 'x2', 'x1x2'] }),
  },
  {
    id: 'linear',
    title: 'Layers that add nothing',
    before: 'Two hidden layers with 4 neurons each, but no activation function between them. Is that enough to surround an island with water?',
    after: 'No. Without an activation function, any stack of layers works out to one straight line, so the loss stays near 0.69. Set the activation to Tanh and run it again.',
    config: setup({ activation: 'linear', hidden: [4, 4] }),
  },
  {
    id: 'heart',
    title: 'Learning by heart',
    before: 'Noisy points and a network with more weights than it needs. Let it run for 200 epochs and compare the two curves in the loss chart.',
    after: 'The training loss keeps falling, but the test loss turns around and climbs. The network is bending its shoreline around single points. This is overfitting. Set regularisation to L2 with strength 0.01 and run it again: the test loss stays down.',
    config: setup({ data: 'moons', noise: 0.4, hidden: [6, 6, 6], optimizer: 'adam', rate: 0.03, strength: 0.01 }),
  },
  {
    id: 'stride',
    title: 'Steps that are too long',
    before: 'Two arms of a spiral, trained with a learning rate of 3. Watch the loss chart for 200 epochs.',
    after: 'The loss jumps about instead of settling, because the steps overshoot. Try a rate of 0.003, which barely gets anywhere in 200 epochs, and then 0.3, which does well.',
    config: setup({ data: 'spiral', hidden: [6, 6, 6], rate: 3 }),
  },
  {
    id: 'deep',
    title: 'A signal that fades',
    before: 'Four hidden layers with the sigmoid activation. The correction for each layer has to travel back through all the layers after it.',
    after: 'The loss does not leave 0.69. Sigmoid shrinks the correction at every layer, so almost nothing reaches the first ones. This is the vanishing gradient problem. Switch the activation to Tanh and run it again.',
    config: setup({ hidden: [4, 4, 4, 4], activation: 'sigmoid' }),
  },
];
