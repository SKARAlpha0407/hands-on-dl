/** One network learning one set of points. All the maths of the playground, without any drawing. */
import {
  addPenalty, binaryCrossEntropy, EXTENT, makePoints, Network, optimizers, seeded, shuffle, sigmoid,
  type Optimizer, type Points,
} from '../../../lib/nn';
import { FEATURES, type Config, type FeatureName } from './config';

/** Points to learn from, and as many again that the network never trains on. */
export const POINTS = 100;
export const BATCH = 10;
/** The most entries kept in the history. Beyond it, every other one is dropped. */
const KEPT = 400;

export interface Moment { epoch: number; train: number; test: number }

export interface Response {
  /** Samples along each side of the square map. */
  size: number;
  /** The probability of class 1 at every sample, top row first. */
  chance: Float64Array;
  /** For each hidden layer, one row of neuron answers per sample. */
  layers: Float64Array[];
}

function inputsFor(x: Float64Array, features: readonly FeatureName[]): Float64Array {
  const used = FEATURES.filter((feature) => features.includes(feature.value));
  const count = x.length / 2;
  const out = new Float64Array(count * used.length);
  for (let i = 0; i < count; i++) used.forEach((feature, f) => (out[i * used.length + f] = feature.of(x[i * 2]!, x[i * 2 + 1]!)));
  return out;
}

/** The place on the map of sample i of n along one side. */
export const sampleAt = (i: number, n: number): number => -EXTENT + (2 * EXTENT * i) / (n - 1);

export class Session {
  readonly train: Points;
  readonly test: Points;
  readonly network: Network;
  /** Epochs so far. An epoch shows the network every training point once. */
  epoch = 0;
  history: Moment[] = [];
  /** The share of points on the right side of the shoreline. */
  trainRight = 0;
  testRight = 0;
  /** The numbers grew past what a computer can store, so there is nothing left to train. */
  broken = false;

  #config: Config;
  #optimizer: Optimizer;
  #trainInputs: Float64Array;
  #testInputs: Float64Array;
  #order: Uint32Array;
  #rng;
  #gap = 1;
  #grid: { size: number; inputs: Float64Array } | null = null;

  constructor(config: Config, seeds: { data: number; weights: number }) {
    this.#config = config;
    const rng = seeded(seeds.data);
    const all = makePoints(config.data, POINTS, config.noise, rng);
    this.train = all;
    this.test = makePoints(config.data, POINTS, config.noise, rng);
    this.#trainInputs = inputsFor(this.train.x, config.features);
    this.#testInputs = inputsFor(this.test.x, config.features);
    this.#order = Uint32Array.from({ length: POINTS }, (_, i) => i);
    this.#rng = seeded(seeds.weights);
    this.network = new Network({ sizes: [config.features.length, ...config.hidden, 1], activation: config.activation, rng: this.#rng });
    this.#optimizer = optimizers[config.optimizer](config.rate);
    this.#measure();
  }

  get now(): Moment {
    return this.history.at(-1)!;
  }

  /** Changes how the network learns without starting again. */
  retune(config: Config): void {
    if (config.optimizer !== this.#config.optimizer) this.#optimizer = optimizers[config.optimizer](config.rate);
    this.#optimizer.rate = config.rate;
    this.#config = config;
  }

  learn(epochs: number): void {
    const width = this.#config.features.length;
    const inputs = new Float64Array(BATCH * width);
    const targets = new Float64Array(BATCH);
    for (let n = 0; n < epochs && !this.broken; n++) {
      shuffle(this.#order, this.#rng);
      for (let start = 0; start < POINTS; start += BATCH) {
        for (let i = 0; i < BATCH; i++) {
          const from = this.#order[start + i]!;
          inputs.set(this.#trainInputs.subarray(from * width, (from + 1) * width), i * width);
          targets[i] = this.train.y[from]!;
        }
        const { grad } = binaryCrossEntropy(this.network.forward(inputs, BATCH), targets);
        this.network.zeroGrad();
        this.network.backward(grad);
        addPenalty(this.network.params, this.#config.penalty, this.#config.strength);
        this.#optimizer.step(this.network.params);
      }
      this.epoch++;
      this.#measure();
    }
  }

  #measure(): void {
    const look = (inputs: Float64Array, points: Points) => {
      const scores = this.network.forward(inputs, points.count);
      let right = 0;
      for (let i = 0; i < points.count; i++) if (scores[i]! > 0 === (points.y[i] === 1)) right++;
      return { loss: binaryCrossEntropy(scores, points.y).loss, right: right / points.count };
    };
    const train = look(this.#trainInputs, this.train);
    const test = look(this.#testInputs, this.test);
    if (!Number.isFinite(train.loss) || !Number.isFinite(test.loss)) {
      this.broken = true;
      return;
    }
    this.trainRight = train.right;
    this.testRight = test.right;
    const moment = { epoch: this.epoch, train: train.loss, test: test.loss };
    // The last entry is always the current epoch. The ones before it are evenly spaced.
    if (this.history.length > 1 && this.now.epoch % this.#gap !== 0) this.history.pop();
    this.history.push(moment);
    if (this.history.length > KEPT) {
      this.#gap *= 2;
      this.history = this.history.filter(({ epoch }) => epoch % this.#gap === 0 || epoch === this.epoch);
    }
  }

  /** What the network, and every neuron in it, answers all over the map. */
  response(size: number): Response {
    if (this.#grid?.size !== size) {
      const x = new Float64Array(size * size * 2);
      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) x.set([sampleAt(c, size), -sampleAt(r, size)], (r * size + c) * 2);
      }
      this.#grid = { size, inputs: inputsFor(x, this.#config.features) };
    }
    const chance = this.network.forward(this.#grid.inputs, size * size).map(sigmoid);
    return { size, chance, layers: this.network.layers.slice(0, -1).map((layer) => layer.activity.slice()) };
  }

  /** The probability of class 1 at one place. */
  chanceAt(x1: number, x2: number): number {
    return sigmoid(this.network.forward(inputsFor(Float64Array.of(x1, x2), this.#config.features), 1)[0]!);
  }
}

/** The test loss at its lowest, so far. */
export function bestTest(history: readonly Moment[]): Moment {
  return history.reduce((best, moment) => (moment.test < best.test ? moment : best));
}

/**
 * True when the network has started to learn the training points by heart: the test loss has risen well
 * above its best while the training loss kept falling.
 */
export function overfits(history: readonly Moment[]): boolean {
  const now = history.at(-1)!;
  const best = bestTest(history);
  return now.epoch >= best.epoch + 20 && now.test > best.test * 1.25 && now.test > best.test + 0.03 && now.train < best.train * 0.9;
}
