/**
 * A small fully connected network with backpropagation, on plain typed arrays.
 *
 *   const net = new Network({ sizes: [2, 4, 1], activation: 'tanh', rng: seeded(1) });
 *   const outputs = net.forward(inputs, rows);           // inputs: rows * 2 numbers, one row after another
 *   const { loss, grad } = binaryCrossEntropy(outputs, targets);
 *   net.zeroGrad();
 *   net.backward(grad);
 *   optimizer.step(net.params);
 */
import { activations, type ActivationName } from './activations';
import { gaussian, type Rng } from './random';

/** One array of learnable numbers with its gradient. */
export interface Param { kind: 'weight' | 'bias'; value: Float64Array; grad: Float64Array }

/** Draws one starting weight for a layer with this many inputs and outputs. */
export type Init = (inputs: number, outputs: number, rng: Rng) => number;

/** Good for ReLU: the width of the draw makes up for the half of the signal that ReLU removes. */
export const he: Init = (inputs, _outputs, rng) => gaussian(rng) * Math.sqrt(2 / inputs);
/** Good for tanh and sigmoid: keeps the signal about the same size from layer to layer. */
export const xavier: Init = (inputs, outputs, rng) => (2 * rng() - 1) * Math.sqrt(6 / (inputs + outputs));

export interface NetworkOptions {
  /** Inputs, then the neurons in each hidden layer, then outputs: [2, 4, 1]. */
  sizes: readonly number[];
  /** Used by every hidden layer. */
  activation: ActivationName;
  /** Used by the last layer. The default, linear, suits every loss in ./losses. */
  outputActivation?: ActivationName;
  /** Starting weights. The default is `he` for the ReLU family and `xavier` for the rest. Biases start at 0. */
  init?: Init;
  rng: Rng;
}

export class Dense {
  /** weights.value[o * inputs + i] connects input i to neuron o. */
  readonly weights: Param;
  readonly bias: Param;
  #rows = 0;
  #x: Float64Array = new Float64Array(0);
  #z = new Float64Array(0);
  #a = new Float64Array(0);

  constructor(readonly inputs: number, readonly outputs: number, readonly activation: ActivationName, init: Init, rng: Rng) {
    const param = (kind: Param['kind'], length: number): Param => ({ kind, value: new Float64Array(length), grad: new Float64Array(length) });
    this.weights = param('weight', inputs * outputs);
    this.bias = param('bias', outputs);
    for (let i = 0; i < this.weights.value.length; i++) this.weights.value[i] = init(inputs, outputs, rng);
  }

  /** What each neuron answered in the last forward pass: one row of `outputs` numbers per example. */
  get activity(): Float64Array {
    return this.#a.subarray(0, this.#rows * this.outputs);
  }

  forward(x: Float64Array, rows: number): Float64Array {
    const { inputs, outputs } = this;
    if (x.length !== rows * inputs) throw new Error(`This layer needs ${rows} rows of ${inputs} numbers, but got ${x.length} numbers.`);
    if (this.#a.length < rows * outputs) {
      this.#z = new Float64Array(rows * outputs);
      this.#a = new Float64Array(rows * outputs);
    }
    this.#rows = rows;
    this.#x = x;
    const w = this.weights.value;
    const b = this.bias.value;
    const { f } = activations[this.activation];
    for (let r = 0; r < rows; r++) {
      for (let o = 0; o < outputs; o++) {
        let z = b[o]!;
        for (let i = 0; i < inputs; i++) z += w[o * inputs + i]! * x[r * inputs + i]!;
        this.#z[r * outputs + o] = z;
        this.#a[r * outputs + o] = f(z);
      }
    }
    return this.activity;
  }

  /** Takes the gradient of the loss for this layer's answers, adds to the parameters' gradients, and
      returns the gradient for its inputs. */
  backward(dA: Float64Array): Float64Array {
    const { inputs, outputs } = this;
    if (dA.length !== this.#rows * outputs) throw new Error(`backward() needs ${this.#rows * outputs} numbers, one per output of the last forward pass, but got ${dA.length}.`);
    const dX = new Float64Array(this.#rows * inputs);
    const w = this.weights.value;
    const dW = this.weights.grad;
    const dB = this.bias.grad;
    const { slope } = activations[this.activation];
    for (let r = 0; r < this.#rows; r++) {
      for (let o = 0; o < outputs; o++) {
        const at = r * outputs + o;
        const dZ = dA[at]! * slope(this.#z[at]!, this.#a[at]!);
        dB[o]! += dZ;
        for (let i = 0; i < inputs; i++) {
          dW[o * inputs + i]! += dZ * this.#x[r * inputs + i]!;
          dX[r * inputs + i]! += dZ * w[o * inputs + i]!;
        }
      }
    }
    return dX;
  }
}

export class Network {
  readonly layers: readonly Dense[];
  /** Every weight and bias array, first layer first. */
  readonly params: readonly Param[];

  constructor({ sizes, activation, outputActivation = 'linear', init, rng }: NetworkOptions) {
    if (sizes.length < 2 || sizes.some((size) => !Number.isInteger(size) || size < 1)) {
      throw new Error(`A network needs at least an input and an output size, all whole numbers above 0. Got [${sizes.join(', ')}].`);
    }
    this.layers = sizes.slice(1).map((outputs, i) => {
      const own = i === sizes.length - 2 ? outputActivation : activation;
      return new Dense(sizes[i]!, outputs, own, init ?? (own === 'relu' || own === 'leakyRelu' ? he : xavier), rng);
    });
    this.params = this.layers.flatMap((layer) => [layer.weights, layer.bias]);
  }

  /** The answers for `rows` examples. The array is reused by the next call, so copy it to keep it. */
  forward(x: Float64Array, rows: number): Float64Array {
    return this.layers.reduce((signal, layer) => layer.forward(signal, rows), x);
  }

  /** Adds to every parameter's gradient, for the last forward pass. Returns the gradient for the inputs. */
  backward(gradOfOutputs: Float64Array): Float64Array {
    return this.layers.reduceRight((grad, layer) => layer.backward(grad), gradOfOutputs);
  }

  zeroGrad(): void {
    for (const { grad } of this.params) grad.fill(0);
  }
}
