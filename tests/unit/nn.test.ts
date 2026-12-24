import { describe, expect, it } from 'vitest';
import {
  activations, adam, addPenalty, binaryCrossEntropy, gaussian, he, makePoints, momentum, mse, Network, numericalGradient,
  seeded, sgd, shuffle, sigmoid, softmax, softmaxCrossEntropy, xavier,
  type ActivationName, type DatasetName, type LossResult, type Optimizer,
} from '../../src/lib/nn';

const close = (actual: ArrayLike<number>, expected: ArrayLike<number>, digits = 9) => {
  expect(actual).toHaveLength(expected.length);
  for (let i = 0; i < expected.length; i++) expect(actual[i]).toBeCloseTo(expected[i]!, digits);
};

describe('random numbers', () => {
  it('repeats for the same seed and differs for another', () => {
    const draw = (seed: number) => Array.from({ length: 5 }, seeded(seed));
    expect(draw(7)).toEqual(draw(7));
    expect(draw(7)).not.toEqual(draw(8));
  });

  it('is uniform on [0, 1) and normal with mean 0 and deviation 1', () => {
    const rng = seeded(1);
    const n = 40_000;
    const uniform = Array.from({ length: n }, rng);
    const normal = Array.from({ length: n }, () => gaussian(rng));
    const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / n;
    expect(Math.min(...uniform)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...uniform)).toBeLessThan(1);
    expect(mean(uniform)).toBeCloseTo(0.5, 1);
    expect(Math.abs(mean(normal))).toBeLessThan(0.02);
    expect(Math.abs(mean(normal.map((v) => v * v)) - 1)).toBeLessThan(0.03);
    expect(normal.every(Number.isFinite)).toBe(true);
  });

  it('shuffles without losing anything', () => {
    const items = shuffle(Array.from({ length: 50 }, (_, i) => i), seeded(3));
    expect(items).not.toEqual([...items].sort((a, b) => a - b));
    expect([...items].sort((a, b) => a - b)).toEqual(Array.from({ length: 50 }, (_, i) => i));
  });
});

describe('activations', () => {
  it.each(Object.keys(activations) as ActivationName[])('%s has the slope that finite differences measure', (name) => {
    const { f, slope } = activations[name];
    for (const z of [-3.1, -0.7, 0.4, 2.6]) {
      expect(slope(z, f(z))).toBeCloseTo((f(z + 1e-6) - f(z - 1e-6)) / 2e-6, 6);
    }
  });

  it('keeps sigmoid finite at the extremes', () => {
    expect(sigmoid(0)).toBe(0.5);
    expect(sigmoid(1000)).toBe(1);
    expect(sigmoid(-1000)).toBe(0);
    expect(sigmoid(-30)).toBeCloseTo(Math.exp(-30), 20);
  });
});

/** A 2-3-2 tanh network with fixed weights. The expected numbers below were computed with PyTorch 2.16.0 (float64, autograd). */
const X = Float64Array.of(1, 2, -0.5, 0.3, 0.7, -1.1);
function referenceNet() {
  const net = new Network({ sizes: [2, 3, 2], activation: 'tanh', rng: seeded(0) });
  const [w1, b1, w2, b2] = net.params;
  w1!.value.set([0.5, -0.3, 0.8, 0.1, -0.6, 0.9]);
  b1!.value.set([0.1, -0.2, 0.05]);
  w2!.value.set([0.4, -0.7, 0.2, 0.3, 0.6, -0.5]);
  b2!.value.set([0, 0.15]);
  return net;
}
const OUTPUTS = [-0.295169011196, 0.124280242182, 0.376778800497, -0.505428305935, -0.0856389947924, 0.930959742967];
const FROM_TORCH: [name: string, loss: (out: Float64Array) => LossResult, value: number, grads: number[][]][] = [
  ['mean squared error', (out) => mse(out, [1, 0, 0, 1, 0.5, 0.5]), 0.771647387876, [
    [-0.126947769413, -0.326854024617, 0.472319509985, 0.0495650893115, -0.144112482357, 0.0258996484116],
    [-0.275086962346, 0.106635681472, 0.136448283049],
    [-0.156993435069, -0.399216738998, -0.125922456862, 0.211937427172, 0.321304393088, -0.36731632308],
    [-0.501343068497, -0.316729440262]]],
  ['softmax cross-entropy', (out) => softmaxCrossEntropy(out, [0, 1, 1], 2), 0.820688638438, [
    [-0.0276876441503, -0.0391345259097, 0.182950888442, 0.343855612269, -0.0868646489228, -0.0602998763527],
    [0.00724009504525, -0.187146095691, 0.0898060570472],
    [0.00228555128973, -0.233359329959, -0.118286983278, -0.00228555128973, 0.233359329959, 0.118286983278],
    [0.123206126613, -0.123206126613]]],
  ['binary cross-entropy', (out) => binaryCrossEntropy(out, [1, 0, 0, 1, 1, 1]), 0.759103851793, [
    [-0.0352564247618, 0.00990684150187, 0.136812034458, 0.0715034624768, -0.0417413762873, -0.0221253173087],
    [-0.0318413142237, 0.00105694630422, 0.0336210631997],
    [-0.0799984469116, -0.13567062343, 0.0495887009047, -0.00627550898688, 0.100804141911, 0.0590815748468],
    [-0.0835936396191, -0.0625723442931]]],
];

describe('the network against PyTorch', () => {
  it.each(FROM_TORCH)('%s: same outputs, loss and gradients', (_name, loss, value, grads) => {
    const net = referenceNet();
    const out = net.forward(X, 3);
    close(out, OUTPUTS);
    const result = loss(out);
    expect(result.loss).toBeCloseTo(value, 10);
    net.backward(result.grad);
    net.params.forEach((param, i) => close(param.grad, grads[i]!));
  });

  it.each<[string, Optimizer, number[]]>([
    ['SGD', sgd(0.1), [0.3520627414, -1.6256096023]],
    ['momentum', momentum(0.1), [-0.9657455546, -0.9954462343]],
    ['Adam', adam(0.1), [1.00450741233, -1.50242909618]],
  ])('%s: same place after five steps down a tilted valley', (_name, optimizer, end) => {
    const p = { value: Float64Array.of(1.5, -2), grad: new Float64Array(2) };
    for (let i = 0; i < 5; i++) {
      const [a, b] = p.value as unknown as [number, number];
      p.grad.set([3 * a + 0.2 * b, 0.5 * b + 0.2 * a]);
      optimizer.step([p]);
    }
    close(p.value, end);
  });
});

describe('gradients against finite differences', () => {
  const rows = 6;
  const inputs = Float64Array.from({ length: rows * 3 }, ((rng) => () => 2 * gaussian(rng))(seeded(5)));
  const losses: Record<string, (out: Float64Array) => LossResult> = {
    mse: (out) => mse(out, Float64Array.from(out, (_, i) => Math.sin(i))),
    'binary cross-entropy': (out) => binaryCrossEntropy(out, Float64Array.from(out, (_, i) => i % 2)),
    'softmax cross-entropy': (out) => softmaxCrossEntropy(out, [0, 1, 1, 0, 1, 0], 2),
  };
  const cases = (Object.keys(activations) as ActivationName[]).flatMap((activation) =>
    Object.keys(losses).map((loss) => [activation, loss] as const));

  it.each(cases)('%s with %s, for every weight, bias and input', (activation, loss) => {
    const net = new Network({ sizes: [3, 5, 4, 2], activation, rng: seeded(9) });
    const measure = () => losses[loss]!(net.forward(inputs, rows)).loss;
    const { grad } = losses[loss]!(net.forward(inputs, rows));
    net.zeroGrad();
    const gradOfInputs = net.backward(grad);
    for (const param of net.params) close(param.grad, numericalGradient(measure, param.value), 6);
    close(gradOfInputs, numericalGradient(measure, inputs), 6);
  });

  it.each(['l1', 'l2'] as const)('%s penalty', (kind) => {
    const net = new Network({ sizes: [2, 3, 1], activation: 'tanh', rng: seeded(2) });
    net.zeroGrad();
    addPenalty(net.params, kind, 0.3);
    const grads = net.params.map((param) => param.grad.slice());
    net.params.forEach((param, i) => {
      if (param.kind === 'bias') return expect([...grads[i]!]).toEqual([...param.value].map(() => 0));
      close(grads[i]!, numericalGradient(() => addPenalty(net.params, kind, 0.3), param.value), 6);
    });
  });

  it('adds up over several backward passes until zeroGrad', () => {
    const net = referenceNet();
    const once = () => net.backward(mse(net.forward(X, 3), [1, 0, 0, 1, 0.5, 0.5]).grad);
    once();
    const single = net.params[0]!.grad.slice();
    once();
    close(net.params[0]!.grad, single.map((g) => 2 * g));
    net.zeroGrad();
    expect(net.params.every((param) => param.grad.every((g) => g === 0))).toBe(true);
  });
});

describe('losses', () => {
  it('start where theory says: ln 2 for two classes, ln 10 for ten', () => {
    expect(binaryCrossEntropy([0, 0], [0, 1]).loss).toBeCloseTo(Math.log(2), 12);
    expect(softmaxCrossEntropy(new Float64Array(10), [4], 10).loss).toBeCloseTo(Math.log(10), 12);
  });

  it('stay finite when the network is very sure and very wrong', () => {
    expect(binaryCrossEntropy([1000, -1000], [0, 1]).loss).toBe(1000);
    expect(softmaxCrossEntropy(Float64Array.of(1000, 0), [1], 2).loss).toBe(1000);
    close(softmax([1000, 1000, -1000]), [0.5, 0.5, 0]);
  });

  it('refuse shapes and labels that do not fit', () => {
    expect(() => mse([1, 2], [1])).toThrow(/one target per output/);
    expect(() => softmaxCrossEntropy(new Float64Array(5), [0, 1], 2)).toThrow(/2 rows of 2/);
    expect(() => softmaxCrossEntropy(new Float64Array(2), [2], 2)).toThrow(/Label 2/);
  });
});

describe('the network', () => {
  it('starts with weights of the size each rule promises', () => {
    const spread = (init: typeof he) => {
      const rng = seeded(4);
      const draws = Array.from({ length: 20_000 }, () => init(50, 30, rng));
      return draws.reduce((sum, w) => sum + w * w, 0) / draws.length;
    };
    expect(spread(he)).toBeCloseTo(2 / 50, 2);
    expect(spread(xavier)).toBeCloseTo(2 / 80, 2);
  });

  it('gives the same answers for one big batch as for single rows', () => {
    const net = new Network({ sizes: [2, 4, 1], activation: 'relu', rng: seeded(1) });
    const all = net.forward(X, 3).slice();
    const single = [0, 1, 2].map((r) => net.forward(X.slice(r * 2, r * 2 + 2), 1)[0]!);
    close(all, single, 12);
    expect(net.layers[0]!.activity).toHaveLength(4);
  });

  it('says what is wrong with a bad shape', () => {
    expect(() => new Network({ sizes: [2], activation: 'tanh', rng: seeded(1) })).toThrow(/at least an input and an output/);
    expect(() => new Network({ sizes: [2, 0, 1], activation: 'tanh', rng: seeded(1) })).toThrow(/above 0/);
    const net = new Network({ sizes: [2, 1], activation: 'tanh', rng: seeded(1) });
    expect(() => net.forward(new Float64Array(3), 1)).toThrow(/1 rows of 2 numbers/);
    net.forward(new Float64Array(2), 1);
    expect(() => net.backward(new Float64Array(2))).toThrow(/one per output/);
  });

  it('cannot learn XOR without a hidden layer, and can with one', () => {
    const x = Float64Array.of(0, 0, 0, 1, 1, 0, 1, 1);
    const y = [0, 1, 1, 0];
    const train = (sizes: number[]) => {
      const net = new Network({ sizes, activation: 'tanh', rng: seeded(6) });
      const optimizer = adam(0.05);
      for (let i = 0; i < 1000; i++) {
        const { grad } = binaryCrossEntropy(net.forward(x, 4), y);
        net.zeroGrad();
        net.backward(grad);
        optimizer.step(net.params);
      }
      return binaryCrossEntropy(net.forward(x, 4), y).loss;
    };
    expect(train([2, 1])).toBeCloseTo(Math.log(2), 3);
    expect(train([2, 4, 1])).toBeLessThan(0.02);
  });
});

describe('datasets', () => {
  const names: DatasetName[] = ['clumps', 'ring', 'corners', 'moons', 'spiral'];

  it.each(names)('%s: balanced, on the map, repeatable, and changed by the seed', (name) => {
    for (const noise of [0, 0.5]) {
      const points = makePoints(name, 200, noise, seeded(1));
      expect(points.y.reduce((a, b) => a + b, 0)).toBe(100);
      expect(points.x.every((v) => Math.abs(v) <= 2)).toBe(true);
      expect(points).toEqual(makePoints(name, 200, noise, seeded(1)));
      expect(points.x).not.toEqual(makePoints(name, 200, noise, seeded(2)).x);
    }
  });

  it('without noise, follow the rule their name promises', () => {
    const each = (name: DatasetName, check: (a: number, b: number, label: number) => boolean) => {
      const { count, x, y } = makePoints(name, 400, 0, seeded(3));
      for (let i = 0; i < count; i++) expect(check(x[i * 2]!, x[i * 2 + 1]!, y[i]!)).toBe(true);
    };
    each('ring', (a, b, label) => (Math.hypot(a, b) < 1 ? 1 : 0) === label);
    each('corners', (a, b, label) => (a * b > 0 ? 1 : 0) === label);
  });
});
