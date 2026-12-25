/** The rules of Training Clinic: a real 16-12-4 network, six faults and five tests. No DOM. */

export type Rng = () => number;
export type Fault = 'labels' | 'pixels' | 'softmax' | 'frozen' | 'rate' | 'tag';
export type TestId = 'look' | 'first' | 'batch' | 'gauges' | 'swap';
export const FAULTS: readonly Fault[] = ['labels', 'pixels', 'softmax', 'frozen', 'rate', 'tag'];
export const FAULT_NAMES: Record<Fault, string> = {
  labels: 'Labels moved one row',
  pixels: 'Pixels left at 0 to 255',
  softmax: 'Softmax applied twice',
  frozen: 'First layer frozen',
  rate: 'Learning rate far too high',
  tag: 'Shortcut: a mark beside the shape',
};
export const TESTS: readonly TestId[] = ['look', 'first', 'batch', 'gauges', 'swap'];
export const TEST_NAMES: Record<TestId, string> = {
  look: 'Look at a batch', first: 'Read the first loss', batch: 'Learn one batch', gauges: 'Update ratios', swap: 'Swap the marks',
};
export const COSTS: Record<TestId, number> = { look: 4, first: 1, batch: 2, gauges: 3, swap: 4 };
export const BUDGET = 9;
export const CLASS_NAMES = ['bar', 'post', 'slash', 'ring'] as const;

const D = 16, H = 12, K = 4;
const SHAPES = [
  [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0],
];

export interface Data { X: number[][]; y: number[] }
export interface Net { W1: number[]; b1: number[]; W2: number[]; b2: number[] }
export interface Case { train: Data; fresh: Data; start: Net }

const noise = (rng: Rng) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());

function pictures(n: number, rng: Rng): Data {
  const y = Array.from({ length: n }, () => Math.floor(rng() * K));
  const X = y.map((label) => SHAPES[label]!.map((ink) => Math.min(1, Math.max(0, 0.8 * ink + 0.1 + 0.45 * noise(rng)))));
  return { X, y };
}

export function makeCase(rng: Rng): Case {
  const table = (size: number) => Array.from({ length: size }, () => 0.3 * noise(rng));
  return {
    train: pictures(128, rng),
    fresh: pictures(200, rng),
    start: { W1: table(D * H), b1: new Array<number>(H).fill(0), W2: table(H * K), b2: new Array<number>(K).fill(0) },
  };
}

/** The right edge holds no part of any shape, so a mark there is a free clue. */
const SPARE = [2, 3, 11, 15];

/** Lights one of four spare pixels, which one depending on a class number. */
export const withTag = (data: Data, label: (y: number) => number): Data => ({
  y: data.y,
  X: data.X.map((row, i) => {
    const out = [...row];
    SPARE.forEach((pixel, k) => (out[pixel] = Number(k === label(data.y[i]!))));
    return out;
  }),
});

/** The training rows as the model of this faulty run receives them. */
export function fed(c: Case, fault: Fault | null): Data {
  const { X, y } = c.train;
  if (fault === 'labels') return { X, y: y.map((_, i) => y[(i + y.length - 1) % y.length]!) };
  if (fault === 'pixels') return { X: X.map((row) => row.map((v) => 255 * v)), y };
  if (fault === 'tag') return withTag(c.train, (label) => label);
  return c.train;
}

function softmax(z: number[]): number[] {
  const top = Math.max(...z);
  const e = z.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

function forward(net: Net, x: number[]): { hidden: number[]; scores: number[] } {
  const hidden = net.b1.map((b, j) => {
    let z = b;
    for (let i = 0; i < D; i++) z += x[i]! * net.W1[i * H + j]!;
    return Math.max(0, z);
  });
  const scores = net.b2.map((b, k) => hidden.reduce((z, a, j) => z + a * net.W2[j * K + k]!, b));
  return { hidden, scores };
}

/** One step of gradient descent on the rows given. Returns the loss before the step. */
export function step(net: Net, data: Data, rows: number[], fault: Fault | null): number {
  const g: Net = { W1: new Array<number>(D * H).fill(0), b1: new Array<number>(H).fill(0), W2: new Array<number>(H * K).fill(0), b2: new Array<number>(K).fill(0) };
  let loss = 0;
  for (const r of rows) {
    const x = data.X[r]!;
    const label = data.y[r]!;
    const { hidden, scores } = forward(net, x);
    const inner = fault === 'softmax' ? softmax(scores) : scores;
    const p = softmax(inner);
    loss -= Math.log(Math.max(p[label]!, 1e-12)) / rows.length;
    let slope = p.map((v, k) => (v - Number(k === label)) / rows.length);
    if (fault === 'softmax') {
      const mean = slope.reduce((a, v, k) => a + v * inner[k]!, 0);
      slope = slope.map((v, k) => inner[k]! * (v - mean));
    }
    for (let k = 0; k < K; k++) g.b2[k]! += slope[k]!;
    for (let j = 0; j < H; j++) {
      let back = 0;
      for (let k = 0; k < K; k++) {
        g.W2[j * K + k]! += hidden[j]! * slope[k]!;
        back += net.W2[j * K + k]! * slope[k]!;
      }
      if (hidden[j] === 0) continue;
      g.b1[j]! += back;
      for (let i = 0; i < D; i++) g.W1[i * H + j]! += x[i]! * back;
    }
  }
  const rate = fault === 'rate' ? 30 : 0.3;
  for (const key of ['W1', 'b1', 'W2', 'b2'] as const) {
    if (fault === 'frozen' && (key === 'W1' || key === 'b1')) continue;
    for (let i = 0; i < net[key].length; i++) net[key][i]! -= rate * g[key][i]!;
  }
  return loss;
}

const copy = (n: Net): Net => ({ W1: [...n.W1], b1: [...n.b1], W2: [...n.W2], b2: [...n.b2] });
const range = (from: number, n: number) => Array.from({ length: n }, (_, i) => from + i);

export function train(c: Case, fault: Fault | null): Net {
  const net = copy(c.start);
  const data = fed(c, fault);
  for (let epoch = 0; epoch < 12; epoch++) for (let first = 0; first < 128; first += 16) step(net, data, range(first, 16), fault);
  return net;
}

export function accuracy(net: Net, data: Data): number {
  return data.X.filter((x, i) => {
    const s = forward(net, x).scores;
    return s.indexOf(Math.max(...s)) === data.y[i];
  }).length / data.y.length;
}

/** What the player is told at the start: the last training loss, and the score on
 * new pictures, which carry no mark. */
export function report(c: Case, fault: Fault | null): { loss: number; score: number } {
  const fresh = fault === 'pixels' ? { y: c.fresh.y, X: c.fresh.X.map((row) => row.map((v) => 255 * v)) } : c.fresh;
  const net = train(c, fault);
  const loss = step(copy(net), fed(c, fault), range(0, 128), fault);
  return { loss, score: accuracy(net, fresh) };
}

export interface Finding {
  /** The kind of result. Faults that would give another kind are ruled out. */
  kind: string;
  text: string;
}

const percent = (share: number) => `${Math.round(100 * share)}%`;

export function runTest(c: Case, fault: Fault | null, test: TestId): Finding {
  const data = fed(c, fault);
  if (test === 'look') {
    const fit = range(0, 16).filter((r) => {
      const far = SHAPES.map((shape) => shape.reduce((sum, ink, i) => {
        // The spare pixels are left out: they hold no part of any shape.
        if (SPARE.includes(i)) return sum;
        return sum + (data.X[r]![i]! / (fault === 'pixels' ? 255 : 1) - 0.8 * ink - 0.1) ** 2;
      }, 0));
      return far.indexOf(Math.min(...far)) === data.y[r];
    }).length;
    return fit >= 12
      ? { kind: 'fit', text: `${fit} of 16 labels fit their picture.` }
      : { kind: 'misfit', text: `Only ${fit} of 16 labels fit their picture.` };
  }
  if (test === 'first') {
    const loss = step(copy(c.start), data, range(0, 32), fault);
    const high = loss > Math.log(K) + 1;
    return { kind: high ? 'high' : 'near', text: `First loss ${loss.toFixed(2)}. With no clue it would be ln(4) = 1.39: ${high ? 'far too high' : 'close enough'}.` };
  }
  if (test === 'batch') {
    const net = copy(c.start);
    for (let i = 0; i < 1000; i++) step(net, data, range(0, 32), fault);
    const loss = step(net, data, range(0, 32), fault);
    const learned = loss < 0.15;
    return { kind: learned ? 'learned' : 'stuck', text: `Loss on 32 pictures after 1,000 steps: ${loss.toFixed(2)}. ${learned ? 'Learned by heart.' : 'Not learned.'}` };
  }
  if (test === 'gauges') {
    const net = copy(c.start);
    step(net, data, range(0, 32), fault);
    const size = (v: number[]) => Math.hypot(...v);
    const ratio = (key: 'W1' | 'W2') => size(net[key].map((v, i) => v - c.start[key][i]!)) / size(c.start[key]);
    const one = ratio('W1');
    const two = ratio('W2');
    const top = Math.max(one, two);
    const kind = one === 0 ? 'zero' : top > 0.2 ? 'large' : 'usual';
    const words = { zero: 'Layer 1 does not move at all.', large: 'Huge steps.', usual: 'Ordinary steps.' }[kind];
    return { kind, text: `Layer 1 ${one.toFixed(4)}, layer 2 ${two.toFixed(4)}. ${words}` };
  }
  const net = train(c, fault);
  const scale = (d: Data): Data => (fault === 'pixels' ? { y: d.y, X: d.X.map((row) => row.map((v) => 255 * v)) } : d);
  const asFed = accuracy(net, scale(fault === 'tag' ? withTag(c.fresh, (y) => y) : c.fresh));
  const swapped = accuracy(net, scale(withTag(c.fresh, (y) => (y + 1) % K)));
  const falls = asFed - swapped > 0.25;
  return { kind: falls ? 'falls' : 'holds', text: `New pictures marked like the training files: ${percent(asFed)}. With the wrong mark: ${percent(swapped)}.` };
}

export type Kinds = Record<Fault, Record<TestId, string>>;

/** What every fault would show on every test, on the data of this case. */
export const allKinds = (c: Case): Kinds =>
  Object.fromEntries(FAULTS.map((f) => [f, Object.fromEntries(TESTS.map((t) => [t, runTest(c, f, t).kind]))])) as Kinds;

/** The faults that agree with every result so far. */
export const suspects = (kinds: Kinds, found: readonly (readonly [TestId, string])[]): Fault[] =>
  FAULTS.filter((f) => found.every(([test, kind]) => kinds[f][test] === kind));

/** Three patients: one with huge steps, one with ordinary steps, and one more. */
export function pickFaults(rng: Rng): Fault[] {
  const pick = <T>(list: readonly T[]) => list[Math.floor(rng() * list.length)]!;
  const loud = pick<Fault>(['pixels', 'rate']);
  const quiet = pick<Fault>(['labels', 'tag']);
  const third = pick(FAULTS.filter((f) => f !== loud && f !== quiet));
  const list = [loud, quiet, third];
  for (let i = 2; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [list[i], list[j]] = [list[j]!, list[i]!];
  }
  return list;
}

export const ROUNDS = 3;
export const points = (truth: Fault, named: Fault, left: readonly Fault[]): number =>
  named !== truth ? 0 : left.length === 1 ? 100 : 30;
export const MAX_SCORE = 300;
export const stars = (score: number): number => (score >= 300 ? 3 : score >= 200 ? 2 : score >= 60 ? 1 : 0);
