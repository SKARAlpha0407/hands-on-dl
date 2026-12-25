/**
 * Tension Wire: a wire bends through noisy pins. It is the curve that makes
 *   (squared misses at the training pins) + stiffness * (squared bends of the wire)
 * as small as possible: a penalty on the fit, with the knob setting its strength. No DOM in this file.
 */
import type { Rng } from '../../lib/nn/random';

export interface Pin { x: number; y: number }

export interface Round {
  train: Pin[];
  valid: Pin[];
  test: Pin[];
  /** What kind of pattern lies under the noise. Told only after the knob is locked. */
  kind: Kind;
}

export type Kind = 'wavy' | 'gentle' | 'middling';

export const ROUNDS = 3;
export const PEEKS = 3;
/** Knob positions run from 0 (floppy) to KNOBS (stiff). */
export const KNOBS = 12;
export const POINTS = 100;
export const MAX_SCORE = ROUNDS * POINTS;
/** Points across the wire. */
export const GRID = 49;

const SHAPES: Record<Kind, { waves: number; noise: number; size: number }> = {
  wavy: { waves: 3, noise: 0.12, size: 1 },
  gentle: { waves: 0.45, noise: 0.55, size: 0.8 },
  middling: { waves: 1.25, noise: 0.3, size: 0.9 },
};

export const stiffness = (knob: number): number => 10 ** (-3 + 0.55 * knob);

function normal(rng: Rng): number {
  return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
}

/** `n` pins spread over the width, one in each of `n` equal strips. */
function pins(rng: Rng, n: number, truth: (x: number) => number, noise: number): Pin[] {
  return Array.from({ length: n }, (_, i) => {
    const x = (i + rng()) / n;
    return { x, y: truth(x) + noise * normal(rng) };
  });
}

export function newRound(rng: Rng, kind: Kind): Round {
  const { waves, noise, size } = SHAPES[kind];
  const phase = 2 * Math.PI * rng();
  const truth = (x: number) => size * Math.sin(2 * Math.PI * waves * x + phase);
  return { kind, train: pins(rng, 16, truth, noise), valid: pins(rng, 40, truth, noise), test: pins(rng, 80, truth, noise) };
}

/** The three kinds, in a random order. */
export function newGame(rng: Rng): Round[] {
  const kinds: Kind[] = ['wavy', 'gentle', 'middling'];
  for (let i = kinds.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [kinds[i], kinds[j]] = [kinds[j]!, kinds[i]!];
  }
  return kinds.map((kind) => newRound(rng, kind));
}

/** Where x lies between two points of the grid: the left one and the share of the right one. */
function place(x: number): [number, number] {
  const at = Math.min(1, Math.max(0, x)) * (GRID - 1);
  const left = Math.min(GRID - 2, Math.floor(at));
  return [left, at - left];
}

/** The heights of the wire at the grid points, for one knob position. */
export function fit(train: readonly Pin[], knob: number): number[] {
  const A = Array.from({ length: GRID }, () => new Array<number>(GRID).fill(0));
  const b = new Array<number>(GRID).fill(0);
  const add = (at: number[], weights: number[], strength: number) =>
    at.forEach((i, m) => at.forEach((j, n) => (A[i]![j]! += strength * weights[m]! * weights[n]!)));
  for (const pin of train) {
    const [i, share] = place(pin.x);
    add([i, i + 1], [1 - share, share], 1);
    b[i]! += (1 - share) * pin.y;
    b[i + 1]! += share * pin.y;
  }
  for (let i = 1; i < GRID - 1; i++) add([i - 1, i, i + 1], [1, -2, 1], stiffness(knob));
  // The matrix is symmetric and positive, with two bands on each side: eliminate without swaps.
  for (let k = 0; k < GRID; k++) {
    for (let i = k + 1; i < Math.min(GRID, k + 3); i++) {
      const factor = A[i]![k]! / A[k]![k]!;
      for (let j = k; j < Math.min(GRID, k + 3); j++) A[i]![j]! -= factor * A[k]![j]!;
      b[i]! -= factor * b[k]!;
    }
  }
  const heights = new Array<number>(GRID).fill(0);
  for (let i = GRID - 1; i >= 0; i--) {
    let rest = b[i]!;
    for (let j = i + 1; j < Math.min(GRID, i + 3); j++) rest -= A[i]![j]! * heights[j]!;
    heights[i] = rest / A[i]![i]!;
  }
  return heights;
}

/** Mean squared miss of the wire at some pins. */
export function error(heights: readonly number[], at: readonly Pin[]): number {
  let sum = 0;
  for (const pin of at) {
    const [i, share] = place(pin.x);
    sum += ((1 - share) * heights[i]! + share * heights[i + 1]! - pin.y) ** 2;
  }
  return sum / at.length;
}

export const testError = (round: Round, knob: number): number => error(fit(round.train, knob), round.test);

export function bestKnob(round: Round): number {
  const all = Array.from({ length: KNOBS + 1 }, (_, k) => testError(round, k));
  return all.indexOf(Math.min(...all));
}

/** Full points within 5% of the best knob's test error, none from 50% above it. */
export function points(round: Round, knob: number): number {
  const excess = testError(round, knob) / testError(round, bestKnob(round)) - 1;
  return Math.round(POINTS * Math.min(1, Math.max(0, (0.5 - excess) / 0.45)));
}

/** Two stars or more need every wire to be reasonable, not only a good sum. */
export function stars(rounds: readonly number[]): number {
  const total = rounds.reduce((a, b) => a + b, 0);
  const worst = Math.min(...rounds);
  if (total >= 220 && worst >= 40) return 3;
  if (total >= 180 && worst >= 40) return 2;
  return total >= 60 ? 1 : 0;
}

export function explain(round: Round, knob: number): string {
  const best = bestKnob(round);
  const under = { wavy: 'a quickly waving pattern with little noise', gentle: 'a gentle pattern under a lot of noise', middling: 'a medium wave with medium noise' }[round.kind];
  const verdict =
    Math.abs(knob - best) <= 1
      ? 'You were close to the best setting.'
      : knob < best
        ? 'Too floppy: the wire chased the noise in the training pins, and new pins do not share that noise.'
        : 'Too stiff: the wire could not bend enough to follow the pattern, so it underfits.';
  return `${verdict} Under the noise was ${under}. The best knob on the test pins was ${best}, yours was ${knob}.`;
}
