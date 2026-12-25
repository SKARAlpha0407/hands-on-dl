/**
 * Fold the Map: a network with one hidden layer of ReLU units, built by hand. No DOM in this file.
 *
 * Each fold is one hidden unit, relu(w · p + b): the ground is flat on one side of a crease and rises evenly
 * on the other. The player sets w and b by placing the crease. `solve` then fits the output layer, which
 * decides how steeply every fold bends the sheet, up or down, and how high the sheet lies. Height 0 is sea
 * level, so the coastline is the decision boundary. Tents need land, boats need water.
 *
 * Distances are in map squares, x to the east and y to the south.
 */
import type { Rng } from '../../lib/nn/random';

export interface Point { x: number; y: number }

export const WIDTH = 10;
export const HEIGHT = 8;
export const MIDDLE: Point = { x: WIDTH / 2, y: HEIGHT / 2 };

/* ---------- Folds: the hidden layer ---------- */

export interface Fold {
  /** Where the slope faces before `side` is applied, in degrees from 0 (east) to 177, turning towards the south. */
  turn: number;
  /** How far the crease lies from the middle of the sheet in that direction, in squares. */
  shift: number;
  /** 1: the ground slopes on the far side of the crease. -1: on the other side. */
  side: 1 | -1;
}

export const TURN_STEP = 3;
export const SHIFT_STEP = 0.2;
export const MAX_SHIFT = 6;
export const NEW_FOLD: Fold = { turn: 0, shift: 0, side: 1 };

const radians = (degrees: number) => (degrees * Math.PI) / 180;
/** The unit's two weights: the direction in which its value grows by 1 for every square. */
export const facing = ({ turn, side }: Fold): Point => ({ x: side * Math.cos(radians(turn)), y: side * Math.sin(radians(turn)) });
/** w · p + b, the value before the ReLU: squares beyond the crease, below 0 on the flat side. */
export function beyond(fold: Fold, p: Point): number {
  const w = facing(fold);
  return w.x * (p.x - MIDDLE.x) + w.y * (p.y - MIDDLE.y) - fold.side * fold.shift;
}
/** The output of the hidden unit. */
export const relu = (fold: Fold, p: Point): number => Math.max(0, beyond(fold, p));

export const flip = (fold: Fold): Fold => ({ ...fold, side: fold.side === 1 ? -1 : 1 });

/** Rounds to the steps of the two sliders, and keeps the turn between 0 and 177 degrees. */
export function snap(turn: number, shift: number, side: 1 | -1): Fold {
  let t = Math.round(turn / TURN_STEP) * TURN_STEP;
  let [s, d] = [shift, side];
  while (t < 0) [t, s, d] = [t + 180, -s, d === 1 ? -1 : 1];
  while (t >= 180) [t, s, d] = [t - 180, -s, d === 1 ? -1 : 1];
  const steps = Math.round(Math.min(MAX_SHIFT, Math.max(-MAX_SHIFT, s)) / SHIFT_STEP);
  return { turn: t, shift: Number((steps * SHIFT_STEP).toFixed(1)) + 0, side: d };
}

/** The crease through two points. With side 1 the ground slopes on the right of somebody who walks from a to b. */
export function foldThrough(a: Point, b: Point, side: 1 | -1): Fold {
  const turn = Math.atan2(b.y - a.y, b.x - a.x) + Math.PI / 2;
  const shift = Math.cos(turn) * (a.x - MIDDLE.x) + Math.sin(turn) * (a.y - MIDDLE.y);
  return snap((turn * 180) / Math.PI, shift, side);
}

/** The two ends of a crease on the edge of the sheet, or null when it misses the sheet. */
export function ends(fold: Fold): [Point, Point] | null {
  const n = facing({ ...fold, side: 1 });
  const on = { x: MIDDLE.x + n.x * fold.shift, y: MIDDLE.y + n.y * fold.shift };
  let [low, high] = [-Infinity, Infinity];
  for (const [at, step, size] of [[on.x, -n.y, WIDTH], [on.y, n.x, HEIGHT]] as const) {
    if (Math.abs(step) < 1e-9) {
      if (at < 0 || at > size) return null;
      continue;
    }
    const [a, b] = [-at / step, (size - at) / step];
    low = Math.max(low, Math.min(a, b));
    high = Math.min(high, Math.max(a, b));
  }
  if (high - low < 1e-6) return null;
  const at = (t: number): Point => ({ x: on.x - n.y * t, y: on.y + n.x * t });
  return [at(low), at(high)];
}

/* ---------- The output layer ---------- */

export type Kind = 'tent' | 'boat';
export interface Marker { at: Point; kind: Kind; group: number }

export interface Ground {
  folds: readonly Fold[];
  /** One output weight for each fold: how steeply it bends the sheet, and whether up or down. */
  weights: number[];
  bias: number;
  height(p: Point): number;
}

const ground = (folds: readonly Fold[], weights: number[], bias: number): Ground => ({
  folds, weights, bias,
  height: (p) => folds.reduce((sum, fold, j) => sum + weights[j]! * relu(fold, p), bias),
});
export const FLAT: Ground = ground([], [], 0);

export const isRight = (sheet: Ground, marker: Marker): boolean => (sheet.height(marker.at) >= 0) === (marker.kind === 'tent');
export const countRight = (sheet: Ground, markers: readonly Marker[]): number => markers.filter((marker) => isRight(sheet, marker)).length;

/** Solves A x = b for a small symmetric positive definite A, by elimination with row swaps. */
function linearSolve(A: number[][], b: number[]): number[] {
  const rows = A.map((row, i) => [...row, b[i]!]);
  const n = rows.length;
  for (let c = 0; c < n; c++) {
    let best = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(rows[r]![c]!) > Math.abs(rows[best]![c]!)) best = r;
    [rows[c], rows[best]] = [rows[best]!, rows[c]!];
    for (let r = c + 1; r < n; r++) {
      const factor = rows[r]![c]! / rows[c]![c]!;
      for (let k = c; k <= n; k++) rows[r]![k]! -= factor * rows[c]![k]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = rows[r]![n]!;
    for (let k = r + 1; k < n; k++) sum -= rows[r]![k]! * x[k]!;
    x[r] = sum / rows[r]![r]!;
  }
  return x;
}

/** log(1 + e^-m), without overflow. */
const softLoss = (m: number) => (m > 0 ? Math.log1p(Math.exp(-m)) : -m + Math.log1p(Math.exp(m)));

/**
 * Fits the output layer with the loss of lesson 05 (cross-entropy on two classes), by Newton's method.
 * Both kinds of marker count equally. The penalty on large weights is lowered in stages: the first stage that
 * puts every marker right wins, because it has the widest margin, and otherwise the one with the most right.
 */
export function solve(folds: readonly Fold[], markers: readonly Marker[]): Ground {
  const values = markers.map(({ at }) => folds.map((fold) => relu(fold, at)));
  const count = markers.length;
  const mean = folds.map((_, j) => values.reduce((sum, row) => sum + row[j]!, 0) / count);
  const spread = folds.map((_, j) => Math.sqrt(values.reduce((sum, row) => sum + (row[j]! - mean[j]!) ** 2, 0) / count));
  // Scaled like the inputs in lesson 04, plus a column of ones for the bias. A fold that treats all markers alike says nothing.
  const rows = values.map((row) => [...row.map((v, j) => (spread[j]! > 1e-9 ? (v - mean[j]!) / spread[j]! : 0)), 1]);
  const size = folds.length + 1;
  const tents = markers.filter(({ kind }) => kind === 'tent').length;
  const label = markers.map(({ kind }) => (kind === 'tent' ? 1 : -1));
  const share = markers.map(({ kind }) => 0.5 / (kind === 'tent' ? tents : count - tents));
  const dot = (row: number[], v: number[]) => row.reduce((sum, r, j) => sum + r * v[j]!, 0);

  let v = new Array<number>(size).fill(0);
  let best: { sheet: Ground; right: number } | null = null;
  for (const penalty of [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]) {
    const pull = (j: number) => (j < folds.length ? penalty : 1e-9);
    const loss = (at: number[]) => rows.reduce((sum, row, i) => sum + share[i]! * softLoss(label[i]! * dot(row, at)), 0)
      + at.reduce((sum, w, j) => sum + (pull(j) * w * w) / 2, 0);
    for (let step = 0; step < 40; step++) {
      const slope = v.map((w, j) => pull(j) * w);
      const curve = Array.from({ length: size }, (_, a) => Array.from({ length: size }, (_, b) => (a === b ? pull(a) + 1e-10 : 0)));
      rows.forEach((row, i) => {
        const p = 1 / (1 + Math.exp(label[i]! * dot(row, v)));
        for (let a = 0; a < size; a++) {
          slope[a]! -= share[i]! * label[i]! * p * row[a]!;
          for (let b = 0; b < size; b++) curve[a]![b]! += share[i]! * p * (1 - p) * row[a]! * row[b]!;
        }
      });
      const move = linearSolve(curve, slope);
      const now = loss(v);
      let far = 1;
      let next = v.map((w, j) => w - move[j]!);
      while (far > 1e-6 && !(loss(next) <= now)) {
        far /= 2;
        next = v.map((w, j) => w - far * move[j]!);
      }
      if (far <= 1e-6) break;
      const gained = now - loss(next);
      v = next;
      if (gained < 1e-12) break;
    }
    const weights = folds.map((_, j) => (spread[j]! > 1e-9 ? v[j]! / spread[j]! : 0));
    const bias = v[size - 1]! - weights.reduce((sum, w, j) => sum + w * mean[j]!, 0);
    const sheet = ground(folds, weights, bias);
    const right = countRight(sheet, markers);
    if (!best || right > best.right) best = { sheet, right };
    if (right === count) break;
  }
  return rescale(best!.sheet, markers);
}

/** Makes the marker furthest from sea level lie at height 1 or -1. Heights keep their signs, so the coast stays where it is. */
function rescale(sheet: Ground, markers: readonly Marker[]): Ground {
  const most = markers.reduce((top, { at }) => Math.max(top, Math.abs(sheet.height(at))), 0);
  if (most < 1e-6) return ground(sheet.folds, sheet.weights.map(() => 0), 0);
  return ground(sheet.folds, sheet.weights.map((w) => w / most), sheet.bias / most);
}

/** Part of the way from one sheet to another, for the animation. */
export const between = (from: Ground, to: Ground, share: number): Pick<Ground, 'height'> => ({
  height: (p) => from.height(p) * (1 - share) + to.height(p) * share,
});

/** Weights and biases in the network: 2 weights and 1 bias for each fold, then 1 weight for each fold and 1 bias. */
export const parameters = (folds: number): number => folds * 3 + folds + 1;

/* ---------- The maps ---------- */

export type MapId = 'shore' | 'corners' | 'stripes' | 'ring';
export const MAPS: readonly MapId[] = ['shore', 'corners', 'stripes', 'ring'];
/**
 * The fewest folds that can sort each map. logic.test.ts proves that one fewer is not enough for shore, corners and stripes.
 * For the ring it rules out the one way that is known to come close, and a long search finds no other.
 */
export const FEWEST: Record<MapId, number> = { shore: 1, corners: 2, stripes: 3, ring: 3 };
/**
 * Presses beyond the fewest, to move folds that went wrong. There are no spare folds: with two more than needed,
 * folds placed at random often work, and the player would learn nothing about where a bend has to go.
 */
export const SPARE = 4;

export interface Puzzle {
  id: MapId;
  markers: Marker[];
  /** Folds that sort the markers: the ones shown when a round is lost. */
  answer: Fold[];
}

const pick = (rng: Rng, low: number, high: number) => low + (high - low) * rng();
const sign = (rng: Rng) => (rng() < 0.5 ? -1 : 1);
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);
/** Turns by `angle` around the middle of the sheet. u runs along the angle, v across it. */
const placed = (u: number, v: number, angle: number, centre: Point = MIDDLE): Point =>
  ({ x: centre.x + u * Math.cos(angle) - v * Math.sin(angle), y: centre.y + u * Math.sin(angle) + v * Math.cos(angle) });
const degrees = (angle: number) => (angle * 180) / Math.PI;
/** The fold whose slope faces `angle` and whose crease lies `out` squares from `from` in that direction. */
const facingAway = (angle: number, out: number, from: Point = MIDDLE): Fold => {
  const n = { x: Math.cos(angle), y: Math.sin(angle) };
  return snap(degrees(angle), out + n.x * (from.x - MIDDLE.x) + n.y * (from.y - MIDDLE.y), 1);
};

const other = (kind: Kind): Kind => (kind === 'tent' ? 'boat' : 'tent');

function shore(rng: Rng, first: Kind): Puzzle {
  const angle = Math.PI / 4 + pick(rng, -0.4, 0.4) + (Math.PI / 2) * Math.floor(4 * rng());
  const middle = pick(rng, -0.5, 0.5);
  const markers = Array.from({ length: 10 }, (_, i): Marker => {
    const near = i % 2 ? 1 : -1;
    return { at: placed(middle + near * pick(rng, 0.75, 3.4), pick(rng, -3.6, 3.6), angle), kind: near < 0 ? first : other(first), group: i % 2 };
  });
  return { id: 'shore', markers, answer: [facingAway(angle, middle)] };
}

function corners(rng: Rng, first: Kind): Puzzle {
  const lean = pick(rng, -0.12, 0.12);
  const [a, b] = [pick(rng, 2.7, 3.1), pick(rng, 2, 2.3)];
  const centres = [[-a, -b], [a, -b], [a, b], [-a, b]].map(([u, v]) => placed(u!, v!, lean));
  const markers = centres.flatMap((centre, group) => {
    const start = pick(rng, 0, 7);
    return [0, 1, 2].map((n): Marker => {
      const angle = start + (n * 2 * Math.PI) / 3 + pick(rng, -0.3, 0.3);
      const out = pick(rng, 0.45, 0.7);
      return { at: { x: centre.x + out * Math.cos(angle), y: centre.y + out * Math.sin(angle) }, kind: group % 2 ? other(first) : first, group };
    });
  });
  // The first kind stays on the flat strip between two creases, and each corner of the other kind is folded away.
  const [one, two] = [centres[0]!, centres[2]!];
  const along = Math.atan2(two.y - one.y, two.x - one.x);
  return { id: 'corners', markers, answer: [facingAway(along - Math.PI / 2, 1.2), facingAway(along + Math.PI / 2, 1.2)] };
}

function stripes(rng: Rng, first: Kind): Puzzle {
  const angle = sign(rng) * pick(rng, 0.15, 0.33);
  const [gap, rows] = [2.4, 2.3];
  const markers = [0, 1, 2, 3].flatMap((group) => [-1, 0, 1].map((row): Marker => ({
    // The middle row is one straight line through all four stripes: along it the colour changes three times.
    at: placed((group - 1.5) * gap + (row ? pick(rng, -0.4, 0.4) : 0), row ? row * rows + pick(rng, -0.35, 0.35) : 0, angle),
    kind: group % 2 ? other(first) : first, group,
  })));
  return { id: 'stripes', markers, answer: [-1, 0, 1].map((n) => facingAway(angle, n * gap - 0.4)) };
}

const RING = 13;
/** The gaps in the ring are narrower than the group inside it, so a strip of ground cannot slip out between two markers. */
function ring(rng: Rng, first: Kind): Puzzle {
  const centre = { x: MIDDLE.x + pick(rng, -0.7, 0.7), y: MIDDLE.y + pick(rng, -0.15, 0.15) };
  const start = pick(rng, 0, 7);
  const around = Array.from({ length: RING }, (_, n): Marker => {
    const angle = start + ((n + pick(rng, -0.05, 0.05)) * 2 * Math.PI) / RING;
    const out = pick(rng, 2.95, 3.15);
    return { at: placed(out * Math.cos(angle), out * Math.sin(angle), 0, centre), kind: first, group: 1 };
  });
  const inside = Array.from({ length: 5 }, (_, n): Marker => {
    const angle = start + 1 + ((n + pick(rng, -0.08, 0.08)) * 2 * Math.PI) / 5;
    const out = pick(rng, 0.98, 1.1);
    return { at: placed(out * Math.cos(angle), out * Math.sin(angle), 0, centre), kind: other(first), group: 0 };
  });
  const turn = pick(rng, 0, 7);
  return { id: 'ring', markers: [...inside, ...around], answer: [0, 1, 2].map((n) => facingAway(turn + (n * 2 * Math.PI) / 3, 0.9, centre)) };
}

const makers: Record<MapId, (rng: Rng, first: Kind) => Puzzle> = { shore, corners, stripes, ring };
const EDGE = 0.45;

export function makePuzzle(id: MapId, rng: Rng): Puzzle {
  // A few draws put markers on top of each other or off the sheet. They are drawn again.
  for (;;) {
    const puzzle = makers[id](rng, rng() < 0.5 ? 'tent' : 'boat');
    const { markers, answer } = puzzle;
    const fits = markers.every(({ at }, i) => at.x >= EDGE && at.x <= WIDTH - EDGE && at.y >= EDGE && at.y <= HEIGHT - EDGE
      && markers.every((m, j) => j >= i || distance(at, m.at) >= 0.72));
    if (fits && countRight(solve(answer, markers), markers) === markers.length
      && countRight(solve([NEW_FOLD], markers), markers) < markers.length) return puzzle;
  }
}

/* ---------- Rounds and points ---------- */

/** What a press taught. The view turns it into words with `explainPress`. */
export type Verdict = 'sorted' | 'dead' | 'straight' | 'double' | 'better' | 'same' | 'worse';

export interface Press {
  /** Which fold was pressed, from 0. */
  index: number;
  before: Ground;
  after: Ground;
  /** Markers in the right place before and after. */
  had: number;
  right: number;
  verdict: Verdict;
}

export interface Round { puzzle: Puzzle; folds: Fold[]; sheet: Ground; presses: Press[]; done: boolean }

export const newRound = (id: MapId, rng: Rng): Round => ({ puzzle: makePuzzle(id, rng), folds: [], sheet: FLAT, presses: [], done: false });

export const fewest = (round: Round): number => FEWEST[round.puzzle.id];
export const budget = (round: Round): number => fewest(round) + SPARE;
export const pressesLeft = (round: Round): number => budget(round) - round.presses.length;
export const won = (round: Round): boolean => round.presses.at(-1)?.verdict === 'sorted';

/** Two folds that bend the sheet in nearly the same place and the same direction. */
function alike(a: Fold, b: Fold): boolean {
  const [n, m] = [facing(a), facing(b)];
  return n.x * m.x + n.y * m.y > Math.cos(radians(10)) && Math.abs(a.side * a.shift - b.side * b.shift) < 0.35;
}

/** Presses a fold into the sheet: a new one, or an old one in a new place. Then the output layer is fitted again. */
export function press(round: Round, index: number, fold: Fold): Press {
  if (round.done) throw new Error('This round is over.');
  if (index > round.folds.length || index >= fewest(round)) throw new Error(`There is no fold ${index + 1} on this sheet.`);
  const { markers } = round.puzzle;
  const before = round.sheet;
  round.folds = [...round.folds.slice(0, index), fold, ...round.folds.slice(index + 1)];
  round.sheet = solve(round.folds, markers);
  const had = countRight(before, markers);
  const right = countRight(round.sheet, markers);
  const sloping = markers.filter(({ at }) => beyond(fold, at) > 0).length;
  const verdict: Verdict = right === markers.length ? 'sorted'
    : sloping === 0 ? 'dead'
    : sloping === markers.length ? 'straight'
    : round.folds.some((each, i) => i !== index && alike(each, fold)) ? 'double'
    : right > had ? 'better' : right < had ? 'worse' : 'same';
  const made: Press = { index, before, after: round.sheet, had, right, verdict };
  round.presses.push(made);
  round.done = verdict === 'sorted' || round.presses.length >= budget(round);
  return made;
}

export const POINTS = 100;
/** Points lost for each press beyond the fewest. */
export const PRESS_COST = 15;
/** The most a round can give without sorting every marker. */
export const CONSOLATION = 20;

export function points(round: Round): number {
  if (won(round)) return POINTS - PRESS_COST * (round.presses.length - fewest(round));
  // On a sheet without folds, all of one kind are right and none of the other. Only what is better than that counts.
  const share = (kind: Kind) => {
    const all = round.puzzle.markers.filter((marker) => marker.kind === kind);
    return countRight(round.sheet, all) / all.length;
  };
  return Math.round(CONSOLATION * Math.max(0, share('tent') + share('boat') - 1));
}

export const MAX_SCORE = POINTS * MAPS.length;
export const stars = (score: number): number => (score >= 300 ? 3 : score >= 220 ? 2 : score >= 110 ? 1 : 0);

/* ---------- Flat pieces of the folded sheet, for drawing ---------- */

export type Shape = readonly Point[];
export const SHEET: Shape = [{ x: 0, y: 0 }, { x: WIDTH, y: 0 }, { x: WIDTH, y: HEIGHT }, { x: 0, y: HEIGHT }];

/** The part of a convex shape where `value` is at least 0. `value` must be linear across the shape. */
export function cut(shape: Shape, value: (p: Point) => number): Point[] {
  const kept: Point[] = [];
  shape.forEach((p, i) => {
    const q = shape[(i + 1) % shape.length]!;
    const [a, b] = [value(p), value(q)];
    if (a >= 0) kept.push(p);
    if ((a > 0 && b < 0) || (a < 0 && b > 0)) kept.push({ x: p.x + ((q.x - p.x) * a) / (a - b), y: p.y + ((q.y - p.y) * a) / (a - b) });
  });
  return kept.length > 2 && area(kept) > 1e-6 ? kept : [];
}

export const area = (shape: Shape): number => Math.abs(shape.reduce((sum, p, i) => {
  const q = shape[(i + 1) % shape.length]!;
  return sum + p.x * q.y - q.x * p.y;
}, 0)) / 2;

/** The stretch of a convex shape where `value` is 0, or null. `value` must be linear across the shape. */
export function levelLine(shape: Shape, value: (p: Point) => number): [Point, Point] | null {
  const found: Point[] = [];
  shape.forEach((p, i) => {
    const q = shape[(i + 1) % shape.length]!;
    const [a, b] = [value(p), value(q)];
    if ((a >= 0) !== (b >= 0)) found.push({ x: p.x + ((q.x - p.x) * a) / (a - b), y: p.y + ((q.y - p.y) * a) / (a - b) });
  });
  return found.length === 2 ? [found[0]!, found[1]!] : null;
}

/**
 * Cuts the sheet along every crease. The ground is flat, level or tilted, within each piece. Pieces come far to near for
 * somebody who looks along `view`, so drawn in this order they cover each other as folded paper does.
 */
export function pieces(folds: readonly Fold[], view: Point = { x: 0, y: -1 }, shape: Shape = SHEET): Shape[] {
  const [fold, ...rest] = folds;
  if (!fold) return [shape];
  const n = facing(fold);
  const slopeIsFar = n.x * view.x + n.y * view.y > 0;
  const halves = [cut(shape, (p) => beyond(fold, p)), cut(shape, (p) => -beyond(fold, p))];
  if (!slopeIsFar) halves.reverse();
  return halves.filter((half) => half.length).flatMap((half) => pieces(rest, view, half));
}

/** The sheet's largest height or depth. Heights are drawn as shares of it. */
export const reach = (sheet: Ground): number =>
  pieces(sheet.folds).flat().reduce((top, p) => Math.max(top, Math.abs(sheet.height(p))), 0) || 1;

/* ---------- Words ---------- */

export const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : noun.endsWith('s') ? 'es' : 's'}`;
/** At most two digits after the point, without a trailing zero. */
export const show = (value: number): string => String(Number(value.toFixed(Math.abs(value) >= 10 ? 1 : 2)) + 0).replace('-', '\u2212');

const POINTS_OF_COMPASS = ['east', 'south-east', 'south', 'south-west', 'west', 'north-west', 'north', 'north-east'];
/** The compass direction of an arrow. The top of the map is north. */
export const compass = (arrow: Point): string => POINTS_OF_COMPASS[(Math.round(Math.atan2(arrow.y, arrow.x) / (Math.PI / 4)) + 8) % 8]!;

/** Where a crease lies, for screen readers. */
export function whereabouts(fold: Fold): string {
  const n = facing(fold);
  const across = compass({ x: -n.y, y: n.x });
  const back = compass({ x: n.y, y: -n.x });
  const far = Math.abs(fold.shift);
  const place = far < 0.05 ? 'through the middle' : `${show(far)} squares ${compass({ x: Math.sign(fold.shift) * fold.side * n.x, y: Math.sign(fold.shift) * fold.side * n.y })} of the middle`;
  return `crease from ${[across, back].sort().join(' to ')}, ${place}, sloping on its ${compass(n)} side`;
}

const inner = ({ markers }: Puzzle): Kind => markers.find(({ group }) => group === 0)!.kind;

export function title(puzzle: Puzzle): string {
  return { shore: 'One shore', corners: 'Four corners', stripes: 'Four stripes', ring: inner(puzzle) === 'boat' ? 'The lagoon' : 'The island' }[puzzle.id];
}

export function task(puzzle: Puzzle): string {
  const [middle, around] = inner(puzzle) === 'boat' ? ['boats', 'tents'] : ['tents', 'boats'];
  return {
    shore: 'Tents need land and boats need water. One fold is enough to run a coast between them. Where does it go?',
    corners: 'Two opposite corners have tents, the other two have boats. No straight coast can part them, but you have two folds.',
    stripes: 'Walk from west to east, and tents and boats take turns: the colour changes three times. You have three folds.',
    ring: `The ${middle} have ${around} on every side, so the coast has to close into a ring. You have three folds.`,
  }[puzzle.id];
}

/** Where a marker stands, in words. */
function place({ id }: Puzzle, { at, group }: Marker): string {
  if (id === 'shore') return '';
  if (id === 'stripes') return ` in stripe ${group + 1}`;
  if (id === 'ring' && group === 0) return ' in the middle';
  return ` in the ${compass({ x: at.x - MIDDLE.x, y: at.y - MIDDLE.y })}`;
}

/** "2 boats in stripe 3 and 1 boat in stripe 1" for the markers of one kind that are in the wrong place. */
function wrongOnes({ puzzle, sheet }: Round, kind: Kind): string {
  const counts = new Map<string, number>();
  for (const marker of puzzle.markers) {
    if (marker.kind !== kind || isRight(sheet, marker)) continue;
    const where = place(puzzle, marker);
    counts.set(where, (counts.get(where) ?? 0) + 1);
  }
  const parts = [...counts].sort((a, b) => b[1] - a[1]).map(([where, count]) => `${plural(count, kind)}${where}`);
  if (parts.length > 3) return `${plural([...counts.values()].reduce((a, b) => a + b, 0), kind)}, most of them${[...counts].sort((a, b) => b[1] - a[1])[0]![0]}`;
  return parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts.at(-1)}` : parts[0] ?? '';
}

const centre = (markers: readonly Marker[]): Point =>
  ({ x: markers.reduce((sum, { at }) => sum + at.x, 0) / markers.length, y: markers.reduce((sum, { at }) => sum + at.y, 0) / markers.length });
const groupAt = ({ markers }: Puzzle, group: number) => centre(markers.filter((marker) => marker.group === group));

/**
 * True when two creases cross so that no output weights can sort the four corners. One corner is at height c, its
 * neighbours at c + v·a and c + w·b, and the corner opposite at c + v·a' + w·b'. The neighbours need the other sign than c,
 * and that takes the last corner past 0 as well unless a'/a + b'/b is below 1: a crossing close to that corner.
 */
export function crossed(puzzle: Puzzle, folds: readonly Fold[]): boolean {
  const out = [0, 1, 2, 3].map((group) => folds.map((fold) => relu(fold, groupAt(puzzle, group))));
  const none = out.findIndex((units) => units.every((unit) => unit === 0));
  const both = out[(none + 2) % 4]!;
  if (folds.length !== 2 || none < 0 || both.some((unit) => unit === 0)) return false;
  const [one, two] = [out[(none + 1) % 4]!, out[(none + 3) % 4]!].sort((a, b) => b[0]! - a[0]!);
  if (one![0] === 0 || one![1] !== 0 || two![0] !== 0 || two![1] === 0) return false;
  return both[0]! / one![0]! + both[1]! / two![1]! >= 1;
}

/** What stands in the way now, in terms of bends. */
function advice(round: Round, { index, verdict }: Press): string {
  const { puzzle, folds } = round;
  const name = `Fold ${index + 1}`;
  if (verdict === 'dead') return `No marker stands on the slope of fold ${index + 1}, so this unit gives 0 for all of them and changes nothing. Flip it or move it.`;
  if (verdict === 'straight') return `Every marker stands on the slope of fold ${index + 1}, so its bend is not between any of them. There it only tilts the sheet.`;
  if (verdict === 'double') return `${name} bends the sheet in nearly the same place as another fold. Two folds in one place make only one bend.`;
  const { id } = puzzle;
  if (id === 'shore') return 'The coast always runs side by side with the crease, on its slope. Turn the crease until it runs between the two groups.';
  const left = fewest(round) - folds.length;
  if (left > 0) {
    return {
      corners: 'One fold gives one straight coast, and that is not enough here. The second fold can bend the ground back.',
      stripes: `With ${plural(folds.length, 'fold')}, a straight walk crosses the coast at most ${folds.length === 1 ? 'once' : 'twice'}. The colour changes three times.`,
      ring: `With ${plural(folds.length, 'fold')}, the coast can never close into a ring. It always runs off the sheet.`,
    }[id];
  }
  if (id === 'corners') {
    if (crossed(puzzle, folds)) {
      return 'Your creases cross between the four corners. One corner lies on no slope and the corner opposite lies on both, where the two bends add up. So those two cannot match while the other two differ. Try creases that run side by side.';
    }
    return `See the two corners with ${inner(puzzle)}s as one long strip, from corner to corner. Which two bends take the other corners away from it?`;
  }
  if (id === 'stripes') {
    const gap = [0, 1, 2].find((g) => !folds.some((fold) => beyond(fold, groupAt(puzzle, g)) * beyond(fold, groupAt(puzzle, g + 1)) < 0));
    return gap === undefined
      ? 'There is a crease at every change of colour now, but not all of them run along the stripes. Turn the one next to the wrong markers.'
      : `There is no crease between stripe ${gap + 1} and stripe ${gap + 2}, where the colour changes. Move a fold into that gap, so that the ground can turn there.`;
  }
  // The direction from the middle group to each crease. Three creases close a ring only if they lie all around it.
  const middle = groupAt(puzzle, 0);
  const sides = folds.map((fold) => {
    const n = facing(fold);
    return Math.atan2(n.y, n.x) + (beyond(fold, middle) > 0 ? Math.PI : 0);
  }).map((a) => (a + 4 * Math.PI) % (2 * Math.PI)).sort((a, b) => a - b);
  const widest = sides.map((a, i) => ({ from: a, open: (sides[(i + 1) % sides.length]! - a + 2 * Math.PI) % (2 * Math.PI) || 2 * Math.PI }))
    .reduce((a, b) => (b.open > a.open ? b : a));
  if (widest.open > radians(170)) {
    const open = widest.from + widest.open / 2;
    return `Your creases do not go all the way round the middle: there is none to the ${compass({ x: Math.cos(open), y: Math.sin(open) })}. Spread the three folds evenly around the ${inner(puzzle)}s.`;
  }
  return `Your creases go round the middle now. Let each one pass close to the ${inner(puzzle)}s, with its slope facing away from them.`;
}

/** What the latest press did. */
export function explainPress(round: Round, made: Press): string {
  const total = round.puzzle.markers.length;
  if (made.verdict === 'sorted') return `All ${total} markers are where they belong.`;
  const change = round.presses.length === 1 ? '' : made.right === made.had ? ', as many as before' : `, ${made.right > made.had ? 'up' : 'down'} from ${made.had}`;
  const [sunk, stranded] = [wrongOnes(round, 'tent'), wrongOnes(round, 'boat')];
  const wrong = [sunk && `Under water: ${sunk}.`, stranded && `On dry land: ${stranded}.`].filter(Boolean).join(' ');
  return `${made.right} of ${total} markers are right${change}. ${wrong} ${advice(round, made)}`;
}

/** The output layer as a sum, such as "height = 0.4 − 1.2 × fold 1". */
export function formula({ weights, bias }: Ground): string {
  return `height = ${show(bias)}${weights.map((w, j) => ` ${w < 0 ? '\u2212' : '+'} ${show(Math.abs(w))} × fold ${j + 1}`).join('')}`;
}

/** What the whole round shows about hidden units. */
export function explainRound(round: Round): string[] {
  const { puzzle, presses, sheet } = round;
  const total = puzzle.markers.length;
  const least = fewest(round);
  const outcome = !won(round)
    ? `Your presses are used up, with ${countRight(sheet, puzzle.markers)} of ${total} markers right. The dashed lines show ${plural(least, 'fold')} that ${least === 1 ? 'sorts' : 'sort'} them all.`
    : presses.length === least
      ? `You sorted all ${total} markers with ${plural(least, 'press')}. It cannot be done with fewer folds.`
      : `You sorted all ${total} markers in ${presses.length} presses. ${least === 1 ? 'One' : least} would have been enough, with every fold in the right place at once.`;
  const lesson = {
    shore: 'A hidden ReLU unit gives 0 on one side of its crease and climbs steadily on the other. With one unit, the output layer can only pick a height on that slope, so the boundary is one straight line. A model without a hidden layer can do that too.',
    corners: `This is the XOR pattern, which no straight line can part. The second unit adds a second bend. The two corners with ${inner(puzzle)}s share the ground between the creases, and the other two are bent away from it. After the folding, one flat cut at sea level is enough.`,
    stripes: 'Each unit bends the ground once, so it can turn from climbing to falling and back. On a straight walk across two folds, you pass sea level at most twice. The third change of colour needed a third unit.',
    ring: 'With one or two units, the coast always runs off the sheet. Three bends in three directions close it. More units would make the ring rounder, and that is how a wide enough hidden layer can shape almost any boundary.',
  }[puzzle.id];
  const set = least * 3;
  const network = `This network has ${parameters(least)} parameters. ${set} belong to the hidden layer: 2 weights and 1 bias for each fold, which you set. The other ${least + 1} are the output layer, which the game worked out for you. Training has to find all ${parameters(least)}.`;
  return [outcome, lesson, network];
}
