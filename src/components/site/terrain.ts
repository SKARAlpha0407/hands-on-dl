/**
 * The loss surface on the home page: a made-up function of two weights, with its exact slope, and plain
 * gradient descent on it. No DOM in this file, because the page draws the map at build time and the
 * browser walks on the very same surface.
 *
 * Distances are in map squares: x runs from 0 to WIDTH to the east, y from 0 to HEIGHT to the south.
 */
import type { Point } from '../../layouts/contours';

export type { Point };

export const WIDTH = 10;
export const HEIGHT = 7.2;
/** The learning rate of every walk. Small enough to settle in each hollow, large enough to see the steps. */
export const RATE = 0.28;
export const MAX_STEPS = 80;
/** A walk ends when a step is shorter than this many squares. */
const STILL = 0.012;

/** One wide bowl: how far the ground rises, seen from its middle. */
const BOWL = { x: 5.9, y: 4.1, wide: 1.75, high: 1.5, lift: 0.95 };
/** Hills (lift above 0) and hollows (below 0): middle, radius along and across, turn in radians. */
const SHAPES = [
  { x: 6.95, y: 4.75, along: 1.15, across: 0.82, turn: -0.35, lift: -1.25 }, // the deepest hollow
  { x: 3.25, y: 2.55, along: 0.95, across: 0.68, turn: 0.5, lift: -1.25 },
  { x: 7.55, y: 1.6, along: 0.8, across: 0.6, turn: 0.2, lift: -1.05 },
  { x: 5.2, y: 2.45, along: 1.2, across: 0.6, turn: 1.2, lift: 1.7 }, // the ridge between them
  { x: 6.75, y: 2.85, along: 0.9, across: 0.45, turn: 0.15, lift: 0.55 },
  { x: 3.6, y: 5.2, along: 0.95, across: 0.7, turn: -0.4, lift: 1.45 },
  { x: 8.85, y: 3.15, along: 0.8, across: 0.55, turn: 1.0, lift: 0.72 },
  { x: 1.35, y: 1.1, along: 0.9, across: 0.7, turn: 0.4, lift: 0.7 },
  { x: 5.2, y: 6.35, along: 1.1, across: 0.5, turn: 0.1, lift: -0.28 },
].map((shape) => ({ ...shape, cos: Math.cos(shape.turn), sin: Math.sin(shape.turn) }));

function height(p: Point): number {
  const u = (p.x - BOWL.x) / BOWL.wide;
  const v = (p.y - BOWL.y) / BOWL.high;
  let value = BOWL.lift * (Math.sqrt(1 + u * u + v * v) - 1);
  for (const s of SHAPES) {
    const a = ((p.x - s.x) * s.cos + (p.y - s.y) * s.sin) / s.along;
    const b = (-(p.x - s.x) * s.sin + (p.y - s.y) * s.cos) / s.across;
    value += s.lift * Math.exp(-(a * a + b * b) / 2);
  }
  return value;
}

/** The slope of the loss: how fast it rises to the east and to the south. */
export function gradient(p: Point): Point {
  const u = (p.x - BOWL.x) / BOWL.wide;
  const v = (p.y - BOWL.y) / BOWL.high;
  const root = Math.sqrt(1 + u * u + v * v);
  let x = (BOWL.lift * u) / BOWL.wide / root;
  let y = (BOWL.lift * v) / BOWL.high / root;
  for (const s of SHAPES) {
    const a = ((p.x - s.x) * s.cos + (p.y - s.y) * s.sin) / s.along;
    const b = (-(p.x - s.x) * s.sin + (p.y - s.y) * s.cos) / s.across;
    const h = s.lift * Math.exp(-(a * a + b * b) / 2);
    x -= h * ((a / s.along) * s.cos - (b / s.across) * s.sin);
    y -= h * ((a / s.along) * s.sin + (b / s.across) * s.cos);
  }
  return { x, y };
}

/** Gradient descent: every step is the learning rate times the slope, straight downhill. */
export function descend(start: Point, rate = RATE, maxSteps = MAX_STEPS, still = STILL): Point[] {
  const path = [start];
  let p = start;
  for (let step = 0; step < maxSteps; step += 1) {
    const g = gradient(p);
    p = { x: p.x - rate * g.x, y: p.y - rate * g.y };
    path.push(p);
    if (Math.abs(rate) * Math.hypot(g.x, g.y) < still) break;
  }
  return path;
}

/** Follows the slope to the exact bottom of the hollow that a point drains into, or to the hilltop above it. */
function settle(start: Point, way: 'down' | 'up' = 'down'): Point {
  return descend(start, way === 'down' ? 0.2 : -0.2, 5000, 1e-10).at(-1)!;
}

/** The hollows of the map, deepest first. */
export const HOLLOWS: readonly Point[] = [{ x: 6.95, y: 4.75 }, { x: 3.25, y: 2.55 }, { x: 7.55, y: 1.6 }]
  .map((start) => settle(start))
  .sort((a, b) => height(a) - height(b));

/** Lifts the whole map, so that the deepest hollow has a loss just above zero, as a trained network has. */
const LIFT = 0.04 - height(HOLLOWS[0]!);
export const loss = (p: Point): number => height(p) + LIFT;

/** The number of the hollow a walk ended in, or -1 when it ran out of steps on a slope. */
export function hollowOf(end: Point): number {
  return HOLLOWS.findIndex((h) => Math.hypot(h.x - end.x, h.y - end.y) < 0.35);
}

export const clampToMap = (p: Point, margin = 0.1): Point => ({
  x: Math.min(WIDTH - margin, Math.max(margin, p.x)),
  y: Math.min(HEIGHT - margin, Math.max(margin, p.y)),
});

/** Where the first walk of a visit begins: high on a hill. It ends in a hollow that is not the deepest, which is the point. */
export const FIRST_START: Point = { x: 2.8, y: 5.5 };

/** The hilltops, found by walking uphill from the middle of each hill. */
export const HILLTOPS: readonly Point[] = [{ x: 5.2, y: 2.3 }, { x: 3.6, y: 5.2 }, { x: 8.9, y: 3.2 }].map((start) => settle(start, 'up'));

/** What a finished walk shows, in words for the visitor. */
export function describe(path: readonly Point[]): string {
  const end = path.at(-1)!;
  const steps = path.length - 1;
  const fell = `From loss ${loss(path[0]!).toFixed(2)} to ${loss(end).toFixed(2)} in ${steps} ${steps === 1 ? 'step' : 'steps'}.`;
  const hollow = hollowOf(end);
  if (hollow === 0) return `${fell} This is the deepest hollow on the map.`;
  if (hollow > 0) return `${fell} The ground rises on every side, so the walk ends here. A deeper hollow exists.`;
  return `${fell} The ground here is almost flat, so the steps shrink to nothing. It is not the bottom of a hollow.`;
}
