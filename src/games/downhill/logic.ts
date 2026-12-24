/**
 * Downhill: gradient descent on three hand-made loss surfaces, with a learning rate chosen for every
 * step. All the maths is real: `gradient` is the exact slope of `loss`, and a step is
 * position - rate * gradient. No DOM in this file.
 *
 * Distances are in map squares, x to the east and y to the south. The lowest point has height 0.
 */
import type { Rng } from '../../lib/nn/random';

export interface Point { x: number; y: number }

export type MapId = 'bowl' | 'ravine' | 'valleys';

export interface Terrain {
  id: MapId;
  loss(p: Point): number;
  gradient(p: Point): Point;
  start: Point;
  /** The lowest point on the map. */
  floor: Point;
  /** A round is won at or below this height. */
  goal: number;
  /** The bottom of the small valley that is not the lowest, where the map has one. */
  trap?: Point;
  /** Bowl and ravine only: how sharply the ground curves in its steepest direction. */
  sharpest?: number;
}

export const WIDTH = 10;
export const HEIGHT = 7;
export const BUDGET = 10;
export const MAPS: readonly MapId[] = ['bowl', 'ravine', 'valleys'];

/** The rates on the slider. Each is about 1.5 times the one before, the way people search in practice. */
export const RATES: readonly number[] = [0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10];

export const distance = (a: Point, b: Point): number => Math.hypot(a.x - b.x, a.y - b.y);
const between = (rng: Rng, low: number, high: number) => low + (high - low) * rng();
const onMap = (p: Point, margin = 0) => p.x >= margin && p.x <= WIDTH - margin && p.y >= margin && p.y <= HEIGHT - margin;

/* ---------- The maps ---------- */

/** loss = (sharp * across^2 + gentle * along^2) / 2, turned by `angle`. */
function quadratic(floor: Point, angle: number, gentle: number, sharp: number): Pick<Terrain, 'loss' | 'gradient'> {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const split = (p: Point) => ({
    along: (p.x - floor.x) * cos + (p.y - floor.y) * sin,
    across: (p.y - floor.y) * cos - (p.x - floor.x) * sin,
  });
  return {
    loss(p) {
      const { along, across } = split(p);
      return (gentle * along * along + sharp * across * across) / 2;
    },
    gradient(p) {
      const { along, across } = split(p);
      return { x: gentle * along * cos - sharp * across * sin, y: gentle * along * sin + sharp * across * cos };
    },
  };
}

function bowl(rng: Rng): Terrain {
  const floor = { x: between(rng, 4.2, 5.8), y: between(rng, 3.1, 3.9) };
  const curve = 0.4 * 6 ** rng();
  const angle = between(rng, 0, 2 * Math.PI);
  const away = between(rng, 2.3, 2.8);
  const start = { x: floor.x + away * Math.cos(angle), y: floor.y + away * Math.sin(angle) };
  const shape = quadratic(floor, 0, curve, curve);
  return { id: 'bowl', ...shape, start, floor, goal: shape.loss(start) * 0.015, sharpest: curve };
}

function ravine(rng: Rng): Terrain {
  const floor = { x: between(rng, 6.3, 7), y: between(rng, 3.2, 3.8) };
  const angle = between(rng, 0.12, 0.38) * (rng() < 0.5 ? -1 : 1);
  const sharp = 1.6 * 2 ** rng();
  const gentle = sharp / between(rng, 11, 14);
  const along = between(rng, 4.2, 4.8);
  const across = between(rng, 0.8, 1.1) * (rng() < 0.5 ? -1 : 1);
  const start = {
    x: floor.x - along * Math.cos(angle) - across * Math.sin(angle),
    y: floor.y - along * Math.sin(angle) + across * Math.cos(angle),
  };
  const shape = quadratic(floor, angle, gentle, sharp);
  return mirror({ id: 'ravine', ...shape, start, floor, goal: shape.loss({ x: floor.x - Math.cos(angle) * 0.55, y: floor.y - Math.sin(angle) * 0.55 }), sharpest: sharp }, rng);
}

function valleys(rng: Rng): Terrain {
  const small = { x: between(rng, 3, 3.3), y: between(rng, 3.2, 3.9), depth: between(rng, 2, 2.4), size: 0.85 };
  const deep = { x: between(rng, 6.9, 7.3), y: between(rng, 2.9, 4.1), depth: between(rng, 5, 5.6), size: 1.25 };
  const scale = between(rng, 0.7, 1.5);
  const middle = { x: 5.2, y: 3.5 };
  const lift = 0.16;
  const wells = [small, deep];
  const raw = (p: Point) => {
    let height = (lift * ((p.x - middle.x) ** 2 + (p.y - middle.y) ** 2)) / 2;
    for (const w of wells) height -= w.depth * Math.exp(-(distance(p, w) ** 2) / (2 * w.size ** 2));
    return height;
  };
  const gradient = (p: Point): Point => {
    let x = lift * (p.x - middle.x);
    let y = lift * (p.y - middle.y);
    for (const w of wells) {
      const pull = (w.depth * Math.exp(-(distance(p, w) ** 2) / (2 * w.size ** 2))) / w.size ** 2;
      x += pull * (p.x - w.x);
      y += pull * (p.y - w.y);
    }
    return { x: x * scale, y: y * scale };
  };
  const floor = settle(gradient, deep, scale);
  const trap = settle(gradient, small, scale);
  const lowest = raw(floor);
  const loss = (p: Point) => (raw(p) - lowest) * scale;
  const start = { x: small.x - between(rng, 1.15, 1.45), y: small.y + between(rng, -0.35, 0.35) };
  return mirror({ id: 'valleys', loss, gradient, start, floor, trap, goal: loss(start) * 0.02 }, rng);
}

/** Follows the slope in short steps until the ground is flat. */
function settle(gradient: (p: Point) => Point, from: Point, scale: number): Point {
  let p = { x: from.x, y: from.y };
  for (let i = 0; i < 4000; i++) {
    const g = gradient(p);
    p = { x: p.x - (0.05 / scale) * g.x, y: p.y - (0.05 / scale) * g.y };
  }
  return p;
}

/** Flips a map left to right half of the time, so the way down is not always to the east. */
function mirror(terrain: Terrain, rng: Rng): Terrain {
  if (rng() < 0.5) return terrain;
  const flip = (p: Point): Point => ({ x: WIDTH - p.x, y: p.y });
  return {
    ...terrain,
    loss: (p) => terrain.loss(flip(p)),
    gradient: (p) => {
      const g = terrain.gradient(flip(p));
      return { x: -g.x, y: g.y };
    },
    start: flip(terrain.start),
    floor: flip(terrain.floor),
    ...(terrain.trap && { trap: flip(terrain.trap) }),
  };
}

const makers: Record<MapId, (rng: Rng) => Terrain> = { bowl, ravine, valleys };
export const makeTerrain = (id: MapId, rng: Rng): Terrain => makers[id](rng);

/* ---------- One step ---------- */

export const slopeAt = (terrain: Terrain, p: Point): number => {
  const g = terrain.gradient(p);
  return Math.hypot(g.x, g.y);
};

/**
 * How far the ground keeps falling in a straight line downhill from p, in squares. Stops at the edge
 * of the map.
 */
export function fallLine(terrain: Terrain, p: Point): number {
  const g = terrain.gradient(p);
  const slope = Math.hypot(g.x, g.y);
  if (slope === 0) return 0;
  const at = (far: number): Point => ({ x: p.x - (far * g.x) / slope, y: p.y - (far * g.y) / slope });
  const stride = 0.02;
  let far = 0;
  let height = terrain.loss(p);
  for (;;) {
    const next = at(far + stride);
    const nextHeight = terrain.loss(next);
    if (nextHeight >= height || !onMap(next)) break;
    far += stride;
    height = nextHeight;
  }
  // The turning point lies within one stride of here. Halve the bracket until it is pinned down.
  let low = Math.max(0, far - stride);
  let high = far + stride;
  for (let i = 0; i < 40; i++) {
    const a = low + (high - low) / 3;
    const b = high - (high - low) / 3;
    if (terrain.loss(at(a)) < terrain.loss(at(b))) high = b;
    else low = a;
  }
  return (low + high) / 2;
}

/** What a step taught. The view turns it into words with `explainStep`. */
export type Verdict = 'goal' | 'off-map' | 'climbed' | 'crossed' | 'tiny' | 'short' | 'good';

export interface Step {
  rate: number;
  slope: number;
  /** rate * slope, in squares. */
  length: number;
  from: Point;
  /** Where the step ended. After leaving the map this is the same place as `from`. */
  to: Point;
  /** Where the step pointed, even when that is off the map. */
  aimed: Point;
  before: number;
  /** The height at `aimed`. */
  after: number;
  /** How far the ground fell in that direction before it started to rise. */
  low: number;
  verdict: Verdict;
  /** Close to the bottom of the small valley. */
  trapped: boolean;
}

export function takeStep(terrain: Terrain, from: Point, rate: number): Step {
  const g = terrain.gradient(from);
  const slope = Math.hypot(g.x, g.y);
  const aimed = { x: from.x - rate * g.x, y: from.y - rate * g.y };
  const before = terrain.loss(from);
  const after = terrain.loss(aimed);
  const low = fallLine(terrain, from);
  const length = rate * slope;
  const stays = onMap(aimed);
  const to = stays ? aimed : from;
  const verdict: Verdict = !stays ? 'off-map'
    : after <= terrain.goal ? 'goal'
    : after > before ? 'climbed'
    : length > low * 1.15 ? 'crossed'
    : length < low * 0.1 ? 'tiny'
    : length < low * 0.5 ? 'short'
    : 'good';
  const trapped = terrain.trap !== undefined && distance(to, terrain.trap) < 0.45;
  return { rate, slope, length, from, to, aimed, before, after, low, verdict, trapped };
}

/* ---------- Rounds and points ---------- */

export interface Round {
  terrain: Terrain;
  steps: Step[];
  /** The rates of the shortest route found by searching the slider's rates. */
  best: number[];
  done: boolean;
}

/**
 * Searches for the fewest steps to the goal, keeping the most promising places after each step.
 * Good routes sometimes climb first, so places are spread over the map instead of ranked by height only.
 */
export function shortestRoute(terrain: Terrain, budget = BUDGET): number[] {
  let places: { at: Point; rates: number[] }[] = [{ at: terrain.start, rates: [] }];
  for (let n = 0; n < budget; n++) {
    const found = new Map<string, { at: Point; rates: number[]; height: number }>();
    let winner: { rates: number[]; height: number } | undefined;
    for (const place of places) {
      const g = terrain.gradient(place.at);
      for (const rate of RATES) {
        const at = { x: place.at.x - rate * g.x, y: place.at.y - rate * g.y };
        if (!onMap(at)) break; // a larger rate only goes further out
        const height = terrain.loss(at);
        const rates = [...place.rates, rate];
        if (height <= terrain.goal && (!winner || height < winner.height)) winner = { rates, height };
        const cell = `${Math.round(at.x * 12)},${Math.round(at.y * 12)}`;
        const known = found.get(cell);
        if (!known || height < known.height) found.set(cell, { at, rates, height });
      }
    }
    if (winner) return winner.rates;
    places = [...found.values()].sort((a, b) => a.height - b.height).slice(0, 400);
  }
  return [];
}

export function newRound(id: MapId, rng: Rng): Round {
  // Every map has a route of at most four steps. The few drawn without one are drawn again.
  for (;;) {
    const terrain = makeTerrain(id, rng);
    const best = shortestRoute(terrain, 4);
    if (best.length) return { terrain, steps: [], best, done: false };
  }
}

export const position = (round: Round): Point => round.steps.at(-1)?.to ?? round.terrain.start;
export const won = (round: Round): boolean => round.steps.at(-1)?.verdict === 'goal';

/** Whether the player's route is as short as the one the search found. */
export const foundShortest = (round: Round): boolean => won(round) && round.steps.length <= round.best.length;

/** Takes one step and returns it. The round ends at the goal or when the steps run out. */
export function play(round: Round, rate: number): Step {
  if (round.done) throw new Error('This round is over.');
  const step = takeStep(round.terrain, position(round), rate);
  round.steps.push(step);
  round.done = step.verdict === 'goal' || round.steps.length >= BUDGET;
  return step;
}

/** Ends a round early. Stuck at the bottom of the small valley, there is nothing left to try. */
export function giveUp(round: Round): void {
  round.done = true;
}

export const POINTS = 100;
/** Points lost for each step beyond the shortest route plus one. */
export const STEP_COST = 10;
/** The most a round can give without reaching the flag. */
export const CONSOLATION = 20;

export function points(round: Round): number {
  const { terrain, steps, best } = round;
  if (won(round)) return POINTS - STEP_COST * Math.max(0, steps.length - best.length - 1);
  const drop = 1 - terrain.loss(position(round)) / terrain.loss(terrain.start);
  return Math.round(CONSOLATION * Math.min(1, Math.max(0, drop)));
}

export const MAX_SCORE = POINTS * MAPS.length;

export function stars(score: number): number {
  return score >= 260 ? 3 : score >= 190 ? 2 : score >= 100 ? 1 : 0;
}

/* ---------- Words ---------- */

/** Two or three meaningful digits, without a trailing row of zeros: 0.034, 0.52, 3.1, 148. */
export function show(value: number): string {
  const size = Math.abs(value);
  if (size >= 100) return String(Math.round(value));
  if (size >= 10) return value.toFixed(1).replace(/\.0$/, '');
  if (size >= 0.1) return value.toFixed(2).replace(/\.?0+$/, '');
  if (size < 0.0005) return '0';
  return value.toFixed(3).replace(/0+$/, '');
}

const squares = (value: number) => {
  const text = show(value);
  return `${text} ${text === '1' ? 'square' : 'squares'}`;
};
export const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

const POINTS_OF_COMPASS = ['east', 'south-east', 'south', 'south-west', 'west', 'north-west', 'north', 'north-east'];
/** The compass direction from one place to another. The top of the map is north. */
export function compass(from: Point, to: Point): string {
  const eighth = Math.round(Math.atan2(to.y - from.y, to.x - from.x) / (Math.PI / 4));
  return POINTS_OF_COMPASS[(eighth + 8) % 8]!;
}

export const TITLES: Record<MapId, string> = { bowl: 'The round bowl', ravine: 'The narrow ravine', valleys: 'Two valleys' };
export const TASKS: Record<MapId, string> = {
  bowl: 'The slope points straight at the flag. Pick a learning rate that turns this slope into a step of the right length.',
  ravine: 'The walls are steep and the floor is nearly flat. The slope mostly points at the other wall, not along the floor to the flag.',
  valleys: 'You start above a small valley. The flag stands in the other one, which is deeper.',
};

/** What the latest step did, in terms of rate, slope and step length. */
export function explainStep({ terrain }: Round, step: Step): string {
  const { rate, slope, length, low, before, after, to, verdict } = step;
  const heights = show(before) === show(after) ? `Your height is still ${show(after)}.` : `Height ${show(before)} became ${show(after)}.`;
  if (verdict === 'goal') return `You reached the flag. ${heights}`;
  if (verdict === 'off-map') {
    return `That step was ${squares(length)} long and left the map. The height out there is ${show(after)}, up from ${show(before)}. When this happens in training, the loss shoots up instead of falling. You are back where you stood, and the step is used up.`;
  }
  if (step.trapped) {
    return `${heights} You are near the bottom of the small valley. The ground here is almost flat, so the slope is only ${show(slopeAt(terrain, to))} and a normal rate barely moves you. The flag is in the other valley.`;
  }
  if (verdict === 'climbed') {
    return `Too far. The ground fell for ${squares(low)} and then rose, but you went ${squares(length)}. ${heights} A rate of ${show(rate)} is too large for a slope of ${show(slope)} here.`;
  }
  if (terrain.trap && distance(to, terrain.floor) < distance(to, terrain.trap) && distance(step.from, terrain.floor) > distance(step.from, terrain.trap)) {
    return `You jumped clear over the small valley and landed on the side of the deep one. ${heights} Now you want to settle, not jump.`;
  }
  if (verdict === 'crossed') {
    const back = terrain.gradient(to);
    const forward = terrain.gradient(step.from);
    const turned = back.x * forward.x + back.y * forward.y < 0;
    return `You passed the low point ${squares(low)} away and stopped ${squares(length - low)} beyond it. ${heights}${turned ? ' The slope now points back the way you came.' : ''}`;
  }
  if (verdict === 'tiny' || verdict === 'short') {
    const opening = verdict === 'tiny' ? 'You barely moved' : 'A careful step';
    return `${opening}: ${squares(length)}, while the ground keeps falling for ${squares(low)}. ${heights} A larger rate would have gone further down.`;
  }
  const reached = `A good stride: ${squares(length)}, close to where the ground stops falling. ${heights}`;
  return terrain.id === 'ravine' && slopeAt(terrain, to) < slope / 3
    ? `${reached} You are near the floor of the ravine. It falls gently, so the slope is only ${show(slopeAt(terrain, to))} and the same rate would now give a much shorter step.`
    : reached;
}

/** What the whole round shows about gradient descent. */
export function explainRound(round: Round): string[] {
  const { terrain, best } = round;
  const taken = round.steps.length;
  const shorter = `The shortest route we found takes ${plural(best.length, 'step')}, with ${best.length === 1 ? 'a rate' : 'rates'} of ${best.map(show).join(', then ')}. It is the dashed line on the map.`;
  const outcome = foundShortest(round)
    ? `You reached the flag in ${plural(taken, 'step')}. We searched for a shorter route and found none.`
    : won(round)
      ? `You reached the flag in ${plural(taken, 'step')}. ${shorter}`
      : `You stopped after ${plural(taken, 'step')} at height ${show(terrain.loss(position(round)))}. ${shorter}`;
  // Rounded before dividing, so that the sums in the text add up as they are written.
  const curve = Number(show(terrain.sharpest ?? 1));
  const lesson = {
    bowl: `Slope tells you how steep it is, but not how far away the bottom is. That depends on how sharply the ground curves, which is ${show(curve)} everywhere in this bowl. Here a rate of 1 ÷ ${show(curve)} = ${show(1 / curve)} lands exactly on the flag, and any rate above 2 ÷ ${show(curve)} = ${show(2 / curve)} ends higher than it began.`,
    ravine: `The walls set the limit. They curve at ${show(curve)}, so any rate above 2 ÷ ${show(curve)} = ${show(2 / curve)} bounces you further up the walls each time. At a safe rate, the gentle floor takes many steps. Changing the rate as you go gets around this: a small one to settle on the floor, a large one to run along it.`,
    valleys: 'Small steps lead to the bottom of whichever valley you are in. There the slope is 0, and rate × 0 is no step at all, even though a lower place exists. A step long enough to clear the ridge gets out, and a smaller one afterwards settles you in the deep valley.',
  }[terrain.id];
  return [outcome, lesson];
}
