/**
 * Spotlight: lanterns sit around a compass, one key each. The player's arrow is a query. Its dot
 * products with the keys, divided by the square root of the key size, go through softmax: real
 * scaled dot-product attention with keys of size 2. No DOM in this file.
 */
import type { Rng } from '../../lib/nn/random';

export interface Lantern { name: string; angle: number; value: number; shut: boolean }
export interface Arrow { angle: number; length: number }
export interface Round { lanterns: Lantern[]; target: number[]; start: Arrow; hint: string }

export const ROUNDS = 3;
export const MAX_LENGTH = 6;
export const START_LENGTH = 2.5;
export const POINTS = 100;
export const MAX_SCORE = ROUNDS * POINTS;
const NAMES = 'ABCDE';
/** A mix that is off by this share of the light, or more, earns nothing. */
const WORST = 0.25;
/** Off by no more than this earns full points. */
const CLOSE = 0.02;

const rad = (degrees: number) => (degrees * Math.PI) / 180;
export const turn = (degrees: number) => ((degrees % 360) + 360) % 360;

/** The score of each key: (query . key) / sqrt(2). */
export function scores(lanterns: readonly Lantern[], arrow: Arrow): number[] {
  const qx = arrow.length * Math.cos(rad(arrow.angle));
  const qy = arrow.length * Math.sin(rad(arrow.angle));
  return lanterns.map((l) => (qx * Math.cos(rad(l.angle)) + qy * Math.sin(rad(l.angle))) / Math.SQRT2);
}

/** Softmax over the lanterns that are open. A shut lantern gets no light at all. */
export function shares(lanterns: readonly Lantern[], arrow: Arrow): number[] {
  const s = scores(lanterns, arrow).map((score, i) => (lanterns[i]!.shut ? -Infinity : score));
  const top = Math.max(...s);
  const e = s.map((score) => Math.exp(score - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / sum);
}

export const blend = (lanterns: readonly Lantern[], weights: readonly number[]): number =>
  lanterns.reduce((sum, l, i) => sum + l.value * weights[i]!, 0);

/** The share of the light that sits on the wrong lanterns: half the sum of the differences. */
export const offBy = (round: Round, arrow: Arrow): number =>
  shares(round.lanterns, arrow).reduce((sum, w, i) => sum + Math.abs(w - round.target[i]!), 0) / 2;

export function points(round: Round, arrow: Arrow): number {
  const off = offBy(round, arrow);
  return Math.round(POINTS * Math.max(0, Math.min(1, (WORST - off) / (WORST - CLOSE))));
}

export function stars(total: number): number {
  return total >= 255 ? 3 : total >= 200 ? 2 : total >= 100 ? 1 : 0;
}

export function newGame(rng: Rng): Round[] {
  const between = (lo: number, hi: number) => lo + (hi - lo) * rng();
  const make = (angles: number[], aim: Arrow, shut: number, hint: string): Round => {
    const spin = between(0, 360);
    const tens = [10, 20, 30, 40, 50, 60, 70, 80, 90];
    const lanterns = angles.map((angle, i) => ({
      name: NAMES[i]!,
      angle: turn(angle + spin),
      value: tens.splice(Math.floor(rng() * tens.length), 1)[0]!,
      shut: i === shut,
    }));
    const target = shares(lanterns, { angle: aim.angle + spin, length: aim.length });
    // The arrow starts well away from the answer.
    const start = { angle: Math.round(turn(aim.angle + spin + between(100, 260))), length: START_LENGTH };
    return { lanterns, target, start, hint };
  };
  const side = () => (rng() < 0.5 ? -1 : 1);
  return [
    // A sharp mix of two neighbours: only a long arrow between them does it.
    make([0, 90, 180, 270], { angle: 45 + side() * between(8, 15), length: between(5, 5.6) }, -1, 'Two lanterns share nearly all the light.'),
    // A soft mix of all five: only a short arrow does it.
    make([0, 65, 150, 215, 290], { angle: between(0, 360), length: between(0.7, 1.1) }, -1, 'Every lantern gets some light.'),
    // The answer points at a shut lantern, so its light goes to the neighbours.
    make([0, 70, 140, 220, 295], { angle: 70 + side() * between(6, 16), length: between(4.6, 5.4) }, 1, 'One lantern is shut. Softmax never sees it.'),
  ];
}

export function explain(round: Round, arrow: Arrow): string {
  if (points(round, arrow) === POINTS) return 'The angle set which keys match, and the length set how sharply softmax chose between them.';
  const got = Math.max(...shares(round.lanterns, arrow));
  const want = Math.max(...round.target);
  if (got > want + 0.05) return 'Your light was too focused. A longer arrow makes every score larger, so softmax picks harder. Shorten it.';
  if (got < want - 0.05) return 'Your light was too spread out. Small scores give nearly equal shares. Stretch the arrow.';
  return 'The sharpness was about right, but the direction was not. Turn towards the lantern that needs more light.';
}
