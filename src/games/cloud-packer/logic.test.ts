import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { clamp, explain, judge, play, ROUNDS, stars, start, type Cloud } from './logic';

/** `inner` clouds on a small circle and the rest on a large one: no overlap to speak of. */
function ring(inner: number, ri: number, ro: number, a: number, b: number): Cloud[] {
  const at = (i: number, n: number, far: number, turn: number, r: number) => ({
    x: far * Math.cos((2 * Math.PI * i) / n + turn),
    y: far * Math.sin((2 * Math.PI * i) / n + turn),
    r,
  });
  return [
    ...Array.from({ length: inner }, (_, i) => at(i, inner, ri, 0, a)),
    ...Array.from({ length: 10 - inner }, (_, i) => at(i, 10 - inner, ro, 0.3, b)),
  ];
}
/** Good plans, one for each round: clouds that cover the target and hardly overlap. */
const PACKED: Cloud[][] = [
  [[0.71,-0.02,0.42],[-0.27,0.38,0.55],[-0.19,-0.65,0.45],[1.8,0.29,0.73],[0.72,1.5,0.81],[-0.89,1.6,0.75],[-1.68,0.25,0.8],[-1.31,-1.14,0.82],[-0.02,-1.74,0.73],[1.22,-1.17,0.75]],
  [[0,0,0.8],[1.07,0.29,0.31],[1.29,1.37,0.84],[-0.32,1.66,0.67],[-1.32,0.98,0.69],[-1.21,-0.13,0.4],[-1.25,-1.15,0.68],[-0.37,-1.63,0.6],[0.82,-1.14,0.58],[1.83,-0.21,0.66]],
  [[0,0,0.6],[0.93,0.21,0.2],[0.99,0.85,0.89],[-0.07,1.22,0.45],[-0.95,0.89,0.53],[-1.29,-0.14,0.62],[-0.93,-0.91,0.37],[-0.55,-1.18,0.63],[0.39,-1.24,0.4],[1.11,-0.67,0.56]],
].map((plan) => plan.map(([x, y, r]) => ({ x: x!, y: y!, r: r! })));
const CARELESS: Record<string, Cloud[]> = {
  untouched: start(),
  huge: start().map((c) => ({ ...c, r: 1.2 })),
  tiny: ring(2, 0.5, 1.6, 0.2, 0.2),
  hugeSpread: ring(2, 0.6, 1.4, 1.2, 1.2),
};
const total = (plans: readonly Cloud[][], seed: number) => {
  const rng = seeded(seed);
  return ROUNDS.reduce((sum, round, i) => sum + play(round, plans[i]!, rng).points, 0);
};

describe('cloud packer', () => {
  it('gives at most one star to a player who ignores gaps or overlap', () => {
    for (const plan of Object.values(CARELESS))
      for (const seed of [1, 1000, 2000]) expect(stars(total([plan, plan, plan], seed))).toBeLessThanOrEqual(1);
  });

  it('gives three stars for covering the target with clouds kept apart', () => {
    for (const seed of [1, 7, 1000, 2000]) expect(stars(total(PACKED, seed))).toBe(3);
  });

  it('calls a dart outside every cloud a gap, and a dart between two clouds mixed', () => {
    const two = [{ x: -0.5, y: 0, r: 0.8 }, { x: 0.5, y: 0, r: 0.8 }];
    expect(judge(two, 0, 2).fate).toBe('gap');
    expect(judge(two, 0, 0).fate).toBe('mixed');
    expect(judge(two, -0.8, 0)).toMatchObject({ fate: 'clean', digit: 0 });
  });

  it('keeps clouds within reach and within size', () => {
    const held = clamp({ x: 3, y: 4, r: 9 }, ROUNDS[2]!);
    expect(Math.hypot(held.x, held.y)).toBeCloseTo(ROUNDS[2]!.reach);
    expect(held.r).toBe(1.2);
  });

  it('accounts for every dart and names what went wrong', () => {
    const result = play(ROUNDS[0]!, start(), seeded(3));
    const { clean, mixed, gap } = result.share;
    expect(clean + mixed + gap).toBeCloseTo(1);
    expect(explain(result)).toContain('Gaps were the bigger loss');
  });
});
