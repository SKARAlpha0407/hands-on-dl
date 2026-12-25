import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { allChoices, FLOOR, judge, makeRound, MAX_SCORE, PER_ROUND, quantise, ROUNDS, size, stars, type Bits, type Choice } from './logic';

const rounds = ROUNDS.map(makeRound);
const table = rounds.map((round) => allChoices().map((choice) => ({ choice, ...judge(round, choice) })));
const starsFor = (player: (i: number) => Choice) => stars(rounds.reduce((s, r, i) => s + (judge(r, player(i)).passed ? PER_ROUND : 0), 0));

describe('quantise', () => {
  it('moves no weight more than half a step', () => {
    const w = rounds[0]!.layers[0]!;
    for (const bits of [4, 8, 16] as Bits[]) {
      const step = (Math.max(...w) - Math.min(...w)) / (2 ** bits - 1);
      quantise(w, bits).forEach((v, i) => expect(Math.abs(v - w[i]!)).toBeLessThanOrEqual(step / 2 + 1e-12));
    }
  });
});

describe('rounds', () => {
  it('start with a model that serves every group, and can each be won', () => {
    rounds.forEach((round, i) => {
      for (const v of judge(round, [32, 32, 32]).groups) expect(v).toBeGreaterThan(0.92);
      expect(table[i]!.some((c) => c.passed)).toBe(true);
    });
    expect(starsFor((i) => table[i]!.find((c) => c.passed)!.choice)).toBe(3);
    expect(MAX_SCORE).toBe(300);
  });

  it('give one star at most to a player who takes the best average that fits', () => {
    for (const pick of [0, -1]) {
      expect(
        starsFor((i) => {
          const fit = table[i]!.filter((c) => c.fits);
          const best = Math.max(...fit.map((c) => c.average));
          return fit.filter((c) => c.average >= best - 0.001).at(pick)!.choice;
        }),
      ).toBe(1);
    }
  });

  it('give one star at most for the same bits everywhere, or for the smallest model', () => {
    for (const bits of [32, 16, 8, 4] as Bits[]) expect(starsFor(() => [bits, bits, bits])).toBeLessThanOrEqual(1);
    expect(starsFor((i) => ([32, 16, 8, 4] as Bits[]).map((b): Choice => [b, b, b]).find((c) => size(c) <= rounds[i]!.budget)!)).toBeLessThanOrEqual(1);
  });

  it('rarely reward a player who picks any model that fits', () => {
    const rng = seeded(1);
    let lucky = 0;
    for (let t = 0; t < 2000; t++) {
      const won = table.every((all) => {
        const fit = all.filter((c) => c.fits);
        return fit[Math.floor(rng() * fit.length)]!.passed;
      });
      if (won) lucky++;
    }
    expect(lucky / 2000).toBeLessThan(0.03);
  });

  it('refuse a good average that hides a failing group', () => {
    for (const i of [1, 2]) expect(table[i]!.some((c) => c.fits && c.average >= FLOOR && !c.passed)).toBe(true);
  });
});
