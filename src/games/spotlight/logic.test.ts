import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { MAX_LENGTH, newGame, offBy, points, shares, stars, START_LENGTH, type Arrow, type Round } from './logic';

const games = Array.from({ length: 60 }, (_, seed) => newGame(seeded(seed)));
const angles = Array.from({ length: 360 }, (_, i) => i);
const lengths = Array.from({ length: 61 }, (_, i) => i / 10);
const best = (round: Round, arrows: Arrow[]) => Math.max(...arrows.map((a) => points(round, a)));
const total = (rounds: Round[], play: (r: Round) => number) => rounds.reduce((sum, r) => sum + play(r), 0);
const top = (r: Round) => r.lanterns[r.target.indexOf(Math.max(...r.target))]!.angle;

describe('spotlight', () => {
  it('computes softmax of the scaled dot products', () => {
    const lanterns = [0, 90, 180].map((angle) => ({ name: 'x', angle, value: 1, shut: false }));
    const w = shares(lanterns, { angle: 0, length: 2 * Math.SQRT2 });
    expect(w[0]).toBeCloseTo(Math.exp(2) / (Math.exp(2) + 1 + Math.exp(-2)), 6);
    expect(shares(lanterns.map((l, i) => ({ ...l, shut: i === 0 })), { angle: 0, length: 3 })[0]).toBe(0);
  });

  it('gives three stars to a player who turns and stretches', () => {
    for (const game of games) {
      const score = total(game, (r) => best(r, angles.flatMap((angle) => lengths.map((length) => ({ angle, length })))));
      expect(stars(score)).toBe(3);
    }
  }, 30_000);

  it('gives at most one star for aiming without ever changing the length', () => {
    for (const game of games) {
      const score = total(game, (r) => best(r, angles.map((angle) => ({ angle, length: START_LENGTH }))));
      expect(stars(score)).toBeLessThanOrEqual(1);
    }
  });

  it('gives at most one star for pointing at the brightest target with a fixed or full length', () => {
    for (const length of [START_LENGTH, MAX_LENGTH]) {
      for (const game of games) expect(stars(total(game, (r) => points(r, { angle: top(r), length })))).toBeLessThanOrEqual(1);
    }
  });

  it('gives no star for locking the arrow as it is', () => {
    for (const game of games) {
      expect(stars(total(game, (r) => points(r, r.start)))).toBe(0);
      for (const r of game) expect(offBy(r, r.start)).toBeGreaterThan(0.1);
    }
  });
});
