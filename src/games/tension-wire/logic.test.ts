import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { bestKnob, error, explain, fit, KNOBS, newGame, points, ROUNDS, stars, type Round } from './logic';

const SEEDS = Array.from({ length: 200 }, (_, i) => i + 1);
const play = (seed: number, choose: (round: Round) => number) =>
  stars(newGame(seeded(seed)).map((round) => points(round, choose(round))));
const share = (choose: (round: Round) => number, good: (s: number) => boolean) =>
  SEEDS.filter((seed) => good(play(seed, choose))).length / SEEDS.length;
const validation = (round: Round, knob: number) => error(fit(round.train, knob), round.valid);

describe('tension wire', () => {
  it('has three rounds of three different kinds', () => {
    const game = newGame(seeded(7));
    expect(game).toHaveLength(ROUNDS);
    expect(new Set(game.map((r) => r.kind)).size).toBe(3);
  });

  it('bends less and misses the training pins more as it stiffens', () => {
    const [round] = newGame(seeded(3));
    const misses = [0, 4, 8, 12].map((k) => error(fit(round!.train, k), round!.train));
    expect(misses).toEqual([...misses].sort((a, b) => a - b));
    expect(misses[0]).toBeLessThan(0.02);
  });

  it('gives at most one star for any fixed knob, and for trusting the training error', () => {
    for (let knob = 0; knob <= KNOBS; knob++) expect(share(() => knob, (s) => s <= 1), `knob ${knob}`).toBeGreaterThan(0.8);
    // The training error is smallest at knob 0.
    expect(share(() => 0, (s) => s <= 1)).toBeGreaterThan(0.95);
  });

  it('gives three stars for using the three peeks', () => {
    const peeker = (round: Round) => {
      const first = [2, 5, 8].map((k) => ({ k, v: validation(round, k) }));
      return first.reduce((a, b) => (b.v < a.v ? b : a)).k;
    };
    expect(share(peeker, (s) => s === 3)).toBeGreaterThan(0.75);
  });

  it('gives points for the best knob and explains a floppy choice', () => {
    const [round] = newGame(seeded(5));
    expect(points(round!, bestKnob(round!))).toBe(100);
    expect(explain(round!, 0)).toMatch(/floppy|close/);
  });
});
