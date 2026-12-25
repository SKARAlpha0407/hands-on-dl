import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { DELTAS, fly, judge, longestWait, makeRun, ROUNDS, shapes, stars, type Rules } from './logic';

/** Plays one game. `choose` sees only the practice run. */
function play(seed: number, choose: (practice: number[]) => Rules): number {
  const rng = seeded(seed);
  let total = 0;
  for (const shape of shapes(rng)) {
    const practice = makeRun(shape, rng);
    total += judge(makeRun(shape, rng), choose(practice.seen)).points;
  }
  return stars(total);
}
const SEEDS = Array.from({ length: 400 }, (_, i) => i * 977 + 3);
const share = (choose: (practice: number[]) => Rules, ok: (s: number) => boolean) =>
  SEEDS.filter((seed) => ok(play(seed, choose))).length / SEEDS.length;

describe('autopilot', () => {
  it('has three rounds', () => expect(shapes(seeded(1))).toHaveLength(ROUNDS));

  it('stops after `patience` epochs without enough improvement', () => {
    expect(fly([0.9, 0.6, 0.7, 0.65, 0.4], { patience: 2, delta: 0, keepBest: true })).toEqual({ stopped: 4, kept: 2 });
    expect(fly([1, 0.99, 0.98], { patience: 2, delta: 0.05, keepBest: true })).toEqual({ stopped: 3, kept: 3 });
    expect(fly([1, 0.5, 0.8], { patience: 9, delta: 0, keepBest: false })).toEqual({ stopped: 3, kept: 3 });
  });

  it('gives three stars to a player who reads the practice run', () => {
    const reader = (seen: number[]): Rules => ({ patience: longestWait(seen, 0.02) + 8, delta: 0.02, keepBest: true });
    expect(share(reader, (s) => s === 3)).toBeGreaterThan(0.9);
  });

  it('gives at most one star to players who ignore the practice run', () => {
    for (const patience of [1, 3, 5, 60]) {
      for (const keepBest of [false, true]) {
        expect(share(() => ({ patience, delta: 0, keepBest }), (s) => s <= 1), `${patience} ${keepBest}`).toBeGreaterThan(0.95);
      }
    }
  });

  it('gives three stars to no single fixed rule', () => {
    // The runs are made once, because there are 300 rules to try on them.
    const games = SEEDS.slice(0, 200).map((seed) => {
      const rng = seeded(seed);
      return shapes(rng).map((shape) => [makeRun(shape, rng), makeRun(shape, rng)][1]!);
    });
    for (let patience = 1; patience <= 60; patience++) {
      for (const delta of DELTAS) {
        const won = games.filter((runs) => stars(runs.reduce((sum, run) => sum + judge(run, { patience, delta, keepBest: true }).points, 0)) === 3);
        expect(won.length / games.length, `${patience} ${delta}`).toBeLessThan(0.2);
      }
    }
  }, 30_000);
});
