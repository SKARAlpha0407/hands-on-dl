import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import {
  allKinds, BUDGET, COSTS, FAULTS, makeCase, MAX_SCORE, pickFaults, points, report, runTest, stars, suspects, TESTS,
  type Case, type Fault, type TestId,
} from './logic';

const SEEDS = Array.from({ length: 40 }, (_, i) => i * 1000 + 7);
const cases = SEEDS.map((seed) => {
  const c = makeCase(seeded(seed));
  return { c, kinds: allKinds(c) };
});

/** Picks its next test from the results so far, then names the first suspect. */
function careful(c: Case, kinds: ReturnType<typeof allKinds>, truth: Fault): number {
  const found: [TestId, string][] = [];
  const run = (test: TestId) => {
    found.push([test, runTest(c, truth, test).kind]);
    return found.at(-1)![1];
  };
  const steps = run('gauges');
  if (steps === 'large') run('first');
  else if (steps === 'usual' && run('batch') === 'learned') run('look');
  expect(found.reduce((sum, [t]) => sum + COSTS[t], 0)).toBeLessThanOrEqual(BUDGET);
  const left = suspects(kinds, found);
  return points(truth, left[0]!, left);
}

describe('Training Clinic', () => {
  it('lets a player who eliminates prove every fault within the time', () => {
    for (const { c, kinds } of cases) for (const fault of FAULTS) expect(careful(c, kinds, fault), fault).toBe(100);
  }, 60000);

  it('gives at most one star for guessing, even with luck every time', () => {
    for (const truth of FAULTS) expect(points(truth, truth, FAULTS)).toBe(30);
    expect(stars(90)).toBe(1);
    expect(stars(MAX_SCORE)).toBe(3);
  });

  it('cannot be solved by one fixed set of tests', () => {
    // Every set of tests that fits the budget leaves two faults looking alike somewhere.
    for (let mask = 1; mask < 1 << TESTS.length; mask++) {
      const set = TESTS.filter((_, i) => mask & (1 << i));
      if (set.reduce((sum, t) => sum + COSTS[t], 0) > BUDGET) continue;
      const solvesAll = cases.every(({ kinds }) => new Set(FAULTS.map((f) => set.map((t) => kinds[f][t]).join())).size === FAULTS.length);
      expect(solvesAll, set.join()).toBe(false);
    }
  });

  it('reports something wrong for every fault', () => {
    for (const { c } of cases.slice(0, 10)) {
      const healthy = report(c, null);
      for (const fault of FAULTS) {
        const sick = report(c, fault);
        expect(sick.score < healthy.score - 0.03 || sick.loss > 3 * healthy.loss, fault).toBe(true);
      }
    }
  });

  it('draws three different faults', () => {
    for (const seed of SEEDS) expect(new Set(pickFaults(seeded(seed))).size).toBe(3);
  });
});
