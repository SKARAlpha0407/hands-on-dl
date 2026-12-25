import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { BETAS, COURSES, launch, makeNoise, points, RATES, rateAt, stars, type Plan } from './logic';

const SEEDS = [1, 7, 1000, 2000, 123456];
const noises = (seed: number) => {
  const rng = seeded(seed);
  return COURSES.map((course) => makeNoise(course, rng));
};
const every = (betas: readonly number[], flat: boolean): Plan[] =>
  betas.flatMap((beta) => RATES.flatMap((a) =>
    flat ? [{ beta, rates: [a, a, a] as const }] : RATES.flatMap((b) => RATES.map((c) => ({ beta, rates: [a, b, c] as const })))));

describe('Ravine Race', () => {
  it('draws straight lines between the three points', () => {
    const plan: Plan = { beta: 0, rates: [0.2, 0.1, 0] };
    expect(rateAt(plan, 0, 5)).toBeCloseTo(0.2);
    expect(rateAt(plan, 2, 5)).toBeCloseTo(0.1);
    expect(rateAt(plan, 3, 5)).toBeCloseTo(0.05);
    expect(rateAt(plan, 4, 5)).toBeCloseTo(0);
  });

  it('has no rate curve that wins the first map without momentum', () => {
    const course = COURSES[0]!;
    for (const plan of every([0], false)) expect(launch(course, plan, noises(1)[0]!).won).toBe(false);
  });

  it('has no rate curve that wins the last map without momentum', () => {
    for (const seed of SEEDS) {
      const noise = noises(seed)[2]!;
      for (const plan of every([0], false)) expect(launch(COURSES[2]!, plan, noise).won).toBe(false);
    }
  });

  it('has no flat rate that wins a shaking map', () => {
    for (const seed of SEEDS) {
      const noise = noises(seed);
      for (const map of [1, 2]) {
        for (const plan of every(BETAS, true)) expect(launch(COURSES[map]!, plan, noise[map]!).won, `${seed} ${map} ${plan.beta} ${plan.rates[0]}`).toBe(false);
      }
    }
  });

  it('gives at most one star to a player who keeps no speed and never changes the rate', () => {
    const noise = noises(7);
    const best = COURSES.map((course, map) => (every([0], true).some((plan) => launch(course, plan, noise[map]!).won) ? 1 : null));
    expect(stars(best.reduce((sum: number, t) => sum + points(t), 0))).toBeLessThanOrEqual(1);
  });

  it('gives three stars to one sensible plan for each map', () => {
    const plans: Plan[] = [
      { beta: 0.7, rates: [0.05, 0.05, 0.05] },
      { beta: 0.3, rates: [0.2, 0.03, 0.01] },
      { beta: 0.7, rates: [0.05, 0.02, 0.005] },
    ];
    for (const seed of SEEDS) {
      const noise = noises(seed);
      plans.forEach((plan, map) => expect(launch(COURSES[map]!, plan, noise[map]!).won, `${seed} ${map} ${launch(COURSES[map]!, plan, noise[map]!).end}`).toBe(true));
    }
    expect(stars(9)).toBe(3);
  });
});
