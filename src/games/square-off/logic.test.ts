import { describe, expect, it } from 'vitest';
import { gaussian, seeded, type Rng } from '../../lib/nn/random';
import {
  areaOf, bestMove, bestTotal, biasOf, BUDGET, dragsLeft, drop, explainMove, explainRound, formula, fromWeights, GRIPS, heightOf, HIGH, largest, LATEST,
  leastAbsolute, leastSquares, MAX_SCORE, moveGrip, newRound, PAR, PER_KM, pointer, points, predict, residual, ROUNDS, show, squareOn, squareSum, stars,
  total, totalArea, totalLength, weightOf, whole, WIDE, won,
  type Grip, type Line, type Round, type Walk,
} from './logic';

const SEEDS = Array.from({ length: 150 }, (_, i) => i);
const TWO_WALKS: Walk[] = [{ km: 1, minutes: 12 }, { km: 2, minutes: 24 }];

type Plan = { grip: Grip; height: number };
type Player = (round: Round, rng: Rng) => Plan;

/** Plays all three rounds for many seeds and gives the share of games that ended with 0, 1, 2 and 3 stars. */
function starShares(player: Player): number[] {
  const counts = [0, 0, 0, 0];
  for (const seed of SEEDS) {
    const rng = seeded(seed);
    let sum = 0;
    for (const id of ROUNDS) {
      const round = newRound(id, rng);
      while (!round.done) {
        const { grip, height } = player(round, rng);
        drop(round, grip, moveGrip(round.line, grip, height));
      }
      sum += points(round);
    }
    counts[stars(sum)]!++;
  }
  return counts.map((count) => count / SEEDS.length);
}

/** Hands and eyes are not exact. */
const shaky = (rng: Rng, spread = 1.5) => spread * gaussian(rng);

/** Has a line in mind and brings the end that is further off to it, one drag at a time. */
const aimFor = (goal: (round: Round) => Line, spread?: number): Player => (round, rng) => {
  const line = goal(round);
  const grip: Grip = Math.abs(line.left - round.line.left) > Math.abs(line.right - round.line.right) ? 'left' : 'right';
  return { grip, height: line[grip as 'left' | 'right'] + shaky(rng, spread) };
};

/** Looks at the squares only: for each grip, where is their total area smallest? Takes the grip that saves most. */
const watchSquares: Player = (round, rng) => {
  const lines = GRIPS.map((grip) => ({ grip, line: bestMove(round.line, grip, round.walks) }));
  const { grip, line } = lines.reduce((a, b) => (totalArea(b.line, round.walks) < totalArea(a.line, round.walks) ? b : a));
  return { grip, height: heightOf(line, grip) + shaky(rng) };
};

/** The line whose largest miss is as small as possible, found by a search: only the largest square counts. */
const found = new Map<readonly Walk[], Line>();
function smallestLargest(walks: readonly Walk[]): Line {
  const known = found.get(walks);
  if (known) return known;
  let best: Line = { left: 0, right: 0 };
  let height = Infinity;
  for (let left = 0; left <= HIGH; left++) {
    for (let right = 0; right <= HIGH; right++) {
      const miss = Math.max(...walks.map((walk) => Math.abs(residual({ left, right }, walk))));
      if (miss < height) [best, height] = [{ left, right }, miss];
    }
  }
  found.set(walks, best);
  return best;
}

describe('lines and squares', () => {
  it('a line is weight times km plus bias', () => {
    const line = fromWeights(12, 30);
    expect(line).toEqual({ left: 30, right: 78 });
    expect([weightOf(line), biasOf(line)]).toEqual([12, 30]);
    expect(predict(line, 2)).toBe(54);
    expect(formula({ left: 21, right: 59 })).toBe('minutes = 9.5 × km + 21');
  });

  it('the total area of the two walks of the lesson is 144 + 576 = 720 for a line at zero, a mean of 360', () => {
    expect(residual({ left: 0, right: 0 }, TWO_WALKS[1]!)).toBe(24);
    expect(totalArea({ left: 0, right: 0 }, TWO_WALKS)).toBe(720);
    expect(totalLength({ left: 0, right: 0 }, TWO_WALKS)).toBe(36);
  });

  it('draws true squares that stay on the board and touch both the walk and the line', () => {
    for (const seed of SEEDS.slice(0, 40)) {
      const { line, walks } = newRound('lost', seeded(seed));
      for (const walk of walks) {
        const { x, y, side } = squareOn(line, walk);
        expect(side ** 2).toBeCloseTo(areaOf(line, walk), 9);
        expect(x).toBeGreaterThanOrEqual(0);
        expect(x + side).toBeLessThanOrEqual(WIDE + 1e-9);
        expect(walk.km * PER_KM).toBeGreaterThanOrEqual(x - 1e-9);
        expect(walk.km * PER_KM).toBeLessThanOrEqual(x + side + 1e-9);
        expect([y, y + side].map((v) => v.toFixed(6))).toContain(walk.minutes.toFixed(6));
        expect([y, y + side].map((v) => v.toFixed(6))).toContain(predict(line, walk.km).toFixed(6));
      }
    }
  });

  it('an end turns the line, the middle lifts it, and neither leaves the board', () => {
    const line = { left: 20, right: 50 };
    expect(moveGrip(line, 'left', 25)).toEqual({ left: 25, right: 50 });
    expect(moveGrip(line, 'right', 90)).toEqual({ left: 20, right: HIGH });
    expect(moveGrip(line, 'middle', 40)).toEqual({ left: 25, right: 55 });
    expect(moveGrip(line, 'middle', 0)).toEqual({ left: 0, right: 30 });
  });
});

describe('the best line', () => {
  it('has zero slope in both directions, so no small change makes the total smaller', () => {
    for (const seed of SEEDS) {
      const { walks } = newRound('lost', seeded(seed));
      const best = leastSquares(walks);
      const misses = walks.map((walk) => residual(best, walk));
      expect(misses.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 8);
      expect(misses.reduce((a, miss, i) => a + miss * walks[i]!.km, 0)).toBeCloseTo(0, 8);
      for (const [left, right] of [[0.1, 0], [-0.1, 0], [0, 0.1], [0, -0.1], [0.1, -0.1]] as const) {
        expect(totalArea({ left: best.left + left, right: best.right + right }, walks)).toBeGreaterThan(bestTotal(walks));
      }
    }
  });

  it('for sides instead of areas is found too: no line nearby is shorter', () => {
    for (const seed of SEEDS.slice(0, 40)) {
      const { walks } = newRound('tidy', seeded(seed));
      const kept = leastAbsolute(walks);
      for (let left = -6; left <= 6; left += 1) for (let right = -6; right <= 6; right += 1) {
        expect(totalLength({ left: kept.left + left, right: kept.right + right }, walks)).toBeGreaterThanOrEqual(totalLength(kept, walks) - 1e-9);
      }
    }
  });

  it('for one grip is the best place for that grip', () => {
    const { line, walks } = newRound('tidy', seeded(5));
    for (const grip of GRIPS) {
      const best = bestMove(line, grip, walks);
      const least = totalArea(best, walks);
      for (const by of [-1, 1]) expect(totalArea(moveGrip(best, grip, heightOf(best, grip) + by), walks)).toBeGreaterThan(least);
    }
  });
});

describe('the rounds', () => {
  it.each(ROUNDS)('%s: every walk is on the board, and the start is far from the target', (id) => {
    for (const seed of SEEDS) {
      const round = newRound(id, seeded(seed));
      for (const walk of [...round.walks, ...(round.waiting ? [round.waiting] : [])]) {
        expect(walk.km).toBeGreaterThanOrEqual(0.2);
        expect(walk.km).toBeLessThanOrEqual(3.8);
        expect(walk.minutes).toBeGreaterThanOrEqual(4);
        expect(walk.minutes).toBeLessThanOrEqual(HIGH - 4);
      }
      expect(total(round)).toBeGreaterThan(1.8 * round.target);
      expect(bestTotal(round.walks)).toBeLessThan(round.target);
      for (const grip of GRIPS) expect(totalArea(bestMove(round.line, grip, round.walks), round.walks)).toBeGreaterThan(round.target);
    }
  });

  it('can always be won in two drags by the least-squares line, and the late one in four', () => {
    for (const seed of SEEDS) {
      for (const id of ROUNDS) {
        const round = newRound(id, seeded(seed));
        while (!round.done) {
          const { grip, height } = aimFor((r) => leastSquares(r.walks), 0)(round, seeded(0));
          drop(round, grip, moveGrip(round.line, grip, height));
        }
        expect(won(round)).toBe(true);
        expect(round.moves.length).toBeLessThanOrEqual(id === 'late' ? 4 : 2);
        expect(points(round)).toBe(100);
      }
    }
  });

  it('one far walk dominates: it costs the crowd\'s best line more than all others together, and that line misses the target', () => {
    for (const seed of SEEDS) {
      for (const id of ['lost', 'late'] as const) {
        const round = newRound(id, seeded(seed));
        while (round.waiting) drop(round, 'middle', round.line);
        const others = round.walks.filter((_, i) => i !== round.odd);
        const alone = leastSquares(others);
        const far = areaOf(alone, round.walks[round.odd!]!);
        expect(largest(alone, round.walks)).toBe(round.odd);
        expect(far).toBeGreaterThan(3 * totalArea(alone, others));
        expect(totalArea(alone, round.walks)).toBeGreaterThan(round.target);
      }
    }
  });

  it('the late entry comes when the first target is met, or after three drags, and raises the total', () => {
    const quick = newRound('late', seeded(3));
    const count = quick.walks.length;
    const best = leastSquares(quick.walks);
    expect(drop(quick, 'left', { ...quick.line, left: best.left }).arrival).toBe(false);
    const move = drop(quick, 'right', best);
    expect(move.arrival).toBe(true);
    expect(quick.walks).toHaveLength(count + 1);
    expect(total(quick)).toBeGreaterThan(move.after + 300);
    expect(quick.done).toBe(false);
    const slow = newRound('late', seeded(3));
    for (let i = 1; i <= LATEST; i++) expect(drop(slow, 'left', slow.line).arrival).toBe(i === LATEST);
  });

  it('ends when the drags run out, and then takes no more', () => {
    const round = newRound('tidy', seeded(1));
    for (let i = 0; i < BUDGET.tidy; i++) drop(round, 'left', round.line);
    expect(round.done).toBe(true);
    expect(dragsLeft(round)).toBe(0);
    expect(won(round)).toBe(false);
    expect(points(round)).toBe(0);
    expect(() => drop(round, 'left', round.line)).toThrow(/over/);
  });

  it('takes ten points for each drag beyond the free ones', () => {
    const round = newRound('tidy', seeded(1));
    for (let i = 0; i < PAR.tidy; i++) drop(round, 'left', round.line);
    drop(round, 'left', leastSquares(round.walks));
    expect(won(round)).toBe(true);
    expect(points(round)).toBe(90);
  });
});

describe('the game cannot be won without its idea', () => {
  const few = (shares: number[], label: string) => {
    if (process.env.SHOW) console.log(label, shares.map((share) => share.toFixed(2)).join(' '));
    expect(shares[3], label).toBeLessThan(0.05);
    expect(shares[2]! + shares[3]!, label).toBeLessThan(0.1);
  };

  it('staying close to most of the walks rarely gets a second star', () => {
    few(starShares(aimFor((round) => leastAbsolute(round.walks))), 'most walks');
    few(starShares(aimFor((round) => leastSquares(round.walks.filter((_, i) => i !== round.odd)))), 'without the far walk');
  });

  it('neither does joining the first and the last walk', () => {
    few(starShares(aimFor(({ walks }) => {
      const sorted = [...walks].sort((a, b) => a.km - b.km);
      const [a, b] = [sorted[0]!, sorted.at(-1)!];
      const w = (b.minutes - a.minutes) / (b.km - a.km);
      return fromWeights(w, a.minutes - w * a.km);
    })), 'ends');
  });

  it('nor making only the largest square small: the total counts', () => {
    few(starShares(aimFor((round) => smallestLargest(round.walks))), 'largest only');
  });

  it('nor guessing', () => {
    few(starShares((_round, rng) => ({ grip: GRIPS[Math.floor(rng() * 3)]!, height: 5 + rng() * 60 })), 'guess');
  });

  it('nor pushing the line about and watching only whether the number falls', () => {
    few(starShares((round, rng) => {
      const last = round.moves.at(-1);
      // Going on in a direction that helped, and turning back from one that did not.
      if (last && !last.arrival) {
        const by = heightOf(last.to, last.grip) - heightOf(last.from, last.grip);
        if (last.after < last.before) return { grip: last.grip, height: heightOf(round.line, last.grip) + by };
        return { grip: last.grip, height: heightOf(last.from, last.grip) - by };
      }
      const grip = GRIPS[Math.floor(rng() * 3)]!;
      return { grip, height: heightOf(round.line, grip) + (rng() < 0.5 ? -1 : 1) * (6 + 6 * rng()) };
    }), 'number only');
  });

  it('but making the total area small does, with an unsteady hand: three stars', () => {
    const shares = starShares(watchSquares);
    const planned = starShares(aimFor((round) => leastSquares(round.walks)));
    if (process.env.SHOW) console.log('squares', shares, 'planned', planned);
    expect(shares[3]).toBeGreaterThan(0.85);
    expect(planned[3]).toBeGreaterThan(0.9);
  });

  it('gives three stars for a perfect score and none for nothing', () => {
    expect(stars(MAX_SCORE)).toBe(3);
    expect(stars(0)).toBe(0);
  });
});

describe('the words', () => {
  it('show numbers the way people write them', () => {
    expect([0, 0.04, 4, 4.25, -3.5, 12.96].map(show)).toEqual(['0', '0', '4', '4.3', '−3.5', '13']);
    expect([7, 999.6, 1234.5, 12000].map(whole)).toEqual(['7', '1,000', '1,235', '12,000']);
    expect(squareSum(-22.41)).toBe('22.4 × 22.4 = 502');
  });

  it('are full sentences for every kind of drag and round, with sums that add up as shown', () => {
    const number = (text: string) => Number(text.replaceAll(',', ''));
    let trades = 0;
    for (const seed of SEEDS) {
      const rng = seeded(seed);
      for (const id of ROUNDS) {
        const round = newRound(id, rng);
        const texts = [pointer(round)];
        while (!round.done) {
          const { grip, height } = rng() < 0.5 ? watchSquares(round, rng) : { grip: GRIPS[Math.floor(rng() * 3)]!, height: rng() * HIGH };
          const move = drop(round, grip, moveGrip(round.line, grip, height));
          const text = explainMove(round, move);
          texts.push(text);
          // "lost 502 ... gained only 31 ... 900 became 429": the reader can redo this sum.
          const parts = [...text.matchAll(/(lost|gained)(?: only)? ([\d,]+)/g)].map(([, way, n]) => (way === 'lost' ? -1 : 1) * number(n!));
          if (parts.length) {
            const [, before, after] = /([\d,]+) became ([\d,]+)/.exec(text)!;
            expect(number(before!) + parts[0]! + parts[1]!, text).toBe(number(after!));
            trades++;
          }
        }
        const closing = explainRound(round);
        texts.push(...closing);
        if (id === 'lost') {
          const [all, far, crowd, grown, cut] = [...closing[1]!.matchAll(/(?:scores|costs|from|to) ([\d,]+)/g)].map(([, n]) => number(n!));
          expect(far! + crowd!, closing[1]).toBe(all);
          expect(grown! + cut!, closing[1]).toBe(Math.round(bestTotal(round.walks)));
        }
        for (const text of texts) {
          expect(text).not.toMatch(/undefined|NaN|Infinity|(?<![\d.])1 minutes| {2}/);
          expect(text).toMatch(/^[A-Z].*\.$/);
          for (const [, a, b, c] of text.matchAll(/([\d.]+) × ([\d.]+) = ([\d,]+)/g)) expect(whole(Number(a) * Number(b))).toBe(c);
        }
      }
    }
    expect(trades).toBeGreaterThan(50);
  });

  it('give advice that is right for a line anywhere: every nudge they name makes the total smaller', () => {
    let turns = 0;
    let lifts = 0;
    for (const seed of SEEDS) {
      const rng = seeded(seed);
      for (const id of ROUNDS) {
        const round = newRound(id, rng);
        while (round.waiting) drop(round, 'left', round.line);
        const best = leastSquares(round.walks);
        for (let i = 0; i < 20; i++) {
          const near = (height: number) => Math.min(HIGH - 1, Math.max(1, height + 40 * (rng() - 0.5)));
          round.line = { left: near(best.left), right: near(best.right) };
          const text = pointer(round);
          const after = (grip: Grip, by: number) => totalArea(moveGrip(round.line, grip, heightOf(round.line, grip) + by), round.walks);
          const lift = /so (lift|lower) it/.exec(text)?.[1];
          const turn = /: (raise|lower) its (left|right) end/.exec(text);
          if (lift) {
            lifts++;
            expect(after('middle', lift === 'lift' ? 0.1 : -0.1), text).toBeLessThan(total(round));
          }
          if (turn) {
            turns++;
            const steeper = weightOf(best) > weightOf(round.line);
            expect(text).toContain(steeper ? 'larger weight' : 'smaller weight');
            expect(steeper).toBe(turn[1] === 'raise' ? turn[2] === 'right' : turn[2] === 'left');
            expect(after(turn[2] as Grip, turn[1] === 'raise' ? 0.1 : -0.1), text).toBeLessThan(total(round));
          }
        }
      }
    }
    expect(Math.min(turns, lifts)).toBeGreaterThan(100);
  });

  it('say what the late entry changed, and absolute error moves less than squared error', () => {
    for (const seed of SEEDS) {
      const round = newRound('late', seeded(seed));
      while (!round.done) {
        const { grip, height } = watchSquares(round, seeded(seed));
        drop(round, grip, moveGrip(round.line, grip, height));
      }
      const texts = explainRound(round);
      const [before, after] = [...texts[1]!.matchAll(/said ([\d.]+) minutes.* says ([\d.]+)\./g)][0]!.slice(1).map(Number);
      const kept = Number(/says ([\d.]+) minutes/.exec(texts[2]!)![1]);
      const km = Number(/a walk of (\d) km/.exec(texts[1]!)![1]);
      expect(show(predict(leastSquares(round.walks), km))).toBe(show(after!));
      expect(Math.abs(after! - before!)).toBeGreaterThan(5);
      expect(Math.abs(kept - before!)).toBeLessThan(0.55 * Math.abs(after! - before!));
    }
  });
});
