import { describe, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import {
  BUDGET, compass, distance, explainRound, explainStep, fallLine, foundShortest, giveUp, HEIGHT, makeTerrain, MAPS, MAX_SCORE,
  newRound, play, points, position, RATES, show, slopeAt, stars, takeStep, WIDTH, won,
  type Round,
} from './logic';

const SEEDS = Array.from({ length: 60 }, (_, i) => i);
type Player = (round: Round, rng: Rng) => number;

/** Plays all three maps for many seeds and counts how often each number of stars was reached. */
function starCounts(player: Player): number[] {
  const counts = [0, 0, 0, 0];
  for (const seed of SEEDS) {
    const rng = seeded(seed);
    let total = 0;
    for (const id of MAPS) {
      const round = newRound(id, rng);
      while (!round.done) play(round, player(round, rng));
      total += points(round);
    }
    counts[stars(total)]!++;
  }
  return counts;
}
const nearestRate = (wanted: number) =>
  RATES.reduce((a, b) => (Math.abs(Math.log(b / wanted)) < Math.abs(Math.log(a / wanted)) ? b : a));
/** Reads the map: picks the rate whose step (rate * slope) covers the given distance. */
const toCover = (round: Round, far: number) => nearestRate(far / slopeAt(round.terrain, position(round)));

describe('the maps', () => {
  it.each(MAPS)('%s: slope is the true slope of the height, everywhere', (id) => {
    for (const seed of SEEDS.slice(0, 8)) {
      const terrain = makeTerrain(id, seeded(seed));
      const h = 1e-5;
      for (const p of [terrain.start, { x: 1, y: 1 }, { x: 5.3, y: 3.1 }, { x: 8.8, y: 6 }]) {
        const g = terrain.gradient(p);
        expect(g.x).toBeCloseTo((terrain.loss({ x: p.x + h, y: p.y }) - terrain.loss({ x: p.x - h, y: p.y })) / (2 * h), 5);
        expect(g.y).toBeCloseTo((terrain.loss({ x: p.x, y: p.y + h }) - terrain.loss({ x: p.x, y: p.y - h })) / (2 * h), 5);
      }
    }
  });

  it.each(MAPS)('%s: the flag stands on the lowest point, at height 0, and the start is far above it', (id) => {
    for (const seed of SEEDS) {
      const terrain = makeTerrain(id, seeded(seed));
      expect(terrain.loss(terrain.floor)).toBeCloseTo(0, 6);
      expect(slopeAt(terrain, terrain.floor)).toBeLessThan(1e-6);
      for (let x = 0; x <= WIDTH; x += 0.5) for (let y = 0; y <= HEIGHT; y += 0.5) expect(terrain.loss({ x, y })).toBeGreaterThanOrEqual(-1e-9);
      for (const p of [terrain.start, terrain.floor]) {
        expect(p.x).toBeGreaterThan(0.4);
        expect(p.x).toBeLessThan(WIDTH - 0.4);
        expect(p.y).toBeGreaterThan(0.4);
        expect(p.y).toBeLessThan(HEIGHT - 0.4);
      }
      expect(terrain.loss(terrain.start)).toBeGreaterThan(20 * terrain.goal);
    }
  });

  it('two valleys: the small one is a real dead end between the start and the flag', () => {
    for (const seed of SEEDS) {
      const terrain = makeTerrain('valleys', seeded(seed));
      const trap = terrain.trap!;
      expect(slopeAt(terrain, trap)).toBeLessThan(1e-6);
      expect(terrain.loss(trap)).toBeGreaterThan(5 * terrain.goal);
      for (let angle = 0; angle < 6.3; angle += 0.3) {
        expect(terrain.loss({ x: trap.x + 0.2 * Math.cos(angle), y: trap.y + 0.2 * Math.sin(angle) })).toBeGreaterThan(terrain.loss(trap));
      }
      expect(distance(terrain.start, trap)).toBeLessThan(distance(terrain.start, terrain.floor));
    }
  });
});

describe('a step', () => {
  it('is gradient descent: position minus rate times slope', () => {
    const terrain = makeTerrain('bowl', seeded(1));
    const g = terrain.gradient(terrain.start);
    const step = takeStep(terrain, terrain.start, 0.1);
    expect(step.to.x).toBeCloseTo(terrain.start.x - 0.1 * g.x, 12);
    expect(step.to.y).toBeCloseTo(terrain.start.y - 0.1 * g.y, 12);
    expect(step.length).toBeCloseTo(0.1 * step.slope, 12);
    expect(distance(step.from, step.to)).toBeCloseTo(step.length, 12);
  });

  it('obeys the two limits the game teaches: 1 / curve lands on the flag, above 2 / curve climbs', () => {
    for (const seed of SEEDS) {
      const terrain = makeTerrain('bowl', seeded(seed));
      const curve = terrain.sharpest!;
      expect(distance(takeStep(terrain, terrain.start, 1 / curve).aimed, terrain.floor)).toBeCloseTo(0, 9);
      const height = terrain.loss(terrain.start);
      expect(takeStep(terrain, terrain.start, 1.99 / curve).after).toBeLessThan(height);
      expect(takeStep(terrain, terrain.start, 2.01 / curve).after).toBeGreaterThan(height);
      expect(fallLine(terrain, terrain.start)).toBeCloseTo(distance(terrain.start, terrain.floor), 5);
    }
  });

  it('gets the verdict that fits what happened', () => {
    const { terrain } = newRound('bowl', seeded(2));
    const perfect = 1 / terrain.sharpest!;
    const verdict = (share: number) => takeStep(terrain, terrain.start, share * perfect).verdict;
    expect(verdict(0.05)).toBe('tiny');
    expect(verdict(0.3)).toBe('short');
    expect(verdict(0.7)).toBe('good');
    expect(verdict(1)).toBe('goal');
    expect(verdict(1.6)).toBe('crossed');
    expect(verdict(2.05)).toBe('climbed');
    expect(verdict(40)).toBe('off-map');
    const lost = takeStep(terrain, terrain.start, 40 * perfect);
    expect(lost.to).toEqual(terrain.start);
    expect(lost.after).toBeGreaterThan(lost.before);
  });
});

describe('a round', () => {
  it('ends at the flag or after ten steps, and then takes no more', () => {
    const round = newRound('bowl', seeded(3));
    for (let i = 0; i < BUDGET; i++) expect(play(round, 0.01).verdict).toBe('tiny');
    expect(round.done).toBe(true);
    expect(won(round)).toBe(false);
    expect(() => play(round, 0.01)).toThrow(/over/);
  });

  it('can always be won along the route the search found, for full points', () => {
    for (const seed of SEEDS) {
      for (const id of MAPS) {
        const round = newRound(id, seeded(seed));
        for (const rate of round.best) play(round, rate);
        expect(won(round)).toBe(true);
        expect(foundShortest(round)).toBe(true);
        expect(points(round)).toBe(100);
      }
    }
  });

  it('gives points for fewer steps, and a little for getting lower', () => {
    const slow = newRound('bowl', seeded(4));
    while (!slow.done) play(slow, toCover(slow, 0.6 * fallLine(slow.terrain, position(slow))));
    expect(won(slow)).toBe(true);
    expect(points(slow)).toBeLessThan(100);
    const lost = newRound('bowl', seeded(4));
    giveUp(lost);
    expect(lost.done).toBe(true);
    expect(points(lost)).toBe(0);
    const halfway = newRound('ravine', seeded(4));
    while (!halfway.done) play(halfway, 0.3);
    expect(won(halfway)).toBe(false);
    expect(points(halfway)).toBeGreaterThan(0);
    expect(points(halfway)).toBeLessThanOrEqual(20);
  });
});

describe('the game cannot be won without its idea', () => {
  it('no single learning rate reaches three stars, and none does well', () => {
    for (const rate of RATES) {
      const [, , two, three] = starCounts(() => rate);
      expect(three).toBe(0);
      expect(two! / SEEDS.length).toBeLessThan(0.1);
    }
  });

  it('guessing does not work', () => {
    const [, , two, three] = starCounts((_round, rng) => RATES[Math.floor(rng() * RATES.length)]!);
    expect(three! / SEEDS.length).toBeLessThan(0.05);
    expect(two! / SEEDS.length).toBeLessThan(0.15);
  });

  it('matching the step length to the distance does', () => {
    const [none, one] = starCounts((round) => toCover(round, distance(position(round), round.terrain.floor)));
    expect(none! + one!).toBe(0);
  });

  it('and so does adapting the rate to the ravine as well, for three stars', () => {
    const [, , , three] = starCounts((round) => {
      const here = position(round);
      const settle = round.terrain.id === 'ravine' && round.steps.length % 2 === 0;
      return toCover(round, settle ? fallLine(round.terrain, here) : distance(here, round.terrain.floor));
    });
    expect(three! / SEEDS.length).toBeGreaterThan(0.9);
  });

  it('gives three stars for a perfect score and none for nothing', () => {
    expect(stars(MAX_SCORE)).toBe(3);
    expect(stars(0)).toBe(0);
  });
});

describe('the words', () => {
  it('show numbers the way people write them', () => {
    expect([0, 0.0001, 0.0341, 0.1, 0.5, 1, 2.434, 10, 12.34, 148.2].map(show)).toEqual(['0', '0', '0.034', '0.1', '0.5', '1', '2.43', '10', '12.3', '148']);
  });

  it('name compass directions with north at the top', () => {
    const from = { x: 5, y: 5 };
    expect(compass(from, { x: 9, y: 5 })).toBe('east');
    expect(compass(from, { x: 5, y: 1 })).toBe('north');
    expect(compass(from, { x: 1, y: 9 })).toBe('south-west');
    expect(compass(from, { x: 1, y: 5 })).toBe('west');
  });

  it('explain every kind of step and round in full sentences', () => {
    for (const seed of SEEDS) {
      const rng = seeded(seed);
      for (const id of MAPS) {
        const round = newRound(id, rng);
        while (!round.done) {
          const text = explainStep(round, play(round, RATES[Math.floor(rng() * RATES.length)]!));
          expect(text).not.toMatch(/undefined|NaN|Infinity| 1 squares/);
          expect(text).toMatch(/\.$/);
        }
        for (const text of explainRound(round)) expect(text).not.toMatch(/undefined|NaN|Infinity/);
      }
    }
  });

  it('write sums that add up as shown', () => {
    for (const seed of SEEDS) {
      const text = explainRound(newRound('bowl', seeded(seed)))[1]!;
      const sums = [...text.matchAll(/(\d+) ÷ ([\d.]+) = ([\d.]+)/g)];
      expect(sums).toHaveLength(2);
      for (const [, a, b, c] of sums) expect(show(Number(a) / Number(b))).toBe(c);
    }
  });

  it('say so when the player is stuck in the small valley', () => {
    const round = newRound('valleys', seeded(9));
    let text = '';
    while (!round.done) text = explainStep(round, play(round, 0.3 / (round.terrain.loss(round.terrain.start) / 5.9)));
    expect(round.steps.at(-1)!.trapped).toBe(true);
    expect(text).toMatch(/bottom of the small valley/);
  });
});
