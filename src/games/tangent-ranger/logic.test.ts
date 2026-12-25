import { describe, expect, it } from 'vitest';
import { gaussian, seeded, type Rng } from '../../lib/nn/random';
import {
  allReadings, clampTilt, done, explainRound, explainSpot, FLUSH, FOG_NUDGES, grade, lock, MAX_SCORE, meaning, mostSurprising, newRound, NUDGES,
  points, readingAt, READINGS, readingsLeft, ROUND_POINTS, ROUNDS, show, SPOTS, spotNumber, stars, STEEPEST, takeReading, TAKEAWAYS, TASKS, towardsTop, WIDTH, working,
  type Round, type RoundId, type Spot,
} from './logic';

const SEEDS = Array.from({ length: 80 }, (_, i) => i);
/** Decides how to lay the plank at the current spot. */
type Move = (round: Round, spot: Spot, rng: Rng) => number;
type Player = Record<RoundId, Move>;

/** Drawing a hill takes some milliseconds and many tests use the same ones, so each is drawn once. */
const drawn = new Map<string, Round>();
function hillFor(id: RoundId, seed: number): Round {
  const key = `${id} ${seed}`;
  if (!drawn.has(key)) drawn.set(key, newRound(id, seeded(seed)));
  const { hill, spots } = drawn.get(key)!;
  return { id, hill, spots: spots.map((spot) => ({ ...spot, readings: [...spot.readings] })), locks: [] };
}
function playRound(id: RoundId, move: Move, seed: number): Round {
  const round = hillFor(id, seed);
  const rng = seeded(seed + 1000 * ROUNDS.indexOf(id) + 7);
  while (!done(round)) lock(round, move(round, round.spots[spotNumber(round)]!, rng));
  return round;
}
/** The share of games that ended with each number of stars. */
function starShares(player: Player): number[] {
  const shares = [0, 0, 0, 0];
  for (const seed of SEEDS) shares[stars(ROUNDS.reduce((sum, id) => sum + points(playRound(id, player[id], seed)), 0))]! += 1 / SEEDS.length;
  return shares;
}
const average = (id: RoundId, move: Move) => SEEDS.reduce((sum, seed) => sum + points(playRound(id, move, seed)), 0) / SEEDS.length;

/* ---------- Players ---------- */

/** A hand and an eye are never exact. */
const byEye = (slope: number, spread: number, rng: Rng) => slope + spread * gaussian(rng);
const anyhow: Move = (_round, _spot, rng) => -STEEPEST + 2 * STEEPEST * rng();
const farView: Move = ({ hill }, spot, rng) => byEye(hill.farSlope(spot.x), 0.04, rng);
const atSummit: Move = ({ hill }, spot, rng) => byEye(towardsTop(hill, spot.x), 0.04, rng);
/** "The higher, the steeper": mistakes the height for the slope. */
const byHeight: Move = ({ hill }, spot) => hill.height(spot.x) / hill.height(hill.top);
const riseOnly: Move = (_round, spot) => spot.readings[0]!.rise;
const alwaysNudge = (nudge: number): Move => (round) => takeReading(round, nudge).slope;

const lookClosely: Move = ({ hill }, spot, rng) => byEye(hill.slope(spot.x), 0.05, rng);
const zoomIn: Move = ({ hill }, spot, rng) => byEye(hill.slope(spot.x), 0.025, rng);
const divide: Move = (_round, spot) => Math.round((100 * spot.readings[0]!.rise) / spot.readings[0]!.nudge) / 100;
/** Avoids both ends: a medium nudge, close enough for straight ground and large enough for the altimeter. */
const mediumNudge = alwaysNudge(0.3);
const ranger: Player = { look: lookClosely, zoom: zoomIn, fog: divide, nudge: mediumNudge };

/* ---------- The ground ---------- */

describe('the hills', () => {
  it.each(ROUNDS)('%s: the slope is the true slope of the height, everywhere', (id) => {
    for (const seed of SEEDS.slice(0, 12)) {
      const { hill, spots } = hillFor(id, seed);
      const h = 1e-5;
      for (const x of [5, 23.4, 50, 71.7, 96, ...spots.map((spot) => spot.x)]) {
        expect(hill.slope(x)).toBeCloseTo((hill.height(x + h) - hill.height(x - h)) / (2 * h), 6);
      }
    }
  });

  it.each(ROUNDS)('%s: the hill fits the picture, and its spots are apart, in order and not all uphill', (id) => {
    for (const seed of SEEDS) {
      const { hill, spots } = hillFor(id, seed);
      for (let x = 0; x <= WIDTH; x += 1) {
        expect(hill.height(x)).toBeGreaterThan(5);
        expect(hill.height(x)).toBeLessThan(46);
      }
      expect(spots).toHaveLength(SPOTS);
      spots.forEach((spot, n) => {
        expect(spot.x).toBeGreaterThanOrEqual(18);
        expect(spot.x).toBeLessThanOrEqual(82);
        if (n) expect(spot.x - spots[n - 1]!.x).toBeGreaterThanOrEqual(12.9);
        expect(Math.abs(spot.slope)).toBeLessThanOrEqual(1.31);
        expect(Math.abs(spot.slope - hill.slope(spot.x))).toBeLessThan(0.0051);
        expect(Math.abs(spot.tilt - spot.slope)).toBeGreaterThan(0.3);
      });
      expect(spots.some((spot) => spot.slope > 0)).toBe(true);
      expect(spots.some((spot) => spot.slope < 0)).toBe(true);
    }
  });

  it('look: the middle spot is the summit, where the slope is 0', () => {
    for (const seed of SEEDS) {
      const { hill, spots } = hillFor('look', seed);
      expect(spots[1]!.x).toBe(hill.top);
      expect(Math.abs(spots[1]!.slope)).toBeLessThanOrEqual(0.01);
      for (let x = 0; x <= WIDTH; x += 0.5) expect(hill.height(x)).toBeLessThanOrEqual(hill.height(hill.top) + 1e-3);
    }
  });

  it('zoom: from far away every spot looks wrong, and one looks the wrong way round', () => {
    for (const seed of SEEDS) {
      const round = hillFor('zoom', seed);
      for (const { x } of round.spots) expect(Math.abs(round.hill.slope(x) - round.hill.farSlope(x))).toBeGreaterThan(0.3);
      const { x } = mostSurprising(round);
      expect(round.hill.slope(x) * round.hill.farSlope(x)).toBeLessThan(0);
    }
  });

  it('zoom: each step in straightens the ground, until it is as good as straight', () => {
    /** How far the ground leaves its tangent at the edges of a view, as a share of the width of the view. */
    const bend = (round: Round, x: number, zoom: number) => {
      const half = WIDTH / zoom / 2;
      return Math.max(...[-half, half].map((d) => Math.abs(round.hill.height(x + d) - round.hill.height(x) - d * round.hill.slope(x)))) / (2 * half);
    };
    for (const seed of SEEDS) {
      const round = hillFor('zoom', seed);
      for (const { x } of round.spots) {
        expect(bend(round, x, 64)).toBeLessThan(bend(round, x, 16));
        expect(bend(round, x, 256)).toBeLessThan(bend(round, x, 64));
        expect(bend(round, x, 256)).toBeLessThan(0.05);
      }
    }
  });
});

describe('the readings', () => {
  it('fog: rise divided by nudge is always a flush fit, and the sum on the screen adds up', () => {
    for (const seed of SEEDS) {
      const { spots } = hillFor('fog', seed);
      spots.forEach((spot, n) => {
        const reading = spot.readings[0]!;
        expect(reading.nudge).toBe(FOG_NUDGES[n]);
        expect(reading.rise).toBeCloseTo(reading.there - reading.here, 9);
        expect(Math.abs(clampTilt(reading.rise / reading.nudge) - spot.slope)).toBeLessThanOrEqual(FLUSH + 1e-9);
        const [, a, b, c] = /^(−?[\d.]+) ÷ ([\d.]+) = (−?[\d.]+)$/.exec(working(reading, 3))!;
        expect(Math.abs(Number(a!.replace('−', '-')) / Number(b) - Number(c!.replace('−', '-')))).toBeLessThanOrEqual(0.0051);
      });
    }
  });

  it('nudge: a medium nudge fits, a large one meets other ground, and a tiny one is lost in the rounding', () => {
    for (const seed of SEEDS) {
      const round = hillFor('nudge', seed);
      for (const spot of round.spots) {
        const miss = Object.fromEntries(allReadings(round, spot).map((reading) => [reading.nudge, Math.abs(reading.slope - spot.slope)]));
        expect(grade(miss[0.3]!)).toBe('flush');
        expect(miss[10]!).toBeGreaterThan(0.3);
        expect(miss[3]!).toBeGreaterThan(0.15);
        expect(miss[0.01]!).toBeGreaterThan(0.3);
      }
    }
  });

  it('are limited, and the same nudge again is free', () => {
    const round = newRound('nudge', seeded(1));
    for (let n = 0; n < SPOTS; n++) {
      expect(readingsLeft(round)).toBe(READINGS[n]);
      for (const nudge of NUDGES.slice(0, READINGS[n])) {
        const first = takeReading(round, nudge);
        expect(takeReading(round, nudge)).toBe(first);
      }
      expect(readingsLeft(round)).toBe(0);
      expect(() => takeReading(round, 0.01)).toThrow(/No readings left/);
      lock(round, 0);
    }
    expect(readingsLeft(round)).toBe(0);
  });

  it('round the way an altimeter does', () => {
    const { hill } = newRound('nudge', seeded(3));
    const reading = readingAt(hill, 40, 0.3, 2);
    expect(reading.here).toBe(Math.round(hill.height(40) * 100) / 100);
    expect(reading.slope).toBeCloseTo((reading.there - reading.here) / 0.3, 1);
  });
});

describe('locking a plank', () => {
  it('gives points for a small error, and ends after three spots', () => {
    expect([0, 0.06, -0.06, 0.07, 0.15, 0.16, -0.3, 0.31].map(grade)).toEqual(['flush', 'flush', 'flush', 'close', 'close', 'rocky', 'rocky', 'off']);
    const round = newRound('look', seeded(5));
    for (const spot of round.spots) expect(lock(round, spot.slope).points).toBe(25);
    expect(points(round)).toBe(ROUND_POINTS);
    expect(() => lock(round, 0)).toThrow(/finished/);
  });

  it('keeps the plank between its limits', () => {
    expect([9, -9, 0.123, -0.001].map(clampTilt)).toEqual([STEEPEST, -STEEPEST, 0.12, 0]);
  });
});

/* ---------- The promise ---------- */

describe('the game cannot be won without its idea', () => {
  const ignoring: [string, Player][] = [
    ['any tilt at all', { look: anyhow, zoom: anyhow, fog: anyhow, nudge: anyhow }],
    ['a level plank', { look: () => 0, zoom: () => 0, fog: () => 0, nudge: () => 0 }],
    ['the higher, the steeper', { look: byHeight, zoom: byHeight, fog: byHeight, nudge: byHeight }],
    ['the whole hill, no division, the largest nudge', { look: atSummit, zoom: farView, fog: riseOnly, nudge: alwaysNudge(10) }],
    ['the whole hill, no division, the smallest nudge', { look: atSummit, zoom: farView, fog: riseOnly, nudge: alwaysNudge(0.01) }],
  ];
  it.each(ignoring)('%s: rarely more than one star, and never three', (_name, player) => {
    const [, , two, three] = starShares(player);
    expect(two! + three!).toBeLessThan(0.05);
    expect(three).toBe(0);
  });

  it('a ranger who uses it earns three stars', () => {
    expect(starShares(ranger)[3]).toBeGreaterThan(0.95);
  });

  it('no hill gives much without its own idea, and each gives a lot with it', () => {
    const without: [RoundId, Move][] = [['look', atSummit], ['zoom', farView], ['fog', riseOnly], ['nudge', alwaysNudge(10)], ['nudge', alwaysNudge(3)], ['nudge', alwaysNudge(0.01)]];
    for (const [id, move] of without) expect(average(id, move) / ROUND_POINTS, id).toBeLessThan(0.5);
    for (const id of ROUNDS) expect(average(id, ranger[id]) / ROUND_POINTS, id).toBeGreaterThan(0.75);
  });

  it('knowing half of it earns something in between', () => {
    // Good eyes and no idea of nudges, or the other way round.
    const eyesOnly: Player = { ...ranger, fog: riseOnly, nudge: alwaysNudge(10) };
    const sumsOnly: Player = { ...ranger, look: atSummit, zoom: farView };
    for (const player of [eyesOnly, sumsOnly]) expect(starShares(player)[3]).toBeLessThan(0.05);
  });

  it('gives three stars for a perfect score and none for nothing', () => {
    expect(stars(MAX_SCORE)).toBe(3);
    expect(stars(0)).toBe(0);
  });
});

/* ---------- Words ---------- */

describe('the words', () => {
  it('show numbers the way people write them', () => {
    expect([0, -0.001, 0.5, -0.5, 1].map((value) => show(value))).toEqual(['0.00', '0.00', '0.50', '−0.50', '1.00']);
    expect(meaning(-0.3)).toBe('falls 0.30 m for each metre east');
    expect(meaning(0)).toMatch(/level/);
  });

  it('are complete sentences for every kind of player', () => {
    const moves: Move[] = [anyhow, () => 0, farView, atSummit, zoomIn, (_round, spot) => -spot.slope, (_round, spot) => spot.slope];
    const clean = (text: string) => {
      expect(text).not.toMatch(/undefined|NaN|Infinity|-\d|−0\.00|  /);
      expect(text).toMatch(/[.?"]$/);
      expect(text).not.toMatch(/\b(just|simply|obviously|easy)\b|[a-z]'(t|s|re|ll)\b|!/i);
    };
    for (const seed of SEEDS.slice(0, 30)) {
      for (const id of ROUNDS) {
        const own: Move[] = id === 'fog' ? [riseOnly, divide] : id === 'nudge' ? [...NUDGES.map(alwaysNudge), mediumNudge] : [];
        for (const move of [...moves, ...own]) {
          const round = playRound(id, move, seed);
          round.locks.forEach((_, n) => clean(explainSpot(round, n)));
          explainRound(round).forEach(clean);
        }
      }
    }
    [...TAKEAWAYS, ...Object.values(TASKS)].forEach(clean);
  });

  it('name the mistake when the plank gives it away', () => {
    const said = (id: RoundId, move: Move, n: number, seed = 4) => explainSpot(playRound(id, move, seed), n);
    expect(said('fog', riseOnly, 1)).toMatch(/the rise itself/);
    expect(said('fog', (_round, spot) => -spot.slope, 0)).toMatch(/the sign is not/);
    expect(said('nudge', alwaysNudge(10), 0)).toMatch(/too large/);
    expect(said('nudge', alwaysNudge(0.01), 0)).toMatch(/too small.*0\.01 ÷ 0\.01 = 1\.00/);
    expect(said('nudge', () => 1.4, 0)).toMatch(/without a reading/);
    expect(said('zoom', ({ hill }, spot) => hill.farSlope(spot.x), 1)).toMatch(/from far away/);
    expect(said('look', () => 0.5, 1)).toMatch(/level/);
    expect(said('look', ({ hill }, spot) => towardsTop(hill, spot.x), 0)).toMatch(/points at the summit/);
  });
});
