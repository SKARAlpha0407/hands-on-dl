/**
 * Tangent Ranger: lay a plank along the ground at one point of a hill. Its tilt is the slope there. All
 * the maths is real: every hill is a formula with an exact slope, and the readings in the fog are heights
 * of that formula, rounded the way an altimeter rounds. No DOM in this file.
 *
 * x runs to the east and heights run up, both in metres. A slope is the rise for each metre east.
 */
import type { Rng } from '../../lib/nn/random';

export type RoundId = 'look' | 'zoom' | 'fog' | 'nudge';
export const ROUNDS: readonly RoundId[] = ['look', 'zoom', 'fog', 'nudge'];
export const SPOTS = 3;

/** Every hill is this wide. */
export const WIDTH = 100;
/** The steepest plank, up or down. */
export const STEEPEST = 1.5;
export const ZOOMS: readonly number[] = [1, 4, 16, 64, 256];
/** Distance to the second reading at each spot of the third hill. */
export const FOG_NUDGES: readonly number[] = [1, 0.5, 0.2];
/** What the player can choose from on the fourth hill, and how many readings each spot allows. */
export const NUDGES: readonly number[] = [10, 3, 1, 0.3, 0.1, 0.03, 0.01];
export const READINGS: readonly number[] = [3, 2, 1];
/** Decimals the altimeter shows. */
const DECIMALS = { fog: 3, nudge: 2 } as const;

export interface Hill {
  height(x: number): number;
  slope(x: number): number;
  /** The slope of the hill without its small bumps: what you see from far away. */
  farSlope(x: number): number;
  /** Where the highest point is. */
  top: number;
}

export interface Reading {
  nudge: number;
  /** The height at the ranger's feet and one nudge further east, as the altimeter shows them. */
  here: number;
  there: number;
  rise: number;
  /** rise ÷ nudge, to two decimals. */
  slope: number;
}

export interface Spot {
  x: number;
  /** The true slope, to two decimals. This is the number the player is measured against. */
  slope: number;
  /** How the plank lies when the ranger arrives. Never close to the answer. */
  tilt: number;
  readings: Reading[];
}

export type Grade = 'flush' | 'close' | 'rocky' | 'off';
export interface Lock {
  tilt: number;
  /** Plank minus ground: above 0 the plank climbs more than the ground does. */
  error: number;
  grade: Grade;
  points: number;
  /** How far the player had zoomed in. */
  zoom: number;
}

export interface Round { id: RoundId; hill: Hill; spots: Spot[]; locks: Lock[] }

const between = (rng: Rng, low: number, high: number) => low + (high - low) * rng();
const rounded = (value: number, decimals: number) => Math.round(value * 10 ** decimals) / 10 ** decimals + 0;
const hundredths = (value: number) => rounded(value, 2);
export const clampTilt = (tilt: number): number => hundredths(Math.min(STEEPEST, Math.max(-STEEPEST, tilt)));

/* ---------- Hills ---------- */

interface Bump { at: number; high: number; wide: number }
/** Small waves on top of the hill: `steep` is the most they add to the slope. */
interface Waves { length: number; steep: number }

function makeHill(rng: Rng, waves?: Waves): Hill {
  const flip = rng() < 0.5;
  const bumps: Bump[] = [
    { at: between(rng, 33, 40), high: between(rng, 25, 31), wide: between(rng, 13, 16) },
    { at: between(rng, 70, 80), high: between(rng, 11, 18), wide: between(rng, 9, 12) },
  ].map((bump) => (flip ? { ...bump, at: WIDTH - bump.at } : bump));
  const bell = (x: number, { at, high, wide }: Bump) => high * Math.exp(-((x - at) ** 2) / (2 * wide ** 2));
  const turn = waves ? (2 * Math.PI) / waves.length : 0;
  const size = waves ? waves.steep / turn : 0;
  const shift = between(rng, 0, 2 * Math.PI);
  const farSlope = (x: number) => bumps.reduce((sum, bump) => sum - (bell(x, bump) * (x - bump.at)) / bump.wide ** 2, 0);
  const height = (x: number) => 8 + bumps.reduce((sum, bump) => sum + bell(x, bump), 0) + size * Math.sin(turn * x + shift);
  const slope = (x: number) => farSlope(x) + size * turn * Math.cos(turn * x + shift);
  let top = 0;
  for (const stride of [0.5, 0.02]) {
    const [from, to] = stride === 0.5 ? [0, WIDTH] : [top - 0.5, top + 0.5];
    for (let x = from; x <= to; x += stride) if (height(x) > height(top)) top = x;
  }
  return { height, slope, farSlope, top };
}

/** What two readings say: heights as the altimeter shows them, and the rise for each metre. */
export function readingAt(hill: Hill, x: number, nudge: number, decimals: number): Reading {
  const here = rounded(hill.height(x), decimals);
  const there = rounded(hill.height(x + nudge), decimals);
  const rise = rounded(there - here, decimals);
  return { nudge, here, there, rise, slope: hundredths(rise / nudge) };
}

/** The slope of a straight line from x to the highest point of the hill. */
export const towardsTop = (hill: Hill, x: number): number =>
  Math.abs(hill.top - x) < 0.1 ? 0 : (hill.height(hill.top) - hill.height(x)) / (hill.top - x);

const WAVES: Partial<Record<RoundId, (rng: Rng) => Waves>> = {
  zoom: (rng) => ({ length: between(rng, 3.5, 4.5), steep: between(rng, 0.42, 0.52) }),
  nudge: (rng) => ({ length: between(rng, 13, 17), steep: between(rng, 0.32, 0.4) }),
};

/** Whether x can be spot number n. This is where each hill gets its lesson, so read it with the tests. */
function suits(id: RoundId, hill: Hill, x: number, n: number): boolean {
  const slope = hill.slope(x);
  const steep = Math.abs(slope);
  if (id === 'look') return steep >= 0.4 && steep <= 1.15 && Math.abs(slope - towardsTop(hill, x)) >= 0.16;
  if (id === 'zoom') {
    // From far away the ground must look clearly different from what it is.
    return steep >= 0.15 && steep <= 1.3 && Math.abs(slope - hill.farSlope(x)) >= 0.32;
  }
  if (id === 'fog') return steep >= 0.4 && steep <= 1.2 && Math.abs(readingAt(hill, x, FOG_NUDGES[n]!, DECIMALS.fog).slope - slope) <= 0.05;
  // A medium nudge works. A large one meets other ground, and a tiny one is lost in the rounding.
  const miss = (nudge: number) => Math.abs(readingAt(hill, x, nudge, DECIMALS.nudge).slope - slope);
  return steep >= 0.33 && steep <= 0.67 && miss(0.3) <= 0.045 && miss(1) <= 0.1 && miss(3) >= 0.16 && miss(10) >= 0.31;
}

function findSpots(id: RoundId, hill: Hill, rng: Rng): number[] | null {
  const edge = 18;
  const places = Array.from({ length: (WIDTH - 2 * edge) * 10 + 1 }, (_, i) => edge + i / 10);
  const options = Array.from({ length: SPOTS }, (_, n) => (id === 'look' && n === 1 ? [hill.top] : places.filter((x) => suits(id, hill, x, n))));
  if (options.some((each) => each.length === 0)) return null;
  for (let attempt = 0; attempt < 60; attempt++) {
    const xs = options.map((each) => each[Math.floor(rng() * each.length)]!);
    const slopes = xs.map(hill.slope);
    const apart = xs.every((x, n) => n === 0 || x - xs[n - 1]! >= 13);
    const bothWays = slopes.some((s) => s > 0.1) && slopes.some((s) => s < -0.1);
    // On the bumpy hill, at least one spot goes the other way than the hill around it.
    const surprise = id !== 'zoom' || xs.some((x) => hill.slope(x) * hill.farSlope(x) < 0 && Math.abs(hill.farSlope(x)) > 0.12);
    if (apart && bothWays && surprise) return xs;
  }
  return null;
}

export function newRound(id: RoundId, rng: Rng): Round {
  // Not every hill has three spots that teach something. Those that do not are drawn again.
  for (;;) {
    const hill = makeHill(rng, WAVES[id]?.(rng));
    const xs = findSpots(id, hill, rng);
    if (!xs) continue;
    const spots = xs.map((x, n): Spot => {
      const slope = hundredths(hill.slope(x));
      const tilts = [-0.8, -0.4, 0.4, 0.8].filter((tilt) => Math.abs(tilt - slope) > 0.35);
      return {
        x, slope, tilt: tilts[Math.floor(rng() * tilts.length)]!,
        readings: id === 'fog' ? [readingAt(hill, x, FOG_NUDGES[n]!, DECIMALS.fog)] : [],
      };
    });
    return { id, hill, spots, locks: [] };
  }
}

/* ---------- Playing ---------- */

export const FLUSH = 0.06;
export const POINTS: Record<Grade, number> = { flush: 25, close: 15, rocky: 5, off: 0 };
export const ROUND_POINTS = POINTS.flush * SPOTS;
export const MAX_SCORE = ROUND_POINTS * ROUNDS.length;

export function grade(error: number): Grade {
  const size = hundredths(Math.abs(error));
  return size <= FLUSH ? 'flush' : size <= 0.15 ? 'close' : size <= 0.3 ? 'rocky' : 'off';
}

export const done = (round: Round): boolean => round.locks.length === SPOTS;
/** The spot where the ranger stands: the next one without a locked plank, or the last. */
export const spotNumber = (round: Round): number => Math.min(round.locks.length, SPOTS - 1);
export const readingsLeft = (round: Round): number =>
  round.id === 'nudge' && !done(round) ? READINGS[spotNumber(round)]! - round.spots[spotNumber(round)]!.readings.length : 0;

/** Takes a reading on the fourth hill. The same nudge again costs nothing and says the same. */
export function takeReading(round: Round, nudge: number): Reading {
  const spot = round.spots[spotNumber(round)]!;
  const known = spot.readings.find((reading) => reading.nudge === nudge);
  if (known) return known;
  if (readingsLeft(round) <= 0) throw new Error('No readings left at this spot.');
  const reading = readingAt(round.hill, spot.x, nudge, DECIMALS.nudge);
  spot.readings.push(reading);
  return reading;
}

export function lock(round: Round, tilt: number, zoom = 1): Lock {
  if (done(round)) throw new Error('This hill is finished.');
  const laid = clampTilt(tilt);
  const error = hundredths(laid - round.spots[spotNumber(round)]!.slope);
  const result = grade(error);
  const made: Lock = { tilt: laid, error, grade: result, points: POINTS[result], zoom };
  round.locks.push(made);
  return made;
}

export const points = (round: Round): number => round.locks.reduce((sum, each) => sum + each.points, 0);
export const stars = (score: number): number => (score >= 240 ? 3 : score >= 170 ? 2 : score >= 85 ? 1 : 0);

/* ---------- Words ---------- */

/** A number with a real minus sign, and no minus in front of zero. */
export function show(value: number, decimals = 2): string {
  const text = Math.abs(value).toFixed(decimals);
  return value < 0 && Number(text) !== 0 ? `−${text}` : text;
}
/** A distance as short as it can be: 10, 0.3, 0.01. */
const metres = (value: number) => `${value} m`;

export const TITLES: Record<RoundId, string> = { look: 'Lay the plank', zoom: 'Look closer', fog: 'Fog', nudge: 'Choose your nudge' };
export const TASKS: Record<RoundId, string> = {
  look: 'Tilt the plank until it lies along the ground under the boots. Only that one place counts, not the hill around it.',
  zoom: 'This hill has small bumps that you can hardly see from far away. Zoom in until the ground looks straight, then lay the plank along it.',
  fog: 'You cannot see the hill. You have two heights: here, and one nudge further east. The tilt is the rise for one whole metre, so divide the rise by the nudge.',
  nudge: 'Now you choose the nudge, and the altimeter rounds to 0.01 m. Each reading lays the plank for you. The question is which reading to trust.',
};
export const GRADES: Record<Grade, string> = { flush: 'Flush fit', close: 'Nearly flush', rocky: 'It rocks', off: 'It slides off' };

/** What a tilt means, for one metre to the east. */
export function meaning(tilt: number): string {
  if (Number(tilt.toFixed(2)) === 0) return 'level: no rise at all';
  return `${tilt > 0 ? 'climbs' : 'falls'} ${show(Math.abs(tilt))} m for each metre east`;
}

export const working = ({ rise, nudge, slope }: Reading, decimals: number): string => `${show(rise, decimals)} ÷ ${nudge} = ${show(slope)}`;

const near = (a: number, b: number) => Math.abs(a - b) <= 0.08;

/** Why the plank did not fit, if the tilt gives it away. */
function diagnose(round: Round, n: number): string {
  const { hill, id } = round;
  const spot = round.spots[n]!;
  const { tilt, zoom } = round.locks[n]!;
  if (id === 'fog') {
    const reading = spot.readings[0]!;
    const sum = `The rise is ${show(reading.rise, 3)} m over ${metres(reading.nudge)}, so the slope is ${working(reading, 3)}.`;
    if (reading.nudge !== 1 && near(tilt, reading.rise)) return `You laid the plank at the rise itself. Slope is the rise for one whole metre. ${sum}`;
    if (near(tilt, -reading.slope)) return `The size is right, but the sign is not. The second height is ${reading.rise > 0 ? 'larger, so the ground climbs' : 'smaller, so the ground falls'}. ${sum}`;
    return sum;
  }
  if (id === 'nudge') {
    const used = spot.readings.find((reading) => Math.abs(reading.slope - tilt) <= 0.02);
    if (spot.readings.length === 0) return 'You locked the plank without a reading, so this was a guess.';
    if (!used) return `That is not what any of your readings said: ${spot.readings.map((reading) => `${show(reading.slope)} with a nudge of ${metres(reading.nudge)}`).join(', ')}.`;
    if (used.nudge >= 1) return `Your nudge of ${metres(used.nudge)} was too large. The ground bends on the way, so the reading mixes in slopes from further along.`;
    return `Your nudge of ${metres(used.nudge)} was too small. The altimeter shows steps of 0.01 m, and 0.01 ÷ ${used.nudge} = ${show(0.01 / used.nudge)}, so the answer moves in jumps of that size.`;
  }
  if (id === 'zoom' && Math.abs(tilt - hill.farSlope(spot.x)) <= 0.12) {
    return `Your plank follows the hill as it looks from far away. Under the boots the ground ${spot.slope > 0 ? 'climbs' : 'falls'} ${show(Math.abs(spot.slope))} m for each metre.`;
  }
  if (Math.abs(tilt) > 0.05 && tilt * spot.slope < 0) {
    return spot.slope > 0 ? 'The ground climbs to the east here, so its slope is above 0.' : 'The ground falls to the east here, so its slope is below 0.';
  }
  if (id === 'zoom' && zoom < 64) return `You looked at ×${zoom}, where the ground still bends under the plank. Zoom in until it looks straight.`;
  if (id === 'look' && spot.slope !== 0 && near(tilt, towardsTop(hill, spot.x))) return 'Your plank points at the summit. The slope does not know where the summit is: only the ground under the boots counts.';
  if (id === 'look' && Math.abs(spot.slope) < 0.03) return 'At the very top the ground is level. The highest place on the hill has a slope of 0.';
  return '';
}

/** What happened at a spot after locking the plank there. */
export function explainSpot(round: Round, n: number): string {
  const spot = round.spots[n]!;
  const { tilt, error, grade: result } = round.locks[n]!;
  if (error === 0) return `Your plank and the ground both have a slope of ${show(spot.slope)}. ${praise(round, n)}`;
  const facts = `Your plank has a slope of ${show(tilt)} and the ground ${show(spot.slope)}.`;
  if (result === 'flush') return `${facts} ${praise(round, n)}`;
  const gap = `One metre of straight ground further east, your plank would be ${show(Math.abs(error))} m too ${error > 0 ? 'high' : 'low'}.`;
  return [facts, diagnose(round, n) || gap].join(' ');
}

function praise(round: Round, n: number): string {
  const spot = round.spots[n]!;
  if (round.id === 'look') {
    return Math.abs(spot.slope) < 0.03 ? 'At the highest place on the hill the ground is level, so a small step hardly changes your height.' : `A small step east ${spot.slope > 0 ? 'lifts' : 'lowers'} you by ${show(Math.abs(spot.slope))} times its length.`;
  }
  if (round.id === 'zoom') return `From far away, the hill around this spot seems to have a slope of ${show(hundredths(round.hill.farSlope(spot.x)))}.`;
  if (round.id === 'fog') return `The two heights were enough: ${working(spot.readings[0]!, 3)}.`;
  const used = spot.readings.find((reading) => Math.abs(reading.slope - round.locks[n]!.tilt) <= 0.02);
  return used ? `Your nudge of ${metres(used.nudge)} was small enough to stay on ground that does not bend much, and large enough for the altimeter to see.` : 'You laid it between your readings, and that was a good call.';
}

/** The spot of the bumpy hill where the far view is most wrong. */
export function mostSurprising({ hill, spots }: Round): Spot {
  const miss = ({ x }: Spot) => Math.abs(hill.slope(x) - hill.farSlope(x)) + (hill.slope(x) * hill.farSlope(x) < 0 ? 1 : 0);
  return spots.reduce((a, b) => (miss(b) > miss(a) ? b : a));
}

/** Every nudge tried at one spot of the fourth hill, for the table at its end. */
export const allReadings = ({ hill }: Round, { x }: Spot): Reading[] => NUDGES.map((nudge) => readingAt(hill, x, nudge, DECIMALS.nudge));

/** What the whole hill shows about slopes. */
export function explainRound(round: Round): string[] {
  const { hill, spots, id } = round;
  const slopes = spots.map((spot) => show(spot.slope));
  if (id === 'look') {
    return [
      `One hill, three slopes: ${slopes[0]}, ${slopes[1]} and ${slopes[2]}. A straight road has one slope, but a curve has its own slope at every point. That is why the question is always "the slope where?"`,
      'Slope is not height. At the summit you stand highest, and the slope is 0. It says how the height changes with the next small step, not how high you are.',
    ];
  }
  if (id === 'zoom') {
    const spot = mostSurprising(round);
    const far = hundredths(hill.farSlope(spot.x));
    return [
      `At spot ${spots.indexOf(spot) + 1} the hill seems to ${far > 0 ? 'climb' : 'fall'} with a slope of ${show(far)} from far away. Under the boots the slope is ${show(spot.slope)}. The pictures show that spot at three zoom levels, with the same line in each.`,
      'A smooth curve looks straight when you zoom in far enough. The straight line that you end up with is called the tangent, and its tilt is the slope of the curve at that point.',
    ];
  }
  if (id === 'fog') {
    const reading = spots[2]!.readings[0]!;
    return [
      `Three planks laid without seeing the hill. At the last spot, a nudge of ${metres(reading.nudge)} gave a rise of ${show(reading.rise, 3)} m, and ${working(reading, 3)}. Slope is output change divided by input change.`,
      'This works because a nudge is a way to zoom in: on such a short stretch the curve is close to straight. A program can estimate the slope of any smooth function like this, by running it twice.',
    ];
  }
  const spot = spots[2]!;
  return [
    `The table shows every nudge at the last spot, where the true slope is ${show(spot.slope)}. A large nudge reaches ground that has bent away. A tiny one makes a rise that the altimeter rounds off.`,
    'Computers round too. The usual number type in deep learning, float32, keeps about seven digits, so there as well the best nudge is small, but not as small as possible.',
  ];
}

export const TAKEAWAYS: readonly string[] = [
  'A slope belongs to one point. It says how much the output changes for each unit that the input moves, right there.',
  'Zoom in on a smooth curve and it becomes a straight line. That line, the tangent, has the slope you are looking for.',
  'You do not need to see the curve. Nudge the input, divide the change by the nudge, and choose a nudge that is neither large nor tiny.',
];
