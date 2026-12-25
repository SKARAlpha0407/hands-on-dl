/**
 * Square Off: move a line through the walks in a log book until its squared misses, added up, are small
 * enough. All the maths is real: a square's side is the miss in minutes, and the best line is the exact
 * least-squares solution. No DOM in this file.
 *
 * The board is 4 km wide and 70 minutes high. One minute is as long across the board as it is up the
 * board, so a square that is drawn on it is a true square.
 */
import { gaussian, shuffle, type Rng } from '../../lib/nn/random';

export const KM = 4;
export const HIGH = 70;
/** Width of the board, measured in the same units as its height. */
export const WIDE = 80;
export const PER_KM = WIDE / KM;

export interface Walk { km: number; minutes: number }

/** A line, held by its two ends: the minutes it says at 0 km and at 4 km. */
export interface Line { left: number; right: number }

export type Grip = 'left' | 'middle' | 'right';
export const GRIPS: readonly Grip[] = ['left', 'middle', 'right'];

export type RoundId = 'tidy' | 'lost' | 'late';
export const ROUNDS: readonly RoundId[] = ['tidy', 'lost', 'late'];

/* ---------- Lines and misses ---------- */

export const weightOf = (line: Line): number => (line.right - line.left) / KM;
export const biasOf = (line: Line): number => line.left;
export const fromWeights = (w: number, b: number): Line => ({ left: b, right: b + w * KM });
export const predict = (line: Line, km: number): number => weightOf(line) * km + biasOf(line);

/** The residual: target minus prediction. Above zero, the walk lies above the line. */
export const residual = (line: Line, walk: Walk): number => walk.minutes - predict(line, walk.km);
export const areaOf = (line: Line, walk: Walk): number => residual(line, walk) ** 2;
const add = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);
export const totalArea = (line: Line, walks: readonly Walk[]): number => add(walks.map((walk) => areaOf(line, walk)));
/** The sides of the squares added up, which is what absolute error counts. */
export const totalLength = (line: Line, walks: readonly Walk[]): number => add(walks.map((walk) => Math.abs(residual(line, walk))));

/** The line with the smallest total area, from the formula for least squares. */
export function leastSquares(walks: readonly Walk[]): Line {
  const meanKm = add(walks.map((walk) => walk.km)) / walks.length;
  const meanMinutes = add(walks.map((walk) => walk.minutes)) / walks.length;
  const w = add(walks.map((walk) => (walk.km - meanKm) * (walk.minutes - meanMinutes))) / add(walks.map((walk) => (walk.km - meanKm) ** 2));
  return fromWeights(w, meanMinutes - w * meanKm);
}

/** The line with the smallest total length. One of the best lines always runs through two of the walks. */
export function leastAbsolute(walks: readonly Walk[]): Line {
  let best = leastSquares(walks);
  let length = Infinity;
  for (const [i, a] of walks.entries()) {
    for (const b of walks.slice(i + 1)) {
      if (a.km === b.km) continue;
      const w = (b.minutes - a.minutes) / (b.km - a.km);
      const line = fromWeights(w, a.minutes - w * a.km);
      const here = totalLength(line, walks);
      if (here < length) [best, length] = [line, here];
    }
  }
  return best;
}

/** The number of the walk with the largest square, counted from 0. */
export const largest = (line: Line, walks: readonly Walk[]): number =>
  walks.reduce((best, walk, i) => (areaOf(line, walk) > areaOf(line, walks[best]!) ? i : best), 0);

/** Where a square is drawn, in board units from the left and from the bottom. It never leaves the board. */
export function squareOn(line: Line, walk: Walk): { x: number; y: number; side: number } {
  const miss = residual(line, walk);
  const side = Math.abs(miss);
  const x = walk.km * PER_KM;
  // On this side a rising line does not cut through the square.
  const wanted = miss > 0 ? x - side : x;
  return { x: Math.max(0, Math.min(WIDE - side, wanted)), y: Math.min(walk.minutes, walk.minutes - miss), side };
}

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

export const heightOf = (line: Line, grip: Grip): number =>
  grip === 'left' ? line.left : grip === 'right' ? line.right : (line.left + line.right) / 2;

/** Puts one grip at a height. An end turns the line around its other end. The middle lifts all of it. */
export function moveGrip(line: Line, grip: Grip, height: number): Line {
  if (grip === 'left') return { ...line, left: clamp(height, 0, HIGH) };
  if (grip === 'right') return { ...line, right: clamp(height, 0, HIGH) };
  const lift = clamp(height - heightOf(line, 'middle'), -Math.min(line.left, line.right), HIGH - Math.max(line.left, line.right));
  return { left: line.left + lift, right: line.right + lift };
}

/* ---------- The rounds ---------- */

export interface Move {
  grip: Grip;
  from: Line;
  to: Line;
  before: number;
  after: number;
  /** True when the late entry came in after this move. */
  arrival: boolean;
}

export interface Round {
  id: RoundId;
  walks: Walk[];
  /** The entry far away from the others, once it is in the book. */
  odd: number | null;
  /** The entry that has not come in yet. */
  waiting: Walk | null;
  line: Line;
  start: Line;
  /** The total area to get under, for the walks in the book now. */
  target: number;
  moves: Move[];
  done: boolean;
}

/** Drags in each round, and how many of them still give full points. */
export const BUDGET: Record<RoundId, number> = { tidy: 7, lost: 7, late: 9 };
export const PAR: Record<RoundId, number> = { tidy: 3, lost: 3, late: 5 };
/** The late entry comes in when the first target is met, or after this many drags. */
export const LATEST = 3;
/** The target leaves room for a line that is about this many minutes away from the best one. */
const ROOM = 2;

const between = (rng: Rng, low: number, high: number) => low + (high - low) * rng();
const tenth = (value: number) => Math.round(value * 10) / 10;

export const bestTotal = (walks: readonly Walk[]): number => totalArea(leastSquares(walks), walks);
export const targetFor = (walks: readonly Walk[]): number => Math.ceil((bestTotal(walks) + walks.length * ROOM ** 2) / 10) * 10;

/** Walks spread evenly over a stretch, with misses that a line cannot remove. */
function crowd(count: number, from: number, to: number, truth: Line, rng: Rng): Walk[] {
  for (;;) {
    const gap = (to - from) / (count - 1);
    const walks = Array.from({ length: count }, (_, i) => {
      const wanted = tenth(from + gap * (i + between(rng, -0.25, 0.25)));
      // The middle grip sits at 2 km and would hide a walk there.
      const km = clamp(Math.abs(wanted - KM / 2) < 0.2 ? (wanted < KM / 2 ? 1.8 : 2.2) : wanted, 0.2, 3.8);
      return { km, minutes: Math.round(predict(truth, km) + 5 * gaussian(rng)) };
    });
    const best = bestTotal(walks);
    const onBoard = walks.every((walk) => walk.minutes >= 4 && walk.minutes <= HIGH - 4);
    if (onBoard && best >= 90 && best <= 190 && new Set(walks.map((walk) => walk.km)).size === count) return walks;
  }
}

/** A first line that is clearly wrong, but not hopeless. */
function wrongLine(truth: Line, rng: Rng): Line {
  const off = () => between(rng, 13, 22) * (rng() < 0.5 ? -1 : 1);
  return { left: Math.round(clamp(truth.left + off(), 3, HIGH - 3)), right: Math.round(clamp(truth.right + off(), 3, HIGH - 3)) };
}

/** Where the last round compares forecasts: on the side of the far entry, where the line has moved. */
const forecastAt = (far: Walk): number => (far.km < KM / 2 ? 1 : 3);

/**
 * Whether the far walk matters as much as the game says: lines that keep to the others miss the target by
 * a clear margin, and absolute error moves the forecast by less than half as much as squared error does.
 */
function pulls(others: readonly Walk[], far: Walk): boolean {
  const walks = [...others, far];
  const target = targetFor(walks);
  const alone = leastSquares(others);
  const kept = leastAbsolute(walks);
  const km = forecastAt(far);
  const moved = (line: Line) => Math.abs(predict(line, km) - predict(alone, km));
  return [alone, kept].every((line) => totalArea(line, walks) > 1.2 * target) && moved(kept) < moved(leastSquares(walks)) / 2;
}

export function newRound(id: RoundId, rng: Rng): Round {
  for (;;) {
    const truth: Line = { left: between(rng, 14, 28), right: between(rng, 42, 56) };
    let walks: Walk[];
    let far: Walk | null = null;
    if (id === 'tidy') walks = crowd(8, 0.4, 3.7, truth, rng);
    else if (id === 'lost') {
      walks = crowd(7, 0.3, 3.7, truth, rng);
      const km = tenth(rng() < 0.5 ? between(rng, 0.7, 1.4) : between(rng, 2.6, 3.3));
      // Up on the left and down on the right, where the board has the room.
      far = { km, minutes: Math.round(predict(truth, km) + between(rng, 31, 36) * (km < 2 ? 1 : -1)) };
    } else {
      const atEnd = rng() < 0.5;
      walks = atEnd ? crowd(7, 0.3, 3, truth, rng) : crowd(7, 1, 3.7, truth, rng);
      const km = tenth(atEnd ? between(rng, 3.5, 3.7) : between(rng, 0.3, 0.5));
      far = { km, minutes: Math.round(predict(truth, km) + between(rng, 31, 36) * (atEnd ? -1 : 1)) };
    }
    if (far && (far.minutes < 4 || far.minutes > HIGH - 4 || walks.some((walk) => walk.km === far.km) || !pulls(walks, far))) continue;

    let odd: number | null = null;
    if (id === 'lost') {
      walks = shuffle([...walks, far!], rng);
      odd = walks.indexOf(far!);
    }
    const start = wrongLine(leastSquares(walks), rng);
    const target = targetFor(walks);
    // Far enough from the goal that a single drag does not decide the round.
    if (totalArea(start, walks) < (id === 'lost' ? 1.8 : 6) * target) continue;
    if (GRIPS.some((grip) => totalArea(bestMove(start, grip, walks), walks) <= target)) continue;
    return { id, walks, odd, waiting: id === 'late' ? far : null, line: start, start, target, moves: [], done: false };
  }
}

/** The best that one drag of this grip can do. */
export function bestMove(line: Line, grip: Grip, walks: readonly Walk[]): Line {
  // Moving a grip by one minute moves the line by `share` minutes at each walk.
  const share = (walk: Walk) => (grip === 'middle' ? 1 : grip === 'right' ? walk.km / KM : 1 - walk.km / KM);
  const by = add(walks.map((walk) => share(walk) * residual(line, walk))) / add(walks.map((walk) => share(walk) ** 2));
  return moveGrip(line, grip, heightOf(line, grip) + by);
}

export const total = (round: Round): number => totalArea(round.line, round.walks);
export const won = (round: Round): boolean => round.waiting === null && total(round) <= round.target;
export const dragsLeft = (round: Round): number => BUDGET[round.id] - round.moves.length;

/** Ends one drag: measures the squares, lets the late entry in when it is time, and closes the round. */
export function drop(round: Round, grip: Grip, to: Line): Move {
  if (round.done) throw new Error('This round is over.');
  const from = round.line;
  const move: Move = { grip, from, to, before: total(round), after: totalArea(to, round.walks), arrival: false };
  round.line = to;
  round.moves.push(move);
  if (round.waiting && (move.after <= round.target || round.moves.length >= LATEST)) {
    move.arrival = true;
    round.odd = round.walks.length;
    round.walks = [...round.walks, round.waiting];
    round.waiting = null;
    round.target = targetFor(round.walks);
  }
  round.done = won(round) || dragsLeft(round) === 0;
  return move;
}

/* ---------- Points ---------- */

export const POINTS = 100;
/** Points lost for each drag beyond the ones that are free. */
export const DRAG_COST = 10;
/** The most a round can give without meeting the target. */
export const CONSOLATION = 20;
export const MAX_SCORE = POINTS * ROUNDS.length;

export function points(round: Round): number {
  if (won(round)) return POINTS - DRAG_COST * Math.max(0, round.moves.length - PAR[round.id]);
  const best = bestTotal(round.walks);
  const share = 1 - (total(round) - best) / (totalArea(round.start, round.walks) - best);
  return Math.round(CONSOLATION * clamp(share, 0, 1));
}

export const stars = (score: number): number => (score >= 260 ? 3 : score >= 190 ? 2 : score >= 100 ? 1 : 0);

/* ---------- Words ---------- */

/** A whole number, with a comma in thousands. */
export const whole = (value: number): string => String(Math.round(value)).replace(/\B(?=(\d{3})+$)/g, ',');
/** One decimal at most, without a zero at the end. */
export const show = (value: number): string => {
  const text = Math.abs(value).toFixed(1).replace(/\.0$/, '');
  return value < 0 && text !== '0' ? `−${text}` : text;
};
export const plural = (count: number, noun: string): string => `${count} ${noun}${count === 1 ? '' : 's'}`;
const minutes = (value: number) => `${show(value)} ${show(value) === '1' ? 'minute' : 'minutes'}`;
const NUMBERS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'];

/** "22.4 × 22.4 = 502", worked out from the number as it is shown. */
export const squareSum = (miss: number): string => {
  const side = show(Math.abs(miss));
  return `${side} × ${side} = ${whole(Number(side) ** 2)}`;
};
/** The line as a model: "minutes = 9.5 × km + 21". */
export const formula = (line: Line): string => {
  const b = biasOf(line);
  return `minutes = ${show(weightOf(line))} × km ${b < 0 ? '−' : '+'} ${show(Math.abs(b))}`;
};

export const TITLES: Record<RoundId, string> = { tidy: 'A tidy log book', lost: 'One walk far off', late: 'The late entry' };
export const TASKS: Record<RoundId, string> = {
  tidy: 'Each dot is a walk to a hut. The red line guesses its minutes from its kilometres. Every miss grows a square. Get all squares together under the target.',
  lost: 'Another hut. One walk is far away from the rest, so a line that stays with the crowd leaves it a huge square. Is that better than giving in to the one?',
  late: 'A third hut. Fit the line to the walks in the book. Then somebody will add an entry that they forgot.',
};

/** Points at what still costs the most, or at which way the line leans. */
export function pointer(round: Round): string {
  const { line, walks } = round;
  const n = largest(line, walks);
  const miss = residual(line, walks[n]!);
  const share = areaOf(line, walks[n]!) / total(round);
  if (share >= 0.4) {
    return `The largest square belongs to the walk of ${show(walks[n]!.km)} km, ${minutes(Math.abs(miss))} ${miss > 0 ? 'above' : 'below'} the line: ${squareSum(miss)}. That is ${Math.round(share * 100)}% of the total.`;
  }
  const misses = walks.map((walk) => residual(line, walk));
  const above = add(misses.filter((value) => value > 0));
  const below = -add(misses.filter((value) => value < 0));
  if (Math.abs(above - below) > 1.2 * walks.length) {
    return `Misses above the line add up to ${minutes(above)}, misses below it to ${show(below)}. At the best line the two are equal, so ${above > below ? 'lift' : 'lower'} it.`;
  }
  const best = leastSquares(walks);
  const turn = weightOf(best) - weightOf(line);
  if (Math.abs(turn) < 0.4) return 'You are very close. A small nudge will do.';
  // Of the two ends that turn it the right way, name the one that saves more. At least one always saves something.
  const saved = (grip: Grip, way: number) => {
    const to = bestMove(line, grip, walks);
    return (heightOf(to, grip) - heightOf(line, grip)) * way > 0 ? total(round) - totalArea(to, walks) : 0;
  };
  const steeper = turn > 0;
  const end = saved('right', steeper ? 1 : -1) >= saved('left', steeper ? -1 : 1) ? 'right' : 'left';
  return `Misses above and below are nearly balanced, but the best line has a ${steeper ? 'larger' : 'smaller'} weight. So turn yours: ${(end === 'right') === steeper ? 'raise' : 'lower'} its ${end} end.`;
}

/**
 * What the far square and all the others gained, as whole numbers that add up to the change of the total as
 * it is shown. Rounding each one alone would now and then leave the reader's own sum off by 1.
 */
function shares(move: Move, far: number): { big: number; rest: number } {
  const all = Math.round(move.after) - Math.round(move.before);
  const big = Math.round(far);
  const others = move.after - move.before - far;
  return (all - big) * others < 0 ? { big: all, rest: 0 } : { big, rest: all - big };
}

/** What the latest drag did to the squares. */
export function explainMove(round: Round, move: Move): string {
  const { walks, odd, target } = round;
  const change = `${whole(move.before)} became ${whole(move.after)}`;
  if (move.arrival) {
    const late = walks[odd!]!;
    const miss = residual(move.to, late);
    const opening = move.after > move.before ? `The total rose: ${change}.` : `Total area: ${change}.`;
    return `${opening} Then the late entry comes in: ${show(late.km)} km in ${minutes(late.minutes)}. It lies ${minutes(Math.abs(miss))} ${miss > 0 ? 'above' : 'below'} your line, so it adds a square of about ${squareSum(miss)}. The total is now ${whole(total(round))}, and the new target is ${whole(target)}.`;
  }
  if (won(round)) return `Total area: ${change}. That fits under the target of ${whole(target)}.`;
  const next = round.done ? '' : ` ${pointer(round)}`;
  if (odd !== null) {
    const far = areaOf(move.to, walks[odd]!) - areaOf(move.from, walks[odd]!);
    const rest = move.after - move.before - far;
    const others = `the other ${NUMBERS[walks.length - 1]}`;
    const shown = shares(move, far);
    if (move.after > move.before && far < 0) {
      return `Too much of a good thing. The big square lost ${whole(-shown.big)}, but ${others} gained ${whole(shown.rest)} together, so the total rose: ${change}.${next}`;
    }
    if (move.after <= move.before && far < 0 && rest > 0) {
      return `A good trade. The big square lost ${whole(-shown.big)}, and ${others} gained only ${whole(shown.rest)} together. Total area: ${change}.${next}`;
    }
    if (move.after > move.before && far > 0 && rest < 0) {
      return `A bad trade. ${others[0]!.toUpperCase()}${others.slice(1)} lost ${whole(-shown.rest)} together, but the big square gained ${whole(shown.big)}, so the total rose: ${change}.${next}`;
    }
  }
  if (move.after > move.before) return `The total rose: ${change}. The squares that grew cost more than the others saved.${next}`;
  return `Total area: ${change}.${next}`;
}

/** What the whole round shows about squared error. */
export function explainRound(round: Round): string[] {
  const { walks, line, odd, id } = round;
  const best = leastSquares(walks);
  const least = totalArea(best, walks);
  const mine = total(round);
  const outcome = `Your total is ${whole(mine)}, ${won(round) ? 'under' : 'and not under'} the target of ${whole(round.target)}. Divided by ${walks.length} walks, that is a mean squared error of ${show(mine / walks.length)}. ${whole(mine) === whole(least)
    ? 'Rounded to whole numbers, no line does better. Least squares finds the best one with a formula, and you did it by hand.'
    : `The best line, which is dashed, gets ${whole(least)}. Least squares finds it with a formula.`}`;
  if (id === 'tidy') {
    const above = add(walks.map((walk) => Math.max(0, residual(best, walk))));
    return [outcome, `No line touches every walk, so some squares always stay. The best line is the one where nothing is left to gain: its misses above add up to ${minutes(above)}, and so do its misses below. Lift it or lower it, and the squares on one side grow by more than the squares on the other side shrink.`];
  }
  const others = walks.filter((_, i) => i !== odd);
  const alone = leastSquares(others);
  const far = walks[odd!]!;
  if (id === 'lost') {
    // The far square is what is left of the total as it is shown, so that the numbers add up.
    const [crowdAlone, crowdBest] = [Math.round(totalArea(alone, others)), Math.round(totalArea(best, others))];
    const everything = Math.round(totalArea(alone, walks));
    return [outcome, `The line that fits the other ${NUMBERS[others.length]} best scores ${whole(everything)} here, because the one far walk alone costs ${whole(everything - crowdAlone)}. The best line lets the ${NUMBERS[others.length]} grow from ${whole(crowdAlone)} to ${whole(crowdBest)} together, and cuts the far one to ${whole(Math.round(least) - crowdBest)}. Squaring makes one large miss count more than many small ones, so the large one pulls the line.`];
  }
  const km = forecastAt(far);
  const at = (one: Line) => show(predict(one, km));
  const kept = leastAbsolute(walks);
  return [
    outcome,
    `Before the late entry, the best line said ${at(alone)} minutes for a walk of ${km} km. Now it says ${at(best)}. One entry changed the forecast for everybody. It sits at the end of the line, where it has a long lever, so it turns the line and does not only lift it.`,
    `If you add up the sides of the squares and not their areas, the best line says ${at(kept)} minutes. That is absolute error, which outliers pull less. Neither is right by nature: first find out whether the entry is a slip of the pen or a real walk.`,
  ];
}
