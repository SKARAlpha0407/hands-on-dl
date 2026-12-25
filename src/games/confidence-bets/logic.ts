/**
 * Confidence Bets: divide 100 chips over three places, and pay cross-entropy. All the maths is real. The
 * loss of one guest is -ln(share of the chips at the place the guest walks to), and the loss of a card is
 * the average over all guests, worked out from the true shares and not from a sample. So luck plays no
 * part: the bet that equals the true shares always has the lowest loss. No DOM in this file.
 *
 * A bet is also a point in a triangle whose corners are the places. The nearer to a corner, the more chips
 * are there, and on the edge opposite a corner there are none. The loss is a landscape on that triangle.
 */
import { shuffle, type Rng } from '../../lib/nn/random';

export type Triple = readonly [lake: number, summit: number, forest: number];
export interface Point { x: number; y: number }

export const PLACES = ['lake', 'summit', 'forest'] as const;
export const CHIPS = 100;
/** The loss of an even split over three places, whatever happens: ln(3). */
export const NO_IDEA = Math.log(3);
export const EVEN: Triple = [1 / 3, 1 / 3, 1 / 3];
/** What the player starts from. */
export const START: Triple = [33, 34, 33];

const triple = (make: (i: number) => number): Triple => [make(0), make(1), make(2)];
const sum = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);
export const topOf = (values: Triple): number => values.indexOf(Math.max(...values));

/* ---------- The loss ---------- */

/** The loss of one guest: minus the natural logarithm of the share at the place that turned out to be true. */
export const lossOf = (share: number): number => (share > 0 ? -Math.log(share) + 0 : Infinity);

/** Cross-entropy: the average loss when guests split as `truth` and the chips lie as `bet`. Both add up to 1. */
export function averageLoss(truth: Triple, bet: Triple): number {
  let total = 0;
  for (let i = 0; i < 3; i++) if (truth[i]! > 0) total += truth[i]! * lossOf(bet[i]!);
  return total;
}

/** The lowest average loss that any bet can reach. */
export const lowestLoss = (truth: Triple): number => averageLoss(truth, truth);

export const toShares = (chips: Triple): Triple => triple((i) => chips[i]! / CHIPS);

/** Whole numbers that add up to `total`, as close to the shares as possible (largest remainders first). */
export function apportion(shares: Triple, total = CHIPS): Triple {
  const exact = shares.map((share) => share * total);
  const whole = exact.map((value) => Math.floor(value + 1e-9));
  const byRest = [0, 1, 2].sort((a, b) => (exact[b]! - whole[b]!) - (exact[a]! - whole[a]!));
  for (let left = total - sum(whole), n = 0; n < left; n++) whole[byRest[n]!]!++;
  return triple((i) => whole[i]!);
}

/* ---------- From evidence to shares ---------- */

export function softmax(scores: Triple): Triple {
  const top = Math.max(...scores);
  const powers = scores.map((score) => Math.exp(score - top));
  const total = sum(powers);
  return triple((i) => powers[i]! / total);
}

/**
 * The chance of each place for the next guest after a short record, when every mix of habits is equally
 * common: add one guest to each place, then divide (Laplace's rule of succession).
 */
export const afterRecord = (counts: Triple): Triple => triple((i) => (counts[i]! + 1) / (sum(counts) + 3));

/* ---------- The cards ---------- */

export type RoundId = 'record' | 'thin' | 'scores';
export const ROUNDS: readonly RoundId[] = ['record', 'thin', 'scores'];
export const CARDS = 3;

export interface Card {
  round: RoundId;
  title: string;
  /** How many earlier guests went to each place. Rounds one and two. */
  counts?: Triple;
  /** The raw scores of the model. Round three. */
  scores?: Triple;
  /** How the guests really split: the honest bet. */
  truth: Triple;
}

/**
 * Round one, out of 20 guests each: a strong clue, a clue that leaves two places open, and a weak one. The
 * strength differs a lot from card to card, in all rounds, so that no single way to bet suits every card.
 */
const RECORDS: readonly (readonly (readonly [title: string, counts: Triple])[])[] = [
  [['Guests with a fishing rod', [17, 1, 2]], ['Guests with a climbing rope', [1, 18, 1]], ['Guests with a mushroom basket', [2, 1, 17]]],
  [['Guests with a camera', [9, 9, 2]], ['Guests with a dog', [10, 1, 9]], ['Guests with a sketchbook', [2, 9, 9]]],
  [['Guests in sandals', [10, 3, 7]], ['Guests with walking poles', [4, 10, 6]], ['Guests with a bird book', [6, 3, 11]]],
];
/** Round two: all alike, a place that nobody has walked to yet, and all alike again in a longer record, which allows more certainty. */
const THIN: readonly (readonly Triple[])[] = [
  [[2, 0, 0], [3, 0, 0]],
  [[3, 3, 0], [4, 4, 0], [4, 3, 0]],
  [[12, 0, 0], [14, 0, 0], [17, 0, 0]],
];
/** Round three, as the lag behind the best score. The highest score is added when a card is made. */
const LAGS: readonly { lags: readonly Triple[]; tops: readonly number[] }[] = [
  { lags: [[0, 1, 1], [0, 1, 2]], tops: [2, 3] },
  { lags: [[0, 0, 2], [0, 0, 3]], tops: [8, 9] },
  { lags: [[0, 2, 3], [0, 3, 3]], tops: [-1, -2] },
];

const pick = <T>(items: readonly T[], rng: Rng): T => items[Math.floor(rng() * items.length)]!;
/** The same numbers, at places drawn at random. */
const scatter = (values: Triple, rng: Rng): Triple => {
  const mixed = shuffle([...values], rng);
  return triple((i) => mixed[i]!);
};

export function makeCard(round: RoundId, nth: number, rng: Rng): Card {
  if (round === 'record') {
    const [title, counts] = pick(RECORDS[nth]!, rng);
    return { round, title, counts, truth: triple((i) => counts[i]! / sum(counts)) };
  }
  if (round === 'thin') {
    const counts = scatter(pick(THIN[nth]!, rng), rng);
    return { round, title: `Clubs with a record of ${sum(counts)} guests`, counts, truth: afterRecord(counts) };
  }
  const { lags, tops } = LAGS[nth]!;
  const top = pick(tops, rng);
  const mixed = scatter(pick(lags, rng), rng);
  const scores = triple((i) => top - mixed[i]!);
  return { round, title: 'Raw scores from the model', scores, truth: softmax(scores) };
}

export const makeRound = (round: RoundId, rng: Rng): Card[] => Array.from({ length: CARDS }, (_, nth) => makeCard(round, nth, rng));

/* ---------- Placing chips ---------- */

/**
 * Sets one stack and lets the others give or take. The stack that was touched longest ago goes first, so
 * two moves are enough for any bet. As long as neither was touched, they share the change.
 */
export function moveStack(chips: Triple, touched: readonly number[], place: number, value: number): Triple {
  const wanted = Math.min(CHIPS, Math.max(0, Math.round(value)));
  const next: number[] = [...chips];
  next[place] = wanted;
  const rest = CHIPS - wanted;
  const [a, b] = [0, 1, 2].filter((i) => i !== place).sort((i, j) => touched.lastIndexOf(i) - touched.lastIndexOf(j)) as [number, number];
  if (!touched.includes(a) && !touched.includes(b)) {
    const both = chips[a]! + chips[b]!;
    next[a] = Math.round(both ? (rest * chips[a]!) / both : rest / 2);
  } else next[a] = Math.max(0, rest - chips[b]!);
  next[b] = rest - next[a]!;
  return triple((i) => next[i]!);
}

/** The corners in units of the triangle's side, x to the right and y down: lake left, summit on top, forest right. */
export const TALL = Math.sqrt(3) / 2;
export const CORNERS: readonly Point[] = [{ x: 0, y: TALL }, { x: 0.5, y: 0 }, { x: 1, y: TALL }];

export const pointOf = (shares: Triple): Point => ({
  x: sum(shares.map((share, i) => share * CORNERS[i]!.x)),
  y: sum(shares.map((share, i) => share * CORNERS[i]!.y)),
});

/** The shares at a point. Outside the triangle, one of them is negative. */
export function sharesAt({ x, y }: Point): Triple {
  const summit = 1 - y / TALL;
  const forest = x - summit / 2;
  return [1 - summit - forest, summit, forest];
}

/** The shares at the point of the triangle that is nearest, for a marker dragged past the edge. */
export function nearestShares(point: Point): Triple {
  const shares = sharesAt(point);
  const sorted = [...shares].sort((a, b) => b - a);
  let cut = 0;
  for (let n = 1, total = 0; n <= 3; n++) {
    total += sorted[n - 1]!;
    const level = (total - 1) / n;
    if (sorted[n - 1]! > level) cut = level;
  }
  return triple((i) => Math.max(0, shares[i]! - cut));
}

/* ---------- Points ---------- */

export interface Bet { chips: Triple; loss: number; points: number }

/** How far the bet got from the loss of an even split (0 points) down to the lowest possible loss (100). */
export function pointsFor(truth: Triple, loss: number): number {
  const lowest = lowestLoss(truth);
  return Math.round(100 * Math.min(1, Math.max(0, (NO_IDEA - loss) / (NO_IDEA - lowest))));
}

export function settle(card: Card, chips: Triple): Bet {
  if (sum(chips) !== CHIPS || chips.some((n) => n < 0 || !Number.isInteger(n))) throw new Error(`Not a division of ${CHIPS} chips: ${chips.join(', ')}`);
  const loss = averageLoss(card.truth, toShares(chips));
  return { chips, loss, points: pointsFor(card.truth, loss) };
}

export const MAX_SCORE = 100 * CARDS * ROUNDS.length;
/**
 * Points for one, two and three stars. A player who places the same three stacks on every card, in the
 * order of the clue, can never reach 720, whichever stacks those are. The tests try all of them.
 */
export const STAR_POINTS = [300, 720, 800] as const;
export const stars = (score: number): number => STAR_POINTS.filter((needed) => score >= needed).length;

/** What is missing for the next star. */
export function nextStar(score: number): string {
  const have = stars(score);
  if (have === 3) return `${score} of ${MAX_SCORE} points are enough for three stars.`;
  const missing = STAR_POINTS[have]! - score;
  return `${score} of ${MAX_SCORE} points. ${missing === 1 ? '1 more point is' : `${missing} more points are`} enough for ${['one star', 'two stars', 'three stars'][have]}.`;
}

/* ---------- The walk ---------- */

export interface Walker { place: number; weight: number }

/**
 * Guests in the order in which they leave. They split as nearly as `count` people can. The weights make
 * up for the rounding, so that the average over all of them is exactly the loss of the card.
 */
export function walkers(card: Card, rng: Rng, count = 30): Walker[] {
  const heads = apportion(card.truth, count);
  const all = heads.flatMap((n, place) => Array.from({ length: n }, () => ({ place, weight: card.truth[place]! / n })));
  return shuffle(all, rng);
}

/** The average loss over the guests who have arrived. */
export function lossSoFar(arrived: readonly Walker[], chips: Triple): number {
  const shares = toShares(chips);
  const weight = sum(arrived.map((walker) => walker.weight));
  return weight ? sum(arrived.map((walker) => walker.weight * lossOf(shares[walker.place]!))) / weight : 0;
}

/* ---------- Words ---------- */

export const showLoss = (loss: number): string => (Number.isFinite(loss) ? loss.toFixed(2) : 'no limit');
export const percent = (share: number): string => `${Math.round(share * 100)}%`;
const chipsWord = (n: number) => (n === 0 ? 'no chips' : n === 1 ? '1 chip' : `${n} chips`);
const list = (items: readonly string[]) => `${items.slice(0, -1).join(', ')} and ${items.at(-1)}`;
const score = (value: number) => String(value).replace('-', '−');

export const TITLES: Record<RoundId, string> = { record: 'the log book', thin: 'a thin record', scores: 'raw scores' };
export const TASKS: Record<RoundId, string> = {
  record: 'The log book says where the last 20 guests with this clue walked. Many more are coming, and they split in the same shares. How sure should you be?',
  thin: 'Each card stands for many walking clubs with the same short record. Every club sends one more guest. Some clubs nearly always walk to one place, others mix, and every mix is equally common.',
  scores: 'A well trained model has read the clue. It gives raw scores, not shares. A lead of 1 point means 2.7 times as many guests, 2 points 7.4 times, 3 points 20 times.',
};

export type Verdict = 'ruined' | 'honest' | 'sure' | 'careful' | 'uneven';

/** What was off about a bet. Chips on the likeliest place say how sure the player was. */
export function judge(card: Card, bet: Bet): Verdict {
  if (bet.loss === Infinity) return 'ruined';
  if (bet.points >= 97) return 'honest';
  const shares = toShares(bet.chips);
  const extra = Math.max(...shares) - Math.max(...card.truth);
  return extra >= 0.03 ? 'sure' : extra <= -0.03 ? 'careful' : 'uneven';
}

/** What one bet did, in terms of the loss. */
export function explainBet(card: Card, bet: Bet): string {
  const { truth } = card;
  const { chips } = bet;
  const shares = toShares(chips);
  const verdict = judge(card, bet);
  // The place where missing chips did the most harm, and the one that was given the most too many.
  const harm = triple((i) => truth[i]! * (lossOf(shares[i]!) - lossOf(truth[i]!)));
  const short = topOf(harm);
  const over = topOf(triple((i) => shares[i]! - truth[i]!));
  const honest = apportion(truth);
  const missed = `${percent(truth[short]!)} of the guests walked to the ${PLACES[short]}`;
  if (verdict === 'ruined') {
    return `No limit to this loss. ${missed}, where you had no chips. −ln(0) is infinite, so one such guest ruins the average, however well the others went. If something can happen, give it a few chips.`;
  }
  if (verdict === 'honest') {
    return `An honest bet. Your chips match the way the guests split, so no other bet would have done noticeably better.`;
  }
  const fix = `${missed}. With ${chipsWord(chips[short]!)} there, each of them was a loss of ${showLoss(lossOf(shares[short]!))}. With ${chipsWord(honest[short]!)} it would have been ${showLoss(lossOf(honest[short]! / CHIPS))}.`;
  const worse = bet.loss >= NO_IDEA ? ' In all, your bet did no better than an even split, which needs no clue at all.' : '';
  if (verdict === 'sure') {
    return `Too sure. You put ${chipsWord(chips[over]!)} on the ${PLACES[over]}, and ${percent(truth[over]!)} went there. ${fix}${worse}`;
  }
  if (verdict === 'careful') return `Too careful. ${fix}${worse}`;
  return `Sure enough, but not everything lies in the right place. ${fix}${worse}`;
}

/** How to get from the clue to the honest bet. */
export function explainClue(card: Card): string {
  const { truth, counts, scores } = card;
  const result = `${list(truth.map(percent))} for the ${list(PLACES)}`;
  if (card.round === 'record') return `The log book had it: ${list(counts!.map(String))} out of ${sum(counts!)} are ${result}.`;
  if (card.round === 'thin') {
    return `A rule that works here: add one guest to each place, then divide. ${list(counts!.map((n) => `${n} + 1`))}, out of ${sum(counts!) + 3}, are about ${result}.`;
  }
  const best = Math.max(...scores!);
  const parts = triple((i) => Math.exp(scores![i]! - best));
  return `Give the best score 1 part, a place that is 1 point behind 0.37 parts, 2 points 0.14 and 3 points 0.05. Here the parts are ${list(parts.map((part) => (part === 1 ? '1' : part.toFixed(2))))}. Divided by their sum they are about ${result}. This is softmax.`;
}

export const roundPoints = (bets: readonly Bet[]): number => sum(bets.map((bet) => bet.points));

const HABITS: Record<Verdict, string> = {
  ruined: 'you left a place without chips and a guest walked there',
  honest: 'you were close already',
  sure: 'you were surer than the clue allowed',
  careful: 'you were less sure than the clue allowed',
  uneven: 'your chips on the less likely places were off',
};

/** What the whole round shows. `cards` and `bets` belong together. */
export function explainRound(round: RoundId, cards: readonly Card[], bets: readonly Bet[]): string[] {
  const worst = bets.reduce((low, bet, i) => (bet.points < bets[low]!.points ? i : low), 0);
  const total = roundPoints(bets);
  const outcome = bets[worst]!.points >= 97
    ? `Three honest bets: ${total} of ${100 * CARDS} points.`
    : `${total} of ${100 * CARDS} points. You lost the most on card ${worst + 1}, where ${HABITS[judge(cards[worst]!, bets[worst]!)]}.`;
  const [few, many] = [cards[0]!, cards.at(-1)!].map((card) => Math.max(...(card.counts ?? [0]))) as [number, number];
  const lesson = {
    record: 'Why not put everything on the favourite? Going from 80 to 85 chips there saves 0.06 for each guest. Going from 10 chips down to 5 somewhere else adds 0.69 for each guest who walks there. Chips are worth most where few lie. The two sides balance when the chips match the true shares, and that is why this loss, cross-entropy, rewards honest confidence.',
    thin: `${few} out of ${few} looks like certainty, but ${few} guests are not much to go on. ${many} out of ${many} allow more chips on the favourite, and still not all of them. This loss does not punish you for being sure. It punishes certainty that the evidence cannot back up.`,
    scores: 'Only the gaps between raw scores count. The scores 9, 9 and 7 give the same shares as 2, 2 and 0, and scores below zero are fine. Softmax turns the gaps into shares, and cross-entropy then checks them against what happened. Most classifiers are trained with this pair.',
  }[round];
  return [outcome, lesson];
}

export const TAKEAWAYS: readonly string[] = [
  'The loss of one answer is −ln(the share you gave to the truth). Where the other chips lay makes no difference to it.',
  'An even split over 3 places always loses ln(3) = 1.10. A classifier that scores worse than that would do better to say it has no idea.',
  'On average, the lowest loss goes to the bet that equals the true shares. That is why training on cross-entropy pushes a network to be as sure as its data allows, and no surer.',
];
