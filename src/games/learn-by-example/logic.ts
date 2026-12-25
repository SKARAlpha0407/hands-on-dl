/**
 * Learn by Example: find a pattern in labelled examples that still works on new ones. No DOM in this file.
 *
 * A symbol is five details that are there or not, kept as five bits. A hidden pattern decides which symbols
 * have water. The first labels are chosen so that a false clue fits all of them. The other labels cost a coin
 * each, and the score comes from eight symbols that appear nowhere on the map.
 */
import { shuffle, type Rng } from '../../lib/nn/random';

/* ---------- Symbols and patterns ---------- */

export type Detail = 'fill' | 'shape' | 'flag' | 'outline' | 'line';
export const DETAILS: readonly Detail[] = ['fill', 'shape', 'flag', 'outline', 'line'];

/** Bit i is 1 when the symbol has the first version of DETAILS[i]: red, triangle, flag, double, line. */
export type Mark = number;
const ALL_MARKS: readonly Mark[] = Array.from({ length: 2 ** DETAILS.length }, (_, i) => i);

export interface Clue { detail: Detail; on: boolean }
/** Water means that all these clues are there. One clue in rounds 1 and 3, two in round 2. */
export type Pattern = readonly Clue[];

export const has = (mark: Mark, { detail, on }: Clue): boolean => ((mark >> DETAILS.indexOf(detail)) & 1) === (on ? 1 : 0);
export const saysWater = (pattern: Pattern, mark: Mark): boolean => pattern.every((clue) => has(mark, clue));

const CLUES: readonly Clue[] = DETAILS.flatMap((detail) => [{ detail, on: true }, { detail, on: false }]);
const PATTERNS: Record<1 | 2, readonly Pattern[]> = {
  1: CLUES.map((clue) => [clue]),
  2: CLUES.flatMap((a) => CLUES.filter((b) => DETAILS.indexOf(b.detail) > DETAILS.indexOf(a.detail)).map((b) => [a, b])),
};
/** Every pattern the player may have to choose from, 10 with one clue and 40 with two. */
export const patternsWith = (clues: 1 | 2): readonly Pattern[] => PATTERNS[clues];

export const samePattern = (a: Pattern, b: Pattern): boolean =>
  a.length === b.length && a.every((x) => b.some((y) => x.detail === y.detail && x.on === y.on));

/* ---------- Rounds ---------- */

export type RoundId = 'one' | 'pair' | 'mistake';
export const ROUNDS: readonly RoundId[] = ['one', 'pair', 'mistake'];

/** A spring on the map. `water` is its label, which is wrong for one spring of the last round. */
export interface Spring { mark: Mark; water: boolean; known: boolean; /** Labelled from the start, for free. */ starter: boolean }

export interface Round {
  id: RoundId;
  truth: Pattern;
  /** The false clue: it fits every label the round begins with. */
  lure: Pattern;
  /** How many labels of this map are wrong. The player is told. */
  wrong: number;
  springs: Spring[];
  coins: number;
  /** The new symbols, none of which is on the map. */
  fresh: readonly Mark[];
  answers: (boolean | null)[];
  /** How many patterns still fit: at the start of the round, then after each label bought. */
  left: number[];
  phase: 'buying' | 'labelling' | 'done';
}

export const COINS = 12;
export const FRESH = 8;
/** What guessing gets right on average, and what "always water" and "always dry" get exactly. */
export const BASELINE = FRESH / 2;

export const cluesOf = (id: RoundId): 1 | 2 => (id === 'pair' ? 2 : 1);
export const known = (round: Round): Spring[] => round.springs.filter((spring) => spring.known);
/** How many of these labels a pattern gets right. On the labels it was chosen from, this is its training score. */
export const fits = (pattern: Pattern, springs: readonly Spring[]): number =>
  springs.filter((spring) => saysWater(pattern, spring.mark) === spring.water).length;

/** The patterns that the known labels have not ruled out. With one wrong label on the map, one miss is allowed. */
export function stillFitting(round: Round): Pattern[] {
  const labels = known(round);
  return patternsWith(cluesOf(round.id)).filter((pattern) => labels.length - fits(pattern, labels) <= round.wrong);
}

const pick = <T>(items: readonly T[], rng: Rng): T => items[Math.floor(rng() * items.length)]!;
const right = (pattern: Pattern, marks: readonly Mark[], truth: Pattern) =>
  marks.filter((mark) => saysWater(pattern, mark) === saysWater(truth, mark)).length;

const STARTERS: Record<RoundId, number> = { one: 3, pair: 4, mistake: 4 };
/** Fewer patterns than this at the start would make a blind choice pay. */
const OPEN: Record<RoundId, number> = { one: 4, pair: 7, mistake: 5 };

function draw(id: RoundId, rng: Rng): Round | null {
  const count = cluesOf(id);
  // The first false clue is the loudest detail, the red filling. After that it can be any detail, and red can be
  // true, so "never trust red" does not work either.
  const truth = pick(patternsWith(count).filter((pattern) => id !== 'one' || pattern[0]!.detail !== 'fill'), rng);
  const lure: Pattern = id === 'one'
    ? [{ detail: 'fill', on: true }]
    : [pick(CLUES.filter((clue) => truth.every(({ detail }) => detail !== clue.detail)), rng)];

  const marks = shuffle([...ALL_MARKS], rng);
  const wet = marks.filter((mark) => saysWater(truth, mark));
  const dry = marks.filter((mark) => !saysWater(truth, mark));
  const fresh = shuffle([...wet.slice(0, BASELINE), ...dry.slice(0, BASELINE)], rng);
  // On new springs the false clue is worth exactly as much as guessing, and no wrong pattern does well.
  if (right(lure, fresh, truth) !== BASELINE) return null;
  const most = count === 1 ? BASELINE + 1 : BASELINE + 2;
  for (const pattern of [...patternsWith(1), ...patternsWith(count)]) {
    if (!samePattern(pattern, truth) && right(pattern, fresh, truth) > most) return null;
  }

  const rest = shuffle([...wet.slice(BASELINE), ...dry.slice(BASELINE)], rng);
  const wrong = id === 'mistake' ? 1 : 0;
  const starters: Spring[] = [];
  let mistakes = 0;
  for (const mark of rest) {
    if (starters.length === STARTERS[id]) break;
    const real = saysWater(truth, mark);
    const lured = saysWater(lure, mark);
    // The label at the start always agrees with the false clue. In the last round one of them is wrong.
    if (real !== lured && mistakes === wrong) continue;
    if (real !== lured) mistakes++;
    else if (starters.length - mistakes === STARTERS[id] - wrong) continue;
    starters.push({ mark, water: lured, known: true, starter: true });
  }
  if (starters.length < STARTERS[id] || mistakes !== wrong) return null;
  if (new Set(starters.map((spring) => spring.water)).size < 2) return null;

  const others = rest.filter((mark) => starters.every((spring) => spring.mark !== mark)).slice(0, COINS);
  const forSale = others.map((mark) => ({ mark, water: saysWater(truth, mark), known: false, starter: false }));
  // Both groups are worth looking for, and the false clue does no better on the labels for sale than a coin.
  if (forSale.filter((spring) => spring.water).length < 2) return null;
  if (Math.abs(fits(lure, forSale) - COINS / 2) > 1) return null;

  const round: Round = {
    id, truth, lure, wrong, springs: shuffle([...starters, ...forSale], rng), coins: COINS,
    fresh, answers: fresh.map(() => null), left: [], phase: 'buying',
  };
  round.left = [stillFitting(round).length];
  if (round.left[0]! < OPEN[id]) return null;
  // The whole map leaves one pattern only, and a careful buyer gets there with coins to spare.
  const all: Round = { ...round, springs: round.springs.map((spring) => ({ ...spring, known: true })) };
  if (stillFitting(all).length !== 1) return null;
  return carefulBuyer(round).length <= MOST_NEEDED ? round : null;
}

/** A careful buyer never needs more labels than this, so the coins for full marks can always be kept. */
export const MOST_NEEDED = 5;

export function newRound(id: RoundId, rng: Rng): Round {
  for (;;) {
    const round = draw(id, rng);
    if (round) return round;
  }
}

/** The unknown spring on which the patterns that still fit disagree most, or null when they all agree. */
export function mostUseful(round: Round): number | null {
  const open = stillFitting(round);
  let best: number | null = null;
  let most = 0;
  round.springs.forEach((spring, i) => {
    if (spring.known) return;
    const water = open.filter((pattern) => saysWater(pattern, spring.mark)).length;
    const split = Math.min(water, open.length - water);
    if (split > most) { most = split; best = i; }
  });
  return best;
}

/** The springs bought by a player who always buys the most useful one and stops when one pattern is left. */
export function carefulBuyer(from: Round): number[] {
  const round: Round = { ...from, springs: from.springs.map((spring) => ({ ...spring })) };
  const bought: number[] = [];
  while (stillFitting(round).length > 1) {
    const next = mostUseful(round);
    if (next === null) break;
    round.springs[next]!.known = true;
    bought.push(next);
  }
  return bought;
}

/* ---------- Moves ---------- */

export interface Purchase {
  spring: Spring;
  before: number;
  after: number;
  /** Whether the patterns that still fitted disagreed about this spring. If not, its label was no news. */
  news: boolean;
  /** How many of the labels, this one included, the false clue gets wrong, and whether it got this one wrong. */
  lureMisses: number;
  lureFailed: boolean;
}

export function buy(round: Round, index: number): Purchase {
  const spring = round.springs[index];
  if (round.phase !== 'buying' || !spring || spring.known || round.coins < 1) throw new Error('This label is not for sale.');
  const open = stillFitting(round);
  const says = open.filter((pattern) => saysWater(pattern, spring.mark)).length;
  spring.known = true;
  round.coins--;
  const after = stillFitting(round).length;
  round.left.push(after);
  const labels = known(round);
  return {
    spring, before: open.length, after, news: says > 0 && says < open.length,
    lureMisses: labels.length - fits(round.lure, labels), lureFailed: saysWater(round.lure, spring.mark) !== spring.water,
  };
}

/** Ends the buying. There is no way back, or the new springs would not be a fair test. */
export function startLabelling(round: Round): void {
  if (round.phase !== 'buying') throw new Error('The labels are already bought.');
  round.phase = 'labelling';
}

export function answer(round: Round, index: number, water: boolean): void {
  if (round.phase !== 'labelling' || index < 0 || index >= FRESH) throw new Error('There is nothing to label here.');
  round.answers[index] = water;
}

export const unanswered = (round: Round): number => round.answers.filter((given) => given === null).length;

export function check(round: Round): void {
  if (round.phase !== 'labelling' || unanswered(round)) throw new Error('Label every new spring first.');
  round.phase = 'done';
}

/* ---------- Points ---------- */

export const RIGHT_VALUE = 15;
export const COIN_VALUE = 5;
/** 8 kept coins are worth the full bonus, so the first 4 purchases of a round cost nothing. */
export const COIN_LIMIT = 40;
export const POINTS = RIGHT_VALUE * (FRESH - BASELINE) + COIN_LIMIT;
export const MAX_SCORE = POINTS * ROUNDS.length;

export const correct = (round: Round): number =>
  round.fresh.filter((mark, i) => round.answers[i] === saysWater(round.truth, mark)).length;
export const coinPoints = (round: Round): number => (correct(round) === FRESH ? Math.min(COIN_LIMIT, COIN_VALUE * round.coins) : 0);
export const points = (round: Round): number =>
  (round.phase === 'done' ? RIGHT_VALUE * Math.max(0, correct(round) - BASELINE) + coinPoints(round) : 0);

export function stars(score: number): number {
  return score >= 240 ? 3 : score >= 160 ? 2 : score >= 80 ? 1 : 0;
}

/* ---------- Words ---------- */

export const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

/** Short names, for the buttons. */
export const SHORT: Record<Detail, readonly [on: string, off: string]> = {
  fill: ['red', 'empty'], shape: ['triangle', 'circle'], flag: ['flag', 'no flag'], outline: ['double', 'single'], line: ['line', 'no line'],
};
const NOUNS: Partial<Record<Detail, readonly [string, string]>> = { fill: ['red', 'empty'], shape: ['triangle', 'circle'] };
const EXTRAS: Partial<Record<Detail, readonly [string, string]>> = {
  flag: ['a flag', 'no flag'], outline: ['a double outline', 'a single outline'], line: ['a line below', 'no line below'],
};
const list = (items: readonly string[]) => (items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items.at(-1)}`);
const say = (words: readonly [string, string] | undefined, on: boolean) => (words ? words[on ? 0 : 1] : undefined);

/** "red triangle with a flag and a line below" */
export function describe(mark: Mark): string {
  const on = (detail: Detail) => has(mark, { detail, on: true });
  const extras = DETAILS.flatMap((detail) => (EXTRAS[detail] && on(detail) ? [EXTRAS[detail][0]] : []));
  return `${say(NOUNS.fill, on('fill'))} ${say(NOUNS.shape, on('shape'))}${extras.length ? ` with ${list(extras)}` : ''}`;
}

/** The symbols a pattern picks out, as a plural: "triangles with no flag", "red symbols". */
export function group(pattern: Pattern): string {
  const word = (detail: Detail) => {
    const clue = pattern.find((each) => each.detail === detail);
    return clue && (say(NOUNS[detail], clue.on) ?? say(EXTRAS[detail], clue.on));
  };
  const extras = DETAILS.flatMap((detail) => (EXTRAS[detail] && word(detail) ? [word(detail)!] : []));
  const shape = word('shape');
  const name = [word('fill'), shape ? `${shape}s` : 'symbols'].filter(Boolean).join(' ');
  return `${name}${extras.length ? ` with ${list(extras)}` : ''}`;
}

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const labelWord = (water: boolean) => (water ? 'water' : 'dry');

export const TITLES: Record<RoundId, string> = { one: 'one detail decides', pair: 'two details together', mistake: 'one label is wrong' };
export const TASKS: Record<RoundId, string> = {
  one: 'One detail of the symbols tells you which springs have water. Which one? Buy labels until you are sure, then use the pattern on 8 new springs.',
  pair: 'This time two details decide together: a spring has water only if both are right. From here on, we do not tell you how many patterns still fit.',
  mistake: 'One detail decides again, but the mapmaker slipped: one of the 16 labels on this map is wrong. The labels of the 8 new springs will be checked on foot.',
};

/** What the player has at the start of a round, before the first coin is spent. */
export function explainStart(round: Round): string {
  const free = `${plural(known(round).length, 'spring')} have a label already.`;
  return {
    one: `${free} Every red one has water. Is that the pattern, or luck?`,
    pair: `${free} More than one pattern fits them.`,
    mistake: `${free} One of these labels may be the wrong one, so a pattern that misses one of them can still be right.`,
  }[round.id];
}

/** What a label taught, in terms of the patterns that still fit. */
export function explainPurchase(round: Round, purchase: Purchase): string {
  const { spring, before, after, news, lureMisses, lureFailed } = purchase;
  const texts = [`${capital(describe(spring.mark))}: ${labelWord(spring.water)}.`];
  if (!news) {
    texts.push(before === 1
      ? 'Only one pattern was left, and it said so already. You can stop buying.'
      : 'That label was no news: every pattern that still fits said the same. Pick a spring on which your patterns disagree.');
    return texts.join(' ');
  }
  const clue = `“${capital(group(round.lure))} have water”`;
  if (lureFailed && lureMisses === 1) {
    texts.push(round.wrong
      ? `${clue} fitted every label until now, and misses this one. One label on this map is wrong, so one miss does not settle it.`
      : `${clue} fitted every label until now. This one breaks it.`);
  } else if (lureFailed && round.wrong && lureMisses === 2) {
    texts.push(`${clue} has now missed twice. Only one label is wrong, so that pattern is out.`);
  }
  if (round.id === 'one') {
    texts.push(after === 1
      ? 'Only one pattern fits all your labels now. Find it, and you can stop buying.'
      : `${plural(before, 'pattern')} fitted before this label, ${after} ${after === 1 ? 'fits' : 'fit'} now.`);
  } else if (texts.length === 1) {
    texts.push(after < before
      ? 'A useful label: it rules out at least one pattern that fitted until now.'
      : 'This label speaks against some patterns, but one miss alone does not rule any of them out.');
  }
  return texts.join(' ');
}

/** What the pattern under test does on the labels the player has. */
export function explainFit(round: Round, pattern: Pattern): string {
  const labels = known(round);
  const good = fits(pattern, labels);
  const score = `“${capital(group(pattern))} have water” fits ${good} of ${labels.length} labels.`;
  if (good === labels.length) return `${score} So far, so good.`;
  return `${score} ${labels.length - good === 1 ? 'The miss is' : 'The misses are'} marked.`;
}

/** The pattern behind the player's answers, if there is one. */
export function patternBehind(round: Round): Pattern | null {
  const matches = (pattern: Pattern) => round.fresh.every((mark, i) => round.answers[i] === saysWater(pattern, mark));
  return [round.truth, round.lure, ...round.truth.map((clue) => [clue]), ...patternsWith(1), ...patternsWith(2)].find(matches) ?? null;
}

const CONCEPTS: Record<RoundId, string> = {
  one: 'That is learning from examples. A pattern that fits the examples you know is only a candidate. It has to work on examples you did not choose it from.',
  pair: 'Half of a pattern can look good for a while. What exposes it is an example that has one detail without the other, so those are the labels worth paying for.',
  mistake: 'Real data has mistakes in it. A pattern that explains every label also explains the mistakes, and pays for that on new examples. With many labels, trust the pattern that explains nearly all of them.',
};

/** Where the points came from. */
export function explainPoints(round: Round): string {
  const good = correct(round);
  const above = Math.max(0, good - BASELINE);
  const labels = above
    ? `${good} right is ${above} more than the ${BASELINE} that guessing gets: ${above} × ${RIGHT_VALUE} = ${above * RIGHT_VALUE} points.`
    : `${good} right is no more than the ${BASELINE} that guessing gets, so your labels earn 0 points.`;
  const coins = plural(round.coins, 'coin');
  if (!round.coins) return `${labels} You kept no coins.`;
  if (good < FRESH) return `${labels} The ${coins} you kept ${round.coins === 1 ? 'counts' : 'count'} only when all ${FRESH} are right.`;
  const full = COIN_VALUE * round.coins;
  return `${labels} ${coins} kept × ${COIN_VALUE} = ${full}${full > COIN_LIMIT ? `, of which ${COIN_LIMIT} count` : ''}.`;
}

/** What happened in the round and why, in terms of the concept. */
export function explainRound(round: Round): string[] {
  const good = correct(round);
  const behind = patternBehind(round);
  const texts = [`The pattern was: ${group(round.truth)} have water, all others are dry.`];

  if (good === FRESH) {
    texts[0] += ' You used it on symbols you had never seen, and it held.';
  } else if (behind && samePattern(behind, round.lure)) {
    texts.push(`Your labels follow “${group(round.lure)} have water”. That was the false clue.`);
  } else if (round.truth.length === 2 && behind?.length === 1 && round.truth.some((clue) => samePattern([clue], behind))) {
    texts.push(`Your labels follow “${group(behind)} have water”. That is one half of the pattern.`);
  } else if (behind) {
    texts.push(`Your labels follow “${group(behind)} have water”, which is not the pattern.`);
  }

  const start = STARTERS[round.id];
  const lured = right(round.lure, round.fresh, round.truth);
  texts.push(`The false clue was “${group(round.lure)} have water”. It fitted all ${start} labels you began with, ${fits(round.lure, round.springs)} of the ${round.springs.length} on the whole map, and ${lured} of the ${FRESH} new springs. Guessing gets about ${BASELINE}.`);

  const slip = round.springs.find((spring) => spring.water !== saysWater(round.truth, spring.mark));
  if (slip) {
    texts.push(`The wrong label was one of those ${start}: the ${describe(slip.mark)}, in the dashed frame on the map. It said ${labelWord(slip.water)}, and the spring ${slip.water ? 'is dry' : 'has water'}.`);
  }

  const bought = COINS - round.coins;
  const left = round.left.at(-1)!;
  const needed = carefulBuyer({ ...round, springs: round.springs.map((spring) => ({ ...spring, known: spring.starter })) }).length;
  if (left > 1) {
    texts.push(`When you stopped buying, ${left} patterns still fitted your labels${round.wrong ? ', with one miss allowed' : ''}. ${good === FRESH ? 'You picked the right one, with some luck.' : 'More labels would have told them apart.'}`);
  } else {
    const settled = round.left.indexOf(1);
    const extra = bought - settled;
    texts.push(`${settled === 1 ? 'The first label you bought' : `The first ${settled} labels you bought`} left only one pattern standing.${extra ? ` The other ${extra === 1 ? 'one was' : `${extra} were`} not needed.` : ''} ${needed === settled ? 'That is as few as you need if you always buy the spring on which the patterns disagree most.' : `Always buying the spring on which the patterns disagree most takes ${needed}.`}`);
  }
  texts.push(CONCEPTS[round.id]);
  return texts;
}
