/**
 * Blame Relay: backpropagation by hand on four small graphs. All the maths is real. Every hut is one
 * operation with its value from the forward pass, every trail has the exact slope of one operation, and
 * the blame of a hut is the slope of the loss for that hut's value. No DOM in this file.
 *
 * A hut may send its blame on before all its runners are back. The answer still comes out right, because
 * the late part can follow over the same trails, but every run costs a leg. So running each hut once, in
 * reverse order, is not a rule of the game: it is the only way that is cheap enough.
 */
import { shuffle, type Rng } from '../../lib/nn/random';

export type RoundId = 'trail' | 'fork' | 'gates' | 'order';
export const ROUNDS: readonly RoundId[] = ['trail', 'fork', 'gates', 'order'];

/** What a hut works out. `by` is a fixed number, `of` names the huts that go in. */
export type Rule =
  | { kind: 'weight' }
  | { kind: 'scale'; of: [string]; by: number }
  | { kind: 'times'; of: [string, string] }
  | { kind: 'plus'; of: string[] }
  | { kind: 'minus'; of: [string]; by: number }
  | { kind: 'square'; of: [string] }
  | { kind: 'miss'; of: [string]; by: number }
  | { kind: 'relu'; of: [string] };

/** `x` runs from 0 to 1 across the map, `row` counts down from the loss. */
export interface Hut { id: string; rule: Rule; x: number; row: number }
export type Values = Record<string, number>;

/** Why a wrong slope looks right. */
export type Slip = 'self' | 'output' | 'one' | 'zero' | 'fixed' | 'half' | 'two' | 'open' | 'closed';
export interface Tile { value: number; slip: Slip | null; tried: boolean }

export interface Trail {
  /** Blame runs from the hut nearer to the loss to a hut that went into it. */
  from: string; to: string;
  slope: number;
  /** The slope is on the sign, because the player found it or the round gives it. */
  signed: boolean;
  tiles: Tile[];
  /** How much blame of `from` has gone over this trail so far, before the slope is applied. */
  sent: number;
  runs: number;
}

export interface Round {
  id: RoundId;
  /** Each hut comes after every hut that uses it, so this is one correct order to run them in. */
  huts: Hut[];
  weights: Values;
  values: Values;
  /** The blame every hut ends up with. */
  final: Values;
  trails: Trail[];
  /** Legs that the round takes when no leg is wasted. */
  par: number;
  legs: number;
  wrong: number;
  /** Huts that ran on before all their blame was there, in the order in which it happened. */
  hasty: string[];
  done: boolean;
}

export const LOSS = 'L';
/** Legs that a round gives beyond the ones it takes. The last round has no slopes to get wrong, so it gives fewer. */
export const SPARE: Record<RoundId, number> = { trail: 3, fork: 2, gates: 2, order: 1 };
export const POINTS = 100;
export const MAX_SCORE = POINTS * ROUNDS.length;
/** Points that a wasted leg costs. */
export const WASTE = 10;

/* ---------- The maths ---------- */

const inputs = (rule: Rule): readonly string[] => (rule.kind === 'weight' ? [] : rule.of);

/** The forward pass: works out every hut, from the weights up to the loss. */
export function forward(huts: readonly Hut[], weights: Values): Values {
  const values: Values = {};
  for (const { id, rule } of [...huts].reverse()) {
    const [a = 0, b = 0] = inputs(rule).map((name) => values[name]!);
    switch (rule.kind) {
      case 'weight': values[id] = weights[id]!; break;
      case 'scale': values[id] = a * rule.by; break;
      case 'times': values[id] = a * b; break;
      case 'plus': values[id] = rule.of.reduce((sum, name) => sum + values[name]!, 0); break;
      case 'minus': values[id] = a - rule.by; break;
      case 'square': values[id] = a * a; break;
      case 'miss': values[id] = (a - rule.by) ** 2; break;
      case 'relu': values[id] = Math.max(0, a); break;
    }
  }
  return values;
}

/** The slope of one hut for one of the huts that go into it, at the values of the forward pass. */
export function localSlope(rule: Rule, to: string, values: Values): number {
  switch (rule.kind) {
    case 'weight': return 0;
    case 'scale': return rule.by;
    case 'times': return values[rule.of[0] === to ? rule.of[1] : rule.of[0]]!;
    case 'plus':
    case 'minus': return 1;
    case 'square': return 2 * values[to]!;
    case 'miss': return 2 * (values[to]! - rule.by);
    case 'relu': return values[to]! > 0 ? 1 : 0;
  }
}

/** The whole backward pass, each hut once: multiply along a trail, add where trails meet. */
function backward(huts: readonly Hut[], trails: readonly Pick<Trail, 'from' | 'to' | 'slope'>[]): Values {
  const blame: Values = Object.fromEntries(huts.map(({ id }) => [id, id === LOSS ? 1 : 0]));
  for (const { id } of huts) for (const trail of trails) if (trail.from === id) blame[trail.to]! += blame[id]! * trail.slope;
  return blame;
}

/** The slope of the loss for one weight, measured by nudging it up and down. Uses no blame at all. */
export function nudge(round: Round, weight: string, by = 0.01): number {
  const loss = (change: number) => forward(round.huts, { ...round.weights, [weight]: round.weights[weight]! + change })[LOSS]!;
  return (loss(by) - loss(-by)) / (2 * by);
}

const RATES = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001, 0.00005, 0.00002, 0.00001];
/** One step of gradient descent with the blame that was carried back, at the rate from the list that helps most. */
export function descend(round: Round): { rate: number; before: number; after: number } {
  const before = round.values[LOSS]!;
  const tries = RATES.map((rate) => {
    const moved = Object.fromEntries(Object.entries(round.weights).map(([id, value]) => [id, value - rate * blame(round, id)]));
    return { rate, before, after: forward(round.huts, moved)[LOSS]! };
  });
  return tries.reduce((a, b) => (b.after < a.after ? b : a));
}

/** Every route from the loss to one weight, or to all of them, as lists of trails. */
export function routes(round: Round, weight?: string, from = LOSS): Trail[][] {
  const next = round.trails.filter((trail) => trail.from === from);
  if (next.length === 0) return !weight || from === weight ? [[]] : [];
  return next.flatMap((trail) => routes(round, weight, trail.to).map((rest) => [trail, ...rest]));
}

/* ---------- The four graphs ---------- */

const hut = (id: string, rule: Rule, x: number, row: number): Hut => ({ id, rule, x, row });
const weight = (id: string, x: number, row: number) => hut(id, { kind: 'weight' }, x, row);
const scale = (id: string, of: string, by: number, x: number, row: number) => hut(id, { kind: 'scale', of: [of], by }, x, row);
const relu = (id: string, of: string, x: number, row: number) => hut(id, { kind: 'relu', of: [of] }, x, row);
const plus = (id: string, of: string[], x: number, row: number) => hut(id, { kind: 'plus', of }, x, row);

interface Sketch { huts: Hut[]; weights: Values }

/** Draws numbers for a round. Most draws are thrown away by `sound` below, so this need not be careful. */
function sketch(id: RoundId, rng: Rng): Sketch {
  const whole = (low: number, high: number) => low + Math.floor(rng() * (high - low + 1));
  const signed = (low: number, high: number) => whole(low, high) * (rng() < 0.5 ? -1 : 1);
  const y = whole(1, 9);
  const loss = (row = 0): Hut => hut(LOSS, { kind: 'miss', of: ['p'], by: y }, 0.5, row);
  /** Which runner leaves p first says nothing about which hut is next. */
  const mixed = (names: string[]) => shuffle(names, rng);
  switch (id) {
    case 'trail':
      return {
        huts: [
          hut(LOSS, { kind: 'square', of: ['m'] }, 0.56, 0), hut('m', { kind: 'minus', of: ['p'], by: y }, 0.4, 1),
          hut('p', { kind: 'times', of: ['v', 'z'] }, 0.55, 2), weight('v', 0.78, 3), scale('z', 'w', whole(2, 5), 0.34, 3), weight('w', 0.5, 4),
        ],
        weights: { v: signed(2, 4), w: signed(1, 4) },
      };
    case 'fork':
      return {
        // h is used by p directly and by r, so one way to it is shorter than the other.
        huts: [
          loss(), plus('p', mixed(['h', 'r']), 0.52, 1), scale('r', 'h', signed(2, 5), 0.8, 2.3), plus('h', ['z', 'b'], 0.36, 2.05), weight('b', 0.62, 3.25),
          scale('z', 'g', signed(2, 4), 0.24, 3.1), scale('g', 'w', whole(2, 4), 0.38, 4.15), weight('w', 0.54, 5.15),
        ],
        weights: { b: signed(1, 5), w: signed(1, 3) },
      };
    case 'gates': {
      const open = rng() < 0.5;
      return {
        // Two neurons use h, and only one of their gates is open.
        huts: [
          loss(), plus('p', mixed(['a', 'h', 'b']), 0.5, 1), relu('a', 'q', 0.16, 1.85), relu('b', 'r', 0.84, 1.85), hut('q', { kind: 'times', of: ['u', 'h'] }, 0.16, 3.05),
          hut('r', { kind: 'times', of: ['v', 'h'] }, 0.84, 3.05), weight('u', 0.16, 4.1), weight('v', 0.84, 4.1), relu('h', 'g', 0.5, 2.05),
          plus('g', ['s', 'c'], 0.5, 3.3), weight('c', 0.68, 4.75), scale('s', 'w', whole(2, 4), 0.35, 4.75), weight('w', 0.5, 5.75),
        ],
        weights: { u: whole(2, 4) * (open ? 1 : -1), v: whole(2, 4) * (open ? -1 : 1), c: signed(1, 4), w: signed(1, 3) },
      };
    }
    case 'order':
      return {
        // h and g stand higher than the last hut on the long way to them, so "always the highest" goes wrong too.
        huts: [
          loss(), plus('p', mixed(['a', 'b']), 0.5, 0.95), hut('a', { kind: 'times', of: ['u', 'h'] }, 0.32, 1.9), relu('b', 'k', 0.8, 1.7),
          scale('k', 'h', whole(2, 4), 0.83, 3.05), weight('u', 0.13, 2.95), plus('h', ['s', 't'], 0.47, 2.75),
          scale('s', 'g', whole(2, 4), 0.28, 3.95), relu('t', 'r', 0.7, 4.05), scale('r', 'g', whole(2, 4), 0.8, 5.3), plus('g', ['w', 'c'], 0.42, 5), weight('w', 0.24, 6), weight('c', 0.56, 6),
        ],
        weights: { u: signed(2, 4), w: signed(1, 4), c: signed(1, 4) },
      };
  }
}

/** The numbers a beginner reaches for, most tempting first. */
function temptations(rule: Rule, to: string, values: Values, output: number): [number, Slip][] {
  const self: [number, Slip] = [values[to]!, 'self'];
  const out: [number, Slip] = [output, 'output'];
  switch (rule.kind) {
    case 'weight': return [];
    case 'scale':
    case 'times': return [self, out, [1, 'one'], [0, 'zero']];
    case 'plus': return [self, out, [0, 'zero']];
    case 'minus': return [[-rule.by, 'fixed'], self, out, [0, 'zero']];
    case 'square': return [[values[to]!, 'half'], out, [2, 'two']];
    case 'miss': return [[values[to]! - rule.by, 'half'], self, out, [2, 'two']];
    case 'relu': return values[to]! > 0 ? [[0, 'closed'], self] : [[1, 'open'], self];
  }
}

/** Four slopes to choose from, three at a gate: the right one and the slips. */
function tilesFor(rule: Rule, to: string, values: Values, output: number, slope: number): Tile[] {
  const tiles: Tile[] = [{ value: slope, slip: null, tried: false }];
  for (const [value, slip] of temptations(rule, to, values, output)) {
    if (tiles.length < 4 && tiles.every((tile) => tile.value !== value)) tiles.push({ value, slip, tried: false });
  }
  return tiles;
}

/** Slopes that a round asks for. The others are on the signs from the start, because earlier rounds covered them. */
const ASKS: Record<RoundId, readonly Rule['kind'][]> = {
  trail: ['square', 'minus', 'times', 'scale'], fork: ['miss', 'plus', 'scale'], gates: ['relu', 'times', 'scale'], order: [],
};

function build(id: RoundId, { huts, weights }: Sketch): Round {
  const values = forward(huts, weights);
  const trails = huts.flatMap(({ id: from, rule }) => inputs(rule).map((to): Trail => {
    const slope = localSlope(rule, to, values);
    return { from, to, slope, signed: !ASKS[id].includes(rule.kind), tiles: tilesFor(rule, to, values, values[from]!, slope), sent: 0, runs: 0 };
  }));
  const final = backward(huts, trails);
  const par = trails.filter((trail) => final[trail.from] !== 0).length;
  return { id, huts, weights, values, final, trails, par, legs: par + SPARE[id], wrong: 0, hasty: [], done: false };
}

/** Throws out numbers that would make a round unfair or dull. */
function sound(round: Round): boolean {
  const { id, huts, values, final, trails } = round;
  if (Object.values(values).some((value) => value === 0 && !huts.some((each) => each.rule.kind === 'relu' && values[each.id] === 0))) return false;
  if (huts.some(({ id: name }) => Math.abs(values[name]!) > (name === LOSS ? 36 : 60) || Math.abs(final[name]!) > 200)) return false;
  if (Math.abs(final['p']!) < 4) return false;
  if (trails.some((trail) => !trail.signed && trail.tiles.length < (kind(round, trail) === 'relu' ? 3 : 4))) return false;
  const closed = trails.filter((trail) => kind(round, trail) === 'relu' && trail.slope === 0).length;
  if (closed !== (id === 'gates' ? 1 : 0)) return false;
  // Where runners meet, each brings something else, and together they are not zero.
  return huts.every(({ id: name }) => {
    const parts = trails.filter((trail) => trail.to === name).map((trail) => final[trail.from]! * trail.slope).filter((part) => part !== 0);
    return parts.length < 2 || (new Set(parts).size === parts.length && final[name] !== 0);
  });
}

export function newRound(id: RoundId, rng: Rng): Round {
  for (;;) {
    const round = build(id, sketch(id, rng));
    if (!sound(round)) continue;
    if (rng() < 0.5) for (const each of round.huts) each.x = 1 - each.x;
    for (const trail of round.trails) shuffle(trail.tiles, rng);
    return round;
  }
}

/* ---------- Reading a round ---------- */

export const hutOf = (round: Round, id: string): Hut => round.huts.find((each) => each.id === id)!;
export const kind = (round: Round, trail: Trail): Rule['kind'] => hutOf(round, trail.from).rule.kind;
export const trailsFrom = (round: Round, id: string): Trail[] => round.trails.filter((trail) => trail.from === id);
export const trailsTo = (round: Round, id: string): Trail[] => round.trails.filter((trail) => trail.to === id);
export const isWeight = (round: Round, id: string): boolean => hutOf(round, id).rule.kind === 'weight';

/** The blame that has reached a hut so far. */
export const blame = (round: Round, id: string): number =>
  id === LOSS ? 1 : trailsTo(round, id).reduce((sum, trail) => sum + trail.sent * trail.slope, 0);
/** Blame of the hut that this trail has not carried yet. */
export const waiting = (round: Round, trail: Trail): number => blame(round, trail.from) - trail.sent;
/** Nothing more will come over this trail. */
export const isBack = (round: Round, trail: Trail): boolean => complete(round, trail.from) && waiting(round, trail) === 0;
/** All runners that can come to this hut have arrived. */
export const complete = (round: Round, id: string): boolean => trailsTo(round, id).every((trail) => isBack(round, trail));
/** The hut has blame that it has not passed on. */
export const holding = (round: Round, id: string): boolean => trailsFrom(round, id).some((trail) => waiting(round, trail) !== 0);
/** The next trail of this hut that needs a slope from the player. */
export const asking = (round: Round, id: string): Trail | null =>
  trailsFrom(round, id).find((trail) => !trail.signed && waiting(round, trail) !== 0) ?? null;

/** Legs that are still needed, at best. */
export const needed = (round: Round): number => round.trails.filter((trail) => trail.sent !== round.final[trail.from]).length;
export const spare = (round: Round): number => round.legs - needed(round);
export const wasted = (round: Round): number => SPARE[round.id] - spare(round);
export const won = (round: Round): boolean => needed(round) === 0 && spare(round) >= 0;

/* ---------- Moves ---------- */

export interface Run {
  trail: Trail;
  /** What left the hut, and what arrived: carried × slope. */
  carried: number;
  arrived: number;
  /** The hut had run over this trail before, and this is the part that came late. */
  late: boolean;
  /** The hut ran although more blame was still on its way to it. */
  hasty: boolean;
}

function close(round: Round): void {
  round.done = needed(round) === 0 || spare(round) < 0;
}

function run(round: Round, trail: Trail): Run {
  const carried = waiting(round, trail);
  const hasty = blame(round, trail.from) !== round.final[trail.from];
  if (hasty && !round.hasty.includes(trail.from)) round.hasty.push(trail.from);
  const move = { trail, carried, arrived: carried * trail.slope + 0, late: trail.runs > 0, hasty };
  trail.sent += carried;
  trail.runs++;
  round.legs--;
  close(round);
  return move;
}

/** Sends runners over every trail of the hut whose slope is on the sign. */
export function send(round: Round, id: string): Run[] {
  const runs: Run[] = [];
  for (const trail of trailsFrom(round, id)) {
    if (!round.done && trail.signed && waiting(round, trail) !== 0) runs.push(run(round, trail));
  }
  return runs;
}

/** The player's answer for one trail. The right slope sends the runner, a wrong one costs a leg and returns null. */
export function pick(round: Round, trail: Trail, tile: Tile): Run | null {
  if (round.done || tile.tried || trail.signed || waiting(round, trail) === 0) throw new Error('This slope cannot be picked now.');
  if (tile.slip === null) {
    trail.signed = true;
    return run(round, trail);
  }
  tile.tried = true;
  round.wrong++;
  round.legs--;
  close(round);
  return null;
}

/** The most that a round gives when the legs run out. */
const LOST = 15;

export function points(round: Round): number {
  if (won(round)) return POINTS - WASTE * wasted(round);
  const weights = Object.keys(round.weights);
  return Math.round((LOST * weights.filter((id) => complete(round, id)).length) / weights.length);
}

/** Three rounds without a fault and a lost one stay below 320, so two stars mean that all the blame came home in every round. */
export function stars(score: number): number {
  return score >= 350 ? 3 : score >= 320 ? 2 : score >= 150 ? 1 : 0;
}

/* ---------- Words ---------- */

export function show(value: number): string {
  const size = Math.abs(value);
  const digits = size >= 100 || Number.isInteger(value) ? 0 : size >= 1 ? 2 : size >= 0.01 ? 3 : 5;
  const text = Number(value.toFixed(digits)).toLocaleString('en', { maximumFractionDigits: 5 });
  return text.replace('-', '−');
}
/** A number behind another sign, such as 4 × (−2). */
const inside = (value: number) => (value < 0 ? `(${show(value)})` : show(value));
export const product = (a: number, b: number): string => `${show(a)} × ${inside(b)} = ${show(a * b)}`;
export const sum = (parts: readonly number[]): string =>
  parts.map((part, i) => (i === 0 ? show(part) : `${part < 0 ? '−' : '+'} ${show(Math.abs(part))}`)).join(' ');
export const plural = (n: number, word: string): string => `${show(n)} ${word}${n === 1 ? '' : 's'}`;
const list = (names: readonly string[]) => (names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`);

export function formula(rule: Rule): string {
  switch (rule.kind) {
    case 'weight': return 'weight';
    case 'scale': return rule.of[0] === 'w' || rule.of[0] === 'v' ? `${rule.of[0]} × ${show(rule.by)}` : `${show(rule.by)} × ${rule.of[0]}`;
    case 'times': return rule.of.join(' × ');
    case 'plus': return rule.of.join(' + ');
    case 'minus': return `${rule.of[0]} − ${show(rule.by)}`;
    case 'square': return `${rule.of[0]}²`;
    case 'miss': return `(${rule.of[0]} − ${show(rule.by)})²`;
    case 'relu': return `relu(${rule.of[0]})`;
  }
}

export const TITLES: Record<RoundId, string> = { trail: 'One trail', fork: 'Two trails meet', gates: 'Three gates', order: 'Only the order counts' };
export const TASKS: Record<RoundId, string> = {
  trail: 'Blame starts at the loss with 1, because L moves exactly as far as itself. Carry it back to the weights v and w. Each trail multiplies it by its own slope.',
  fork: 'The value h was used twice: by p and by r. So two runners come back to it, and what they bring is added. Think about when h should run.',
  gates: 'Each relu is a gate for blame. Look at the number that went into it, and decide whether the gate is open. The slopes of L and of the sums are on the signs now.',
  order: 'All slopes are on the signs, so a hut sends all its runners at once. This time no hut tells you that a runner is missing, and height does not help. Look at the trails that lead into it.',
};

/** What the player reads when no hut is open. */
export const nextHint = (round: Round): string =>
  round.trails.every((trail) => trail.runs === 0 && trail.tiles.every((tile) => !tile.tried)) ? 'Start at the top: choose L.' : 'Choose the hut that runs next.';

/** What the player is asked about one trail, with the numbers that the answer needs. */
export function question(round: Round, { from, to }: Trail): { calc: string; ask: string } {
  const { rule } = hutOf(round, from);
  const known = inputs(rule).map((id) => `${id} = ${show(round.values[id]!)}`);
  return { calc: `${from} = ${formula(rule)}, with ${list(known)}.`, ask: `Nudge ${to} a little. How many times as far does ${from} move?` };
}

/** Says what a wrong slope really is, and what to look at. */
export function explainSlip(round: Round, trail: Trail, tile: Tile): string {
  const { from, to } = trail;
  const { rule } = hutOf(round, from);
  const value = show(tile.value);
  const slips: Record<Slip, string> = {
    self: `${value} is the value of ${to} itself.`,
    output: `${value} is the value of ${from}, not how fast it moves.`,
    one: `A slope of 1 would mean that ${from} moves exactly as far as ${to}.`,
    zero: `A slope of 0 would mean that ${from} does not move at all.`,
    fixed: `${value} is a fixed shift. It moves the result once and has no say in how far a nudge gets.`,
    half: `${value} is the number that is squared, not the slope of the square.`,
    two: 'The 2 is half of the answer. The slope of a square also depends on where you stand.',
    open: 'A slope of 1 means an open gate.',
    closed: 'A slope of 0 means a closed gate.',
  };
  const rules: Record<Rule['kind'], string> = {
    weight: '',
    scale: `In a product, a nudge is stretched by the other factor. Look for what ${to} is multiplied by.`,
    times: `In a product, a nudge is stretched by the other factor. Look for what ${to} is multiplied by.`,
    plus: 'In a sum, every part hands its nudge on at full size.',
    minus: `When ${to} moves, ${from} moves just as far.`,
    square: 'The slope of a square is twice the number that is squared.',
    miss: `The slope of a square is twice the number that is squared, and here that number is ${to} − ${'by' in rule ? show(rule.by) : ''}.`,
    relu: `relu copies a number above 0 and answers 0 to anything below. Here ${show(round.values[to]!)} went in.`,
  };
  return `Not ${value}. ${slips[tile.slip!]} ${rules[rule.kind]} That cost a leg.`;
}

/** What one runner, or all runners of one hut, brought about. */
export function explainRuns(round: Round, runs: readonly Run[]): string {
  const words: string[] = [];
  for (const { trail, carried, arrived, late } of runs) {
    const { from, to } = trail;
    const parts = trailsTo(round, to).filter((each) => each.sent !== 0).map((each) => each.sent * each.slope);
    words.push(`${late ? 'The late part, ' : ''}${from} to ${to}: ${product(carried, trail.slope)}.`);
    if (arrived === 0) words.push(`The gate is closed. Nothing is left to carry, so no hut behind ${to} needs a runner from here.`);
    else if (parts.length > 1) words.push(`${to} adds its runners: ${sum(parts)} = ${show(blame(round, to))}.`);
    const missing = trailsTo(round, to).filter((each) => !isBack(round, each) && each.sent === 0).map((each) => each.from);
    if (round.id !== 'order' && missing.length > 0) words.push(`The runner from ${list(missing)} is not back yet.`);
  }
  const hasty = runs.find((each) => each.hasty);
  if (hasty) {
    const { from } = hasty.trail;
    const open = trailsTo(round, from).filter((each) => !isBack(round, each)).map((each) => each.from);
    words.push(`But ${from} ran before all its blame was there: nothing has come from ${list(open)} yet. What still comes will have to run the same trails again.`);
  }
  return words.join(' ');
}

/** One run as a line of the record: what a program would work out at this point of the backward pass. */
export const record = ({ trail, carried }: Run): string => `${trail.from} to ${trail.to}: ${product(carried, trail.slope)}`;
/** The same line while the runner is on the way. */
export const underway = (run: Run): string => record(run).replace(/= \S+$/, '= ?');

/** Why pressing this hut does nothing. */
export function explainIdle(round: Round, id: string): string {
  if (isWeight(round, id)) return complete(round, id) ? `${id} is a weight. It has all its blame: ${show(blame(round, id))}.` : `${id} is a weight, the end of the trail. Runners bring blame here.`;
  if (blame(round, id) !== 0) return `${id} has passed on all the blame it holds.`;
  return complete(round, id) ? `${id} got a blame of 0. Zero times any slope is still 0, so nobody has to run.` : `No runner has reached ${id} yet.`;
}

/** After a round: what happened, and why, in terms of the idea. */
export function explainRound(round: Round): string[] {
  const texts: string[] = [];
  const { final } = round;
  const twice = round.trails.filter((trail) => trail.runs > 1);
  if (won(round)) {
    const lost = wasted(round);
    texts.push(lost === 0 ? `A perfect relay: ${plural(round.par, 'leg')}, and no fewer would do.` : `You used ${plural(lost, 'leg')} more than the ${show(round.par)} it takes.`);
  } else {
    texts.push(`You would need ${plural(needed(round), 'more leg')} to finish, and ${round.legs === 1 ? '1 is' : `${show(round.legs)} are`} left.`);
  }
  if (round.wrong > 0) texts.push(`${plural(round.wrong, 'wrong slope')} cost ${plural(round.wrong, 'leg')}.`);
  if (round.hasty.length > 0) {
    const [first] = round.hasty;
    texts.push(`${first} ran before all its runners were back, so ${twice.length > 0 ? 'the late blame had to run the same trails again' : 'its trails would all have to be run again'}. Wait, add, then run once.`);
  }

  const way = (id: string) => routes(round, id).find((route) => route.every((trail) => trail.slope !== 0))!;
  if (round.id === 'trail') {
    texts.push(`Along one trail the slopes multiply. w gets ${way('w').map((trail) => inside(trail.slope)).join(' × ')} = ${show(final['w']!)}. So when w goes up a little, the loss goes ${final['w']! > 0 ? 'up' : 'down'} ${show(Math.abs(final['w']!))} times as far.`);
  } else if (round.id === 'fork') {
    const parts = trailsTo(round, 'h').map((trail) => ({ from: trail.from, part: final[trail.from]! * trail.slope }));
    texts.push(`${list(parts.map((each) => each.from))} both use h, so a nudge of h reaches the loss in two ways at once, and both effects count: ${sum(parts.map((each) => each.part))} = ${show(final['h']!)}. That is why blame is added where trails meet.`);
  } else if (round.id === 'gates') {
    const shut = round.trails.find((trail) => trail.slope === 0)!;
    texts.push(`${shut.from} = relu(${shut.to}) was closed, because ${show(round.values[shut.to]!)} went in. A small nudge of ${shut.to} changes nothing there, so its slope is 0 and it stops all blame on this trail.`);
    const [idle, learns] = shut.to === 'q' ? ['u', 'v'] : ['v', 'u'];
    texts.push(`The only way to ${idle} leads through that gate, so ${idle} gets 0 and learns nothing from this example. The other gate was open, and ${learns} gets ${show(final[learns]!)}.`);
  } else {
    const all = routes(round);
    texts.push(`${show(routes(round, 'w').length)} routes lead from L to w. Running every route to a weight on its own takes ${show(all.reduce((legs, route) => legs + route.length, 0))} legs. Adding first takes ${show(round.par)}, because every hut runs once, after all huts that used its value.`);
    texts.push('In a program this order comes for free: write down the steps of the forward pass, then read the list backwards.');
  }
  return texts;
}

export const TAKEAWAYS: readonly string[] = [
  'Blame is the slope of the loss for one value. It starts at the loss with 1, and every trail multiplies it by a local slope.',
  'Where a value was used more than once, the blame from all its users is added.',
  'A hut runs once, when everything that used its value has reported back. So one backward pass finds the slope for every weight.',
];
