/**
 * Next Letter, Please: the player guesses a hidden character of a trail log. Three models play the
 * same spot. All three are exact counts over every line the grammar can write, so nothing is
 * faked: they rank the characters by how often each follows the context that they see.
 * No DOM in this file.
 */
import type { Rng } from '../../lib/nn/random';

export const NAMES = 'Ada Ben Cleo Dev Elif Finn Gus Hana Ines Juno Kofi Lena'.split(' ');
export const PLACES = ['Elk Lake', 'Fox Pass', 'Pine Ridge', 'the old mill', 'Owl Rock', 'Red Ford',
  'the hut', 'Bear Cave', 'Long Bridge', 'Ash Wood', 'the tarn', 'High Moor'];
export const WEATHER = ['sun', 'rain', 'fog', 'snow', 'wind', 'hail'];
export const grade = (km: number): string => (km < 5 ? 'easy' : km < 10 ? 'fair' : 'hard');
export const lineOf = (name: string, km: number, place: string, weather: string): string =>
  `${name}: ${km} km to ${place} in ${weather}, ${grade(km)}.`;

export const ROUNDS = 3;
export const PER_ROUND = 4;
export const MAX_SCORE = 150;
/** Stands for the start of a line in a context. */
export const START = '\n';

const KM = Array.from({ length: 19 }, (_, i) => i + 1);
export const LINES: readonly string[] = NAMES.flatMap((n) =>
  KM.flatMap((km) => PLACES.flatMap((p) => WEATHER.map((w) => START + lineOf(n, km, p, w)))));

export const ALPHABET: readonly string[] = [...new Set(LINES.join('').replaceAll(START, ''))].sort();

const cache = new Map<string, number[]>();

/** How often each character of ALPHABET follows `context`, over all lines. */
export function counts(context: string): number[] {
  let found = cache.get(context);
  if (found) return found;
  const index = new Map(ALPHABET.map((c, i) => [c, i]));
  found = ALPHABET.map(() => 0);
  for (const line of LINES) {
    for (let at = line.indexOf(context); at >= 0; at = line.indexOf(context, at + 1)) {
      const next = index.get(line[at + context.length] ?? '');
      if (next !== undefined) found[next]!++;
    }
  }
  cache.set(context, found);
  return found;
}

/** The characters from likeliest to least likely. Ties keep the order of ALPHABET. */
export function ranking(context: string): string[] {
  const n = counts(context);
  return ALPHABET.map((c, i) => [c, n[i]!] as const).sort((a, b) => b[1] - a[1]).map(([c]) => c);
}

export interface Puzzle { line: string; at: number }

/** The last `k` characters in front of the hidden one, the start of the line counting as one. */
export const context = ({ line, at }: Puzzle, k: number): string => (START + line).slice(at + 1 - k, at + 1);
export const longest = (p: Puzzle): number => p.at + 1;
export const answer = ({ line, at }: Puzzle): string => line[at]!;

/** Wrong guesses of a model that sees `k` characters and works down its own list. */
export const wrong = (p: Puzzle, k: number): number =>
  ranking(context(p, Math.min(k, longest(p)))).indexOf(answer(p));

export const rivals = (p: Puzzle) => [
  { name: 'One-letter model', wrong: wrong(p, 1) },
  { name: 'Four-letter model', wrong: wrong(p, 4) },
  { name: 'Whole-line model', wrong: wrong(p, longest(p)) },
];

/**
 * A plain rule that uses context: uncover until one character has at least even odds, up to eight
 * characters. If that never happens, do not pay for context at all.
 */
export function sensibleLength(p: Puzzle): number {
  for (let k = 1; k <= Math.min(8, longest(p)); k++) {
    const n = counts(context(p, k));
    if (Math.max(...n) * 2 >= n.reduce((a, b) => a + b, 0)) return k;
  }
  return 1;
}

export const sensibleCost = (p: Puzzle): number => sensibleLength(p) - 1 + wrong(p, sensibleLength(p));

/** Spots where the last letter says little and a few more say much. */
function draw(rng: Rng, taken: Set<string>): Puzzle {
  for (;;) {
    const line = LINES[Math.floor(rng() * LINES.length)]!.slice(1);
    const p = { line, at: 1 + Math.floor(rng() * (line.length - 1)) };
    const key = context(p, 2) + answer(p);
    if (!taken.has(key) && wrong(p, 1) >= 5 && sensibleCost(p) <= 3) {
      taken.add(key);
      return p;
    }
  }
}

export function newGame(rng: Rng): Puzzle[][] {
  const taken = new Set<string>();
  return Array.from({ length: ROUNDS }, () => Array.from({ length: PER_ROUND }, () => draw(rng, taken)));
}

export const score = (cost: number): number => Math.max(0, MAX_SCORE - cost);

/** Three stars sit near the sensible rule, one star near the one-letter model. */
export function starCuts(puzzles: readonly Puzzle[]): [number, number, number] {
  const blind = puzzles.reduce((sum, p) => sum + wrong(p, 1), 0);
  const sensible = puzzles.reduce((sum, p) => sum + sensibleCost(p), 0);
  const at = (share: number) => Math.floor(sensible + share * (blind - sensible));
  return [at(0.35), at(0.65), Math.floor(1.35 * blind)];
}

export function stars(cost: number, puzzles: readonly Puzzle[]): number {
  const [three, two, one] = starCuts(puzzles);
  return cost <= three ? 3 : cost <= two ? 2 : cost <= one ? 1 : 0;
}
