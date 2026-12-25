/** Filter Finder: the sums of a 3 by 3 convolution over a scene of ink (1) and paper (0). No DOM. */
import { shuffle, type Rng } from '../../lib/nn/random';

export const SIZE = 15;
export const OUT = SIZE - 2;
export const POINTS = 100;
export const MAX_SCORE = 3 * POINTS;

export type Weight = -1 | 0 | 1;
export interface Kind { name: string; cells: number[] }
export interface Round {
  target: Kind;
  decoys: Kind[];
  /** A place glows when its sum reaches this: the number of ink cells of the target. */
  bar: number;
  scene: number[];
  /** Places of the feature map (row * OUT + column) where a target sits. */
  targets: number[];
}

const kind = (name: string, rows: string): Kind => ({ name, cells: [...rows.replaceAll(' ', '')].map((c) => (c === '#' ? 1 : 0)) });

const BLOCK = kind('block', '### ### ###');
const PLANS = [
  { target: kind('upright bar', '.#. .#. .#.'), decoys: [kind('plus', '.#. ### .#.'), BLOCK] },
  { target: kind('corner', '#.. #.. ###'), decoys: [kind('cup', '#.# #.# ###'), BLOCK] },
  { target: kind('slash', '..# .#. #..'), decoys: [kind('cross', '#.# .#. #.#'), BLOCK] },
];

/** Three targets and four decoys in seven of nine slots, each moved by up to one cell. */
export function newGame(rng: Rng): Round[] {
  return PLANS.map(({ target, decoys }) => {
    const slots = shuffle([0, 1, 2, 3, 4, 5, 6, 7, 8], rng);
    const stamps = [target, target, target, decoys[0]!, decoys[0]!, decoys[1]!, decoys[1]!];
    const scene = new Array<number>(SIZE * SIZE).fill(0);
    const targets: number[] = [];
    stamps.forEach((stamp, i) => {
      const slot = slots[i]!;
      const row = 5 * Math.floor(slot / 3) + Math.floor(rng() * 2);
      const column = 5 * (slot % 3) + Math.floor(rng() * 2);
      stamp.cells.forEach((ink, j) => {
        scene[(row + Math.floor(j / 3)) * SIZE + column + (j % 3)] = ink;
      });
      if (stamp === target) targets.push(row * OUT + column);
    });
    return { target, decoys, bar: target.cells.filter(Boolean).length, scene, targets: targets.sort((a, b) => a - b) };
  });
}

/** The feature map: at every place, a dot product of the filter and the patch under it. */
export function featureMap(filter: readonly Weight[], scene: readonly number[]): number[] {
  return Array.from({ length: OUT * OUT }, (_, place) => {
    const row = Math.floor(place / OUT);
    const column = place % OUT;
    return filter.reduce<number>((sum, weight, j) => sum + weight * scene[(row + Math.floor(j / 3)) * SIZE + column + (j % 3)]!, 0);
  });
}

export interface Verdict { lit: number[]; found: number; missed: number; wrong: number; perfect: boolean; points: number }

export function judge(filter: readonly Weight[], round: Round): Verdict {
  const lit = featureMap(filter, round.scene).flatMap((value, place) => (value >= round.bar ? [place] : []));
  const found = lit.filter((place) => round.targets.includes(place)).length;
  const missed = round.targets.length - found;
  const wrong = lit.length - found;
  const perfect = missed === 0 && wrong === 0;
  const points = perfect ? POINTS : Math.max(0, Math.min(50, 10 * found - 10 * wrong));
  return { lit, found, missed, wrong, perfect, points };
}

/** One star for each round solved without a miss or a false glow. */
export const stars = (verdicts: readonly Verdict[]): number => verdicts.filter((v) => v.perfect).length;

/** + on the ink of the target and − everywhere else. It finds the target and nothing more. */
export const exactFilter = (round: Round): Weight[] => round.target.cells.map((ink) => (ink ? 1 : -1));
