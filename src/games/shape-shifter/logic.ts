/**
 * Shape Shifter: a strip of numbers is a photo that has lost its shape. The player chooses a shape for
 * `strip.reshape(...)` and an order for `.transpose(...)`. Both work exactly as in NumPy: `landing` is the
 * index arithmetic of the real functions. No DOM in this file.
 */
import { shuffle, type Rng } from '../../lib/nn/random';
import { COLOURS, CORNER, EDGE, SCENES, SYMBOLS, type Drawing } from './pictures';

export type RoundId = 'fold' | 'axes' | 'stack' | 'colour';
export const ROUNDS: readonly RoundId[] = ['fold', 'axes', 'stack', 'colour'];

/** How the camera walked over the photo while it wrote the strip. */
export type Written = 'rows' | 'columns' | 'photos' | 'colours-last' | 'colours-first';

/** What the dials say: strip.reshape(shape).transpose(order). */
export interface Setting { shape: number[]; order: number[] }

export interface Photo {
  round: RoundId;
  name: string;
  written: Written;
  strip: number[];
  /** The photo as the printer wants it: (rows, columns), (photos, rows, columns) or (rows, columns, 3). */
  shape: number[];
  numbers: number[];
  /** The one setting that brings the photo back. */
  answer: Setting;
  /** Places in the strip that hold the left edge. In colour, only its red numbers. */
  edge: number[];
  /** Places of the corner that starts each photo of a stack. */
  corners: number[];
}

export const product = (sizes: readonly number[]): number => sizes.reduce((a, b) => a * b, 1);
export const tuple = (sizes: readonly number[]): string => `(${sizes.join(', ')})`;
const same = (a: readonly number[], b: readonly number[]) => a.length === b.length && a.every((value, i) => value === b[i]);
const range = (length: number) => Array.from({ length }, (_, i) => i);

/* ---------- Reshape and transpose ---------- */

/** The shape after both operations: axis j of the result is the old axis order[j]. */
export const printShape = ({ shape, order }: Setting): number[] => order.map((axis) => shape[axis]!);

/** For every number of the result, in reading order: the place in the strip that it comes from. */
export function landing(setting: Setting): number[] {
  const { shape, order } = setting;
  // Reshape keeps the reading order, so one step along an axis skips all the numbers of the axes after it.
  const stride = shape.map((_, axis) => product(shape.slice(axis + 1)));
  let places = [0];
  for (const axis of order) places = places.flatMap((place) => range(shape[axis]!).map((i) => place + i * stride[axis]!));
  return places;
}

/** strip.reshape(shape).transpose(order), as a flat list in reading order. */
export const develop = (strip: readonly number[], setting: Setting): number[] => landing(setting).map((place) => strip[place]!);

export const isRight = (photo: Photo, setting: Setting): boolean =>
  same(printShape(setting), photo.shape) && same(develop(photo.strip, setting), photo.numbers);

/** The same calculation as NumPy code. */
export const code = ({ shape, order }: Setting): string =>
  `strip.reshape${tuple(shape)}${order.every((axis, i) => axis === i) ? '' : `.transpose${tuple(order)}`}`;

/* ---------- The dials ---------- */

const divisors = (count: number) => range(count - 1).map((i) => i + 2).filter((size) => count % size === 0);

/** The sizes a dial can show. An axis of size 1 would be no axis at all, so every size is at least 2. */
export function sizes(count: number, axes: number): number[] {
  if (axes === 1) return count >= 2 ? [count] : [];
  return divisors(count).filter((size) => sizes(count / size, axes - 1).length > 0);
}

export function allShapes(count: number, axes: number): number[][] {
  return axes === 1 ? [[count]] : sizes(count, axes).flatMap((size) => allShapes(count / size, axes - 1).map((rest) => [size, ...rest]));
}

/** The orders that the last dial offers. In colour these are the four that people try. */
export const ORDERS: Record<RoundId, readonly number[][]> = {
  fold: [[0, 1]],
  axes: [[0, 1], [1, 0]],
  stack: [[0, 1, 2]],
  colour: [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]],
};

/** The dials, the size that the player last chose on each, and the axes from the last one turned to the one turned longest ago. */
export interface Dials { shape: number[]; wanted: number[]; recent: number[] }
export const newDials = (shape: number[]): Dials => ({ shape, wanted: shape, recent: range(shape.length) });

/**
 * Turns one dial. Reshape cannot lose or invent numbers, so another dial has to follow: the one turned
 * longest ago. A dial in between moves only while its chosen size does not fit, and then goes back to it.
 */
export function turn(dials: Dials, axis: number, size: number): Dials {
  const count = product(dials.shape);
  const recent = [axis, ...dials.recent.filter((other) => other !== axis)];
  const wanted = dials.wanted.map((each, i) => (i === axis ? size : each));
  const shape = [...dials.shape];
  shape[axis] = size;
  const [, keeper, follower] = recent;
  if (follower === undefined) shape[keeper!] = count / size;
  else {
    const target = wanted[keeper!]!;
    const kept = sizes(count / size, 2).reduce((a, b) => (Math.abs(Math.log(b / target)) < Math.abs(Math.log(a / target)) ? b : a));
    shape[keeper!] = kept;
    shape[follower] = count / size / kept;
  }
  return { shape, wanted, recent };
}

/** Where the dials stand at first: a middling shape that gives nothing away, and no size in its right place. */
export function firstSetting(photo: Photo): Setting {
  const { shape } = photo.answer;
  const spread = (sizes: number[]) => Math.max(...sizes) / Math.min(...sizes);
  const [first] = allShapes(photo.strip.length, shape.length)
    .filter((sizes) => sizes.every((size, axis) => size !== shape[axis]) && !same([...sizes].sort(), [...shape].sort()))
    .sort((a, b) => spread(a) - spread(b));
  return { shape: first!, order: range(shape.length) };
}

/* ---------- The photos ---------- */

const pick = <T>(items: readonly T[], rng: Rng): T => items[Math.floor(rng() * items.length)]!;

/** A drawing as a photo of the wanted size: more sky, more ground below and at the sides, and the red edge. */
function expose({ rows }: Drawing, height: number, width: number, corner = false): number[][] {
  const extra = width - 1 - rows[0]!.length;
  const left = Math.floor(extra / 2);
  // A photo that is one row short loses a row of empty sky.
  const above = Math.ceil(((height - rows.length) * 2) / 3) || height - rows.length;
  return range(height).map((r) => {
    const row = rows[Math.min(rows.length - 1, Math.max(0, r - above))]!;
    return [corner && r === 0 ? CORNER : EDGE, ...range(width - 1).map((c) => row[Math.min(row.length - 1, Math.max(0, c - left))]!)];
  });
}

/**
 * Sizes that share their product with several others of a likely shape. Otherwise a player could skip the
 * strip and take the one shape that looks like a photo.
 */
const FLAT: readonly [number, number][] = [[9, 20], [10, 18], [12, 15], [15, 12], [10, 24], [12, 20], [15, 16], [16, 15], [12, 21], [14, 18], [8, 21], [12, 14], [14, 12]];
const STACKS: readonly [number, number, number][] = [[3, 8, 9], [3, 9, 8], [4, 6, 9], [3, 6, 12], [3, 8, 10], [3, 10, 8], [4, 6, 10], [5, 6, 8]];
const COLOUR: readonly [number, number][] = [[8, 15], [10, 12], [9, 12], [9, 16], [8, 18]];

/** The camera: walks over the photo in its own order and writes down one number after another. */
function write(photo: number[][][], written: Written): number[] {
  const strip: number[] = [];
  const [first] = photo;
  const heights = range(first!.length);
  const widths = range(first![0]!.length);
  if (written === 'columns') for (const c of widths) for (const r of heights) strip.push(first![r]![c]!);
  else if (written === 'colours-last') for (const r of heights) for (const c of widths) for (const colour of COLOURS[first![r]![c]!]!) strip.push(colour);
  else if (written === 'colours-first') for (const i of [0, 1, 2]) for (const r of heights) for (const c of widths) strip.push(COLOURS[first![r]![c]!]![i]!);
  else for (const page of photo) for (const row of page) strip.push(...row);
  return strip;
}

export function newPhoto(round: RoundId, written: Written, rng: Rng, used: readonly string[] = []): Photo {
  if (round === 'stack') {
    const [n, h, w] = pick(STACKS, rng);
    const chosen = shuffle([...SYMBOLS], rng).slice(0, n);
    const strip = write(chosen.map((drawing) => expose(drawing, h, w, true)), written);
    return {
      round, written, strip, shape: [n, h, w], numbers: strip,
      name: chosen.map((drawing) => drawing.name).join(', '),
      answer: { shape: [n, h, w], order: [0, 1, 2] },
      edge: range(n * h).map((row) => row * w),
      corners: range(n).map((i) => i * h * w),
    };
  }
  const drawing = pick(SCENES.filter(({ name }) => !used.includes(name)), rng);
  const [h, w] = pick(round === 'colour' ? COLOUR : FLAT, rng);
  const photo = expose(drawing, h, w);
  const strip = write([photo], written);
  const base = { round, written, name: drawing.name, strip, corners: [] };
  const rows = range(h);
  switch (written) {
    case 'columns':
      return { ...base, shape: [h, w], numbers: photo.flat(), answer: { shape: [w, h], order: [1, 0] }, edge: rows };
    case 'colours-last':
      return { ...base, shape: [h, w, 3], numbers: strip, answer: { shape: [h, w, 3], order: [0, 1, 2] }, edge: rows.map((r) => r * w * 3) };
    case 'colours-first':
      return { ...base, shape: [h, w, 3], numbers: write([photo], 'colours-last'), answer: { shape: [3, h, w], order: [1, 2, 0] }, edge: rows.map((r) => r * w) };
    default:
      return { ...base, shape: [h, w], numbers: photo.flat(), answer: { shape: [h, w], order: [0, 1] }, edge: rows.map((r) => r * w) };
  }
}

/** The four rounds of one game. At least one of rounds 2 and 4 needs the axes moved. */
export function newGame(rng: Rng): Round[] {
  const [columns, first] = pick([[true, true], [true, false], [false, true]], rng);
  const written: Record<RoundId, Written> = {
    fold: 'rows', axes: columns ? 'columns' : 'rows', stack: 'photos', colour: first ? 'colours-first' : 'colours-last',
  };
  const names: string[] = [];
  return ROUNDS.map((id) => {
    const photo = newPhoto(id, written[id], rng, names);
    names.push(photo.name);
    return { photo, sheets: [], done: false };
  });
}

/* ---------- Rounds and points ---------- */

export interface Round { photo: Photo; sheets: Setting[]; done: boolean }

export const SHEETS = 3;
/** Points for a photo that comes out on the first, second or third sheet. */
export const POINTS: readonly number[] = [100, 60, 30];
export const MAX_SCORE = POINTS[0]! * ROUNDS.length;

export const won = ({ photo, sheets }: Round): boolean => sheets.length > 0 && isRight(photo, sheets.at(-1)!);
export const points = (round: Round): number => (won(round) ? POINTS[round.sheets.length - 1]! : 0);
export const stars = (score: number): number => (score >= 340 ? 3 : score >= 220 ? 2 : score >= 100 ? 1 : 0);

/** Why a setting cannot be printed, or null. This costs no paper, because a real library refuses it too. */
export function refuse({ photo, sheets }: Round, setting: Setting): string | null {
  const out = printShape(setting);
  if (photo.round === 'colour' && out[2] !== 3) {
    return `The printer refuses ${tuple(out)}: the last axis has to hold 3 numbers, the red, green and blue of one pixel, and yours holds ${out[2]}. This mistake raises an error, so it costs no paper.`;
  }
  if (sheets.some((sheet) => same(sheet.shape, setting.shape) && same(sheet.order, setting.order))) {
    return 'You have developed this one already. The same numbers in the same shape give the same picture. Turn a dial first.';
  }
  return null;
}

/** Prints one sheet. The round ends when the photo is right or the paper runs out. */
export function print(round: Round, setting: Setting): void {
  if (round.done) throw new Error('This round is over.');
  if (refuse(round, setting)) throw new Error('This setting cannot be printed.');
  round.sheets.push({ shape: [...setting.shape], order: [...setting.order] });
  round.done = won(round) || round.sheets.length === SHEETS;
}

/* ---------- Words ---------- */

export const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

/** 0, 12, 24, ... in full when it is short, and with a gap in the middle when it is long. */
function list(places: readonly number[]): string {
  if (places.length > 2 && places.at(-1)! - places[0]! === places.length - 1) return `${places[0]} to ${places.at(-1)}, side by side`;
  return places.length <= 12 ? places.join(', ') : `${places.slice(0, 9).join(', ')} and so on, up to ${places.at(-1)}`;
}

/** What can be read off the strip. This is all that the player needs. */
export function evidence({ round, strip, edge, corners }: Photo): string {
  const all = `The strip holds ${strip.length} numbers, in places 0 to ${strip.length - 1}.`;
  if (round === 'stack') return `${all} The left edge is at ${list(edge)}. A blue corner starts each photo: ${list(corners)}.`;
  if (round === 'colour') return `${all} The edge is pure red, so its red numbers are 1. They are at ${list(edge)}.`;
  return `${all} The red edge is at ${list(edge)}.`;
}

export const TITLES: Record<RoundId, string> = { fold: 'one lost shape', axes: 'rows or columns', stack: 'a stack of photos', colour: 'red, green and blue' };
export const TASKS: Record<RoundId, string> = {
  fold: 'This camera wrote the photo row by row. How long is one row? The red edge is the first number of every row, so it tells you.',
  axes: 'This camera wrote either row by row or column by column, and nobody noted which. The red edge is a column of the photo. If it was written in one go, its numbers are neighbours in the strip. Below the dials you can now swap the axes after the fold.',
  stack: 'Several photos of the same size, one after the other, each written row by row. A stack needs a third axis in front: (photos, rows, columns).',
  colour: 'A colour photo has 3 numbers for each pixel: red, green and blue. Some cameras write the three of a pixel together. Others write all the reds, then all the greens, then all the blues. The printer wants (rows, columns, 3).',
};

export const orderName = (order: readonly number[]): string => ({
  '0,1': 'Keep the axes', '1,0': 'Swap the axes', '0,1,2': 'Keep the axes', '1,2,0': 'First axis to the end', '2,0,1': 'Last axis to the front', '2,1,0': 'Reverse all three',
})[order.join()]!;

/** What the sheet would be, in words. */
export function describe(round: RoundId, setting: Setting): string {
  const [a, b, c] = printShape(setting) as [number, number, number];
  if (round === 'stack') return `${plural(a, 'photo')}, each ${b} rows of ${c}`;
  return round === 'colour' && c !== 3 ? `${a} rows of ${b} pixels, with ${c} numbers each` : `${a} rows of ${b}${round === 'colour' ? ' pixels, with 3 numbers each' : ''}`;
}

/** The gap between two edges in the strip, or null when the edge was written in one piece. */
const gap = ({ edge }: Photo): number | null => (edge[1]! - edge[0]! === 1 ? null : edge[1]! - edge[0]!);

/** How a fold of `length` fits rows that are really `true` long. */
function misfit(length: number, real: number): string {
  if (length % real === 0) return `Each row of the fold holds ${plural(length / real, 'row')} of the photo, side by side.`;
  if (real % length === 0) return `Each row of the photo was cut into ${plural(real / length, 'piece')}.`;
  return `A fold of ${length} does not meet them, so the rows of the fold start in different columns of the photo, and the edge is torn apart.`;
}

/** What a sheet shows, and what that says about its shape and order. */
export function explainSheet({ photo }: Round, setting: Setting): string {
  const { round, shape, written, answer } = photo;
  const out = printShape(setting);
  const fold = setting.shape.at(-1)!;
  if (isRight(photo, setting)) return `${round === 'stack' ? 'There they are' : 'There it is'}: ${photo.name}. Every number is where the camera saw it.`;

  if (round === 'stack') {
    const [, h, w] = shape as [number, number, number];
    if (fold !== w) return `Rows first: a new edge comes every ${w} numbers, and you started a new row every ${fold}. ${misfit(fold, w)}`;
    const per = setting.shape[1]! * fold;
    return `The rows are right. But your photos hold ${setting.shape[1]} × ${fold} = ${per} numbers each, and a blue corner comes every ${h * w}. So the stack is cut in the wrong places.`;
  }

  // The whole photo is there, but lies on its side.
  if (isOnItsSide(photo, setting)) {
    return round === 'colour'
      ? 'The colours are right and nothing is torn, but the photo lies on its side: the red edge runs along the top. Rows and columns changed places as well. Only the colour axis should move.'
      : `Nothing is torn, but the photo lies on its side: the red edge runs along the top. The strip was folded in the right places. ${written === 'columns' ? 'Now the axes have to change places.' : 'It was written row by row, so the axes should stay as they are.'}`;
  }

  if (round === 'colour') {
    const step = colourStep(setting);
    const right = colourStep(answer);
    if (step !== right) {
      const took = step === 1 ? 'You took 3 neighbours in the strip as the red, green and blue of one pixel.' : `You took numbers that lie ${step} places apart as the red, green and blue of one pixel.`;
      return written === 'colours-first'
        ? `${took} But the edge's red numbers all lie in the first third of the strip. So the reds come first, then all the greens, then all the blues.`
        : `${took} But the edge's red numbers run through the whole strip, up to place ${photo.edge.at(-1)}. So the reds are not kept together: the 3 colours of a pixel are neighbours.`;
    }
    const wide = step === 1 ? setting.shape[1]! : fold;
    const turned = setting.order[0] === 2 ? ' Reversing all three axes also lays the photo on its side.' : '';
    return written === 'colours-first'
      ? `The three colours of a pixel fit together. But the edge comes every ${gap(photo)} numbers, and you folded after every ${wide}. ${misfit(wide, shape[1]!)}${turned}`
      : `The three colours of a pixel fit together. But the edge comes every ${gap(photo)} numbers, and your rows take ${wide} × 3 = ${wide * 3}. ${misfit(wide * 3, shape[1]! * 3)}`;
  }

  const silent = same(out, shape) ? `A sheet of ${tuple(out)} looks like the right size, and there was no error. Still, ` : '';
  const every = gap(photo);
  const text = every === null
    ? `the red edge is one piece of ${photo.edge.length} neighbours, and you folded the strip after every ${fold} numbers. Neighbours in the strip fill a row of the fold, so a whole column of the photo has to become one row first.`
    : `the red edge comes every ${every} numbers, and you folded the strip after every ${fold}. ${misfit(fold, every)}`;
  return silent ? silent + text : text[0]!.toUpperCase() + text.slice(1);
}

/** How far apart in the strip the red and the green of a pixel are taken from. */
const colourStep = (setting: Setting): number => {
  const [red, green] = landing(setting);
  return green! - red!;
};

/** Whether the sheet is the whole photo with rows and columns exchanged. */
export function isOnItsSide(photo: Photo, setting: Setting): boolean {
  const [a, b, c] = setting.order as [number, number, number?];
  return !isRight(photo, setting) && isRight(photo, { shape: setting.shape, order: c === undefined ? [b, a] : [b, a, c] });
}

/** What the round shows about reshape and transpose. */
export function explainRound(round: Round): string[] {
  const { photo } = round;
  const { strip, shape, answer, written } = photo;
  const count = strip.length;
  const opening = won(round)
    ? `The code was ${code(answer)}.`
    : `The paper has run out. ${photo.round === 'stack' ? 'The photos were' : 'The photo was'} ${photo.name}, and ${code(answer)} brings ${photo.round === 'stack' ? 'them' : 'it'} back.`;
  const [a, b, c] = shape as [number, number, number];
  switch (written) {
    case 'rows':
      return [
        `${opening} The red edge comes every ${b} numbers, so a row is ${b} long, and ${count} ÷ ${b} = ${a} rows.`,
        photo.round === 'fold'
          ? 'Reshape reads the numbers in the order they have and starts a new row whenever one is full. It never moves a number past another. That is why only one row length brings the photo back.'
          : 'This strip was written row by row, so the fold alone was enough. A swap would have laid the photo on its side.',
      ];
    case 'columns':
      return [
        `${opening} The ${a} numbers of the red edge are neighbours, so this strip was written column by column: ${count} ÷ ${a} = ${b} columns of ${a} numbers.`,
        `Reshape can only turn neighbours into rows. So each column becomes a row first, in a table of ${tuple([b, a])}, and the swap stands the rows up as columns. Asking for reshape${tuple([a, b])} at once gives the same shape and a scrambled photo, without any error.`,
      ];
    case 'photos':
      return [
        `${opening} The edge comes every ${c} numbers: rows of ${c}. A blue corner comes every ${b * c}: ${b * c} ÷ ${c} = ${b} rows in a photo. And ${count} ÷ ${b * c} = ${a} photos.`,
        'The last axis changes fastest as you walk along the strip, the first one slowest. Networks get their data in stacks like this. The first axis, which counts the photos, is called the batch axis.',
      ];
    case 'colours-last':
      return [
        `${opening} The edge's red numbers come every ${b * 3}: that is one row of ${b} pixels with 3 numbers each. So the colours of a pixel are neighbours, and the colour axis is already the last one.`,
        'Keras expects this order by default: rows, columns, colours. PyTorch expects the colours in front.',
      ];
    default:
      return [
        `${opening} The edge's red numbers come every ${b} and stop within the first third of the strip: all the reds, then all the greens, then all the blues. So the colour axis comes first, and it has to move to the end.`,
        `PyTorch expects this order: colours, rows, columns. Keras expects rows, columns, colours by default. Moving between them takes a transpose. reshape${tuple([a, b, 3])} gives the same shape, but it takes neighbours for the colours of one pixel and scrambles the photo in silence.`,
      ];
  }
}

export const TAKEAWAYS: readonly string[] = [
  'Reshape never changes the order of the numbers. It only decides where a new row, or a new photo, begins.',
  'Transpose swaps the axes. Use it when the numbers were written in another order than you want to read them.',
  'A right shape does not prove a right picture. Both mistakes run without an error, so look at one example after every reshape.',
];
