import { describe, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import {
  allShapes, code, develop, evidence, explainRound, explainSheet, firstSetting, isRight, landing, MAX_SCORE, newDials, newGame, newPhoto, ORDERS, points,
  print, printShape, product, refuse, ROUNDS, SHEETS, sizes, stars, turn, won,
  type Photo, type Round, type Setting, type Written,
} from './logic';
import { COLOURS, CORNER, EDGE, KEY, SCENES, SYMBOLS } from './pictures';

const SEEDS = Array.from({ length: 300 }, (_, i) => i);
const keep = (shape: number[]): Setting => ({ shape, order: shape.map((_, i) => i) });
const settings = ({ round, strip, answer }: Photo): Setting[] =>
  allShapes(strip.length, answer.shape.length).flatMap((shape) => ORDERS[round].map((order) => ({ shape, order: [...order] })));
const WRITTEN: [Photo['round'], Written][] = [['fold', 'rows'], ['axes', 'rows'], ['axes', 'columns'], ['stack', 'photos'], ['colour', 'colours-last'], ['colour', 'colours-first']];

describe('reshape and transpose', () => {
  // Expected values from NumPy 2.4.6: np.arange(n).reshape(shape).transpose(order).ravel()
  it.each<[number[], number[], number[]]>([
    [[2, 3], [0, 1], [0, 1, 2, 3, 4, 5]],
    [[2, 3], [1, 0], [0, 3, 1, 4, 2, 5]],
    [[2, 2, 3], [1, 2, 0], [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]],
    [[2, 2, 3], [2, 0, 1], [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]],
    [[2, 2, 3], [2, 1, 0], [0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11]],
  ])('%j then %j is what NumPy gives', (shape, order, expected) => {
    expect(landing({ shape, order })).toEqual(expected);
  });

  it('gives the shape and the code that go with it', () => {
    expect(printShape({ shape: [3, 8, 12], order: [1, 2, 0] })).toEqual([8, 12, 3]);
    expect(code({ shape: [3, 8, 12], order: [1, 2, 0] })).toBe('strip.reshape(3, 8, 12).transpose(1, 2, 0)');
    expect(code(keep([9, 12]))).toBe('strip.reshape(9, 12)');
  });

  it('reshape alone never changes the reading order', () => {
    for (const shape of allShapes(144, 3)) expect(develop([...Array(144).keys()], keep(shape))).toEqual([...Array(144).keys()]);
  });
});

describe('the photos', () => {
  it('are drawn on a full grid, without red or a corner of their own', () => {
    for (const [drawings, height, width] of [[SCENES, 9, 11], [SYMBOLS, 6, 7]] as const) {
      for (const { name, rows } of drawings) {
        expect(rows.length, name).toBe(height);
        for (const row of rows) {
          expect(row.length, `${name}: ${row.map((n) => KEY[n]).join('')}`).toBe(width);
          for (const value of row) expect(value >= 0 && value < Math.min(EDGE, CORNER)).toBe(true);
        }
      }
    }
    for (const { rows } of SCENES) expect(new Set(rows[0])).toEqual(new Set([0]));
    COLOURS.forEach((colour, key) => expect(colour.includes(1)).toBe(key === EDGE));
  });

  it.each(WRITTEN)('%s, written as %s: exactly one setting brings the photo back', (round, written) => {
    for (const seed of SEEDS.slice(0, 60)) {
      const photo = newPhoto(round, written, seeded(seed));
      expect(product(photo.shape)).toBe(photo.strip.length);
      expect(settings(photo).filter((setting) => isRight(photo, setting))).toEqual([photo.answer]);
    }
  });

  it.each(WRITTEN)('%s, written as %s: the edge and the corners are where the game says', (round, written) => {
    for (const seed of SEEDS.slice(0, 60)) {
      const { strip, edge, corners } = newPhoto(round, written, seeded(seed));
      const found = (value: number) => strip.flatMap((number, place) => (number === value ? [place] : []));
      if (round === 'colour') expect(found(1)).toEqual(edge);
      else {
        expect(found(CORNER)).toEqual(corners);
        expect([...found(EDGE), ...corners].sort((a, b) => a - b)).toEqual(edge);
      }
    }
  });

  it('a game always needs the axes moved at least once, and never shows a scene twice', () => {
    for (const seed of SEEDS) {
      const game = newGame(seeded(seed));
      expect(game.map(({ photo }) => photo.round)).toEqual(ROUNDS);
      expect(game.some(({ photo }) => photo.answer.order[0] !== 0)).toBe(true);
      expect(new Set(game.map(({ photo }) => photo.name)).size).toBe(4);
    }
  });
});

describe('the dials', () => {
  const start = (photo: Photo) => newDials(firstSetting(photo).shape);

  it('always multiply to the length of the strip, and the dial turned longest ago follows', () => {
    expect(turn(newDials([4, 27]), 1, 12).shape).toEqual([9, 12]);
    expect(turn({ ...newDials([4, 4, 9]), recent: [1, 0, 2] }, 2, 8).shape).toEqual([6, 3, 8]);
    for (const seed of SEEDS.slice(0, 40)) {
      const rng = seeded(seed);
      for (const { photo } of newGame(rng)) {
        let dials = start(photo);
        for (let i = 0; i < 30; i++) {
          const axis = Math.floor(rng() * dials.shape.length);
          const options = sizes(photo.strip.length, dials.shape.length);
          const size = oneOf(options, rng);
          dials = turn(dials, axis, size);
          expect(dials.shape[axis]).toBe(size);
          expect(product(dials.shape)).toBe(photo.strip.length);
          expect(dials.shape.every((each) => options.includes(each))).toBe(true);
        }
      }
    }
  });

  it('reach the answer one click at a time, whichever dial is set first', () => {
    for (const seed of SEEDS.slice(0, 100)) {
      for (const { photo } of newGame(seeded(seed))) {
        const { shape: answer } = photo.answer;
        const options = sizes(photo.strip.length, answer.length);
        for (const path of answer.length === 2 ? [[0], [1]] : [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]) {
          let dials = start(photo);
          for (const axis of path) {
            while (dials.shape[axis] !== answer[axis]) {
              dials = turn(dials, axis, options[options.indexOf(dials.shape[axis]!) + (dials.shape[axis]! < answer[axis]! ? 1 : -1)]!);
            }
          }
          expect(dials.shape).toEqual(answer);
        }
      }
    }
  });

  it('never start on the answer, nor with one of its sizes in place', () => {
    for (const seed of SEEDS) {
      for (const { photo } of newGame(seeded(seed))) {
        firstSetting(photo).shape.forEach((size, axis) => expect(size).not.toBe(photo.answer.shape[axis]));
      }
    }
  });
});

/* ---------- Who earns what ---------- */

type Player = (round: Round, rng: Rng) => Setting;
function scores(player: Player): number[] {
  return SEEDS.map((seed) => {
    const rng = seeded(seed);
    return newGame(rng).reduce((sum, round) => {
      while (!round.done) print(round, player(round, rng));
      return sum + points(round);
    }, 0);
  });
}
const share = (all: number[], least: number) => all.filter((score) => stars(score) >= least).length / all.length;
const oneOf = <T>(items: T[], rng: Rng) => items[Math.floor(rng() * items.length)]!;
const allowed = (round: Round) => settings(round.photo).filter((setting) => !refuse(round, setting));

/** Works only from what is written above the strip: its length, the places of the edge and of the corners. */
function reader({ photo: { round, strip, edge, corners } }: Round): Setting {
  const count = strip.length;
  const gap = edge[1]! - edge[0]!;
  if (round === 'stack') return keep([corners.length, corners[1]! / gap, gap]);
  if (round === 'colour') {
    return edge.at(-1)! < count / 3 ? { shape: [3, count / 3 / gap, gap], order: [1, 2, 0] } : keep([count / gap, gap / 3, 3]);
  }
  return gap === 1 ? { shape: [count / edge.length, edge.length], order: [1, 0] } : keep([count / gap, gap]);
}

describe('stars', () => {
  it('a player who reads the strip develops every photo on the first sheet', () => {
    expect(new Set(scores(reader))).toEqual(new Set([MAX_SCORE]));
  });

  it('one slip still gives three stars, a second sheet in every round gives two', () => {
    expect(stars(360)).toBe(3);
    expect(stars(240)).toBe(2);
  });

  it('a player who guesses rarely gets a single star, and never two', () => {
    const all = scores((round, rng) => oneOf(allowed(round), rng));
    expect(share(all, 1)).toBeLessThan(0.25);
    expect(share(all, 2)).toBeLessThan(0.02);
  });

  it('nor does one who only tries shapes that look like a photo', () => {
    const all = scores((round, rng) => {
      const near = allowed(round).filter((setting) => {
        const [h, w] = round.photo.round === 'stack' ? printShape(setting).slice(1) : printShape(setting);
        return w! / h! >= 1 && w! / h! <= 2.5;
      });
      return oneOf(near.length ? near : allowed(round), rng);
    });
    expect(share(all, 2)).toBeLessThan(0.1);
    expect(share(all, 3)).toBe(0);
  });

  it('knowing the size of the photo and asking for it at once, without a swap, almost never gives three', () => {
    // The mistake that the game is about: the shape is right, so the picture must be right.
    const all = scores((round, rng) => {
      const wanted = keep(round.photo.shape);
      return refuse(round, wanted) ? oneOf(allowed(round), rng) : wanted;
    });
    expect(share(all, 3)).toBeLessThan(0.02);
  });
});

describe('a round', () => {
  const round = (written: Written, id: Photo['round'], seed = 5): Round => ({ photo: newPhoto(id, written, seeded(seed)), sheets: [], done: false });

  it('ends with the photo or with the third sheet, and pays less for each sheet', () => {
    const quick = round('rows', 'fold');
    print(quick, quick.photo.answer);
    expect([quick.done, won(quick), points(quick)]).toEqual([true, true, 100]);
    const lost = round('rows', 'fold');
    for (const setting of settings(lost.photo).filter((each) => !isRight(lost.photo, each)).slice(0, SHEETS)) print(lost, setting);
    expect([lost.done, won(lost), points(lost)]).toEqual([true, false, 0]);
    expect(() => print(lost, lost.photo.answer)).toThrow(/over/);
  });

  it('refuses for free what a library refuses, and a sheet that is already there', () => {
    const colour = round('colours-first', 'colour');
    expect(refuse(colour, keep(colour.photo.answer.shape))).toMatch(/last axis has to hold 3/);
    const [h, w] = colour.photo.shape;
    expect(refuse(colour, keep([h!, w!, 3]))).toBeNull();
    print(colour, keep([h!, w!, 3]));
    expect(refuse(colour, keep([h!, w!, 3]))).toMatch(/already/);
  });

  it('names the mistake that was made', () => {
    const columns = round('columns', 'axes');
    const [h, w] = columns.photo.shape as [number, number];
    expect(explainSheet(columns, keep([h, w]))).toMatch(/looks like the right size, and there was no error.*neighbours/);
    expect(explainSheet(columns, keep([w, h]))).toMatch(/on its side.*have to change places/);
    const rows = round('rows', 'axes');
    expect(explainSheet(rows, { ...rows.photo.answer, order: [1, 0] })).toMatch(/on its side.*should stay as they are/);
    const [rh, rw] = rows.photo.shape as [number, number];
    expect(explainSheet(rows, keep([rh / 2, rw * 2].every(Number.isInteger) ? [rh / 2, rw * 2] : [rh * 2, rw / 2]))).toMatch(/2 rows of the photo, side by side|cut into 2 pieces/);

    const stack = round('photos', 'stack');
    const [n, sh, sw] = stack.photo.shape as [number, number, number];
    expect(explainSheet(stack, keep([sh, n, sw]))).toMatch(/The rows are right.*blue corner comes every/);
    expect(explainSheet(stack, keep([n, sw, sh]))).toMatch(/Rows first/);

    const first = round('colours-first', 'colour');
    const [ch, cw] = first.photo.shape as [number, number];
    expect(explainSheet(first, keep([ch, cw, 3]))).toMatch(/3 neighbours.*reds come first/);
    expect(explainSheet(first, { shape: [3, ch, cw], order: [2, 1, 0] })).toMatch(/on its side/);
    expect(explainSheet(first, { shape: [3, cw, ch], order: [1, 2, 0] })).toMatch(/fit together/);
    const last = round('colours-last', 'colour');
    expect(explainSheet(last, { shape: [3, ...last.photo.shape.slice(0, 2)], order: [1, 2, 0] })).toMatch(/places apart.*neighbours/);
    expect(explainSheet(last, keep([cw, ch, 3]))).toMatch(/fit together/);
  });

  it('every message it can give is complete', () => {
    for (const [id, written] of WRITTEN) {
      const played = round(written, id, 11);
      const texts = [evidence(played.photo), ...explainRound(played), ...settings(played.photo).filter((each) => !refuse(played, each)).map((each) => explainSheet(played, each))];
      print(played, played.photo.answer);
      texts.push(...explainRound(played));
      for (const text of texts) expect(text).not.toMatch(/undefined|NaN|null|Infinity|\d\.\d{3}|!/);
    }
  });
});
