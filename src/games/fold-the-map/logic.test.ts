import { describe, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import {
  area, beyond, budget, compass, countRight, crossed, cut, ends, explainPress, explainRound, facing, FEWEST, FLAT, flip, foldThrough, formula, HEIGHT,
  levelLine, makePuzzle, MAPS, MAX_SCORE, MIDDLE, NEW_FOLD, newRound, parameters, pieces, points, press, reach, relu, SHEET, show, snap, solve, stars,
  task, title, whereabouts, WIDTH, won,
  type Fold, type Marker, type Point, type Puzzle, type Round,
} from './logic';

const SEEDS = Array.from({ length: 60 }, (_, i) => i);
const sorts = (folds: Fold[], { markers }: Puzzle) => countRight(solve(folds, markers), markers) === markers.length;
/** Any fold whose crease comes near the markers. */
const anyFold = (rng: Rng): Fold => snap(180 * rng(), -3.5 + 7 * rng(), rng() < 0.5 ? 1 : -1);
const pointOn = (rng: Rng): Point => ({ x: WIDTH * rng(), y: HEIGHT * rng() });

describe('a fold is a ReLU unit', () => {
  it('gives 0 on the flat side and one more for every square up the slope', () => {
    const fold: Fold = { turn: 0, shift: 1, side: 1 };
    expect(relu(fold, { x: 3, y: 2 })).toBe(0);
    expect(relu(fold, { x: 6, y: 2 })).toBeCloseTo(0);
    expect(relu(fold, { x: 8.5, y: 7 })).toBeCloseTo(2.5);
    expect(relu(flip(fold), { x: 8.5, y: 7 })).toBe(0);
    expect(relu(flip(fold), { x: 3, y: 2 })).toBeCloseTo(3);
  });

  it('is max(0, w · p + b) with weights of length 1, and flipping turns the sign of all three', () => {
    const rng = seeded(1);
    for (let n = 0; n < 200; n++) {
      const fold = anyFold(rng);
      const w = facing(fold);
      const b = beyond(fold, { x: 0, y: 0 });
      const p = pointOn(rng);
      expect(Math.hypot(w.x, w.y)).toBeCloseTo(1);
      expect(relu(fold, p)).toBeCloseTo(Math.max(0, w.x * p.x + w.y * p.y + b));
      expect(beyond(flip(fold), p)).toBeCloseTo(-beyond(fold, p));
    }
  });

  it('runs through the two points that the player drew, with the slope on the right of the stroke', () => {
    const rng = seeded(2);
    for (let n = 0; n < 300; n++) {
      const [a, b] = [pointOn(rng), pointOn(rng)];
      if (Math.hypot(a.x - b.x, a.y - b.y) < 2) continue;
      const fold = foldThrough(a, b, 1);
      expect(fold.turn).toBeGreaterThanOrEqual(0);
      expect(fold.turn).toBeLessThan(180);
      // Rounded to the steps of the sliders, so not exactly.
      for (const p of [a, b]) expect(Math.abs(beyond(fold, p))).toBeLessThan(0.36);
      const right = { x: (a.x + b.x) / 2 - (b.y - a.y), y: (a.y + b.y) / 2 + (b.x - a.x) };
      expect(beyond(fold, right)).toBeGreaterThan(0);
      expect(beyond(foldThrough(a, b, -1), right)).toBeLessThan(0);
    }
  });

  it('reaches the edge of the sheet at both ends, or misses it', () => {
    const rng = seeded(3);
    for (let n = 0; n < 300; n++) {
      const fold = snap(180 * rng(), 12 * rng() - 6, 1);
      const both = ends(fold);
      if (!both) {
        const sides = SHEET.map((p) => beyond(fold, p) > 0);
        expect(new Set(sides).size).toBe(1);
        continue;
      }
      for (const p of both) {
        expect(beyond(fold, p)).toBeCloseTo(0);
        expect(Math.min(Math.abs(p.x), Math.abs(p.x - WIDTH), Math.abs(p.y), Math.abs(p.y - HEIGHT))).toBeLessThan(1e-9);
      }
    }
  });
});

describe('the output layer', () => {
  it('is height = bias + weight × unit, added up over the units', () => {
    const { markers, answer } = makePuzzle('ring', seeded(1));
    const sheet = solve(answer, markers);
    const p = { x: 7.3, y: 2.2 };
    expect(sheet.height(p)).toBeCloseTo(sheet.bias + answer.reduce((sum, fold, j) => sum + sheet.weights[j]! * relu(fold, p), 0));
    expect(Math.max(...markers.map(({ at }) => Math.abs(sheet.height(at))))).toBeCloseTo(1);
  });

  it('finds weights that sort the markers whenever there are some', () => {
    const rng = seeded(5);
    let tried = 0;
    for (let n = 0; n < 900; n++) {
      const folds = Array.from({ length: 1 + (n % 3) }, () => anyFold(rng));
      const weights = folds.map(() => (rng() < 0.5 ? -1 : 1) * (0.3 + 1.7 * rng()));
      const bias = 2 * rng() - 1;
      const markers: Marker[] = [];
      while (markers.length < 14) {
        const at = pointOn(rng);
        const height = folds.reduce((sum, fold, j) => sum + weights[j]! * relu(fold, at), bias);
        if (Math.abs(height) > 0.25) markers.push({ at, kind: height > 0 ? 'tent' : 'boat', group: 0 });
      }
      if (new Set(markers.map(({ kind }) => kind)).size < 2) continue;
      tried++;
      expect(countRight(solve(folds, markers), markers)).toBe(14);
    }
    expect(tried).toBeGreaterThan(300);
  });

  it('draws the coast of a single fold as a straight line beside its crease', () => {
    for (const seed of SEEDS.slice(0, 20)) {
      const { markers, answer } = makePuzzle('shore', seeded(seed));
      const [fold] = answer as [Fold];
      const sheet = solve([fold], markers);
      const coast = pieces([fold]).map((shape) => levelLine(shape, sheet.height)).filter((line) => line !== null);
      expect(coast).toHaveLength(1);
      const [a, b] = coast[0]!;
      expect(beyond(fold, a)).toBeCloseTo(beyond(fold, b), 6);
      expect(beyond(fold, a)).toBeGreaterThan(0);
    }
  });

  it('leaves the sheet flat when no marker feels the fold', () => {
    const { markers } = makePuzzle('corners', seeded(1));
    expect(solve([snap(0, 5, 1)], markers).weights).toEqual([0]);
  });

  it('counts parameters like a network with 2 inputs and 1 output', () => {
    expect([1, 2, 3].map(parameters)).toEqual([5, 9, 13]);
  });
});

describe('the maps need exactly the folds that the player gets', () => {
  it('can always be sorted by the shown answer, also when it is placed carelessly', () => {
    for (const id of MAPS) {
      let careless = 0;
      for (const seed of SEEDS) {
        const rng = seeded(seed);
        const puzzle = makePuzzle(id, rng);
        expect(puzzle.answer).toHaveLength(FEWEST[id]);
        expect(sorts(puzzle.answer, puzzle)).toBe(true);
        const off = puzzle.answer.map(({ turn, shift, side }) => snap(turn + 20 * rng() - 10, shift + 0.7 * rng() - 0.35, side));
        if (sorts(off, puzzle)) careless++;
        for (const { at } of puzzle.markers) {
          expect(Math.min(at.x, WIDTH - at.x, at.y, HEIGHT - at.y)).toBeGreaterThan(0.4);
        }
      }
      expect(careless / SEEDS.length).toBeGreaterThan(0.95);
    }
  });

  it('corners: the lines between equal corners cross, so no straight line parts them', () => {
    const mean = ({ markers }: Puzzle, group: number) => {
      const own = markers.filter((marker) => marker.group === group);
      return { x: own.reduce((sum, { at }) => sum + at.x, 0) / own.length, y: own.reduce((sum, { at }) => sum + at.y, 0) / own.length };
    };
    for (const seed of SEEDS) {
      const puzzle = makePuzzle('corners', seeded(seed));
      const [a, b, c, d] = [0, 1, 2, 3].map((group) => mean(puzzle, group)) as [Point, Point, Point, Point];
      const side = (p: Point, q: Point, r: Point) => Math.sign((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x));
      expect(side(a, c, b)).not.toBe(side(a, c, d));
      expect(side(b, d, a)).not.toBe(side(b, d, c));
    }
  });

  it('stripes: the colour changes three times on a straight line, and two units change sign at most twice', () => {
    for (const seed of SEEDS) {
      const { markers } = makePuzzle('stripes', seeded(seed));
      const row = [1, 4, 7, 10].map((i) => markers[i]!);
      expect(new Set(row.map(({ kind }, i) => (kind === 'tent') === (i % 2 === 0))).size).toBe(1);
      const [a, , , d] = row as [Marker, Marker, Marker, Marker];
      for (const { at } of row) expect((d.at.x - a.at.x) * (at.y - a.at.y) - (d.at.y - a.at.y) * (at.x - a.at.x)).toBeCloseTo(0);
    }
    const rng = seeded(7);
    for (let n = 0; n < 4000; n++) {
      const units = [0, 1].map(() => ({ at: rng(), side: rng() < 0.5 ? 1 : -1, weight: 2 * rng() - 1 }));
      const bias = rng() - 0.5;
      const signs = Array.from({ length: 101 }, (_, i) => units.reduce((sum, u) => sum + u.weight * Math.max(0, u.side * (i / 100 - u.at)), bias) >= 0);
      expect(signs.filter((s, i) => i > 0 && s !== signs[i - 1]).length).toBeLessThanOrEqual(2);
    }
  });

  it('a long search with one fold fewer never sorts a map', () => {
    // The two tests above already prove it for corners and stripes, so the ring gets the longest search.
    for (const [id, tries] of [['corners', 200], ['stripes', 200], ['ring', 1200]] as const) {
      for (const seed of SEEDS.slice(0, 3)) {
        const rng = seeded(seed);
        const puzzle = makePuzzle(id, rng);
        let best: Fold[] = [];
        let most = 0;
        for (let n = 0; n < tries; n++) {
          // Two of three tries start from the best folds so far.
          const folds = best.length && n % 3
            ? best.map(({ turn, shift, side }) => snap(turn + 20 * rng() - 10, shift + rng() - 0.5, rng() < 0.1 ? (side === 1 ? -1 : 1) : side))
            : Array.from({ length: FEWEST[id] - 1 }, () => anyFold(rng));
          const right = countRight(solve(folds, puzzle.markers), puzzle.markers);
          if (right >= most) [most, best] = [right, folds];
        }
        expect(most).toBeLessThan(puzzle.markers.length);
      }
    }
  }, 60_000);

  it('ring: every gap is narrower than the group inside, so two nearly parallel folds cannot lead a strip of ground out', () => {
    for (let seed = 0; seed < 500; seed++) {
      const { markers } = makePuzzle('ring', seeded(seed));
      const [inside, around] = [0, 1].map((group) => markers.filter((marker) => marker.group === group).map(({ at }) => at)) as [Point[], Point[]];
      const gap = Math.max(...around.map((p, i) => {
        const q = around[(i + 1) % around.length]!;
        return Math.hypot(p.x - q.x, p.y - q.y);
      }));
      const width = Math.min(...Array.from({ length: 60 }, (_, i) => {
        const across = inside.map((p) => p.x * Math.cos((i * Math.PI) / 60) + p.y * Math.sin((i * Math.PI) / 60));
        return Math.max(...across) - Math.min(...across);
      }));
      expect(gap).toBeLessThan(width);
    }
  });

  it('corners: creases that cross in the middle fail, whatever way they slope', () => {
    for (const seed of SEEDS) {
      const puzzle = makePuzzle('corners', seeded(seed));
      for (const [a, b] of [[1, 1], [1, -1], [-1, 1], [-1, -1]] as const) {
        const cross: Fold[] = [{ turn: 0, shift: 0, side: a }, { turn: 90, shift: 0, side: b }];
        expect(sorts(cross, puzzle)).toBe(false);
      }
    }
  });
});

/* ---------- Players ---------- */

type Player = (round: Round, rng: Rng) => [index: number, fold: Fold];
/** The next free fold, or any of them once all are on the sheet. */
const nextFold = (round: Round, rng: Rng) => (round.folds.length < FEWEST[round.puzzle.id] ? round.folds.length : Math.floor(rng() * round.folds.length));

/** Plays all maps for many seeds and counts how often each number of stars was reached. */
function starCounts(player: Player): number[] {
  const counts = [0, 0, 0, 0];
  for (const seed of SEEDS) {
    const rng = seeded(seed);
    let total = 0;
    for (const id of MAPS) {
      const round = newRound(id, rng);
      while (!round.done) press(round, ...player(round, rng));
      total += points(round);
    }
    counts[stars(total)]!++;
  }
  return counts.map((count) => count / SEEDS.length);
}

/** A clumsy hand: up to 8 degrees and a quarter of a square off. */
const clumsy = ({ turn, shift, side }: Fold, rng: Rng) => snap(turn + 16 * rng() - 8, shift + 0.5 * rng() - 0.25, side);
const middleOf = (markers: Marker[]): Point => ({ x: markers.reduce((s, m) => s + m.at.x, 0) / markers.length, y: markers.reduce((s, m) => s + m.at.y, 0) / markers.length });
/** A crease across the arrow from p to q, `share` of the way along it, sloping towards q. */
const across = (p: Point, q: Point, share: number): Fold => {
  const angle = Math.atan2(q.y - p.y, q.x - p.x);
  const on = { x: p.x + share * (q.x - p.x), y: p.y + share * (q.y - p.y) };
  return foldThrough(on, { x: on.x + Math.sin(angle), y: on.y - Math.cos(angle) }, 1);
};

describe('the game cannot be won without its idea', () => {
  it('folds in random places rarely earn more than one star', () => {
    const [, , two, three] = starCounts((round, rng) => [nextFold(round, rng), anyFold(rng)]);
    expect(three).toBe(0);
    expect(two).toBeLessThan(0.1);
  });

  it('nor does trying small changes and keeping what helps', () => {
    const kept = new WeakMap<Round, { right: number; folds: Fold[] }>();
    const [, , two, three] = starCounts((round, rng) => {
      if (round.folds.length < FEWEST[round.puzzle.id]) return [round.folds.length, anyFold(rng)];
      const right = countRight(round.sheet, round.puzzle.markers);
      const best = kept.get(round);
      if (!best || right >= best.right) kept.set(round, { right, folds: [...round.folds] });
      const index = best && right < best.right ? round.presses.at(-1)!.index : nextFold(round, rng);
      const { turn, shift, side } = kept.get(round)!.folds[index]!;
      return [index, snap(turn + 60 * rng() - 30, shift + 3 * rng() - 1.5, rng() < 0.2 ? (side === 1 ? -1 : 1) : side)];
    });
    expect(three).toBe(0);
    expect(two).toBeLessThan(0.1);
  });

  it('nor does somebody who believes in one good line', () => {
    const [, , two, three] = starCounts((round) => {
      const [tents, boats] = (['tent', 'boat'] as const).map((kind) => middleOf(round.puzzle.markers.filter((marker) => marker.kind === kind)));
      return [0, across(tents!, boats!, 0.3 + 0.1 * round.presses.length)];
    });
    expect(three! + two!).toBe(0);
  });

  it('nor a border drawn between two groups at a time, as if folds were fences', () => {
    const [, , two, three] = starCounts((round, rng) => {
      const { markers } = round.puzzle;
      const from = markers[Math.floor(rng() * markers.length)]!;
      const others = markers.filter(({ kind }) => kind !== from.kind);
      const to = others[Math.floor(rng() * others.length)]!;
      const [p, q] = [from, to].map(({ group }) => middleOf(markers.filter((marker) => marker.group === group)));
      return [nextFold(round, rng), across(p!, q!, 0.5)];
    });
    expect(three).toBe(0);
    expect(two).toBeLessThan(0.1);
  });

  it('pressing the button again and again earns nothing', () => {
    const [none] = starCounts((round) => [Math.min(round.folds.length, FEWEST[round.puzzle.id] - 1), NEW_FOLD]);
    expect(none).toBe(1);
  });

  it('but a player who asks where the ground has to bend gets three stars, even with a clumsy hand', () => {
    // Only what can be seen on the map: the groups of markers and their colours.
    const plan = ({ id, markers }: Puzzle): Fold[] => {
      const group = (n: number) => middleOf(markers.filter((marker) => marker.group === n));
      if (id === 'shore') return [across(group(0), group(1), 0.5)];
      // Two corners share the ground in the middle, the other two are bent away from it.
      if (id === 'corners') return [1, 3].map((n) => ({ ...foldThrough(group(0), group(2), 1), n })).map(({ n, ...line }) => {
        const outward = beyond(line, group(n)) > 0 ? line : flip(line);
        return snap(outward.turn, outward.shift + 0.45 * beyond(outward, group(n)) * outward.side, outward.side);
      });
      // One bend between each stripe and the next.
      if (id === 'stripes') return [0, 1, 2].map((n) => across(group(n), group(n + 1), 0.4));
      // Three bends around the middle, all sloping away from it.
      const middle = group(0);
      return [90, 210, 330].map((angle) => {
        const out = (angle * Math.PI) / 180;
        return across(middle, { x: middle.x + Math.cos(out), y: middle.y + Math.sin(out) }, 0.9);
      });
    };
    const [, , , three] = starCounts((round, rng) => {
      const index = round.presses.length % FEWEST[round.puzzle.id];
      return [index, clumsy(plan(round.puzzle)[index]!, rng)];
    });
    expect(three).toBeGreaterThan(0.95);
  });
});

describe('a round', () => {
  it('ends when every marker is right, or when the presses are used up, and then takes no more', () => {
    const round = newRound('corners', seeded(3));
    round.puzzle.answer.forEach((fold, i) => press(round, i, fold));
    expect(won(round) && round.done).toBe(true);
    expect(points(round)).toBe(100);
    expect(() => press(round, 0, NEW_FOLD)).toThrow(/over/);
    const lost = newRound('ring', seeded(3));
    expect(() => press(lost, 1, NEW_FOLD)).toThrow(/no fold 2/);
    while (!lost.done) press(lost, 0, NEW_FOLD);
    expect(lost.presses).toHaveLength(budget(lost));
    expect(won(lost)).toBe(false);
    expect(points(lost)).toBeLessThanOrEqual(20);
  });

  it('takes 15 points for every press too many', () => {
    const round = newRound('shore', seeded(4));
    const [fold] = round.puzzle.answer as [Fold];
    press(round, 0, NEW_FOLD);
    press(round, 0, fold);
    expect(points(round)).toBe(85);
  });

  it('gives three stars for a perfect score and none for nothing', () => {
    expect(stars(MAX_SCORE)).toBe(3);
    expect(stars(0)).toBe(0);
  });

  it('names what is wrong with a fold that does not help', () => {
    const verdict = (...folds: Fold[]) => {
      const round = newRound('ring', seeded(6));
      return folds.map((fold, i) => press(round, i, fold)).at(-1)!.verdict;
    };
    expect(verdict(snap(0, 5, 1))).toBe('dead');
    expect(verdict(snap(0, -5, 1))).toBe('straight');
    expect(verdict(snap(0, 1, 1), snap(3, 1.2, 1))).toBe('double');
  });
});

describe('the drawing', () => {
  it('cuts the sheet into flat pieces that cover it once', () => {
    const rng = seeded(8);
    for (let n = 0; n < 200; n++) {
      const folds = Array.from({ length: n % 7 }, () => anyFold(rng));
      const weights = folds.map(() => 2 * rng() - 1);
      const height = (p: Point) => folds.reduce((sum, fold, j) => sum + weights[j]! * relu(fold, p), 0);
      const all = pieces(folds, { x: Math.cos(n), y: Math.sin(n) });
      expect(all.reduce((sum, shape) => sum + area(shape), 0)).toBeCloseTo(WIDTH * HEIGHT, 3);
      for (const shape of all) {
        // Flat: the middle of any two corners lies at the mean of their heights.
        for (const [p, q] of [[shape[0]!, shape[1]!], [shape[0]!, shape[2]!]] as const) {
          expect(height({ x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 })).toBeCloseTo((height(p) + height(q)) / 2, 6);
        }
      }
    }
  });

  it('puts far pieces before near ones', () => {
    const fold: Fold = { turn: 90, shift: 0, side: 1 };
    const [far, near] = pieces([fold], { x: 0, y: -1 }) as [Point[], Point[]];
    expect(Math.max(...far.map(({ y }) => y))).toBeCloseTo(MIDDLE.y);
    expect(Math.min(...near.map(({ y }) => y))).toBeCloseTo(MIDDLE.y);
  });

  it('keeps the part of a shape above a level, and finds the line where they meet', () => {
    const right = (p: Point) => p.x - 6;
    expect(area(cut(SHEET, right))).toBeCloseTo(4 * HEIGHT);
    expect(levelLine(SHEET, right)!.map(({ x }) => x)).toEqual([6, 6]);
    expect(cut(SHEET, () => -1)).toEqual([]);
    expect(levelLine(SHEET, () => 1)).toBeNull();
    expect(reach(FLAT)).toBe(1);
  });
});

describe('the words', () => {
  it('explain every press and every round in full sentences', () => {
    for (const seed of SEEDS) {
      const rng = seeded(seed);
      for (const id of MAPS) {
        const round = newRound(id, rng);
        expect(title(round.puzzle) + task(round.puzzle)).not.toMatch(/undefined/);
        while (!round.done) {
          const text = explainPress(round, press(round, nextFold(round, rng), anyFold(rng)));
          expect(text).toMatch(/[.?]$/);
          expect(text).not.toMatch(/undefined|NaN|Infinity|\b1 (?:tents|boats|folds)|\. {2}| {2}/);
        }
        const all = [...explainRound(round), formula(round.sheet)];
        for (const text of all) expect(text).not.toMatch(/undefined|NaN|Infinity|1 presses/);
      }
    }
  });

  it('count the wrong markers correctly', () => {
    for (const seed of SEEDS) {
      const rng = seeded(seed);
      const round = newRound('corners', rng);
      const made = press(round, 0, anyFold(rng));
      const text = explainPress(round, made);
      const wrong = [...text.matchAll(/(\d+) (?:tent|boat)s?\b/g)].reduce((sum, [, n]) => sum + Number(n), 0);
      expect(wrong).toBe(round.puzzle.markers.length - made.right);
    }
  });

  it('say why two crossing folds cannot sort four corners', () => {
    const round = newRound('corners', seeded(1));
    press(round, 0, { turn: 0, shift: 0, side: 1 });
    expect(explainPress(round, press(round, 1, { turn: 90, shift: 0, side: 1 }))).toMatch(/creases cross between the four corners/);
  });

  it('say so only when no output weights at all could sort the corners', () => {
    const rng = seeded(9);
    let said = 0;
    for (let n = 0; n < 5000; n++) {
      const puzzle = makePuzzle('corners', seeded(n % 40));
      const folds = [anyFold(rng), anyFold(rng)];
      if (!crossed(puzzle, folds)) continue;
      said++;
      expect(sorts(folds, puzzle)).toBe(false);
    }
    expect(said).toBeGreaterThan(200);
  });

  it('point to the missing crease', () => {
    const stripes = newRound('stripes', seeded(2));
    stripes.puzzle.answer.slice(0, 2).forEach((fold, i) => press(stripes, i, fold));
    // The third crease runs along the row of stripes, so it parts none of them.
    const { turn } = stripes.puzzle.answer[0]!;
    expect(explainPress(stripes, press(stripes, 2, snap(turn + 90, 1.6, 1)))).toMatch(/no crease between stripe 3 and stripe 4/);
  });

  it('describe a crease the way it lies on the map', () => {
    expect(whereabouts({ turn: 0, shift: 0, side: 1 })).toBe('crease from north to south, through the middle, sloping on its east side');
    expect(whereabouts({ turn: 90, shift: 1.2, side: -1 })).toBe('crease from east to west, 1.2 squares south of the middle, sloping on its north side');
    expect(compass({ x: 1, y: 1 })).toBe('south-east');
  });

  it('show numbers the way people write them', () => {
    expect([0, 0.456, -1.2, 3, -0.001, 12.34].map(show)).toEqual(['0', '0.46', '\u22121.2', '3', '0', '12.3']);
  });
});
