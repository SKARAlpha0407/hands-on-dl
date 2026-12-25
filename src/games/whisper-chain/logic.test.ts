import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { DIAL, explain, NEED, newGame, passed, run, STATIONS, stars, type Line, type Setup } from './logic';

const SEEDS = Array.from({ length: 200 }, (_, i) => i + 1);
const play = (seed: number, choose: (line: Line) => Setup) => stars(newGame(seeded(seed)).map((line) => passed(line, choose(line))));
const share = (choose: (line: Line) => Setup, good: (s: number) => boolean) =>
  SEEDS.filter((seed) => good(play(seed, choose))).length / SEEDS.length;
const snap = (g: number) => Math.round(g / DIAL.step) * DIAL.step;
const even = new Set([4, 9, 14]);
const none = new Set<number>();
const skilled = (line: Line): Setup => ({ gain: snap(1 / line.base), levellers: even, bypasses: new Set(line.broken) });

describe('whisper chain', () => {
  it('multiplies factors, and a leveller starts again at 1', () => {
    const [line] = newGame(seeded(1));
    const flat = { up: new Array<number>(STATIONS).fill(1), echo: new Array<number>(STATIONS).fill(1) };
    const open = run(line!, { gain: 1, levellers: none, bypasses: none }, flat);
    expect(open.up[19]).toBeCloseTo(0.75 ** 20, 8);
    expect(open.echo[0]).toBeCloseTo(0.75 ** 20, 8);
    const levelled = run(line!, { gain: 1, levellers: even, bypasses: none }, flat);
    expect(levelled.up[19]).toBeCloseTo(0.75 ** 5, 8);
    expect(levelled.echo[0]).toBeCloseTo(0.75 ** 5, 8);
  });

  it('gives three stars for using all three ideas', () => {
    expect(share(skilled, (s) => s === 3)).toBeGreaterThan(0.75);
  });

  it('gives at most one star when one of the ideas is ignored', () => {
    const ignoring: ((line: Line) => Setup)[] = [
      (line) => ({ ...skilled(line), gain: 1 }),
      (line) => ({ ...skilled(line), levellers: none }),
      (line) => ({ ...skilled(line), bypasses: none }),
      () => ({ gain: 1, levellers: even, bypasses: even }),
      () => ({ gain: 1, levellers: none, bypasses: none }),
    ];
    for (const [i, choose] of ignoring.entries()) expect(share(choose, (s) => s <= 1), `way ${i}`).toBeGreaterThan(0.9);
  });

  it('cannot be won by any dial setting alone', () => {
    for (let gain = DIAL.min; gain <= DIAL.max; gain += DIAL.step) {
      expect(share(() => ({ gain, levellers: none, bypasses: none }), (s) => s <= 1), `gain ${gain}`).toBeGreaterThan(0.95);
    }
  });

  it('explains what went wrong', () => {
    const [quiet, dead] = newGame(seeded(2));
    expect(explain(quiet!, { gain: 1, levellers: none, bypasses: none })).toMatch(/Turn the dial up/);
    expect(explain(dead!, { gain: 1, levellers: none, bypasses: none })).toMatch(/broken/);
    expect(passed(quiet!, skilled(quiet!))).toBeGreaterThanOrEqual(NEED);
  });
});
