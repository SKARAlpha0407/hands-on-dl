import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { MAX_SCORE, OUT, exactFilter, featureMap, judge, newGame, stars, type Weight } from './logic';

const games = Array.from({ length: 200 }, (_, seed) => newGame(seeded(seed)));
const play = (pick: (round: ReturnType<typeof newGame>[number]) => Weight[]) => games.map((game) => game.map((round) => judge(pick(round), round)));

describe('filter finder', () => {
  it('has three rounds and a feature map of 13 by 13', () => {
    expect(games[0]).toHaveLength(3);
    expect(featureMap(new Array<Weight>(9).fill(0), games[0]![0]!.scene)).toHaveLength(OUT * OUT);
    expect(MAX_SCORE).toBe(300);
  });
  it('gives three stars to a player who puts − where the target has no ink', () => {
    for (const verdicts of play(exactFilter)) {
      expect(stars(verdicts)).toBe(3);
      expect(verdicts.reduce((sum, v) => sum + v.points, 0)).toBe(MAX_SCORE);
    }
  });
  it('gives no star for copying the target with + and nothing else', () => {
    for (const verdicts of play((r) => r.target.cells.map((ink) => (ink ? 1 : 0)))) expect(stars(verdicts)).toBe(0);
  });
  it('gives no star for the same value in all nine cells', () => {
    for (const value of [-1, 0, 1] as const) {
      for (const verdicts of play(() => new Array<Weight>(9).fill(value))) expect(stars(verdicts)).toBe(0);
    }
  });
  it('gives no star to any filter without a −, whichever cells it paints', () => {
    for (let code = 0; code < 2 ** 9; code++) {
      const filter = Array.from({ length: 9 }, (_, j) => ((code >> j) & 1) as Weight);
      for (const game of games.slice(0, 5)) expect(stars(game.map((round) => judge(filter, round)))).toBe(0);
    }
  });
  it('repeats a game from its seed', () => {
    expect(newGame(seeded(7))).toEqual(newGame(seeded(7)));
  });
});
