import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { ALPHABET, answer, context, counts, LINES, longest, newGame, ranking, stars, wrong, sensibleCost, type Puzzle } from './logic';

const games = Array.from({ length: 40 }, (_, seed) => newGame(seeded(seed)).flat());
const total = (game: Puzzle[], cost: (p: Puzzle) => number) => game.reduce((sum, p) => sum + cost(p), 0);

describe('next-letter', () => {
  it('counts over all 16,416 lines', () => {
    expect(LINES).toHaveLength(16416);
    // after "k" at a line start stands "o", from Kofi
    expect(ranking('\nK')[0]).toBe('o');
    expect(counts('\nK')[ALPHABET.indexOf('o')]).toBe(19 * 12 * 6);
  });

  it('builds three rounds of four spots, each hard for one letter', () => {
    for (const game of games) {
      expect(game).toHaveLength(12);
      for (const p of game) expect(wrong(p, 1)).toBeGreaterThanOrEqual(5);
    }
  });

  it('gives three stars for uncovering as far as it pays', () => {
    for (const game of games) expect(stars(total(game, sensibleCost), game)).toBe(3);
  });

  it('gives at most one star for never uncovering', () => {
    for (const game of games) {
      expect(stars(total(game, (p) => wrong(p, 1)), game)).toBeLessThanOrEqual(1);
      expect(stars(total(game, (p) => ALPHABET.indexOf(answer(p))), game)).toBeLessThanOrEqual(1);
    }
  });

  it('gives at most one star for uncovering everything', () => {
    for (const game of games) expect(stars(total(game, (p) => longest(p) - 1 + wrong(p, longest(p))), game)).toBeLessThanOrEqual(1);
  });

  it('shows the start of the line as part of the context', () => {
    const p = { line: 'Ada: 3 km', at: 2 };
    expect(context(p, longest(p))).toBe('\nAd');
  });
});
