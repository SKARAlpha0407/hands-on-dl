import { describe, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import {
  accuracy, explain, futureCards, inTray, judge, makeDeck, MAX_SCORE, NEEDS, problem, ROUNDS, shuffle, stars,
  type Card, type RoundId, type Tray,
} from './logic';

const SEEDS = Array.from({ length: 1000 }, (_, i) => i);
type Player = (round: RoundId, deck: Card[], rng: Rng) => Tray[];

/** Deals cards without reading them. */
const blind = (sizes: { valid: number; test: number }): Player => (_, deck, rng) => {
  const order = shuffle(deck.map((_, i) => i), rng);
  return deck.map((_, i) => (order.indexOf(i) < sizes.test ? 'test' : order.indexOf(i) < sizes.test + sizes.valid ? 'valid' : 'train'));
};

/** Keeps people together, and scores on the newest months when the model is for the future. */
const careful: Player = (round, deck, rng) => {
  if (round === 'time') return deck.map((c) => (c.month === 5 ? 'test' : c.month === 4 ? 'valid' : 'train'));
  const people = shuffle([...new Set(deck.map((c) => c.person))], rng);
  return deck.map((c) => (c.person === people[0] ? 'test' : c.person === people[1] ? 'valid' : 'train'));
};

function play(player: Player, seed: number) {
  const rng = seeded(seed);
  return ROUNDS.map((round) => {
    const deck = makeDeck(round, rng);
    const trays = player(round, deck, rng);
    return { round, deck, trays, result: judge(round, deck, trays, futureCards(rng)) };
  });
}
const total = (player: Player, seed: number) => play(player, seed).reduce((sum, r) => sum + r.result.points, 0);

describe('Deal the Split', () => {
  it('makes 18 cards with both classes', () => {
    for (const round of ROUNDS) {
      const deck = makeDeck(round, seeded(3));
      expect(deck).toHaveLength(18);
      expect(new Set(deck.map((c) => c.ill)).size).toBe(2);
    }
    expect(makeDeck('copies', seeded(3)).filter((c) => c.copyOf)).toHaveLength(6);
  });

  it('remembers a person it has seen', () => {
    const deck = makeDeck('visits', seeded(1));
    expect(accuracy(deck, deck)).toBe(1);
  });

  it('gives three stars to a player who splits the way the model is used', () => {
    for (const seed of SEEDS) {
      for (const { deck, trays, result } of play(careful, seed)) {
        expect(problem(deck, trays)).toBe('');
        expect(result.points).toBe(100);
        expect(result.future).toBeCloseTo(2 / 3, 5);
      }
    }
    expect(stars(MAX_SCORE)).toBe(3);
  });

  it('gives at most one star to blind dealing, whatever the tray sizes', () => {
    for (const sizes of [{ valid: 3, test: 3 }, { valid: 4, test: 4 }, { valid: 5, test: 5 }]) {
      const lucky = SEEDS.filter((seed) => stars(total(blind(sizes), seed)) > 1);
      expect([sizes, lucky.length, lucky.length < 10]).toEqual([sizes, lucky.length, true]);
    }
  });

  it('takes points from a player who groups by number but ignores the links', () => {
    const byNumber: Player = (_, deck, rng) => {
      const numbers = shuffle([...new Set(deck.map((c) => c.patient))], rng);
      const trays: Tray[] = deck.map(() => 'train');
      let next = 0;
      for (const tray of ['test', 'valid'] as const) {
        while (inTray(deck, trays, tray).length < NEEDS[tray]) {
          const number = numbers[next++];
          deck.forEach((c, i) => c.patient === number && (trays[i] = tray));
        }
      }
      return trays;
    };
    const perfect = SEEDS.filter((seed) => play(byNumber, seed)[1]!.result.points === 100);
    expect(perfect.length).toBeLessThan(SEEDS.length / 4);
  });

  it('says what went wrong', () => {
    const [visit, , time] = play(blind({ valid: 4, test: 4 }), 5);
    expect(explain('visits', visit!.result)).toMatch(/training and also/);
    expect(explain('time', { ...time!.result, leaked: 0, old: 2 })).toMatch(/before May/);
  });

  it('asks for full trays', () => {
    const deck = makeDeck('visits', seeded(2));
    expect(problem(deck, deck.map(() => 'train'))).toMatch(/Test needs 3/);
  });
});
