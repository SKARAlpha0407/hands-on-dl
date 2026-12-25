import { describe, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import {
  afterRecord, apportion, averageLoss, CARDS, CHIPS, CORNERS, EVEN, explainBet, explainClue, explainRound, judge, lossOf, lossSoFar, lowestLoss,
  makeRound, MAX_SCORE, moveStack, nearestShares, nextStar, NO_IDEA, pointOf, pointsFor, ROUNDS, settle, sharesAt, showLoss, softmax, STAR_POINTS,
  stars, START, TASKS, toShares, walkers,
  type Bet, type Card, type RoundId, type Triple,
} from './logic';

const SEEDS = Array.from({ length: 200 }, (_, i) => i);
/** Every card that a hundred games put on the table. */
const DECK: Card[] = SEEDS.slice(0, 100).flatMap((seed) => {
  const rng = seeded(seed);
  return ROUNDS.flatMap((round) => makeRound(round, rng));
});
/** Every way to divide 100 chips: 5151 of them. */
const ALL_BETS: Triple[] = Array.from({ length: CHIPS + 1 }, (_, a) => Array.from({ length: CHIPS + 1 - a }, (_, b): Triple => [a, b, CHIPS - a - b])).flat();
const total = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);
const about = (a: Triple, b: Triple, digits = 9) => a.forEach((value, i) => expect(value).toBeCloseTo(b[i]!, digits));

describe('the loss', () => {
  it('is minus the logarithm of the share at the truth', () => {
    expect([1, 0.5, 0.05].map((share) => showLoss(lossOf(share)))).toEqual(['0.00', '0.69', '3.00']);
    expect(lossOf(1 / 3)).toBeCloseTo(NO_IDEA, 12);
    expect(lossOf(0)).toBe(Infinity);
  });

  it('is the same for an even split, whatever happens', () => {
    for (const card of DECK) expect(averageLoss(card.truth, EVEN)).toBeCloseTo(Math.log(3), 12);
  });

  it('is lowest for the true shares: none of the 5151 bets goes below, and the nearest whole chips cost next to nothing', () => {
    for (const card of DECK.slice(0, 45)) {
      const lowest = lowestLoss(card.truth);
      for (const bet of ALL_BETS) expect(averageLoss(card.truth, toShares(bet))).toBeGreaterThanOrEqual(lowest - 1e-12);
      expect(settle(card, apportion(card.truth)).loss - lowest).toBeLessThan(0.001);
    }
  });

  it('has no limit as soon as one place that guests walk to is empty', () => {
    expect(averageLoss([0.9, 0.05, 0.05], [0.95, 0.05, 0])).toBe(Infinity);
    expect(averageLoss([0.5, 0.5, 0], [0.5, 0.5, 0])).toBeCloseTo(Math.log(2), 12);
  });
});

describe('the clues', () => {
  it('always add up, leave no place impossible, and are never as good as certain or as empty as no clue', () => {
    for (const card of DECK) {
      expect(total(card.truth)).toBeCloseTo(1, 12);
      expect(Math.min(...card.truth)).toBeGreaterThan(0.02);
      expect(lowestLoss(card.truth)).toBeLessThan(NO_IDEA - 0.05);
      if (card.round === 'record') expect(total(card.counts!)).toBe(20);
    }
  });

  it('thin records: "add one to each" is the average over all mixes that could have made the record', () => {
    // Weigh every mix on a fine grid by the chance that it makes this record, and take the average mix.
    const steps = 240;
    for (const counts of [[3, 0, 0], [4, 3, 0], [12, 0, 0]] as Triple[]) {
      const mean = [0, 0, 0];
      let weights = 0;
      for (let a = 0; a < steps; a++) {
        for (let b = 0; a + b < steps; b++) {
          const mix = [(a + 1 / 3) / steps, (b + 1 / 3) / steps];
          mix.push(1 - mix[0]! - mix[1]!);
          const weight = mix.reduce((product, share, i) => product * share ** counts[i]!, 1);
          weights += weight;
          mix.forEach((share, i) => (mean[i]! += weight * share));
        }
      }
      afterRecord(counts).forEach((share, i) => expect(mean[i]! / weights).toBeCloseTo(share, 2));
    }
  });

  it('raw scores: softmax sees only the gaps, and copes with very large scores', () => {
    about(softmax([9, 9, 7]), softmax([2, 2, 0]));
    about(softmax([1000, 1000, -1000]), [0.5, 0.5, 0]);
    const [a, b, c] = softmax([3, 2, 1]);
    expect(a / b).toBeCloseTo(Math.E, 12);
    expect(a / c).toBeCloseTo(Math.E ** 2, 12);
  });

  it('every round has a different strength of clue on each card', () => {
    for (const seed of SEEDS) {
      const rng = seeded(seed);
      for (const id of ROUNDS) {
        const lowest = makeRound(id, rng).map((card) => lowestLoss(card.truth));
        expect(Math.max(...lowest) - Math.min(...lowest)).toBeGreaterThan(0.3);
      }
    }
  });
});

describe('placing chips', () => {
  it('always leaves 100 whole chips on the table', () => {
    const rng = seeded(1);
    let chips = START;
    let touched: number[] = [];
    for (let n = 0; n < 3000; n++) {
      const place = Math.floor(rng() * 3);
      const value = Math.round(rng() * 140 - 20);
      chips = moveStack(chips, touched, place, value);
      touched = [...touched.filter((other) => other !== place), place];
      expect(chips[place]).toBe(Math.min(100, Math.max(0, value)));
      expect(total(chips)).toBe(100);
      expect(chips.every((stack) => Number.isInteger(stack) && stack >= 0)).toBe(true);
    }
  });

  it('two moves are enough for any bet', () => {
    for (const bet of ALL_BETS) {
      for (const [first, second] of [[0, 1], [1, 2], [2, 0]] as const) {
        const once = moveStack(START, [], first, bet[first]);
        expect(moveStack(once, [first], second, bet[second])).toEqual(bet);
      }
    }
  });

  it('a point on the map and a division of the chips are the same thing', () => {
    CORNERS.forEach((corner, i) => expect(sharesAt(corner)[i]).toBeCloseTo(1, 12));
    for (const bet of ALL_BETS) expect(apportion(nearestShares(pointOf(toShares(bet))))).toEqual(bet);
  });

  it('a marker dragged off the map stays at the nearest point of the edge', () => {
    const rng = seeded(2);
    for (let n = 0; n < 40; n++) {
      const aim = { x: rng() * 3 - 1, y: rng() * 3 - 1 };
      const away = (shares: Triple) => Math.hypot(pointOf(shares).x - aim.x, pointOf(shares).y - aim.y);
      const found = nearestShares(aim);
      expect(total(found)).toBeCloseTo(1, 9);
      expect(Math.min(...found)).toBeGreaterThanOrEqual(0);
      for (const bet of ALL_BETS) expect(away(toShares(bet))).toBeGreaterThanOrEqual(away(found) - 1e-9);
    }
  });

  it('refuses anything that is not 100 chips', () => {
    expect(() => settle(DECK[0]!, [50, 50, 1])).toThrow(/100 chips/);
    expect(() => settle(DECK[0]!, [110, -10, 0])).toThrow(/100 chips/);
  });
});

describe('the walk', () => {
  it('sends 30 guests whose average loss is exactly the loss of the card', () => {
    const rng = seeded(3);
    for (const card of DECK) {
      const guests = walkers(card, rng);
      expect(guests).toHaveLength(30);
      expect(new Set(guests.map((guest) => guest.place)).size).toBe(3);
      const chips = apportion([0.2, 0.5, 0.3]);
      expect(lossSoFar(guests, chips)).toBeCloseTo(settle(card, chips).loss, 9);
    }
    expect(lossSoFar([], START)).toBe(0);
  });
});

/* ---------- Players ---------- */

type Player = (card: Card, rng: Rng) => Triple;

/** The final score of a player for every seed. */
const scores = (player: Player) => SEEDS.map((seed) => {
  const rng = seeded(seed);
  return total(ROUNDS.flatMap((id) => makeRound(id, rng).map((card) => settle(card, player(card, rng)).points)));
});
const share = (player: Player, wins: (stars: number) => boolean) => scores(player).filter((score) => wins(stars(score))).length / SEEDS.length;
/** The same three stacks on every card, in the order of the clue. */
const inOrder = (stacks: Triple): Player => (card) => {
  const clue = (card.counts ?? card.scores)!;
  const order = [0, 1, 2].sort((a, b) => clue[b]! - clue[a]!);
  const chips = [0, 0, 0];
  order.forEach((place, i) => (chips[place] = stacks[i]!));
  return [chips[0]!, chips[1]!, chips[2]!];
};
const wobbly = (truth: Triple, by: number, rng: Rng): Triple => {
  const rough = truth.map((part) => Math.max(0.01, part + (2 * rng() - 1) * by));
  return apportion([rough[0]! / total(rough), rough[1]! / total(rough), rough[2]! / total(rough)]);
};

describe('the game cannot be won without its idea', () => {
  it('everything on the favourite earns nothing at all, and neither does an even split', () => {
    expect(Math.max(...scores(inOrder([100, 0, 0])))).toBe(0);
    expect(share(() => START, (won) => won > 0)).toBe(0);
  });

  it('being nearly certain every time never gets past one star, and usually gets none', () => {
    expect(share(inOrder([98, 1, 1]), (won) => won > 0)).toBe(0);
    expect(share(inOrder([90, 5, 5]), (won) => won > 1)).toBe(0);
  });

  it('no bet that is the same on every card gets two stars, whichever bet it is and whatever the draw', () => {
    const kinds = new Map<string, Card[]>();
    DECK.forEach((card, n) => {
      const slot = `${card.round} ${n % CARDS}`;
      kinds.set(slot, [...(kinds.get(slot) ?? []), card]);
    });
    expect(kinds.size).toBe(ROUNDS.length * CARDS);
    // The luckiest draw for this bet: the best card of each kind.
    const luckiest = (stacks: Triple) => total([...kinds.values()].map((cards) => Math.max(...cards.map((card) => settle(card, inOrder(stacks)(card, Math.random)).points))));
    const best = Math.max(...ALL_BETS.filter(([a, b, c]) => a >= b && b >= c && c > 0).map(luckiest));
    expect(best).toBeLessThan(STAR_POINTS[1]);
  });

  it('guessing does not work', () => {
    const player: Player = (_card, rng) => wobbly(EVEN, 0.33, rng);
    expect(share(player, (won) => won > 1)).toBe(0);
    expect(share(player, (won) => won > 0)).toBeLessThan(0.1);
  });

  it('taking a short record at its word does not either: what has not happened yet still can', () => {
    for (const seed of SEEDS) {
      for (const card of makeRound('thin', seeded(seed))) {
        const copied = apportion([card.counts![0] / total(card.counts!), card.counts![1] / total(card.counts!), card.counts![2] / total(card.counts!)]);
        expect(settle(card, copied).points).toBe(0);
      }
    }
  });

  it('honest confidence gets every point, and three stars even when it is up to 5 chips off', () => {
    expect(Math.min(...scores((card) => apportion(card.truth)))).toBe(MAX_SCORE);
    expect(share((card, rng) => wobbly(card.truth, 0.05, rng), (won) => won === 3)).toBe(1);
  });

  it('honest bets in the first round alone are not enough for three stars', () => {
    expect(share((card, rng) => (card.round === 'record' ? apportion(card.truth) : inOrder([60, 25, 15])(card, rng)), (won) => won === 3)).toBe(0);
  });
});

describe('points', () => {
  it('run from an even split to the lowest loss, and never leave 0 to 100', () => {
    for (const { truth } of DECK) {
      expect(pointsFor(truth, NO_IDEA)).toBe(0);
      expect(pointsFor(truth, lowestLoss(truth))).toBe(100);
      expect(pointsFor(truth, Infinity)).toBe(0);
    }
  });

  it('say what is missing for the next star', () => {
    expect([0, 299, 300, 719, 720, 799, 800, 900].map(stars)).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    expect(nextStar(255)).toBe('255 of 900 points. 45 more points are enough for one star.');
    expect(nextStar(799)).toBe('799 of 900 points. 1 more point is enough for three stars.');
    expect(nextStar(800)).toBe('800 of 900 points are enough for three stars.');
  });
});

describe('the words', () => {
  const card = (round: RoundId, clue: Triple): Card =>
    round === 'scores' ? { round, title: '', scores: clue, truth: softmax(clue) }
      : { round, title: '', counts: clue, truth: round === 'thin' ? afterRecord(clue) : [clue[0] / 20, clue[1] / 20, clue[2] / 20] };
  const verdict = (on: Card, chips: Triple) => judge(on, settle(on, chips));

  it('name what was wrong with a bet', () => {
    const fishing = card('record', [17, 1, 2]);
    expect(verdict(fishing, [100, 0, 0])).toBe('ruined');
    expect(verdict(fishing, [85, 5, 10])).toBe('honest');
    expect(verdict(fishing, [97, 1, 2])).toBe('sure');
    expect(verdict(fishing, [50, 25, 25])).toBe('careful');
    expect(verdict(fishing, [84, 1, 15])).toBe('uneven');
    expect(explainBet(fishing, settle(fishing, [97, 1, 2]))).toContain('You put 97 chips on the lake, and 85% went there. 10% of the guests walked to the forest. With 2 chips there, each of them was a loss of 3.91. With 10 chips it would have been 2.30.');
    expect(explainBet(fishing, settle(fishing, [1, 1, 98]))).toContain('no better than an even split');
  });

  it('quote numbers that are right', () => {
    const lesson = (round: RoundId, cards = makeRound(round, seeded(5))) => explainRound(round, cards, cards.map((one) => settle(one, START)))[1]!;
    expect(lesson('record')).toContain(`Going from 80 to 85 chips there saves ${(lossOf(0.8) - lossOf(0.85)).toFixed(2)}`);
    expect(lesson('record')).toContain(`Going from 10 chips down to 5 somewhere else adds ${(lossOf(0.05) - lossOf(0.1)).toFixed(2)}`);
    expect(TASKS.scores).toContain(`1 point means ${Math.exp(1).toFixed(1)} times as many guests, 2 points ${Math.exp(2).toFixed(1)} times, 3 points ${Math.exp(3).toFixed(0)} times`);
    expect(explainClue(card('scores', [2, 1, 0]))).toContain(`1 point behind ${Math.exp(-1).toFixed(2)} parts, 2 points ${Math.exp(-2).toFixed(2)} and 3 points ${Math.exp(-3).toFixed(2)}`);
    expect(explainClue(card('scores', [2, 1, 0]))).toContain('Here the parts are 1, 0.37 and 0.14. Divided by their sum they are about 67%, 24% and 9% for the lake, summit and forest.');
    expect(explainClue(card('thin', [4, 3, 0]))).toContain('4 + 1, 3 + 1 and 0 + 1, out of 10, are about 50%, 40% and 10%');
    expect(explainClue(card('record', [2, 9, 9]))).toContain('2, 9 and 9 out of 20 are 10%, 45% and 45%');
  });

  it('are full sentences for every card and every kind of player', () => {
    const rng = seeded(4);
    const players: Player[] = [inOrder([100, 0, 0]), () => START, (one) => apportion(one.truth), (_one, random) => wobbly(EVEN, 0.33, random), inOrder([1, 1, 98])];
    for (const seed of SEEDS.slice(0, 40)) {
      for (const player of players) {
        for (const id of ROUNDS) {
          const cards = makeRound(id, seeded(seed));
          const bets: Bet[] = cards.map((one) => settle(one, player(one, rng)));
          const texts = [...cards.flatMap((one, i) => [explainBet(one, bets[i]!), explainClue(one)]), ...explainRound(id, cards, bets)];
          for (const text of texts) {
            expect(text).not.toMatch(/undefined|NaN|Infinity|\b1 chips|\b1 guests|  /);
            expect(text).toMatch(/^[A-Z0-9].*\.$/s);
          }
        }
      }
    }
  });
});
