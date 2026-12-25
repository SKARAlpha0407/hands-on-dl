import { describe as group_, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import {
  answer, BASELINE, buy, carefulBuyer, check, cluesOf, coinPoints, COINS, correct, describe, DETAILS, explainFit, explainPoints, explainPurchase, explainRound, explainStart,
  fits, FRESH, group, has, known, MAX_SCORE, MOST_NEEDED, mostUseful, newRound, patternBehind, patternsWith, points, POINTS, ROUNDS,
  samePattern, saysWater, stars, startLabelling, stillFitting, TASKS, unanswered,
  type Pattern, type Round,
} from './logic';

const SEEDS = Array.from({ length: 200 }, (_, i) => i);
// Finding a round takes some milliseconds, so every test plays copies of the same 200 games.
const GAMES = SEEDS.map((seed) => { const rng = seeded(seed); return ROUNDS.map((id) => newRound(id, rng)); });
const rounds = (count = 200): Round[] => structuredClone(GAMES.slice(0, count).flat());

/** Buys labels, then says for each new symbol whether it has water. */
interface Player { buys(round: Round, rng: Rng): void; labels(round: Round, rng: Rng): (mark: number) => boolean }

function playRound(round: Round, player: Player, rng: Rng): number {
  player.buys(round, rng);
  startLabelling(round);
  const label = player.labels(round, rng);
  round.fresh.forEach((mark, i) => answer(round, i, label(mark)));
  check(round);
  return points(round);
}

/** The share of games that end with each number of stars. */
function starShares(player: Player): number[] {
  const shares = [0, 0, 0, 0];
  for (const seed of SEEDS) {
    const rng = seeded(seed + 1e6);
    const total = structuredClone(GAMES[seed]!).reduce((sum, round) => sum + playRound(round, player, rng), 0);
    shares[stars(total)]! += 1 / SEEDS.length;
  }
  return shares;
}

const pick = <T>(items: readonly T[], rng: Rng): T => items[Math.floor(rng() * items.length)]!;
const nothing = () => {};
const everything = (round: Round) => round.springs.forEach((spring, i) => { if (!spring.known) buy(round, i); });
const follow = (pattern: Pattern) => (mark: number) => saysWater(pattern, mark);
/** The pattern with the best score on the labels the player has. */
const bestFit = (round: Round, rng: Rng) => {
  const all = patternsWith(cluesOf(round.id));
  const top = Math.max(...all.map((pattern) => fits(pattern, known(round))));
  return pick(all.filter((pattern) => fits(pattern, known(round)) === top), rng);
};

group_('patterns', () => {
  it('are 10 with one clue and 40 with two, all different', () => {
    for (const [count, size] of [[1, 10], [2, 40]] as const) {
      const all = patternsWith(count);
      expect(all).toHaveLength(size);
      all.forEach((a, i) => all.slice(i + 1).forEach((b) => expect(samePattern(a, b)).toBe(false)));
    }
  });

  it('say water only where every clue is there', () => {
    const redFlag: Pattern = [{ detail: 'fill', on: true }, { detail: 'flag', on: true }];
    expect([0b00001, 0b00100, 0b00101, 0b11111, 0b00000].map((mark) => saysWater(redFlag, mark))).toEqual([false, false, true, true, false]);
    expect(has(0b00010, { detail: 'shape', on: true })).toBe(true);
    expect(has(0b00010, { detail: 'shape', on: false })).toBe(false);
  });
});

group_('a round', () => {
  it('starts with labels that the false clue fits without a miss', () => {
    for (const round of rounds()) {
      expect(fits(round.lure, known(round))).toBe(known(round).length);
      expect(fits(round.truth, known(round))).toBe(known(round).length - round.wrong);
      expect(new Set(known(round).map((spring) => spring.water)).size).toBe(2);
      expect(round.left[0]).toBe(stillFitting(round).length);
      expect(round.left[0]).toBeGreaterThanOrEqual(3);
    }
  });

  it('shows new symbols that are nowhere on the map, half with water', () => {
    for (const round of rounds()) {
      const all = [...round.springs.map((spring) => spring.mark), ...round.fresh];
      expect(new Set(all).size).toBe(all.length);
      expect(round.fresh).toHaveLength(FRESH);
      expect(round.fresh.filter(follow(round.truth))).toHaveLength(BASELINE);
    }
  });

  it('makes the false clue worth exactly a guess on the new springs, and no wrong pattern worth much', () => {
    for (const round of rounds()) {
      const score = (pattern: Pattern) => round.fresh.filter((mark) => saysWater(pattern, mark) === saysWater(round.truth, mark)).length;
      expect(score(round.lure)).toBe(BASELINE);
      for (const pattern of patternsWith(cluesOf(round.id))) if (!samePattern(pattern, round.truth)) expect(score(pattern)).toBeLessThanOrEqual(6);
    }
  });

  it('has one wrong label in the last round and none before, as the task says', () => {
    for (const round of rounds()) {
      const wrong = round.springs.filter((spring) => spring.water !== saysWater(round.truth, spring.mark));
      expect(wrong).toHaveLength(round.id === 'mistake' ? 1 : 0);
      expect(wrong.every((spring) => spring.starter)).toBe(true);
      if (round.id === 'mistake') expect(TASKS.mistake).toContain(`${round.springs.length} labels`);
    }
  });

  it('can be settled for certain, with enough coins left for the full bonus after a careful start', () => {
    let within = 0;
    const all = rounds();
    for (const round of all) {
      const bought = carefulBuyer(round);
      expect(bought.length).toBeGreaterThan(0);
      expect(bought.length).toBeLessThanOrEqual(MOST_NEEDED);
      if (bought.length <= 4) within++;
      for (const i of bought) buy(round, i);
      expect(stillFitting(round)).toEqual([round.truth]);
      expect(mostUseful(round)).toBeNull();
    }
    expect(within / all.length).toBeGreaterThan(0.8);
  });

  it('never hides red behind a rule of its own: red is sometimes true, sometimes false and sometimes neither', () => {
    const later = rounds().filter((round) => round.id !== 'one');
    const red = (pattern: Pattern) => pattern.some((clue) => clue.detail === 'fill');
    expect(later.some((round) => red(round.truth))).toBe(true);
    expect(later.some((round) => red(round.lure))).toBe(true);
    expect(later.some((round) => !red(round.truth) && !red(round.lure))).toBe(true);
  });

  it('refuses moves that are out of turn', () => {
    const round = newRound('one', seeded(1));
    expect(() => buy(round, round.springs.findIndex((spring) => spring.known))).toThrow(/not for sale/);
    expect(() => answer(round, 0, true)).toThrow();
    startLabelling(round);
    expect(() => buy(round, round.springs.findIndex((spring) => !spring.known))).toThrow(/not for sale/);
    expect(() => startLabelling(round)).toThrow();
    expect(() => check(round)).toThrow(/every new spring/);
    expect(unanswered(round)).toBe(FRESH);
    expect(points(round)).toBe(0);
  });

  it('hides every detail in turn in the first round, but never the red filling', () => {
    const hidden = new Map<string, number>();
    for (const [first] of GAMES) hidden.set(first!.truth[0]!.detail, (hidden.get(first!.truth[0]!.detail) ?? 0) + 1);
    expect([...hidden.keys()].sort()).toEqual(['flag', 'line', 'outline', 'shape']);
    for (const count of hidden.values()) expect(count / GAMES.length).toBeGreaterThan(0.1);
  });

  it('repeats with the same seed', () => {
    expect(newRound('pair', seeded(5))).toEqual(newRound('pair', seeded(5)));
  });
});

group_('points', () => {
  const play = (label: (round: Round) => (mark: number) => boolean, purchases = 0) => {
    const round = newRound('one', seeded(3));
    round.springs.forEach((spring, i) => { if (!spring.known && COINS - round.coins < purchases) buy(round, i); });
    startLabelling(round);
    round.fresh.forEach((mark, i) => answer(round, i, label(round)(mark)));
    check(round);
    return round;
  };

  it('reward right answers above the guessing baseline, and coins only with all answers right', () => {
    expect(points(play((round) => follow(round.truth)))).toBe(POINTS);
    expect(points(play((round) => follow(round.truth), 4))).toBe(POINTS);
    expect(points(play((round) => follow(round.truth), 5))).toBe(POINTS - 5);
    expect(points(play((round) => follow(round.truth), COINS))).toBe(60);
    const always = play(() => () => true);
    expect(correct(always)).toBe(BASELINE);
    expect(points(always)).toBe(0);
    const oneOff = play((round) => (mark) => (mark === round.fresh[0]) !== saysWater(round.truth, mark));
    expect(correct(oneOff)).toBe(7);
    expect(coinPoints(oneOff)).toBe(0);
    expect(points(oneOff)).toBe(45);
  });

  it('give three stars for a perfect score and none for nothing', () => {
    expect(stars(MAX_SCORE)).toBe(3);
    expect(stars(0)).toBe(0);
  });
});

group_('the game cannot be won without its idea', () => {
  const ignoring: Record<string, Player> = {
    'trusting the first clue': { buys: nothing, labels: (round) => follow(round.lure) },
    'buying every label and still trusting the first clue': { buys: everything, labels: (round) => follow(round.lure) },
    'learning every label by heart, without a pattern': {
      buys: everything,
      labels: (round, rng) => (mark) => round.springs.find((spring) => spring.mark === mark)?.water ?? rng() < 0.5,
    },
    'guessing': { buys: nothing, labels: (_round, rng) => () => rng() < 0.5 },
    'trusting red on every map': { buys: nothing, labels: () => follow([{ detail: 'fill', on: true }]) },
    'taking any pattern that fits the first labels': { buys: nothing, labels: (round, rng) => follow(pick(stillFitting(round), rng)) },
  };
  it.each(Object.entries(ignoring))('%s rarely earns more than one star', (_name, player) => {
    const [, , two, three] = starShares(player);
    expect(two! + three!).toBeLessThan(0.1);
  });

  it('testing patterns against useful labels always earns three', () => {
    const shares = starShares({ buys: (round) => carefulBuyer(round).forEach((i) => buy(round, i)), labels: (round) => follow(stillFitting(round)[0]!) });
    expect(shares[3]).toBeCloseTo(1, 9);
  });

  it('testing patterns against any labels, until one is left, nearly always does too', () => {
    const shares = starShares({
      buys(round, rng) {
        while (stillFitting(round).length > 1) buy(round, pick(round.springs.flatMap((spring, i) => (spring.known ? [] : [i])), rng));
      },
      labels: (round) => follow(stillFitting(round)[0]!),
    });
    expect(shares[3]).toBeGreaterThan(0.75);
    expect(shares[0]! + shares[1]!).toBeCloseTo(0, 9);
  });

  it('buying every label and taking the best fit works, but wastes the coins', () => {
    const shares = starShares({ buys: everything, labels: (round, rng) => follow(bestFit(round, rng)) });
    expect(shares[2]).toBeCloseTo(1, 9);
  });

  it('in the last round, a pattern that fits every first label is never the right one', () => {
    for (const round of rounds().filter(({ id }) => id === 'mistake')) {
      const perfect = patternsWith(1).filter((pattern) => fits(pattern, known(round)) === known(round).length);
      expect(perfect.length).toBeGreaterThan(0);
      expect(perfect.some((pattern) => samePattern(pattern, round.truth))).toBe(false);
      everything(round);
      expect(patternsWith(1).some((pattern) => fits(pattern, known(round)) === known(round).length)).toBe(false);
    }
  });
});

group_('the words', () => {
  it('name symbols and patterns', () => {
    expect(describe(0b00000)).toBe('empty circle');
    expect(describe(0b00111)).toBe('red triangle with a flag');
    expect(describe(0b11101)).toBe('red circle with a flag, a double outline and a line below');
    expect(group([{ detail: 'fill', on: true }])).toBe('red symbols');
    expect(group([{ detail: 'fill', on: false }, { detail: 'shape', on: true }])).toBe('empty triangles');
    expect(group([{ detail: 'shape', on: false }, { detail: 'flag', on: false }])).toBe('circles with no flag');
    expect(group([{ detail: 'outline', on: true }, { detail: 'line', on: true }])).toBe('symbols with a double outline and a line below');
    expect(DETAILS).toHaveLength(5);
  });

  it('say how well a pattern fits', () => {
    const round = newRound('one', seeded(1));
    expect(explainFit(round, round.lure)).toBe('“Red symbols have water” fits 3 of 3 labels. So far, so good.');
  });

  it('add up the points as they are shown', () => {
    const seen = new Set<string>();
    for (const [n, round] of rounds(60).entries()) {
      const rng = seeded(n);
      const player = { buys: (each: Round) => each.springs.forEach((spring, i) => { if (!spring.known && rng() < 0.6) buy(each, i); }), labels: (each: Round) => (mark: number) => saysWater(each.truth, mark) !== (n % 2 === 1 && rng() < 0.2) };
      const score = playRound(round, player, rng);
      const text = explainPoints(round);
      const sums = [...text.matchAll(/(\d+)(?: coins? kept)? × (\d+) = (\d+)/g)].map(([, a, b, c]) => { expect(Number(a) * Number(b)).toBe(Number(c)); return Number(c); });
      const capped = /of which (\d+) count/.exec(text);
      expect(text).toContain(`${correct(round)} right is`);
      expect((sums[0] ?? 0) + (capped ? Number(capped[1]) : sums[1] ?? 0)).toBe(score);
      seen.add(`${sums.length}${capped ? ' capped' : ''}`);
    }
    expect([...seen].sort()).toEqual(['0', '1', '2', '2 capped']);
  });

  it('say no sum when the labels were no better than guessing', () => {
    const round = newRound('one', seeded(3));
    playRound(round, { buys: nothing, labels: () => () => true }, seeded(3));
    expect(explainPoints(round)).toBe('4 right is no more than the 4 that guessing gets, so your labels earn 0 points. The 12 coins you kept count only when all 8 are right.');
  });

  it('start each round with something true', () => {
    for (const round of rounds()) {
      const labels = known(round);
      const perfect = patternsWith(cluesOf(round.id)).filter((pattern) => fits(pattern, labels) === labels.length).length;
      const text = explainStart(round);
      expect(text).toContain(`${labels.length} springs`);
      if (/Every red one has water/.test(text)) expect(labels.every((spring) => !has(spring.mark, { detail: 'fill', on: true }) || spring.water)).toBe(true);
      if (/More than one pattern fits/.test(text)) expect(perfect).toBeGreaterThan(1);
      expect(/may be the wrong one/.test(text)).toBe(round.id === 'mistake');
    }
  });

  it('point out the wrong label after the last round, and only there', () => {
    for (const round of rounds(60)) {
      playRound(round, { buys: nothing, labels: (each) => follow(each.truth) }, seeded(1));
      const said = /The wrong label was one of those 4: the (.+), in the dashed frame on the map\. It said (water|dry), and the spring (is dry|has water)\./.exec(explainRound(round).join(' '));
      expect(said !== null).toBe(round.id === 'mistake');
      if (!said) continue;
      const spring = round.springs.find((each) => describe(each.mark) === said[1])!;
      expect(spring.water).toBe(said[2] === 'water');
      expect(saysWater(round.truth, spring.mark)).toBe(said[3] === 'has water');
      expect(spring.water).not.toBe(saysWater(round.truth, spring.mark));
    }
  });

  it('say when a label was no news, and when the false clue breaks', () => {
    let none = 0;
    let broke = 0;
    let twice = 0;
    for (const round of rounds(60)) {
      round.springs.forEach((spring, i) => {
        if (spring.known) return;
        const before = stillFitting(round);
        const purchase = buy(round, i);
        const text = explainPurchase(round, purchase);
        expect(text).toMatch(/\.$/);
        expect(text).not.toMatch(/undefined|NaN|null| 1 patterns/);
        expect(purchase.news).toBe(new Set(before.map((pattern) => saysWater(pattern, spring.mark))).size === 2);
        if (/no news|said so already/.test(text)) none++;
        if (/This one breaks it/.test(text)) { broke++; expect(round.wrong).toBe(0); }
        if (/missed twice/.test(text)) { twice++; expect(round.wrong).toBe(1); }
      });
    }
    expect(Math.min(none, broke, twice)).toBeGreaterThan(20);
  });

  it('name the pattern the player followed, and the counts they can check', () => {
    for (const seed of SEEDS.slice(0, 60)) {
      for (const [n, id] of ROUNDS.entries()) {
        const copy = (which: number = n) => structuredClone(GAMES[seed]![which]!);
        const lured = copy();
        playRound(lured, { buys: nothing, labels: (round) => follow(round.lure) }, seeded(seed));
        expect(samePattern(patternBehind(lured)!, lured.lure)).toBe(true);
        const text = explainRound(lured).join(' ');
        expect(text).toContain('That was the false clue.');
        expect(text).toContain(`and 4 of the 8 new springs`);
        const half = copy(1);
        playRound(half, { buys: nothing, labels: (round) => follow([round.truth[0]!]) }, seeded(seed));
        expect(explainRound(half).join(' ')).toContain('one half of the pattern');
        const sure = copy();
        playRound(sure, { buys: (round) => carefulBuyer(round).forEach((i) => buy(round, i)), labels: (round) => follow(round.truth) }, seeded(seed));
        const praise = explainRound(sure).join(' ');
        expect(praise).toContain('it held');
        expect(sure.id).toBe(id);
        expect(praise).toContain('That is as few as you need');
        expect(text + praise).not.toMatch(/undefined|NaN|null| 1 labels| 1 patterns/);
      }
    }
  });
});
