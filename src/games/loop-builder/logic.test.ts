import { describe, expect, it } from 'vitest';
import { seeded, shuffle, type Rng } from '../../lib/nn/random';
import {
  BESIDE, CALLS, CARDS, contents, execute, explainCall, explainMove, explainRun, explainStage, fault, GOAL, LAPS, makeCall, MAX_SCORE, networkWith, newBuild,
  newCalls, newGame, newHalves, newSurvey, oneMoves, program, putBack, readCall, runLoop, runsLeft, settled, shift, show, solution, stars,
  type Call, type CardId, type Item, type Stage,
} from './logic';

const LANDS = Array.from({ length: 8 }, (_, seed) => newSurvey(seeded(seed)));
const FIVE: CardId[] = ['clear', 'predict', 'measure', 'backward', 'step'];

function orders<T>(items: readonly T[]): T[][] {
  return items.length < 2 ? [[...items]] : items.flatMap((item, i) => orders(items.filter((_, j) => j !== i)).map((rest) => [item, ...rest]));
}
const place = (order: readonly Item[], item: Item, to: number): Item[] => {
  const rest = order.filter((each) => each !== item);
  return [...rest.slice(0, to), item, ...rest.slice(to)];
};
/** Puts a stage's cards in the wanted order with the moves the game offers. */
function arrange(at: Stage, wanted: readonly Item[]): void {
  wanted.forEach((item, to) => {
    if (item === BESIDE) return;
    while (at.order.indexOf(item) > to) expect(shift(at, item, -1)).toBe(true);
  });
  // The line cannot be moved itself, so cards that belong below it go down past it.
  for (const item of wanted.slice(wanted.indexOf(BESIDE) + 1)) {
    if (wanted.includes(BESIDE)) while (at.order.indexOf(item as CardId) < at.order.indexOf(BESIDE)) shift(at, item as CardId, 1);
  }
}

describe('the machine', () => {
  const [land] = LANDS;

  it('does gradient descent: one lap moves the weights against the true slope of the loss', () => {
    const run = execute(land!, FIVE, 1);
    const [before, after] = run.weights;
    const [layer, at] = [0, 3];
    const nudged = (by: number) => {
      const weights = before!.map((array) => array.slice());
      weights[layer]![at]! += by;
      const { posts } = land!;
      const out = networkWith(weights).forward(new Float64Array(posts.flatMap((p) => [p.x, p.y])), posts.length);
      return posts.reduce((sum, p, i) => sum + (out[i]! - p.height) ** 2, 0) / posts.length;
    };
    const slope = (nudged(1e-5) - nudged(-1e-5)) / 2e-5;
    expect(after![layer]![at]! - before![layer]![at]!).toBeCloseTo(-0.25 * slope, 6);
  });

  it('keeps gradients until they are cleared', () => {
    const packs = execute(land!, ['predict', 'measure', 'backward', 'step'], 3).moments.filter((m) => m.card === 'step').map((m) => m.pack.map((s) => s.lap));
    expect(packs).toEqual([[1], [1, 2], [1, 2, 3]]);
  });

  it('without a step in between, the same gradient piles up to three times its length', () => {
    const lengths = execute(land!, ['predict', 'measure', 'backward'], 3).moments.filter((m) => m.card === 'backward').map((m) => m.length);
    expect(lengths[1]! / lengths[0]!).toBeCloseTo(2, 9);
    expect(lengths[2]! / lengths[0]!).toBeCloseTo(3, 9);
  });

  it('two halves give the same weights as the whole, on every lap', () => {
    for (const survey of LANDS) {
      const whole = execute(survey, FIVE);
      const halves = execute(survey, ['clear', 'predict-west', 'backward-west', 'predict-east', 'backward-east', 'step']);
      whole.weights.forEach((weights, lap) => weights.forEach((array, i) => array.forEach((w, j) => expect(halves.weights[lap]![i]![j]).toBeCloseTo(w, 9))));
    }
  });

  it('stops where a framework would stop', () => {
    const halt = (...cards: CardId[]) => execute(land!, cards).halted;
    expect(halt('measure', 'predict', 'backward', 'step', 'clear')).toEqual({ lap: 1, card: 'measure', why: 'nothing-to-measure' });
    expect(halt('predict', 'backward', 'measure', 'step', 'clear')).toEqual({ lap: 1, card: 'backward', why: 'nothing-to-go-back-from' });
    // Lap 1 is silent: the first step finds no gradient and moves nothing.
    expect(halt('predict', 'measure', 'step', 'clear', 'backward')).toEqual({ lap: 2, card: 'backward', why: 'weights-changed' });
    expect(halt('predict-west', 'predict-east', 'backward-west', 'backward-east', 'step')).toEqual({ lap: 1, card: 'predict-east', why: 'memory-full' });
  });
});

describe('the loss curve and the pack tell the same story', () => {
  const agree = (cards: readonly CardId[], survey = LANDS[0]!) => {
    const run = execute(survey, cards);
    if (run.halted) return expect(fault(run)).toBe('halted');
    expect({ cards, reached: run.reached }).toEqual({ cards, reached: fault(run) === null });
    // Not a close call either way.
    if (run.reached) expect(settled(run)).toBeLessThan(0.95 * GOAL);
    else expect(settled(run)).toBeGreaterThan(1.2 * GOAL);
  };

  it('for all 120 orders of the five cards: 7 work, and clear may stand anywhere but between backward and step', () => {
    for (const survey of LANDS) for (const order of orders(FIVE)) agree(order, survey);
    const works = orders(FIVE).filter((order) => fault(execute(LANDS[0]!, order)) === null).map((order) => order.join(' '));
    expect(works).toHaveLength(7);
    const usual = ['predict', 'measure', 'backward', 'step'] as const;
    for (let to = 0; to <= 4; to++) expect(works.includes(place(usual, 'clear', to).join(' '))).toBe(to !== 3);
  });

  it('for every single move in round 2', () => {
    for (const [i, survey] of LANDS.entries()) {
      for (const at of newCalls(seeded(i))) {
        for (const order of [at.first, ...oneMoves(at.first)]) agree(program(order), survey);
      }
    }
  });

  it('for 1,200 orders in round 3', () => {
    const rng = seeded(3);
    let works = 0;
    for (let i = 0; i < 1200; i++) {
      const at = newHalves(rng, LANDS[i % LANDS.length]!);
      // Most random orders stop on lap 1, so two of three draws keep each half in order.
      const order = i % 3 ? forgetful.order(at, rng) : shuffle([...at.first], rng);
      if (fault(execute(at.survey, program(order), 4)) === null) works++;
      agree(program(order), at.survey);
    }
    expect(works).toBeGreaterThan(200);
  });
});

/* ---------- Players ---------- */

interface Player { order(at: Stage, rng: Rng): Item[]; call(at: Stage, rng: Rng): Call; repair(at: Stage, rng: Rng): Item[] }
const pick = <T>(from: readonly T[], rng: Rng): T => from[Math.floor(rng() * from.length)]!;
const anyCall = (_at: Stage, rng: Rng) => pick(Object.keys(CALLS) as Call[], rng);
function playGame(player: Player, seed: number): number {
  const rng = seeded(seed);
  let total = 0;
  for (const at of newGame(rng, (own) => pick(LANDS, own))) {
    const tried = new Set<string>();
    const fresh = (make: () => Item[]) => {
      let order = make();
      for (let i = 0; i < 40 && tried.has(order.join()); i++) order = make();
      tried.add(order.join());
      return order;
    };
    if (at.id === 'call') makeCall(at, player.call(at, rng));
    while (!at.done) {
      at.order = fresh(() => (at.id === 'call' ? player.repair(at, rng) : player.order(at, rng)));
      runLoop(at);
    }
    total += at.points;
  }
  return total;
}
function starCounts(player: Player, games = 240): number[] {
  const counts = [0, 0, 0, 0];
  for (let seed = 0; seed < games; seed++) counts[stars(playGame(player, seed))]! += 1 / games;
  return counts;
}

/** Knows that each card needs what the one before it made. */
const flows = (order: readonly Item[]) => {
  const cards = program(order);
  const at = (card: CardId) => cards.indexOf(card);
  const chain = (...names: CardId[]) => names.every((name) => at(name) >= 0) && names.every((name, i) => !i || at(names[i - 1]!) < at(name));
  return cards.includes('predict')
    ? chain('predict', 'measure', 'backward', 'step')
    : chain('predict-west', 'backward-west', 'step') && chain('predict-east', 'backward-east', 'step')
      && (at('backward-west') < at('predict-east') || at('backward-east') < at('predict-west'));
};

const guesser: Player = {
  order: (at, rng) => shuffle([...at.first], rng),
  call: anyCall,
  repair: (at, rng) => pick(oneMoves(at.first), rng),
};
/** Knows the flow of data, and does not know that gradients stay until they are cleared. */
const forgetful: Player = {
  order(at, rng) {
    for (;;) {
      const order = shuffle([...at.first], rng);
      if (flows(order)) return order;
    }
  },
  call: anyCall,
  repair: (at, rng) => pick(oneMoves(at.first).filter(flows), rng),
};
/** Recites one rule: clear before every prediction. */
const reciter: Player = {
  order: (at, rng) => (at.id === 'build' ? [...FIVE] : at.runs.length === 0
    ? ['clear', 'predict-west', 'backward-west', 'spare-clear', 'predict-east', 'backward-east', 'step', BESIDE]
    : forgetful.order(at, rng)),
  call: () => 'this',
  repair: (at, rng) => oneMoves(at.first).find((order) => program(order).join() === FIVE.join()) ?? forgetful.repair(at, rng),
};

/** Follows the pack in the head: what is in it when the step comes? No network needed. */
function inThePack(cards: readonly CardId[], lap: number): { lap: number; card: CardId }[] {
  let pack: { lap: number; card: CardId }[] = [];
  let found: typeof pack = [];
  for (let n = 1; n <= lap; n++) {
    for (const card of cards) {
      if (CARDS[card].name === 'Clear gradients') pack = [];
      else if (card.startsWith('backward')) pack = [...pack, { lap: n, card }];
      else if (card === 'step') found = pack;
    }
  }
  return found;
}
const thinker: Player = {
  order(at, rng) {
    const needed = at.id === 'build' ? 1 : 2;
    for (;;) {
      const order = forgetful.order(at, rng);
      if (inThePack(program(order), 3).length === needed) return order;
    }
  },
  call(at) {
    const laps = inThePack(program(at.order), 3).map((stone) => stone.lap);
    return laps.length === 0 ? 'nothing' : laps.length > 1 ? 'all' : laps[0] === 3 ? 'this' : 'last';
  },
  repair: (at, rng) => pick(oneMoves(at.first).filter((order) => flows(order) && !program(order).some((card) => card === 'clear-loss' || card === 'halve') && inThePack(program(order), 3).length === 1), rng),
};

describe('the game cannot be won without its idea', () => {
  it('guessing earns no star or one', () => {
    const [none, one] = starCounts(guesser);
    expect(none! + one!).toBeGreaterThan(0.99);
  });

  it('knowing the order but not that gradients stay rarely earns more than one star', () => {
    const [none, one, two, three] = starCounts(forgetful);
    expect(two! + three!).toBeLessThan(0.15);
    expect(three!).toBeLessThan(0.03);
    expect(none! + one!).toBeGreaterThan(0.85);
  });

  it('reciting "clear before every prediction" does not earn three stars, and rarely two', () => {
    const [, , two, three] = starCounts(reciter);
    expect(two! + three!).toBeLessThan(0.1);
  });

  it('following the pack earns full points, every time', () => {
    for (let seed = 0; seed < 60; seed++) expect(playGame(thinker, seed)).toBe(MAX_SCORE);
    expect(stars(MAX_SCORE)).toBe(3);
    expect(stars(0)).toBe(0);
  });
});

describe('the stages', () => {
  it('never begin with a loop that already works, except the odd one that may be left alone', () => {
    for (let seed = 0; seed < 25; seed++) {
      const rng = seeded(seed);
      const build = newBuild(rng);
      const halves = newHalves(rng);
      expect(fault(execute(build.survey, program(build.first)))).not.toBeNull();
      expect(fault(execute(halves.survey, program(halves.first)))).not.toBeNull();
      const calls = newCalls(rng);
      expect(calls[0]!.answer).toBe('all');
      for (const at of calls) {
        const run = execute(at.survey, program(at.first));
        expect(run.halted).toBeNull();
        expect(at.answer).toBe(readCall(run));
        if (at.answer === 'last') expect(fault(run)).toBeNull();
        else expect(oneMoves(at.first).some((order) => fault(execute(at.survey, program(order), 4)) === null)).toBe(true);
      }
    }
  });

  it('can be solved with the moves on the screen, and the shown solution works', () => {
    for (const at of [newBuild(seeded(5)), newHalves(seeded(5))]) {
      arrange(at, solution(at));
      expect(program(at.order)).toEqual(program(solution(at)));
      expect(fault(runLoop(at))).toBeNull();
      expect(at.done && at.won).toBe(true);
      expect(shift(at, 'step', -1)).toBe(false);
      expect(() => runLoop(at)).toThrow(/cannot be run/);
    }
    for (let seed = 0; seed < 12; seed++) {
      for (const at of newCalls(seeded(seed), LANDS[0]!)) {
        if (at.answer === 'last') continue;
        expect(oneMoves(at.first).map(String)).toContain(String(solution(at)));
        expect(fault(execute(at.survey, program(solution(at))))).toBeNull();
      }
    }
  });

  it('let only one card move in round 2, and only after the call', () => {
    const [at] = newCalls(seeded(1));
    expect(shift(at!, 'step', -1)).toBe(false);
    makeCall(at!, 'this');
    expect(at!.points).toBe(0);
    expect(shift(at!, 'step', -1)).toBe(true);
    expect(shift(at!, 'predict', 1)).toBe(false);
    putBack(at!);
    expect(at!.order).toEqual(at!.first);
    expect(shift(at!, 'predict', 1)).toBe(true);
    expect(shift(at!, 'predict', -1)).toBe(true);
    expect(shift(at!, 'step', -1)).toBe(true);
  });

  it('give fewer points for every extra run, and end when the runs are used up', () => {
    const at = newBuild(seeded(2));
    while (!at.done) runLoop(at);
    expect(runsLeft(at)).toBe(0);
    expect(at.points).toBe(0);
    expect(at.won).toBe(false);
    const second = newBuild(seeded(2));
    runLoop(second);
    arrange(second, solution(second));
    runLoop(second);
    expect(second.points).toBe(40);
  });
});

describe('the words', () => {
  it('fit every kind of run, in full sentences', () => {
    const rng = seeded(8);
    const kinds = new Set<string>();
    const land = LANDS[1]!;
    for (let i = 0; i < 600; i++) {
      const at = [newBuild(rng, land), newHalves(rng, land), newCalls(rng, land)[0]!][i % 3]!;
      const order = i % 2 ? forgetful.order(at, rng) : shuffle([...at.first], rng);
      const run = execute(at.survey, program(order));
      kinds.add(run.halted?.why ?? String(fault(run)));
      const text = explainRun(run);
      expect(text).toMatch(/\.$/);
      expect(text).not.toMatch(/undefined|NaN|Infinity|null| {2}/);
      expect(text).not.toMatch(/ gradient of laps | gradients of lap /);
    }
    for (const kind of ['nothing-to-measure', 'nothing-to-go-back-from', 'weights-changed', 'memory-full', 'no-step', 'empty', 'pile', 'half', 'null']) expect(kinds).toContain(kind);
  });

  it('name what is in the pack', () => {
    const stone = (lap: number, half?: 'west' | 'east') => ({ lap, version: 0, ...(half && { half }) });
    expect(contents([])).toBe('nothing');
    expect(contents([stone(3)])).toBe('the gradient of lap 3');
    expect(contents([stone(1), stone(2), stone(3)])).toBe('the gradients of laps 1, 2 and 3');
    expect(contents([stone(3, 'west'), stone(3, 'east')])).toBe('the gradients of the west and east halves from lap 3');
  });

  it('say where a card went and how the call was', () => {
    const at = newHalves(seeded(4));
    expect(explainMove(at, 'clear')).toBe('Clear gradients lies beside the trail and will not run.');
    arrange(at, solution(at));
    expect(explainMove(at, 'clear')).toBe('Clear gradients is card 1 of 6. It starts each lap and before Predict west.');
    for (const each of newGame(seeded(6))) {
      if (each.id === 'call') {
        makeCall(each, each.answer!);
        expect(explainCall(each)).toBe('You called it.');
        expect(explainCall({ ...each, called: 'this' })).toMatch(/^Not this time: on lap 3 the step found .*\.$/);
      }
      expect(explainStage(each)).toMatch(/\.$/);
    }
  });

  it('show numbers short', () => {
    expect([0.0534, 0.247, 1.13, 12.4, 5000].map(show)).toEqual(['0.053', '0.25', '1.1', '12', 'over 1000']);
    expect(LAPS).toBe(40);
  });
});
