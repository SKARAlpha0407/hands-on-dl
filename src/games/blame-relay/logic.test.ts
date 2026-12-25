import { describe, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import {
  asking, blame, complete, descend, explainIdle, explainRound, explainRuns, explainSlip, formula, forward, holding, hutOf, isWeight, kind, LOSS, MAX_SCORE,
  needed, newRound, nudge, pick, points, POINTS, product, ROUNDS, routes, send, show, SPARE, spare, stars, sum, TASKS, trailsFrom, trailsTo, wasted, WASTE, won,
  type Round, type Trail, type Tile,
} from './logic';

const SEEDS = Array.from({ length: 80 }, (_, i) => i);
const rounds = (id: Round['id']) => SEEDS.map((seed) => newRound(id, seeded(seed)));

/** Chooses the next hut out of those that hold blame, and a slope out of the tiles that are left. */
interface Player { hut(round: Round, options: string[], rng: Rng, arrivals: string[]): string; tile(round: Round, trail: Trail, left: Tile[], rng: Rng): Tile }

function finish(round: Round, player: Player, rng: Rng): Round {
  /** Huts in the order in which a runner last reached them. */
  let arrivals = [LOSS];
  while (!round.done) {
    const options = round.huts.map((each) => each.id).filter((id) => holding(round, id));
    const id = player.hut(round, options, rng, arrivals.filter((each) => options.includes(each)));
    let reached = send(round, id).map((run) => run.trail.to);
    for (let trail = asking(round, id); trail && !round.done; trail = asking(round, id)) {
      const run = pick(round, trail, player.tile(round, trail, trail.tiles.filter((tile) => !tile.tried), rng));
      if (run) reached = [...reached, run.trail.to];
    }
    arrivals = [...arrivals.filter((each) => !reached.includes(each)), ...reached];
  }
  return round;
}

const play = (player: Player, seed: number) => {
  const rng = seeded(seed);
  return ROUNDS.map((id) => finish(newRound(id, rng), player, rng));
};
const total = (all: Round[]) => all.reduce((score, round) => score + points(round), 0);
/** How often a player gets 0, 1, 2 and 3 stars. */
function starCounts(player: Player): number[] {
  const counts = [0, 0, 0, 0];
  for (const seed of SEEDS) counts[stars(total(play(player, seed)))]!++;
  return counts;
}

const any = <T>(items: readonly T[], rng: Rng): T => items[Math.floor(rng() * items.length)]!;
const right: Player['tile'] = (_, __, left) => left.find((tile) => tile.slip === null)!;
const guess: Player['tile'] = (_, __, left, rng) => any(left, rng);
/** Waits until every trail into the hut is done with: the idea of the lesson. */
const ready: Player['hut'] = (round, options) => options.find((id) => complete(round, id))!;
const newest: Player['hut'] = (_, __, ___, arrivals) => arrivals.at(-1)!;
const oldest: Player['hut'] = (_, __, ___, arrivals) => arrivals[0]!;
const highest: Player['hut'] = (round, options) => options.reduce((a, b) => (hutOf(round, b).row < hutOf(round, a).row ? b : a));
const anyHut: Player['hut'] = (_, options, rng) => any(options, rng);
/** Takes the number with this look first, then guesses. */
const drawnTo = (wanted: (trail: Trail, tile: Tile) => boolean): Player['tile'] => (_, trail, left, rng) => left.find((tile) => wanted(trail, tile)) ?? any(left, rng);

describe('the maths', () => {
  it.each(ROUNDS)('%s: every slope on a trail is the true slope of that hut', (id) => {
    for (const round of rounds(id).slice(0, 30)) {
      for (const { from, to, slope } of round.trails) {
        const { rule } = hutOf(round, from);
        const near = (change: number) => {
          const huts = [hutOf(round, from), ...round.huts.filter((each) => each.id !== from).map((each) => ({ ...each, rule: { kind: 'weight' as const } }))];
          return forward(huts, { ...round.values, [to]: round.values[to]! + change })[from]!;
        };
        expect((near(1e-4) - near(-1e-4)) / 2e-4, `${from} = ${formula(rule)}`).toBeCloseTo(slope, 5);
      }
    }
  });

  it.each(ROUNDS)('%s: the blame that arrives is the measured slope of the loss, and so is the sum over all routes', (id) => {
    for (const round of rounds(id)) {
      finish(round, { hut: ready, tile: right }, seeded(1));
      for (const weight of Object.keys(round.weights)) {
        expect(blame(round, weight)).toBe(round.final[weight]);
        expect(nudge(round, weight)).toBeCloseTo(blame(round, weight), 5);
        const paths = routes(round, weight).map((route) => route.reduce((value, trail) => value * trail.slope, 1));
        expect(paths.reduce((a, b) => a + b, 0)).toBeCloseTo(blame(round, weight), 9);
      }
    }
  });

  it.each(ROUNDS)('%s: a hut that runs too early costs legs, but never makes the blame wrong', (id) => {
    for (const seed of SEEDS) {
      const round = newRound(id, seeded(seed));
      round.legs = 1000;
      finish(round, { hut: anyHut, tile: right }, seeded(seed + 500));
      for (const { id: name } of round.huts) expect(blame(round, name)).toBe(round.final[name]);
      const runs = round.trails.reduce((all, trail) => all + trail.runs, 0);
      expect(1000 - round.legs).toBe(runs);
      expect(runs).toBeGreaterThanOrEqual(round.par);
    }
  });

  it('a step of gradient descent with the blame lowers the loss', () => {
    for (const id of ROUNDS) {
      for (const round of rounds(id)) {
        const { before, after } = descend(finish(round, { hut: ready, tile: right }, seeded(1)));
        expect(before).toBe(round.values[LOSS]);
        expect(after).toBeLessThan(0.9 * before);
      }
    }
  });
});

describe('the rounds', () => {
  it.each(ROUNDS)('%s: small whole numbers, one right slope among three or four, and huts listed in a correct order', (id) => {
    for (const round of rounds(id)) {
      const order = round.huts.map((each) => each.id);
      expect(order[0]).toBe(LOSS);
      for (const trail of round.trails) {
        expect(order.indexOf(trail.from)).toBeLessThan(order.indexOf(trail.to));
        if (trail.signed) continue;
        expect(trail.tiles.length).toBe(kind(round, trail) === 'relu' ? 3 : 4);
        expect(trail.tiles.filter((tile) => tile.slip === null).map((tile) => tile.value)).toEqual([trail.slope]);
        expect(new Set(trail.tiles.map((tile) => tile.value)).size).toBe(trail.tiles.length);
      }
      for (const value of [...Object.values(round.values), ...Object.values(round.final)]) {
        expect(Number.isInteger(value)).toBe(true);
        expect(Math.abs(value)).toBeLessThanOrEqual(200);
      }
      expect(round.legs).toBe(round.par + SPARE[id]);
      expect(needed(round)).toBe(round.par);
      for (const { id: name, x } of round.huts) {
        expect(x).toBeGreaterThan(0.1);
        expect(x).toBeLessThan(0.9);
        expect(isWeight(round, name)).toBe(trailsFrom(round, name).length === 0);
      }
    }
  });

  it('each adds one thing: no fork, a fork, exactly one closed gate, two forks where the highest hut is not next', () => {
    const forks = (round: Round) => round.huts.filter((each) => trailsTo(round, each.id).length > 1).length;
    for (const seed of SEEDS) {
      const [trail, fork, gates, order] = ROUNDS.map((id) => newRound(id, seeded(seed))) as [Round, Round, Round, Round];
      expect([forks(trail), forks(fork), forks(gates), forks(order)]).toEqual([0, 1, 1, 2]);
      const closed = (round: Round) => round.trails.filter((each) => each.slope === 0).length;
      expect([closed(trail), closed(fork), closed(gates), closed(order)]).toEqual([0, 0, 1, 0]);
      expect(order.trails.every((each) => each.signed)).toBe(true);
      for (const round of [fork, gates, order]) expect(wasted(finish(round, { hut: highest, tile: right }, seeded(1)))).toBeGreaterThan(0);
    }
  });

  it('a seed repeats a round, and seeds differ', () => {
    expect(newRound('fork', seeded(5))).toEqual(newRound('fork', seeded(5)));
    for (const id of ROUNDS) expect(new Set(rounds(id).map((round) => JSON.stringify(round.values))).size).toBeGreaterThan(20);
  });
});

describe('moves', () => {
  it('a closed gate stops the blame, and nobody has to run behind it', () => {
    for (const round of rounds('gates')) {
      const gate = round.trails.find((trail) => trail.slope === 0)!;
      send(round, LOSS);
      send(round, 'p');
      const before = round.legs;
      const run = pick(round, gate, gate.tiles.find((tile) => tile.slip === null)!)!;
      expect(run.arrived).toBe(0);
      expect(round.legs).toBe(before - 1);
      expect(complete(round, gate.to)).toBe(true);
      expect(holding(round, gate.to)).toBe(false);
      expect(explainRuns(round, [run])).toContain('The gate is closed');
      expect(explainIdle(round, gate.to)).toContain('blame of 0');
    }
  });

  it('a wrong slope costs one leg, moves nobody and cannot be picked twice', () => {
    const round = newRound('trail', seeded(3));
    const trail = asking(round, LOSS)!;
    const wrong = trail.tiles.find((tile) => tile.slip !== null)!;
    expect(pick(round, trail, wrong)).toBeNull();
    expect([wasted(round), round.wrong, trail.sent, trail.signed]).toEqual([1, 1, 0, false]);
    expect(() => pick(round, trail, wrong)).toThrow();
    expect(send(round, LOSS)).toEqual([]);
  });

  it('running early sends a second runner over the same trails, and says so', () => {
    const round = newRound('fork', seeded(4));
    for (const id of [LOSS, 'p', 'q']) for (let trail = asking(round, id); trail; trail = asking(round, id)) pick(round, trail, right(round, trail, trail.tiles, seeded(1)));
    expect(complete(round, 'h')).toBe(false);
    const down = asking(round, 'h')!;
    const early = pick(round, down, right(round, down, down.tiles, seeded(1)))!;
    expect(early).toMatchObject({ hasty: true, late: false });
    expect(explainRuns(round, [early])).toContain('nothing has come from r yet');
    expect(wasted(round)).toBe(1);
    const other = asking(round, 'r')!;
    pick(round, other, right(round, other, other.tiles, seeded(1)));
    const [late] = send(round, 'h');
    expect(late).toMatchObject({ late: true, hasty: false });
    expect(late!.carried + early.carried).toBe(round.final['h']);
    expect(wasted(round)).toBe(1);
  });

  it('ends when the blame is home, or as soon as the legs cannot be enough', () => {
    for (const id of ROUNDS) {
      const good = finish(newRound(id, seeded(9)), { hut: ready, tile: right }, seeded(1));
      expect([won(good), good.legs, points(good)]).toEqual([true, SPARE[id], POINTS]);
      expect(Object.keys(good.weights).every((name) => complete(good, name))).toBe(true);
    }
    const bad = finish(newRound('order', seeded(9)), { hut: newest, tile: right }, seeded(1));
    expect(won(bad)).toBe(false);
    expect(spare(bad)).toBeLessThan(0);
    expect(points(bad)).toBeLessThanOrEqual(15);
    expect(explainRound(bad).join(' ')).toContain('ran before all its runners were back');
  });
});

describe('the promise: the idea wins, and nothing else does', () => {
  it('a player who multiplies the right slopes and waits at every fork always gets full marks', () => {
    for (const seed of SEEDS) expect(total(play({ hut: ready, tile: right }, seed))).toBe(MAX_SCORE);
  });

  it('a learner who slips once in every round still gets three stars', () => {
    expect(stars(MAX_SCORE - ROUNDS.length * WASTE)).toBe(3);
  });

  it('two stars mean that the blame came home in every round', () => {
    const worst = ROUNDS.reduce((score, id) => score + POINTS - WASTE * SPARE[id], 0);
    expect(stars(worst)).toBe(2);
    expect(stars(3 * POINTS + 15)).toBe(1);
  });

  const table: [string, Player][] = [
    ['any hut and any slope', { hut: anyHut, tile: guess }],
    ['the right order, but any slope', { hut: ready, tile: guess }],
    ['the right order, but the value of the hut as its slope', { hut: ready, tile: drawnTo((trail, tile) => tile.slip === 'self' || tile.slip === 'half') }],
    ['the right order, but always 1 when it is there', { hut: ready, tile: drawnTo((_, tile) => tile.value === 1) }],
    ['the right order, but always the largest number', { hut: ready, tile: (_, __, left) => left.reduce((a, b) => (Math.abs(b.value) > Math.abs(a.value) ? b : a)) }],
    ['the right slopes, but always straight on from the hut just reached', { hut: newest, tile: right }],
    ['the right slopes, but first come, first served', { hut: oldest, tile: right }],
    ['the right slopes, but always the highest hut', { hut: highest, tile: right }],
    ['the right slopes, but any hut', { hut: anyHut, tile: right }],
  ];
  it.each(table)('%s', (name, player) => {
    const counts = starCounts(player);
    if (process.env.SHOW) console.log(name, counts, ROUNDS.map((_, i) => Math.round(SEEDS.reduce((all, seed) => all + points(play(player, seed)[i]!), 0) / SEEDS.length)));
    expect(counts[2]! + counts[3]!, counts.join(' ')).toBeLessThanOrEqual(0.1 * SEEDS.length);
  });
});

describe('the words', () => {
  it('numbers read like the rest of the course', () => {
    expect([show(-3), show(1200), show(0.0005), show(2.346)]).toEqual(['−3', '1,200', '0.0005', '2.35']);
    expect(product(-6, -2)).toBe('−6 × (−2) = 12');
    expect(sum([12, -4])).toBe('12 − 4');
  });

  it('every text is complete, in plain style, for every seed', () => {
    const texts: string[] = Object.values(TASKS);
    for (const id of ROUNDS) {
      for (const seed of SEEDS) {
        const rng = seeded(seed);
        const round = newRound(id, rng);
        for (const { rule } of round.huts) texts.push(formula(rule));
        for (const trail of round.trails) for (const tile of trail.tiles) if (tile.slip) texts.push(explainSlip(round, trail, tile));
        while (!round.done) {
          const id = any(round.huts.map((each) => each.id).filter((each) => holding(round, each)), rng);
          const runs = send(round, id);
          const trail = asking(round, id);
          if (trail && !round.done) runs.push(pick(round, trail, right(round, trail, trail.tiles, rng))!);
          texts.push(explainRuns(round, runs), ...round.huts.map((each) => explainIdle(round, each.id)));
        }
        texts.push(...explainRound(round));
        texts.push(...explainRound(finish(newRound(id, rng), { hut: ready, tile: right }, rng)));
      }
    }
    for (const text of texts) {
      expect(text.length).toBeGreaterThan(0);
      expect(text).not.toMatch(/undefined|NaN|null|!|n't|—|–| {2}|-\d|−0(?![.\d])/);
    }
  });
});
