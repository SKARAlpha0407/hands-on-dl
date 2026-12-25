import { describe, expect, it } from 'vitest';
import { seeded } from '../../lib/nn/random';
import { emptyFields, judge, MAX_SCORE, release, ROUNDS, scatter, starsFor, towards, type Field, type Round } from './logic';

type Player = (round: Round, rng: () => number) => Field[];

function play(player: Player, seed: number): number {
  const rng = seeded(seed);
  return ROUNDS.reduce((sum, round) => {
    const frames = release(round, player(round, rng), scatter(rng), rng);
    return sum + judge(round, frames.at(-1)!).points;
  }, 0);
}

const SEEDS = [1, 7, 20, 1000, 5000, 90210];
const every = (make: (round: Round, grid: number, rng: () => number) => Field): Player => (round, rng) =>
  round.phases.map((p) => make(round, p.grid, rng));

describe('Comb the Field', () => {
  it('gives three stars for arrows that point to the nearest part of the shape', () => {
    for (const seed of SEEDS) {
      const score = play(every((round, grid) => towards(grid, round.targets)), seed);
      expect(score).toBeLessThanOrEqual(MAX_SCORE);
      expect(starsFor(score)).toBe(3);
    }
  });

  const ignoring: Record<string, Player> = {
    'does nothing': emptyFields,
    'combs everything one way': every((_, grid) => Array(grid * grid).fill(0)),
    'combs at random': every((_, grid, rng) => Array.from({ length: grid * grid }, () => Math.floor(rng() * 8))),
    'sends everything to the middle': every((_, grid) => towards(grid, [{ x: 3, y: 3 }])),
    'sends everything to one part of the shape': every((round, grid) => towards(grid, [round.targets[0]!])),
  };
  for (const [name, player] of Object.entries(ignoring)) {
    it(`gives at most one star to a player who ${name}`, () => {
      for (const seed of SEEDS) expect(starsFor(play(player, seed))).toBeLessThanOrEqual(1);
    });
  }

  it('needs both fields in the last round', () => {
    const round = ROUNDS[2]!;
    const good = round.phases.map((p) => towards(p.grid, round.targets));
    for (const seed of SEEDS) {
      for (const k of [0, 1]) {
        const rng = seeded(seed);
        const fields = emptyFields(round);
        fields[k] = good[k]!;
        expect(judge(round, release(round, fields, scatter(rng), rng).at(-1)!).points).toBeLessThan(65);
      }
    }
  });
});
