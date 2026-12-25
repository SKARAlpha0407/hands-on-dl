import { describe, expect, it } from 'vitest';
import { seeded, type Rng } from '../../lib/nn/random';
import { apply, emptyNotebook, judge, makeRound, MAX_SCORE, POINTS, ROUNDS, stars, type Move, type Note, type Notebook } from './logic';

const SEEDS = Array.from({ length: 2000 }, (_, i) => i);
type Player = (note: Note, book: Notebook, step: number, rng: Rng) => Move;

function play(player: Player, seed: number): number {
  const rng = seeded(seed);
  const own = seeded(seed + 7919);
  let score = 0;
  for (let i = 0; i < ROUNDS; i++) {
    const round = makeRound(i, rng);
    let book = emptyNotebook();
    round.notes.forEach((note, step) => (book = apply(book, note, player(note, book, step, own))));
    score += judge(round, book).filter((r) => r.right).length * POINTS;
  }
  return score;
}

const SLOT = { bunk: 0, supper: 1, boots: 2, mood: 2 } as const;
const gated = (correct: 'write' | 'blend', mood: 'write' | 'blend'): Player => (note) =>
  note.topic === 'chatter' ? { kind: 'pass' } : { kind: note.topic === 'mood' ? mood : correct, slot: SLOT[note.topic] };

const careless: Record<string, Player> = {
  'lets everything pass': () => ({ kind: 'pass' }),
  'writes every note in turn': (_, __, step) => ({ kind: 'write', slot: step % 3 }),
  'blends every note in turn': (_, __, step) => ({ kind: 'blend', slot: step % 3 }),
  'fills the slots and stops': (_, __, step) => (step < 3 ? { kind: 'write', slot: step } : { kind: 'pass' }),
  'keeps one slot for the newest': () => ({ kind: 'write', slot: 0 }),
  'presses at random': (_, __, ___, rng) => {
    const pick = Math.floor(rng() * 7);
    return pick === 6 ? { kind: 'pass' } : { kind: pick < 3 ? 'write' : 'blend', slot: pick % 3 };
  },
};

describe('Pocket Notebook', () => {
  it('gives all points to a player who keeps, overwrites and blends where each is needed', () => {
    for (const seed of SEEDS) expect(play(gated('write', 'blend'), seed)).toBe(MAX_SCORE);
    expect(stars(MAX_SCORE)).toBe(3);
  });

  it.each(Object.keys(careless))('gives at most one star to a player who %s', (name) => {
    for (const seed of SEEDS) expect(stars(play(careless[name]!, seed))).toBeLessThanOrEqual(1);
  });

  it('gives two stars at most without blending, or without overwriting', () => {
    for (const seed of SEEDS) {
      expect(play(gated('write', 'write'), seed)).toBe(700);
      expect(stars(play(gated('blend', 'blend'), seed))).toBe(2);
    }
    expect(stars(700)).toBe(2);
  });

  it('makes a blend of two different things unreadable', () => {
    const note = (topic: 'bunk' | 'mood', value: number): Note => ({ topic, value, text: '' });
    const book = apply(apply(emptyNotebook(), note('bunk', 4), { kind: 'write', slot: 0 }), note('mood', 8), { kind: 'blend', slot: 0 });
    expect(book[0]).toEqual({ topic: 'mixed', value: 6 });
  });
});
