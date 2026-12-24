import { describe, expect, it } from 'vitest';
import { optionOrder, shuffled } from '../../src/lib/quiz/shuffle';
import {
  currentQuestion, missedIn, restoreSession, retrySession, rightIn, startSession, turnOf, withAnswer,
} from '../../src/lib/quiz/session';

describe('shuffling', () => {
  it('gives every number once', () => {
    for (let length = 0; length < 9; length++) {
      expect(shuffled(length, `s${length}`).sort((a, b) => a - b)).toEqual(Array.from({ length }, (_, i) => i));
    }
  });
  it('is the same every time for one turn, and changes with the turn', () => {
    const turn = (name: string) => optionOrder('04-x', 'q-slope', name, 6);
    expect(turn('0')).toEqual(turn('0'));
    expect(new Set(['0', '1', '2', '3', '4', '5'].map((name) => turn(name).join()))).toHaveProperty('size', 6);
  });
  it('puts every option in every place about equally often', () => {
    const counts = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
    for (let i = 0; i < 4000; i++) optionOrder('04-x', `q${i}`, '0', 4).forEach((option, place) => counts[option]![place]!++);
    for (const row of counts) for (const count of row) expect(Math.abs(count - 1000)).toBeLessThan(150);
  });
  it('never starts an ordering question solved', () => {
    for (let i = 0; i < 2000; i++) expect(shuffled(3, `s${i}`, true)).not.toEqual([0, 1, 2]);
  });
});

describe('a sitting', () => {
  const ids = ['a', 'b', 'c'];
  const play = (answers: Record<string, boolean>, session = startSession(ids, 0)) =>
    Object.entries(answers).reduce((state, [id, right]) => withAnswer(state, id, right), session);

  it('asks each question once, in order', () => {
    let session = startSession(ids, 0);
    expect(currentQuestion(session)).toBe('a');
    session = withAnswer(session, 'a', true);
    expect(currentQuestion(session)).toBe('b');
    session = play({ b: false, c: true }, session);
    expect(currentQuestion(session)).toBeNull();
    expect(rightIn(session)).toBe(2);
    expect(missedIn(session)).toEqual(['b']);
  });

  it('keeps the first answer and ignores questions it does not know', () => {
    const session = withAnswer(withAnswer(play({ a: false }), 'a', true), 'zzz', true);
    expect(session.results).toEqual({ a: false });
  });

  it('retries only what was missed, until nothing is', () => {
    const retry = retrySession(play({ a: false, b: true, c: false }));
    expect(retry.queue).toEqual(['a', 'c']);
    expect(currentQuestion(retry)).toBe('a');
    expect(retrySession(play({ a: true, c: false }, retry)).queue).toEqual(['c']);
    expect(turnOf(retry)).not.toBe(turnOf(startSession(ids, 0)));
    expect(turnOf(retry)).not.toBe(turnOf(startSession(ids, 1)));
  });

  it('comes back after a reload', () => {
    const session = play({ a: true, b: false });
    expect(restoreSession(JSON.stringify(session), ids, 0)).toEqual(session);
  });

  it('starts fresh when what was saved does not fit', () => {
    const saved = JSON.stringify(play({ a: true }));
    const fresh = startSession(ids, 0);
    expect(restoreSession(null, ids, 0)).toEqual(fresh);
    expect(restoreSession('{oops', ids, 0)).toEqual(fresh);
    expect(restoreSession('7', ids, 0)).toEqual(fresh);
    expect(restoreSession(saved, ['a', 'b'], 0)).toEqual(startSession(['a', 'b'], 0));
    expect(restoreSession(saved, ids, 1)).toEqual(startSession(ids, 1));
    expect(restoreSession(JSON.stringify(retrySession(play({ a: false }))), ids, 0)).toEqual(fresh);
    expect(restoreSession(JSON.stringify({ ...fresh, results: { a: 'yes', zzz: true } }), ids, 0)).toEqual(fresh);
  });
});
