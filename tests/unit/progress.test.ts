import { beforeEach, describe, expect, it, vi } from 'vitest';
import { signs } from '../../src/components/quiz/badge-signs';
import { trailText } from '../../src/components/quiz/progress-page';
import curriculum from '../../src/data/curriculum.json';
import { LEARNED } from '../../src/lib/quiz/leitner';
import type * as Progress from '../../src/lib/progress';

class FakeStorage {
  items = new Map<string, string>();
  mode: 'ok' | 'full' | 'blocked' = 'ok';
  #guard() { if (this.mode === 'blocked') throw new DOMException('blocked', 'SecurityError'); }
  getItem(key: string) { this.#guard(); return this.items.get(key) ?? null; }
  setItem(key: string, value: string) {
    this.#guard();
    if (this.mode === 'full') throw new DOMException('full', 'QuotaExceededError');
    this.items.set(key, String(value));
  }
  removeItem(key: string) { this.#guard(); this.items.delete(key); }
  get length() { this.#guard(); return this.items.size; }
  key(index: number) { this.#guard(); return [...this.items.keys()][index] ?? null; }
}

let storage: FakeStorage;
let page: EventTarget;
/** A new page: the module starts from what is in storage. */
const open = async (): Promise<typeof Progress> => {
  vi.resetModules();
  return import('../../src/lib/progress');
};
const saved = () => JSON.parse(storage.items.get('hodl:v1')!);
const on = (year: number, month: number, day: number, hour = 12) => vi.setSystemTime(new Date(year, month - 1, day, hour));

beforeEach(() => {
  storage = new FakeStorage();
  page = new EventTarget();
  vi.stubGlobal('localStorage', storage);
  vi.stubGlobal('addEventListener', page.addEventListener.bind(page));
  vi.stubGlobal('removeEventListener', page.removeEventListener.bind(page));
  vi.useFakeTimers({ toFake: ['Date'] });
  on(2026, 12, 23);
  return () => { vi.useRealTimers(); vi.unstubAllGlobals(); };
});

describe('recording', () => {
  it('starts empty and writes nothing until something happens', async () => {
    const p = await open();
    expect(p.getState()).toEqual({ version: 1, lessons: {}, quizzes: {}, games: {}, exercises: {}, assignments: {}, review: {}, days: [] });
    expect(storage.items.size).toBe(0);
  });

  it('keeps lessons with the local day, and can undo them', async () => {
    const p = await open();
    on(2026, 12, 23, 23);
    p.completeLesson('04-gradient-descent');
    on(2026, 12, 25);
    p.completeLesson('04-gradient-descent');
    expect(p.getState().lessons).toEqual({ '04-gradient-descent': '2026-12-23' });
    expect(p.getState().days).toEqual(['2026-12-23', '2026-12-25']);
    p.uncompleteLesson('04-gradient-descent');
    expect(p.getState().lessons).toEqual({});
    p.uncompleteLesson('never-done');
  });

  it('keeps the best quiz score and the latest misses, and sends misses to the review', async () => {
    const p = await open();
    p.recordQuiz('04-x', { score: 7, total: 10, missed: ['a', 'b', 'c'] });
    p.recordQuiz('04-x', { score: 5, total: 10, missed: ['a'] });
    expect(p.getState().quizzes['04-x']).toEqual({ best: 7, total: 10, attempts: 2, date: '2026-12-23', missed: ['a'] });
    expect(p.getState().review).toEqual(Object.fromEntries(['a', 'b', 'c'].map((id) => [`04-x/${id}`, { box: 1, due: '2026-12-24' }])));
    p.recordQuiz('04-x', { score: 10, total: 10, missed: [] });
    expect(p.getState().quizzes['04-x']).toMatchObject({ best: 10, attempts: 3, missed: [] });
  });

  it('compares scores fairly when a quiz has gained questions', async () => {
    const p = await open();
    p.recordQuiz('04-x', { score: 8, total: 8, missed: [] });
    p.recordQuiz('04-x', { score: 9, total: 12, missed: [] });
    expect(p.getState().quizzes['04-x']).toMatchObject({ best: 8, total: 8 });
  });

  it('ignores a quiz without questions and a score past the total', async () => {
    const p = await open();
    p.recordQuiz('04-x', { score: 0, total: 0, missed: [] });
    expect(p.getState().quizzes).toEqual({});
    p.recordQuiz('04-x', { score: 99, total: 10, missed: [] });
    expect(p.getState().quizzes['04-x']!.best).toBe(10);
  });

  it('keeps the best of every game', async () => {
    const p = await open();
    p.recordGame('downhill', { score: 40, stars: 2 });
    p.recordGame('downhill', { score: 70, stars: 1 });
    p.recordGame('odd', { score: NaN, stars: 9 });
    expect(p.getState().games).toEqual({ downhill: { score: 70, stars: 2 }, odd: { score: 0, stars: 3 } });
  });

  it('keeps exercises and assignments', async () => {
    const p = await open();
    p.recordExercise('04-x', 'mse_loss');
    p.completeAssignment('04-x');
    p.completeAssignment('05-y');
    p.uncompleteAssignment('05-y');
    expect(p.getState()).toMatchObject({ exercises: { '04-x/mse_loss': '2026-12-23' }, assignments: { '04-x': '2026-12-23' } });
    expect(p.getState().assignments).not.toHaveProperty('05-y');
  });

  it('moves a question through the review', async () => {
    const p = await open();
    p.recordCheck('04-x', 'q1', true);
    expect(p.getState().review).toEqual({});
    p.recordCheck('04-x', 'q1', false);
    p.recordReview('04-x/q1', true); // the same day: too early to move up
    expect(p.getState().review['04-x/q1']).toEqual({ box: 1, due: '2026-12-24' });
    on(2026, 12, 24);
    p.recordReview('04-x/q1', true);
    expect(p.getState().review['04-x/q1']).toEqual({ box: 2, due: '2026-12-27' });
    p.recordReview('04-x/unknown', true);
    p.dropReviews(['04-x/q1']);
    expect(p.getState().review).toEqual({});
  });

  it('hands out a state that nobody can change by accident', async () => {
    const p = await open();
    p.completeLesson('04-x');
    expect(() => { (p.getState().lessons as Record<string, string>)['05-y'] = 'x'; }).toThrow(TypeError);
    expect(p.getState()).toBe(p.getState());
  });
});

describe('surviving bad storage', () => {
  it.each(['{oops', '', 'null', '7', '"text"', '[]', '{}', '{"version":1,"lessons":[1],"days":{"a":1}}'])('opens with %j in storage', async (text) => {
    storage.items.set('hodl:v1', text);
    const p = await open();
    expect(p.getState().lessons).toEqual({});
    p.completeLesson('04-x');
    expect(saved().lessons).toEqual({ '04-x': '2026-12-23' });
  });

  it('keeps a copy of text it could not read', async () => {
    storage.items.set('hodl:v1', '{"version":1,"lessons":{"04-x"');
    const p = await open();
    p.getState();
    expect(storage.items.has('hodl:v1:backup')).toBe(false);
    p.completeLesson('05-y');
    expect(storage.items.get('hodl:v1:backup')).toBe('{"version":1,"lessons":{"04-x"');
    p.completeLesson('06-z');
    expect(storage.items.get('hodl:v1:backup')).toBe('{"version":1,"lessons":{"04-x"');
  });

  it('keeps the good parts and drops the bad ones', async () => {
    storage.items.set('hodl:v1', JSON.stringify({
      version: 1,
      lessons: { '04-x': '2026-12-01', '05-y': true, '../bad': '2026-12-01', '06-z': '2026-02-31' },
      quizzes: { '04-x': { best: 12, total: 10 }, '05-y': { best: 1, total: 0 }, '06-z': 'no' },
      games: { a: { score: 1, stars: 8 }, b: { score: 'x', stars: 1 } },
      review: { '04-x/q': { box: 2, due: '2026-12-05' }, '04-x/r': { box: 9, due: '2026-12-05' }, 'no-slash': { box: 1, due: '2026-12-05' }, '04-x/s': { box: 1 } },
      days: ['2026-12-02', 'x', '2026-12-01', '2026-12-02'],
    }));
    const p = await open();
    expect(p.getState()).toEqual({
      version: 1, lessons: { '04-x': '2026-12-01' },
      quizzes: { '04-x': { best: 10, total: 10, attempts: 1, date: '1970-01-01', missed: [] } },
      games: { a: { score: 1, stars: 3 } }, exercises: {}, assignments: {},
      review: { '04-x/q': { box: 2, due: '2026-12-05' } }, days: ['2026-12-01', '2026-12-02'],
    });
  });

  it('reads what it can from a newer version, and backs the rest up before writing', async () => {
    const newer = JSON.stringify({ version: 2, lessons: { '04-x': '2026-12-01' }, quizzes: ['changed'], notes: { a: 1 } });
    storage.items.set('hodl:v1', newer);
    const p = await open();
    expect(p.getState().lessons).toEqual({ '04-x': '2026-12-01' });
    p.completeLesson('05-y');
    expect(Object.keys(saved().lessons)).toEqual(['04-x', '05-y']);
    expect(saved().version).toBe(1);
    expect(storage.items.get('hodl:v1:backup')).toBe(newer);
  });

  it.each(['blocked', 'full'] as const)('works for the visit when storage is %s', async (mode) => {
    storage.mode = mode;
    const p = await open();
    expect(p.canSave()).toBe(false);
    p.completeLesson('04-x');
    p.completeLesson('05-y');
    expect(Object.keys(p.getState().lessons)).toEqual(['04-x', '05-y']);
    storage.mode = 'ok';
    p.completeLesson('06-z');
    expect(Object.keys(saved().lessons)).toEqual(['04-x', '05-y', '06-z']);
    expect(p.canSave()).toBe(true);
  });

  it('works without any localStorage at all, as on the server', async () => {
    vi.stubGlobal('localStorage', undefined);
    vi.stubGlobal('addEventListener', undefined);
    const p = await open();
    const stop = p.subscribe(() => {});
    p.completeLesson('04-x');
    expect(p.getState().lessons).toHaveProperty('04-x');
    p.reset();
    expect(p.getState().lessons).toEqual({});
    stop();
  });
});

describe('several tabs and listeners', () => {
  it('starts every change from what is in storage now', async () => {
    const one = await open();
    one.completeLesson('04-x');
    const two = await open();
    two.completeLesson('05-y');
    one.completeLesson('06-z');
    expect(Object.keys(saved().lessons)).toEqual(['04-x', '05-y', '06-z']);
  });

  it('tells listeners about changes here and in other tabs, until they stop', async () => {
    const p = await open();
    const seen: number[] = [];
    const stop = p.subscribe((state) => seen.push(Object.keys(state.lessons).length));
    expect(seen).toEqual([]);
    p.completeLesson('04-x');
    storage.items.set('hodl:v1', JSON.stringify({ version: 1, lessons: { a: '2026-01-01', b: '2026-01-01' } }));
    page.dispatchEvent(Object.assign(new Event('storage'), { key: 'hodl:v1' }));
    page.dispatchEvent(Object.assign(new Event('storage'), { key: 'something-else' }));
    expect(seen).toEqual([1, 2]);
    stop();
    p.completeLesson('07-w');
    page.dispatchEvent(Object.assign(new Event('storage'), { key: null }));
    expect(seen).toEqual([1, 2]);
  });

  it('keeps telling the others when one listener breaks', async () => {
    const quiet = vi.spyOn(console, 'error').mockImplementation(() => {});
    const p = await open();
    const good = vi.fn();
    p.subscribe(() => { throw new Error('broken'); });
    p.subscribe(good);
    p.completeLesson('04-x');
    expect(good).toHaveBeenCalledOnce();
    expect(quiet).toHaveBeenCalledOnce();
    quiet.mockRestore();
  });
});

describe('export, import and reset', () => {
  it('goes out and comes back the same', async () => {
    const p = await open();
    p.completeLesson('04-x');
    p.recordQuiz('04-x', { score: 7, total: 10, missed: ['a'] });
    p.recordGame('downhill', { score: 40, stars: 2 });
    p.recordExercise('04-x', 'loss');
    p.completeAssignment('04-x');
    const before = p.getState();
    const file = p.exportState();
    expect(JSON.parse(file)).toMatchObject({ app: 'hands-on-dl', exported: '2026-12-23', version: 1 });
    p.reset();
    expect(storage.items.size).toBe(0);
    expect(p.getState().lessons).toEqual({});
    expect(p.importState(file)).toMatchObject({ ok: true });
    expect(p.getState()).toEqual(before);
    p.importState(file);
    expect(p.getState()).toEqual(before);
  });

  it('adds a file to what is here and keeps the better result', async () => {
    const p = await open();
    p.completeLesson('04-x');
    p.recordQuiz('04-x', { score: 7, total: 10, missed: ['a'] });
    p.recordGame('downhill', { score: 40, stars: 3 });
    const file = JSON.stringify({
      version: 1, lessons: { '04-x': '2026-12-01', '05-y': '2026-12-02' },
      quizzes: { '04-x': { best: 9, total: 10, attempts: 1, date: '2026-12-01', missed: ['b'] }, '05-y': { best: 3, total: 9, attempts: 1, date: '2026-12-02', missed: [] } },
      games: { downhill: { score: 90, stars: 1 } },
      review: { '04-x/a': { box: 3, due: '2026-12-20' }, '04-x/b': { box: 2, due: '2026-12-05' } },
      days: ['2026-12-01', '2026-12-02'],
    });
    p.importState(file);
    expect(p.getState()).toMatchObject({
      lessons: { '04-x': '2026-12-01', '05-y': '2026-12-02' },
      quizzes: { '04-x': { best: 9, total: 10, attempts: 1, date: '2026-12-23', missed: ['a'] }, '05-y': { best: 3 } },
      games: { downhill: { score: 90, stars: 3 } },
      // question a was missed here on the 23rd, after the file last saw it on the 13th
      review: { '04-x/a': { box: 1, due: '2026-12-24' }, '04-x/b': { box: 2, due: '2026-12-05' } },
      days: ['2026-12-01', '2026-12-02', '2026-12-23'],
    });
  });

  it('keeps a learned question learned, whichever side it is on', async () => {
    const p = await open();
    const learned = { box: LEARNED, due: null };
    const card = (value: object) => ({ ...p.EMPTY, review: { '04-x/a': value } }) as Progress.State;
    for (const waiting of [{ box: 4, due: '2026-12-23' }, { box: 1, due: '2027-01-02' }]) {
      for (const merged of [p.mergeStates(card(learned), card(waiting)), p.mergeStates(card(waiting), card(learned))]) {
        expect(merged.review['04-x/a']).toEqual(learned);
        expect(p.xp(merged)).toBe(p.XP.learned);
      }
    }
    expect(p.mergeStates(card(learned), card(learned)).review['04-x/a']).toEqual(learned);
  });

  it('erases progress, edited code and the framework, and leaves the theme and other sites alone', async () => {
    const p = await open();
    p.completeLesson('04-gradient-descent');
    const others = { 'hodl:theme': 'dark', other: 'x' };
    for (const [key, value] of Object.entries({ ...others, 'hodl:code:04-x/step': 'a', 'hodl:code:05-y/loss': 'b', 'hodl:code:06-z/mse': 'c', 'hodl:framework': 'tensorflow', 'hodl:v1:backup': '{' })) storage.setItem(key, value);
    const session = new FakeStorage();
    vi.stubGlobal('sessionStorage', session);
    for (const key of ['hodl:quiz:04-x', 'hodl:quiz:05-y', 'other']) session.setItem(key, '{}');
    expect(p.savedCodeCount()).toBe(3);
    p.reset();
    expect([...session.items.keys()]).toEqual(['other']);
    expect(p.savedCodeCount()).toBe(0);
    expect(p.getState()).toEqual(p.EMPTY);
    expect(Object.fromEntries(storage.items)).toEqual(others);
    storage.mode = 'blocked';
    expect(p.savedCodeCount()).toBe(0);
    p.reset();
  });

  it('refuses other files with a sentence, and changes nothing', async () => {
    const p = await open();
    p.completeLesson('04-x');
    const before = p.getState();
    for (const [text, reason] of [['{oops', /not a progress file/], ['[]', /does not hold progress/], ['{"version":1}', /does not hold progress/], ['{"version":2,"lessons":{}}', /newer version/]] as const) {
      const result = p.importState(text);
      expect(result.ok).toBe(false);
      expect(!result.ok && result.error).toMatch(reason);
    }
    expect(p.getState()).toEqual(before);
  });

  it('is not fooled by keys that mean something to JavaScript', async () => {
    const p = await open();
    p.importState('{"version":1,"lessons":{"__proto__":"2026-12-01","04-x":"2026-12-01"},"games":{"__proto__":{"score":1,"stars":3}}}');
    expect(Object.keys(p.getState().lessons)).toEqual(['04-x']);
    expect(({} as Record<string, unknown>).score).toBeUndefined();
  });
});

describe('derived numbers', () => {
  it('adds up experience points, and a repeat only adds what is new', async () => {
    const p = await open();
    expect(p.xp(p.getState())).toBe(0);
    p.completeLesson('04-x'); // 50
    p.recordQuiz('04-x', { score: 7, total: 10, missed: [] }); // 35
    p.recordGame('downhill', { score: 1, stars: 2 }); // 20
    p.recordExercise('04-x', 'loss'); // 15
    p.completeAssignment('04-x'); // 100
    expect(p.xp(p.getState())).toBe(220);
    p.completeLesson('04-x');
    p.recordQuiz('04-x', { score: 8, total: 10, missed: [] });
    p.recordGame('downhill', { score: 1, stars: 1 });
    expect(p.xp(p.getState())).toBe(225);
  });

  it('counts a streak up to today, and lets today still be open', async () => {
    const p = await open();
    const state = (days: string[]) => ({ ...p.getState(), days });
    expect(p.streak(state([]), '2026-12-23')).toBe(0);
    expect(p.streak(state(['2026-12-23']), '2026-12-23')).toBe(1);
    expect(p.streak(state(['2026-12-21', '2026-12-22']), '2026-12-23')).toBe(2);
    expect(p.streak(state(['2026-12-20', '2026-12-21']), '2026-12-23')).toBe(0);
    expect(p.streak(state(['2026-12-19', '2026-12-21', '2026-12-22', '2026-12-23']), '2026-12-23')).toBe(3);
    expect(p.streak(state(['2026-12-31', '2027-01-01']), new Date(2027, 0, 1, 0, 5))).toBe(2);
    expect(p.longestStreak(state(['2026-12-01', '2026-12-02', '2026-12-03', '2026-12-08', '2026-12-09']))).toBe(3);
    expect(p.longestStreak(state([]))).toBe(0);
  });

  it('gives badges with how far along they are, and keeps streak badges for good', async () => {
    const p = await open();
    const find = (id: string) => p.badges(p.getState()).find((badge) => badge.id === id)!;
    expect(p.badges(p.getState()).some((badge) => badge.earned)).toBe(false);
    for (const id of ['01-a', '02-b', '03-c']) p.completeLesson(id);
    expect(find('first-steps')).toMatchObject({ earned: true, have: 1, need: 1 });
    expect(find('steady-pace')).toMatchObject({ earned: false, have: 3, need: 5 });
    p.recordQuiz('01-a', { score: 9, total: 10, missed: [] });
    expect(find('clean-sheet').earned).toBe(false);
    p.recordQuiz('01-a', { score: 10, total: 10, missed: [] });
    expect(find('clean-sheet').earned).toBe(true);
    for (const day of [24, 25]) { on(2026, 12, day); p.recordExercise('01-a', `e${day}`); }
    on(2027, 2, 1);
    expect(p.streak(p.getState())).toBe(0);
    expect(find('three-days').earned).toBe(true);
    const ids = p.badges(p.getState()).map((badge) => badge.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(Object.keys(signs).sort(), 'each badge has a symbol of its own').toEqual([...ids].sort());
    expect(new Set(Object.values(signs)).size).toBe(ids.length);
    // A badge that shares its name with a part of the course, and asks for something else, confuses people.
    const parts = curriculum.parts.map((part) => part.title);
    expect(p.badges(p.EMPTY).filter((badge) => parts.includes(badge.title))).toEqual([]);
  });

  it('says how far down the trail one is, and claims the bottom only for the whole course', () => {
    expect(trailText(0, 1, 22, 'A')).toMatch(/where you start/);
    expect(trailText(1, 3, 22, 'B')).toBe('1 of 22 lessons finished. Next on the trail: B.');
    expect(trailText(1, 1, 22, undefined)).toBe('1 of 22 lessons finished. It is the only one that is ready so far, and more are being written.');
    expect(trailText(3, 3, 22, undefined)).toBe('3 of 22 lessons finished. Those are all that are ready so far, and more are being written.');
    expect(trailText(22, 22, 22, undefined)).toBe('All 22 lessons finished. You have reached the bottom of the loss curve.');
  });

  it('counts learned questions', async () => {
    const p = await open();
    const review = Object.fromEntries(Array.from({ length: 10 }, (_, i) => [`04-x/q${i}`, { box: LEARNED, due: null }]));
    const state = { ...p.getState(), review };
    expect(p.badges(state).find((badge) => badge.id === 'it-stuck')!.earned).toBe(true);
    expect(p.xp(state)).toBe(50);
  });
});
