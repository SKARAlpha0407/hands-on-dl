/** The logic behind the pages: what comes next, the filters, the prerequisite graph and the search. */
import { describe, expect, test } from 'vitest';
import curriculum from '../../data/curriculum.json';
import { cheatsheet } from '../../data/cheatsheet';
import { EMPTY, type State } from '../../lib/progress';
import { getDefaults, getSetupCheck, getSheets } from './cheatsheet';
import { DONE, matches, plain, type Choice, type Entry } from './filter';
import { ancestors, essentialEdges, firstFork, opensUp, ranges, type Node } from './graph';
import { whatNext, type LessonLink } from './next';
import { PLACES, SHEET } from './places';
import { findTerms, fits, kindOf } from './search';

const state = (part: Partial<State>): State => ({ ...EMPTY, ...part });

describe('what to do next', () => {
  const lessons: LessonLink[] = ['00-a', '01-b', '02-c', '03-d'].map((id, number) => ({ id, number, title: id, href: `/${id}/`, assignment: number < 2 ? `/task-${id}/` : null }));
  const today = '2026-12-10';
  /** The whole course is written, unless a test says otherwise. */
  const next = (lessons: LessonLink[], now: State, planned = lessons.length) => whatNext(lessons, now, planned, today);
  const quiz = { best: 1, total: 8, attempts: 1, date: '2026-12-01', missed: [] };

  test('nothing to offer without lessons', () => expect(next([], EMPTY)).toBeNull());
  test('a new visitor starts at the first lesson', () => expect(next(lessons, EMPTY)).toEqual({ kind: 'start', lesson: lessons[0] }));
  test('after a finished lesson comes the one behind it', () => {
    expect(next(lessons, state({ lessons: { '00-a': '2026-12-01', '01-b': '2026-12-02' } }))).toEqual({ kind: 'next', lesson: lessons[2] });
  });
  test('a lesson that was begun comes before a new one', () => {
    expect(next(lessons, state({ exercises: { '01-b/mse': '2026-12-02' } }))).toEqual({ kind: 'resume', lesson: lessons[1] });
    expect(next(lessons, state({ lessons: { '00-a': '2026-12-01' }, quizzes: { '02-c': quiz } }))).toEqual({ kind: 'resume', lesson: lessons[2] });
    expect(next(lessons, state({ review: { '01-b/q-1': { box: 1, due: '2026-12-03' } } }))).toEqual({ kind: 'resume', lesson: lessons[1] });
  });
  test('a trace in a finished lesson does not count', () => {
    expect(next(lessons, state({ lessons: { '01-b': '2026-12-01' }, quizzes: { '01-b': quiz } }))).toEqual({ kind: 'next', lesson: lessons[2] });
  });
  test('a skipped lesson is offered when the end is reached', () => {
    expect(next(lessons, state({ lessons: { '00-a': 'x', '02-c': 'x', '03-d': 'x' } }))).toEqual({ kind: 'next', lesson: lessons[1] });
  });
  test('everything finished', () => expect(next(lessons, state({ lessons: { '00-a': 'x', '01-b': 'x', '02-c': 'x', '03-d': 'x' } }))).toEqual({ kind: 'done' }));
  test('while more lessons are being written, nobody is sent to a capstone', () => {
    const finished = { lessons: { '00-a': 'x', '01-b': 'x', '02-c': 'x', '03-d': 'x' } };
    expect(next(lessons, state(finished), 22)).toEqual({ kind: 'assignment', lesson: lessons[1] });
    expect(next(lessons, state({ ...finished, assignments: { '01-b': 'x' } }), 22)).toEqual({ kind: 'assignment', lesson: lessons[0] });
    const tasks = { ...finished, assignments: { '00-a': 'x', '01-b': 'x' } };
    expect(next(lessons, state({ ...tasks, review: { '01-b/q': { box: 1, due: today } } }), 22)).toEqual({ kind: 'review' });
    expect(next(lessons, state({ ...tasks, review: { '01-b/q': { box: 1, due: '2026-12-11' } } }), 22)).toEqual({ kind: 'playground' });
    expect(next(lessons, state(tasks), 22)).toEqual({ kind: 'playground' });
  });
  test('progress in a lesson that does not exist here is ignored', () => {
    expect(next(lessons, state({ lessons: { '99-gone': 'x' }, exercises: { '98-gone/a': 'x' } }))).toEqual({ kind: 'start', lesson: lessons[0] });
  });
});

describe('filters', () => {
  const all: Choice = { q: '', part: '', show: '' };
  const entry: Entry = { key: 'a', words: plain('Gradient descent: walk downhill, Poincaré'), part: 'first-descent', ready: true };
  test('nothing chosen shows everything', () => expect(matches({ ...entry, ready: false }, all, false)).toBe(true));
  test('every word has to be there, in any order, without accents', () => {
    expect(matches(entry, { ...all, q: ' DOWNHILL  grad ' }, false)).toBe(true);
    expect(matches(entry, { ...all, q: 'poincare' }, false)).toBe(true);
    expect(matches(entry, { ...all, q: 'gradient uphill' }, false)).toBe(false);
  });
  test('part and state', () => {
    expect(matches(entry, { ...all, part: 'base-camp' }, false)).toBe(false);
    expect(matches({ ...entry, ready: false }, { ...all, show: 'ready' }, false)).toBe(false);
    expect(matches(entry, { ...all, show: 'todo' }, false)).toBe(true);
    expect(matches(entry, { ...all, show: 'todo' }, true)).toBe(false);
    expect(matches({ ...entry, ready: false }, { ...all, show: 'todo' }, false)).toBe(false);
    expect(matches(entry, { ...all, show: 'done' }, true)).toBe(true);
  });
  test('done means something else for a game', () => {
    expect(DONE.games!(state({ games: { a: { score: 1, stars: 0 } } }), 'a')).toBe(false);
    expect(DONE.games!(state({ games: { a: { score: 1, stars: 1 } } }), 'a')).toBe(true);
  });
});

describe('the prerequisite graph', () => {
  const small: Node[] = [{ id: 'a', needs: [] }, { id: 'b', needs: ['a'] }, { id: 'c', needs: ['a', 'b'] }, { id: 'd', needs: ['b'] }];
  test('leaves out a line that follows from others', () => {
    expect(essentialEdges(small)).toEqual([{ from: 'a', to: 'b' }, { from: 'b', to: 'c' }, { from: 'b', to: 'd' }]);
    expect([...ancestors(small, 'c')].sort()).toEqual(['a', 'b']);
    expect(opensUp(small, 'b')).toEqual(['c', 'd']);
    expect(firstFork(small)).toEqual({ at: 'b', to: ['c', 'd'] });
    expect(firstFork(small.slice(0, 3))).toBeNull();
  });
  test('refuses a circle and an unknown lesson', () => {
    expect(() => ancestors([{ id: 'a', needs: ['b'] }, { id: 'b', needs: ['a'] }], 'a')).toThrow('circle');
    expect(() => ancestors([{ id: 'a', needs: ['z'] }], 'a')).toThrow('"z", which is not a lesson');
  });
  test('says numbers briefly', () => {
    expect(ranges([3, 0, 1, 2, 5])).toBe('0 to 3 and 5');
    expect(ranges([1, 2])).toBe('1 and 2');
    expect(ranges([])).toBe('');
  });

  const course: Node[] = curriculum.lessons.map(({ id, prerequisites }) => ({ id, needs: prerequisites }));
  test('the drawn lines mean the same as the syllabus', () => {
    const drawn = essentialEdges(course);
    const again: Node[] = course.map(({ id }) => ({ id, needs: drawn.filter((edge) => edge.to === id).map((edge) => edge.from) }));
    for (const { id } of course) expect(ancestors(again, id)).toEqual(ancestors(course, id));
    expect(drawn.length).toBeLessThan(course.flatMap((node) => node.needs).length);
  });
  test('every lesson has a place on the map, and none sits on another', () => {
    const places = course.map(({ id }) => ({ id, ...PLACES[id]! }));
    expect(Object.keys(PLACES).sort()).toEqual(course.map(({ id }) => id).sort());
    for (const [i, a] of places.entries()) {
      expect(a.x > 60 && a.x < SHEET.width - 60 && a.y > 50 && a.y < SHEET.height - 50, a.id).toBe(true);
      for (const b of places.slice(i + 1)) expect(Math.hypot(a.x - b.x, a.y - b.y), `${a.id} and ${b.id}`).toBeGreaterThan(110);
    }
  });
});

describe('search', () => {
  test('knows what a page is from its address, with and without a base path', () => {
    expect(kindOf('/hands-on-dl/lessons/04-gradient-descent/#steps')).toBe('lessons');
    expect(kindOf('/lessons/04-gradient-descent/')).toBe('lessons');
    expect(kindOf('/games/downhill/')).toBe('games');
    for (const address of ['/', '/hands-on-dl/', '/lessons/', '/hands-on-dl/games/', '/cheatsheet/#save']) expect(kindOf(address)).toBe('reference');
  });
  const terms = ['Gradient', 'Gradient descent', 'Vanishing gradient', 'Loss'].map((term) => ({ term, also: term === 'Loss' ? ['cost'] : [], href: `#${term}` }));
  test('puts the exact term first, then terms that begin the same', () => {
    expect(findTerms(terms, 'gradient').map(({ term }) => term)).toEqual(['Gradient', 'Gradient descent', 'Vanishing gradient']);
    expect(findTerms(terms, 'COST').map(({ term }) => term)).toEqual(['Loss']);
    expect(findTerms(terms, 'descent gradient').map(({ term }) => term)).toEqual(['Gradient descent']);
    expect(findTerms(terms, 'g')).toEqual([]);
  });
  test('does not pass off a page with the word "q" as a match for "qqxzv"', () => {
    const page = (excerpt: string) => ({ excerpt, sub_results: [] });
    expect(fits(page('attention(<mark>q</mark>, k, v)'), 'qqxzv')).toBe(false);
    expect(fits(page('the <mark>gradients</mark> vanish'), 'gradient zzz')).toBe(true);
    expect(fits(page('we <mark>run</mark> it'), 'running')).toBe(true);
    expect(fits(page('<mark>(q,</mark> k)'), 'q')).toBe(true);
    expect(fits(page('nothing marked'), 'anything')).toBe(true);
  });
});

describe('the cheatsheet', () => {
  const sheets = getSheets();
  test('shows every region once, with code and output from both frameworks', () => {
    const shown = cheatsheet.flatMap((section) => section.topics.map((topic) => topic.region));
    expect(new Set(shown).size).toBe(shown.length);
    expect([...sheets.pytorch.regions.keys()].filter((region) => !['defaults', 'checks'].includes(region)).sort()).toEqual([...shown].sort());
    for (const region of shown) for (const sheet of Object.values(sheets)) expect(sheet.regions.get(region)!.output, region).not.toBe('');
  });
  test('the notes mark names from code, so that a sentence can be read', () => {
    const names = /\b(?:says (?:dim|axis)|write forward|import \w+|int\d+|float\d+|weight_decay|AdamW?|\w+\.\w+|\w+\([^)]*\))(?!\w)/;
    for (const { note = '', title } of cheatsheet.flatMap((section) => section.topics)) expect(note.replace(/`[^`]+`/g, ''), title).not.toMatch(names);
  });
  test('the outputs belong to the code as it is now', () => {
    const warn = console.warn;
    const said: unknown[] = [];
    console.warn = (text) => said.push(text);
    try {
      getSheets();
      expect(getSetupCheck().output).toContain('Everything works.');
    } finally {
      console.warn = warn;
    }
    expect(said).toEqual([]);
  });
  test('the defaults in the table really differ', () => {
    const rows = getDefaults(sheets);
    expect(rows.length).toBeGreaterThan(8);
    for (const { what, values } of rows) expect(values.pytorch, what).not.toBe(values.tensorflow);
  });
});
