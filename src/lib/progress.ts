/**
 * The learner's progress. It lives in this browser's localStorage and nowhere else.
 *
 * - Reading never throws. Corrupt data, blocked storage and data from a newer version of the site all
 *   give a usable state, and data we could not read in full is copied to a backup key before the first
 *   write replaces it.
 * - When the browser refuses to store anything, progress still works until the page is closed.
 * - Every change starts from what is in storage now, so two open tabs do not undo each other's work.
 * - Safe to import on the server: nothing touches the browser until a function is called.
 */
import { addDays, isDay, localDate } from './quiz/dates';
import { answered, LEARNED, missedCard, WAITS, type Card } from './quiz/leitner';

export const STORAGE_KEY = 'hodl:v1';
export const BACKUP_KEY = 'hodl:v1:backup';
export const VERSION = 1;

export interface QuizRecord {
  /** The best score so far, and the number of questions in the quiz it was reached in. */
  best: number;
  total: number;
  /** Finished attempts. */
  attempts: number;
  /** The day of the latest attempt, and the ids of the questions missed in it. */
  date: string;
  missed: string[];
}
export interface GameRecord { score: number; stars: number }

export interface State {
  version: number;
  /** Lesson id to the day it was marked as done. */
  lessons: Record<string, string>;
  /** Lesson id to the results of its end-of-lesson quiz. */
  quizzes: Record<string, QuizRecord>;
  /** Game slug to the best score and the most stars. */
  games: Record<string, GameRecord>;
  /** "lesson/exercise" to the day it was first solved. */
  exercises: Record<string, string>;
  /** Lesson id to the day its assignment was finished. */
  assignments: Record<string, string>;
  /** "lesson/question" to its place in the review schedule. */
  review: Record<string, Card>;
  /** The days on which something was learned, oldest first. */
  days: string[];
}

/** What each thing is worth. A repeat only counts for what it adds. */
export const XP = { lesson: 50, quizPoint: 5, star: 10, exercise: 15, assignment: 100, learned: 5 } as const;

/* ---------- Reading data we cannot trust ---------- */

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);
const isCount = (value: unknown): value is number => Number.isInteger(value) && (value as number) >= 0;
const NAME = /^[a-z0-9][\w-]{0,99}$/i;
const PAIR = /^[a-z0-9][\w-]{0,99}\/[a-z0-9][\w-]{0,99}$/i;

function pick<T>(source: unknown, key: RegExp, read: (value: unknown) => T | undefined): Record<string, T> {
  const found: Record<string, T> = {};
  if (!isObject(source)) return found;
  for (const [name, value] of Object.entries(source)) {
    const good = key.test(name) ? read(value) : undefined;
    if (good !== undefined) found[name] = good;
  }
  return found;
}

const readDay = (value: unknown) => (isDay(value) ? value : undefined);

function readQuiz(value: unknown): QuizRecord | undefined {
  if (!isObject(value) || !isCount(value.best) || !isCount(value.total) || value.total === 0) return undefined;
  return {
    best: Math.min(value.best, value.total),
    total: value.total,
    attempts: isCount(value.attempts) ? Math.max(1, value.attempts) : 1,
    date: isDay(value.date) ? value.date : '1970-01-01',
    missed: Array.isArray(value.missed) ? value.missed.filter((id) => typeof id === 'string' && NAME.test(id)) : [],
  };
}

function readGame(value: unknown): GameRecord | undefined {
  if (!isObject(value) || !Number.isFinite(value.score) || !isCount(value.stars)) return undefined;
  return { score: value.score as number, stars: Math.min(3, value.stars) };
}

function readCard(value: unknown): Card | undefined {
  if (!isObject(value) || !isCount(value.box) || value.box < 1 || value.box > LEARNED) return undefined;
  if (value.box === LEARNED) return { box: LEARNED, due: null };
  return isDay(value.due) ? { box: value.box, due: value.due } : undefined;
}

/** Keeps every part that makes sense and drops the rest. */
function readState(source: unknown): State {
  const data = isObject(source) ? source : {};
  return {
    version: VERSION,
    lessons: pick(data.lessons, NAME, readDay),
    quizzes: pick(data.quizzes, NAME, readQuiz),
    games: pick(data.games, NAME, readGame),
    exercises: pick(data.exercises, PAIR, readDay),
    assignments: pick(data.assignments, NAME, readDay),
    review: pick(data.review, PAIR, readCard),
    days: Array.isArray(data.days) ? [...new Set(data.days.filter(isDay))].sort() : [],
  };
}

function freeze<T>(value: T): T {
  if (typeof value === 'object' && value !== null && !Object.isFrozen(value)) {
    Object.freeze(value);
    Object.values(value).forEach(freeze);
  }
  return value;
}

/* ---------- The store ---------- */

/** Progress before anything has happened. */
export const EMPTY = freeze(readState(null));
const listeners = new Set<(state: State) => void>();

/** The text last seen in storage and what it says, so that reading twice costs nothing. */
let known: { text: string | null; state: State; /** Text to back up before it is replaced. */ rescue: string | null } | null = null;
/** Set while the browser refuses to store progress; it is then the only copy. */
let unsaved: State | null = null;

/** Throws when storage is blocked, and when it does not exist. */
const storage = (): Storage => globalThis.localStorage;

function read(text: string | null): NonNullable<typeof known> {
  if (text === null) return { text, state: EMPTY, rescue: null };
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return { text, state: EMPTY, rescue: text };
  }
  const understood = isObject(data) && typeof data.version === 'number' && data.version <= VERSION;
  return { text, state: freeze(readState(data)), rescue: understood ? null : text };
}

/** The current progress. It is frozen: change it through the functions below. */
export function getState(): Readonly<State> {
  if (unsaved) return unsaved;
  try {
    const text = storage().getItem(STORAGE_KEY);
    if (known?.text !== text || !known) known = read(text);
    return known.state;
  } catch {
    return EMPTY;
  }
}

function notify(): void {
  const state = getState();
  for (const listener of [...listeners]) {
    try {
      listener(state);
    } catch (error) {
      console.error(error); // One broken listener must not stop the others.
    }
  }
}

function save(next: State): void {
  const state = freeze(next);
  try {
    const store = storage();
    if (known?.rescue) store.setItem(BACKUP_KEY, known.rescue);
    const text = JSON.stringify(state);
    store.setItem(STORAGE_KEY, text);
    known = { text, state, rescue: null };
    unsaved = null;
  } catch {
    unsaved = state;
  }
  notify();
}

function change(edit: (draft: State, today: string) => void): void {
  const draft = structuredClone(getState()) as State;
  edit(draft, localDate());
  save(draft);
}

/** A change that counts as studying today. */
function study(edit: (draft: State, today: string) => void): void {
  change((draft, today) => {
    edit(draft, today);
    if (!draft.days.includes(today)) draft.days = [...draft.days, today].sort();
  });
}

const onStorage = (event: StorageEvent) => {
  if (event.key === STORAGE_KEY || event.key === null) notify();
};
const onPageShow = (event: PageTransitionEvent) => {
  if (event.persisted) notify();
};

/** Calls `fn` after every change, here or in another tab. Returns a function that stops it. */
export function subscribe(fn: (state: State) => void): () => void {
  if (listeners.size === 0) {
    globalThis.addEventListener?.('storage', onStorage);
    globalThis.addEventListener?.('pageshow', onPageShow);
  }
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
    if (listeners.size) return;
    globalThis.removeEventListener?.('storage', onStorage);
    globalThis.removeEventListener?.('pageshow', onPageShow);
  };
}

/** False when this browser will not keep progress after the page is closed. */
export function canSave(): boolean {
  const probe = 'hodl:probe';
  try {
    storage().setItem(probe, '1');
    storage().removeItem(probe);
    return unsaved === null;
  } catch {
    return false;
  }
}

/* ---------- Recording ---------- */

export function completeLesson(id: string): void {
  study((draft, today) => { draft.lessons[id] ??= today; });
}

export function uncompleteLesson(id: string): void {
  change((draft) => { delete draft.lessons[id]; });
}

const ratio = (quiz: { best: number; total: number }) => quiz.best / quiz.total;
const better = <T extends { best: number; total: number }>(a: T, b: T): T => (ratio(b) > ratio(a) ? b : a);

/** Stores a finished end-of-lesson quiz. Missed questions join the review and come back tomorrow. */
export function recordQuiz(id: string, result: { score: number; total: number; missed: string[] }): void {
  if (!(result.total > 0)) return;
  study((draft, today) => {
    const now = { best: Math.min(Math.max(0, result.score), result.total), total: result.total };
    const before = draft.quizzes[id];
    const best = before ? better(before, now) : now;
    draft.quizzes[id] = {
      best: best.best,
      total: best.total,
      attempts: (before?.attempts ?? 0) + 1,
      date: today,
      missed: [...result.missed],
    };
    for (const question of result.missed) draft.review[`${id}/${question}`] = missedCard(today);
  });
}

/** Stores the answer to a quick check inside a lesson. A miss joins the review. */
export function recordCheck(id: string, question: string, right: boolean): void {
  study((draft, today) => {
    if (!right) draft.review[`${id}/${question}`] = missedCard(today);
  });
}

/** Stores an answer given on the review page and moves the question to its next box. */
export function recordReview(key: string, right: boolean): void {
  study((draft, today) => {
    const card = draft.review[key];
    if (card) draft.review[key] = answered(card, right, today);
  });
}

/** Takes questions out of the review, for example because the course no longer has them. */
export function dropReviews(keys: readonly string[]): void {
  if (keys.length) change((draft) => { for (const key of keys) delete draft.review[key]; });
}

export function recordGame(slug: string, result: { score: number; stars: number }): void {
  study((draft) => {
    const before = draft.games[slug];
    const score = Number.isFinite(result.score) ? result.score : 0;
    const stars = Math.min(3, Math.max(0, Math.round(result.stars) || 0));
    draft.games[slug] = {
      score: before ? Math.max(before.score, score) : score,
      stars: Math.max(before?.stars ?? 0, stars),
    };
  });
}

export function recordExercise(id: string, exercise: string): void {
  study((draft, today) => { draft.exercises[`${id}/${exercise}`] ??= today; });
}

export function completeAssignment(id: string): void {
  study((draft, today) => { draft.assignments[id] ??= today; });
}

export function uncompleteAssignment(id: string): void {
  change((draft) => { delete draft.assignments[id]; });
}

/* ---------- Backup, restore, erase ---------- */

/** All progress as text, for a file that `importState` can read back. */
export function exportState(): string {
  return `${JSON.stringify({ app: 'hands-on-dl', exported: localDate(), ...getState() }, null, 2)}\n`;
}

export type ReadResult = { ok: true; state: State } | { ok: false; error: string };

/** Reads an exported file without changing anything. The error is a sentence for the learner. */
export function parseExport(json: string): ReadResult {
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    return { ok: false, error: 'That file is not a progress file. It may be damaged, or it may be the wrong file.' };
  }
  if (!isObject(data) || typeof data.version !== 'number' || !isObject(data.lessons)) {
    return { ok: false, error: 'That file is readable, but it does not hold progress from Hands on DL.' };
  }
  if (data.version > VERSION) {
    return { ok: false, error: 'That file comes from a newer version of this site. Reload this page, then try again.' };
  }
  return { ok: true, state: readState(data) };
}

const earliest = (a: string | undefined, b: string) => (a === undefined || b < a ? b : a);
/** The day a waiting question was last answered. */
const lastSeen = ({ box, due }: Card) => addDays(due!, -WAITS[box - 1]!);
/**
 * The card to keep of two for the same question: a learned one, whichever side has it, and else the one
 * answered last. A learned card holds no date, so a miss after it cannot be told from one before it.
 */
function keep(ours: Card, theirs: Card): Card {
  if (ours.due === null) return ours;
  if (theirs.due === null) return theirs;
  return lastSeen(theirs) > lastSeen(ours) ? theirs : ours;
}

/** Everything from both, and the better result where they differ. */
export function mergeStates(a: State, b: State): State {
  const merged = structuredClone(a) as State;
  for (const part of ['lessons', 'exercises', 'assignments'] as const) {
    for (const [id, day] of Object.entries(b[part])) merged[part][id] = earliest(merged[part][id], day);
  }
  for (const [id, theirs] of Object.entries(b.quizzes)) {
    const ours = merged.quizzes[id];
    if (!ours) { merged.quizzes[id] = { ...theirs, missed: [...theirs.missed] }; continue; }
    const { best, total } = better(ours, theirs);
    const latest = theirs.date > ours.date ? theirs : ours;
    merged.quizzes[id] = {
      best, total, attempts: Math.max(ours.attempts, theirs.attempts), date: latest.date, missed: [...latest.missed],
    };
  }
  for (const [slug, theirs] of Object.entries(b.games)) {
    const ours = merged.games[slug];
    merged.games[slug] = {
      score: Math.max(ours?.score ?? -Infinity, theirs.score),
      stars: Math.max(ours?.stars ?? 0, theirs.stars),
    };
  }
  for (const [key, theirs] of Object.entries(b.review)) {
    const ours = merged.review[key];
    merged.review[key] = { ...(ours ? keep(ours, theirs) : theirs) };
  }
  merged.days = [...new Set([...a.days, ...b.days])].sort();
  return merged;
}

/** Adds an exported file to the progress that is already here. Nothing here is lost. */
export function importState(json: string): ReadResult {
  const result = parseExport(json);
  if (!result.ok) return result;
  save(mergeStates(getState(), result.state));
  return { ok: true, state: getState() };
}

/** What else the learner leaves behind: edits to exercises (pyodide/saved-code.ts) and the framework tab (code/framework.ts). */
const CODE_PREFIX = 'hodl:code:';
const FRAMEWORK_KEY = 'hodl:framework';
/** Quizzes that were begun, kept in sessionStorage by components/quiz/quiz.ts. */
const QUIZ_PREFIX = 'hodl:quiz:';

/** The keys that start with `prefix`. None when the storage is blocked. */
function keysOf(store: () => Storage, prefix: string): string[] {
  try {
    const all = store();
    return Array.from({ length: all.length }, (_, index) => all.key(index)).filter((key): key is string => key !== null && key.startsWith(prefix));
  } catch {
    return [];
  }
}

/** The number of exercises whose code the learner has changed in this browser. An exported file does not hold them. */
export const savedCodeCount = (): number => keysOf(storage, CODE_PREFIX).length;

/**
 * Erases everything the learner has done in this browser: progress and its safety copy, edited exercise
 * code, unfinished quizzes, and the chosen framework. The colour theme stays, because it is a setting and not a trace of study.
 */
export function reset(): void {
  known = null;
  unsaved = null;
  try {
    const store = storage();
    for (const key of [STORAGE_KEY, BACKUP_KEY, FRAMEWORK_KEY, ...keysOf(storage, CODE_PREFIX)]) store.removeItem(key);
  } catch {
    unsaved = EMPTY;
  }
  const session = () => globalThis.sessionStorage;
  for (const key of keysOf(session, QUIZ_PREFIX)) session().removeItem(key);
  notify();
}

/* ---------- Derived ---------- */

const count = (record: object) => Object.keys(record).length;
const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);

export const totalStars = (state: State): number => sum(Object.values(state.games).map((game) => game.stars));
const learnedCount = (state: State) => Object.values(state.review).filter((card) => card.box === LEARNED).length;
const fullMarks = (state: State) => Object.values(state.quizzes).filter((quiz) => quiz.best === quiz.total).length;

export function xp(state: State): number {
  return count(state.lessons) * XP.lesson
    + sum(Object.values(state.quizzes).map((quiz) => quiz.best)) * XP.quizPoint
    + totalStars(state) * XP.star
    + count(state.exercises) * XP.exercise
    + count(state.assignments) * XP.assignment
    + learnedCount(state) * XP.learned;
}

/** Days in a row up to today. A streak is still alive if today has not been used yet. */
export function streak(state: State, today: string | Date = new Date()): number {
  const days = new Set(state.days);
  let day = typeof today === 'string' ? today : localDate(today);
  if (!days.has(day)) day = addDays(day, -1);
  let length = 0;
  for (; days.has(day); day = addDays(day, -1)) length++;
  return length;
}

export function longestStreak(state: State): number {
  let longest = 0;
  let run = 0;
  let before = '';
  for (const day of state.days) {
    run = before && addDays(before, 1) === day ? run + 1 : 1;
    longest = Math.max(longest, run);
    before = day;
  }
  return longest;
}

export interface Badge {
  id: string;
  title: string;
  /** How to earn it, as an instruction. */
  how: string;
  earned: boolean;
  /** Progress towards it; `have` never goes past `need`. */
  have: number;
  need: number;
}

type Rule = readonly [id: string, title: string, how: string, need: number, have: (state: State) => number];
const lessonsDone = (state: State) => count(state.lessons);
const RULES: readonly Rule[] = [
  ['first-steps', 'First steps', 'Finish one lesson.', 1, lessonsDone],
  ['steady-pace', 'Steady pace', 'Finish 5 lessons.', 5, lessonsDone],
  ['long-hike', 'Long hike', 'Finish 10 lessons.', 10, lessonsDone],
  ['valley-floor', 'Valley floor', 'Finish 20 lessons.', 20, lessonsDone],
  ['clean-sheet', 'Clean sheet', 'Get every question right in a lesson quiz.', 1, fullMarks],
  ['sure-footed', 'Sure-footed', 'Get full marks in 5 lesson quizzes.', 5, fullMarks],
  ['star-gazer', 'Stargazer', 'Win all three stars in a game.', 3, (state) => Math.max(0, ...Object.values(state.games).map((game) => game.stars))],
  ['constellation', 'Constellation', 'Collect 15 stars across the games.', 15, totalStars],
  ['tinkerer', 'Tinkerer', 'Solve 10 coding exercises in the browser.', 10, (state) => count(state.exercises)],
  ['builder', 'Builder', 'Finish one assignment.', 1, (state) => count(state.assignments)],
  ['workshop', 'Workshop', 'Finish 5 assignments.', 5, (state) => count(state.assignments)],
  ['three-days', 'Three days out', 'Study on 3 days in a row.', 3, longestStreak],
  ['full-week', 'A week on the trail', 'Study on 7 days in a row.', 7, longestStreak],
  ['it-stuck', 'It stuck', 'Take 10 missed questions through every review box.', 10, learnedCount],
];

export function badges(state: State): Badge[] {
  return RULES.map(([id, title, how, need, measure]) => {
    const have = Math.min(need, measure(state));
    return { id, title, how, need, have, earned: have >= need };
  });
}
