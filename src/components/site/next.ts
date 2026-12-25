/** Which lesson to offer next. Pure, so that it can be tested; the home page feeds it the progress store. */
import type { State } from '../../lib/progress';
import { queueOf } from '../../lib/quiz/leitner';

export interface LessonLink { id: string; number: number; title: string; href: string; /** Address of its assignment, once that is written. */ assignment: string | null }
export type Next =
  | { kind: 'start'; lesson: LessonLink }
  | { kind: 'resume'; lesson: LessonLink }
  | { kind: 'next'; lesson: LessonLink }
  /** Every lesson that is ready is finished, and others are being written. The capstones need those, so offer something else. */
  | { kind: 'assignment'; lesson: LessonLink }
  | { kind: 'review' }
  | { kind: 'playground' }
  /** The whole course. */
  | { kind: 'done' };

/** Lessons with a trace of work: a solved exercise, a quiz, or a question that waits for review. */
function touched(state: State): Set<string> {
  return new Set([
    ...Object.keys(state.quizzes),
    ...[...Object.keys(state.exercises), ...Object.keys(state.review)].map((key) => key.split('/')[0]!),
  ]);
}

/**
 * A lesson that was begun and not finished comes first, the furthest one if there are several. After that,
 * the first unfinished lesson behind the furthest finished one, and then any that was skipped.
 * `lessons` are the ones that can be read now, and `planned` counts all of the course.
 */
export function whatNext(lessons: readonly LessonLink[], state: State, planned: number, today: string): Next | null {
  if (!lessons.length) return null;
  const open = lessons.filter((lesson) => !state.lessons[lesson.id]);
  if (!open.length) {
    if (lessons.length >= planned) return { kind: 'done' };
    const task = lessons.findLast((lesson) => lesson.assignment && !state.assignments[lesson.id]);
    if (task) return { kind: 'assignment', lesson: task };
    return { kind: queueOf(state.review, today).due.length ? 'review' : 'playground' };
  }
  const begun = touched(state);
  const resume = open.filter((lesson) => begun.has(lesson.id)).at(-1);
  if (resume) return { kind: 'resume', lesson: resume };
  if (open.length === lessons.length) return { kind: 'start', lesson: open[0]! };
  const furthest = lessons.findLastIndex((lesson) => state.lessons[lesson.id]);
  return { kind: 'next', lesson: lessons.slice(furthest).find((lesson) => open.includes(lesson)) ?? open[0]! };
}
