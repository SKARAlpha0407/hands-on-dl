/** Which lesson to offer next. Pure, so that it can be tested; the home page feeds it the progress store. */
import type { State } from '../../lib/progress';

export interface LessonLink { id: string; number: number; title: string; href: string }
export type Next =
  | { kind: 'start'; lesson: LessonLink }
  | { kind: 'resume'; lesson: LessonLink }
  | { kind: 'next'; lesson: LessonLink }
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
 */
export function whatNext(lessons: readonly LessonLink[], state: State): Next | null {
  if (!lessons.length) return null;
  const open = lessons.filter((lesson) => !state.lessons[lesson.id]);
  if (!open.length) return { kind: 'done' };
  const begun = touched(state);
  const resume = open.filter((lesson) => begun.has(lesson.id)).at(-1);
  if (resume) return { kind: 'resume', lesson: resume };
  if (open.length === lessons.length) return { kind: 'start', lesson: open[0]! };
  const furthest = lessons.findLastIndex((lesson) => state.lessons[lesson.id]);
  return { kind: 'next', lesson: lessons.slice(furthest).find((lesson) => open.includes(lesson)) ?? open[0]! };
}
