/**
 * The syllabus, as far as pages need it. Import it only from code that runs at build time: the file is
 * long, and most of it is meant for the people who write the lessons.
 */
import curriculum from '../data/curriculum.json';

export interface Part { id: string; title: string; blurb: string }
export const PARTS: readonly Part[] = curriculum.parts;

/** The title of a part. A lesson's frontmatter holds the id, such as "first-descent". */
export function partTitle(id: string): string {
  const part = PARTS.find((entry) => entry.id === id);
  if (!part) throw new Error(`There is no part "${id}" in src/data/curriculum.json. It has: ${PARTS.map((entry) => entry.id).join(', ')}.`);
  return part.title;
}

/** What the syllabus says about a lesson that may not be written yet, or undefined for an id it does not know. */
export function plannedLesson(id: string): { number: number; title: string } | undefined {
  const number = curriculum.lessons.findIndex((lesson) => lesson.id === id);
  return number < 0 ? undefined : { number, title: curriculum.lessons[number]!.title };
}

/** Lessons in their order, under the part they belong to. Parts without a lesson are left out. */
export function byPart<T extends { data: { part: string; order: number } }>(lessons: readonly T[]): (Part & { lessons: T[] })[] {
  for (const lesson of lessons) partTitle(lesson.data.part); // a misspelt part must not make a lesson disappear
  const sorted = [...lessons].sort((a, b) => a.data.order - b.data.order);
  return PARTS
    .map((part) => ({ ...part, lessons: sorted.filter((lesson) => lesson.data.part === part.id) }))
    .filter((part) => part.lessons.length > 0);
}
