/** What a component inside MDX needs to know about the page it is on. */
import { LESSON_ID } from '../lib/schemas';

interface PageLike { params: Record<string, string | undefined>; url: URL }

/** The lesson a component belongs to: the explicit id, or the one in this page's address. */
export function lessonIdOf(page: PageLike, explicit: string | undefined, component: string): string {
  if (explicit) return explicit;
  if (page.params.id && LESSON_ID.test(page.params.id)) return page.params.id;
  const inPath = page.url.pathname.split('/').find((part) => LESSON_ID.test(part));
  if (inPath) return inPath;
  throw new Error(`<${component}> on ${page.url.pathname} needs an id: the page's address does not name a lesson.`);
}

const used = new WeakMap<Request, Map<string, number>>();

/** An element id that stays unique when the same component appears twice on one page. */
export function uniqueId(request: Request, name: string): string {
  let counts = used.get(request);
  if (!counts) used.set(request, (counts = new Map()));
  const n = (counts.get(name) ?? 0) + 1;
  counts.set(name, n);
  return n === 1 ? name : `${name}-${n}`;
}
