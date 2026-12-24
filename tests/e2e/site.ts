/** What is in the build under test. Read once, before the tests are listed, so there is one test per page. */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { detectBase } from '../../tools/check-links.mjs';

export const DIST = resolve(process.env.HODL_DIST ?? 'dist');
export const PORT = Number(process.env.HODL_PORT ?? 4183);

if (!existsSync(join(DIST, 'index.html'))) {
  throw new Error(`There is no built site in ${DIST}. Run "BASE_PATH=/hands-on-dl npm run build" first.`);
}

const html = new Map(
  readdirSync(DIST, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name === 'index.html')
    .map((entry) => {
      const file = join(entry.parentPath, entry.name);
      const folder = relative(DIST, entry.parentPath).split('\\').join('/');
      return [folder ? `/${folder}/` : '/', readFileSync(file, 'utf8')] as const;
    })
    .sort(([a], [b]) => a.localeCompare(b)),
);

/** The folder the site is served from, without a slash at the end. */
export const BASE = detectBase(html.get('/')!) ?? '';
/** Every page, such as "/lessons/04-gradient-descent/". The base path is not part of it. */
export const ROUTES = [...html.keys()];
export const exists = (route: string) => html.has(route);

/** Pages whose HTML matches, for features that only some pages have. */
export const routesWith = (pattern: RegExp) => ROUTES.filter((route) => pattern.test(html.get(route)!));

/** One page per mini game: its own page if there is one, else the lesson that embeds it. */
export const GAMES = new Map<string, string>();
for (const route of ROUTES) {
  for (const [, slug] of html.get(route)!.matchAll(/data-game="([\w-]+)"/g)) {
    if (!GAMES.has(slug!) || route === `/games/${slug}/`) GAMES.set(slug!, route);
  }
}

export const LESSONS = routesWith(/data-lesson="[\w-]+"[^>]*>/).filter((route) => route.startsWith('/lessons/'));
export const lessonId = (route: string) => route.split('/')[2]!;

/** The first lesson with a question of this type: among the quick checks, which are all open, or in the quiz. */
export function lessonWith(type: 'single' | 'multi' | 'numeric' | 'order', where: 'checks' | 'quiz'): string | undefined {
  const questions = where === 'checks' ? /data-quick-check[\s\S]*?<\/form>/g : /data-quiz="[\s\S]*?data-summary/g;
  return LESSONS.find((route) => [...html.get(route)!.matchAll(questions)].some(([part]) => part.includes(`&quot;type&quot;:&quot;${type}&quot;`)));
}
