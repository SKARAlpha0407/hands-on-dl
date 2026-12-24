/**
 * The whole course for the pages that list it: what the syllabus plans, joined with what is written so
 * far. A thing that does not exist yet has no address (`href` is null), so a page cannot link to it by
 * mistake. Runs at build time only.
 */
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { getCollection } from 'astro:content';
import curriculum from '../../data/curriculum.json';
import { FRAMEWORKS, FRAMEWORK_NAMES, hasLab, type Framework } from '../../lib/labs';
import { PARTS, type Part } from '../../lib/curriculum';
import { url } from '../../lib/url';
import { games } from '../game/meta';

export interface Notebook { framework: Framework; name: string; notebook: string; colab?: string }
export interface Stop {
  id: string;
  number: number;
  title: string;
  summary: string;
  minutes: number;
  part: Part;
  prerequisites: string[];
  /** Address of the lesson, or null while it is being written. */
  href: string | null;
  exercises: number;
  lab: { title: string; data: string; href: string | null; notebooks: Notebook[] };
  game: { slug: string; title: string; about: string; minutes: number | null; href: string | null };
  quiz: { questions: number; href: string } | null;
  assignment: { title: string; summary: string | null; minutes: number | null; href: string | null };
}
export interface Leg extends Part { number: number; stops: Stop[] }

const repo = import.meta.env.PUBLIC_GITHUB_REPO as string | undefined;

function notebooks(id: string): Notebook[] {
  return FRAMEWORKS.map((framework) => ({ framework, path: `notebooks/${framework}/${id}.ipynb` }))
    .filter(({ path }) => existsSync(join(process.cwd(), 'public', path)))
    .map(({ framework, path }) => ({
      framework,
      name: FRAMEWORK_NAMES[framework],
      notebook: url(`/${path}`),
      ...(repo ? { colab: `https://colab.research.google.com/github/${repo}/blob/main/public/${path}` } : {}),
    }));
}

/** "sklearn load_digits (bundled, 1,797 images of 8x8 pixels)" reads better on a page as "scikit-learn's load_digits ...". */
const dataText = (text: string) => text.replace(/\bsklearn (load_\w+|make_\w+)/g, 'scikit-learn’s $1').replace(/\bsklearn\b/g, 'scikit-learn').replace(/^\w/, (letter) => (text.startsWith('sklearn') ? letter : letter.toUpperCase()));

export async function getStops(): Promise<Stop[]> {
  const lessons = new Map((await getCollection('lessons')).map((entry) => [entry.id, entry.data]));
  const quizzes = new Map((await getCollection('quizzes')).map((entry) => [entry.data.lesson, entry.data.questions.length]));
  const assignments = new Map((await getCollection('assignments')).map((entry) => [entry.id, entry.data]));

  return curriculum.lessons.map((plan, number) => {
    const lesson = lessons.get(plan.id);
    const part = PARTS.find((entry) => entry.id === plan.part);
    if (!part) throw new Error(`src/data/curriculum.json: lesson ${plan.id} belongs to "${plan.part}", which is not a part.`);
    const href = lesson ? url(`/lessons/${plan.id}/`) : null;
    const game = games.find((entry) => entry.slug === plan.game.slug);
    const assignment = assignments.get(plan.id);
    const questions = quizzes.get(plan.id);
    return {
      id: plan.id,
      number,
      title: lesson?.title ?? plan.title,
      summary: lesson?.summary ?? plan.summary,
      minutes: lesson?.minutes ?? plan.minutes,
      part,
      // Always from the syllabus: a lesson can only name prerequisites that are written already.
      prerequisites: plan.prerequisites,
      href,
      exercises: plan.browserExercises.length,
      lab: {
        title: plan.lab.title,
        data: dataText(plan.lab.dataset),
        href: href && FRAMEWORKS.every((framework) => hasLab(framework, plan.id)) ? href : null,
        notebooks: notebooks(plan.id),
      },
      game: {
        slug: plan.game.slug,
        title: game?.title ?? plan.game.title,
        about: game?.blurb ?? plan.game.concept,
        minutes: game?.minutes ?? null,
        href: game ? url(`/games/${game.slug}/`) : null,
      },
      quiz: href && questions ? { questions, href: `${href}#lesson-quiz` } : null,
      assignment: {
        title: assignment?.title ?? plan.assignment.title,
        summary: assignment?.summary ?? null,
        minutes: assignment?.minutes ?? null,
        href: assignment ? url(`/assignments/${plan.id}/`) : null,
      },
    };
  });
}

/** The lessons under the six parts of the course. */
export function byLeg(stops: readonly Stop[]): Leg[] {
  return PARTS.map((part, i) => ({ ...part, number: i + 1, stops: stops.filter((stop) => stop.part.id === part.id) }));
}

export interface Capstone { title: string; after: number; brief: string; milestones: string[] }
/** The projects at the end. The brief in the syllabus starts with "After lesson 14.", which becomes a number here. */
export const capstones: readonly Capstone[] = curriculum.capstones.map(({ title, brief, milestones }) => {
  const [, after, text] = /^After lesson (\d+)\. ([\s\S]+)$/.exec(brief) ?? [];
  if (!after || !text) throw new Error(`src/data/curriculum.json: the brief of "${title}" does not start with "After lesson N."`);
  return { title, after: Number(after), brief: text, milestones };
});

/** Small numbers read better as words at the start of a sentence. */
export const inWords = (count: number): string => ['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine'][count] ?? String(count);

export const plural = (count: number, one: string, many = `${one}s`): string => `${count.toLocaleString('en')} ${count === 1 ? one : many}`;
