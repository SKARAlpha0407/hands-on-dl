import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { assignmentSchema, factsSchema, glossarySchema, lessonSchema, quizSchema } from './lib/schemas';

const from = (dir: string, ext: string) =>
  glob({ base: `./src/content/${dir}`, pattern: `*.${ext}`, generateId: ({ entry }) => entry.replace(/\.[^.]+$/, '') });

export const collections = {
  lessons: defineCollection({ loader: from('lessons', 'mdx'), schema: lessonSchema }),
  assignments: defineCollection({ loader: from('assignments', 'mdx'), schema: assignmentSchema }),
  quizzes: defineCollection({ loader: from('quizzes', 'json'), schema: quizSchema }),
  facts: defineCollection({ loader: from('facts', 'json'), schema: factsSchema }),
  glossary: defineCollection({ loader: from('glossary', 'json'), schema: glossarySchema }),
};
