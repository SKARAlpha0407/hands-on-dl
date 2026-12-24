import { z } from 'astro/zod';

export const LESSON_ID = /^\d{2}-[a-z0-9]+(-[a-z0-9]+)*$/;
const lessonId = z.string().regex(LESSON_ID);
const https = z.string().regex(/^https:\/\//);

export const lessonSchema = z.object({
  id: lessonId,
  order: z.number().int().min(0),
  part: z.string(),
  title: z.string().max(60),
  summary: z.string().min(40).max(240),
  minutes: z.number().int().min(10).max(120),
  objectives: z.array(z.string()).min(3).max(6),
  prerequisites: z.array(lessonId).default([]),
  game: z.string().optional(),
  hasLab: z.boolean().default(true),
  sources: z.array(z.object({ title: z.string(), url: https })).min(2),
});

const base = {
  id: z.string().regex(/^[a-z0-9-]+$/),
  prompt: z.string().min(10),
  code: z.string().optional(),
  explanation: z.string().min(30),
  objective: z.number().int().min(0),
  difficulty: z.enum(['warmup', 'core', 'stretch']),
  verify: z.string().optional(),
};
const option = z.object({ text: z.string(), correct: z.boolean(), why: z.string().min(10) });

export const questionSchema = z.discriminatedUnion('type', [
  z.object({ ...base, type: z.literal('single'), options: z.array(option).min(3).max(5) }),
  z.object({ ...base, type: z.literal('multi'), options: z.array(option).min(3).max(6) }),
  z.object({
    ...base, type: z.literal('numeric'), answer: z.number(), tolerance: z.number().positive(),
    unit: z.string().optional(), verify: z.string(),
  }),
  z.object({ ...base, type: z.literal('order'), items: z.array(z.string()).min(3).max(7) }),
]);

export const quizSchema = z.object({
  lesson: lessonId,
  /** inline questions, placed in the lesson with <QuickCheck id="..." /> */
  checks: z.array(questionSchema).min(2).max(5),
  /** end-of-lesson quiz */
  questions: z.array(questionSchema).min(8).max(14),
});

export const factsSchema = z.object({
  lesson: lessonId,
  facts: z.array(z.object({
    id: z.string().regex(/^[a-z0-9-]+$/), title: z.string().max(70), body: z.string().min(40).max(420),
    source: z.object({ title: z.string(), url: https }),
  })).min(3).max(6),
});

export const glossarySchema = z.object({
  lesson: lessonId,
  terms: z.array(z.object({
    id: z.string().regex(/^[a-z0-9-]+$/), term: z.string(), short: z.string().min(20).max(260),
    also: z.array(z.string()).default([]),
  })).min(4),
});

export const assignmentSchema = z.object({
  id: lessonId, title: z.string().max(70), summary: z.string().min(40).max(260),
  minutes: z.number().int().min(15).max(480), hasCode: z.boolean().default(true),
});

export const gameMetaSchema = z.object({
  slug: z.string().regex(/^[a-z0-9-]+$/), title: z.string().max(40), lesson: lessonId,
  blurb: z.string().min(30).max(180), skill: z.string().max(90),
  howto: z.array(z.string()).min(2).max(5),
  controls: z.array(z.object({ input: z.string(), action: z.string() })).min(1),
  minutes: z.number().int().min(1).max(15),
});

export type Lesson = z.infer<typeof lessonSchema>;
export type Question = z.infer<typeof questionSchema>;
export type Quiz = z.infer<typeof quizSchema>;
export type GameMeta = z.infer<typeof gameMetaSchema>;
