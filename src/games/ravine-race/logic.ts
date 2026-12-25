/**
 * Ravine Race: one plan for a whole run of momentum descent, made before the run starts.
 * The player sets how much speed is kept (beta) and three points of the learning rate.
 * The maths is real: velocity = beta * velocity + slope, position -= rate * velocity.
 * No DOM in this file.
 */
import type { Rng } from '../../lib/nn/random';

export interface Point { x: number; y: number }

export interface Course {
  title: string;
  task: string;
  /** Curvature across the valley; along it the curvature is 1. */
  sharp: number;
  steps: number;
  /** Spread of the random error added to every slope. */
  noise: number;
  /** Number of balls released together. They differ only in their noise. */
  balls: number;
  /** A launch wins when the balls end, on average, at this height or lower. */
  goal: number;
}

export const COURSES: readonly Course[] = [
  { title: 'The narrow valley', task: 'Exact slopes, steep walls, a gentle floor. Get to the flag in 30 steps.', sharp: 40, steps: 30, noise: 0, balls: 1, goal: 0.05 },
  { title: 'The shaking slopes', task: 'Every slope is now noisy. Forty balls must come to rest close to the flag.', sharp: 10, steps: 40, noise: 3, balls: 40, goal: 0.27 },
  { title: 'The shaking valley', task: 'Walls twice as steep as on the first map, and noisy slopes too.', sharp: 80, steps: 40, noise: 2, balls: 40, goal: 0.16 },
];

export const BETAS = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95] as const;
export const RATES = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3] as const;
export const TRIES = 3;
export const MAX_SCORE = COURSES.length * TRIES;

export interface Plan {
  beta: number;
  /** The rate at the first step, half way and at the last step. */
  rates: readonly [number, number, number];
}

/** The rate of each step: straight lines between the three points. */
export function rateAt(plan: Plan, step: number, steps: number): number {
  const t = (2 * step) / (steps - 1);
  const [a, b, c] = plan.rates;
  return t <= 1 ? a + (b - a) * t : b + (c - b) * (t - 1);
}

const TURN = Math.PI / 9;
const COS = Math.cos(TURN);
const SIN = Math.sin(TURN);
/** The start, 10 along the valley and 1 up its wall. */
export const START: Point = { x: -10 * COS - SIN, y: -10 * SIN + COS };

export function loss(course: Course, p: Point): number {
  const along = p.x * COS + p.y * SIN;
  const across = -p.x * SIN + p.y * COS;
  return (along * along + course.sharp * across * across) / 2;
}

export function gradient(course: Course, p: Point): Point {
  const along = p.x * COS + p.y * SIN;
  const across = course.sharp * (-p.x * SIN + p.y * COS);
  return { x: along * COS - across * SIN, y: along * SIN + across * COS };
}

/** The errors of one launch: [step][ball]. Made once per round, so every try meets the same ones. */
export function makeNoise(course: Course, rng: Rng): Point[][] {
  return Array.from({ length: course.steps }, () =>
    Array.from({ length: course.balls }, () => {
      // Box and Muller: two even draws become two normally distributed ones.
      const reach = course.noise * Math.sqrt(-2 * Math.log(1 - rng()));
      const angle = 2 * Math.PI * rng();
      return { x: reach * Math.cos(angle), y: reach * Math.sin(angle) };
    }));
}

export interface Run {
  /** Where every ball is before the first step and after each one. */
  frames: Point[][];
  /** The average height of the balls, frame by frame. */
  heights: number[];
  end: number;
  won: boolean;
}

export function launch(course: Course, plan: Plan, noise: Point[][]): Run {
  let balls = Array.from({ length: course.balls }, () => ({ ...START }));
  const velocity = balls.map(() => ({ x: 0, y: 0 }));
  const average = () => balls.reduce((sum, p) => sum + loss(course, p), 0) / balls.length;
  const frames = [balls];
  const heights = [average()];
  for (let step = 0; step < course.steps; step++) {
    const rate = rateAt(plan, step, course.steps);
    balls = balls.map((p, i) => {
      const g = gradient(course, p);
      const v = velocity[i]!;
      const error = noise[step]![i]!;
      v.x = plan.beta * v.x + g.x + error.x;
      v.y = plan.beta * v.y + g.y + error.y;
      return { x: p.x - rate * v.x, y: p.y - rate * v.y };
    });
    frames.push(balls);
    heights.push(average());
    if (!(heights.at(-1)! < 1e6)) break;
  }
  const last = heights.at(-1)!;
  const end = Number.isFinite(last) ? last : 1e6;
  return { frames, heights, end, won: end <= course.goal };
}

/** Points for a map: 3 at the first try, 2 at the second, 1 at the third. */
export const points = (winningTry: number | null): number => (winningTry === null ? 0 : TRIES + 1 - winningTry);

export const stars = (score: number): number => (score >= 7 ? 3 : score >= 4 ? 2 : score >= 1 ? 1 : 0);

export const show = (value: number): string =>
  value >= 1000 ? 'over 1,000' : value >= 10 ? value.toFixed(0) : value >= 0.995 ? value.toFixed(1) : value.toFixed(2);

export function explain(course: Course, plan: Plan, run: Run): string {
  const [a, b, c] = plan.rates;
  const flat = a === b && b === c;
  const height = `The balls ended at height ${show(run.end)}, and the goal is ${course.goal} or lower.`;
  if (run.won) {
    if (course.noise === 0) return `${height} The kept speed added up along the floor, while the swings across the valley cancelled.`;
    return `${height} Large steps did the travelling, and the falling rate let the noise die down at the end.`;
  }
  if (run.end >= 1e3) return `${height} The steps were too long for the steep direction, and every one overshot further. Lower the rate.`;
  if (plan.beta === 0 && course.sharp > 1) return `${height} With no speed kept, the steep walls force a small rate, and a small rate only creeps along the floor. Keep some speed.`;
  if (course.noise > 0 && c >= a / 4) return `${height} The rate was still large at the end, so the noise kept throwing the balls about. Let the rate fall.`;
  if (flat) return `${height} One rate for the whole run has to travel and to settle. Try a rate that changes.`;
  if (run.heights.at(-1)! < run.heights.at(-4)!) return `${height} The balls were still on their way. Take larger steps early, or keep more speed.`;
  return `${height} Change one thing at a time: the speed kept, then the start of the rate, then its end.`;
}
