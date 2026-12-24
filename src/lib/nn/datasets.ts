/** Two-class point sets on a square map. Class 0 and class 1 get the same number of points. */
import { gaussian, shuffle, type Rng } from './random';

export type DatasetName = 'clumps' | 'ring' | 'corners' | 'moons' | 'spiral';

/** Both coordinates run from -EXTENT to EXTENT. */
export const EXTENT = 2;

export interface Points {
  count: number;
  /** x1, x2 of the first point, then of the second, and so on. */
  x: Float64Array;
  /** 0 or 1 for each point. */
  y: Float64Array;
}

/** One noise-free point of the given class. */
type Draw = (label: 0 | 1, rng: Rng) => [number, number];

const between = (rng: Rng, low: number, high: number) => low + (high - low) * rng();
/** Uniform over a ring's area, not over its radius, which would crowd the middle. */
const onRing = (rng: Rng, inner: number, outer: number): [number, number] => {
  const radius = Math.sqrt(between(rng, inner * inner, outer * outer));
  const angle = between(rng, 0, 2 * Math.PI);
  return [radius * Math.cos(angle), radius * Math.sin(angle)];
};

const draws: Record<DatasetName, Draw> = {
  clumps: (label, rng) => {
    const side = label ? 0.95 : -0.95;
    return [side + 0.3 * gaussian(rng), side + 0.3 * gaussian(rng)];
  },
  ring: (label, rng) => (label ? onRing(rng, 0, 0.8) : onRing(rng, 1.2, 1.85)),
  corners: (label, rng) => {
    const a = between(rng, 0.12, 1.85) * (rng() < 0.5 ? -1 : 1);
    const b = between(rng, 0.12, 1.85);
    return [a, label === (a > 0 ? 1 : 0) ? b : -b];
  },
  moons: (label, rng) => {
    const angle = between(rng, 0, Math.PI);
    return label
      ? [1.1 * Math.cos(angle) - 0.55, 1.1 * Math.sin(angle) - 0.3]
      : [0.55 - 1.1 * Math.cos(angle), 0.3 - 1.1 * Math.sin(angle)];
  },
  spiral: (label, rng) => {
    const along = Math.sqrt(between(rng, 0.02, 1));
    const angle = along * 1.25 * 2 * Math.PI + (label ? Math.PI : 0);
    return [1.8 * along * Math.sin(angle), 1.8 * along * Math.cos(angle)];
  },
};

/**
 * `noise` is the standard deviation of a random push given to every point after its class is decided,
 * so with enough of it the classes overlap and no map can get every point right.
 */
export function makePoints(name: DatasetName, count: number, noise: number, rng: Rng): Points {
  const x = new Float64Array(count * 2);
  const y = new Float64Array(count);
  const labels = shuffle(Array.from({ length: count }, (_, i): 0 | 1 => (i % 2 ? 1 : 0)), rng);
  const inside = (v: number) => Math.abs(v) <= EXTENT;
  labels.forEach((label, i) => {
    let point: [number, number];
    do {
      const [a, b] = draws[name](label, rng);
      point = [a + noise * gaussian(rng), b + noise * gaussian(rng)];
    } while (!point.every(inside));
    x.set(point, i * 2);
    y[i] = label;
  });
  return { count, x, y };
}
