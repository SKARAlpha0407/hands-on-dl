/** The rules of Release Gate: a small real network, rounded layer by layer to fewer bits. No DOM. */
import { seeded } from '../../lib/nn/random';

export const BITS = [32, 16, 8, 4] as const;
export type Bits = (typeof BITS)[number];
export type Choice = readonly [Bits, Bits, Bits];

/** Inputs and outputs of each layer. */
export const SHAPES = [[6, 8], [8, 4], [4, 1]] as const;
export const SIZES = SHAPES.map(([a, b]) => a * b);
export const GROUPS = [
  { name: 'Town clinic', rows: 1500 },
  { name: 'Coast clinic', rows: 400 },
  { name: 'Hill clinic', rows: 100 },
] as const;
export const FLOOR = 0.85;
export const PER_ROUND = 100;

export interface Spec { seed: number; budget: number }
/** Found by a search, and held to their promise by logic.test.ts. */
export const ROUNDS: readonly Spec[] = [
  { seed: 12, budget: 84 },
  { seed: 760, budget: 66 },
  { seed: 1161, budget: 66 },
];
export const MAX_SCORE = PER_ROUND * ROUNDS.length;

export interface Patient { x: number[]; ill: boolean; group: number }
export interface Round { layers: number[][]; patients: Patient[]; budget: number }

/** Each layer is a flat list, one row of weights after the other output's. */
function forward(layers: readonly number[][], x: readonly number[]): number {
  let a: number[] = [...x];
  SHAPES.forEach(([inputs, outputs], l) => {
    const w = layers[l]!;
    const next: number[] = [];
    for (let j = 0; j < outputs; j++) {
      let z = 0;
      for (let i = 0; i < inputs; i++) z += a[i]! * w[j * inputs + i]!;
      next.push(l < SHAPES.length - 1 ? Math.max(0, z) : z);
    }
    a = next;
  });
  return a[0]!;
}

/** Snaps every weight to one of 2^bits steps between the smallest and the largest. */
export function quantise(weights: readonly number[], bits: Bits): number[] {
  if (bits === 32) return [...weights];
  const low = Math.min(...weights);
  const step = (Math.max(...weights) - low) / (2 ** bits - 1) || 1;
  return weights.map((w) => low + step * Math.round((w - low) / step));
}

export function makeRound({ seed, budget }: Spec): Round {
  const rng = seeded(seed);
  const normal = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
  const layers = SIZES.map((n) => {
    const w = Array.from({ length: n }, normal);
    // One large weight per layer, as trained networks often have: it widens every step.
    w[Math.floor(rng() * n)]! *= 4;
    return w;
  });
  const patients: Patient[] = [];
  GROUPS.forEach(({ rows }, group) => {
    const centre = Array.from({ length: SHAPES[0][0] }, () => 1.2 * normal());
    for (let done = 0; done < rows; ) {
      const x = centre.map((c) => c + normal());
      const score = forward(layers, x);
      // A network of ReLUs can be silent for a patient. Those rows would test nothing.
      if (score === 0) continue;
      const flipped = rng() < 0.05;
      patients.push({ x, ill: score > 0 !== flipped, group });
      done++;
    }
  });
  return { layers, patients, budget };
}

/** Bytes that the weights take. */
export const size = (choice: Choice): number => SIZES.reduce((sum, n, l) => sum + (n * choice[l]!) / 8, 0);

export interface Report { average: number; groups: number[]; bytes: number; fits: boolean; passed: boolean }

export function judge(round: Round, choice: Choice): Report {
  const layers = round.layers.map((w, l) => quantise(w, choice[l]!));
  const right = GROUPS.map(() => 0);
  for (const p of round.patients) if (forward(layers, p.x) > 0 === p.ill) right[p.group]!++;
  const groups = right.map((n, g) => n / GROUPS[g]!.rows);
  const average = right.reduce((a, b) => a + b, 0) / round.patients.length;
  const bytes = size(choice);
  const fits = bytes <= round.budget;
  return { average, groups, bytes, fits, passed: fits && groups.every((v) => v >= FLOOR) };
}

export const allChoices = (): Choice[] => BITS.flatMap((a) => BITS.flatMap((b) => BITS.map((c): Choice => [a, b, c])));

export const percent = (v: number): string => `${(100 * v).toFixed(1)}%`;

export function explain(report: Report): string {
  if (!report.fits) return 'Too big for the device. Give fewer bits to a layer.';
  const low = report.groups.map((v, g) => ({ v, g })).filter(({ v }) => v < FLOOR);
  if (!low.length) return 'Every group is above the floor, so the model ships.';
  const names = low.map(({ v, g }) => `${GROUPS[g]!.name} (${percent(v)})`).join(' and ');
  return `Refused: ${names} below the floor of ${percent(FLOOR)}, with an average of ${percent(report.average)}.`;
}

export const stars = (score: number): number => Math.min(3, Math.floor(score / PER_ROUND));
