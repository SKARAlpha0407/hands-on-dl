/** The rules of Comb the Field. No DOM here, so that the promise of the game can be tested. */

/** Cells along each side of the field. Positions are measured in cells, from the top left. */
export const SIZE = 7;
export const DOTS = 400;
/** How far a dot moves in one step, in cells. */
export const STRIDE = 0.25;

/** East first, then clockwise. y points down. */
export const DIRECTIONS = [
  { short: 'E', name: 'east', x: 1, y: 0 },
  { short: 'SE', name: 'south east', x: Math.SQRT1_2, y: Math.SQRT1_2 },
  { short: 'S', name: 'south', x: 0, y: 1 },
  { short: 'SW', name: 'south west', x: -Math.SQRT1_2, y: Math.SQRT1_2 },
  { short: 'W', name: 'west', x: -1, y: 0 },
  { short: 'NW', name: 'north west', x: -Math.SQRT1_2, y: -Math.SQRT1_2 },
  { short: 'N', name: 'north', x: 0, y: -1 },
  { short: 'NE', name: 'north east', x: Math.SQRT1_2, y: -Math.SQRT1_2 },
] as const;

/** A direction number, or null for a cell without an arrow: a dot there stays where it is. */
export type Arrow = number | null;
export type Field = Arrow[];
export interface Cell { x: number; y: number }
export interface Phase { label: string; grid: number; steps: number; jitter: number }
export interface Round { title: string; task: string; targets: Cell[]; phases: Phase[] }

const ring: Cell[] = [];
for (let y = 1; y <= 5; y++) {
  for (let x = 1; x <= 5; x++) if (x === 1 || x === 5 || y === 1 || y === 5) ring.push({ x, y });
}

export const ROUNDS: Round[] = [
  {
    title: 'Four islands',
    task: 'Comb the field so that the noise ends on all four marked cells, not just on one.',
    targets: [{ x: 1, y: 1 }, { x: 5, y: 1 }, { x: 1, y: 5 }, { x: 5, y: 5 }],
    phases: [{ label: 'Arrows', grid: SIZE, steps: 40, jitter: 0 }],
  },
  {
    title: 'The ring',
    task: 'Now the shape is a ring of sixteen cells. Dots start inside it and outside it.',
    targets: ring,
    phases: [{ label: 'Arrows', grid: SIZE, steps: 40, jitter: 0 }],
  },
  {
    title: 'Two noise levels',
    task: 'First 30 shaky steps follow nine big arrows. Then only 8 steps follow the small ones, which is a walk of 2 cells.',
    targets: [{ x: 1, y: 1 }, { x: 5, y: 5 }],
    phases: [
      { label: 'High noise', grid: 3, steps: 30, jitter: 0.1 },
      { label: 'Low noise', grid: SIZE, steps: 8, jitter: 0 },
    ],
  },
];

export const emptyFields = (round: Round): Field[] => round.phases.map((p) => Array<Arrow>(p.grid * p.grid).fill(null));

/** The tile of a grid that a position lies in. */
export function tileAt(grid: number, x: number, y: number): number {
  const at = (v: number) => Math.min(grid - 1, Math.max(0, Math.floor((v * grid) / SIZE)));
  return at(y) * grid + at(x);
}

/** Pure noise: dots anywhere on the field. */
export const scatter = (rng: () => number): Cell[] => Array.from({ length: DOTS }, () => ({ x: rng() * SIZE, y: rng() * SIZE }));

const inside = (v: number) => Math.min(SIZE - 0.001, Math.max(0, v));

/** Every position of every dot, one frame for each step, the start included. */
export function release(round: Round, fields: Field[], start: Cell[], rng: () => number): Cell[][] {
  const frames = [start];
  let now = start;
  round.phases.forEach((phase, k) => {
    for (let step = 0; step < phase.steps; step++) {
      now = now.map(({ x, y }) => {
        const arrow = fields[k]![tileAt(phase.grid, x, y)] ?? null;
        const push = arrow === null ? { x: 0, y: 0 } : DIRECTIONS[arrow]!;
        const shake = () => (phase.jitter ? (rng() * 2 - 1) * phase.jitter * Math.sqrt(3) : 0);
        return { x: inside(x + push.x * STRIDE + shake()), y: inside(y + push.y * STRIDE + shake()) };
      });
      frames.push(now);
    }
  });
  return frames;
}

export interface Score { on: number; reached: number; total: number; points: number }

/** A cell counts as covered when it holds at least half of its fair share of all dots. */
export function judge(round: Round, end: Cell[]): Score {
  const counts = round.targets.map((t) => end.filter((d) => Math.floor(d.x) === t.x && Math.floor(d.y) === t.y).length);
  const on = counts.reduce((a, b) => a + b, 0) / end.length;
  const total = round.targets.length;
  const reached = counts.filter((n) => n >= (0.5 * end.length) / total).length;
  return { on, reached, total, points: Math.round((100 * on * reached) / total) };
}

export const MAX_SCORE = 100 * ROUNDS.length;
export const starsFor = (score: number): number => (score >= 255 ? 3 : score >= 195 ? 2 : score >= 120 ? 1 : 0);

export function explain(round: Round, score: Score): string {
  const on = `${Math.round(score.on * 100)}% of the dots ended on the shape, and they covered ${score.reached} of its ${score.total} cells.`;
  if (score.reached === score.total && score.on >= 0.85) {
    return `${on} Every arrow made a small correction towards the nearest part of the shape, so noise from all over the field became the whole shape.`;
  }
  if (score.on >= 0.6 && score.reached < score.total) {
    return `${on} This is mode collapse: the dots found the shape but missed parts of it. Point each arrow to the part that is nearest to it, not all to one part.`;
  }
  const two = round.phases.length > 1 ? ' The big arrows only need to bring a dot to the right region. The small ones finish the job.' : '';
  return `${on} Ask at each cell: which way from here is the nearest part of the shape? Leave the arrow off on the shape itself.${two}`;
}

/** The field a perfect model would comb: at each tile, towards the nearest target. For tests. */
export function towards(grid: number, targets: Cell[]): Field {
  const size = SIZE / grid;
  return Array.from({ length: grid * grid }, (_, i): Arrow => {
    const cx = ((i % grid) + 0.5) * size;
    const cy = (Math.floor(i / grid) + 0.5) * size;
    let best = { d: Infinity, x: 0, y: 0 };
    for (const t of targets) {
      const x = t.x + 0.5 - cx;
      const y = t.y + 0.5 - cy;
      const d = Math.hypot(x, y);
      if (d < best.d) best = { d, x, y };
    }
    const here = Math.abs(best.x) < size / 2 && Math.abs(best.y) < size / 2;
    return here ? null : (Math.round(Math.atan2(best.y, best.x) / (Math.PI / 4)) + 8) % 8;
  });
}
