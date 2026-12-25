/**
 * Cloud Packer: ten soft clouds (one per digit) on the map that a VAE samples from. A dart is a random
 * code. Its chance of belonging to each cloud comes from the normal density, so overlap really does make
 * mixtures. No DOM in this file.
 */
import type { Rng } from '../../lib/nn/random';

export interface Cloud { x: number; y: number; r: number }
export type Fate = 'clean' | 'mixed' | 'gap';
export interface Dart { x: number; y: number; fate: Fate; digit: number }

export const CLOUDS = 10;
export const MIN_R = 0.2;
export const MAX_R = 1.2;
export const DARTS = 400;
/** A dart is a clean digit when one cloud has at least this share of the claim on it. */
export const SURE = 0.8;
/** A digit that gets fewer darts than this share has all but vanished from the map. */
export const RARE = 0.025;

export interface Round {
  name: string;
  brief: string;
  darts: 'even' | 'bell';
  /** Radius of the target. */
  target: number;
  /** How far from the centre a cloud's middle may go. */
  reach: number;
  /** Share of clean darts that earns the full 100 points. */
  par: number;
}

export const ROUNDS: readonly Round[] = [
  { name: 'Even darts', brief: 'Darts land anywhere on the target with equal chance.', darts: 'even', target: 2.2, reach: 2.2, par: 0.65 },
  { name: 'Random codes', brief: 'Codes now come from a standard normal, so most darts land near the centre.', darts: 'bell', target: 2.2, reach: 2.2, par: 0.6 },
  { name: 'Strong pull', brief: 'A strong pull keeps every cloud centre inside the dashed ring. Do what you can.', darts: 'bell', target: 2.2, reach: 1.3, par: 0.5 },
];

/** Every cloud starts small and piled up in the middle. */
export const start = (): Cloud[] =>
  Array.from({ length: CLOUDS }, (_, i) => ({ x: 0.3 * Math.cos((i * Math.PI) / 5), y: 0.3 * Math.sin((i * Math.PI) / 5), r: 0.3 }));

export function clamp(cloud: Cloud, round: Round): Cloud {
  const far = Math.hypot(cloud.x, cloud.y);
  const scale = far > round.reach ? round.reach / far : 1;
  return { x: cloud.x * scale, y: cloud.y * scale, r: Math.min(MAX_R, Math.max(MIN_R, cloud.r)) };
}

export function throwAt(round: Round, rng: Rng): [number, number] {
  for (;;) {
    let x: number;
    let y: number;
    if (round.darts === 'even') {
      x = (2 * rng() - 1) * round.target;
      y = (2 * rng() - 1) * round.target;
    } else {
      const far = Math.sqrt(-2 * Math.log(1 - rng()));
      const turn = 2 * Math.PI * rng();
      [x, y] = [far * Math.cos(turn), far * Math.sin(turn)];
    }
    if (Math.hypot(x, y) <= round.target) return [x, y];
  }
}

/** The drawn circle is two spreads wide. Outside every circle there is nothing to draw from. */
export function judge(clouds: readonly Cloud[], x: number, y: number): Dart {
  let inside = false;
  let total = 0;
  let top = 0;
  let digit = 0;
  clouds.forEach((c, i) => {
    const spread = c.r / 2;
    const far = Math.hypot(x - c.x, y - c.y);
    if (far <= c.r) inside = true;
    const density = Math.exp(-0.5 * (far / spread) ** 2) / spread ** 2;
    total += density;
    if (density > top) [top, digit] = [density, i];
  });
  const fate: Fate = !inside ? 'gap' : top / total >= SURE ? 'clean' : 'mixed';
  return { x, y, digit, fate };
}

export interface Result {
  darts: Dart[];
  share: Record<Fate, number>;
  /** Digits that got too few clean darts. */
  lost: number[];
  points: number;
}

export function play(round: Round, clouds: readonly Cloud[], rng: Rng): Result {
  const held = clouds.map((c) => clamp(c, round));
  const darts = Array.from({ length: DARTS }, () => judge(held, ...throwAt(round, rng)));
  const of = (fate: Fate) => darts.filter((d) => d.fate === fate).length / DARTS;
  const share = { clean: of('clean'), mixed: of('mixed'), gap: of('gap') };
  const lost = held.map((_, i) => i).filter((i) => darts.filter((d) => d.fate === 'clean' && d.digit === i).length < RARE * DARTS);
  const points = Math.round(100 * Math.min(1, share.clean / round.par) * (1 - lost.length / CLOUDS));
  return { darts, share, lost, points };
}

export function stars(total: number): number {
  return total >= 250 ? 3 : total >= 180 ? 2 : total >= 100 ? 1 : 0;
}

const percent = (x: number) => `${Math.round(100 * x)}%`;

export function explain(result: Result): string {
  const { share, lost, points } = result;
  const worst =
    share.gap > share.mixed
      ? 'Gaps were the bigger loss: a decoder has learned nothing there. A VAE widens its clouds and pulls them together to close them.'
      : 'Mixtures were the bigger loss: where clouds overlap, the decoder cannot tell the digits apart. A VAE narrows its clouds to rebuild well.';
  const gone = lost.length ? ` Digits that nearly vanished: ${lost.join(', ')}.` : ' Every digit kept its place.';
  return `${points} points. ${percent(share.clean)} clean, ${percent(share.mixed)} mixed, ${percent(share.gap)} in gaps.${gone} ${worst}`;
}
