/**
 * Autopilot: early stopping decided in advance. A run is a made-up validation loss curve with a fixed
 * shape (fall, stall, fall again, then turn up or creep) plus random noise. The stopping rules are the
 * real ones: patience, smallest improvement, keep the best. No DOM in this file.
 */
import type { Rng } from '../../lib/nn/random';

export const MAX_EPOCHS = 200;
export const DELTAS: readonly number[] = [0, 0.002, 0.005, 0.01, 0.02];
export const MAX_PATIENCE = 60;
export const ROUNDS = 3;
/** Loss above the lowest at which the weights are worth nothing. */
const TOLERANCE = 0.08;
/** Wasted epochs at which the thrift share is gone. */
const WASTE = 32;
/** Epochs past the stall that cost nothing: a sensible margin. */
const SLACK = 8;

export interface Shape {
  /** Length of the stall in epochs. */
  stall: number;
  /** After the second fall: up for good, or creeping down by almost nothing. */
  tail: 'up' | 'creep';
  noise: number;
}

export interface Run {
  /** The loss the weights of each epoch would have on endless new data. Hidden until the end. */
  true: number[];
  /** What the validation set reports. */
  seen: number[];
  /** The epoch (from 1) at which the second fall is over. */
  bottom: number;
  stall: number;
}

export interface Rules { patience: number; delta: number; keepBest: boolean }

export interface Outcome {
  stopped: number;
  kept: number;
  loss: number;
  lowest: number;
  points: number;
  quality: number;
  thrift: number;
}

function gauss(rng: Rng): number {
  return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
}

/** Three shapes, in a random order: the player cannot know which comes first. */
export function shapes(rng: Rng): Shape[] {
  const list: Shape[] = [
    { stall: 4, tail: 'up', noise: 0.002 },
    { stall: 16, tail: 'creep', noise: 0.002 },
    { stall: 36, tail: 'up', noise: 0.002 },
  ];
  for (let i = list.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [list[i], list[j]] = [list[j]!, list[i]!];
  }
  return list;
}

export function makeRun(shape: Shape, rng: Rng): Run {
  const stall = shape.stall + Math.floor(rng() * 3) - 1;
  const flat = 16 + Math.floor(rng() * 5); // where the first fall ends
  const bottom = flat + stall + 16;
  const clean: number[] = [];
  for (let e = 1; e <= MAX_EPOCHS; e++) {
    let loss: number;
    if (e <= flat) loss = 0.5 + 0.7 * ((flat - e) / flat) ** 2;
    else if (e <= flat + stall) loss = 0.5;
    else if (e <= bottom) loss = 0.3 + 0.2 * ((bottom - e) / 16) ** 1.5;
    else if (shape.tail === 'up') loss = 0.3 + 0.004 * (e - bottom);
    else loss = 0.3 - 0.0001 * (e - bottom);
    clean.push(loss);
  }
  const seen = clean.map((loss) => loss + shape.noise * gauss(rng));
  return { true: clean, seen, bottom, stall };
}

/** The epoch (from 1) after which the rules stop the run, and the epoch whose weights they leave. */
export function fly(seen: readonly number[], rules: Rules): { stopped: number; kept: number } {
  let best = Infinity;
  let waited = 0;
  let lowest = Infinity;
  let lowestAt = 0;
  let epoch = 0;
  while (epoch < seen.length) {
    const loss = seen[epoch]!;
    epoch++;
    // As in Keras, the checkpoint keeps any lower loss, however small the gain.
    if (loss < lowest) [lowest, lowestAt] = [loss, epoch];
    if (loss < best - rules.delta) [best, waited] = [loss, 0];
    else if (++waited >= rules.patience) break;
  }
  return { stopped: epoch, kept: rules.keepBest ? lowestAt : epoch };
}

export function judge(run: Run, rules: Rules): Outcome {
  const { stopped, kept } = fly(run.seen, rules);
  const loss = run.true[kept - 1]!;
  const lowest = Math.min(...run.true);
  // The creeping tail is worth next to nothing, so the knee counts as the goal.
  const goal = Math.max(lowest, run.true[run.bottom - 1]!);
  const share = (x: number) => Math.min(1, Math.max(0, x));
  const quality = share(1 - (loss - goal) / TOLERANCE);
  const thrift = share(1 - (stopped - run.bottom - run.stall - SLACK) / WASTE);
  return { stopped, kept, loss, lowest, quality, thrift, points: Math.round(100 * quality * thrift) };
}

export function stars(total: number): number {
  const share = total / (100 * ROUNDS);
  return share >= 0.7 ? 3 : share >= 0.45 ? 2 : share >= 0.2 ? 1 : 0;
}

/** The longest wait between two improvements that the rules would have to sit through. */
export function longestWait(seen: readonly number[], delta: number): number {
  let best = Infinity;
  let waited = 0;
  let longest = 0;
  // Only up to the knee: after it, the last bit of gain is not worth waiting for.
  const lowest = Math.min(...seen);
  const end = seen.findIndex((loss) => loss <= lowest + 0.025) + 1;
  for (let e = 0; e < end; e++) {
    if (seen[e]! < best - delta) {
      best = seen[e]!;
      longest = Math.max(longest, waited);
      waited = 0;
    } else waited++;
  }
  return longest;
}

export function explain(run: Run, rules: Rules, out: Outcome): string {
  const waste = out.stopped - run.bottom - run.stall;
  if (out.stopped < run.bottom - 4) {
    return `Your patience of ${rules.patience} ran out during the stall of about ${run.stall} epochs. The run stopped at epoch ${out.stopped}, before the second fall.`;
  }
  if (out.quality < 0.7) {
    return rules.keepBest
      ? `The weights of epoch ${out.kept} are still well above the lowest loss.`
      : `The loss turned upwards and you kept the last weights, from epoch ${out.kept}. Keeping the best checkpoint would have saved them.`;
  }
  if (waste > 20) {
    const why = rules.delta === 0 ? ' Tiny gains also reset the count: ask for a smallest improvement.' : '';
    return `Good weights, but the run went on to epoch ${out.stopped}, long after the useful work ended near epoch ${run.bottom}.${why}`;
  }
  return `You waited out the stall, kept the weights of epoch ${out.kept} and stopped at epoch ${out.stopped}.`;
}
