/**
 * Loss functions. Each takes the network's raw outputs for a batch and returns the average loss with
 * its gradient with respect to every output, ready for `network.backward(grad)`.
 */
import { sigmoid } from './activations';

export interface LossResult { loss: number; grad: Float64Array }

function sameLength(a: ArrayLike<number>, b: ArrayLike<number>): void {
  if (a.length !== b.length || a.length === 0) {
    throw new Error(`A loss needs one target per output, but got ${a.length} outputs and ${b.length} targets.`);
  }
}

/** Mean squared error, averaged over every number in the batch. */
export function mse(outputs: ArrayLike<number>, targets: ArrayLike<number>): LossResult {
  sameLength(outputs, targets);
  const count = outputs.length;
  const grad = new Float64Array(count);
  let total = 0;
  for (let i = 0; i < count; i++) {
    const error = outputs[i]! - targets[i]!;
    total += error * error;
    grad[i] = (2 * error) / count;
  }
  return { loss: total / count, grad };
}

/**
 * Cross-entropy for yes/no targets (0 or 1). `logits` are scores before the sigmoid, which keeps the
 * loss exact even when the network is very sure of itself.
 */
export function binaryCrossEntropy(logits: ArrayLike<number>, targets: ArrayLike<number>): LossResult {
  sameLength(logits, targets);
  const count = logits.length;
  const grad = new Float64Array(count);
  let total = 0;
  for (let i = 0; i < count; i++) {
    const z = logits[i]!;
    const t = targets[i]!;
    total += Math.max(z, 0) - z * t + Math.log1p(Math.exp(-Math.abs(z)));
    grad[i] = (sigmoid(z) - t) / count;
  }
  return { loss: total / count, grad };
}

/** Turns one row of scores into probabilities that add up to 1. */
export function softmax(logits: ArrayLike<number>): Float64Array {
  let highest = -Infinity;
  for (let i = 0; i < logits.length; i++) highest = Math.max(highest, logits[i]!);
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < out.length; i++) sum += out[i] = Math.exp(logits[i]! - highest);
  for (let i = 0; i < out.length; i++) out[i]! /= sum;
  return out;
}

/**
 * Cross-entropy for picking one of several classes. `logits` holds one row of `classes` scores per
 * example and `labels` the number of the right class for each.
 */
export function softmaxCrossEntropy(logits: Float64Array, labels: ArrayLike<number>, classes: number): LossResult {
  const rows = labels.length;
  if (rows === 0 || logits.length !== rows * classes) {
    throw new Error(`Expected ${rows} rows of ${classes} scores, but got ${logits.length} numbers.`);
  }
  const grad = new Float64Array(logits.length);
  let total = 0;
  for (let r = 0; r < rows; r++) {
    const row = logits.subarray(r * classes, (r + 1) * classes);
    const label = labels[r]!;
    if (!Number.isInteger(label) || label < 0 || label >= classes) throw new Error(`Label ${label} is not one of ${classes} classes.`);
    const p = softmax(row);
    // log-softmax of the right class, from the scores, so that p = 0 cannot give log(0).
    let highest = -Infinity;
    for (const z of row) highest = Math.max(highest, z);
    let sum = 0;
    for (const z of row) sum += Math.exp(z - highest);
    total += Math.log(sum) + highest - row[label]!;
    for (let c = 0; c < classes; c++) grad[r * classes + c] = (p[c]! - (c === label ? 1 : 0)) / rows;
  }
  return { loss: total / rows, grad };
}
