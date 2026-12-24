export type ActivationName = 'linear' | 'sigmoid' | 'tanh' | 'relu' | 'leakyRelu';

export interface Activation {
  f(z: number): number;
  /** The slope at z. `a` is f(z), which the forward pass has already worked out. */
  slope(z: number, a: number): number;
}

/** For z below 0, the usual slope of leaky ReLU. Same default as PyTorch. */
export const LEAK = 0.01;

/** 1 / (1 + e^-z), written so that a large |z| cannot overflow. */
export function sigmoid(z: number): number {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}

export const activations: Record<ActivationName, Activation> = {
  linear: { f: (z) => z, slope: () => 1 },
  sigmoid: { f: sigmoid, slope: (_z, a) => a * (1 - a) },
  tanh: { f: Math.tanh, slope: (_z, a) => 1 - a * a },
  // At exactly 0 ReLU has no slope. Both frameworks use 0 there, and so do we.
  relu: { f: (z) => (z > 0 ? z : 0), slope: (z) => (z > 0 ? 1 : 0) },
  leakyRelu: { f: (z) => (z > 0 ? z : LEAK * z), slope: (z) => (z > 0 ? 1 : LEAK) },
};
