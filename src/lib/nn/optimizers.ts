/**
 * Optimisers. They work on any list of { value, grad } arrays, so the same code trains a network and
 * walks a point down a hill. The update rules are the ones PyTorch documents for SGD and Adam.
 */
export interface Trainable { value: Float64Array; grad: Float64Array }

export interface Optimizer {
  /** Can be changed between steps. */
  rate: number;
  step(params: readonly Trainable[]): void;
}

export function sgd(rate: number): Optimizer {
  return {
    rate,
    step(params) {
      for (const { value, grad } of params) {
        for (let i = 0; i < value.length; i++) value[i]! -= this.rate * grad[i]!;
      }
    },
  };
}

/** SGD that keeps `beta` of its previous velocity, like a heavy ball. */
export function momentum(rate: number, beta = 0.9): Optimizer {
  const velocities = new WeakMap<Float64Array, Float64Array>();
  return {
    rate,
    step(params) {
      for (const { value, grad } of params) {
        let velocity = velocities.get(value);
        if (!velocity) velocities.set(value, (velocity = new Float64Array(value.length)));
        for (let i = 0; i < value.length; i++) {
          velocity[i] = beta * velocity[i]! + grad[i]!;
          value[i]! -= this.rate * velocity[i]!;
        }
      }
    },
  };
}

/** Gives every number its own step size, from running averages of its gradient and squared gradient. */
export function adam(rate: number, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8): Optimizer {
  const memory = new WeakMap<Float64Array, { mean: Float64Array; square: Float64Array; steps: number }>();
  return {
    rate,
    step(params) {
      for (const { value, grad } of params) {
        let own = memory.get(value);
        if (!own) memory.set(value, (own = { mean: new Float64Array(value.length), square: new Float64Array(value.length), steps: 0 }));
        own.steps++;
        // Both averages start at 0, so early on they are too small. These two factors undo that.
        const fixMean = 1 / (1 - beta1 ** own.steps);
        const fixSquare = 1 / (1 - beta2 ** own.steps);
        for (let i = 0; i < value.length; i++) {
          const g = grad[i]!;
          own.mean[i] = beta1 * own.mean[i]! + (1 - beta1) * g;
          own.square[i] = beta2 * own.square[i]! + (1 - beta2) * g * g;
          value[i]! -= (this.rate * own.mean[i]! * fixMean) / (Math.sqrt(own.square[i]! * fixSquare) + epsilon);
        }
      }
    },
  };
}

export const optimizers = { sgd, momentum, adam } as const;
export type OptimizerName = keyof typeof optimizers;
