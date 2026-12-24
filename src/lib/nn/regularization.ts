/** Penalties on large weights. Biases are left alone, as is usual. */
import type { Param } from './network';

export type PenaltyName = 'none' | 'l1' | 'l2';

/**
 * Adds the penalty's gradient to each weight's gradient and returns the penalty itself.
 * L1 is strength * sum(|w|); L2 is strength / 2 * sum(w * w).
 */
export function addPenalty(params: readonly Param[], kind: PenaltyName, strength: number): number {
  if (kind === 'none' || strength === 0) return 0;
  let penalty = 0;
  for (const param of params) {
    if (param.kind !== 'weight') continue;
    const { value, grad } = param;
    for (let i = 0; i < value.length; i++) {
      const w = value[i]!;
      penalty += kind === 'l1' ? strength * Math.abs(w) : (strength / 2) * w * w;
      grad[i]! += kind === 'l1' ? strength * Math.sign(w) : strength * w;
    }
  }
  return penalty;
}
