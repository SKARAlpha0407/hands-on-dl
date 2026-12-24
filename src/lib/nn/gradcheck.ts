/**
 * The slope of `f` in each direction, measured by nudging one number at a time (central differences).
 * Slow but hard to get wrong, so it is the referee for gradients that were worked out by hand.
 * `at` is changed during the measurement and put back afterwards.
 */
export function numericalGradient(f: () => number, at: Float64Array, nudge = 1e-5): Float64Array {
  return at.map((kept, i) => {
    at[i] = kept + nudge;
    const above = f();
    at[i] = kept - nudge;
    const below = f();
    at[i] = kept;
    return (above - below) / (2 * nudge);
  });
}
