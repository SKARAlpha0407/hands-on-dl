/**
 * Shuffling that can be repeated: the same question and attempt always give the same order, so a
 * reload changes nothing, and a new attempt gives a new order.
 */

/** FNV-1a: a small, well-spread hash of a text. */
function hash(text: string): number {
  let value = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) value = Math.imul(value ^ text.charCodeAt(i), 0x01000193);
  return value >>> 0;
}

/** mulberry32: a small seeded random generator. */
function randomFrom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * The numbers 0 to `length - 1` in a shuffled order. With `neverSorted`, the result is never the
 * original order: an ordering question must not start out solved.
 */
export function shuffled(length: number, seed: string, neverSorted = false): number[] {
  const random = randomFrom(hash(seed));
  const order = Array.from({ length }, (_, index) => index);
  for (let i = length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [order[i], order[j]] = [order[j]!, order[i]!];
  }
  if (neverSorted && length > 1 && order.every((value, index) => value === index)) order.push(order.shift()!);
  return order;
}

/**
 * The order of a question's options, or of its items to sort. `turn` names one go at the question; the
 * page is built with turn "0".
 */
export const optionOrder = (lesson: string, question: string, turn: string, length: number, neverSorted = false) =>
  shuffled(length, `${lesson}/${question}#${turn}`, neverSorted);
