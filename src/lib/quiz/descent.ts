/** The picture on the progress page: the lessons as steps down a loss curve. */

/**
 * A made-up training loss at time `t` from 0 to 1: a fast fall that levels off, with the small wobble
 * that real loss curves have. The result runs from 0 (the bottom) to 1 (the top).
 */
export function lossAt(t: number): number {
  const raw = (time: number) => Math.exp(-3.1 * time) + 0.045 * Math.sin(17 * time) * Math.exp(-1.1 * time);
  const end = raw(1);
  return Math.min(1, Math.max(0, (raw(t) - end) / (raw(0) - end)));
}

/** Where to draw each of `count` lessons, in per cent from the left and from the top. */
export function lessonStops(count: number): { x: number; y: number }[] {
  return Array.from({ length: count }, (_, index) => {
    const t = count === 1 ? 0 : index / (count - 1);
    return place(t);
  });
}

const place = (t: number) => ({
  x: Math.round((2 + 96 * t) * 100) / 100,
  y: Math.round((10 + 76 * (1 - lossAt(t))) * 100) / 100,
});

/** The curve through those stops, as an SVG path in a 100 by 100 box. */
export function descentPath(samples = 96): string {
  return Array.from({ length: samples + 1 }, (_, index) => {
    const { x, y } = place(index / samples);
    return `${index ? 'L' : 'M'}${x} ${y}`;
  }).join('');
}
