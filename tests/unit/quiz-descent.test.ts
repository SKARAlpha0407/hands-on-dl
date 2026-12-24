import { describe, expect, it } from 'vitest';
import { descentPath, lessonStops, lossAt } from '../../src/lib/quiz/descent';

describe('the descent on the progress page', () => {
  it('starts at the top and ends at the bottom', () => {
    expect(lossAt(0)).toBe(1);
    expect(lossAt(1)).toBe(0);
    for (let t = 0; t <= 1; t += 0.01) expect(lossAt(t)).toBeGreaterThanOrEqual(0);
  });
  it('places any number of lessons inside the picture, from left to right', () => {
    expect(lessonStops(0)).toEqual([]);
    expect(lessonStops(1)).toHaveLength(1);
    const stops = lessonStops(30);
    stops.forEach(({ x, y }, index) => {
      expect(x).toBeGreaterThan(index ? stops[index - 1]!.x : 0);
      expect(x).toBeLessThan(100);
      expect(y).toBeGreaterThan(5);
      expect(y).toBeLessThan(95);
    });
  });
  it('draws a path of numbers only', () => expect(descentPath(4)).toMatch(/^M[\d.]+ [\d.]+(L[\d.]+ [\d.]+){4}$/));
});
