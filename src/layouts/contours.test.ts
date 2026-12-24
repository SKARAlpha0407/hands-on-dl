import { describe, expect, it } from 'vitest';
import { contourMap, descend, makeTerrain, rings, type Terrain } from './contours';

const LESSONS = Array.from({ length: 40 }, (_, i) => i);

describe('contour maps', () => {
  it('traces a known shape: loss = distance gives a circle', () => {
    const cone: Terrain = {
      width: 200, height: 200,
      loss: (p) => Math.hypot(p.x - 100, p.y - 100),
      gradient: () => ({ x: 0, y: 0 }),
    };
    const found = rings(cone, 60, 4);
    expect(found).toHaveLength(1);
    for (const p of found[0]!) expect(Math.hypot(p.x - 100, p.y - 100)).toBeCloseTo(60, 0);
  });

  it('puts every contour vertex at its own loss value', () => {
    const terrain = makeTerrain(3, 640, 360);
    for (const level of [0.2, 0.5, 0.9]) {
      const inside = rings(terrain, level, 6).flat()
        .filter((p) => p.x > 0 && p.x < 640 && p.y > 0 && p.y < 360);
      for (const p of inside) expect(Math.abs(terrain.loss(p) - level)).toBeLessThan(0.02);
    }
  });

  it('has an analytic gradient that matches finite differences', () => {
    const terrain = makeTerrain(11, 640, 360);
    const h = 1e-3;
    for (const p of [{ x: 100, y: 80 }, { x: 420, y: 200 }, { x: 600, y: 330 }]) {
      const g = terrain.gradient(p);
      expect(g.x).toBeCloseTo((terrain.loss({ x: p.x + h, y: p.y }) - terrain.loss({ x: p.x - h, y: p.y })) / (2 * h), 6);
      expect(g.y).toBeCloseTo((terrain.loss({ x: p.x, y: p.y + h }) - terrain.loss({ x: p.x, y: p.y - h })) / (2 * h), 6);
    }
  });

  it('walks downhill', () => {
    const terrain = makeTerrain(5, 640, 360);
    const path = descend(terrain, { x: 120, y: 120 }, 360 ** 2 * 0.055);
    expect(terrain.loss(path.at(-1)!)).toBeLessThan(terrain.loss(path[0]!));
  });

  it.each(LESSONS)('gives lesson %i a map with a visible trail', (seed) => {
    const map = contourMap(seed, 760, 330);
    expect(map.levels.length).toBeGreaterThan(8);
    expect(map.trail.length).toBeGreaterThan(4);
    const [start, end] = [map.trail[0]!, map.trail.at(-1)!];
    expect(Math.hypot(end.x - start.x, end.y - start.y)).toBeGreaterThan(150);
    expect(map.levels.map((l) => l.d).join('')).not.toMatch(/NaN|Infinity|undefined/);
  });

  it('is deterministic', () => {
    expect(contourMap(7, 500, 300)).toEqual(contourMap(7, 500, 300));
  });
});
