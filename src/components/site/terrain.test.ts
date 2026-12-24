import { expect, test } from 'vitest';
import { clampToMap, descend, describe as say, FIRST_START, gradient, HEIGHT, HILLTOPS, HOLLOWS, hollowOf, loss, MAX_STEPS, RATE, WIDTH } from './terrain';
import { pace, profile, trail } from './loss-map-draw';

const spots = Array.from({ length: 200 }, (_, i) => ({ x: ((i * 7.31) % 9.8) + 0.1, y: ((i * 3.77) % 7) + 0.1 }));

test('the slope is the slope of the loss, measured by nudging', () => {
  const h = 1e-5;
  for (const p of spots) {
    const g = gradient(p);
    expect(g.x).toBeCloseTo((loss({ x: p.x + h, y: p.y }) - loss({ x: p.x - h, y: p.y })) / (2 * h), 5);
    expect(g.y).toBeCloseTo((loss({ x: p.x, y: p.y + h }) - loss({ x: p.x, y: p.y - h })) / (2 * h), 5);
  }
});

test('every step is the learning rate times the slope, downhill', () => {
  const path = descend(FIRST_START);
  for (let i = 1; i < path.length; i += 1) {
    const g = gradient(path[i - 1]!);
    expect(path[i]!.x).toBeCloseTo(path[i - 1]!.x - RATE * g.x, 12);
    expect(path[i]!.y).toBeCloseTo(path[i - 1]!.y - RATE * g.y, 12);
  }
});

test('no walk goes uphill, leaves the map or runs out of steps, wherever it begins', () => {
  let settled = 0;
  for (const p of spots) {
    const path = descend(p);
    expect(path.length - 1).toBeLessThanOrEqual(MAX_STEPS);
    for (let i = 1; i < path.length; i += 1) expect(loss(path[i]!)).toBeLessThanOrEqual(loss(path[i - 1]!) + 1e-9);
    for (const { x, y } of path) expect(x >= 0 && x <= WIDTH && y >= 0 && y <= HEIGHT).toBe(true);
    if (hollowOf(path.at(-1)!) >= 0) settled += 1;
  }
  // The rest stop on nearly flat ground, on a pass or a hilltop, and the page says so.
  expect(settled / spots.length).toBeGreaterThan(0.95);
});

test('the map has three hollows, and the first walk misses the deepest', () => {
  expect(HOLLOWS).toHaveLength(3);
  for (const hollow of HOLLOWS) expect(Math.hypot(gradient(hollow).x, gradient(hollow).y)).toBeLessThan(1e-6);
  const losses = HOLLOWS.map(loss);
  expect(losses[0]).toBeCloseTo(0.04, 6);
  expect(losses).toEqual([...losses].sort((a, b) => a - b));
  expect(losses[1]! - losses[0]!).toBeGreaterThan(0.3);
  expect(hollowOf(descend(FIRST_START).at(-1)!)).toBeGreaterThan(0);
  // Every hollow can be reached by dropping a marker.
  expect(new Set(spots.map((p) => hollowOf(descend(p).at(-1)!)))).toEqual(new Set([0, 1, 2, ...(spots.some((p) => hollowOf(descend(p).at(-1)!) < 0) ? [-1] : [])]));
});

test('hilltops are higher than the ground around them', () => {
  for (const top of HILLTOPS) {
    for (let turn = 0; turn < 6; turn += 1) expect(loss({ x: top.x + 0.2 * Math.cos(turn), y: top.y + 0.2 * Math.sin(turn) })).toBeLessThan(loss(top));
  }
});

test('the words fit the walk', () => {
  expect(say(descend({ x: 8.2, y: 6.2 }))).toMatch(/^From loss \d\.\d\d to 0\.04 in \d+ steps\. This is the deepest hollow/);
  expect(say(descend(FIRST_START))).toContain('A deeper hollow exists.');
  expect(say(descend(HILLTOPS[0]!))).toMatch(/in 1 step\. The ground here is almost flat/);
});

test('the drawings have one part for every step', () => {
  const path = descend(FIRST_START);
  expect(trail(path).match(/class="step"/g)).toHaveLength(path.length - 1);
  expect(trail(path).match(/class="step flag"/g)).toHaveLength(1);
  expect(profile(path).match(/class="step"/g)).toHaveLength(path.length - 1);
  expect(trail(path) + profile(path)).not.toMatch(/NaN|undefined/);
  expect(pace(10)).toBe(70);
  expect(80 * pace(80)).toBeLessThan(2400);
  expect(clampToMap({ x: -4, y: 99 })).toEqual({ x: 0.1, y: HEIGHT - 0.1 });
});
