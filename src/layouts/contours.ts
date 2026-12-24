/**
 * The map motif, computed rather than drawn. A terrain is a small made-up loss surface: one wide
 * bowl plus a few random hills and hollows. Contour lines are traced from it with marching squares,
 * and the trail is real gradient descent (with momentum) walking down that same surface, so every
 * dot on the map is one training step.
 */

export interface Point { x: number; y: number }

export interface Terrain {
  width: number;
  height: number;
  loss(p: Point): number;
  gradient(p: Point): Point;
}

export interface ContourMap {
  /** One SVG path per level, highest loss first, so that deeper areas paint on top. */
  levels: { value: number; d: string; index: boolean }[];
  /** The steps of the descent, start first. The last few, which circle the minimum, are left out. */
  trail: Point[];
}

/** Small seeded random generator (mulberry32): the same seed always gives the same map. */
export function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function makeTerrain(seed: number, width: number, height: number): Terrain {
  const rand = seeded(seed);
  const between = (lo: number, hi: number) => lo + (hi - lo) * rand();
  const unit = Math.min(width, height);

  const bowl = { x: width * between(0.56, 0.8), y: height * between(0.35, 0.68) };
  const angle = between(0, Math.PI);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const long = unit * between(0.62, 0.85);
  const short = unit * between(0.36, 0.5);
  const bumps = Array.from({ length: 9 }, () => ({
    x: width * between(-0.05, 1.05),
    y: height * between(-0.05, 1.05),
    size: unit * between(0.13, 0.3),
    lift: between(-0.38, 0.5),
  }));

  return {
    width,
    height,
    loss({ x, y }) {
      const u = ((x - bowl.x) * cos + (y - bowl.y) * sin) / long;
      const v = (-(x - bowl.x) * sin + (y - bowl.y) * cos) / short;
      let value = Math.sqrt(1 + u * u + v * v) - 1;
      for (const b of bumps) {
        value += b.lift * Math.exp(-((x - b.x) ** 2 + (y - b.y) ** 2) / (2 * b.size ** 2));
      }
      return value;
    },
    gradient({ x, y }) {
      const u = ((x - bowl.x) * cos + (y - bowl.y) * sin) / long;
      const v = (-(x - bowl.x) * sin + (y - bowl.y) * cos) / short;
      const root = Math.sqrt(1 + u * u + v * v);
      let gx = ((u / long) * cos - (v / short) * sin) / root;
      let gy = ((u / long) * sin + (v / short) * cos) / root;
      for (const b of bumps) {
        const h = b.lift * Math.exp(-((x - b.x) ** 2 + (y - b.y) ** 2) / (2 * b.size ** 2));
        gx -= (h * (x - b.x)) / b.size ** 2;
        gy -= (h * (y - b.y)) / b.size ** 2;
      }
      return { x: gx, y: gy };
    },
  };
}

/** Gradient descent with momentum. Stops when a step gets shorter than half a unit. */
export function descend(terrain: Terrain, start: Point, rate: number, momentum = 0.6, maxSteps = 60): Point[] {
  const path = [start];
  let p = start;
  let v = { x: 0, y: 0 };
  for (let i = 0; i < maxSteps; i++) {
    const g = terrain.gradient(p);
    v = { x: momentum * v.x - rate * g.x, y: momentum * v.y - rate * g.y };
    p = { x: p.x + v.x, y: p.y + v.y };
    path.push(p);
    if (Math.hypot(v.x, v.y) < 0.5) break;
  }
  return path;
}

/** Grid cells sampled beyond each side of the map. */
const MARGIN = 4;

/**
 * Closed rings around the area where loss < level (marching squares). The grid reaches past the map on
 * every side and its outermost samples count as "above", so every ring closes outside the visible map.
 */
export function rings(terrain: Terrain, level: number, cell: number): Point[][] {
  const cols = Math.ceil(terrain.width / cell) + 2 * MARGIN;
  const rows = Math.ceil(terrain.height / cell) + 2 * MARGIN;
  const at = (c: number, r: number) => ({ x: (c - MARGIN) * cell, y: (r - MARGIN) * cell });
  const field = new Float64Array((cols + 1) * (rows + 1));
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      const edge = r === 0 || c === 0 || r === rows || c === cols;
      field[r * (cols + 1) + c] = edge ? level + 1 : terrain.loss(at(c, r));
    }
  }

  // Each crossed grid edge becomes one vertex. Segments keep the low side on their left, so every
  // vertex has exactly one successor and following the links always closes a ring.
  const next = new Map<string, string>();
  const vertex = new Map<string, Point>();
  const cross = (c1: number, r1: number, c2: number, r2: number) => {
    const key = `${c1 + c2},${r1 + r2}`;
    if (!vertex.has(key)) {
      const a = field[r1 * (cols + 1) + c1]!;
      const b = field[r2 * (cols + 1) + c2]!;
      const t = (level - a) / (b - a);
      const p = at(c1, r1);
      const q = at(c2, r2);
      vertex.set(key, { x: p.x + t * (q.x - p.x), y: p.y + t * (q.y - p.y) });
    }
    return key;
  };

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const tl = field[r * (cols + 1) + c]!;
      const tr = field[r * (cols + 1) + c + 1]!;
      const br = field[(r + 1) * (cols + 1) + c + 1]!;
      const bl = field[(r + 1) * (cols + 1) + c]!;
      const code = (tl < level ? 8 : 0) | (tr < level ? 4 : 0) | (br < level ? 2 : 0) | (bl < level ? 1 : 0);
      if (code === 0 || code === 15) continue;
      const top = () => cross(c, r, c + 1, r);
      const right = () => cross(c + 1, r, c + 1, r + 1);
      const bottom = () => cross(c, r + 1, c + 1, r + 1);
      const left = () => cross(c, r, c, r + 1);
      const link = (from: string, to: string) => next.set(from, to);
      const middleIsLow = (tl + tr + br + bl) / 4 < level;
      switch (code) {
        case 1: link(bottom(), left()); break;
        case 2: link(right(), bottom()); break;
        case 3: link(right(), left()); break;
        case 4: link(top(), right()); break;
        case 5: // saddle: top right and bottom left are low
          if (middleIsLow) { link(top(), left()); link(bottom(), right()); }
          else { link(top(), right()); link(bottom(), left()); }
          break;
        case 6: link(top(), bottom()); break;
        case 7: link(top(), left()); break;
        case 8: link(left(), top()); break;
        case 9: link(bottom(), top()); break;
        case 10: // saddle: top left and bottom right are low
          if (middleIsLow) { link(left(), bottom()); link(right(), top()); }
          else { link(left(), top()); link(right(), bottom()); }
          break;
        case 11: link(right(), top()); break;
        case 12: link(left(), right()); break;
        case 13: link(bottom(), right()); break;
        case 14: link(left(), bottom()); break;
      }
    }
  }

  const found: Point[][] = [];
  while (next.size) {
    const start = next.keys().next().value!;
    const ring: Point[] = [];
    let key: string | undefined = start;
    while (key !== undefined && next.has(key)) {
      ring.push(vertex.get(key)!);
      const following: string = next.get(key)!;
      next.delete(key);
      key = following;
    }
    if (ring.length > 3) found.push(ring);
  }
  return found;
}

/** Ramer-Douglas-Peucker: drop points that sit within `tolerance` of the line around them. */
function simplify(points: Point[], tolerance: number): Point[] {
  if (points.length < 3) return points;
  const a = points[0]!;
  const b = points[points.length - 1]!;
  const length = Math.hypot(b.x - a.x, b.y - a.y);
  let worst = 0;
  let at = 0;
  for (let i = 1; i < points.length - 1; i++) {
    const p = points[i]!;
    const distance = length === 0
      ? Math.hypot(p.x - a.x, p.y - a.y)
      : Math.abs((b.x - a.x) * (a.y - p.y) - (a.x - p.x) * (b.y - a.y)) / length;
    if (distance > worst) { worst = distance; at = i; }
  }
  if (worst <= tolerance) return [a, b];
  return [...simplify(points.slice(0, at + 1), tolerance).slice(0, -1), ...simplify(points.slice(at), tolerance)];
}

/** A closed, smooth SVG path (Catmull-Rom converted to cubic curves) with one-decimal relative coordinates. */
export function toPath(ring: Point[]): string {
  const half = Math.floor(ring.length / 2);
  const pts = [
    ...simplify(ring.slice(0, half + 1), 0.45).slice(0, -1),
    ...simplify([...ring.slice(half), ring[0]!], 0.45).slice(0, -1),
  ];
  if (pts.length < 3) return '';
  const n = pts.length;
  const r = (v: number) => Math.round(v * 10) / 10;
  const list = (values: number[]) =>
    values.map((v, i) => (i && v >= 0 ? ` ${v}` : `${v}`)).join('').replace(/(^|[ -])0\./g, '$1.');
  let x = r(pts[0]!.x);
  let y = r(pts[0]!.y);
  let d = `M${list([x, y])}`;
  for (let i = 0; i < n; i++) {
    const [p0, p1, p2, p3] = [pts[(i + n - 1) % n]!, pts[i]!, pts[(i + 1) % n]!, pts[(i + 2) % n]!];
    // Limit each handle to a third of its segment, so uneven spacing cannot make the curve loop.
    const reach = Math.hypot(p2.x - p1.x, p2.y - p1.y) / 3;
    const handle = (a: Point, b: Point) => {
      const dx = (b.x - a.x) / 6;
      const dy = (b.y - a.y) / 6;
      const scale = Math.min(1, reach / (Math.hypot(dx, dy) || 1));
      return { x: dx * scale, y: dy * scale };
    };
    const h1 = handle(p0, p2);
    const h2 = handle(p1, p3);
    const ex = r(p2.x);
    const ey = r(p2.y);
    d += `c${list([
      r(p1.x + h1.x - x), r(p1.y + h1.y - y), r(p2.x - h2.x - x), r(p2.y - h2.y - y), r(ex - x), r(ey - y),
    ])}`;
    x = ex;
    y = ey;
  }
  return `${d}z`;
}

const cache = new Map<string, ContourMap>();

/** The finished map for a seed. Picks the first terrain whose descent makes a good, visible walk. */
export function contourMap(seed: number, width: number, height: number, count = 13): ContourMap {
  const key = [seed, width, height, count].join();
  const known = cache.get(key);
  if (known) return known;

  const inside = (p: Point) => p.x > width * 0.06 && p.x < width * 0.94 && p.y > height * 0.15 && p.y < height * 0.85;
  let terrain = makeTerrain(seed * 1009, width, height);
  let trail: Point[] = [];
  let best = -Infinity;
  for (let attempt = 0; attempt < 40; attempt++) {
    const candidate = makeTerrain(seed * 1009 + attempt, width, height);
    const rand = seeded(seed * 7919 + attempt);
    const start = { x: width * (0.2 + 0.2 * rand()), y: height * (0.18 + 0.64 * rand()) };
    const full = descend(candidate, start, Math.min(width, height) ** 2 * 0.055, 0.5);
    const end = full[full.length - 1]!;
    // Momentum circles the minimum in ever smaller steps. Drawn, that is a knot, so stop at the first arrival.
    const arrival = full.findIndex((p) => Math.hypot(p.x - end.x, p.y - end.y) < 16);
    const path = [...full.slice(0, arrival), end];
    if (!path.every(inside) || full.length > 60) continue;
    // Prefer a long walk in about a dozen steps that arrives without hooking back around its goal.
    const crowding = path.filter((p) => Math.hypot(p.x - end.x, p.y - end.y) < 45).length;
    const score = Math.hypot(end.x - start.x, end.y - start.y) - 4 * Math.abs(path.length - 13) - 20 * crowding;
    if (score > best) { best = score; terrain = candidate; trail = path; }
  }

  let low = Infinity;
  let high = -Infinity;
  for (let i = 0; i <= 40; i++) {
    for (let j = 0; j <= 40; j++) {
      const value = terrain.loss({ x: (width * i) / 40, y: (height * j) / 40 });
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  const interval = (high - low) / (count + 1);
  const levels = Array.from({ length: count }, (_, i) => {
    const value = high - interval * (i + 1);
    const cell = Math.min(width, height) / 40;
    return { value, d: rings(terrain, value, cell).map(toPath).join(''), index: (count - i) % 4 === 1 };
  }).filter((level) => level.d);

  const map = { levels, trail };
  cache.set(key, map);
  return map;
}
