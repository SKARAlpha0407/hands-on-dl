/** SVG for one walk, as text. The page uses it at build time and the browser after every drop, so both draw alike. */
import { loss, type Point } from './terrain';

/** Units of the drawing per map square. */
export const SCALE = 100;
export const PROFILE = { width: 240, height: 104, left: 26, right: 6, top: 8, bottom: 22, highest: 4.5 };
/** Milliseconds between two steps. A long walk goes faster, so that nobody waits for more than about two seconds. */
export const pace = (steps: number): number => Math.round(Math.min(70, 2200 / Math.max(1, steps)));

const n = (value: number) => (Math.round(value * 10) / 10).toString();
const at = (p: Point) => `${n(p.x * SCALE)} ${n(p.y * SCALE)}`;

/** The trail on the map: a ring at the start, a dot for every step, a flag at the end. */
export function trail(path: readonly Point[]): string {
  const start = path[0]!;
  const end = path.at(-1)!;
  const steps = path.slice(1).map((p, i) => {
    const last = i === path.length - 2;
    return `<g class="step" style="--i:${i + 1}"><path d="M${at(path[i]!)}L${at(p)}"/>${last ? '' : `<circle cx="${n(p.x * SCALE)}" cy="${n(p.y * SCALE)}" r="4.2"/>`}</g>`;
  });
  return `${steps.join('')}<circle class="start" cx="${n(start.x * SCALE)}" cy="${n(start.y * SCALE)}" r="9"/>`
    + `<g class="step flag" style="--i:${path.length - 1}"><path d="M${at(end)}v-40l26 10-26 10"/><circle cx="${n(end.x * SCALE)}" cy="${n(end.y * SCALE)}" r="4.2"/></g>`;
}

/** The same walk seen from the side: loss against steps, the curve that every training run draws. */
export function profile(path: readonly Point[]): string {
  const { width, height, left, right, top, bottom, highest } = PROFILE;
  const steps = Math.max(1, path.length - 1);
  const x = (i: number) => left + ((width - left - right) * i) / steps;
  const y = (value: number) => top + (height - top - bottom) * (1 - Math.min(highest, value) / highest);
  return path.slice(1).map((p, i) => {
    const [x0, y0, x1, y1] = [x(i), y(loss(path[i]!)), x(i + 1), y(loss(p))].map(n);
    return `<g class="step" style="--i:${i + 1}"><path class="ground" d="M${x0} ${n(height - bottom)}V${y0}L${x1} ${y1}V${n(height - bottom)}Z"/><path class="line" d="M${x0} ${y0}L${x1} ${y1}"/></g>`;
  }).join('');
}
