/** Draws Fold the Map and handles its controls. The rules and the maths are in logic.ts. */
import { fitCanvas, haloText, mix, parseRgb, toCss, type Rgb } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  between, beyond, compass, countRight, cut, ends, explainPress, explainRound, facing, fewest, FLAT, flip, foldThrough, formula, HEIGHT, isRight,
  levelLine, MAPS, MAX_SCORE, MAX_SHIFT, MIDDLE, NEW_FOLD, newRound, pieces, plural, points, POINTS, press, pressesLeft, reach, SHEET, SHIFT_STEP,
  show, snap, solve, stars, task, title, TURN_STEP, whereabouts, WIDTH, won,
  type Fold, type Ground, type Kind, type Marker, type Point, type Round, type Shape,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** Seconds the sheet takes to fold, the markers to cheer, and the side view to turn. */
const FOLDING = 0.65;
const CHEER = 0.9;
const TURNING = 0.4;
/** Contour lines between sea level and the highest point. */
const LINES = 8;
/** The side view: how far the eye is above the sheet, and how high a fold may lift the paper, in squares. */
const EYE = (33 * Math.PI) / 180;
const LIFT = 1.7;
/** Pixels around a grip or a crease that still catch the finger. */
const GRIP = 26;
const NEAR = 16;

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span data-left></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="board">
    <div class="map"><canvas role="img" data-map></canvas></div>
    <div class="side">
      <form data-form>
        <div class="folds" role="group" aria-label="Fold in your hand" data-folds></div>
        <div class="sliders">
          <label><span>Turn <output data-turn-out></output></span>
            <input type="range" min="0" max="${180 - TURN_STEP}" step="${TURN_STEP}" data-turn /></label>
          <label><span>Shift <output data-shift-out></output></span>
            <input type="range" min="${-MAX_SHIFT}" max="${MAX_SHIFT}" step="${SHIFT_STEP}" data-shift /></label>
        </div>
        <div class="link-row">
          <button class="button" data-press></button>
          <button type="button" class="button quiet" data-flip>Flip the slope</button>
        </div>
      </form>
      <div class="debrief" data-debrief role="group" aria-label="How this map went" tabindex="-1" hidden></div>
    </div>
    <p class="said" data-said></p>
    <figure class="view">
      <canvas role="img" data-view></canvas>
      <figcaption><span data-formula></span>
        <button type="button" class="button quiet" data-spin>Turn the view</button></figcaption>
    </figure>
  </div>`;

/** What both pictures show: the creases, and every height as a share of the largest one, from -1 to 1. */
interface Scene { folds: readonly Fold[]; level(p: Point): number }
const sceneOf = (sheet: Ground): Scene => {
  const most = reach(sheet);
  return { folds: sheet.folds, level: (p) => sheet.height(p) / most };
};

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const map = part<HTMLCanvasElement>('map');
  const view = part<HTMLCanvasElement>('view');
  const turn = part<HTMLInputElement>('turn');
  const shift = part<HTMLInputElement>('shift');
  const form = part<HTMLFormElement>('form');
  const debrief = part('debrief');

  const rounds: Round[] = [];
  let index = 0;
  let round = newRound(MAPS[0]!, api.rng);
  rounds.push(round);
  let scene = sceneOf(FLAT);
  /** The fold that the controls move. It is drawn once it has a place, and can be pressed once the player has moved it. */
  let hand: { index: number; fold: Fold; drawn: boolean; moved: boolean } = { index: 0, fold: NEW_FOLD, drawn: true, moved: false };
  let busy = false;
  let answered = false;
  let yaw = -0.45;
  /** 0 to 1 while the markers cheer. */
  let cheer = 0;
  const loops = new Set<() => void>();

  const total = () => rounds.reduce((sum, each) => sum + (each.done ? points(each) : 0), 0);
  const token = (name: string): Rgb => parseRgb(api.color(name));

  /** Runs `step` with a share from 0 to 1 over some seconds, then `end`. Without motion it goes to the end at once. */
  function animate(seconds: number, step: (share: number) => void, end: () => void): void {
    if (api.reducedMotion) {
      step(1);
      end();
      return;
    }
    let share = 0;
    const stop = api.loop((passed) => {
      share = Math.min(1, share + passed / seconds);
      step(share);
      if (share < 1) return;
      loops.delete(stop);
      stop();
      end();
    });
    loops.add(stop);
  }

  /* ---------- Shared by both pictures ---------- */

  interface Paper { land(share: number): string; water(share: number): string; flat: string }
  function paper(): Paper {
    const [deep, land, high] = [token('--land-deep'), token('--land'), token('--bg')];
    const [shallow, water] = [token('--water-soft'), token('--water')];
    return {
      land: (share) => toCss(share < 0.4 ? mix(deep, land, share / 0.4) : mix(land, high, (share - 0.4) / 0.6)),
      water: (share) => toCss(mix(shallow, water, 0.4 * share)),
      flat: toCss(land),
    };
  }

  type Place = (p: Point) => [number, number];
  function trace(context: CanvasRenderingContext2D, shape: Shape, place: Place, close = true): void {
    context.beginPath();
    shape.forEach((p, i) => (i ? context.lineTo(...place(p)) : context.moveTo(...place(p))));
    if (close) context.closePath();
  }

  /** A tent or a boat with its middle at x, y. `size` is half its width. */
  function drawMarker(context: CanvasRenderingContext2D, kind: Kind, x: number, y: number, size: number): void {
    const shape = (corners: readonly (readonly [number, number])[]) => {
      context.beginPath();
      corners.forEach(([u, v], i) => (i ? context.lineTo(x + u * size, y + v * size) : context.moveTo(x + u * size, y + v * size)));
      context.closePath();
    };
    const body = kind === 'tent'
      ? [[[0, -0.95], [1.05, 0.8], [-1.05, 0.8]] as const]
      : [[[-1.1, 0.25], [1.1, 0.25], [0.65, 0.95], [-0.65, 0.95]] as const, [[-0.08, -1.05], [-0.08, 0.1], [-0.9, 0.1]] as const, [[0.12, -0.8], [0.8, 0.1], [0.12, 0.1]] as const];
    context.lineJoin = 'round';
    context.strokeStyle = api.color('--bg');
    context.lineWidth = Math.max(3, size * 0.35);
    for (const corners of body) { shape(corners); context.stroke(); }
    context.fillStyle = api.color(kind === 'tent' ? '--blaze' : '--water');
    for (const corners of body) { shape(corners); context.fill(); }
    if (kind === 'boat') return;
    context.fillStyle = api.color('--bg');
    shape([[0, -0.1], [0.38, 0.8], [-0.38, 0.8]]);
    context.fill();
  }

  /** How far a marker jumps while it cheers, from 0 to 1. The jumps run across the map as a wave. */
  const jump = ({ at }: Marker) => {
    const own = cheer * 1.7 - (at.x / WIDTH) * 0.7;
    return own > 0 && own < 1 ? Math.abs(Math.sin(own * 2 * Math.PI)) * (1 - own * 0.5) : 0;
  };

  /* ---------- The map from above ---------- */

  const width = () => Math.max(240, Math.round(map.parentElement!.clientWidth));
  const unit = () => width() / WIDTH;

  /** The grips of a crease: the slope is on the right of the way from a to b. */
  function grips(fold: Fold): { a: Point; b: Point; middle: Point } | null {
    const both = ends(fold);
    if (!both) return null;
    const n = facing(fold);
    const along = { x: n.y, y: -n.x };
    const middle = { x: (both[0].x + both[1].x) / 2, y: (both[0].y + both[1].y) / 2 };
    const far = Math.min(2.7, 0.34 * Math.hypot(both[0].x - both[1].x, both[0].y - both[1].y));
    return {
      middle,
      a: { x: middle.x - along.x * far, y: middle.y - along.y * far },
      b: { x: middle.x + along.x * far, y: middle.y + along.y * far },
    };
  }

  function drawMap(): void {
    const u = unit();
    const context = fitCanvas(map, width(), u * HEIGHT);
    map.style.aspectRatio = `${WIDTH} / ${HEIGHT}`;
    const place: Place = (p) => [p.x * u, p.y * u];
    const { land, water, flat } = paper();
    const [contour, sea, ink, white] = [token('--contour'), token('--water'), api.color('--ink'), api.color('--bg')];
    const { level } = scene;
    const all = pieces(scene.folds);
    const rough = scene.folds.length > 0;
    const fill = (shape: Shape, color: string) => {
      if (!shape.length) return;
      trace(context, shape, place);
      context.fillStyle = context.strokeStyle = color;
      context.lineWidth = 0.7;
      context.fill();
      context.stroke(); // closes the hairline between neighbours
    };
    const segment = (line: readonly [Point, Point] | null) => {
      if (!line) return;
      trace(context, line, place, false);
      context.stroke();
    };
    context.lineCap = 'round';
    context.lineJoin = 'round';

    for (const shape of all) {
      if (!rough) fill(shape, flat);
      else for (let n = 0; n < LINES; n++) {
        fill(cut(shape, (p) => level(p) - n / LINES), land(n / LINES));
        fill(cut(shape, (p) => -level(p) - n / LINES), water(n / LINES));
      }
    }
    context.strokeStyle = toCss(token('--ink'), 0.1);
    context.lineWidth = 1;
    for (let n = 1; n < WIDTH; n++) segment([{ x: n, y: 0 }, { x: n, y: HEIGHT }]);
    for (let n = 1; n < HEIGHT; n++) segment([{ x: 0, y: n }, { x: WIDTH, y: n }]);
    if (rough) {
      for (let n = 1 - LINES; n < LINES; n++) {
        if (n === 0) continue;
        context.strokeStyle = n > 0 ? toCss(contour, 0.6) : toCss(sea, 0.45);
        for (const shape of all) segment(levelLine(shape, (p) => level(p) - n / LINES));
      }
      for (const [color, thick] of [[white, 6], [api.color('--water'), 3]] as const) {
        context.strokeStyle = color;
        context.lineWidth = thick;
        for (const shape of all) segment(levelLine(shape, level));
      }
    }

    /** A crease with short strokes on its slope, as maps draw a bank. */
    const crease = (fold: Fold, color: string, thick: number, dash: number[] = []) => {
      const both = ends(fold);
      if (!both) return;
      const [[x1, y1], [x2, y2]] = [place(both[0]), place(both[1])];
      const n = facing(fold);
      const length = Math.hypot(x2 - x1, y2 - y1);
      const draw = (paint: string, extra: number) => {
        context.strokeStyle = paint;
        context.lineWidth = thick + extra;
        context.setLineDash(dash);
        context.beginPath();
        context.moveTo(x1, y1);
        context.lineTo(x2, y2);
        context.stroke();
        context.setLineDash([]);
        context.lineWidth = Math.max(1.5, thick - 1) + extra;
        context.beginPath();
        for (let at = 11; at < length - 4; at += 22) {
          const [x, y] = [x1 + ((x2 - x1) * at) / length, y1 + ((y2 - y1) * at) / length];
          context.moveTo(x, y);
          context.lineTo(x + n.x * 8, y + n.y * 8);
        }
        context.stroke();
      };
      draw(white, 3);
      draw(color, 0);
    };
    context.font = `600 15px ${FONT}`;
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    const aiming = !round.done && hand.drawn;
    round.folds.forEach((fold, i) => {
      if (answered) return;
      const lifted = aiming && hand.moved && hand.index === i;
      crease(fold, lifted ? api.color('--ink-2') : ink, 2, lifted ? [2, 7] : []);
    });
    if (round.done && !won(round)) for (const fold of round.puzzle.answer) crease(fold, api.color(answered ? '--ink' : '--blaze'), 2.5, answered ? [] : [9, 8]);

    const size = Math.min(16, Math.max(10, u * 0.34));
    for (const marker of round.puzzle.markers) {
      const [x, y] = place(marker.at);
      if (round.presses.length && !busy && !answered && !isRight(round.sheet, marker)) {
        for (const [color, thick] of [[white, 6], [api.color('--bad'), 3]] as const) {
          context.beginPath();
          context.arc(x, y, size * 1.65, 0, 2 * Math.PI);
          context.strokeStyle = color;
          context.lineWidth = thick;
          context.stroke();
        }
      }
      drawMarker(context, marker.kind, x, y - jump(marker) * 14, size);
    }

    if (!answered) round.folds.forEach((fold, i) => {
      const both = ends(fold);
      if (!both || (aiming && hand.index === i)) return;
      // The number stands on the flat side, at the end of the crease that is higher on the map.
      const [top, low] = both[0].y < both[1].y ? both : [both[1], both[0]];
      const n = facing(fold);
      const [x, y] = place({ x: top.x + 0.09 * (low.x - top.x), y: top.y + 0.09 * (low.y - top.y) });
      const inside = (v: number, most: number) => Math.min(most - 12, Math.max(12, v));
      haloText(context, String(i + 1), inside(x - n.x * 14, width()), inside(y - n.y * 14, u * HEIGHT), ink, white);
    });

    const own = aiming ? grips(hand.fold) : null;
    if (!own || busy) return;
    const red = api.color('--blaze');
    crease(hand.fold, red, 3);
    const n = facing(hand.fold);
    const [x, y] = place(own.middle);
    for (const [color, thick] of [[white, 8], [red, 3.5]] as const) {
      context.strokeStyle = color;
      context.lineWidth = thick;
      const tip = [x + n.x * 32, y + n.y * 32] as const;
      const angle = Math.atan2(n.y, n.x);
      context.beginPath();
      context.moveTo(x, y);
      context.lineTo(...tip);
      for (const bend of [2.5, -2.5]) {
        context.moveTo(...tip);
        context.lineTo(tip[0] + 11 * Math.cos(angle + bend), tip[1] + 11 * Math.sin(angle + bend));
      }
      context.stroke();
    }
    for (const [p, radius] of [[own.a, 9], [own.b, 9], [own.middle, 7]] as const) {
      context.beginPath();
      context.arc(...place(p), radius, 0, 2 * Math.PI);
      context.fillStyle = radius === 9 ? white : red;
      context.fill();
      context.strokeStyle = radius === 9 ? red : white;
      context.lineWidth = radius === 9 ? 3.5 : 2;
      context.stroke();
    }
    // The words stand on the half of the crease with more room between the markers.
    const beside = [own.b, own.a].map((end) => ({ x: (own.middle.x + end.x) / 2, y: (own.middle.y + end.y) / 2 }))
      .map((p) => ({ ...p, room: Math.min(...round.puzzle.markers.map(({ at }) => Math.hypot(at.x - p.x, at.y - p.y))) }))
      .reduce((p, q) => (q.room > p.room ? q : p));
    for (const [text, way] of [['slope', 1], ['flat', -1]] as const) {
      const [tx, ty] = place(beside);
      haloText(context, text, Math.min(width() - 22, Math.max(22, tx + way * n.x * 28)), Math.min(u * HEIGHT - 11, Math.max(11, ty + way * n.y * 20)), ink, white);
    }
  }

  /* ---------- The folded sheet from the side ---------- */

  function drawView(): void {
    const w = Math.max(220, Math.round(view.parentElement!.clientWidth));
    const h = Math.round(w * 0.68);
    const context = fitCanvas(view, w, h);
    view.style.aspectRatio = `${w} / ${h}`;
    const [cos, sin] = [Math.cos(yaw), Math.sin(yaw)];
    // The sheet has to fit whichever way it is turned.
    const s = (w - 20) / Math.hypot(WIDTH, HEIGHT);
    const depth = (p: Point) => (p.x - MIDDLE.x) * sin + (p.y - MIDDLE.y) * cos;
    const { level } = scene;
    // A sheet with a deep corner in front is moved up, and flattened a little if it is still too tall for the picture.
    const corners = pieces(scene.folds).flat().flatMap((p) => [[depth(p), level(p)], [depth(p), 0]] as const);
    let [lift, middle] = [LIFT, h / 2];
    for (; ; lift -= 0.05) {
      const rows = corners.map(([far, high]) => s * (far * Math.sin(EYE) - high * lift * Math.cos(EYE)));
      const [top, bottom] = [Math.min(...rows) - 14, Math.max(...rows) + 4];
      middle = Math.min(h - bottom, Math.max(-top, h / 2 + 6));
      if (bottom - top <= h || lift < 0.8) break;
    }
    const project = (p: Point, level: number): [number, number] => [
      w / 2 + s * ((p.x - MIDDLE.x) * cos - (p.y - MIDDLE.y) * sin),
      middle + s * (depth(p) * Math.sin(EYE) - level * lift * Math.cos(EYE)),
    ];
    const on: Place = (p) => project(p, level(p));
    const [bg, land, deep] = [token('--bg'), token('--land'), token('--land-deep')];
    const [shallow, sea] = [token('--water-soft'), token('--water')];
    const dark = bg[0] < 128;
    const [lit, shade] = dark ? [mix(deep, token('--ink'), 0.12), mix(land, bg, 0.25)] : [mix(land, bg, 0.45), deep];
    const all = pieces(scene.folds, { x: -sin, y: -cos });
    context.lineJoin = 'round';

    /** How much light falls on a flat piece, from 0 to 1. The light comes from the upper left of the picture. */
    const light = (shape: Shape): number => {
      const at = shape[0]!;
      const step = 1e-3;
      const inside = { x: shape.reduce((sum, p) => sum + p.x, 0) / shape.length, y: shape.reduce((sum, p) => sum + p.y, 0) / shape.length };
      const from = { x: (at.x + inside.x) / 2, y: (at.y + inside.y) / 2 };
      const gx = ((level({ x: from.x + step, y: from.y }) - level(from)) / step) * LIFT;
      const gy = ((level({ x: from.x, y: from.y + step }) - level(from)) / step) * LIFT;
      const [across, towards] = [gx * cos - gy * sin, gx * sin + gy * cos];
      return Math.min(1, Math.max(0, 0.62 + (0.75 * across + 0.35 * towards) / Math.hypot(1, gx, gy)));
    };
    const face = (shape: Shape, color: Rgb) => {
      if (!shape.length) return;
      trace(context, shape, on);
      context.fillStyle = toCss(color);
      context.fill();
      context.strokeStyle = toCss(token('--ink'), 0.16);
      context.lineWidth = 1;
      for (let n = 2; n < WIDTH; n += 2) {
        for (const line of [levelLine(shape, (p) => p.x - n), levelLine(shape, (p) => p.y - n)]) {
          if (!line) continue;
          trace(context, line, on, false);
          context.stroke();
        }
      }
      trace(context, shape, on);
      context.strokeStyle = toCss(token('--contour'), 0.9);
      context.lineWidth = 1.2;
      context.stroke();
    };

    const markers = [...round.puzzle.markers].sort((a, b) => depth(a.at) - depth(b.at));
    const size = Math.max(6, s * 0.27);
    const put = (marker: Marker, height: number) => {
      const [x, y] = project(marker.at, height);
      drawMarker(context, marker.kind, x, y - size * 0.8 - jump(marker) * 12, size);
    };
    const sunk = ({ at }: Marker) => level(at) < 0;
    // Everything under water, then the water itself, then everything above it: so each covers what lies behind.
    const wet = SHEET.some((p) => level(p) < 0) || all.flat().some((p) => level(p) < -1e-9);
    for (const shape of all) {
      const below = cut(shape, (p) => -level(p));
      if (below.length) face(below, mix(mix(shallow, sea, 0.35), shallow, light(below)));
    }
    for (const marker of markers) if (sunk(marker) && marker.kind === 'tent') put(marker, level(marker.at));
    if (wet) {
      trace(context, SHEET, (p) => project(p, 0));
      context.fillStyle = toCss(sea, dark ? 0.28 : 0.24);
      context.fill();
      context.strokeStyle = toCss(sea, 0.7);
      context.lineWidth = 1;
      context.stroke();
    }
    for (const shape of all) {
      const above = cut(shape, level);
      if (!above.length) continue;
      face(above, mix(shade, lit, light(above)));
      const coast = wet ? levelLine(shape, level) : null;
      if (!coast) continue;
      trace(context, coast, (p) => project(p, 0), false);
      context.strokeStyle = api.color('--water');
      context.lineWidth = 3;
      context.stroke();
    }
    for (const marker of markers) {
      if (!sunk(marker)) put(marker, level(marker.at));
      else if (marker.kind === 'boat') put(marker, 0);
    }
  }

  const redraw = () => {
    drawMap();
    drawView();
  };

  /* ---------- Words and numbers ---------- */

  const say = (text: string) => {
    part('said').textContent = text;
    api.announce(text);
  };

  function describe(): string {
    const { markers } = round.puzzle;
    const groups = new Map<string, number>();
    for (const { at, kind } of markers) {
      const away = { x: at.x - MIDDLE.x, y: at.y - MIDDLE.y };
      const where = Math.hypot(away.x, away.y) < 1.2 ? 'in the middle' : `${compass(away)}`;
      groups.set(`${kind} ${where}`, (groups.get(`${kind} ${where}`) ?? 0) + 1);
    }
    const list = [...groups].sort(([a], [b]) => (a < b ? 1 : -1)).map(([key, count]) => {
      const [kind, ...where] = key.split(' ');
      return `${plural(count, kind!)} ${where.join(' ')}`;
    });
    const folds = round.folds.map((fold, i) => `Fold ${i + 1}: ${whereabouts(fold)}.`).join(' ');
    return `Map from above, ${WIDTH} squares wide and ${HEIGHT} high. Seen from the middle: ${list.join(', ')}. ${folds} ${round.presses.length ? `${countRight(round.sheet, markers)} of ${markers.length} markers are right.` : 'No fold is pressed yet.'}`.replace(/ {2,}/g, ' ');
  }

  function showNumbers(): void {
    part('left').textContent = `${plural(pressesLeft(round), 'press')} left`;
    part('points').textContent = `${total()} of ${MAX_SCORE} points`;
    part('formula').textContent = round.folds.length ? `The output layer: ${formula(round.sheet)}` : 'The sheet from the side. It is still flat.';
    map.setAttribute('aria-label', describe());
    view.setAttribute('aria-label', round.folds.length
      ? `The folded sheet from the side, cut by the flat surface of the water. ${countRight(round.sheet, round.puzzle.markers)} of ${round.puzzle.markers.length} markers are right.`
      : 'The sheet from the side, still flat, with all markers on it.');
    showHand();
  }

  function showHand(): void {
    const { fold } = hand;
    turn.value = String(fold.turn);
    shift.value = String(fold.shift);
    part('turn-out').textContent = `${fold.turn}°`;
    part('shift-out').textContent = show(fold.shift);
    const words = whereabouts(fold);
    turn.setAttribute('aria-valuetext', `${fold.turn} degrees: ${words}`);
    shift.setAttribute('aria-valuetext', `${show(fold.shift)}: ${words}`);
    const again = hand.index < round.folds.length;
    part('press').textContent = `Press fold ${hand.index + 1}${again ? ' again' : ''}`;
    const need = fewest(round);
    const chips = part('folds');
    if (chips.childElementCount !== need) {
      chips.replaceChildren(...Array.from({ length: need }, (_, i) => {
        const chip = Object.assign(document.createElement('button'), { type: 'button', className: 'chip', textContent: `Fold ${i + 1}` });
        chip.addEventListener('click', () => {
          if (busy || i > round.folds.length) return;
          take(i);
          say(i < round.folds.length ? `Fold ${i + 1} is in your hand: ${whereabouts(hand.fold)}. Move it, then press it again.` : `Fold ${i + 1} is new. Place it, then press it.`);
        });
        return chip;
      }));
    }
    [...chips.children].forEach((chip, i) => {
      chip.setAttribute('aria-pressed', String(i === hand.index));
      (chip as HTMLButtonElement).disabled = i > round.folds.length;
      chip.toggleAttribute('data-used', i < round.folds.length);
    });
  }

  /* ---------- The fold in the hand ---------- */

  function take(i: number): void {
    hand = { index: i, fold: round.folds[i] ?? NEW_FOLD, drawn: true, moved: false };
    showHand();
    drawMap();
  }

  function move(fold: Fold): void {
    if (busy || round.done) return;
    hand = { ...hand, fold, drawn: true, moved: true };
    showHand();
    drawMap();
  }

  let drag: { mode: 'draw' | 'shift' | 'turn'; start: Point; still: boolean; fixed?: Point; endIsB?: boolean; offset?: number } | null = null;
  const pointed = (event: PointerEvent): Point => {
    const box = map.getBoundingClientRect();
    return { x: ((event.clientX - box.left) / box.width) * WIDTH, y: ((event.clientY - box.top) / box.height) * HEIGHT };
  };
  /** Squares from the middle of the sheet in the direction in which `shift` counts. */
  const along = (fold: Fold, p: Point) => beyond({ ...fold, side: 1, shift: 0 }, p);

  map.addEventListener('pointerdown', (event) => {
    if (busy || round.done || event.button !== 0) return;
    event.preventDefault();
    map.setPointerCapture(event.pointerId);
    const p = pointed(event);
    const u = map.getBoundingClientRect().width / WIDTH;
    const near = (q: Point) => Math.hypot(q.x - p.x, q.y - p.y) * u;
    const own = hand.drawn ? grips(hand.fold) : null;
    if (own && Math.min(near(own.a), near(own.b)) < GRIP) {
      const endIsB = near(own.b) <= near(own.a);
      drag = { mode: 'turn', start: p, still: true, fixed: endIsB ? own.a : own.b, endIsB };
      return;
    }
    // With every fold on the sheet, a finger on a crease picks that fold up.
    const onto = round.folds.length === fewest(round) ? round.folds.findIndex((fold, i) => !(hand.drawn && hand.index === i) && Math.abs(beyond(fold, p)) * u < NEAR) : -1;
    const held = own !== null && (near(own.middle) < GRIP || Math.abs(beyond(hand.fold, p)) * u < NEAR);
    if (!held && onto >= 0) take(onto);
    drag = held || onto >= 0
      ? { mode: 'shift', start: p, still: true, offset: along(hand.fold, p) - hand.fold.shift }
      : { mode: 'draw', start: p, still: true };
  });
  map.addEventListener('pointermove', (event) => {
    if (!drag || !map.hasPointerCapture(event.pointerId)) return;
    const p = pointed(event);
    const far = Math.hypot(p.x - drag.start.x, p.y - drag.start.y);
    if (drag.still && far < (drag.mode === 'draw' ? 0.6 : 0.12)) return;
    drag.still = false;
    if (drag.mode === 'draw') move(foldThrough(drag.start, p, 1));
    else if (drag.mode === 'shift') move(snap(hand.fold.turn, along(hand.fold, p) - drag.offset!, hand.fold.side));
    else if (Math.hypot(p.x - drag.fixed!.x, p.y - drag.fixed!.y) > 0.6) {
      move(drag.endIsB ? foldThrough(drag.fixed!, p, 1) : foldThrough(p, drag.fixed!, 1));
    }
  });
  map.addEventListener('pointerup', (event) => {
    // A tap on the flat side lets the ground slope there instead. A tap on the crease flips it as well.
    if (drag?.still && hand.drawn && (drag.mode === 'shift' || beyond(hand.fold, pointed(event)) < 0)) move(flip(hand.fold));
    drag = null;
  });
  map.addEventListener('pointercancel', () => (drag = null));

  const slid = () => move({ turn: Number(turn.value), shift: Number(shift.value), side: hand.fold.side });
  turn.addEventListener('input', slid);
  shift.addEventListener('input', slid);
  part('flip').addEventListener('click', () => move(flip(hand.fold)));

  /* ---------- Playing ---------- */

  /** Folds the picture from what it shows now to another sheet. */
  function foldTo(from: Ground, to: Ground, end: () => void): void {
    busy = true;
    const [low, high] = [reach(from), reach(to)];
    const [a, b] = [{ ...from, height: (p: Point) => from.height(p) / low }, { ...to, height: (p: Point) => to.height(p) / high }];
    animate(FOLDING, (share) => {
      // Overshoots a little and settles, as stiff paper does.
      const t = 1 + 2.2 * (share - 1) ** 3 + 1.2 * (share - 1) ** 2;
      const now = between(a, b, t);
      scene = { folds: [...from.folds, ...to.folds], level: now.height };
      if (share < 1) redraw();
    }, () => {
      busy = false;
      scene = sceneOf(to);
      end();
    });
  }

  function pressNow(): void {
    if (busy || round.done) return;
    const again = hand.index < round.folds.length;
    if (!hand.moved) {
      hand.drawn = true;
      drawMap();
      say(again ? 'This fold is already pressed here. Move it first.' : `Place fold ${hand.index + 1} first: draw a line across the map, or use Turn and Shift.`);
      return;
    }
    const made = press(round, hand.index, hand.fold);
    const free = round.folds.length < fewest(round);
    hand = free ? { index: round.folds.length, fold: NEW_FOLD, drawn: false, moved: false } : { index: made.index, fold: round.folds[made.index]!, drawn: false, moved: false };
    foldTo(made.before, made.after, () => {
      const words = explainPress(round, made);
      showNumbers();
      redraw();
      part('said').textContent = words;
      api.announce(round.done ? words : `${words} ${plural(pressesLeft(round), 'press')} left.`);
      if (!round.done) return;
      if (!won(round) || api.reducedMotion) closeRound();
      else {
        busy = true;
        animate(CHEER, (share) => {
          cheer = share < 1 ? share : 0;
          redraw();
        }, () => {
          busy = false;
          closeRound();
        });
      }
    });
  }

  function openRound(): void {
    round = rounds[index]!;
    scene = sceneOf(FLAT);
    hand = { index: 0, fold: NEW_FOLD, drawn: true, moved: false };
    drag = null;
    answered = false;
    part('title').textContent = `Map ${index + 1} of ${MAPS.length}: ${title(round.puzzle).toLowerCase()}`;
    part('task').textContent = task(round.puzzle);
    part('said').textContent = 'Draw a line across the map, or use Turn and Shift. The short strokes and the arrow show where the ground will slope. Then press the fold.';
    part('folds').replaceChildren();
    part('said').hidden = false;
    form.hidden = false;
    debrief.hidden = true;
    showNumbers();
    redraw();
  }

  function goTo(next: number): void {
    if (busy) return;
    index = next;
    rounds[index] = newRound(MAPS[index]!, api.rng);
    openRound();
    part('title').focus({ preventScroll: true });
    root.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
    api.announce(task(round.puzzle));
  }

  function button(text: string, main: boolean, act: () => void): HTMLButtonElement {
    const made = Object.assign(document.createElement('button'), { type: 'button', textContent: text, className: main ? 'button' : 'button quiet' });
    made.addEventListener('click', act);
    return made;
  }
  const element = (tag: string, text: string, className = '') => Object.assign(document.createElement(tag), { textContent: text, className });

  function closeRound(): void {
    form.hidden = true;
    part('said').hidden = won(round); // the text below begins with the same news
    const heading = element('p', `${won(round) ? 'Map sorted' : 'Map not sorted'}: ${points(round)} of ${POINTS} points`, 'title');
    const actions = element('div', '', 'link-row');
    const again = button('Try this kind again', false, () => goTo(index));
    actions.append(index === MAPS.length - 1 ? button('Finish', true, finish) : button('Next map', true, () => goTo(index + 1)), again);
    if (!won(round)) {
      const { answer, markers } = round.puzzle;
      const reveal = button('Fold the dashed lines', false, () => {
        if (busy) return;
        reveal.remove();
        answered = true;
        const to = solve(answer, markers);
        foldTo(round.sheet, to, () => {
          redraw();
          part('formula').textContent = `The output layer: ${formula(to)}`;
          say(`This is one way: ${answer.map((fold, i) => `fold ${i + 1}, ${whereabouts(fold)}`).join('; ')}.`);
        });
        again.focus({ preventScroll: true });
      });
      actions.append(reveal);
    }
    debrief.replaceChildren(heading, ...explainRound(round).map((text) => element('p', text)), actions);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    debrief.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function finish(): void {
    if (busy) return;
    const score = total();
    const list = document.createElement('ul');
    list.append(...[
      'One hidden ReLU unit is one crease: 0 on one side, a steady climb on the other.',
      'Each unit adds one bend to the boundary. One gives a straight line, two part the corners of XOR, and three can close a ring.',
      'You placed the folds by looking at the map. Training has to find them by following the slope of the loss, from a random start. It gets more units than it needs, because then some of them start in a useful place.',
    ].map((text) => element('li', text)));
    debrief.replaceChildren(element('p', 'What to take with you', 'title'), list);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    pressNow();
  });
  for (const slider of [turn, shift]) {
    // Browsers disagree on whether Enter in a slider submits its form.
    slider.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter') return;
      event.preventDefault();
      if (!event.repeat) pressNow();
    });
  }
  let turning = false;
  part('spin').addEventListener('click', () => {
    if (turning) return;
    turning = true;
    const from = yaw;
    animate(TURNING, (share) => {
      yaw = from + (Math.PI / 4) * share * (2 - share);
      if (!busy) drawView();
    }, () => (turning = false));
  });

  const stopTheme = api.onThemeChange(redraw);
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    if (width() === drawnAt) return;
    drawnAt = width();
    redraw();
  });
  openRound();
  drawnAt = width();
  resize.observe(map.parentElement!);
  // Labels are drawn into the canvas, so they have to be drawn again once the font has arrived.
  let open = true;
  void document.fonts?.load(`600 15px ${FONT}`).then(() => {
    if (open) drawMap();
  }, () => {});

  return () => {
    open = false;
    for (const stop of loops) stop();
    stopTheme();
    resize.disconnect();
  };
}
