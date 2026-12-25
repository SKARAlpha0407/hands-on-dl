/** Draws Shape Shifter and handles its dials. The rules, the photos and the maths are in logic.ts. */
import { fitCanvas, haloText, mix, parseRgb, toCss, type Rgb } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  code, describe, evidence, explainRound, explainSheet, firstSetting, isOnItsSide, isRight, landing, MAX_SCORE, newDials, newGame, ORDERS, orderName, plural, points, POINTS,
  print, printShape, refuse, ROUNDS, SHEETS, sizes, stars, TAKEAWAYS, TASKS, TITLES, tuple, turn, won,
  type Photo, type Round, type RoundId, type Setting,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** Seconds for the numbers to run onto the paper, and for the axes to change places. */
const POUR = 1.3;
const SWAP = 0.7;
/** Pixels to drag for one click of a dial. */
const NOTCH = 26;
const DIALS: Record<RoundId, readonly string[]> = {
  fold: ['Rows', 'Columns'], axes: ['Rows of the fold', 'Length of a row'], stack: ['Photos', 'Rows', 'Columns'], colour: ['Axis 0', 'Axis 1', 'Axis 2'],
};
const arrow = (path: string) => `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`;

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span data-paper></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="film">
    <canvas role="img" data-film></canvas>
    <p data-evidence></p>
  </div>
  <div class="board">
    <div class="table">
      <canvas role="img" data-print></canvas>
      <p class="caption" data-caption></p>
      <ol class="sheets" data-sheets></ol>
    </div>
    <div class="side">
      <form data-form>
        <div class="dials" data-dials role="group" aria-label="Reshape: fold the strip"></div>
        <fieldset data-orders><legend>Then transpose</legend><div data-choices></div></fieldset>
        <p class="plan"><code data-code></code><span data-plan></span></p>
        <button class="button">Develop</button>
      </form>
      <div class="debrief" data-debrief role="group" aria-label="How this round went" tabindex="-1" hidden></div>
      <p class="said" data-said></p>
    </div>
  </div>`;

interface Box { x: number; y: number; width: number; height: number }
/** A place on the paper for each number, and the outlines of the paper. */
interface Layout { unit: number; papers: Box[]; at(k: number): [x: number, y: number] }

/** Fits a print of the given shape into a box. A stack is laid out as a contact sheet. */
function arrange(round: RoundId, shape: readonly number[], box: Box): Layout {
  const pages = round === 'stack' ? shape[0]! : 1;
  const [rows, cols] = (round === 'stack' ? shape.slice(1) : shape) as [number, number];
  const depth = round === 'colour' ? shape[2]! : 1;
  const gap = pages > 12 ? 3 : 10;
  let best = { unit: 0, across: 1 };
  for (let across = 1; across <= pages; across++) {
    const down = Math.ceil(pages / across);
    const unit = Math.min((box.width - gap * (across - 1)) / (across * cols), (box.height - gap * (down - 1)) / (down * rows), 34);
    if (unit > best.unit) best = { unit, across };
  }
  const { unit, across } = best;
  const down = Math.ceil(pages / across);
  const [w, h] = [cols * unit, rows * unit];
  const left = box.x + (box.width - across * w - (across - 1) * gap) / 2;
  const top = box.y + (box.height - down * h - (down - 1) * gap) / 2;
  const papers = Array.from({ length: pages }, (_, i) => ({ x: left + (i % across) * (w + gap), y: top + Math.floor(i / across) * (h + gap), width: w, height: h }));
  return {
    unit, papers,
    at(k) {
      const cell = Math.floor(k / depth);
      const paper = papers[Math.floor(cell / (rows * cols))]!;
      const inside = cell % (rows * cols);
      return [paper.x + (inside % cols) * unit, paper.y + Math.floor(inside / cols) * unit];
    },
  };
}

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const film = part<HTMLCanvasElement>('film');
  const paper = part<HTMLCanvasElement>('print');
  const form = part<HTMLFormElement>('form');
  const debrief = part('debrief');
  const sheetList = part('sheets');

  const game = newGame(api.rng);
  let index = 0;
  let round: Round = game[0]!;
  let setting: Setting = firstSetting(round.photo);
  let dials = newDials(setting.shape);
  /** The sheet on the table: null while the paper is still blank. */
  let shown: Setting | null = null;
  let running: { setting: Setting; time: number; total: number } | null = null;
  let stopRun = () => {};
  let palette: Rgb[] | null = null;

  /* ---------- Colours ---------- */

  /** One colour for each letter in the drawings, then the red edge and the blue corner. */
  function colours(): Rgb[] {
    const token = (name: string) => parseRgb(api.color(name));
    const light = (rgb: Rgb) => rgb[0] + rgb[1] + rgb[2];
    const [bright, dark] = [token('--bg'), token('--ink')].sort((a, b) => light(b) - light(a)) as [Rgb, Rgb];
    const [sun] = [token('--warn'), token('--warn-soft')].sort((a, b) => light(b) - light(a)) as [Rgb, Rgb];
    const sky = mix(token('--water-soft'), token('--water'), 0.25);
    return (palette ??= [sky, bright, token('--land'), token('--land-deep'), token('--contour'), token('--water'), dark, sun, token('--blaze'), token('--water')]);
  }

  /* ---------- The strip ---------- */

  function drawFilm(): void {
    const { photo } = round;
    const width = Math.max(240, Math.round(film.parentElement!.clientWidth));
    const height = 118;
    const context = fitCanvas(film, width, height);
    film.style.height = `${height}px`;
    const count = photo.strip.length;
    const x = (place: number) => 1 + ((width - 2) * place) / count;
    const [top, tall] = [32, 58];
    const frame = { y: top + 10, height: tall - 20 };

    context.fillStyle = api.color('--surface-2');
    context.fillRect(0, top, width, tall);
    context.fillStyle = api.color('--bg');
    for (let hole = 5; hole < width - 6; hole += 14) for (const y of [top + 2.5, top + tall - 7.5]) context.fillRect(hole, y, 7, 5);
    context.fillRect(0, frame.y, width, frame.height);
    const edges = new Set(photo.edge);
    photo.strip.forEach((value, place) => {
      const bar = photo.round === 'colour';
      context.fillStyle = bar ? api.color(edges.has(place) ? '--blaze' : '--ink-2') : toCss(colours()[value]!);
      const size = bar ? value * frame.height : frame.height;
      context.fillRect(x(place), frame.y + frame.height - size, Math.max(x(1) - x(0) - (x(1) - x(0) > 3 ? 0.75 : 0), edges.has(place) ? 1.5 : 0.8), size);
    });

    // Marks above the strip: a tick for each place, or a bracket for places that are neighbours.
    context.font = `500 14px ${FONT}`;
    context.textBaseline = 'alphabetic';
    context.textAlign = 'center';
    context.lineWidth = 2;
    const middle = (x(1) - x(0)) / 2;
    const inOne = photo.edge[1]! - photo.edge[0]! === 1;
    const labels: { x: number; text: string; color: string; first: boolean }[] = [];
    if (inOne) {
      const [from, to] = [x(photo.edge[0]!), x(photo.edge.at(-1)! + 1)];
      context.strokeStyle = api.color('--blaze');
      context.beginPath();
      context.moveTo(from + 1, top - 2);
      context.lineTo(from + 1, top - 9);
      context.lineTo(to - 1, top - 9);
      context.lineTo(to - 1, top - 2);
      context.stroke();
      labels.push({ x: (from + to) / 2, text: `${photo.edge[0]} to ${photo.edge.at(-1)}`, color: '--ink', first: true });
    } else {
      for (const place of photo.edge) {
        const corner = photo.corners.includes(place);
        const at = x(place) + middle;
        context.strokeStyle = context.fillStyle = api.color(corner ? '--water' : '--blaze');
        context.beginPath();
        context.moveTo(at, top - 2);
        context.lineTo(at, top - 9);
        context.stroke();
        if (corner) {
          context.beginPath();
          context.moveTo(at, top - 1);
          context.lineTo(at - 6, top - 11);
          context.lineTo(at + 6, top - 11);
          context.fill();
        }
        labels.push({ x: at, text: String(place), color: '--ink', first: corner });
      }
    }
    // Numbers where there is room, those of the corners first.
    const taken: [number, number][] = [];
    for (const { x: at, text, color } of labels.sort((a, b) => Number(b.first) - Number(a.first))) {
      const half = context.measureText(text).width / 2;
      const place = Math.min(width - half - 1, Math.max(half + 1, at));
      if (taken.some(([from, to]) => place - half < to + 7 && place + half > from - 7)) continue;
      taken.push([place - half, place + half]);
      context.fillStyle = api.color(color);
      context.fillText(text, place, 16);
    }

    // Below: where the sheet on the table folded the strip, so that both can be compared.
    if (shown && !running) {
      const fold = shown.shape.at(-1)! === 3 && photo.round === 'colour' ? shown.shape[1]! * 3 : shown.shape.at(-1)!;
      context.strokeStyle = api.color('--ink');
      context.lineWidth = 1.5;
      context.beginPath();
      for (let place = 0; place < count; place += fold) {
        context.moveTo(x(place) + middle, top + tall + 2);
        context.lineTo(x(place) + middle, top + tall + 9);
      }
      context.stroke();
      context.textAlign = 'left';
      context.fillStyle = api.color('--ink');
      context.fillText(`${round.done && !won(round) ? 'The right fold' : 'Your fold'}: a new row every ${fold} numbers`, 1, height - 4);
    }

    if (running) {
      const read = x(count * poured(running.time));
      context.fillStyle = toCss(parseRgb(api.color('--surface-2')), 0.8);
      context.fillRect(0, frame.y, read, frame.height);
      context.fillStyle = api.color('--ink');
      context.fillRect(Math.min(width - 3, read), top - 4, 3, tall + 8);
    }
    film.setAttribute('aria-label', `The strip, drawn as a film. ${evidence(photo)}`);
  }

  /* ---------- The paper ---------- */

  const poured = (time: number) => Math.min(1, time / POUR);
  const swaps = (each: Setting) => each.shape.length === 2 && each.order[0] === 1;

  /** Draws a print into a box. `time` in seconds stops it half way; without it, the print is finished. */
  function drawPrint(context: CanvasRenderingContext2D, photo: Photo, each: Setting, box: Box, time = Infinity): Layout {
    const end = arrange(photo.round, printShape(each), box);
    const share = Math.min(1, Math.max(0, (time - POUR) / SWAP));
    // Before the axes change places, the numbers lie as the fold left them.
    const start = swaps(each) && share < 1 ? arrange(photo.round, each.shape, box) : null;
    const eased = share * share * (3 - 2 * share);
    const blend = (a: number, b: number) => (start ? a + (b - a) * eased : b);
    const unit = blend(start?.unit ?? 0, end.unit);
    const read = photo.strip.length * poured(time);
    const places = landing(each);

    end.papers.forEach((sheet, i) => {
      const from = start?.papers[i] ?? sheet;
      context.fillStyle = api.color('--bg');
      context.strokeStyle = api.color('--contour');
      context.lineWidth = 1;
      const frame = [blend(from.x, sheet.x) - 3.5, blend(from.y, sheet.y) - 3.5, blend(from.width, sheet.width) + 7, blend(from.height, sheet.height) + 7] as const;
      context.fillRect(...frame);
      if (end.papers.length <= 12) context.strokeRect(...frame);
    });

    const cell = (k: number, color: string) => {
      const [bx, by] = end.at(k);
      const [ax, ay] = start ? start.at(places[k]!) : [bx, by];
      const [left, top] = [blend(ax, bx), blend(ay, by)];
      context.fillStyle = color;
      // Whole pixels, or thin seams show between the cells. The nudge makes neighbours agree on a tie of exactly half a pixel.
      const whole = (value: number) => Math.round(value + 0.001);
      const [x0, y0] = [whole(left), whole(top)];
      context.fillRect(x0, y0, Math.max(1, whole(left + unit) - x0), Math.max(1, whole(top + unit) - y0));
    };
    if (photo.round === 'colour') {
      // Red, green and blue light add up, one number at a time.
      for (let k = 0; k < places.length; k += 3) {
        const [r, g, b] = [0, 1, 2].map((i) => (places[k + i]! < read ? photo.strip[places[k + i]!]! * 255 : null));
        if (r !== null || g !== null || b !== null) cell(k, toCss([r ?? 0, g ?? 0, b ?? 0]));
      }
    } else {
      places.forEach((place, k) => {
        if (place < read) cell(k, toCss(colours()[photo.strip[place]!]!));
      });
    }
    return end;
  }

  /** The blank paper, and the way along which the first numbers will run. */
  function drawPlan(context: CanvasRenderingContext2D, box: Box): void {
    const { round: id } = round.photo;
    const { unit, papers, at } = arrange(id, printShape(setting), box);
    context.strokeStyle = api.color('--contour');
    context.fillStyle = api.color('--bg');
    context.lineWidth = 1;
    for (const { x, y, width, height } of papers) {
      context.fillRect(x - 3.5, y - 3.5, width + 7, height + 7);
      context.strokeRect(x - 3.5, y - 3.5, width + 7, height + 7);
    }
    if (unit >= 6) {
      context.strokeStyle = api.color('--rule');
      context.beginPath();
      for (const { x, y, width, height } of papers) {
        for (let c = 1; c * unit < width - 1; c++) { context.moveTo(x + c * unit, y); context.lineTo(x + c * unit, y + height); }
        for (let r = 1; r * unit < height - 1; r++) { context.moveTo(x, y + r * unit); context.lineTo(x + width, y + r * unit); }
      }
      context.stroke();
    }
    const places = landing(setting);
    const where = new Map(places.map((place, k) => [place, k]));
    const spot = (place: number): [number, number] => {
      const [x, y] = at(where.get(place)!);
      return [x + unit / 2, y + unit / 2];
    };
    const [sx, sy] = spot(0);
    // The first number that lands in another cell shows the direction.
    let next = 1;
    while (next < places.length - 1 && spot(next).every((value, i) => value === [sx, sy][i])) next++;
    const [nx, ny] = spot(next);
    const far = Math.hypot(nx - sx, ny - sy);
    const [dx, dy] = [(nx - sx) / far, (ny - sy) / far];
    const sheet = papers[0]!;
    const reach = Math.max(18, (dx > 0.5 ? sheet.width : sheet.height) - unit);
    const [ex, ey] = [sx + dx * reach, sy + dy * reach];
    for (const [color, thick] of [['--bg', 7], ['--blaze', 3]] as const) {
      context.strokeStyle = api.color(color);
      context.lineWidth = thick;
      context.lineCap = 'round';
      context.beginPath();
      context.moveTo(sx, sy);
      context.lineTo(ex, ey);
      for (const side of [1, -1]) {
        context.moveTo(ex, ey);
        context.lineTo(ex - dx * 9 + dy * 7 * side, ey - dy * 9 + dx * 7 * side);
      }
      context.stroke();
    }
    context.beginPath();
    context.arc(sx, sy, 5, 0, 2 * Math.PI);
    context.fillStyle = api.color('--blaze');
    context.fill();
    context.font = `500 14px ${FONT}`;
    context.textBaseline = 'middle';
    context.textAlign = 'center';
    const label = dx > 0.5 ? 'the strip starts here and runs right' : 'the strip starts here and runs down';
    const half = context.measureText(label).width / 2 + 4;
    haloText(context, label, Math.min(box.x + box.width - half, Math.max(box.x + half, sx + dx * reach / 2)), Math.max(12, dx > 0.5 ? sy + Math.max(unit, 20) : sy + reach / 2), api.color('--ink'), api.color('--bg'));
  }

  function drawPaper(): void {
    const width = Math.max(240, Math.round(paper.clientWidth));
    const height = Math.round(Math.min(360, Math.max(230, width * 0.62)));
    const context = fitCanvas(paper, width, height);
    paper.style.height = `${height}px`;
    context.fillStyle = api.color('--surface');
    context.fillRect(0, 0, width, height);
    const box = { x: 14, y: 14, width: width - 28, height: height - 28 };
    const { photo } = round;
    if (running) drawPrint(context, photo, running.setting, box, running.time);
    else if (shown) {
      const { papers } = drawPrint(context, photo, shown, box);
      // A good photo goes into the album: a mount on each corner.
      if (isRight(photo, shown)) {
        context.fillStyle = api.color('--ink');
        for (const { x, y, width: w, height: h } of papers) {
          for (const [cx, cy, sx, sy] of [[x - 6, y - 6, 1, 1], [x + w + 6, y - 6, -1, 1], [x - 6, y + h + 6, 1, -1], [x + w + 6, y + h + 6, -1, -1]] as const) {
            context.beginPath();
            context.moveTo(cx, cy);
            context.lineTo(cx + 16 * sx, cy);
            context.lineTo(cx, cy + 16 * sy);
            context.fill();
          }
        }
      }
    } else drawPlan(context, box);
    paper.setAttribute('aria-label', shown || running
      ? `A print of ${describe(photo.round, (running?.setting ?? shown)!)}. ${running ? '' : isRight(photo, shown!) ? `It shows ${photo.name}.` : isOnItsSide(photo, shown!) ? 'It lies on its side.' : 'It is scrambled.'}`
      : `Blank paper for ${describe(photo.round, setting)}.`);
  }

  /** The paper that is left, and small copies of the sheets that are used. */
  function drawSheets(prints: readonly { photo: Photo; setting: Setting | null; text: string }[]): void {
    sheetList.replaceChildren(...prints.map(({ photo, setting: each, text }) => {
      const item = document.createElement('li');
      const canvas = document.createElement('canvas');
      canvas.setAttribute('aria-hidden', 'true');
      const [width, height] = [108, 76];
      const context = fitCanvas(canvas, width, height);
      context.fillStyle = api.color(each ? '--surface' : '--bg');
      context.fillRect(0, 0, width, height);
      if (each) drawPrint(context, photo, each, { x: 8, y: 8, width: width - 16, height: height - 16 });
      item.append(canvas, Object.assign(document.createElement('span'), { textContent: text }));
      item.toggleAttribute('data-used', each !== null);
      return item;
    }));
  }

  /* ---------- The dials ---------- */

  const axes = () => setting.shape.length;
  const options = () => sizes(round.photo.strip.length, axes());

  function buildDials(): void {
    const names = DIALS[round.photo.round];
    part('dials').innerHTML = names.map((name, axis) => `
      <div class="dial">
        <span class="name">${name}</span>
        <button type="button" tabindex="-1" data-turn="1" data-axis="${axis}" aria-label="${name}: larger">${arrow('m5 15 7-7 7 7')}</button>
        <div class="drum" role="spinbutton" tabindex="0" data-drum="${axis}" aria-label="${name}"></div>
        <button type="button" tabindex="-1" data-turn="-1" data-axis="${axis}" aria-label="${name}: smaller">${arrow('m5 9 7 7 7-7')}</button>
      </div>`).join('');
    const orders = ORDERS[round.photo.round];
    part('orders').hidden = orders.length < 2;
    part('choices').innerHTML = orders.map((order, i) => `
      <label><input type="radio" name="order" value="${i}"${i ? '' : ' checked'} /><span>${orderName(order)} <code>${tuple(order)}</code></span></label>`).join('');
  }

  /** Writes the setting on the dials and next to them. */
  function showSetting(): void {
    const all = options();
    root.querySelectorAll<HTMLElement>('[data-drum]').forEach((drum, axis) => {
      const size = setting.shape[axis]!;
      const before = Number(drum.getAttribute('aria-valuenow'));
      if (before === size) return;
      const at = all.indexOf(size);
      const wheel = Object.assign(document.createElement('span'), { className: before ? (size > before ? 'wheel up' : 'wheel down') : 'wheel' });
      wheel.append(...[all[at + 1], size, all[at - 1]].map((value) => Object.assign(document.createElement('span'), { textContent: value === undefined ? '' : String(value) })));
      drum.replaceChildren(wheel);
      drum.setAttribute('aria-valuenow', String(size));
      drum.setAttribute('aria-valuemin', String(all[0]));
      drum.setAttribute('aria-valuemax', String(all.at(-1)));
    });
    part('code').textContent = code(setting);
    part('plan').textContent = `${setting.shape.join(' × ')} = ${round.photo.strip.length} numbers. Prints ${describe(round.photo.round, setting)}.`;
  }

  /** The setting has changed, so blank paper goes on the table again. */
  function changed(): void {
    shown = null;
    part('caption').textContent = '';
    showSetting();
    drawPaper();
    drawFilm();
  }

  function setSize(axis: number, size: number): void {
    if (running || round.done || setting.shape[axis] === size) return;
    dials = turn(dials, axis, size);
    setting = { ...setting, shape: dials.shape };
    changed();
  }
  function click(axis: number, notches: number, from = options().indexOf(setting.shape[axis]!)): void {
    const all = options();
    setSize(axis, all[Math.min(all.length - 1, Math.max(0, from + notches))]!);
  }

  const drumOf = (event: Event) => (event.target as Element).closest<HTMLElement>('[data-drum]');
  part('dials').addEventListener('click', (event) => {
    const button = (event.target as Element).closest<HTMLElement>('[data-turn]');
    if (button) click(Number(button.dataset.axis), Number(button.dataset.turn));
  });
  part('dials').addEventListener('keydown', (event) => {
    const drum = drumOf(event);
    if (!drum) return;
    const axis = Number(drum.dataset.drum);
    const moves: Record<string, number> = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 3, PageDown: -3, Home: -99, End: 99 };
    const move = moves[event.key];
    if (move !== undefined) click(axis, move);
    else if (event.key === 'Enter' && !event.repeat) form.requestSubmit();
    else return;
    event.preventDefault();
  });
  let drag: { axis: number; y: number; from: number; moved: boolean } | null = null;
  part('dials').addEventListener('pointerdown', (event) => {
    const drum = drumOf(event);
    if (!drum || event.button !== 0) return;
    const axis = Number(drum.dataset.drum);
    drum.setPointerCapture(event.pointerId);
    drag = { axis, y: event.clientY, from: options().indexOf(setting.shape[axis]!), moved: false };
  });
  part('dials').addEventListener('pointermove', (event) => {
    if (!drag) return;
    // The larger number stands above, so pulling down brings it to the middle.
    const notches = Math.round((event.clientY - drag.y) / NOTCH);
    if (notches) drag.moved = true;
    if (drag.moved) click(drag.axis, notches, drag.from);
  });
  part('dials').addEventListener('pointerup', (event) => {
    if (!drag) return;
    const { axis, moved } = drag;
    drag = null;
    if (moved) return;
    // A tap on the number above or below the middle picks that one.
    const { top, height } = drumOf(event)!.getBoundingClientRect();
    const where = (event.clientY - top) / height;
    if (where < 1 / 3) click(axis, 1);
    else if (where > 2 / 3) click(axis, -1);
  });
  part('dials').addEventListener('pointercancel', () => (drag = null));
  part('orders').addEventListener('change', (event) => {
    if (running || round.done) return;
    setting = { ...setting, order: [...ORDERS[round.photo.round][Number((event.target as HTMLInputElement).value)]!] };
    changed();
  });

  /* ---------- Playing ---------- */

  const total = () => game.reduce((sum, each) => sum + (each.done ? points(each) : 0), 0);

  function showStatus(): void {
    part('paper').textContent = `${plural(SHEETS - round.sheets.length, 'sheet')} left`;
    part('points').textContent = `${total()} of ${MAX_SCORE} points`;
    drawSheets(Array.from({ length: SHEETS }, (_, i) => {
      const each = round.sheets[i] ?? null;
      return { photo: round.photo, setting: each, text: each ? tuple(printShape(each)) : `Worth ${POINTS[i]}` };
    }));
  }

  function openRound(next: number): void {
    index = next;
    round = game[index]!;
    setting = firstSetting(round.photo);
    dials = newDials(setting.shape);
    shown = null;
    const { round: id } = round.photo;
    part('title').textContent = `Round ${index + 1} of ${ROUNDS.length}: ${TITLES[id]}`;
    part('task').textContent = TASKS[id];
    part('evidence').textContent = evidence(round.photo);
    part('said').textContent = 'Work out the shape from the strip, set the dials, then develop.';
    part('caption').textContent = '';
    form.hidden = false;
    debrief.hidden = true;
    buildDials();
    showSetting();
    showStatus();
    redraw();
  }

  function redraw(): void {
    drawFilm();
    drawPaper();
  }

  const make = (tag: string, text: string, className = '') => Object.assign(document.createElement(tag), { textContent: text, className });

  function openDebrief(...content: HTMLElement[]): void {
    debrief.replaceChildren(...content);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    debrief.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function closeRound(): void {
    form.hidden = true;
    const last = index === ROUNDS.length - 1;
    const next = Object.assign(document.createElement('button'), { type: 'button', className: 'button', textContent: last ? 'Open the album' : 'Next round' });
    next.addEventListener('click', () => {
      if (last) {
        finish();
        return;
      }
      openRound(index + 1);
      part('title').focus({ preventScroll: true });
      root.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
      api.announce(`${TASKS[round.photo.round]} ${evidence(round.photo)}`);
    });
    openDebrief(
      make('p', `${won(round) ? 'Photo saved' : 'Photo lost'}: ${points(round)} of ${POINTS[0]} points`, 'title'),
      ...explainRound(round).map((text) => make('p', text)), next,
    );
    if (!won(round)) {
      shown = round.photo.answer;
      part('caption').textContent = 'This is what the camera saw.';
      redraw();
    }
  }

  function finish(): void {
    const score = total();
    const saved = game.filter(won).length;
    part('caption').textContent = `Your album: ${saved} of ${game.length} photos came out.`;
    part('said').hidden = true;
    drawSheets(game.map((each) => ({ photo: each.photo, setting: each.sheets.at(-1)!, text: won(each) ? `${points(each)} points` : 'Scrambled' })));
    const list = document.createElement('ul');
    list.append(...TAKEAWAYS.map((text) => make('li', text)));
    openDebrief(make('p', 'What to take with you', 'title'), list);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  function arrive(): void {
    const { setting: used } = running!;
    stopRun();
    stopRun = () => {};
    running = null;
    shown = used;
    const words = explainSheet(round, used);
    part('caption').textContent = isRight(round.photo, used) ? round.photo.name : `${tuple(printShape(used))}: ${isOnItsSide(round.photo, used) ? 'on its side' : 'scrambled'}, and no error`;
    part('said').textContent = words;
    showStatus();
    redraw();
    api.announce(round.done ? words : `${words} ${plural(SHEETS - round.sheets.length, 'sheet')} left.`);
    if (round.done) closeRound();
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    if (round.done && !running) return;
    if (running) {
      // A second press is for people in a hurry.
      arrive();
      return;
    }
    const problem = refuse(round, setting);
    if (problem) {
      part('said').textContent = problem;
      api.announce(problem);
      return;
    }
    print(round, setting);
    running = { setting: round.sheets.at(-1)!, time: 0, total: POUR + (swaps(setting) ? SWAP : 0) };
    part('caption').textContent = 'Developing';
    // On a phone the button is far below the paper, and the picture is the reward.
    paper.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
    if (api.reducedMotion) {
      arrive();
      return;
    }
    stopRun = api.loop((seconds) => {
      if (!running) return;
      running.time += seconds;
      if (running.time >= running.total) arrive();
      else redraw();
    });
  });

  const repaint = () => {
    palette = null;
    redraw();
    if (part('said').hidden) return;
    showStatus();
  };
  const stopTheme = api.onThemeChange(() => {
    repaint();
    if (part('said').hidden) drawSheets(game.map((each) => ({ photo: each.photo, setting: each.sheets.at(-1)!, text: won(each) ? `${points(each)} points` : 'Scrambled' })));
  });
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    // Both canvases follow this width. Heights change while drawing, and must not start another round.
    const width = film.parentElement!.clientWidth;
    if (width === drawnAt) return;
    drawnAt = width;
    redraw();
  });

  openRound(0);
  resize.observe(film.parentElement!);
  // Numbers are drawn into the canvas, so they have to be drawn again once the font has arrived.
  let open = true;
  void document.fonts?.load(`500 14px ${FONT}`).then(() => {
    if (open) redraw();
  }, () => {});

  return () => {
    open = false;
    stopRun();
    stopTheme();
    resize.disconnect();
  };
}
