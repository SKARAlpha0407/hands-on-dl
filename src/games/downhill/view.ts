/** Draws the Downhill game and handles its controls. The rules and the maths are in logic.ts. */
import { contourLines, fitCanvas, haloText, mix, niceStep, parseRgb, strokeLines, toCss } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  BUDGET, compass, distance, explainRound, explainStep, foundShortest, giveUp, HEIGHT, MAPS, MAX_SCORE, newRound, play, plural, points, position, POINTS,
  RATES, show, slopeAt, stars, TASKS, TITLES, WIDTH, won,
  type Point, type Round, type Step,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** Seconds a step takes to walk. */
const WALK = 0.45;
/** Samples per map square for the contour lines. */
const FINE = 16;
const FIRST_RATE = RATES.indexOf(0.1);

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span data-left></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="board">
    <div class="map"><canvas role="img" data-map></canvas></div>
    <div class="side">
      <dl>
        <div><dt>Height</dt><dd data-height></dd></div>
        <div><dt>Slope</dt><dd data-slope></dd></div>
        <div><dt>To the flag</dt><dd data-flag></dd></div>
      </dl>
      <form data-form>
        <label><span>Learning rate <output data-rate></output></span>
          <input type="range" min="0" max="${RATES.length - 1}" step="1" value="${FIRST_RATE}" data-slider /></label>
        <p class="sum" data-sum></p>
        <button class="button">Take the step</button>
        <button type="button" class="button quiet" data-give-up hidden>End this map</button>
      </form>
      <div class="debrief" data-debrief role="group" aria-label="How this map went" tabindex="-1" hidden></div>
    </div>
    <p class="said" data-said></p>
    <div class="record">
      <div><p class="chart-title">Your loss curve: height after each step</p><canvas role="img" data-curve></canvas></div>
      <details><summary>Your steps as a table</summary>
        <div class="scroll" role="region" aria-label="Your steps" tabindex="0"><table>
          <thead><tr><th scope="col">Step</th><th scope="col">Rate</th><th scope="col">Slope</th><th scope="col">Length</th><th scope="col">Height</th></tr></thead>
          <tbody data-rows></tbody>
        </table></div>
      </details>
    </div>
  </div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const map = part<HTMLCanvasElement>('map');
  const curve = part<HTMLCanvasElement>('curve');
  const slider = part<HTMLInputElement>('slider');
  const form = part<HTMLFormElement>('form');
  const debrief = part('debrief');

  const rounds: Round[] = [];
  let index = 0;
  let round = newRound(MAPS[0]!, api.rng);
  rounds.push(round);
  /** The contour map without anything on it, redrawn only when the size, the theme or the map changes. */
  let ground: HTMLCanvasElement | null = null;
  let walking: { step: Step; done: number } | null = null;
  let stopWalk = () => {};

  const rate = () => RATES[Number(slider.value)]!;
  const total = () => rounds.reduce((sum, each) => sum + (each.done ? points(each) : 0), 0);

  /* ---------- The map ---------- */

  const size = () => {
    const width = Math.max(240, Math.round(map.parentElement!.clientWidth));
    return { width, height: Math.round((width * HEIGHT) / WIDTH), unit: width / WIDTH };
  };

  function drawGround(): HTMLCanvasElement {
    const { width, height, unit } = size();
    const { terrain } = round;
    const canvas = document.createElement('canvas');
    const context = fitCanvas(canvas, width, height);
    const cols = WIDTH * FINE + 1;
    const rows = HEIGHT * FINE + 1;
    const field = new Float64Array(cols * rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) field[r * cols + c] = terrain.loss({ x: c / FINE, y: r / FINE });
    }

    // Lines at even heights, so close lines mean steep ground, as on a hiking map. Far above the start
    // they would merge into a solid colour, so there only every fifth one is drawn.
    const from = terrain.loss(terrain.start);
    // The two valleys differ by less than the walls around them, so that map needs finer lines.
    const interval = niceStep(from / (terrain.trap ? 12 : 7));
    const highest = field.reduce((a, b) => Math.max(a, b), 0);
    const [low, middle, high] = [parseRgb(api.color('--land-deep')), parseRgb(api.color('--land')), parseRgb(api.color('--bg'))];
    const top = Math.min(highest, 2.2 * from);
    // One colour for each band between two lines. Worked out once, because the map has a million pixels.
    const tints = Array.from({ length: Math.ceil(top / interval) + 1 }, (_, n) => {
      const share = Math.min(1, (n * interval) / top);
      return share < 0.4 ? mix(low, middle, share / 0.4) : mix(middle, high, (share - 0.4) / 0.6);
    });
    const pixels = context.createImageData(canvas.width, canvas.height);
    for (let i = 0, y = 0; y < canvas.height; y++) {
      for (let x = 0; x < canvas.width; x++, i += 4) {
        const here = terrain.loss({ x: ((x + 0.5) / canvas.width) * WIDTH, y: ((y + 0.5) / canvas.height) * HEIGHT });
        const [r, g, b] = tints[Math.min(tints.length - 1, Math.floor(here / interval))]!;
        pixels.data[i] = r;
        pixels.data[i + 1] = g;
        pixels.data[i + 2] = b;
        pixels.data[i + 3] = 255;
      }
    }
    context.putImageData(pixels, 0, 0);

    const line = parseRgb(api.color('--contour'));
    const place = (v: number) => (v / FINE) * unit;
    /** Where the scale goes: the bottom corner on the side of the flag. */
    const left = terrain.start.x > WIDTH / 2 ? 14 : width - 14 - unit;
    context.lineCap = 'round';
    context.font = `500 14px ${FONT}`;
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    const labels: { x: number; y: number; text: string }[] = [];
    for (let n = 1; n * interval < highest; n++) {
      const main = n % 5 === 0;
      if (!main && n * interval > 2.4 * from) continue;
      if (n * interval > 12 * from) break;
      const lines = contourLines(field, cols, rows, n * interval);
      context.strokeStyle = toCss(line, main ? 0.85 : 0.5);
      context.lineWidth = main ? 1.6 : 0.9;
      strokeLines(context, lines, place, place);
      if (n > 15 || !(main || n === 2)) continue;
      // Heights go where the line has the most room: away from the edges, the flag, the start and other labels.
      const keepOut = [...[terrain.floor, terrain.start].map((p) => ({ x: p.x * unit, y: p.y * unit })), { x: left + unit / 2, y: height - 20 }];
      let spot: { x: number; y: number } | null = null;
      let room = 26;
      const spots = lines.flat();
      for (let i = 0; i < spots.length; i += 2) {
        const x = place(spots[i]!);
        const y = place(spots[i + 1]!);
        const free = Math.min(x - 4, width - x - 4, 1.6 * (y - 4), 1.6 * (height - y - 4), ...[...keepOut, ...labels].map((p) => Math.hypot(p.x - x, p.y - y)));
        if (free > room) { room = free; spot = { x, y }; }
      }
      if (spot) labels.push({ ...spot, text: show(n * interval) });
    }

    // Everything at or below the goal is under water: the lowest place on the map.
    const goal = new Path2D();
        context.fillStyle = api.color('--water-soft');
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        if (field[r * cols + c]! <= terrain.goal) goal.rect(place(c - 0.55), place(r - 0.55), place(1.1), place(1.1));
      }
    }
    context.fill(goal);
    context.strokeStyle = api.color('--water');
    context.lineWidth = 2;
    strokeLines(context, contourLines(field, cols, rows, terrain.goal), place, place);

    for (const { x, y, text } of labels) haloText(context, text, x, y, api.color('--ink'), api.color('--bg'));

    // The scale: one map square, in the bottom corner.
    context.strokeStyle = api.color('--bg');
    context.lineWidth = 6;
    const bar = () => {
      context.beginPath();
      context.moveTo(left, height - 18);
      context.lineTo(left, height - 12);
      context.lineTo(left + unit, height - 12);
      context.lineTo(left + unit, height - 18);
      context.stroke();
    };
    bar();
    context.strokeStyle = api.color('--ink');
    context.lineWidth = 2;
    bar();
    context.textBaseline = 'alphabetic';
    haloText(context, '1 square', Math.min(width - 34, Math.max(34, left + unit / 2)), height - 23, api.color('--ink'), api.color('--bg'));
    return canvas;
  }

  function drawMap(): void {
    ground ??= drawGround();
    const { width, height, unit } = size();
    const context = fitCanvas(map, width, height);
    map.style.aspectRatio = `${WIDTH} / ${HEIGHT}`;
    context.drawImage(ground, 0, 0, width, height);
    const ink = api.color('--ink');
    const paper = api.color('--bg');
    const at = (p: Point): [number, number] => [p.x * unit, p.y * unit];
    const line = (path: readonly Point[], color: string, thick: number, dash: number[] = []) => {
      context.setLineDash(dash);
      context.strokeStyle = color;
      context.lineWidth = thick;
      context.beginPath();
      path.forEach((p, i) => (i ? context.lineTo(...at(p)) : context.moveTo(...at(p))));
      context.stroke();
      context.setLineDash([]);
    };
    const dot = (p: Point, radius: number, fill: string, ring: string, thick = 2) => {
      context.beginPath();
      context.arc(...at(p), radius, 0, 2 * Math.PI);
      context.fillStyle = fill;
      context.fill();
      context.strokeStyle = ring;
      context.lineWidth = thick;
      context.stroke();
    };
    context.lineCap = 'round';
    context.lineJoin = 'round';

    const { terrain, steps } = round;
    if (round.done && !walking && !foundShortest(round)) {
      const route = [terrain.start];
      for (const r of round.best) {
        const p = route.at(-1)!;
        const g = terrain.gradient(p);
        route.push({ x: p.x - r * g.x, y: p.y - r * g.y });
      }
      line(route, paper, 6);
      line(route, api.color('--water'), 3, [7, 7]);
    }

    // The walk so far. A step that is being walked is drawn up to where the walker is.
    const shown = walking ? steps.slice(0, -1) : steps;
    const trail = [terrain.start, ...shown.filter((step) => step.verdict !== 'off-map').map((step) => step.to)];
    let here = trail.at(-1)!;
    if (walking) {
      const { from, aimed } = walking.step;
      const t = walking.done;
      const eased = t * t * (3 - 2 * t);
      here = { x: from.x + (aimed.x - from.x) * eased, y: from.y + (aimed.y - from.y) * eased };
      trail.push(here);
    }
    line(trail, paper, 6);
    line(trail, ink, 2.5);
    trail.slice(1, -1).forEach((p) => dot(p, 3.5, ink, paper, 1.5));
    dot(terrain.start, 5, paper, ink, 2.5);
    const lost = !walking && steps.at(-1)?.verdict === 'off-map' ? steps.at(-1)! : null;
    if (lost) line([lost.from, lost.aimed], ink, 2, [3, 6]);

    // Downhill, as an arrow of fixed length: how far the step goes is the reader's to work out.
    if (!walking && !round.done) {
      const g = terrain.gradient(here);
      const angle = Math.atan2(-g.y, -g.x);
      const [x, y] = at(here);
      const reach = Math.max(34, unit * 0.62);
      const tip: [number, number] = [x + reach * Math.cos(angle), y + reach * Math.sin(angle)];
      for (const [color, thick] of [[paper, 8], [api.color('--blaze'), 3.5]] as const) {
        context.strokeStyle = color;
        context.lineWidth = thick;
        context.beginPath();
        context.moveTo(x, y);
        context.lineTo(...tip);
        for (const turn of [2.55, -2.55]) {
          context.moveTo(...tip);
          context.lineTo(tip[0] + 11 * Math.cos(angle + turn), tip[1] + 11 * Math.sin(angle + turn));
        }
        context.stroke();
      }
    }
    dot(here, 7.5, api.color('--blaze'), paper, 2.5);

    // The flag, on top so that it can still be seen when you reach it.
    const [fx, fy] = at(terrain.floor);
    const flag = (color: string, thick: number) => {
      context.strokeStyle = color;
      context.fillStyle = color;
      context.lineWidth = thick;
      context.beginPath();
      context.moveTo(fx, fy);
      context.lineTo(fx, fy - 26);
      context.lineTo(fx + 15, fy - 20);
      context.lineTo(fx, fy - 14);
      context.stroke();
      context.fill();
    };
    flag(paper, 6);
    flag(ink, 2);
  }

  /* ---------- The height chart ---------- */

  function drawCurve(): void {
    const width = Math.max(240, Math.round(curve.parentElement!.clientWidth));
    const height = 150;
    const context = fitCanvas(curve, width, height);
    const { terrain, steps } = round;
    const heights = [terrain.loss(terrain.start), ...steps.map((step) => terrain.loss(step.to))];
    const top = Math.max(...heights) * 1.12;
    const box = { left: 46, right: width - 16, top: 12, bottom: height - 28 };
    const x = (n: number) => box.left + ((box.right - box.left) * n) / BUDGET;
    const y = (value: number) => box.bottom - ((box.bottom - box.top) * value) / top;
    context.font = `400 14px ${FONT}`;
    context.fillStyle = api.color('--ink-2');
    context.strokeStyle = api.color('--rule');
    context.lineWidth = 1;
    context.textAlign = 'right';
    context.textBaseline = 'middle';
    const tick = niceStep(top / 4);
    for (let value = 0; value <= top; value += tick) {
      context.beginPath();
      context.moveTo(box.left, Math.round(y(value)) + 0.5);
      context.lineTo(box.right, Math.round(y(value)) + 0.5);
      context.stroke();
      context.fillText(show(value), box.left - 8, y(value));
    }
    context.textAlign = 'center';
    context.textBaseline = 'alphabetic';
    for (let n = 0; n <= BUDGET; n += 2) context.fillText(n === 0 ? 'start' : String(n), x(n) + (n === 0 ? 8 : 0), height - 8);

    context.strokeStyle = api.color('--ink');
    context.lineWidth = 2;
    context.lineJoin = 'round';
    context.beginPath();
    heights.forEach((value, n) => (n ? context.lineTo(x(n), y(value)) : context.moveTo(x(n), y(value))));
    context.stroke();
    heights.forEach((value, n) => {
      const last = n === heights.length - 1;
      context.beginPath();
      context.arc(x(n), y(value), last ? 5.5 : 4, 0, 2 * Math.PI);
      context.fillStyle = api.color(last ? '--blaze' : '--ink');
      context.fill();
      context.strokeStyle = api.color('--bg');
      context.stroke();
    });
    curve.setAttribute('aria-label', `Line chart of your height. ${heights.map((value, n) => (n ? `Step ${n}: ${show(value)}` : `Start: ${show(value)}`)).join('. ')}.`);
  }

  /* ---------- Words and numbers ---------- */

  function showNumbers(): void {
    const here = position(round);
    const slope = slopeAt(round.terrain, here);
    const { floor } = round.terrain;
    const g = round.terrain.gradient(here);
    const downhill = compass(here, { x: here.x - g.x, y: here.y - g.y });
    part('height').textContent = show(round.terrain.loss(here));
    reading('slope', show(slope), downhill);
    reading('flag', show(distance(here, floor)), compass(here, floor));
    part('left').textContent = `${plural(BUDGET - round.steps.length, 'step')} left`;
    part('points').textContent = `${total()} of ${MAX_SCORE} points`;
    map.setAttribute('aria-label', `Contour map, ${WIDTH} squares wide and ${HEIGHT} high. You stand at height ${show(round.terrain.loss(here))}. Downhill is ${downhill}. The flag is ${show(distance(here, floor))} squares to the ${compass(here, floor)}.`);
    showRate();
  }

  /** A number with a compass direction next to it. */
  function reading(name: string, value: string, direction: string): void {
    part(name).replaceChildren(`${value} `, Object.assign(document.createElement('span'), { textContent: direction }));
  }

  function showRate(): void {
    // Multiplied from the slope as it is shown, so that the sum on the screen adds up.
    const slope = Number(show(slopeAt(round.terrain, position(round))));
    part('rate').textContent = show(rate());
    slider.setAttribute('aria-valuetext', `${show(rate())}, a step of ${show(rate() * slope)} squares`);
    part('sum').innerHTML = `<span>rate × slope = step</span> <strong>${show(rate())} × ${show(slope)} = ${show(rate() * slope)}</strong>`;
  }

  function addRow(step: Step, number: number): void {
    const row = document.createElement('tr');
    const cells = [String(number), show(step.rate), show(step.slope), show(step.length), step.verdict === 'off-map' ? 'left the map' : show(step.after)];
    row.append(...cells.map((text) => Object.assign(document.createElement('td'), { textContent: text })));
    part('rows').append(row);
  }

  /* ---------- Playing ---------- */

  function redraw(): void {
    drawMap();
    drawCurve();
  }

  function openRound(): void {
    round = rounds[index]!;
    ground = null;
    part('title').textContent = `Map ${index + 1} of ${MAPS.length}: ${TITLES[round.terrain.id].toLowerCase()}`;
    part('task').textContent = TASKS[round.terrain.id];
    part('said').textContent = 'Take your first step. The numbers above tell you how long it will be.';
    part('rows').replaceChildren();
    slider.value = String(FIRST_RATE);
    form.hidden = false;
    part('give-up').hidden = true;
    debrief.hidden = true;
    showNumbers();
    redraw();
  }

  function goTo(next: number, fresh: Round): void {
    index = next;
    rounds[index] = fresh;
    openRound();
    part('title').focus({ preventScroll: true });
    root.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
    api.announce(TASKS[round.terrain.id]);
  }

  function button(text: string, main: boolean, act: () => void): HTMLButtonElement {
    const made = Object.assign(document.createElement('button'), { type: 'button', textContent: text, className: main ? 'button' : 'button quiet' });
    made.addEventListener('click', act);
    return made;
  }

  function closeRound(): void {
    form.hidden = true;
    const last = index === MAPS.length - 1;
    const title = Object.assign(document.createElement('p'), { className: 'title', textContent: `${won(round) ? 'Flag reached' : 'Flag not reached'}: ${points(round)} of ${POINTS} points` });
    const texts = explainRound(round).map((text) => Object.assign(document.createElement('p'), { textContent: text }));
    const actions = Object.assign(document.createElement('div'), { className: 'link-row' });
    const { id } = round.terrain;
    const again = button('Try this kind again', false, () => goTo(index, newRound(id, api.rng)));
    if (last) actions.append(button('Finish', true, finish), again);
    else actions.append(button('Next map', true, () => goTo(index + 1, newRound(MAPS[index + 1]!, api.rng))), again);
    debrief.replaceChildren(title, ...texts, actions);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    debrief.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function finish(): void {
    const score = total();
    const title = Object.assign(document.createElement('p'), { className: 'title', textContent: 'What to take with you' });
    const list = document.createElement('ul');
    list.append(...[
      'Step length is learning rate times slope, so the same rate gives long steps on steep ground and tiny ones where it is flat.',
      'Too large and you overshoot: the loss jumps up or bounces. Too small and you stall: the loss creeps down.',
      'You saw the whole map. A real network only knows the slope where it stands, so people watch the height chart, called the loss curve, and adjust the rate.',
    ].map((text) => Object.assign(document.createElement('li'), { textContent: text })));
    debrief.replaceChildren(title, list);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  function arrive(step: Step): void {
    walking = null;
    stopWalk();
    stopWalk = () => {};
    addRow(step, round.steps.length);
    showNumbers();
    redraw();
    const words = explainStep(round, step);
    part('said').textContent = words;
    api.announce(round.done ? words : `${words} ${plural(BUDGET - round.steps.length, 'step')} left.`);
    part('give-up').hidden = !step.trapped;
    if (round.done) closeRound();
  }

  function stepNow(): void {
    if (walking || round.done) return;
    const step = play(round, rate());
    if (api.reducedMotion) {
      arrive(step);
      return;
    }
    walking = { step, done: 0 };
    stopWalk = api.loop((seconds) => {
      if (!walking) return;
      walking.done = Math.min(1, walking.done + seconds / WALK);
      if (walking.done === 1) arrive(step);
      else drawMap();
    });
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    stepNow();
  });
  part('give-up').addEventListener('click', () => {
    if (walking) return;
    giveUp(round);
    showNumbers();
    drawMap();
    closeRound();
  });
  slider.addEventListener('input', showRate);
  // Browsers disagree on whether Enter in a slider submits its form.
  slider.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    if (!event.repeat) stepNow();
  });

  const stopTheme = api.onThemeChange(() => {
    ground = null;
    redraw();
  });
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    const { width } = size();
    if (width === drawnAt) return;
    drawnAt = width;
    ground = null;
    redraw();
  });

  openRound();
  drawnAt = size().width;
  resize.observe(map.parentElement!);
  // Labels are drawn into the canvas, so they have to be drawn again once the font has arrived.
  let open = true;
  void document.fonts?.load(`500 14px ${FONT}`).then(() => {
    if (!open) return;
    ground = null;
    redraw();
  }, () => {});

  return () => {
    open = false;
    stopWalk();
    stopTheme();
    resize.disconnect();
  };
}
