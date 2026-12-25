/** Draws Loop Builder and handles its cards. The rules, the network and the words are in logic.ts. */
import { contourLines, fitCanvas, haloText, mix, parseRgb, strokeLines, toCss } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  BESIDE, BUILD_POINTS, CALL_LOOPS, CALL_POINTS, CALLS, canMove, CARDS, contents, explainCall, explainMove, explainRun, explainStage, fault, GOAL, HALVES_POINTS,
  LAPS, makeCall, MAX_SCORE, networkWith, newBuild, newCalls, newGame, newHalves, NORTH_SOUTH, plural, program, putBack, REPAIR_POINTS, runLoop, runsLeft, shift,
  show, SLOW_LAPS, solution, stars, TASKS, TITLES, WEST_EAST,
  type Call, type CardId, type Item, type Moment, type Run, type Stage, type Stone,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** Seconds that the walker spends at each card, on laps 1, 2 and 3. */
const BEAT = [0.38, 0.24, 0.17];
/** Seconds for all the laps after that. */
const FAST = 2.2;
/** Samples of the network for its map, west to east and north to south. */
const COLS = 81;
const ROWS = 57;
/** The two sides of the loop trail, in pixels from the left edge of the list. */
const [BACK, DOWN] = [9, 32];
/** The pack has room on the screen for this many gradients. */
const SHOWN = 4;

const arrow = (d: string) => `<svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="${d}" /></svg>`;
const UP = arrow('M4.5 12.5 10 7l5.5 5.5');
const DOWNWARDS = arrow('M4.5 7.5 10 13l5.5-5.5');
const GRIP = '<svg width="12" height="20" viewBox="0 0 12 20" aria-hidden="true" focusable="false"><path d="M3 4h.01M9 4h.01M3 10h.01M9 10h.01M3 16h.01M9 16h.01" /></svg>';

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span data-left></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="board">
    <div class="left">
    <div class="trail">
      <svg class="loop" aria-hidden="true" focusable="false"><path class="bank" /><path class="path" data-path /><path class="heads" data-heads /></svg>
      <svg class="loop above" aria-hidden="true" focusable="false">
        <g data-walker><path d="M-15-6h7v13h-7a3 3 0 0 1-3-3v-7a3 3 0 0 1 3-3Z" /><circle r="8.5" /></g>
      </svg>
      <ol data-cards aria-label="Your loop, from top to bottom"></ol>
    </div>
    <div class="pack">
      <p><strong>The pack</strong> <span data-when></span></p>
      <ul data-stones></ul>
    </div>
    <div class="controls">
      <div class="calls" data-calls role="group" aria-label="What will the step of lap 3 find in the pack?"></div>
      <div class="link-row" data-run-row>
        <button type="button" class="button" data-run>Run the loop</button>
        <button type="button" class="button quiet" data-back hidden>Put it back</button>
      </div>
    </div>
    <p class="said" data-said></p>
    <div class="debrief" data-debrief role="group" aria-label="How this loop went" tabindex="-1" hidden></div>
    </div>
    <div class="right">
    <div class="watch">
      <figure><canvas role="img" data-map></canvas><figcaption><strong data-map-title></strong> <span>Red rings: how far it is off at each post.</span></figcaption></figure>
      <figure><canvas role="img" data-curve></canvas><figcaption><strong>Loss after each lap.</strong> <span>Dashed green line: the goal, ${GOAL}.</span> <span data-before hidden>Dots: the run before.</span></figcaption></figure>
    </div>
    <div class="record" data-record hidden>
      <table>
        <caption>What each step found in the pack</caption>
        <thead><tr><th scope="col">Lap</th><th scope="col">In the pack</th><th scope="col">Loss after it</th></tr></thead>
        <tbody data-rows></tbody>
      </table>
    </div>
    </div>
  </div>`;

/** A place in the show of a run: a card of a slow lap, the way back to the top, or the card that stopped it. */
type Beat = { lap: number; index: number; seconds: number; moment?: Moment; kind: 'card' | 'back' | 'stop' };

function beatsOf(run: Run): Beat[] {
  const beats: Beat[] = [];
  const cards = run.program;
  run.moments.forEach((moment, n) => {
    const seconds = BEAT[moment.lap - 1]!;
    const index = n % cards.length;
    beats.push({ lap: moment.lap, index, seconds, moment, kind: 'card' });
    if (index === cards.length - 1) beats.push({ lap: moment.lap, index, seconds, kind: 'back' });
  });
  if (run.halted) beats.push({ lap: run.halted.lap, index: cards.indexOf(run.halted.card), seconds: 0.5, kind: 'stop' });
  return beats;
}

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends Element = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const cards = part('cards');
  const map = part<HTMLCanvasElement>('map');
  const curve = part<HTMLCanvasElement>('curve');
  const runButton = part<HTMLButtonElement>('run');
  const debrief = part('debrief');
  const walker = part<SVGGElement>('walker');

  const stages = newGame(api.rng);
  let index = 0;
  let stage: Stage = stages[0]!;
  /** What the pictures show: a run up to a lap, and the run before it for comparison. */
  let view: { run: Run | null; lap: number; before: Run | null } = { run: null, lap: 0, before: null };
  let playing: { finish: () => void } | null = null;
  let stopPlaying = () => {};
  const rows = new Map<Item, HTMLElement>();

  const total = () => stages.reduce((sum, each) => sum + each.points, 0);

  /* ---------- The cards ---------- */

  function makeRow(item: Item): HTMLElement {
    const row = document.createElement('li');
    if (item === BESIDE) {
      row.className = 'beside';
      row.textContent = 'Beside the trail, not run';
      return row;
    }
    const { name, does } = CARDS[item];
    row.className = 'row';
    row.innerHTML = `<span class="mark" aria-hidden="true"></span>
      <div class="card"><button type="button" class="face"><span class="grip">${GRIP}</span><strong>${name}</strong></button><span class="does" aria-hidden="true">${does}</span>
      <button type="button" class="nudge" aria-label="Move ${name} up">${UP}</button><button type="button" class="nudge" aria-label="Move ${name} down">${DOWNWARDS}</button></div>`;
    const [face, up, down] = row.querySelectorAll('button');
    up!.addEventListener('click', () => nudge(item, -1));
    down!.addEventListener('click', () => nudge(item, 1));
    face!.addEventListener('keydown', (event) => {
      if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
      event.preventDefault();
      nudge(item, event.key === 'ArrowUp' ? -1 : 1);
    });
    makeDraggable(row, item);
    return row;
  }

  /** Says why a card cannot move now, or returns true when it can. */
  function mayMove(item: CardId): boolean {
    if (playing || stage.done) return false;
    if (canMove(stage, item)) return true;
    say(stage.called ? 'Only one card may leave its place in this round. Press Put it back to try another one.' : 'First say what the step will find in the pack. Then you can repair the loop.');
    return false;
  }

  /** Moves a card one place, in the program and on the screen. The neighbour is what moves in the page, so a dragged or focused card keeps its hold. */
  function moveOne(item: CardId, by: -1 | 1): boolean {
    const row = rows.get(item)!;
    const neighbour = (by < 0 ? row.previousElementSibling : row.nextElementSibling) as HTMLElement | null;
    if (!neighbour || !shift(stage, item, by)) return false;
    const [was, is] = [neighbour.offsetTop, row.offsetTop];
    if (by < 0) row.after(neighbour);
    else row.before(neighbour);
    if (!api.reducedMotion) {
      const slide = (element: HTMLElement, from: number) => element.animate([{ transform: `translateY(${from - element.offsetTop}px)` }, { transform: 'none' }], { duration: 150, easing: 'ease-out' });
      slide(neighbour, was);
      if (!row.classList.contains('dragged')) slide(row, is);
    }
    showOrder();
    return true;
  }

  function nudge(item: CardId, by: -1 | 1): void {
    if (!mayMove(item)) return;
    if (moveOne(item, by)) moved(item);
  }

  function moved(item: CardId): void {
    const words = explainMove(stage, item);
    say(words);
    api.announce(words);
  }

  function makeDraggable(row: HTMLElement, item: CardId): void {
    let drag: { id: number; from: number; order: string } | null = null;
    row.addEventListener('pointerdown', (event) => {
      const target = event.target as Element;
      if (event.button !== 0 || target.closest('.nudge') || !target.closest('.card')) return;
      // A finger on the rest of the card scrolls the page.
      if (event.pointerType !== 'mouse' && !target.closest('.grip')) return;
      if (!mayMove(item)) return;
      drag = { id: event.pointerId, from: event.clientY, order: stage.order.join() };
      row.setPointerCapture(event.pointerId);
      row.classList.add('dragged');
    });
    row.addEventListener('pointermove', (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      for (let i = 0; i < stage.order.length; i++) {
        const far = event.clientY - drag.from;
        const neighbour = (far < 0 ? row.previousElementSibling : row.nextElementSibling) as HTMLElement | null;
        if (!neighbour) break;
        const top = row.offsetTop;
        const stride = far < 0 ? top - neighbour.offsetTop : neighbour.offsetTop + neighbour.offsetHeight - top - row.offsetHeight;
        // Past half the way plus a little, so that two rows of different height cannot swap to and fro.
        if (Math.abs(far) < stride / 2 + 4 || !moveOne(item, far < 0 ? -1 : 1)) break;
        drag.from += row.offsetTop - top;
      }
      row.style.transform = `translateY(${event.clientY - drag.from}px)`;
    });
    const drop = () => {
      if (!drag) return;
      const changed = drag.order !== stage.order.join();
      drag = null;
      row.classList.remove('dragged');
      row.style.transform = '';
      if (changed) moved(item);
    };
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) row.addEventListener(type, drop);
  }

  /** Numbers, locks and the trail, after any change of the order. */
  function showOrder(): void {
    const running = program(stage.order);
    for (const item of stage.order) {
      if (item === BESIDE) continue;
      const row = rows.get(item)!;
      const place = running.indexOf(item);
      const at = stage.order.indexOf(item);
      const [face, up, down] = row.querySelectorAll('button');
      row.querySelector('.mark')!.textContent = place < 0 ? '' : String(place + 1);
      row.toggleAttribute('data-off', place < 0);
      row.toggleAttribute('data-locked', !canMove(stage, item));
      face!.setAttribute('aria-label', `${CARDS[item].name}, ${place < 0 ? 'beside the trail' : `card ${place + 1} of ${running.length}`}. ${CARDS[item].does}. ${canMove(stage, item) ? 'Up and down arrow keys move it.' : 'Locked.'}`);
      up!.disabled = !canMove(stage, item) || at === 0;
      down!.disabled = !canMove(stage, item) || at === stage.order.length - 1;
    }
    part('back').hidden = stage.id !== 'call' || stage.moved === undefined || stage.done;
    drawTrail();
  }

  function layCards(): void {
    rows.clear();
    for (const item of stage.order) rows.set(item, makeRow(item));
    cards.replaceChildren(...rows.values());
    showOrder();
  }

  /* ---------- The trail and the walker ---------- */

  /** The height of each card's mark on the trail, measured from the top of the list. */
  const stops = () => program(stage.order).map((card) => {
    const row = rows.get(card)!;
    return row.offsetTop + row.offsetHeight / 2;
  });

  function drawTrail(): void {
    const ys = stops();
    root.querySelectorAll('.loop').forEach((svg) => svg.toggleAttribute('hidden', !ys.length));
    if (!ys.length) return;
    const [top, bottom] = [ys[0]! - 24, ys.at(-1)! + 24];
    const bend = (DOWN - BACK) / 2;
    // Down past the cards, round the bottom, back up on the left and round the top.
    const d = `M${DOWN} ${top}V${bottom}A${bend} ${bend} 0 0 1 ${BACK} ${bottom}V${top}A${bend} ${bend} 0 0 1 ${DOWN} ${top}`;
    root.querySelectorAll('.bank, .path').forEach((path) => path.setAttribute('d', d));
    const middle = (top + bottom) / 2;
    part<SVGPathElement>('heads').setAttribute('d', [middle - 50, middle + 50].filter((y) => y > top && y < bottom).map((y) => `M${BACK - 5} ${y + 3}l5-6 5 6`).join(''));
    if (!playing) stand(0);
  }

  const put = (x: number, y: number) => walker.setAttribute('transform', `translate(${x.toFixed(1)} ${y.toFixed(1)})`);
  const stand = (at: number) => {
    const y = stops()[at];
    if (y !== undefined) put(DOWN, y);
  };

  /** A place on the whole loop, from 0 at the top of the cards to 1 at the same place a lap later. */
  function along(share: number): void {
    const path = part<SVGPathElement>('path');
    const { x, y } = path.getPointAtLength((share % 1) * path.getTotalLength());
    put(x, y);
  }

  /* ---------- The pack ---------- */

  function showPack(stones: readonly Stone[], when: string, added = false): void {
    const chips = stones.slice(-SHOWN).map((stone) => {
      const chip = document.createElement('li');
      chip.textContent = stone.half ? `${stone.half}, lap ${stone.lap}` : `lap ${stone.lap}`;
      if (stone.half) chip.className = stone.half;
      return chip;
    });
    if (added) chips.at(-1)?.classList.add('new');
    if (stones.length > SHOWN) chips.unshift(Object.assign(document.createElement('li'), { className: 'more', textContent: `${stones.length - SHOWN} older` }));
    if (!stones.length) chips.push(Object.assign(document.createElement('li'), { className: 'none', textContent: 'Empty' }));
    part('stones').replaceChildren(...chips);
    part('when').textContent = when;
  }

  /* ---------- The network's map ---------- */

  function drawMap(): void {
    const width = Math.max(130, Math.round(map.parentElement!.clientWidth));
    const height = Math.round((width * NORTH_SOUTH) / WEST_EAST);
    const context = fitCanvas(map, width, height);
    const weights = view.run ? view.run.weights[Math.min(view.lap, view.run.weights.length - 1)]! : stage.survey.start;
    const net = networkWith(weights);
    const points = new Float64Array(COLS * ROWS * 2);
    for (let r = 0, i = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        points[i++] = -WEST_EAST + (2 * WEST_EAST * c) / (COLS - 1);
        points[i++] = -NORTH_SOUTH + (2 * NORTH_SOUTH * r) / (ROWS - 1);
      }
    }
    const field = net.forward(points, COLS * ROWS).slice();

    // One colour for each band between two contour lines, light on the hill and dark in the hollow.
    const interval = 0.25;
    const [low, middle, high] = [parseRgb(api.color('--land-deep')), parseRgb(api.color('--land')), parseRgb(api.color('--bg'))];
    const tint = (value: number) => {
      const band = Math.max(0, Math.min(1, (Math.floor(value / interval) * interval + 1.25) / 2.25));
      return band < 0.5 ? mix(low, middle, band * 2) : mix(middle, high, band * 2 - 1);
    };
    const small = document.createElement('canvas');
    small.width = COLS;
    small.height = ROWS;
    const paint = small.getContext('2d')!;
    const pixels = paint.createImageData(COLS, ROWS);
    field.forEach((value, i) => pixels.data.set([...tint(value).map(Math.round), 255], i * 4));
    paint.putImageData(pixels, 0, 0);
    // Half a sample hangs over each edge, so that sample and pixel line up.
    const [dx, dy] = [width / (COLS - 1), height / (ROWS - 1)];
    context.drawImage(small, -dx / 2, -dy / 2, width + dx, height + dy);

    const line = parseRgb(api.color('--contour'));
    for (let n = -6; n <= 6; n++) {
      context.strokeStyle = toCss(line, n % 4 === 0 ? 0.9 : 0.5);
      context.lineWidth = n % 4 === 0 ? 1.6 : 0.9;
      strokeLines(context, contourLines(field, COLS, ROWS, n * interval + 1e-9), (c) => c * dx, (r) => r * dy);
    }
    const [ink, paper] = [api.color('--ink'), api.color('--bg')];
    if (stage.id === 'halves') {
      context.setLineDash([5, 5]);
      context.strokeStyle = ink;
      context.lineWidth = 1.5;
      context.beginPath();
      context.moveTo(width / 2, 0);
      context.lineTo(width / 2, height);
      context.stroke();
      context.setLineDash([]);
    }

    // Each post shows its true height by its colour, so on a good map it blends in, and its miss by a ring.
    const { posts } = stage.survey;
    const guesses = net.forward(new Float64Array(posts.flatMap((p) => [p.x, p.y])), posts.length);
    const dot = width < 240 ? 3 : 4.5;
    const place = (p: { x: number; y: number }): [number, number] => [((p.x + WEST_EAST) / (2 * WEST_EAST)) * width, ((p.y + NORTH_SOUTH) / (2 * NORTH_SOUTH)) * height];
    let far = 0;
    posts.forEach((post, i) => {
      const [x, y] = place(post);
      const miss = Math.abs(guesses[i]! - post.height);
      if (miss > 0.3) far++;
      context.beginPath();
      context.arc(x, y, dot, 0, 2 * Math.PI);
      context.fillStyle = toCss(tint(post.height));
      context.fill();
      context.strokeStyle = ink;
      context.lineWidth = 1.5;
      context.stroke();
      const ring = dot + 1.5 + Math.min(1.3, miss) * width * (width < 240 ? 0.034 : 0.045);
      if (miss < 0.12) return;
      context.beginPath();
      context.arc(x, y, ring, 0, 2 * Math.PI);
      context.strokeStyle = api.color('--blaze');
      context.lineWidth = 2;
      context.stroke();
    });
    // On top of the posts, or a ring could cross out the words.
    if (stage.id === 'halves') {
      context.font = `600 14px ${FONT}`;
      context.textBaseline = 'top';
      context.textAlign = 'left';
      haloText(context, 'west', 6, 5, ink, paper);
      context.textAlign = 'right';
      haloText(context, 'east', width - 6, 5, ink, paper);
    }
    const laps = view.run ? Math.min(view.lap, view.run.weights.length - 1) : 0;
    const title = `The network's map ${laps ? `after ${plural(laps, 'lap')}` : 'before training'}.`;
    part('map-title').textContent = title;
    map.setAttribute('aria-label', `${title} At ${far} of the ${posts.length} posts it is off by more than 0.3.`);
  }

  /* ---------- The loss curve ---------- */

  function drawCurve(): void {
    const width = Math.max(130, Math.round(curve.parentElement!.clientWidth));
    const height = Math.round(width * (width < 240 ? 0.7 : 0.5));
    const context = fitCanvas(curve, width, height);
    const { run, lap, before } = view;
    const first = (run ?? before)?.losses[0] ?? 1;
    const top = Math.max(0.5, first * 1.3);
    const box = { left: 32, right: width - 8, top: 8, bottom: height - 24 };
    const x = (n: number) => box.left + ((box.right - box.left) * n) / LAPS;
    const y = (value: number) => box.bottom - ((box.bottom - box.top) * value) / top;
    context.font = `400 14px ${FONT}`;
    context.textBaseline = 'middle';
    context.textAlign = 'right';
    context.lineWidth = 1;
    const tick = top > 1 ? 0.5 : 0.25;
    for (let value = 0; value <= top; value += tick) {
      context.strokeStyle = api.color('--rule');
      context.beginPath();
      context.moveTo(box.left, Math.round(y(value)) + 0.5);
      context.lineTo(box.right, Math.round(y(value)) + 0.5);
      context.stroke();
      context.fillStyle = api.color('--ink-2');
      if (value % (2 * tick) === 0) context.fillText(String(value), box.left - 5, y(value));
    }
    context.textAlign = 'center';
    context.textBaseline = 'alphabetic';
    for (const n of width < 240 ? [0, 20, 40] : [0, 10, 20, 30, 40]) context.fillText(n === 0 && width >= 240 ? 'lap 0' : String(n), Math.min(width - 9, x(n)), height - 5);

    context.setLineDash([6, 4]);
    context.strokeStyle = api.color('--good');
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(box.left, y(GOAL));
    context.lineTo(box.right, y(GOAL));
    context.stroke();
    context.setLineDash([]);

    context.save();
    context.beginPath();
    context.rect(box.left - 6, 2, width, box.bottom + 4);
    context.clip();
    const trace = (losses: readonly number[], color: string, thick: number, dash: number[]) => {
      context.setLineDash(dash);
      context.strokeStyle = color;
      context.lineWidth = thick;
      context.lineJoin = 'round';
      context.beginPath();
      // Far above the chart, the exact height no longer matters.
      losses.forEach((value, n) => (n ? context.lineTo(x(n), y(Math.min(9 * top, value))) : context.moveTo(x(n), y(Math.min(9 * top, value)))));
      context.stroke();
      context.setLineDash([]);
    };
    if (before) trace(before.losses, api.color('--ink-2'), 1.5, [2, 4]);
    if (run) {
      const shown = run.losses.slice(0, lap + 1);
      trace(shown, api.color('--ink'), 2.5, []);
      context.beginPath();
      context.arc(x(shown.length - 1), y(Math.min(top, shown.at(-1)!)), 4.5, 0, 2 * Math.PI);
      context.fillStyle = api.color('--blaze');
      context.fill();
      context.strokeStyle = api.color('--bg');
      context.lineWidth = 1.5;
      context.stroke();
    }
    context.restore();
    part('before').hidden = !before;
    curve.setAttribute('aria-label', run
      ? `Line chart of the loss, with a goal line at ${GOAL}. ${[0, 1, 2, 3, 10, 20, 30, 40].filter((n) => n < run.losses.length).map((n) => `Lap ${n}: ${show(run.losses[n]!)}`).join('. ')}.`
      : `An empty chart for the loss after each lap, with a goal line at ${GOAL}.`);
  }

  function redraw(): void {
    drawTrail();
    drawMap();
    drawCurve();
  }

  /* ---------- Showing a run ---------- */

  function mark(name: 'data-active' | 'data-stopped', card: CardId | null): void {
    for (const [item, row] of rows) row.toggleAttribute(name, item === card);
  }

  function showRun(run: Run, before: Run | null, whenDone: () => void): void {
    stopPlaying();
    mark('data-stopped', null);
    view = { run, lap: 0, before };
    part('record').hidden = true;
    const settle = () => {
      stopPlaying();
      playing = null;
      runButton.textContent = 'Run the loop';
      root.removeAttribute('data-running');
      mark('data-active', null);
      mark('data-stopped', run.halted?.card ?? null);
      view.lap = LAPS;
      const found = run.used.at(-1);
      if (run.halted) showPack(run.moments.at(-1)?.pack ?? [], `when the loop stopped on lap ${run.halted.lap}`);
      else showPack(found?.stones ?? [], found ? `at the step of lap ${found.lap}` : 'after the last lap');
      showRecord(run);
      drawMap();
      drawCurve();
      whenDone();
      showOrder();
      if (run.halted) stand(run.program.indexOf(run.halted.card));
    };
    playing = { finish: settle };
    if (api.reducedMotion) {
      settle();
      return;
    }

    runButton.textContent = 'Skip to the end';
    root.setAttribute('data-running', '');
    showPack([], 'at the start');
    drawMap();
    drawCurve();
    const beats = beatsOf(run);
    const ys = stops();
    const path = part<SVGPathElement>('path');
    /** Where the way back begins and ends, as lengths along the whole loop. */
    const [leave, arrive] = [ys.at(-1)! - ys[0]! + 24, path.getTotalLength()];
    let beat = -1;
    let clock = 0;
    let fast = 0;
    stopPlaying = api.loop((seconds) => {
      clock += seconds;
      while (beat < 0 || (beat < beats.length && clock >= beats[beat]!.seconds)) {
        if (beat >= 0) clock -= beats[beat]!.seconds;
        beat++;
        const now = beats[beat];
        if (!now) break;
        const card = run.program[now.index]!;
        mark('data-active', now.kind === 'card' ? card : null);
        if (now.kind === 'stop') mark('data-stopped', card);
        if (now.moment) showPack(now.moment.pack, `on lap ${now.lap}`, card.startsWith('backward'));
        if (now.kind === 'back') {
          view.lap = now.lap;
          drawMap();
          drawCurve();
        }
      }
      const now = beats[beat];
      if (now) {
        const share = Math.min(1, clock / now.seconds);
        if (now.kind === 'back') {
          const { x, y } = path.getPointAtLength(leave + (arrive - leave) * share);
          put(x, y);
        } else {
          const from = now.index ? ys[now.index - 1]! : ys[0]! - 24;
          const eased = Math.min(1, share / 0.6);
          put(DOWN, from + (ys[now.index]! - from) * eased * (2 - eased));
        }
        return;
      }
      if (run.halted) return settle();
      mark('data-active', null);
      fast += seconds;
      const lap = Math.min(LAPS, SLOW_LAPS + Math.floor((fast / FAST) * (LAPS - SLOW_LAPS)));
      along(fast * 1.7);
      if (lap !== view.lap) {
        view.lap = lap;
        showPack(run.used.find((use) => use.lap === lap)?.stones ?? [], `at the step of lap ${lap}`);
        drawMap();
        drawCurve();
      }
      if (fast >= FAST) settle();
    });
  }

  function showRecord(run: Run): void {
    const laps = [1, 2, 3, LAPS].filter((lap) => lap < run.losses.length);
    part('rows').replaceChildren(...laps.map((lap) => {
      const row = document.createElement('tr');
      const use = run.used.find((each) => each.lap === lap);
      const found = use ? contents(use.stones) : 'no step';
      row.append(...[String(lap), found.charAt(0).toUpperCase() + found.slice(1), show(run.losses[lap]!)].map((text) => Object.assign(document.createElement('td'), { textContent: text })));
      return row;
    }));
    part('record').hidden = !laps.length;
  }

  /* ---------- Playing ---------- */

  function say(text: string): void {
    part('said').textContent = text;
  }

  function showStatus(): void {
    const calling = stage.id === 'call' && !stage.called;
    part('left').textContent = stage.done || calling ? '' : `${plural(runsLeft(stage), stage.id === 'call' ? 'try' : 'run').replace('trys', 'tries')} left`;
    part('points').textContent = `${total()} of ${MAX_SCORE} points`;
  }

  const roundOf = (each: Stage) => (each.id === 'build' ? 1 : each.id === 'call' ? 2 : 3);

  function openStage(): void {
    stopPlaying();
    playing = null;
    stage = stages[index]!;
    view = { run: null, lap: 0, before: null };
    const loop = stage.id === 'call' ? `, loop ${index} of ${CALL_LOOPS}` : '';
    part('title').textContent = `Round ${roundOf(stage)} of 3${loop}: ${TITLES[stage.id].toLowerCase()}`;
    part('task').textContent = TASKS[stage.id];
    say({
      build: `Each card says what it does. Move them, then run the loop. A run that works at once is worth ${BUILD_POINTS[0]} points, later ones less.`,
      call: `A right call is worth ${CALL_POINTS} points. After that you repair the loop, if it needs it.`,
      halves: `You have two cards that clear. Use one, both or none: the cards below the line are not run. Working at once is worth ${HALVES_POINTS[0]} points.`,
    }[stage.id]);
    const calling = stage.id === 'call';
    part('calls').hidden = !calling;
    part('run-row').hidden = calling;
    if (calling) {
      part('calls').replaceChildren(...(Object.entries(CALLS) as [Call, string][]).map(([call, text]) => {
        const button = Object.assign(document.createElement('button'), { type: 'button', className: 'button quiet', textContent: text });
        button.addEventListener('click', () => callIt(call));
        return button;
      }));
    }
    debrief.hidden = true;
    part('record').hidden = true;
    showPack([], 'before the first lap');
    layCards();
    showStatus();
    redraw();
  }

  function goTo(next: number): void {
    index = next;
    openStage();
    part('title').focus({ preventScroll: true });
    root.scrollIntoView?.({ block: 'start', behavior: api.reducedMotion ? 'auto' : 'smooth' });
    api.announce(TASKS[stage.id]);
  }

  function callIt(call: Call): void {
    if (playing || stage.called) return;
    const run = makeCall(stage, call);
    part('calls').hidden = true;
    part('run-row').hidden = false;
    // The buttons are gone, so the keyboard gets the one that took their place.
    runButton.focus({ preventScroll: true });
    say(`Your call: ${CALLS[call].toLowerCase()}. Watch lap 3.`);
    showRun(run, null, () => {
      const words = `${explainCall(stage)} ${explainRun(run)}`;
      api.announce(words);
      if (stage.done) {
        say(words);
        closeStage(true);
      } else {
        say(`${words} Now repair it.`);
        part('task').textContent = `Repair this loop by moving one card. You have ${plural(stage.budget, 'try').replace('trys', 'tries')}: the first is worth ${REPAIR_POINTS[0]} points, the second ${REPAIR_POINTS[1]}.`;
      }
      showStatus();
    });
  }

  function pressRun(): void {
    if (playing) {
      playing.finish();
      return;
    }
    if (stage.done) return;
    if (!program(stage.order).length) return say('There is no card on the trail yet.');
    const same = (cards: readonly CardId[]) => cards.join() === program(stage.order).join();
    if (stage.runs.some((run) => same(run.program)) || (stage.id === 'call' && same(program(stage.first)))) {
      const words = 'You have seen this order run. Move a card first.';
      say(words);
      api.announce(words);
      return;
    }
    const before = view.run;
    const run = runLoop(stage);
    say('Running 40 laps. The first three are slow, so that you can watch the pack.');
    showRun(run, before, () => {
      const words = explainRun(run);
      say(fault(run) === null || stage.done ? words : `${words} You have ${plural(runsLeft(stage), stage.id === 'call' ? 'try' : 'run')} left.`);
      api.announce(words);
      showStatus();
      if (stage.done) closeStage(false);
    });
  }

  function button(text: string, main: boolean, act: () => void): HTMLButtonElement {
    const made = Object.assign(document.createElement('button'), { type: 'button', textContent: text, className: main ? 'button' : 'button quiet' });
    made.addEventListener('click', act);
    return made;
  }

  /** Draws new land and new loops for the round that has ended. */
  function repeatRound(): void {
    const from = stages.findIndex((each) => each.id === stage.id);
    const fresh = stage.id === 'build' ? [newBuild(api.rng)] : stage.id === 'call' ? newCalls(api.rng) : [newHalves(api.rng)];
    stages.splice(from, fresh.length, ...fresh);
    goTo(from);
  }

  function closeStage(called: boolean): void {
    part('run-row').hidden = true;
    const most = { build: BUILD_POINTS[0]!, call: CALL_POINTS + REPAIR_POINTS[0]!, halves: HALVES_POINTS[0]! }[stage.id];
    const works = called || stage.won;
    const title = Object.assign(document.createElement('p'), { className: 'title', textContent: `${called ? 'Nothing to repair' : works ? 'The loop works' : 'Out of runs'}: ${stage.points} of ${most} points` });
    const texts = [explainStage(stage)];
    if (!works) {
      stage.order = solution(stage);
      layCards();
      texts.unshift('The cards now show an order that works.');
    }
    const actions = Object.assign(document.createElement('div'), { className: 'link-row' });
    const last = index === stages.length - 1;
    const endsRound = last || stages[index + 1]!.id !== stage.id;
    actions.append(button(last ? 'Finish' : endsRound ? 'Next round' : 'Next loop', true, last ? finish : () => goTo(index + 1)));
    if (endsRound) actions.append(button('Play this round again', false, repeatRound));
    debrief.replaceChildren(title, ...texts.map((text) => Object.assign(document.createElement('p'), { textContent: text })), actions);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    debrief.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function finish(): void {
    const score = total();
    const list = document.createElement('ul');
    list.append(...[
      'A training loop is an ordered program. Each part uses what an earlier part left behind.',
      'Gradients stay until you clear them. Forget it, and old ones pile up. Do it between backward and step, and the step has nothing to use.',
      'Use the pile on purpose, and small batches add up to a large one.',
      'This is how PyTorch works: the cards are zero_grad, backward and step. In TensorFlow, each new GradientTape starts with an empty pack, so you add gradients up yourself when you want a pile.',
    ].map((text) => Object.assign(document.createElement('li'), { textContent: text })));
    debrief.replaceChildren(Object.assign(document.createElement('p'), { className: 'title', textContent: 'What to take with you' }), list);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  runButton.addEventListener('click', pressRun);
  part('back').addEventListener('click', () => {
    if (playing) return;
    putBack(stage);
    layCards();
    runButton.focus({ preventScroll: true });
    const words = 'The card is back in its old place. You can move any card now.';
    say(words);
    api.announce(words);
  });

  const stopTheme = api.onThemeChange(redraw);
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    if (root.clientWidth === drawnAt) return;
    drawnAt = root.clientWidth;
    redraw();
  });

  openStage();
  drawnAt = root.clientWidth;
  resize.observe(root);
  // Text decides how high the cards are and is drawn into the pictures, so do both again once the font is there.
  let open = true;
  void document.fonts?.load(`600 14px ${FONT}`).then(() => {
    if (open) redraw();
  }, () => {});

  return () => {
    open = false;
    stopPlaying();
    stopTheme();
    resize.disconnect();
  };
}
