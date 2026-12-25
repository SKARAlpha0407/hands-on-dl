/** Draws Blame Relay and handles its huts and slopes. The rules, the graphs and the maths are in logic.ts. */
import { contourLines, fitCanvas, haloText, mix, parseRgb, strokeLines, toCss } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  asking, blame, complete, descend, explainIdle, explainRound, explainRuns, explainSlip, formula, holding, hutOf, isBack, isWeight, MAX_SCORE, newRound,
  nextHint, nudge, pick, plural, points, POINTS, question, record, ROUNDS, send, show, spare, stars, TAKEAWAYS, TASKS, TITLES, trailsFrom, trailsTo, underway, wasted, won,
  type Round, type Run, type Tile, type Trail,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
const SIGN = `700 15px ${FONT}`;
/** Seconds a runner needs for one trail. */
const RUN = 0.85;
/** Samples across the map for the contour lines. */
const FINE = 72;
/** Hills beside the summit, as x, y (both 0 to 1), height and width. */
const HILLS = [[0.5, -0.05, 1, 0.42], [0.08, 0.34, 0.34, 0.2], [0.95, 0.5, 0.38, 0.22], [0.3, 0.72, 0.2, 0.16], [0.72, 0.98, 0.16, 0.2]] as const;

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span data-legs></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="board">
    <div>
      <p class="key"><span><b>6</b> value from the forward pass</span><span><i class="load" data-state="holding">10</i> blame to pass on</span></p>
      <div class="map" data-map role="group" aria-label="The graph. Use the arrow keys to move between the huts."><canvas data-canvas aria-hidden="true"></canvas></div>
    </div>
    <div class="side" data-side>
      <p class="said" data-said></p>
      <div class="ask" data-ask role="group" hidden>
        <p><strong data-calc></strong> <span data-question></span></p>
        <div class="tiles" data-tiles></div>
      </div>
      <div class="record" data-record hidden><p>The backward pass so far</p><ol data-lines></ol></div>
    </div>
    <div class="debrief" data-debrief role="group" aria-label="How this round went" tabindex="-1" hidden></div>
  </div>`;

interface Spot { x: number; y: number }
/** x and y are the centre. */
interface Box extends Spot { w: number; h: number }
interface Runner { run: Run; done: number }

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const map = part('map');
  const canvas = part<HTMLCanvasElement>('canvas');
  const debrief = part('debrief');
  const tiles = part('tiles');

  const rounds: Round[] = [];
  let index = 0;
  let round: Round;
  /** The hut whose slopes are being asked for, and the hut that the arrow keys stand on. */
  let open: string | null = null;
  let current = 'L';
  const buttons = new Map<string, HTMLButtonElement>();
  /** The land without the graph, and the places of the signs: worked out again only when the size, the round or the theme changes. */
  let ground: HTMLCanvasElement | null = null;
  let signs = new Map<Trail, Box>();
  let runners: Runner[] = [];
  let stopRun = () => {};
  /** Huts that nothing more can reach, as of the last arrival: news must not be faster than the runners. */
  let settled = new Set<string>();

  const make = <K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...children: (Node | string)[]) => {
    const made = Object.assign(document.createElement(tag), props);
    made.append(...children);
    return made;
  };
  const total = () => rounds.reduce((all, each) => all + (each.done ? points(each) : 0), 0);
  const still = (): ScrollBehavior => (api.reducedMotion ? 'auto' : 'smooth');

  /* ---------- Where things are ---------- */

  const size = () => {
    const width = Math.max(240, map.clientWidth);
    const pitch = width < 440 ? 82 : 90;
    const lowest = Math.max(...round.huts.map((each) => each.row));
    return { width, pitch, height: Math.round(lowest * pitch + 76) };
  };

  function layOut(): void {
    const { width, pitch, height } = size();
    map.style.height = `${height}px`;
    for (const { id, x, row } of round.huts) {
      const button = buttons.get(id)!;
      const half = button.offsetWidth / 2 + 5;
      button.style.left = `${Math.min(width - half, Math.max(half, x * width))}px`;
      button.style.top = `${36 + row * pitch}px`;
    }
  }

  /** The winding line of a trail between the edges of its two huts, as 41 points. */
  function course(trail: Trail): Spot[] {
    const box = (id: string) => {
      const { offsetLeft, offsetTop, offsetWidth, offsetHeight } = buttons.get(id)!;
      return { x: offsetLeft, y: offsetTop, w: offsetWidth / 2 + 3, h: offsetHeight / 2 + 3 };
    };
    const [a, b] = [box(trail.from), box(trail.to)];
    const bend = 0.13 * (b.x >= a.x ? 1 : -1);
    const middle = { x: (a.x + b.x) / 2 + bend * (b.y - a.y), y: (a.y + b.y) / 2 - bend * (b.x - a.x) };
    const at = (t: number): Spot => ({
      x: (1 - t) ** 2 * a.x + 2 * t * (1 - t) * middle.x + t * t * b.x,
      y: (1 - t) ** 2 * a.y + 2 * t * (1 - t) * middle.y + t * t * b.y,
    });
    const within = (p: Spot, r: typeof a) => Math.abs(p.x - r.x) < r.w && Math.abs(p.y - r.y) < r.h;
    let [start, end] = [0, 1];
    while (start < 0.5 && within(at(start), a)) start += 0.01;
    while (end > 0.5 && within(at(end), b)) end -= 0.01;
    return Array.from({ length: 41 }, (_, i) => at(start + ((end - start) * i) / 40));
  }

  /** Puts the sign of every trail where it hides the least: beside its trail or on it, clear of huts and other signs. */
  function placeSigns(context: CanvasRenderingContext2D): Map<Trail, Box> {
    const { width, height } = size();
    const paths = new Map(round.trails.map((trail) => [trail, course(trail)]));
    const taken: Box[] = [...buttons.values()].map((each) => ({ x: each.offsetLeft, y: each.offsetTop, w: each.offsetWidth + 4, h: each.offsetHeight + 4 }));
    const shared = (a: Box, b: Box) => Math.max(0, (a.w + b.w) / 2 - Math.abs(a.x - b.x)) * Math.max(0, (a.h + b.h) / 2 - Math.abs(a.y - b.y));
    const inside = (box: Box, p: Spot) => Math.abs(box.x - p.x) < box.w / 2 + 2 && Math.abs(box.y - p.y) < box.h / 2 + 2;
    const placed = new Map<Trail, Box>();
    context.font = SIGN;
    for (const [trail, path] of paths) {
      const w = Math.ceil(context.measureText(`× ${show(trail.slope)}`).width) + 12;
      let best: Box | null = null;
      let least = Infinity;
      for (let i = 6; i <= 34; i += 4) {
        for (const [dx, dy] of [[0, 0], [w / 2 + 7, 0], [-w / 2 - 7, 0], [0, 18], [0, -18]] as const) {
          const box = { x: path[i]!.x + dx, y: path[i]!.y + dy, w, h: 22 };
          const outside = Math.max(0, w / 2 + 3 - box.x) + Math.max(0, box.x + w / 2 + 3 - width) + Math.max(0, box.y + 14 - height);
          let cost = 40 * outside + Math.abs(i - 18) * 0.4 + (dy === 0 ? 0 : 2);
          for (const other of taken) cost += 2 * shared(box, other);
          for (const [each, line] of paths) cost += line.filter((p) => inside(box, p)).length * (each === trail ? 0.8 : 3);
          if (cost < least) { least = cost; best = box; }
        }
      }
      placed.set(trail, best!);
      taken.push({ ...best!, w: w + 4, h: 26 });
    }
    return placed;
  }

  /* ---------- The map ---------- */

  function drawGround(): HTMLCanvasElement {
    const { width, height } = size();
    const picture = document.createElement('canvas');
    const context = fitCanvas(picture, width, height);
    const tall = height / width;
    const land = (x: number, y: number) => HILLS.reduce((all, [hx, hy, up, wide]) => all + up * Math.exp(-((x - hx) ** 2 + ((y - hy) * tall) ** 2) / (2 * wide * wide)), 0.12 * (1 - y));
    const cols = FINE + 1;
    const rows = Math.round(FINE * tall) + 1;
    const field = new Float64Array(cols * rows);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) field[r * cols + c] = land(c / (cols - 1), r / (rows - 1));
    const step = 0.09;
    const [low, middle, high] = [parseRgb(api.color('--land-deep')), parseRgb(api.color('--land')), parseRgb(api.color('--bg'))];
    const tints = Array.from({ length: 16 }, (_, n) => (n < 4 ? mix(low, middle, 0.35 + n / 6) : mix(middle, high, Math.min(1, (n - 4) / 7))));
    const pixels = context.createImageData(picture.width, picture.height);
    for (let i = 0, y = 0; y < picture.height; y++) {
      for (let x = 0; x < picture.width; x++, i += 4) {
        const tint = tints[Math.min(15, Math.floor(land((x + 0.5) / picture.width, (y + 0.5) / picture.height) / step))]!;
        for (let k = 0; k < 3; k++) pixels.data[i + k] = tint[k]!;
        pixels.data[i + 3] = 255;
      }
    }
    context.putImageData(pixels, 0, 0);
    const line = parseRgb(api.color('--contour'));
    for (let n = 1; n * step < 1.4; n++) {
      context.strokeStyle = toCss(line, n % 5 === 0 ? 0.6 : 0.3);
      context.lineWidth = n % 5 === 0 ? 1.4 : 0.9;
      strokeLines(context, contourLines(field, cols, rows, n * step), (x) => (x / (cols - 1)) * width, (y) => (y / (rows - 1)) * height);
    }
    return picture;
  }

  function drawMap(): void {
    const { width, height } = size();
    const context = fitCanvas(canvas, width, height);
    if (!ground) {
      ground = drawGround();
      signs = placeSigns(context);
    }
    context.drawImage(ground, 0, 0, width, height);
    const [ink, soft, paper, blaze] = [api.color('--ink'), api.color('--ink-2'), api.color('--bg'), api.color('--blaze')];
    context.lineCap = 'round';
    context.lineJoin = 'round';
    const line = (path: readonly Spot[], color: string, thick: number, dash: number[] = []) => {
      context.setLineDash(dash);
      context.strokeStyle = color;
      context.lineWidth = thick;
      context.beginPath();
      path.forEach((p, i) => (i ? context.lineTo(p.x, p.y) : context.moveTo(p.x, p.y)));
      context.stroke();
      context.setLineDash([]);
    };
    const asked = open === null ? null : asking(round, open);
    for (const trail of round.trails) {
      const path = course(trail);
      const active = trail === asked;
      const color = active || (trail.runs > 0 && trail.slope !== 0) ? blaze : soft;
      const thick = active ? 4 : trail.runs > 0 && trail.slope !== 0 ? 3.5 : 2;
      // Nobody will ever run here, because the hut above holds a blame of 0.
      const dead = settled.has(trail.from) && blame(round, trail.from) === 0;
      line(path, paper, thick + 4);
      line(path, color, thick, dead ? [1, 7] : trail.runs > 0 ? [] : [6, 6]);
      const tip = path[40]!;
      const before = path[33]!;
      const angle = Math.atan2(tip.y - before.y, tip.x - before.x);
      const wing = (turn: number): Spot => ({ x: tip.x + 9 * Math.cos(angle + turn), y: tip.y + 9 * Math.sin(angle + turn) });
      line([wing(2.55), tip, wing(-2.55)], paper, thick + 4);
      line([wing(2.55), tip, wing(-2.55)], color, Math.max(2.5, thick - 0.5));
      if (trail.signed && trail.slope === 0) {
        // The closed gate: a bar across the trail.
        const p = path[31]!;
        const across = angle + Math.PI / 2;
        const bar = [-1, 1].map((side) => ({ x: p.x + side * 13 * Math.cos(across), y: p.y + side * 13 * Math.sin(across) }));
        line(bar, paper, 9);
        line(bar, ink, 4.5);
      }
    }
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    // On a plate of its own, because a trail that runs through the text could pass for a minus.
    context.font = SIGN;
    for (const [trail, { x, y, w, h }] of signs) {
      const active = trail === asked;
      context.beginPath();
      context.roundRect(x - w / 2, y - h / 2, w, h, 4);
      context.fillStyle = paper;
      context.fill();
      context.strokeStyle = active ? blaze : soft;
      context.lineWidth = active ? 3 : 1;
      context.stroke();
      context.fillStyle = active ? blaze : trail.signed ? ink : soft;
      context.fillText(trail.signed ? `× ${show(trail.slope)}` : '× ?', x, y + 0.5);
    }
    for (const { run, done } of runners) drawRunner(context, run, done, paper, blaze, ink);
  }

  /** A runner with the blame as a flag. The number changes when the runner passes the sign. */
  function drawRunner(context: CanvasRenderingContext2D, run: Run, done: number, paper: string, blaze: string, ink: string): void {
    const path = course(run.trail);
    const eased = done * done * (3 - 2 * done);
    const p = path[Math.round(eased * 40)]!;
    const way = path[40]!.x >= path[0]!.x ? 1 : -1;
    const swing = Math.sin(done * 26);
    const limbs: [number, number][][] = [
      [[0, -14], [-1.5 * way, -6]], [[-1.5 * way, -6], [5 * swing, 2]], [[-1.5 * way, -6], [-5 * swing, 2]], [[0, -12], [5 * way, -9 + 2 * swing]], [[0, -12], [-5 * way, -8 - 2 * swing]],
    ];
    for (const [color, thick] of [[paper, 6], [blaze, 2.6]] as const) {
      context.strokeStyle = color;
      context.fillStyle = color;
      context.lineWidth = thick;
      context.beginPath();
      for (const limb of limbs) limb.forEach(([x, y], i) => (i ? context.lineTo(p.x + x, p.y + y) : context.moveTo(p.x + x, p.y + y)));
      context.stroke();
      context.beginPath();
      context.arc(p.x + way, p.y - 18, thick === 6 ? 5.6 : 3.8, 0, 2 * Math.PI);
      context.fill();
    }
    context.font = `700 17px ${FONT}`;
    const { width } = size();
    // The number runs on the side without the sign, low enough to stay clear of the hut that the runner leaves.
    const steep = Math.abs(path[40]!.y - path[0]!.y) > 0.6 * Math.abs(path[40]!.x - path[0]!.x);
    const side = steep ? (signs.get(run.trail)!.x > p.x ? -1 : 1) : -way;
    haloText(context, show(done < 0.48 ? run.carried : run.arrived), Math.min(width - 22, Math.max(22, p.x + 24 * side)), p.y + (steep ? 1 : -16), ink, paper);
  }

  /* ---------- Huts, legs and slopes ---------- */

  /** Blame that has reached the hut on the screen. Runners on their way do not count yet. */
  const arrived = (id: string) => blame(round, id) - runners.reduce((all, { run }) => all + (run.trail.to === id ? run.arrived : 0), 0);

  function showHuts(): void {
    if (runners.length === 0) settled = new Set(round.huts.filter(({ id }) => complete(round, id)).map(({ id }) => id));
    for (const { id, rule } of round.huts) {
      const button = buttons.get(id)!;
      const load = button.querySelector<HTMLElement>('.load')!;
      const incoming = trailsTo(round, id);
      const here = arrived(id);
      const all = settled.has(id);
      const reached = id === 'L' || incoming.some((trail) => trail.runs > 0 && !runners.some(({ run }) => run.trail === trail));
      const holds = holding(round, id) && here !== 0;
      const ranBefore = trailsFrom(round, id).some((trail) => trail.runs > 0);
      // The last round leaves it to the player to see that a runner is missing.
      const waits = !all && round.id !== 'order' && incoming.length > 1 && reached;
      const state = isWeight(round, id) ? (all ? 'home' : 'wanted') : holds ? 'holding' : reached || all ? 'passed' : 'none';
      load.dataset.state = state;
      load.textContent = state === 'none' ? '' : state === 'wanted' && !reached ? '?' : `${show(here)}${waits ? ' + ?' : ''}`;
      button.toggleAttribute('data-holding', holds);
      button.toggleAttribute('data-open', open === id);
      button.tabIndex = id === current ? 0 : -1;
      const back = incoming.map((trail) => `${trail.from} (${isBack(round, trail) ? 'done' : trail.runs > 0 ? 'more to come' : 'not yet'})`);
      const held = holds ? (ranBefore ? 'part of it not passed on' : 'not passed on') : isWeight(round, id) ? '' : 'passed on';
      button.querySelector('.before')!.textContent = load.textContent ? ', blame ' : ', no blame yet';
      button.querySelector('.more')!.textContent = `${load.textContent && held ? `, ${held}` : ''}.${back.length ? ` Runners come from ${back.join(' and ')}.` : ''}`;
    }
    const left = spare(round);
    part('legs').textContent = `${plural(round.legs, 'leg')} left, ${left < 0 ? 'not enough' : `${show(left)} to spare`}`;
    part('points').textContent = `${total()} of ${MAX_SCORE} points`;
  }

  function showAsk(): void {
    const trail = open === null ? null : asking(round, open);
    part('ask').hidden = !trail || round.done;
    if (!trail || round.done) {
      tiles.replaceChildren();
      return;
    }
    const { calc, ask } = question(round, trail);
    part('calc').textContent = calc;
    part('question').textContent = ask;
    part('ask').setAttribute('aria-label', `${calc} ${ask}`);
    tiles.replaceChildren(...trail.tiles.map((tile, i) => {
      const button = make('button', { type: 'button', textContent: show(tile.value) });
      button.setAttribute('aria-label', `Slope ${show(tile.value)}, key ${i + 1}${tile.tried ? ', tried' : ''}`);
      if (tile.tried) button.setAttribute('aria-disabled', 'true');
      button.addEventListener('click', () => choose(trail, tile));
      return button;
    }));
  }

  const say = (text: string, aloud = true) => {
    part('said').textContent = text;
    if (aloud) api.announce(text);
  };

  const render = () => {
    showHuts();
    drawMap();
  };

  /* ---------- Playing ---------- */

  /** Brings all runners home at once: when time is up, or when the player is faster than they are. */
  function land(): void {
    if (runners.length === 0) return;
    const runs = runners.map((each) => each.run);
    runners = [];
    stopRun();
    stopRun = () => {};
    say(explainRuns(round, runs));
    part('record').hidden = false;
    part('lines').append(...runs.map((run) => make('li', { textContent: record(run) })));
    render();
    if (round.done) closeRound();
  }

  function start(runs: Run[]): void {
    runners = runs.map((run) => ({ run, done: 0 }));
    if (api.reducedMotion) {
      land();
      return;
    }
    part('said').textContent = runs.map((run) => `${underway(run)}.`).join(' ').replaceAll('?.', '?');
    stopRun = api.loop((seconds) => {
      for (const runner of runners) runner.done = Math.min(1, runner.done + seconds / RUN);
      if (runners.every((runner) => runner.done === 1)) land();
      else drawMap();
    });
    render();
  }

  function visit(id: string): void {
    land();
    if (round.done) return;
    current = id;
    const runs = send(round, id);
    open = !round.done && asking(round, id) ? id : null;
    if (runs.length > 0) start(runs);
    else if (open === null) say(explainIdle(round, id));
    else part('said').textContent = `${id} holds ${show(blame(round, id))}.`;
    showAsk();
    render();
    if (open !== null) tiles.querySelector<HTMLElement>('button')?.focus({ preventScroll: true });
  }

  function choose(trail: Trail, tile: Tile): void {
    if (tile.tried) return;
    land();
    if (round.done || trail.signed) return;
    const run = pick(round, trail, tile);
    if (run) {
      if (round.done || !asking(round, trail.from)) open = null;
      showAsk();
      start([run]);
    } else {
      say(explainSlip(round, trail, tile));
      showAsk();
      render();
      if (round.done) {
        closeRound();
        return;
      }
    }
    if (round.done) return;
    // The keyboard stays with the slopes while this hut has another trail, then returns to the hut.
    const next = open === null ? buttons.get(current)! : tiles.querySelector<HTMLElement>('button:not([aria-disabled])')!;
    next.focus({ preventScroll: true });
  }

  function openRound(): void {
    round = rounds[index]!;
    open = null;
    current = 'L';
    ground = null;
    runners = [];
    part('title').textContent = `Round ${index + 1} of ${ROUNDS.length}: ${TITLES[round.id].toLowerCase()}`;
    part('task').textContent = TASKS[round.id];
    for (const button of buttons.values()) button.remove();
    buttons.clear();
    for (const { id, rule } of round.huts) {
      const button = make('button', { type: 'button', className: 'hut' },
        make('span', { className: 'calc', textContent: isWeight(round, id) ? `weight ${id}` : `${id} = ${formula(rule)}` }),
        make('span', { className: 'visually-hidden', textContent: ', value ' }),
        make('span', { className: 'numbers' }, make('b', { textContent: show(round.values[id]!) }), make('span', { className: 'visually-hidden before' }), make('i', { className: 'load' })),
        make('span', { className: 'visually-hidden more' }));
      button.toggleAttribute('data-weight', isWeight(round, id));
      button.addEventListener('click', () => visit(id));
      buttons.set(id, button);
      map.append(button);
    }
    part('lines').replaceChildren();
    part('record').hidden = true;
    debrief.hidden = true;
    part('side').hidden = false;
    showAsk();
    showHuts();
    layOut();
    drawMap();
    say(nextHint(round), false);
  }

  function goTo(next: number): void {
    index = next;
    rounds[index] = newRound(ROUNDS[index]!, api.rng);
    openRound();
    part('title').focus({ preventScroll: true });
    root.scrollIntoView?.({ block: 'start', behavior: still() });
    api.announce(TASKS[round.id]);
  }

  function button(text: string, main: boolean, act: () => void): HTMLButtonElement {
    const made = make('button', { type: 'button', textContent: text, className: main ? 'button' : 'button quiet' });
    made.addEventListener('click', act);
    return made;
  }

  /** Blame against the measured slope: the check that lesson 02 introduced. */
  function proof(): Node[] {
    const rows = Object.keys(round.weights).map((id) =>
      make('tr', {}, make('th', { scope: 'row', textContent: id }), make('td', { textContent: show(blame(round, id)) }), make('td', { textContent: show(nudge(round, id)) })));
    const head = make('tr', {}, ...['Weight', 'Blame', 'Measured'].map((text) => make('th', { scope: 'col', textContent: text })));
    const { rate, before, after } = descend(round);
    return [
      make('table', {}, make('caption', { textContent: 'The proof: nudge each weight by 0.01 up and down, and measure the slope of the loss.' }), make('thead', {}, head), make('tbody', {}, ...rows)),
      make('p', { textContent: `With this blame, one step of gradient descent at a rate of ${show(rate)} takes the loss from ${show(before)} to ${show(after)}.` }),
    ];
  }

  function closeRound(): void {
    open = null;
    showAsk();
    part('side').hidden = true;
    const last = index === ROUNDS.length - 1;
    const home = won(round);
    const actions = make('div', { className: 'link-row' });
    const again = (main: boolean) => button(home ? 'Run it with new numbers' : 'Try again with new numbers', main, () => goTo(index));
    const onward = (main: boolean) => (last ? button('Finish', main, finish) : button('Next round', main, () => goTo(index + 1)));
    // A lost round is worth another try before the next one, which builds on it.
    actions.append(...(home ? [onward(true), again(false)] : [again(true), onward(false)]));
    debrief.replaceChildren(
      make('p', { className: 'title', textContent: `${home ? (wasted(round) === 0 ? 'Perfect relay' : 'All blame delivered') : 'Not enough legs'}: ${points(round)} of ${POINTS} points` }),
      ...explainRound(round).map((text) => make('p', { textContent: text })), ...(home ? proof() : []), actions,
    );
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    debrief.scrollIntoView?.({ block: 'nearest', behavior: still() });
  }

  function finish(): void {
    const score = total();
    const list = make('ul', {}, ...TAKEAWAYS.map((text) => make('li', { textContent: text })));
    debrief.replaceChildren(make('p', { className: 'title', textContent: 'What to take with you' }), list);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  /* ---------- Keyboard ---------- */

  const WAYS: Record<string, Spot> = { ArrowUp: { x: 0, y: -1 }, ArrowDown: { x: 0, y: 1 }, ArrowLeft: { x: -1, y: 0 }, ArrowRight: { x: 1, y: 0 } };
  root.addEventListener('keydown', (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const target = event.target as HTMLElement;
    const digit = /^[1-4]$/.test(event.key) ? tiles.querySelectorAll<HTMLElement>('button')[Number(event.key) - 1] : null;
    if (digit) {
      event.preventDefault();
      if (!event.repeat) digit.click();
      return;
    }
    const way = WAYS[event.key];
    if (!way) return;
    if (tiles.contains(target)) {
      const all = [...tiles.querySelectorAll<HTMLElement>('button')];
      const step = way.x + way.y;
      event.preventDefault();
      all[(all.indexOf(target) + step + all.length) % all.length]!.focus();
      return;
    }
    if (!map.contains(target)) return;
    event.preventDefault();
    const here = buttons.get(current)!;
    let nearest: string | null = null;
    let best = Infinity;
    for (const [id, each] of buttons) {
      const [dx, dy] = [each.offsetLeft - here.offsetLeft, each.offsetTop - here.offsetTop];
      const ahead = dx * way.x + dy * way.y;
      const aside = Math.abs(dx * way.y) + Math.abs(dy * way.x);
      // Up and down go to the next row, even if its hut stands to the side. A hut only a little higher counts as the same row.
      const [far, least] = way.y === 0 ? [ahead + 4 * aside, 8] : [ahead + 0.4 * aside, 40];
      if (id === current || ahead < least || far >= best) continue;
      best = far;
      nearest = id;
    }
    if (nearest === null) return;
    buttons.get(nearest)!.focus();
  });
  map.addEventListener('focusin', (event) => {
    for (const [id, each] of buttons) {
      if (each === event.target) current = id;
      each.tabIndex = each === event.target ? 0 : -1;
    }
  });

  const redraw = () => {
    ground = null;
    layOut();
    drawMap();
  };
  const stopTheme = api.onThemeChange(redraw);
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    if (map.clientWidth === drawnAt) return;
    drawnAt = map.clientWidth;
    redraw();
  });

  rounds.push(newRound(ROUNDS[0]!, api.rng));
  openRound();
  drawnAt = map.clientWidth;
  resize.observe(map);
  // The huts change their size once the fonts have arrived, and the signs are drawn into the canvas.
  let alive = true;
  void document.fonts?.load(`700 15px ${FONT}`).then(() => {
    if (alive) redraw();
  }, () => {});

  return () => {
    alive = false;
    stopRun();
    stopTheme();
    resize.disconnect();
  };
}
