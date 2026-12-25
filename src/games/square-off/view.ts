/** Draws the Square Off game and handles its controls. The rules and the maths are in logic.ts. */
import { contourLines, fitCanvas, haloText, mix, niceStep, parseRgb, strokeLines, toCss } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  areaOf, biasOf, dragsLeft, drop, explainMove, explainRound, formula, fromWeights, GRIPS, heightOf, HIGH, KM, largest, leastSquares, MAX_SCORE,
  moveGrip, newRound, PER_KM, plural, points, POINTS, predict, residual, ROUNDS, show, squareOn, squareSum, stars, TASKS, TITLES, total, totalArea,
  weightOf, whole, WIDE, won,
  type Grip, type Line, type Move, type Round,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** Seconds the large square takes to find its new size, and the late entry takes to land. */
const SETTLE = 0.5;
/** Room around the board for the grips and the numbers on the axes, in pixels. */
const PAD = { left: 40, right: 24, top: 14, bottom: 30 };
/** Pixels between the pointer and the line at which a mouse can take hold of it. */
const REACH = 18;
const NAMES: Record<Grip, string> = { left: 'Left end of the line', middle: 'Middle of the line', right: 'Right end of the line' };
const HINTS: Record<Grip, string> = { left: 'turn', middle: 'lift', right: 'turn' };

const grips = GRIPS.map((grip) => `<div class="grip" role="slider" tabindex="0" data-grip="${grip}" aria-label="${NAMES[grip]}" aria-orientation="vertical" aria-valuemin="0" aria-valuemax="${HIGH}">
  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m8 9.5 4-4 4 4M8 14.5l4 4 4-4" /></svg></div>`).join('');

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span data-left-over></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="board">
    <div class="field" data-field><canvas role="img" data-map></canvas>${grips}</div>
    <p class="said" data-said></p>
    <div class="side">
      <div class="scale" data-scale>
        <p class="heading" data-pile-title></p>
        <div><canvas role="img" data-pile></canvas></div>
        <p class="legend">Red is the largest one, green all the others, and the blue frame is the target. The dashed outline is the total for your first line.</p>
        <dl>
          <div><dt>Total area</dt><dd data-total></dd></div>
          <div><dt>Target</dt><dd data-target></dd></div>
          <div><dt>Largest square</dt><dd data-largest></dd></div>
        </dl>
      </div>
      <p class="formula">Your line, as a model: <strong data-formula></strong></p>
      <button type="button" class="button" data-measure hidden>Measure the squares</button>
      <div class="debrief" data-debrief role="group" aria-label="How this round went" tabindex="-1" hidden></div>
    </div>
    <div>
      <div class="loss-map" data-loss-map hidden>
        <p class="heading">Every line you tried, on the loss map</p>
        <canvas role="img" data-loss></canvas>
        <p>One place on this map is one line: its weight to the right, its bias upwards. The height of the ground is the total area<span data-loss-note></span>. Your moves are the path, and the ring is the best line.</p>
      </div>
      <details><summary>The walks as a table</summary>
        <div class="scroll" role="region" aria-label="The walks" tabindex="0"><table>
          <thead><tr><th scope="col">Walk</th><th scope="col">Km</th><th scope="col">Minutes</th><th scope="col">Line says</th><th scope="col">Residual</th><th scope="col">Square</th></tr></thead>
          <tbody data-rows></tbody>
        </table></div>
      </details>
    </div>
  </div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const map = part<HTMLCanvasElement>('map');
  const pile = part<HTMLCanvasElement>('pile');
  const lossMap = part<HTMLCanvasElement>('loss');
  const field = part('field');
  const debrief = part('debrief');
  const measure = part<HTMLButtonElement>('measure');
  const gripOf = (grip: Grip) => root.querySelector<HTMLElement>(`[data-grip="${grip}"]`)!;

  const rounds: Round[] = [];
  let index = 0;
  let round = newRound(ROUNDS[0]!, api.rng);
  rounds.push(round);
  /** The line on the screen. While it is held, it differs from round.line, which was measured last. */
  let shown: Line = round.line;
  let held: { grip: Grip; pointer: number | null; offset: number } | null = null;
  /** The size of the large square on its way to a new total, and how far a late entry has come down. */
  let settling: { from: number; to: number; share: number; late: boolean } | null = null;
  let stopSettling = () => {};

  const score = () => rounds.reduce((sum, each) => sum + (each.done ? points(each) : 0), 0);
  const moved = () => heightOf(shown, 'left') !== heightOf(round.line, 'left') || heightOf(shown, 'right') !== heightOf(round.line, 'right');

  /* ---------- The board ---------- */

  const size = () => {
    const width = Math.max(260, Math.round(field.clientWidth));
    const unit = (width - PAD.left - PAD.right) / WIDE;
    return { width, unit, height: Math.round(unit * HIGH + PAD.top + PAD.bottom) };
  };
  const place = () => {
    const { unit, height } = size();
    return { x: (units: number) => PAD.left + units * unit, y: (minutes: number) => height - PAD.bottom - minutes * unit, unit };
  };

  function placeGrips(): void {
    const { x, y } = place();
    for (const grip of GRIPS) {
      const element = gripOf(grip);
      const at = grip === 'left' ? 0 : grip === 'right' ? WIDE : WIDE / 2;
      element.style.left = `${x(at)}px`;
      element.style.top = `${y(heightOf(shown, grip))}px`;
      element.setAttribute('aria-valuenow', String(Math.round(heightOf(shown, grip))));
      element.setAttribute('aria-valuetext', `${show(heightOf(shown, grip))} minutes at ${grip === 'left' ? 0 : grip === 'right' ? KM : KM / 2} km`);
    }
  }

  function drawBoard(): void {
    const { width, height, unit } = size();
    const { x, y } = place();
    const context = fitCanvas(map, width, height);
    const paper = api.color('--bg');
    const ink = api.color('--ink');
    const blaze = api.color('--blaze');
    const { walks, odd } = round;

    context.font = `400 14px ${FONT}`;
    context.lineWidth = 1;
    context.strokeStyle = api.color('--rule');
    context.fillStyle = api.color('--ink-2');
    // Lines every 10 minutes both ways, so that one box of the grid is 10 × 10 = 100.
    context.beginPath();
    for (let units = 0; units <= WIDE; units += 10) {
      context.moveTo(Math.round(x(units)) + 0.5, y(HIGH));
      context.lineTo(Math.round(x(units)) + 0.5, y(0));
    }
    for (let minutes = 0; minutes <= HIGH; minutes += 10) {
      context.moveTo(x(0), Math.round(y(minutes)) + 0.5);
      context.lineTo(x(WIDE), Math.round(y(minutes)) + 0.5);
    }
    context.stroke();
    context.textAlign = 'center';
    for (let km = 0; km <= KM; km++) context.fillText(km === KM ? `${km} km` : String(km), km === KM ? x(km * PER_KM) - 6 : x(km * PER_KM), height - 9);
    context.textBaseline = 'middle';
    // The left grip moves over this axis, so the numbers stand at the very edge.
    context.textAlign = 'left';
    for (let minutes = 20; minutes <= HIGH; minutes += 20) context.fillText(String(minutes), 4, y(minutes));
    haloText(context, 'minutes', 4, y(HIGH) + 1, api.color('--ink-2'), paper);

    // The squares, large ones first, so that small ones stay visible on top of them.
    const landing = settling?.late ? settling.share : 1;
    const top = largest(shown, walks);
    const order = walks.map((walk, i) => ({ walk, i })).sort((a, b) => areaOf(shown, b.walk) - areaOf(shown, a.walk));
    const land = parseRgb(api.color('--land-deep'));
    const line = parseRgb(api.color('--contour'));
    for (const { walk, i } of order) {
      const square = squareOn(shown, walk);
      const grown = i === odd && settling?.late ? landing : 1;
      const side = square.side * grown * unit;
      if (side < 0.5) continue;
      const above = residual(shown, walk) > 0;
      // While it grows, the square stays attached to the walk.
      const left = grown < 1 ? (above ? x(walk.km * PER_KM) - side : x(walk.km * PER_KM)) : x(square.x);
      const upper = above ? y(walk.minutes) : y(walk.minutes) - side;
      context.fillStyle = i === top ? toCss(parseRgb(blaze), 0.2) : toCss(land, 0.55);
      context.strokeStyle = i === top ? blaze : toCss(line, 0.9);
      context.lineWidth = i === top ? 2 : 1.25;
      context.fillRect(left, upper, side, side);
      context.strokeRect(left, upper, side, side);
    }

    if (round.done) {
      const best = leastSquares(walks);
      stroke(context, [[x(0), y(predict(best, 0))], [x(WIDE), y(predict(best, KM))]], paper, 6);
      stroke(context, [[x(0), y(predict(best, 0))], [x(WIDE), y(predict(best, KM))]], api.color('--water'), 3, [8, 6]);
    }
    const ends: [number, number][] = [[x(0), y(shown.left)], [x(WIDE), y(shown.right)]];
    stroke(context, ends, paper, 7);
    stroke(context, ends, blaze, 3.5);

    for (const [i, walk] of walks.entries()) {
      const fall = i === odd ? (1 - landing) * 40 : 0;
      context.beginPath();
      context.arc(x(walk.km * PER_KM), y(walk.minutes) - fall, i === odd ? 6.5 : 5, 0, 2 * Math.PI);
      context.fillStyle = ink;
      context.fill();
      context.strokeStyle = paper;
      context.lineWidth = 2;
      context.stroke();
    }

    // The largest square carries its sum, where there is room for it.
    const big = squareOn(shown, walks[top]!);
    if (landing === 1 && big.side * unit > 26) {
      context.font = `600 15px ${FONT}`;
      context.textAlign = 'center';
      const text = squareSum(residual(shown, walks[top]!));
      const half = context.measureText(text).width / 2 + 5;
      let middle = Math.min(width - half, Math.max(half, x(big.x + big.side / 2)));
      // Towards the walk, because the grips are on the line.
      const up = residual(shown, walks[top]!) > 0 ? 0.68 : 0.32;
      const level = y(big.y + big.side * up);
      for (const grip of round.done ? [] : GRIPS) {
        const at = x(grip === 'left' ? 0 : grip === 'right' ? WIDE : WIDE / 2);
        const near = half + 16 - Math.abs(middle - at);
        if (near <= 0 || Math.abs(level - y(heightOf(shown, grip))) > 26) continue;
        middle += grip === 'right' || (grip === 'middle' && middle < at) ? -near : near;
      }
      haloText(context, text, middle, level, ink, paper);
    }
    if (index === 0 && round.moves.length === 0 && !held && !moved()) {
      context.font = `600 15px ${FONT}`;
      context.textAlign = 'center';
      for (const grip of GRIPS) {
        const at = grip === 'left' ? x(0) + 6 : grip === 'right' ? x(WIDE) - 6 : x(WIDE / 2);
        const middle = y(heightOf(shown, grip));
        haloText(context, HINTS[grip], at, middle > height / 2 ? middle - 28 : middle + 30, blaze, paper);
      }
    }

    const texts = walks.map((walk, i) => `Walk ${i + 1}: ${show(walk.km)} km, ${walk.minutes} minutes, ${show(Math.abs(residual(shown, walk)))} ${residual(shown, walk) > 0 ? 'above' : 'below'} the line.`);
    map.setAttribute('aria-label', `Walks as dots, kilometres to the right and minutes upwards, with your line and a square on every miss. ${texts.join(' ')}`);
  }

  function stroke(context: CanvasRenderingContext2D, path: readonly [number, number][], color: string, width: number, dash: number[] = []): void {
    context.save();
    context.setLineDash(dash);
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.strokeStyle = color;
    context.lineWidth = width;
    context.beginPath();
    path.forEach(([px, py], i) => (i ? context.lineTo(px, py) : context.moveTo(px, py)));
    context.stroke();
    context.restore();
  }

  /* ---------- All squares together ---------- */

  function drawPile(): void {
    const width = Math.max(110, Math.round(pile.parentElement!.clientWidth));
    const across = Math.min(width, 208);
    const context = fitCanvas(pile, across, across);
    const edge = 3;
    const room = across - 2 * edge;
    const area = settling ? settling.from + (settling.to - settling.from) * settling.share * (2 - settling.share) : total(round);
    // The frame takes up 45% of the picture, unless the pile would not fit into it at that scale.
    const began = totalArea(round.start, round.walks);
    const scale = Math.min((0.45 * room) / Math.sqrt(round.target), room / Math.sqrt(Math.max(area, settling?.to ?? 0, began)));
    const base = across - edge;
    const box = (side: number): [number, number, number, number] => [edge, base - side, side, side];
    const fits = area <= round.target;
    const waiting = held !== null || moved();
    context.globalAlpha = waiting ? 0.4 : 1;
    const outer = Math.sqrt(area) * scale;
    context.save();
    context.setLineDash([5, 5]);
    context.strokeStyle = api.color('--contour');
    context.lineWidth = 1.25;
    context.strokeRect(...box(Math.sqrt(began) * scale));
    context.restore();
    context.fillStyle = toCss(parseRgb(api.color('--land-deep')), 0.75);
    context.fillRect(...box(outer));
    // The largest miss, drawn into the corner at the same scale: what is left around it is all the others.
    const top = Math.abs(residual(round.line, round.walks[largest(round.line, round.walks)]!)) * scale;
    if (!settling) {
      context.fillStyle = toCss(parseRgb(api.color('--blaze')), 0.25);
      context.fillRect(...box(top));
      context.strokeStyle = api.color('--blaze');
      context.lineWidth = 1.5;
      context.strokeRect(...box(top));
    }
    context.strokeStyle = api.color('--contour');
    context.lineWidth = 2.5;
    context.strokeRect(...box(outer));
    context.globalAlpha = 1;
    const frame = Math.sqrt(round.target) * scale;
    context.strokeStyle = api.color('--bg');
    context.lineWidth = 6;
    context.strokeRect(...box(frame));
    context.strokeStyle = api.color('--water');
    context.lineWidth = 3;
    context.strokeRect(...box(frame));
    const share = Math.round((100 * areaOf(round.line, round.walks[largest(round.line, round.walks)]!)) / total(round));
    pile.setAttribute('aria-label', waiting
      ? 'The total area is measured when you let go of the line.'
      : `A square with the total area of ${whole(total(round))}${fits ? ' fits into' : ' is larger than'} the target square of ${whole(round.target)}. The largest miss makes up ${share}% of it.`);
  }

  /* ---------- The loss map, after a round ---------- */

  function drawLossMap(): void {
    const { walks } = round;
    const width = Math.max(240, Math.min(544, Math.round(lossMap.parentElement!.clientWidth)));
    const height = Math.round(width * 0.62);
    const context = fitCanvas(lossMap, width, height);
    const best = leastSquares(walks);
    const path = [round.start, ...round.moves.map((move) => move.to)];
    const span = (values: number[], least: number) => {
      const [low, high] = [Math.min(...values), Math.max(...values)];
      const room = Math.max(least, (high - low) * 0.16);
      return { low: low - room, high: high + room };
    };
    const ws = span([...path, best].map(weightOf), 1.5);
    const bs = span([...path, best].map(biasOf), 6);
    const x = (w: number) => ((w - ws.low) / (ws.high - ws.low)) * width;
    const y = (b: number) => height - ((b - bs.low) / (bs.high - bs.low)) * height;
    const cols = 90;
    const rows = 60;
    const loss = (px: number, py: number) => totalArea(fromWeights(ws.low + (px / width) * (ws.high - ws.low), bs.high - (py / height) * (bs.high - bs.low)), walks);
    const cells = Float64Array.from({ length: cols * rows }, (_, i) => loss(((i % cols) / (cols - 1)) * width, (Math.floor(i / cols) / (rows - 1)) * height));
    const least = totalArea(best, walks);
    part('loss-note').textContent = round.id === 'late' ? ', with the late entry in the book from the start' : '';
    const highest = Math.max(...path.map((line) => totalArea(line, walks)));
    const interval = niceStep((highest - least) / 9);
    // The best line does not lie at zero, so the colours and the contour lines count from the ground below it.
    const ground = Math.floor(least / interval);
    const [low, middle, high] = [parseRgb(api.color('--land-deep')), parseRgb(api.color('--land')), parseRgb(api.color('--bg'))];
    const tints = Array.from({ length: 13 }, (_, n) => (n < 5 ? mix(low, middle, n / 5) : mix(middle, high, (n - 5) / 7)));
    const pixels = context.createImageData(lossMap.width, lossMap.height);
    for (let i = 0, py = 0; py < lossMap.height; py++) {
      for (let px = 0; px < lossMap.width; px++, i += 4) {
        const here = loss((px / lossMap.width) * width, (py / lossMap.height) * height);
        pixels.data.set([...tints[Math.min(12, Math.floor(here / interval) - ground)]!, 255], i);
      }
    }
    context.putImageData(pixels, 0, 0);
    context.strokeStyle = toCss(parseRgb(api.color('--contour')), 0.6);
    context.lineWidth = 1;
    for (let n = 1; n <= 14; n++) {
      strokeLines(context, contourLines(cells, cols, rows, (ground + n) * interval), (c) => (c / (cols - 1)) * width, (r) => (r / (rows - 1)) * height);
    }
    const at = (line: Line): [number, number] => [x(weightOf(line)), y(biasOf(line))];
    const [paper, ink] = [api.color('--bg'), api.color('--ink')];
    const ring = (line: Line, radius: number, color: string, thick: number) => {
      context.beginPath();
      context.arc(...at(line), radius, 0, 2 * Math.PI);
      context.strokeStyle = color;
      context.lineWidth = thick;
      context.stroke();
    };
    ring(best, 11, paper, 7);
    ring(best, 11, api.color('--water'), 3);
    stroke(context, path.map(at), paper, 6);
    stroke(context, path.map(at), ink, 2.5);
    path.forEach((line, i) => {
      context.beginPath();
      context.arc(...at(line), i === path.length - 1 ? 6.5 : 4, 0, 2 * Math.PI);
      context.fillStyle = i === path.length - 1 ? api.color('--blaze') : i ? ink : paper;
      context.fill();
      context.strokeStyle = i ? paper : ink;
      context.lineWidth = 2;
      context.stroke();
    });
    context.font = `600 14px ${FONT}`;
    context.textAlign = 'right';
    haloText(context, 'weight →', width - 8, height - 10, ink, paper);
    context.textAlign = 'left';
    haloText(context, '↑ bias', 8, 20, ink, paper);
    const [sx, sy] = at(round.start);
    context.textAlign = sx > width / 2 ? 'right' : 'left';
    haloText(context, 'start', sx + (sx > width / 2 ? -10 : 10), sy < 40 ? sy + 20 : sy - 10, ink, paper);
    lossMap.setAttribute('aria-label', `Contour map of the total area for every weight and bias. ${path.map((line, i) => `${i ? `Move ${i}` : 'Start'}: weight ${show(weightOf(line))}, bias ${show(biasOf(line))}, total area ${whole(totalArea(line, walks))}.`).join(' ')} The best line has weight ${show(weightOf(best))} and bias ${show(biasOf(best))}.`);
  }

  /* ---------- Words and numbers ---------- */

  function showNumbers(): void {
    const waiting = held !== null || moved();
    const top = round.walks[largest(shown, round.walks)]!;
    part('total').textContent = waiting ? '?' : whole(total(round));
    part('target').textContent = whole(round.target);
    part('pile-title').textContent = waiting ? 'All squares together: let go to measure' : `All squares together: ${total(round) <= round.target ? 'they fit' : 'too large'}`;
    // Worked out from the miss as it is shown, so that it equals the sum on the board.
    part('largest').textContent = whole(Number(show(Math.abs(residual(shown, top)))) ** 2);
    part('formula').textContent = formula(shown);
    part('left-over').textContent = `${plural(dragsLeft(round), 'move')} left`;
    part('points').textContent = `${score()} of ${MAX_SCORE} points`;
  }

  function showTable(): void {
    const cell = (text: string) => Object.assign(document.createElement('td'), { textContent: text });
    const rows = round.walks.map((walk, i) => {
      const row = document.createElement('tr');
      const miss = residual(round.line, walk);
      row.append(...[String(i + 1), show(walk.km), String(walk.minutes), show(predict(round.line, walk.km)), show(miss), show(miss ** 2)].map(cell));
      return row;
    });
    part('rows').replaceChildren(...rows);
  }

  function redraw(): void {
    placeGrips();
    drawBoard();
    drawPile();
    if (!part('loss-map').hidden) drawLossMap();
  }

  /* ---------- Playing ---------- */

  function openRound(): void {
    stopSettling();
    settling = null;
    held = null;
    round = rounds[index]!;
    shown = round.line;
    part('title').textContent = `Round ${index + 1} of ${ROUNDS.length}: ${TITLES[round.id].toLowerCase()}`;
    part('task').textContent = TASKS[round.id];
    part('said').textContent = 'All squares together are too large for the blue frame. Look for the largest square on the board, and move the line towards its walk.';
    field.removeAttribute('data-done');
    part('loss-map').hidden = true;
    part('scale').hidden = false;
    measure.hidden = true;
    debrief.hidden = true;
    showNumbers();
    showTable();
    redraw();
  }

  function goTo(next: number, fresh: Round): void {
    index = next;
    rounds[index] = fresh;
    openRound();
    part('title').focus({ preventScroll: true });
    root.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
    api.announce(TASKS[round.id]);
  }

  function button(text: string, main: boolean, act: () => void): HTMLButtonElement {
    const made = Object.assign(document.createElement('button'), { type: 'button', textContent: text, className: main ? 'button' : 'button quiet' });
    made.addEventListener('click', act);
    return made;
  }
  const paragraph = (text: string, className = '') => Object.assign(document.createElement('p'), { textContent: text, className });

  function closeRound(): void {
    field.toggleAttribute('data-done', true);
    const actions = Object.assign(document.createElement('div'), { className: 'link-row' });
    const again = button('Play this round again', false, () => goTo(index, newRound(round.id, api.rng)));
    if (index === ROUNDS.length - 1) actions.append(button('Finish', true, finish), again);
    else actions.append(button('Next round', true, () => goTo(index + 1, newRound(ROUNDS[index + 1]!, api.rng))), again);
    debrief.replaceChildren(paragraph(`${won(round) ? 'It fits' : 'It does not fit'}: ${points(round)} of ${POINTS} points`, 'title'), ...explainRound(round).map((text) => paragraph(text)), actions);
    debrief.hidden = false;
    part('loss-map').hidden = false;
    redraw();
    debrief.focus({ preventScroll: true });
    debrief.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function finish(): void {
    const list = document.createElement('ul');
    list.append(...[
      'To fit a line is to make one number small: the sum of all squared misses. Divided by the number of rows, it is the mean squared error.',
      'Squaring makes a miss of 30 cost as much as nine misses of 10. So one far-out point can move the whole line.',
      'You moved the line by hand and measured. Least squares goes to the lowest point of the loss map in one go. The next lesson walks there step by step, which also works for models without a formula.',
    ].map((text) => Object.assign(document.createElement('li'), { textContent: text })));
    debrief.replaceChildren(paragraph('What to take with you', 'title'), list);
    api.complete({ score: score(), maxScore: MAX_SCORE, stars: stars(score()) });
  }

  function settle(move: Move): void {
    settling = null;
    stopSettling();
    stopSettling = () => {};
    showNumbers();
    showTable();
    const words = explainMove(round, move);
    part('said').textContent = words;
    api.announce(round.done ? words : `${words} ${plural(dragsLeft(round), 'move')} left.`);
    if (round.done) closeRound();
    else redraw();
  }

  /** Lets go of the line. Nothing is counted when it is back where it was. */
  function letGo(grip: Grip): void {
    held = null;
    measure.hidden = true;
    gripOf(grip).removeAttribute('data-held');
    if (!moved()) {
      showNumbers();
      redraw();
      return;
    }
    const before = total(round);
    const move = drop(round, grip, shown);
    if (api.reducedMotion) {
      settle(move);
      return;
    }
    settling = { from: before, to: total(round), share: 0, late: move.arrival };
    showNumbers();
    stopSettling = api.loop((seconds) => {
      if (!settling) return;
      settling.share = Math.min(1, settling.share + seconds / SETTLE);
      if (settling.share === 1) settle(move);
      else {
        drawBoard();
        drawPile();
      }
    });
  }

  const busy = () => settling !== null || round.done;

  function lift(to: Line): void {
    shown = to;
    showNumbers();
    redraw();
  }

  /* Pointer: the grips take touch and mouse. The line itself can be taken with the mouse as well. */
  const minutesAt = (event: PointerEvent) => {
    const { y } = place();
    const top = map.getBoundingClientRect().top;
    const [zero, one] = [y(0), y(1)];
    return (event.clientY - top - zero) / (one - zero);
  };
  function take(event: PointerEvent, grip: Grip): void {
    if (busy() || held || event.button !== 0) return;
    if (moved()) {
      // Another grip was moved with the keyboard and is still up. That is a move of its own.
      if (pending !== grip) { letGo(pending); return; }
    }
    event.preventDefault();
    held = { grip, pointer: event.pointerId, offset: heightOf(shown, grip) - minutesAt(event) };
    const element = gripOf(grip);
    element.setPointerCapture(event.pointerId);
    element.toggleAttribute('data-held', true);
    element.focus({ preventScroll: true });
    pending = grip;
    showNumbers();
    redraw();
  }
  /** The grip that was moved last. */
  let pending: Grip = 'left';

  for (const grip of GRIPS) {
    const element = gripOf(grip);
    element.addEventListener('pointerdown', (event) => take(event, grip));
    element.addEventListener('pointermove', (event) => {
      if (held?.pointer === event.pointerId) lift(moveGrip(shown, held.grip, minutesAt(event) + held.offset));
    });
    element.addEventListener('pointerup', (event) => {
      if (held?.pointer === event.pointerId) letGo(held.grip);
    });
    element.addEventListener('pointercancel', (event) => {
      if (held?.pointer !== event.pointerId) return;
      shown = round.line;
      letGo(held.grip);
    });
    element.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        if (!event.repeat && !busy() && !held && moved()) letGo(pending);
        return;
      }
      const by = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 5, PageDown: -5, Home: -HIGH, End: HIGH }[event.key];
      if (by === undefined || event.altKey || event.ctrlKey || event.metaKey) return;
      event.preventDefault();
      if (busy() || held) return;
      if (moved() && pending !== grip) {
        letGo(pending);
        return;
      }
      pending = grip;
      lift(moveGrip(shown, grip, Math.round(heightOf(shown, grip)) + by));
      measure.hidden = !moved();
      if (moved()) part('said').textContent = 'Press Enter to let go of the line. Then the squares are measured, and that counts as one move.';
    });
  }
  measure.addEventListener('click', () => {
    if (busy() || !moved()) return;
    const grip = pending;
    letGo(grip);
    if (!round.done) gripOf(grip).focus({ preventScroll: true });
  });

  const nearest = (event: PointerEvent): Grip | null => {
    if (event.pointerType !== 'mouse' || busy()) return null;
    const { x, y } = place();
    const box = map.getBoundingClientRect();
    const share = (event.clientX - box.left - x(0)) / (x(WIDE) - x(0));
    if (share < 0 || share > 1) return null;
    const line = y(shown.left + (shown.right - shown.left) * share);
    if (Math.abs(event.clientY - box.top - line) > REACH) return null;
    return share < 0.3 ? 'left' : share > 0.7 ? 'right' : 'middle';
  };
  map.addEventListener('pointermove', (event) => field.toggleAttribute('data-near', nearest(event) !== null));
  map.addEventListener('pointerdown', (event) => {
    const grip = nearest(event);
    if (grip) take(event, grip);
  });

  const stopTheme = api.onThemeChange(redraw);
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    const { width } = size();
    if (width === drawnAt) return;
    drawnAt = width;
    redraw();
  });

  openRound();
  drawnAt = size().width;
  resize.observe(field);
  // Labels are drawn into the canvas, so they have to be drawn again once the font has arrived.
  let open = true;
  void document.fonts?.load(`600 15px ${FONT}`).then(() => {
    if (open) redraw();
  }, () => {});

  return () => {
    open = false;
    stopSettling();
    stopTheme();
    resize.disconnect();
  };
}
