/** Draws Learn by Example and handles its controls. The rules and the words are in logic.ts. */
import { contourLines, fitCanvas, mix, parseRgb, strokeLines, toCss } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import { shuffle } from '../../lib/nn/random';
import {
  answer, buy, check, COINS, correct, cluesOf, describe, DETAILS, explainFit, explainPoints, explainPurchase, explainRound, explainStart, FRESH, has, labelWord, MAX_SCORE,
  newRound, patternsWith, plural, points, POINTS, ROUNDS, saysWater, SHORT, stars, startLabelling, TASKS, TITLES, unanswered,
  type Clue, type Mark, type Round, type Spring,
} from './logic';

/* ---------- Drawings ---------- */

const CIRCLE = { big: 'M24 17a13 13 0 1 1 0 26 13 13 0 1 1 0-26Z', small: 'M24 22.5a7.5 7.5 0 1 1 0 15 7.5 7.5 0 1 1 0-15Z' };
const TRIANGLE = { big: 'M24 14.5 40.5 43h-33Z', small: 'M24 23.5 32.7 38.5H15.3Z' };

/** The symbol on its own. Whoever places it names it, so it is hidden from screen readers. */
function drawing(mark: Mark): string {
  const on = (detail: Clue['detail']) => has(mark, { detail, on: true });
  const shape = on('shape') ? TRIANGLE : CIRCLE;
  const fill = on('fill') ? 'red' : 'empty';
  return `<svg class="mark" viewBox="6 1 36 53" aria-hidden="true" focusable="false">
    ${on('flag') ? '<path class="flag" d="M24 17V3l13 4.8-13 4.8"/>' : ''}
    <path class="${on('outline') ? 'empty' : fill}" d="${shape.big}"/>
    ${on('outline') ? `<path class="${fill}" d="${shape.small}"/>` : ''}
    ${on('line') ? '<path class="line" d="M9 51.5h30"/>' : ''}
  </svg>`;
}

const DROP = 'M12 2.5c4.2 5.2 7 8.7 7 12a7 7 0 0 1-14 0c0-3.3 2.8-6.8 7-12Z';
const icon = (water: boolean) => `<svg class="label-icon ${labelWord(water)}" viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="${DROP}"/>${water ? '' : '<path d="M3.5 3.5l17 17"/>'}</svg>`;

const clueButton = (clue: Clue) => {
  const mark = clue.on ? 1 << DETAILS.indexOf(clue.detail) : 0;
  return `<button type="button" aria-pressed="false" data-clue="${clue.detail} ${clue.on ? 'on' : 'off'}">${drawing(mark)}<span>${SHORT[clue.detail][clue.on ? 0 : 1]}</span></button>`;
};

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span class="purse"><span class="coins" aria-hidden="true" data-coins>${'<i></i>'.repeat(COINS)}</span><span data-coin-text></span></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <div class="board">
    <div class="sheet">
      <div class="map" data-map role="group" aria-label="The map. Arrow keys move between the springs, Enter buys a label."><canvas aria-hidden="true" data-ground></canvas><div class="springs" data-springs></div></div>
      <div class="sorter" data-sorter role="group" aria-label="Label the new springs. Left arrow for water, right arrow for dry." tabindex="-1" hidden>
        <p class="small-title" data-count></p>
        <div class="card" data-card></div>
        <div class="choices">
          <button type="button" class="choice water" data-choice="water">${icon(true)}Water</button>
          <button type="button" class="choice dry" data-choice="dry">Dry${icon(false)}</button>
        </div>
        <div class="fresh" data-fresh role="group" aria-label="Your labels so far"></div>
        <button type="button" class="button" data-check hidden>Check my labels</button>
      </div>
    </div>
    <p class="said" data-said></p>
    <div class="side">
      <div class="trays" data-trays>
        <div class="tray water"><p class="small-title">${icon(true)}Water</p><ul data-tray="water" aria-label="Springs labelled water"></ul></div>
        <div class="tray dry"><p class="small-title">${icon(false)}Dry</p><ul data-tray="dry" aria-label="Springs labelled dry"></ul></div>
      </div>
      <div class="tester" data-tester role="group" aria-label="Try a pattern on your labels">
        <p class="small-title" data-tester-title></p>
        <div class="clues">${[true, false].map((on) => DETAILS.map((detail) => clueButton({ detail, on })).join('')).join('')}</div>
        <p class="fit" data-fit></p>
      </div>
      <button type="button" class="button" data-stop>Stop buying, label ${FRESH} new springs</button>
      <div class="debrief" data-debrief role="group" aria-label="How this map went" tabindex="-1" hidden></div>
    </div>
  </div>`;

/* ---------- The land under the springs ---------- */

const WIDE = 10;
const HIGH = 8.4;
const FINE = 8;
/** Springs stand in a loose grid. The last two places are the corner where the key was torn off. */
const COLS = 5;
const ROWS = 4;

interface Place { x: number; y: number }
interface Hill extends Place { height: number; size: number }

function makeLand(rng: () => number): { height: (x: number, y: number) => number; streams: Place[][] } {
  const between = (low: number, high: number) => low + (high - low) * rng();
  const hills: Hill[] = [[2, 1.8], [7.6, 2], [4.6, 4.7], [1.6, 6.7]].map(([x, y]) => ({
    x: x! + between(-0.9, 0.9), y: y! + between(-0.7, 0.7), height: between(2, 4), size: between(1.2, 1.9),
  }));
  // Land that leans to the south-east, so that streams find a way off the sheet.
  const height = (x: number, y: number) =>
    hills.reduce((sum, hill) => sum + hill.height * Math.exp(-((x - hill.x) ** 2 + (y - hill.y) ** 2) / (2 * hill.size ** 2)), 5 - 0.28 * x - 0.2 * y);
  // A stream is water taking many small steps down the slope.
  const streams = hills.slice(0, 3).map((hill) => {
    const angle = between(0, 2 * Math.PI);
    let at = { x: hill.x + 0.7 * Math.cos(angle), y: hill.y + 0.7 * Math.sin(angle) };
    const path = [at];
    for (let i = 0; i < 400 && at.x > 0 && at.x < WIDE && at.y > 0 && at.y < HIGH; i++) {
      const h = 0.001;
      const east = (height(at.x + h, at.y) - height(at.x - h, at.y)) / (2 * h);
      const south = (height(at.x, at.y + h) - height(at.x, at.y - h)) / (2 * h);
      const slope = Math.hypot(east, south) || 1;
      at = { x: at.x - (0.06 * east) / slope, y: at.y - (0.06 * south) / slope };
      path.push(at);
    }
    return path;
  });
  return { height, streams };
}

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const map = part('map');
  const ground = part<HTMLCanvasElement>('ground');
  const springs = part('springs');
  const sorter = part('sorter');
  const debrief = part('debrief');
  const clueButtons = [...root.querySelectorAll<HTMLButtonElement>('[data-clue]')];

  const rounds: Round[] = [];
  let index = 0;
  let round = newRound(ROUNDS[0]!, api.rng);
  rounds.push(round);
  let land = makeLand(api.rng);
  let places: Place[] = [];
  let buttons: HTMLButtonElement[] = [];
  /** The clues of the pattern under test, oldest first. */
  let picked: Clue[] = [];
  /** The new spring in the player's hand, or null when all have a label. */
  let current: number | null = null;

  const total = () => rounds.reduce((sum, each) => sum + points(each), 0);

  /* ---------- The map ---------- */

  function drawGround(): void {
    const width = Math.max(200, Math.round(map.clientWidth));
    const height = Math.round((width * HIGH) / WIDE);
    const unit = width / WIDE;
    const context = fitCanvas(ground, width, height);
    const cols = WIDE * FINE + 1;
    const rows = Math.ceil(HIGH * FINE) + 1;
    const field = new Float64Array(cols * rows);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) field[r * cols + c] = land.height(c / FINE, r / FINE);
    const low = field.reduce((a, b) => Math.min(a, b));
    const high = field.reduce((a, b) => Math.max(a, b));
    const bands = 11;
    const gap = (high - low) / bands;

    // Green lowlands and white tops, one colour between two lines. Painted small and then enlarged, because
    // the contour lines cover the soft edges.
    const [deep, paper] = [parseRgb(api.color('--land')), parseRgb(api.color('--bg'))];
    const small = document.createElement('canvas');
    small.width = 240;
    small.height = Math.round((240 * HIGH) / WIDE);
    const brush = small.getContext('2d')!;
    const pixels = brush.createImageData(small.width, small.height);
    for (let y = 0, i = 0; y < small.height; y++) {
      for (let x = 0; x < small.width; x++, i += 4) {
        const here = land.height(((x + 0.5) / small.width) * WIDE, ((y + 0.5) / small.height) * HIGH);
        const band = Math.min(bands - 1, Math.max(0, Math.floor((here - low) / gap)));
        pixels.data.set([...mix(deep, paper, band / (bands - 1)).map(Math.round), 255], i);
      }
    }
    brush.putImageData(pixels, 0, 0);
    context.drawImage(small, 0, 0, width, height);

    const line = parseRgb(api.color('--contour'));
    const place = (v: number) => (v / FINE) * unit;
    for (let n = 1; n < bands; n++) {
      context.strokeStyle = toCss(line, n % 5 === 0 ? 0.7 : 0.38);
      context.lineWidth = n % 5 === 0 ? 1.5 : 0.9;
      strokeLines(context, contourLines(field, cols, rows, low + n * gap), place, place);
    }

    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.strokeStyle = toCss(parseRgb(api.color('--water')), 0.75);
    context.lineWidth = 2;
    for (const stream of land.streams) {
      context.beginPath();
      stream.forEach((p, i) => (i ? context.lineTo(p.x * unit, p.y * unit) : context.moveTo(p.x * unit, p.y * unit)));
      context.stroke();
    }

    // The creases of a sheet that was folded many times.
    for (const x of [1 / 3, 2 / 3]) crease([x * width, 0], [x * width, height]);
    crease([0, height / 2], [width, height / 2]);
    function crease(from: [number, number], to: [number, number]): void {
      for (const [shift, color] of [[0, '--rule'], [1, '--bg']] as const) {
        context.strokeStyle = api.color(color);
        context.lineWidth = 1;
        context.beginPath();
        context.moveTo(from[0] + shift, from[1] + shift);
        context.lineTo(to[0] + shift, to[1] + shift);
        context.stroke();
      }
    }

    // What is left of the key: its heading, and a torn edge where the explanation used to be.
    const key = { x: width * 0.62, y: height * 0.78 };
    context.fillStyle = api.color('--bg');
    context.strokeStyle = api.color('--contour');
    context.lineWidth = 1.5;
    context.fillRect(key.x, key.y, width, height);
    context.strokeRect(key.x, key.y, width, height);
    context.fillStyle = api.color('--ink');
    context.font = '700 16px "National Park Variable", Overpass, sans-serif';
    context.textBaseline = 'top';
    context.fillText('Key', key.x + 10, key.y + 9);
    const tear: [number, number][] = [[1, 0.7], [0.955, 0.76], [0.935, 0.752], [0.89, 0.822], [0.868, 0.812], [0.835, 0.878], [0.8, 0.872], [0.765, 0.93], [0.742, 0.925], [0.715, 1]];
    context.beginPath();
    tear.forEach(([x, y], i) => (i ? context.lineTo(x * width, y * height) : context.moveTo(x * width + 2, y * height)));
    context.lineTo(width + 2, height + 2);
    context.closePath();
    context.fillStyle = api.color('--bg');
    context.fill();
    context.stroke();
  }

  const nameOf = (spring: Spring) => {
    const what = describe(spring.mark);
    if (!spring.known) return `${what}, no label yet`;
    if (round.phase !== 'done' || spring.water === saysWater(round.truth, spring.mark)) return `${what}: ${labelWord(spring.water)}`;
    return `${what}: the label says ${labelWord(spring.water)}, which is wrong`;
  };

  function showSpring(i: number): void {
    const spring = round.springs[i]!;
    const button = buttons[i]!;
    button.setAttribute('aria-label', nameOf(spring));
    button.className = `spring ${spring.known ? labelWord(spring.water) : 'unknown'}`;
    const mistake = round.phase === 'done' && spring.water !== saysWater(round.truth, spring.mark);
    if (mistake) button.classList.add('mistake');
    button.innerHTML = `${drawing(spring.mark)}<span class="badge">${spring.known ? icon(spring.water) : '?'}</span>`;
    if (spring.known) button.setAttribute('aria-disabled', 'true');
  }

  function placeSprings(): void {
    const cells = shuffle(Array.from({ length: COLS * ROWS - 2 }, (_, i) => i), api.rng).slice(0, round.springs.length).sort((a, b) => a - b);
    const shift = (most: number) => (api.rng() * 2 - 1) * most;
    places = cells.map((cell) => ({ x: ((cell % COLS) + 0.5 + shift(0.11)) / COLS, y: (Math.floor(cell / COLS) + 0.5 + shift(0.09)) / ROWS }));
    buttons = places.map(({ x, y }, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.style.left = `${x * 100}%`;
      button.style.top = `${y * 100}%`;
      button.tabIndex = i ? -1 : 0;
      return button;
    });
    springs.replaceChildren(...buttons);
    buttons.forEach((_, i) => showSpring(i));
  }

  /** Moves the keyboard to the closest spring in a direction. One spring at a time can be reached with Tab. */
  function walk(from: number, right: number, down: number): void {
    const here = places[from]!;
    let best = -1;
    let least = Infinity;
    places.forEach((p, i) => {
      const x = (p.x - here.x) * WIDE;
      const y = (p.y - here.y) * HIGH;
      const ahead = x * right + y * down;
      const aside = Math.abs(x * down) + Math.abs(y * right);
      if (i !== from && ahead > 0.5 && ahead + 2 * aside < least) { least = ahead + 2 * aside; best = i; }
    });
    if (best < 0) return;
    hold(best);
    buttons[best]!.focus({ preventScroll: true });
  }
  const hold = (i: number) => buttons.forEach((button, n) => (button.tabIndex = n === i ? 0 : -1));

  /* ---------- Trays and patterns ---------- */

  function trayItem(spring: Spring): HTMLLIElement {
    const item = document.createElement('li');
    item.innerHTML = `${drawing(spring.mark)}<span class="visually-hidden"></span>`;
    item.dataset.mark = String(spring.mark);
    part(`tray="${labelWord(spring.water)}"`).append(item);
    return item;
  }

  function testPattern(): void {
    for (const button of clueButtons) {
      const [detail, version] = button.dataset.clue!.split(' ');
      button.setAttribute('aria-pressed', String(picked.some((clue) => clue.detail === detail && clue.on === (version === 'on'))));
    }
    for (const item of root.querySelectorAll<HTMLElement>('[data-mark]')) {
      const mark = Number(item.dataset.mark);
      const spring = round.springs.find((each) => each.mark === mark)!;
      const miss = picked.length > 0 && saysWater(picked, mark) !== spring.water;
      item.classList.toggle('miss', miss);
      item.querySelector('span')!.textContent = `${describe(mark)}${miss ? ', does not fit your pattern' : ''}`;
    }
    const wanted = cluesOf(round.id);
    part('fit').textContent = !picked.length
      ? wanted === 2 ? 'Choose two details. Springs that have both should have water.' : 'Choose a detail. It is tested on every label you have.'
      : `${explainFit(round, picked)}${picked.length < wanted ? ' Add a second detail.' : ''}`;
  }

  function togglePattern(clue: Clue): void {
    const was = picked.some((each) => each.detail === clue.detail && each.on === clue.on);
    picked = picked.filter((each) => each.detail !== clue.detail);
    if (!was) picked = [...picked, clue].slice(-cluesOf(round.id));
    testPattern();
    api.announce(part('fit').textContent!);
  }

  /* ---------- Buying ---------- */

  function showNumbers(): void {
    [...part('coins').children].forEach((coin, i) => coin.classList.toggle('spent', i >= round.coins));
    part('coin-text').textContent = `${plural(round.coins, 'coin')} left`;
    part('points').textContent = `${total()} of ${MAX_SCORE} points`;
  }

  function speak(text: string): void {
    part('said').textContent = text;
    api.announce(text);
  }

  function buyLabel(i: number): void {
    if (round.phase !== 'buying') return;
    const spring = round.springs[i]!;
    hold(i);
    if (spring.known) {
      speak(`You have this label already. ${nameOf(spring).replace(/^./, (first) => first.toUpperCase())}.`);
      return;
    }
    const purchase = buy(round, i);
    showSpring(i);
    buttons[i]!.classList.add('turned');
    const item = trayItem(spring);
    // The symbol flies from the map to its tray. The animation is in style.css, and only for readers who like motion.
    const from = buttons[i]!.getBoundingClientRect();
    const to = item.getBoundingClientRect();
    item.style.setProperty('--dx', `${from.left + from.width / 2 - to.left - to.width / 2}px`);
    item.style.setProperty('--dy', `${from.top + from.height / 2 - to.top - to.height / 2}px`);
    item.classList.add('arriving');
    showNumbers();
    testPattern();
    speak(explainPurchase(round, purchase));
  }

  /* ---------- Labelling ---------- */

  function showSorter(): void {
    const open = unanswered(round);
    const card = part('card');
    if (current === null) {
      part('count').textContent = `All ${FRESH} new springs have your label`;
      card.innerHTML = '<p>Tap one below to look at it again, or check them all.</p>';
    } else {
      const mark = round.fresh[current]!;
      part('count').textContent = `New spring ${current + 1} of ${FRESH}`;
      card.innerHTML = `${drawing(mark)}<p>${describe(mark).replace(/^./, (first) => first.toUpperCase())}</p>`;
    }
    for (const choice of sorter.querySelectorAll<HTMLButtonElement>('[data-choice]')) choice.disabled = current === null;
    [...part('fresh').children].forEach((button, i) => {
      const given = round.answers[i]!;
      button.className = given === null ? 'open' : labelWord(given);
      if (i === current) button.setAttribute('aria-current', 'true');
      else button.removeAttribute('aria-current');
      button.innerHTML = `${drawing(round.fresh[i]!)}${given === null ? '<span class="badge">?</span>' : `<span class="badge">${icon(given)}</span>`}`;
      button.setAttribute('aria-label', `New spring ${i + 1}, ${describe(round.fresh[i]!)}: ${given === null ? 'no label yet' : `you say ${labelWord(given)}`}`);
    });
    part('check').hidden = open > 0;
  }

  function openSorter(): void {
    startLabelling(round);
    current = 0;
    map.hidden = true;
    part('stop').hidden = true;
    sorter.hidden = false;
    part('fresh').replaceChildren(...round.fresh.map((_, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.addEventListener('click', () => {
        current = i;
        showSorter();
        api.announce(part('count').textContent! + '. ' + describe(round.fresh[i]!));
      });
      return button;
    }));
    showSorter();
    part('said').textContent = `None of these ${FRESH} symbols is on the map. You hear how you did after the last one, because a test whose answers you peek at is no test.`;
    sorter.focus({ preventScroll: true });
    show(root);
    api.announce(`${part('said').textContent} First: ${describe(round.fresh[0]!)}.`);
  }

  function label(water: boolean): void {
    if (round.phase !== 'labelling' || current === null) return;
    const mark = round.fresh[current]!;
    answer(round, current, water);
    const next = round.answers.indexOf(null, current);
    current = next >= 0 ? next : unanswered(round) ? round.answers.indexOf(null) : null;
    showSorter();
    const open = unanswered(round);
    part('said').textContent = `You say ${labelWord(water)} for the ${describe(mark)}. ${open ? `${open} to go.` : 'That was the last one.'}`;
    api.announce(`${labelWord(water)}. ${current === null ? 'All labelled. Check your labels.' : `Next: ${describe(round.fresh[current]!)}.`}`);
    if (current === null) part('check').focus({ preventScroll: true });
  }

  /* ---------- Rounds ---------- */

  const show = (element: HTMLElement) => element.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  const node = (tag: string, className: string, text = '') => Object.assign(document.createElement(tag), { className, textContent: text });

  function openRound(): void {
    round = rounds[index]!;
    picked = [];
    current = null;
    part('title').textContent = `Map ${index + 1} of ${ROUNDS.length}: ${TITLES[round.id]}`;
    part('task').textContent = TASKS[round.id];
    part('tester-title').textContent = cluesOf(round.id) === 2 ? 'Try a pattern: water means both of' : 'Try a pattern: water means';
    const free = round.springs.filter((spring) => spring.known);
    part('said').textContent = explainStart(round);
    for (const tray of root.querySelectorAll('[data-tray]')) tray.replaceChildren();
    placeSprings();
    free.forEach(trayItem);
    testPattern();
    for (const name of ['map', 'said', 'trays', 'tester', 'stop']) part(name).hidden = false;
    sorter.hidden = true;
    debrief.hidden = true;
    showNumbers();
    drawGround();
  }

  function goTo(next: number): void {
    index = next;
    rounds[index] = newRound(ROUNDS[index]!, api.rng);
    land = makeLand(api.rng);
    openRound();
    part('title').focus({ preventScroll: true });
    show(root);
    api.announce(`${TASKS[round.id]} ${part('said').textContent}`);
  }

  function button(text: string, main: boolean, act: () => void): HTMLButtonElement {
    const made = Object.assign(document.createElement('button'), { type: 'button', textContent: text, className: main ? 'button' : 'button quiet' });
    made.addEventListener('click', act);
    return made;
  }

  /** The 8 new springs with the player's label and whether it was right. */
  function results(): HTMLElement {
    const list = node('ul', 'fresh results');
    list.append(...round.fresh.map((mark, i) => {
      const given = round.answers[i]!;
      const good = given === saysWater(round.truth, mark);
      const item = node('li', `${labelWord(given)} ${good ? 'right' : 'wrong'}`);
      item.innerHTML = `${drawing(mark)}<span class="badge">${icon(given)}</span><span class="verdict">${good ? 'right' : 'wrong'}</span><span class="visually-hidden">: ${describe(mark)}, you said ${labelWord(given)}</span>`;
      return item;
    }));
    return list;
  }

  /** How the number of patterns that still fit fell with every label. */
  function narrowing(): HTMLElement {
    const start = round.springs.filter((spring) => spring.starter).length;
    const all = patternsWith(cluesOf(round.id)).length;
    const steps = [{ labels: 0, left: all }, ...round.left.map((left, i) => ({ labels: start + i, left }))];
    const figure = node('figure', 'narrowing');
    const bars = node('div', 'bars');
    bars.setAttribute('role', 'img');
    bars.setAttribute('aria-label', steps.map(({ labels, left }) => `With ${plural(labels, 'label')}: ${plural(left, 'pattern')}`).join('. ') + '.');
    bars.append(...steps.map(({ labels, left }) => {
      const column = node('div', '');
      const bar = node('i', '');
      bar.style.height = `${Math.max(3, (left / all) * 72)}px`;
      column.append(node('b', '', String(left)), bar, node('span', '', String(labels)));
      return column;
    }));
    figure.append(node('figcaption', '', 'Patterns that still fit, by the number of labels you had'), bars);
    return figure;
  }

  function closeRound(): void {
    check(round);
    sorter.hidden = true;
    for (const name of ['said', 'trays', 'tester']) part(name).hidden = true;
    map.hidden = false;
    for (const spring of round.springs) spring.known = true;
    buttons.forEach((_, i) => showSpring(i));
    showNumbers();
    drawGround();
    const good = correct(round);
    const last = index === ROUNDS.length - 1;
    const actions = node('div', 'link-row');
    const again = button('Try this kind again', false, () => goTo(index));
    if (last) actions.append(button('Finish', true, finish), again);
    else actions.append(button('Next map', true, () => goTo(index + 1)), again);
    debrief.replaceChildren(
      node('p', 'title', `${good} of ${FRESH} right: ${points(round)} of ${POINTS} points`), results(), node('p', '', explainPoints(round)),
      ...explainRound(round).map((text) => node('p', '', text)), narrowing(), actions,
    );
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    show(debrief);
  }

  function finish(): void {
    const score = total();
    const list = document.createElement('ul');
    list.append(...[
      'Learning means finding a pattern in labelled examples that still works on new ones. So only new springs earned points, and saved coins counted only when all of those were right.',
      'A few examples fit many patterns, and the loudest one can be there by luck. More examples, above all the ones on which your patterns disagree, sort them out.',
      'A neural network also finds its pattern in labelled examples, often thousands of them, and nobody has to list the patterns for it. You will check it the same way: on examples it has not seen, next to the score of a guess.',
    ].map((text) => node('li', '', text)));
    debrief.replaceChildren(node('p', 'title', 'What to take with you'), list);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  /* ---------- Events ---------- */

  springs.addEventListener('click', (event) => {
    const i = buttons.indexOf((event.target as Element).closest('button')!);
    if (i >= 0) buyLabel(i);
  });
  springs.addEventListener('keydown', (event) => {
    const step = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, [number, number]>)[event.key];
    const i = buttons.indexOf(event.target as HTMLButtonElement);
    if (!step || i < 0) return;
    event.preventDefault();
    walk(i, ...step);
  });
  for (const made of clueButtons) {
    made.addEventListener('click', () => {
      const [detail, version] = made.dataset.clue!.split(' ');
      togglePattern({ detail: detail as Clue['detail'], on: version === 'on' });
    });
  }
  part('stop').addEventListener('click', openSorter);
  part('check').addEventListener('click', closeRound);
  for (const choice of sorter.querySelectorAll<HTMLElement>('[data-choice]')) {
    choice.addEventListener('click', () => label(choice.dataset.choice === 'water'));
  }
  sorter.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    if (!event.repeat) label(event.key === 'ArrowLeft');
  });

  const stopTheme = api.onThemeChange(() => { if (!map.hidden) drawGround(); });
  openRound();
  let drawnAt = map.clientWidth;
  const resize = new ResizeObserver(() => {
    if (map.hidden || map.clientWidth === drawnAt) return;
    drawnAt = map.clientWidth;
    drawGround();
  });
  resize.observe(map);
  // The word "Key" is drawn into the canvas, so it is drawn again once the font has arrived.
  let open = true;
  void document.fonts?.load('700 16px "National Park Variable"').then(() => { if (open && !map.hidden) drawGround(); }, () => {});

  return () => {
    open = false;
    stopTheme();
    resize.disconnect();
  };
}
