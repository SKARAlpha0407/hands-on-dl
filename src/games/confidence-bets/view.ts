/** Draws Confidence Bets and handles its controls. The rules and the maths are in logic.ts. */
import { contourLines, fitCanvas, haloText, mix, parseRgb, strokeLines, toCss } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  apportion, averageLoss, CARDS, CORNERS, EVEN, explainBet, explainClue, explainRound, lossOf, lossSoFar, lowestLoss, makeRound, MAX_SCORE, moveStack,
  nearestShares, nextStar, NO_IDEA, percent, PLACES, pointOf, roundPoints, ROUNDS, settle, sharesAt, showLoss, stars, START, TAKEAWAYS, TALL, TASKS, TITLES, topOf,
  toShares, walkers,
  type Bet, type Card, type Point, type Triple, type Walker,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** Seconds one guest walks, and seconds from the first guest leaving to the last. */
const WALK = 0.7;
const QUEUE = 1.5;
/** Seconds the fog takes to lift. */
const LIFT = 0.6;
/** Space around the triangle for the names of the places, in pixels. */
const PAD = { side: 24, top: 60, bottom: 62 };
/** Heights of the contour lines. Near the edges the loss has no limit, so the steps grow. */
const LEVELS = [...Array.from({ length: 13 }, (_, i) => 0.4 + i * 0.1), 1.8, 2, 2.5, 3, 3.5, 4];

const capital = (text: string) => text[0]!.toUpperCase() + text.slice(1);

const row = (place: string, i: number) => `
  <div class="stack">
    <label for="cb-${place}"><strong>${capital(place)}</strong> <span data-evidence="${i}"></span></label>
    <output data-chips="${i}"></output>
    <input id="cb-${place}" type="range" min="0" max="100" step="1" data-slider="${i}" />
    <p data-loss="${i}"></p>
  </div>`;

const markup = `
  <div class="status">
    <p class="title" data-title tabindex="-1"></p>
    <p><span data-count></span><span data-points></span></p>
  </div>
  <p class="task" data-task></p>
  <p class="clue" data-clue></p>
  <div class="board">
    <div class="map">
      <canvas role="img" data-map></canvas>
      <div class="handle" data-handle></div>
    </div>
    <div class="side">
      <form data-form>
        ${PLACES.map(row).join('')}
        <button class="button" data-bet>Place the bet</button>
      </form>
      <div class="debrief" data-debrief role="group" tabindex="-1" hidden></div>
    </div>
  </div>`;

interface Played { cards: Card[]; bets: Bet[] }

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const map = part<HTMLCanvasElement>('map');
  const handle = part('handle');
  const form = part<HTMLFormElement>('form');
  const debrief = part('debrief');
  const sliders = PLACES.map((_, i) => part<HTMLInputElement>(`slider="${i}"`));

  let index = 0;
  let round: Played = { cards: makeRound(ROUNDS[0]!, api.rng), bets: [] };
  /** The best points of each round so far. Playing a round again can only help. */
  const banked = ROUNDS.map(() => 0);
  const played = ROUNDS.map(() => false);
  let card = round.cards[0]!;
  let chips: Triple = START;
  let touched: number[] = [];
  let phase: 'betting' | 'walking' | 'settled' = 'betting';
  let walk: { guests: Walker[]; time: number } | null = null;
  /** 0 while fog covers the loss map, 1 when it has gone. */
  let lifted = 0;
  let stopLoop = () => {};
  let ground: HTMLCanvasElement | null = null;

  /* ---------- The map ---------- */

  const layout = () => {
    const width = Math.max(260, Math.round(map.parentElement!.clientWidth));
    const side = Math.min(width - 2 * PAD.side, 520);
    const left = (width - side) / 2;
    return { width, height: Math.round(PAD.top + side * TALL + PAD.bottom), side, left };
  };
  type Layout = ReturnType<typeof layout>;
  const place = (p: Point, { left, side }: Layout): Point => ({ x: left + p.x * side, y: PAD.top + p.y * side });

  const triangle = (at: Layout) => {
    const path = new Path2D();
    CORNERS.forEach((corner, i) => {
      const { x, y } = place(corner, at);
      if (i) path.lineTo(x, y);
      else path.moveTo(x, y);
    });
    path.closePath();
    return path;
  };

  /** The loss of every possible bet on this card, as a contour map. */
  function drawGround(at: Layout): HTMLCanvasElement {
    const { width, height, side } = at;
    const canvas = document.createElement('canvas');
    const context = fitCanvas(canvas, width, height);
    const { truth } = card;
    const lowest = lowestLoss(truth);
    const inside = (p: Point): Triple => {
      const shares = sharesAt(p);
      return [Math.max(shares[0], 1e-4), Math.max(shares[1], 1e-4), Math.max(shares[2], 1e-4)];
    };
    const unit = (x: number, y: number): Point => ({ x: (x - at.left) / side, y: (y - PAD.top) / side });

    // One colour for each band between two lines, from the low ground to the bare heights near the edges.
    const [low, middle, high] = [parseRgb(api.color('--land-deep')), parseRgb(api.color('--land')), parseRgb(api.color('--bg'))];
    const pool = parseRgb(api.color('--water-soft'));
    const tint = (loss: number) => {
      if (NO_IDEA - loss >= 0.97 * (NO_IDEA - lowest)) return pool;
      const band = LEVELS.filter((level) => level <= loss).at(-1) ?? 0.3;
      const share = Math.min(1, (band - lowest + 0.1) / 1.3);
      return share < 0.45 ? mix(low, middle, share / 0.45) : mix(middle, high, (share - 0.45) / 0.55);
    };
    const pixels = context.createImageData(canvas.width, canvas.height);
    for (let i = 0, y = 0; y < canvas.height; y++) {
      for (let x = 0; x < canvas.width; x++, i += 4) {
        const p = unit(((x + 0.5) / canvas.width) * width, ((y + 0.5) / canvas.height) * height);
        if (Math.min(...sharesAt(p)) < -0.02) continue;
        const [r, g, b] = tint(averageLoss(truth, inside(p)));
        pixels.data[i] = r;
        pixels.data[i + 1] = g;
        pixels.data[i + 2] = b;
        pixels.data[i + 3] = 255;
      }
    }
    context.putImageData(pixels, 0, 0);

    const step = 3;
    const cols = Math.ceil(width / step) + 1;
    const rows = Math.ceil(height / step) + 1;
    const field = new Float64Array(cols * rows);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) field[r * cols + c] = averageLoss(truth, inside(unit(c * step, r * step)));
    const line = parseRgb(api.color('--contour'));
    const scale = (v: number) => v * step;
    for (const level of LEVELS) {
      if (level <= lowest) continue;
      const main = Math.abs(level * 2 - Math.round(level * 2)) < 1e-6;
      context.strokeStyle = toCss(line, main ? 0.9 : 0.5);
      context.lineWidth = main ? 1.6 : 0.9;
      strokeLines(context, contourLines(field, cols, rows, level), scale, scale);
    }
    // Everything beyond this line is worse than having no idea.
    context.strokeStyle = api.color('--ink');
    context.lineWidth = 2;
    context.setLineDash([7, 5]);
    strokeLines(context, contourLines(field, cols, rows, NO_IDEA), scale, scale);
    context.setLineDash([]);
    // Only what lies in the triangle is a possible bet.
    context.globalCompositeOperation = 'destination-in';
    context.fill(triangle(at));
    return canvas;
  }

  /** Fog, with a grid that helps to read a bet: one line for every 10 chips. */
  function drawFog(context: CanvasRenderingContext2D, at: Layout): void {
    context.save();
    context.globalAlpha = 1 - lifted;
    context.fillStyle = api.color('--surface-2');
    context.fill(triangle(at));
    context.strokeStyle = api.color('--contour');
    for (let i = 0; i < 3; i++) {
      for (let tenth = 1; tenth < 10; tenth++) {
        const ends = [1, 2].map((turn) => {
          const shares = [0, 0, 0];
          shares[i] = tenth / 10;
          shares[(i + turn) % 3] = 1 - tenth / 10;
          return place(pointOf([shares[0]!, shares[1]!, shares[2]!]), at);
        });
        context.globalAlpha = (1 - lifted) * (tenth === 5 ? 0.55 : 0.2);
        context.lineWidth = 1;
        context.beginPath();
        context.moveTo(ends[0]!.x, ends[0]!.y);
        context.lineTo(ends[1]!.x, ends[1]!.y);
        context.stroke();
      }
    }
    context.restore();
  }

  /** The edges are cliffs: a place without chips there. Drawn with the comb of a hiking map. */
  function drawCliffs(context: CanvasRenderingContext2D, at: Layout): void {
    context.strokeStyle = api.color('--contour');
    context.lineCap = 'round';
    context.lineWidth = 2;
    context.stroke(triangle(at));
    context.lineWidth = 1.5;
    context.beginPath();
    CORNERS.forEach((corner, i) => {
      const from = place(corner, at);
      const to = place(CORNERS[(i + 1) % 3]!, at);
      const [dx, dy] = [(to.x - from.x) / at.side, (to.y - from.y) / at.side];
      for (let along = 26; along < at.side - 20; along += 9) {
        const [x, y] = [from.x + dx * along, from.y + dy * along];
        context.moveTo(x, y);
        context.lineTo(x + dy * 6, y - dx * 6);
      }
    });
    context.stroke();
  }

  const signs: readonly ((c: CanvasRenderingContext2D) => void)[] = [
    (c) => {
      c.strokeStyle = api.color('--water');
      for (const y of [-4, 1, 6]) {
        c.moveTo(-8, y);
        c.bezierCurveTo(-5, y - 4, -3, y - 4, 0, y);
        c.bezierCurveTo(3, y + 4, 5, y + 4, 8, y);
      }
    },
    (c) => {
      c.strokeStyle = api.color('--contour');
      c.moveTo(-9, 6);
      c.lineTo(-1, -8);
      c.lineTo(3, -1);
      c.lineTo(5, -4);
      c.lineTo(10, 6);
      c.closePath();
    },
    (c) => {
      c.strokeStyle = api.color('--good');
      for (const x of [-5, 5]) {
        c.moveTo(x, 8);
        c.lineTo(x, 4);
        c.moveTo(x - 4.5, 4);
        c.lineTo(x, -8);
        c.lineTo(x + 4.5, 4);
        c.closePath();
      }
    },
  ];

  /** A place: its sign, its name, and the loss of a guest who walks there. */
  function drawPlaces(context: CanvasRenderingContext2D, at: Layout, arrived: readonly number[]): void {
    const shares = toShares(chips);
    CORNERS.forEach((corner, i) => {
      const { x, y } = place(corner, at);
      context.beginPath();
      context.arc(x, y, 16, 0, 2 * Math.PI);
      context.fillStyle = api.color('--bg');
      context.fill();
      context.strokeStyle = api.color('--contour');
      context.lineWidth = 2;
      context.stroke();
      context.save();
      context.translate(x, y);
      context.lineWidth = 2;
      context.lineJoin = 'round';
      context.beginPath();
      signs[i]!(context);
      context.stroke();
      context.restore();

      const top = i === 1;
      context.textAlign = top ? 'center' : i === 0 ? 'left' : 'right';
      const textX = top ? x : i === 0 ? Math.max(2, x - 20) : Math.min(at.width - 2, x + 20);
      const textY = top ? 15 : y + 36;
      context.fillStyle = api.color('--ink');
      context.font = `600 16px ${FONT}`;
      const empty = shares[i] === 0;
      const came = phase === 'betting' ? '' : `: ${phase === 'settled' ? percent(card.truth[i]!) : `${arrived[i]} came`}`;
      context.fillText(capital(PLACES[i]!) + came, textX, textY);
      context.font = `400 15px ${FONT}`;
      context.fillStyle = api.color(empty ? '--bad' : '--ink-2');
      context.fillText(`loss: ${showLoss(lossOf(shares[i]!))}`, textX, textY + 19);
    });
  }

  function drawMap(): void {
    const at = layout();
    const context = fitCanvas(map, at.width, at.height);
    map.style.height = `${at.height}px`;
    context.textBaseline = 'alphabetic';
    if (lifted > 0) {
      ground ??= drawGround(at);
      context.globalAlpha = lifted;
      context.drawImage(ground, 0, 0, at.width, at.height);
      context.globalAlpha = 1;
    }
    if (lifted < 1) drawFog(context, at);
    drawCliffs(context, at);

    const ink = api.color('--ink');
    const paper = api.color('--bg');
    const camp = place(pointOf(toShares(chips)), at);
    const arrived = [0, 0, 0];
    const onTheWay: Point[] = [];
    walk?.guests.forEach((guest, n) => {
      const done = (walk!.time - (QUEUE * n) / walk!.guests.length) / WALK;
      if (done >= 1) arrived[guest.place]!++;
      else if (done > 0) {
        const goal = place(CORNERS[guest.place]!, at);
        const eased = done * done * (3 - 2 * done);
        onTheWay.push({ x: camp.x + (goal.x - camp.x) * eased, y: camp.y + (goal.y - camp.y) * eased });
      }
    });
    if (walk) {
      context.strokeStyle = toCss(parseRgb(ink), 0.45);
      context.lineWidth = 2;
      context.setLineDash([2, 6]);
      for (const corner of CORNERS) {
        const goal = place(corner, at);
        context.beginPath();
        context.moveTo(camp.x, camp.y);
        context.lineTo(goal.x, goal.y);
        context.stroke();
      }
      context.setLineDash([]);
    }
    drawPlaces(context, at, arrived);
    for (const { x, y } of onTheWay) {
      context.beginPath();
      context.arc(x, y, 5, 0, 2 * Math.PI);
      context.fillStyle = ink;
      context.fill();
      context.strokeStyle = paper;
      context.lineWidth = 1.5;
      context.stroke();
    }

    if (lifted === 1) {
      const middle = place(pointOf(EVEN), at);
      const flagAt = place(pointOf(card.truth), at);
      context.strokeStyle = ink;
      context.lineWidth = 2.5;
      context.beginPath();
      for (const turn of [-1, 1]) {
        context.moveTo(middle.x - 5, middle.y - 5 * turn);
        context.lineTo(middle.x + 5, middle.y + 5 * turn);
      }
      context.stroke();
      // The words go to the side that is free.
      const free = Math.hypot(camp.x - middle.x, camp.y - middle.y) > 26 && Math.hypot(flagAt.x - middle.x, flagAt.y - middle.y) > 40;
      if (free) {
        context.font = `500 14px ${FONT}`;
        context.textAlign = 'center';
        haloText(context, `even split ${showLoss(NO_IDEA)}`, middle.x, middle.y + (flagAt.y > middle.y ? -12 : 22), ink, paper);
      }
    }

    context.beginPath();
    context.arc(camp.x, camp.y, 10, 0, 2 * Math.PI);
    context.fillStyle = api.color('--blaze');
    context.fill();
    context.strokeStyle = paper;
    context.lineWidth = 3;
    context.stroke();

    if (lifted === 1) {
      const { x, y } = place(pointOf(card.truth), at);
      for (const [color, thick] of [[paper, 6], [ink, 2]] as const) {
        context.strokeStyle = color;
        context.fillStyle = color;
        context.lineWidth = thick;
        context.beginPath();
        context.moveTo(x, y);
        context.lineTo(x, y - 28);
        context.lineTo(x + 16, y - 21);
        context.lineTo(x, y - 14);
        context.stroke();
        context.fill();
      }
    }
    handle.hidden = phase !== 'betting';
    handle.style.left = `${camp.x}px`;
    handle.style.top = `${camp.y}px`;
    const bet = PLACES.map((name, i) => `${chips[i]} on the ${name}`).join(', ');
    map.setAttribute('aria-label', phase === 'settled'
      ? `Loss map of all possible bets. Your marker stands at ${bet}. The flag stands at the lowest loss: ${apportion(card.truth).map((n, i) => `${n} on the ${PLACES[i]}`).join(', ')}.`
      : `Triangle with the lake, the summit and the forest at its corners, under fog. Your marker stands at ${bet}.`);
  }

  /* ---------- The bet ---------- */

  function showBet(): void {
    const shares = toShares(chips);
    sliders.forEach((slider, i) => {
      const loss = showLoss(lossOf(shares[i]!));
      slider.value = String(chips[i]);
      slider.setAttribute('aria-valuetext', `${chips[i]} chips. Loss for each guest who walks there: ${loss}`);
      part(`chips="${i}"`).textContent = `${chips[i]} ${chips[i] === 1 ? 'chip' : 'chips'}`;
      const line = part(`loss="${i}"`);
      line.textContent = `Loss for each guest who walks here: ${loss}`;
      line.toggleAttribute('data-empty', chips[i] === 0);
    });
    drawMap();
  }

  function setStack(i: number, value: number): void {
    if (phase !== 'betting') return;
    chips = moveStack(chips, touched, i, value);
    touched = [...touched.filter((other) => other !== i), i];
    showBet();
  }

  /** Puts the marker under the pointer. */
  function setPoint(event: MouseEvent): void {
    if (phase !== 'betting') return;
    const at = layout();
    const box = map.getBoundingClientRect();
    chips = apportion(nearestShares({ x: (event.clientX - box.left - at.left) / at.side, y: (event.clientY - box.top - PAD.top) / at.side }));
    touched = [];
    showBet();
  }

  sliders.forEach((slider, i) => {
    slider.addEventListener('input', () => setStack(i, Number(slider.value)));
    slider.addEventListener('keydown', (event) => {
      // Browsers disagree on whether Enter in a slider submits its form.
      if (event.key === 'Enter') {
        event.preventDefault();
        if (!event.repeat) placeBet();
        return;
      }
      const up = event.key === 'ArrowRight' || event.key === 'ArrowUp';
      const down = event.key === 'ArrowLeft' || event.key === 'ArrowDown';
      const tens = event.key === 'PageUp' || (event.shiftKey && up) ? 10 : event.key === 'PageDown' || (event.shiftKey && down) ? -10 : 0;
      if (!tens) return;
      event.preventDefault();
      setStack(i, chips[i]! + tens);
    });
  });

  // The handle can be dragged by touch. The rest of the map lets a finger scroll the page, and a tap moves the marker.
  for (const target of [handle, map]) {
    let dragging = false;
    target.addEventListener('pointerdown', (event) => {
      if (phase !== 'betting' || event.button !== 0 || (target === map && event.pointerType !== 'mouse')) return;
      dragging = true;
      target.setPointerCapture(event.pointerId);
      event.preventDefault();
      if (target === map) setPoint(event);
    });
    target.addEventListener('pointermove', (event) => {
      if (dragging) setPoint(event);
    });
    for (const type of ['pointerup', 'pointercancel'] as const) target.addEventListener(type, () => (dragging = false));
  }
  map.addEventListener('click', (event) => {
    if (phase === 'walking') arrive();
    else setPoint(event);
  });

  /* ---------- Playing ---------- */

  const text = (tag: string, words: string, className = '') => Object.assign(document.createElement(tag), { textContent: words, className });

  function button(words: string, main: boolean, act: () => void): HTMLElement {
    const made = text('button', words, main ? 'button' : 'button quiet') as HTMLButtonElement;
    made.type = 'button';
    made.addEventListener('click', act);
    return made;
  }

  const total = () => banked.reduce((a, b) => a + b, 0);

  function showStatus(): void {
    part('count').textContent = `Card ${Math.min(CARDS, round.bets.length + (phase === 'settled' ? 0 : 1))} of ${CARDS}`;
    const now = Math.max(banked[index]!, roundPoints(round.bets));
    part('points').textContent = `${total() - banked[index]! + now} of ${MAX_SCORE} points`;
  }

  function openCard(): void {
    card = round.cards[round.bets.length]!;
    chips = START;
    touched = [];
    phase = 'betting';
    walk = null;
    lifted = 0;
    ground = null;
    part('title').textContent = `Round ${index + 1} of ${ROUNDS.length}: ${TITLES[card.round]}`;
    part('task').textContent = TASKS[card.round];
    part('clue').textContent = card.title;
    PLACES.forEach((_, i) => {
      const slot = part(`evidence="${i}"`);
      if (card.scores) {
        slot.replaceChildren(text('span', `score ${String(card.scores[i]).replace('-', '−')}`, 'score'));
        return;
      }
      const count = card.counts![i]!;
      const dots = text('span', '', 'dots');
      dots.setAttribute('aria-hidden', 'true');
      dots.append(...Array.from({ length: count }, () => document.createElement('i')));
      slot.replaceChildren(...(count ? [dots] : []), text('span', `${count} of ${card.counts!.reduce((a, b) => a + b)}`));
    });
    part<HTMLButtonElement>('bet').textContent = 'Place the bet';
    form.hidden = false;
    sliders.forEach((slider) => (slider.disabled = false));
    debrief.hidden = true;
    showStatus();
    showBet();
  }

  function toTop(): void {
    part('title').focus({ preventScroll: true });
    root.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  function openRound(next: number): void {
    index = next;
    round = { cards: makeRound(ROUNDS[next]!, api.rng), bets: [] };
    openCard();
    toTop();
    api.announce(TASKS[card.round]);
  }

  function placeBet(): void {
    if (phase === 'walking') arrive();
    if (phase !== 'betting') return;
    phase = 'walking';
    walk = { guests: walkers(card, api.rng), time: 0 };
    if (api.reducedMotion) {
      arrive();
      return;
    }
    sliders.forEach((slider) => (slider.disabled = true));
    const { guests } = walk;
    stopLoop = api.loop((seconds) => {
      walk!.time += seconds;
      if (walk!.time >= QUEUE + WALK) {
        arrive();
        return;
      }
      const there = guests.filter((_, n) => walk!.time >= (QUEUE * n) / guests.length + WALK);
      part('bet').textContent = there.length ? `Average loss so far: ${showLoss(lossSoFar(there, chips))}` : 'The guests are leaving';
      drawMap();
    });
  }

  /** All guests are there: settle the card and let the fog lift. */
  function arrive(): void {
    if (phase !== 'walking') return;
    stopLoop();
    stopLoop = () => {};
    phase = 'settled';
    // A tap ends the walk early, and then nobody may be left standing on the way.
    walk!.time = QUEUE + WALK;
    const bet = settle(card, chips);
    round.bets.push(bet);
    showStatus();
    showCard(bet);
    api.announce(`Loss ${showLoss(bet.loss)}, ${bet.points} of 100 points. ${explainBet(card, bet)}`);
    if (api.reducedMotion) {
      lifted = 1;
      drawMap();
      return;
    }
    lifted = 0.01;
    stopLoop = api.loop((seconds) => {
      lifted = Math.min(1, lifted + seconds / LIFT);
      drawMap();
      if (lifted < 1) return;
      stopLoop();
      stopLoop = () => {};
    });
  }

  function openDebrief(label: string, ...content: Node[]): void {
    form.hidden = true;
    debrief.setAttribute('aria-label', label);
    debrief.replaceChildren(...content);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    debrief.scrollIntoView?.({ block: 'nearest', behavior: api.reducedMotion ? 'auto' : 'smooth' });
  }

  /** Four bets on the same card, from the player's own to the two that ignore the clue. */
  function comparison(bet: Bet): HTMLElement {
    const favourite = topOf(card.truth);
    const all: [string, number, string][] = [
      ['Your bet', bet.loss, 'you'],
      ['Flag, the lowest', lowestLoss(card.truth), 'flag'],
      ['Even split', NO_IDEA, ''],
      [`All on the ${PLACES[favourite]}`, Infinity, ''],
    ];
    const bars = document.createElement('dl');
    for (const [name, loss, kind] of all) {
      const line = text('div', '', kind);
      const bar = document.createElement('i');
      bar.style.width = `${Math.min(100, (loss / 2) * 100)}%`;
      bar.toggleAttribute('data-endless', loss > 2);
      const value = text('dd', '');
      value.append(bar, text('span', showLoss(loss)));
      line.append(text('dt', name), value);
      bars.append(line);
    }
    return bars;
  }

  function showCard(bet: Bet): void {
    const last = round.bets.length === CARDS;
    openDebrief(
      'How this card went',
      text('p', `${Number.isFinite(bet.loss) ? `Average loss ${showLoss(bet.loss)}` : 'A loss without limit'}: ${bet.points} of 100 points`, 'title'),
      comparison(bet),
      text('p', explainBet(card, bet)),
      text('p', explainClue(card)),
      last ? button('How the round went', true, closeRound) : button('Next card', true, () => {
        openCard();
        toTop();
        api.announce(`Card ${round.bets.length + 1}: ${card.title}.`);
      }),
    );
  }

  function closeRound(): void {
    const { cards, bets } = round;
    banked[index] = Math.max(banked[index]!, roundPoints(bets));
    played[index] = true;
    showStatus();
    const table = document.createElement('table');
    table.innerHTML = '<thead><tr><th scope="col">Card</th><th scope="col">Loss</th><th scope="col">Lowest</th><th scope="col">Points</th></tr></thead>';
    const body = table.createTBody();
    bets.forEach((bet, i) => {
      const line = body.insertRow();
      line.append(...[String(i + 1), showLoss(bet.loss), showLoss(lowestLoss(cards[i]!.truth)), String(bet.points)].map((words) => text('td', words)));
    });
    const actions = text('div', '', 'link-row');
    // Once all rounds are played, the one with the most points left to win can be played again.
    const over = played.every(Boolean);
    const again = over ? banked.indexOf(Math.min(...banked)) : index;
    actions.append(over ? button('Finish', true, finish) : button('Next round', true, () => openRound(index + 1)));
    if (banked[again]! < 100 * CARDS) {
      actions.append(button(over ? `Play round ${again + 1} again` : 'Play this round again', false, () => openRound(again)));
    }
    openDebrief('How this round went', text('p', `Round ${index + 1} is over`, 'title'), table, ...explainRound(ROUNDS[index]!, cards, bets).map((words) => text('p', words)),
      ...(over ? [text('p', nextStar(total()) + (stars(total()) < 3 ? ' A round played again can only add points.' : ''))] : []), actions);
  }

  function finish(): void {
    const score = total();
    const points = document.createElement('ul');
    points.append(...TAKEAWAYS.map((words) => text('li', words)));
    debrief.replaceChildren(text('p', 'What to take with you', 'title'), points);
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    placeBet();
  });

  const redraw = () => {
    ground = null;
    drawMap();
  };
  const stopTheme = api.onThemeChange(redraw);
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    const { width } = layout();
    if (width === drawnAt) return;
    drawnAt = width;
    redraw();
  });

  openCard();
  drawnAt = layout().width;
  resize.observe(map.parentElement!);
  // Labels are drawn into the canvas, so they have to be drawn again once the font has arrived.
  let open = true;
  void document.fonts?.load(`500 14px ${FONT}`).then(() => {
    if (open) redraw();
  }, () => {});

  return () => {
    open = false;
    stopLoop();
    stopTheme();
    resize.disconnect();
  };
}
