/** Draws Spotlight and handles its controls. The rules and the maths are in logic.ts. */
import type { GameApi } from '../../lib/game';
import { blend, explain, MAX_LENGTH, MAX_SCORE, newGame, offBy, points, ROUNDS, shares, stars, turn, type Arrow } from './logic';

const SIZE = 300;
const MID = SIZE / 2;
const RING = 122;
/** Pixels for an arrow of length 1. */
const UNIT = 100 / MAX_LENGTH;

const at = (angle: number, radius: number): [number, number] => [
  MID + radius * Math.cos((angle * Math.PI) / 180),
  MID - radius * Math.sin((angle * Math.PI) / 180),
];
const percent = (x: number) => `${Math.round(100 * x)}%`;

const markup = `
  <div class="status"><p class="title" data-round></p><p data-total></p></div>
  <p class="task" data-task></p>
  <div class="play">
    <svg data-board viewBox="0 0 ${SIZE} ${SIZE}" role="img"></svg>
    <div>
      <ul data-bars></ul>
      <p data-blend></p>
      <p class="key">Bar: your share of the light. Black mark: the share asked for.</p>
    </div>
  </div>
  <label>Angle: <output data-angle-out></output>
    <input data-angle type="range" min="0" max="359" step="1"></label>
  <label>Length: <output data-length-out></output>
    <input data-length type="range" min="0" max="${MAX_LENGTH}" step="0.1"></label>
  <div class="buttons"><button class="button" type="button" data-lock>Lock the query</button></div>
  <div class="said" data-said hidden><p data-text></p><button class="button" type="button" data-next></button></div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends Element = HTMLElement>(name: string) => root.querySelector(`[data-${name}]`) as unknown as T;
  const board = part<SVGSVGElement>('board');
  const angle = part<HTMLInputElement>('angle');
  const length = part<HTMLInputElement>('length');
  const lock = part<HTMLButtonElement>('lock');
  const next = part<HTMLButtonElement>('next');
  const said = part('said');
  const rounds = newGame(api.rng);
  let index = 0;
  let total = 0;
  let dragging = false;
  const life = new AbortController();
  const { signal } = life;

  const arrow = (): Arrow => ({ angle: Number(angle.value), length: Number(length.value) });

  function draw(): void {
    const { lanterns, target } = rounds[index]!;
    const now = arrow();
    const w = shares(lanterns, now);
    const [x, y] = at(now.angle, now.length * UNIT);
    const lamps = lanterns.map((l, i) => {
      const [lx, ly] = at(l.angle, RING);
      const glow = l.shut ? '' : `<circle class="glow" cx="${lx}" cy="${ly}" r="${8 + 20 * w[i]!}"/>`;
      return `<line class="ray" x1="${MID}" y1="${MID}" x2="${lx}" y2="${ly}"/>${glow}<circle class="${l.shut ? 'shut' : 'lamp'}" cx="${lx}" cy="${ly}" r="13"/><text x="${lx}" y="${ly + 5}">${l.shut ? '×' : l.name}</text>`;
    }).join('');
    const head = `<circle class="tip" cx="${x}" cy="${y}" r="7"/>`;
    board.innerHTML = `<circle class="dial" cx="${MID}" cy="${MID}" r="100"/>${lamps}<line class="arrow" x1="${MID}" y1="${MID}" x2="${x}" y2="${y}"/>${head}`;
    board.setAttribute('aria-label', `Compass. ${lanterns.map((l) => `${l.name} at ${Math.round(l.angle)} degrees${l.shut ? ', shut' : ''}`).join('; ')}. Your arrow is at ${now.angle} degrees.`);
    part('bars').innerHTML = lanterns.map((l, i) =>
      `<li><span class="who">${l.name} holds ${l.value}</span><span class="track" aria-hidden="true"><span class="fill" style="width:${100 * w[i]!}%"></span><span class="mark" style="left:${100 * target[i]!}%"></span></span><span class="num">${l.shut ? 'shut' : `${percent(w[i]!)} of ${percent(target[i]!)}`}</span></li>`).join('');
    part('blend').textContent = `Blended value: ${blend(lanterns, w).toFixed(1)}. Target: ${blend(lanterns, target).toFixed(1)}.`;
    part('angle-out').textContent = `${now.angle} degrees`;
    part('length-out').textContent = now.length.toFixed(1);
  }

  function start(): void {
    const round = rounds[index]!;
    angle.value = String(round.start.angle);
    length.value = String(round.start.length);
    angle.disabled = length.disabled = lock.disabled = false;
    said.hidden = true;
    part('round').textContent = `Lamp room ${index + 1} of ${ROUNDS}`;
    part('total').textContent = `${total} points`;
    part('task').textContent = `${round.hint} Turn and stretch the arrow until each bar meets its mark.`;
    draw();
  }

  function point(event: PointerEvent): void {
    if (!dragging || angle.disabled) return;
    const box = board.getBoundingClientRect();
    const dx = ((event.clientX - box.left) / box.width) * SIZE - MID;
    const dy = MID - ((event.clientY - box.top) / box.height) * SIZE;
    angle.value = String(Math.round(turn((Math.atan2(dy, dx) * 180) / Math.PI)) % 360);
    length.value = String(Math.min(MAX_LENGTH, Math.hypot(dx, dy) / UNIT).toFixed(1));
    draw();
  }

  board.addEventListener('pointerdown', (event) => {
    dragging = true;
    board.setPointerCapture?.(event.pointerId);
    point(event);
  }, { signal });
  board.addEventListener('pointermove', point, { signal });
  for (const type of ['pointerup', 'pointercancel']) board.addEventListener(type, () => (dragging = false), { signal });
  angle.addEventListener('input', draw, { signal });
  length.addEventListener('input', draw, { signal });

  lock.addEventListener('click', () => {
    if (lock.disabled) return;
    angle.disabled = length.disabled = lock.disabled = true;
    const round = rounds[index]!;
    const got = points(round, arrow());
    total += got;
    const text = `${got} points. ${percent(offBy(round, arrow()))} of the light was on the wrong lanterns. ${explain(round, arrow())}`;
    part('text').textContent = text;
    part('total').textContent = `${total} points`;
    next.textContent = index + 1 < ROUNDS ? 'Next room' : 'See the result';
    next.disabled = false;
    said.hidden = false;
    next.focus({ preventScroll: true });
    api.announce(text);
  }, { signal });

  next.addEventListener('click', () => {
    if (next.disabled) return;
    index++;
    if (index < ROUNDS) {
      start();
      angle.focus({ preventScroll: true });
    } else {
      index = ROUNDS - 1;
      next.disabled = true;
      api.complete({ score: total, maxScore: MAX_SCORE, stars: stars(total) });
    }
  }, { signal });

  start();
  return () => {
    life.abort();
    root.innerHTML = '';
  };
}
