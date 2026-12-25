/** Draws Tension Wire and handles its controls. The rules and the maths are in logic.ts. */
import type { GameApi } from '../../lib/game';
import { error, explain, fit, KNOBS, MAX_SCORE, newGame, PEEKS, points, ROUNDS, stars, testError, type Pin } from './logic';

const W = 340;
const H = 260;
/** Heights from -LIMIT to LIMIT are shown. */
const LIMIT = 2.1;
/** Seconds the test pins take to fall. */
const FALL = 0.9;

const px = (x: number) => 8 + (W - 16) * x;
const py = (y: number) => H / 2 - (Math.max(-LIMIT, Math.min(LIMIT, y)) / LIMIT) * (H / 2 - 8);
const dots = (pins: readonly Pin[], name: string, r: number, drop = 1) =>
  pins.map((p) => `<circle class="${name}" cx="${px(p.x).toFixed(1)}" cy="${(py(p.y) * drop).toFixed(1)}" r="${r}"/>`).join('');
const diamonds = (pins: readonly Pin[]) =>
  pins.map((p) => `<path class="valid" d="M${px(p.x).toFixed(1)} ${(py(p.y) - 5).toFixed(1)}l5 5-5 5-5-5z"/>`).join('');

const markup = `
  <div class="status"><p class="title" data-round></p><p data-total></p></div>
  <p class="task">Set the stiffness so that the wire does well on pins it has not seen.</p>
  <svg data-board viewBox="0 0 ${W} ${H}" role="img"></svg>
  <p class="key">Filled dot: training pin. Diamond: validation pin. Small ring: test pin.</p>
  <label>Tension: <output data-shown></output>
    <input data-knob type="range" min="0" max="${KNOBS}" step="1"></label>
  <p class="ends" aria-hidden="true"><span>floppy</span><span>stiff</span></p>
  <p data-train></p>
  <div class="buttons">
    <button class="button" type="button" data-peek></button>
    <button class="button" type="button" data-lock>Lock the knob</button>
  </div>
  <ul data-peeks></ul>
  <div class="said" data-said hidden><p data-text></p><button class="button" type="button" data-next></button></div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends Element = HTMLElement>(name: string) => root.querySelector(`[data-${name}]`) as unknown as T;
  const board = part<SVGSVGElement>('board');
  const knob = part<HTMLInputElement>('knob');
  const peek = part<HTMLButtonElement>('peek');
  const lock = part<HTMLButtonElement>('lock');
  const next = part<HTMLButtonElement>('next');
  const said = part('said');
  const rounds = newGame(api.rng);
  const scores: number[] = [];
  let index = 0;
  let left = PEEKS;
  let peeking = false;
  let stop = () => {};
  const life = new AbortController();
  const { signal } = life;

  const total = () => scores.reduce((a, b) => a + b, 0);

  function draw(drop = 0): void {
    const round = rounds[index]!;
    const heights = fit(round.train, Number(knob.value));
    const wire = heights.map((y, i) => `${i ? 'L' : 'M'}${px(i / (heights.length - 1)).toFixed(1)} ${py(y).toFixed(1)}`).join('');
    board.innerHTML =
      `<path class="wire" d="${wire}"/>` + dots(round.train, 'train', 4.5) + (peeking ? diamonds(round.valid) : '') + (drop ? dots(round.test, 'test', 3, drop) : '');
    const miss = error(heights, round.train).toFixed(3);
    part('shown').textContent = `${knob.value} of ${KNOBS}`;
    part('train').textContent = `Training error: ${miss}`;
    board.setAttribute('aria-label', `The wire at tension ${knob.value}, with a training error of ${miss}.`);
  }

  function buttons(): void {
    peek.textContent = `Peek at validation pins (${left} left)`;
    peek.disabled = left === 0 || peeking || knob.disabled;
  }

  function start(): void {
    left = PEEKS;
    peeking = false;
    knob.value = '0';
    knob.disabled = lock.disabled = false;
    said.hidden = true;
    part('peeks').innerHTML = '';
    part('round').textContent = `Wire ${index + 1} of ${ROUNDS}`;
    part('total').textContent = `${total()} points`;
    buttons();
    draw();
  }

  function score(): void {
    const round = rounds[index]!;
    const at = Number(knob.value);
    const got = points(round, at);
    scores.push(got);
    draw(1);
    const text = `${got} points. Test error ${testError(round, at).toFixed(3)}. ${explain(round, at)}`;
    part('text').textContent = text;
    part('total').textContent = `${total()} points`;
    next.textContent = index + 1 < ROUNDS ? 'Next wire' : 'See the result';
    next.disabled = false;
    said.hidden = false;
    next.focus({ preventScroll: true });
    api.announce(text);
  }

  knob.addEventListener('input', () => {
    peeking = false;
    buttons();
    draw();
  }, { signal });

  peek.addEventListener('click', () => {
    if (left === 0 || peeking || knob.disabled) return;
    left--;
    peeking = true;
    const round = rounds[index]!;
    const miss = error(fit(round.train, Number(knob.value)), round.valid).toFixed(3);
    const text = `Tension ${knob.value}: validation error ${miss}`;
    part('peeks').insertAdjacentHTML('beforeend', `<li>${text}</li>`);
    buttons();
    draw();
    api.announce(`${text}. ${left} peeks left.`);
    knob.focus({ preventScroll: true });
  }, { signal });

  lock.addEventListener('click', () => {
    if (knob.disabled) return;
    knob.disabled = lock.disabled = true;
    peeking = false;
    buttons();
    if (api.reducedMotion) return score();
    let t = 0;
    stop = api.loop((seconds) => {
      t += seconds / FALL;
      if (t >= 1) {
        stop();
        score();
      } else draw(Math.max(0.02, t * t));
    });
  }, { signal });

  next.addEventListener('click', () => {
    if (next.disabled) return;
    index++;
    if (index < ROUNDS) {
      start();
      knob.focus({ preventScroll: true });
    } else {
      next.disabled = true;
      api.complete({ score: total(), maxScore: MAX_SCORE, stars: stars(scores) });
    }
  }, { signal });

  start();
  return () => {
    life.abort();
    stop();
    root.innerHTML = '';
  };
}
