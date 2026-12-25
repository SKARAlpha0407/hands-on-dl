import type { GameApi } from '../../lib/game';
import { DELTAS, explain, judge, makeRun, MAX_EPOCHS, MAX_PATIENCE, ROUNDS, shapes, stars, type Outcome, type Rules, type Run } from './logic';

const W = 340;
const H = 220;
const TOP = 1.3;
/** Seconds a whole run of 200 epochs takes on screen. */
const FLIGHT = 6;

const x = (epoch: number) => 30 + ((W - 36) * (epoch - 1)) / (MAX_EPOCHS - 1);
const y = (loss: number) => 8 + (H - 34) * (1 - Math.min(TOP, Math.max(0, loss)) / TOP);
const path = (values: readonly number[]) => values.map((v, i) => `${i ? 'L' : 'M'}${x(i + 1).toFixed(1)} ${y(v).toFixed(1)}`).join('');

function chart(name: string): string {
  const grid = [0, 0.5, 1]
    .map((v) => `<line class="grid" x1="30" x2="${W - 6}" y1="${y(v)}" y2="${y(v)}"/><text x="26" y="${y(v) + 5}" text-anchor="end">${v}</text>`)
    .join('');
  const ticks = [1, 50, 100, 150, 200].map((e) => `<text x="${x(e)}" y="${H - 6}" text-anchor="${e === 200 ? 'end' : 'middle'}">${e}</text>`).join('');
  return `<svg data-${name} viewBox="0 0 ${W} ${H}" role="img">${grid}${ticks}<g data-marks></g></svg>`;
}

const markup = `
  <div class="status"><p class="title" data-round></p><p data-total></p></div>
  <p class="task">Watch where the practice run stands still. Then write the rules for the next run, which has the same shape and new noise.</p>
  <div class="charts">
    <figure><figcaption>Practice run: validation loss by epoch</figcaption>${chart('practice')}</figure>
    <figure><figcaption data-caption></figcaption>${chart('flight')}</figure>
  </div>
  <form data-form>
    <label>Patience: <output data-shown></output>
      <input data-patience type="range" min="1" max="${MAX_PATIENCE}" value="3"></label>
    <label>Smallest improvement that counts
      <select data-delta>${DELTAS.map((d) => `<option value="${d}">${d}</option>`).join('')}</select></label>
    <label class="check"><input data-keep type="checkbox"> Keep the best weights</label>
    <button class="button" type="submit" data-launch>Launch</button>
  </form>
  <div class="said" data-said hidden><p data-text></p><button class="button" type="button" data-next></button></div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends Element = HTMLElement>(name: string) => root.querySelector(`[data-${name}]`) as unknown as T;
  const form = part<HTMLFormElement>('form');
  const patience = part<HTMLInputElement>('patience');
  const delta = part<HTMLSelectElement>('delta');
  const keep = part<HTMLInputElement>('keep');
  const launch = part<HTMLButtonElement>('launch');
  const next = part<HTMLButtonElement>('next');
  const said = part('said');
  const list = shapes(api.rng);
  let index = 0;
  let total = 0;
  let run: Run;
  let stop = () => {};
  const life = new AbortController();
  const { signal } = life;

  const draw = (name: string, inner: string, label: string) => {
    const svg = part<SVGSVGElement>(name);
    svg.querySelector('[data-marks]')!.innerHTML = inner;
    svg.setAttribute('aria-label', label);
  };
  const describe = (seen: readonly number[]) =>
    [1, 10, 20, 30, 40, 50, 60, 70, 80, 100, 150, 200]
      .filter((e) => e <= seen.length)
      .map((e) => `epoch ${e}: ${seen[e - 1]!.toFixed(2)}`)
      .join(', ');

  function start(): void {
    const shape = list[index]!;
    const practice = makeRun(shape, api.rng);
    run = makeRun(shape, api.rng);
    part('round').textContent = `Run ${index + 1} of ${ROUNDS}`;
    part('total').textContent = `${total} points`;
    part('caption').textContent = 'Your run: not launched yet';
    draw('practice', `<path class="line" d="${path(practice.seen)}"/>`, `Practice run. ${describe(practice.seen)}`);
    draw('flight', '', 'Your run has not started.');
    said.hidden = true;
    launch.disabled = patience.disabled = delta.disabled = keep.disabled = false;
  }

  function land(rules: Rules, out: Outcome): void {
    total += out.points;
    const kx = x(out.kept);
    const ky = y(run.seen[out.kept - 1]!);
    draw(
      'flight',
      `<path class="truth" d="${path(run.true)}"/><path class="line" d="${path(run.seen.slice(0, out.stopped))}"/>` +
        `<line class="stop" x1="${x(out.stopped)}" x2="${x(out.stopped)}" y1="8" y2="${H - 26}"/><circle class="kept" cx="${kx}" cy="${ky}" r="6"/>` +
        `<text x="${W - 8}" y="22" text-anchor="end">dashed: loss on new data</text>`,
      `Your run stopped at epoch ${out.stopped} and kept the weights of epoch ${out.kept}. ${describe(run.seen.slice(0, out.stopped))}`,
    );
    part('caption').textContent = `Stopped at epoch ${out.stopped}. Weights of epoch ${out.kept} (the dot).`;
    const text = `${out.points} points. ${explain(run, rules, out)} Loss on new data: ${out.loss.toFixed(3)}, lowest possible: ${out.lowest.toFixed(3)}.`;
    part('text').textContent = text;
    part('total').textContent = `${total} points`;
    next.textContent = index + 1 < ROUNDS ? 'Next run' : 'See the result';
    said.hidden = false;
    next.disabled = false;
    next.focus({ preventScroll: true });
    api.announce(text);
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    if (launch.disabled) return;
    launch.disabled = patience.disabled = delta.disabled = keep.disabled = true;
    const rules = { patience: Number(patience.value), delta: Number(delta.value), keepBest: keep.checked };
    const out = judge(run, rules);
    if (api.reducedMotion) return land(rules, out);
    part('caption').textContent = 'Your run: in flight';
    let shown = 1;
    stop = api.loop((seconds) => {
      shown += (seconds * MAX_EPOCHS) / FLIGHT;
      if (shown >= out.stopped) {
        stop();
        land(rules, out);
      } else draw('flight', `<path class="line" d="${path(run.seen.slice(0, Math.ceil(shown)))}"/>`, 'Your run is in flight.');
    });
  }, { signal });

  const show = () => (part('shown').textContent = `${patience.value} epochs`);
  patience.addEventListener('input', show, { signal });
  next.addEventListener('click', () => {
    index++;
    if (index < ROUNDS) {
      start();
      patience.focus({ preventScroll: true });
    } else {
      next.disabled = true;
      api.complete({ score: total, maxScore: 100 * ROUNDS, stars: stars(total) });
    }
  }, { signal });

  show();
  start();
  return () => {
    life.abort();
    stop();
    root.innerHTML = '';
  };
}
