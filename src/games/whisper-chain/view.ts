/** Draws Whisper Chain and handles its controls. The rules and the maths are in logic.ts. */
import type { GameApi } from '../../lib/game';
import {
  BAND, BYPASSES, DIAL, explain, LEVELLERS, NEED, newGame, passed, ROUNDS, run, STATIONS, stars, TRIALS, troubles, type Setup,
} from './logic';

const W = 340;
const H = 120;
/** The meters show volumes from 1/64 to 64 on a scale of factors. */
const TOP = 64;
const py = (v: number) => H / 2 - (Math.max(-1, Math.min(1, Math.log(v) / Math.log(TOP)))) * (H / 2 - 4);

function meter(values: number[], label: string): string {
  const bars = values.map((v, k) => {
    const y = py(v);
    const ok = v >= 1 / BAND && v <= BAND;
    const top = Math.min(y, H / 2);
    const height = Math.max(2, Math.abs(y - H / 2));
    // A bar outside the band is hollow as well as red, so colour is not the only sign.
    return `<rect class="${ok ? 'ok' : 'bad'}" x="${8 + k * 16.2}" y="${top.toFixed(1)}" width="12" height="${height.toFixed(1)}"/>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">
    <rect class="band" x="0" y="${py(BAND)}" width="${W}" height="${py(1 / BAND) - py(BAND)}"/>
    <line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}"/>${bars}</svg>`;
}

const size = (v: number) => (v >= 0.01 && v < 1000 ? v.toFixed(2) : v.toExponential(0));

const markup = `
  <div class="status"><p class="title" data-round></p><p data-total></p></div>
  <p data-task></p>
  <p class="head">Whisper, station 1 to ${STATIONS} <output data-upend></output></p>
  <div data-up></div>
  <p class="head">Echo, station ${STATIONS} back to 1 <output data-echoend></output></p>
  <div data-echo></div>
  <p class="key">Bars up are loud, bars down are quiet. The shaded band is usable: 1/${BAND} to ${BAND}.</p>
  <label>Gain dial, shared by all stations: <output data-shown></output>
    <input data-dial type="range" min="${DIAL.min}" max="${DIAL.max}" step="${DIAL.step}"></label>
  <fieldset><legend>Press a station to fit or remove</legend>
    <label><input type="radio" name="whisper-tool" value="level" checked> <span>Leveller (<span data-levleft></span> left)</span></label>
    <label><input type="radio" name="whisper-tool" value="bypass"> <span>Bypass (<span data-byleft></span> left)</span></label>
  </fieldset>
  <div class="stations" data-stations></div>
  <p class="key">L: leveller after the station. B: bypass around it. X: broken station.</p>
  <button class="button" type="button" data-test>Test the line ${TRIALS} times</button>
  <div class="said" data-said hidden><p data-text></p><button class="button" type="button" data-next></button></div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const dial = part<HTMLInputElement>('dial');
  const test = part<HTMLButtonElement>('test');
  const next = part<HTMLButtonElement>('next');
  const said = part('said');
  const grid = part('stations');
  const lines = newGame(api.rng);
  const results: number[] = [];
  let index = 0;
  let levellers = new Set<number>();
  let bypasses = new Set<number>();
  let locked = false;
  const life = new AbortController();
  const { signal } = life;

  const setup = (): Setup => ({ gain: Number(dial.value), levellers, bypasses });
  const total = () => results.reduce((a, b) => a + b, 0);

  grid.innerHTML = Array.from({ length: STATIONS }, (_, k) => `<button type="button" data-k="${k}"></button>`).join('');
  const buttons = [...grid.querySelectorAll('button')];

  function draw(): void {
    const line = lines[index]!;
    const { up, echo } = run(line, setup(), line.sample);
    part('up').innerHTML = meter(up, `Whisper volume at each station. It arrives at ${size(up[STATIONS - 1]!)}.`);
    part('echo').innerHTML = meter(echo, `Echo volume at each station. It arrives at ${size(echo[0]!)}.`);
    part('upend').textContent = `arrives at ${size(up[STATIONS - 1]!)}`;
    part('echoend').textContent = `arrives at ${size(echo[0]!)}`;
    part('shown').textContent = Number(dial.value).toFixed(2);
    part('levleft').textContent = String(LEVELLERS - levellers.size);
    part('byleft').textContent = String(BYPASSES - bypasses.size);
    buttons.forEach((button, k) => {
      const broken = line.broken.includes(k);
      const marks = [broken ? 'X' : '', levellers.has(k) ? 'L' : '', bypasses.has(k) ? 'B' : ''].join('');
      button.textContent = `${k + 1} ${marks}`.trim();
      button.toggleAttribute('data-broken', broken);
      const notes = [broken && 'broken station', levellers.has(k) && 'leveller fitted', bypasses.has(k) && 'bypass fitted'].filter(Boolean);
      button.setAttribute('aria-description', notes.join(', ') || 'healthy, nothing fitted');
      button.disabled = locked;
    });
  }

  function start(): void {
    levellers = new Set();
    bypasses = new Set();
    locked = false;
    dial.value = '1';
    dial.disabled = test.disabled = false;
    said.hidden = true;
    const line = lines[index]!;
    part('round').textContent = `Line ${index + 1} of ${ROUNDS}`;
    part('total').textContent = `${total()} tests passed`;
    part('task').textContent = `${line.broken.length ? `Stations ${line.broken.map((k) => k + 1).join(', ')} are broken. ` : 'No station is broken. '}Keep every station usable in at least ${NEED} of ${TRIALS} tests, each with fresh faults.`;
    draw();
  }

  dial.addEventListener('input', draw, { signal });

  grid.addEventListener('click', (event) => {
    const button = (event.target as Element).closest('button');
    if (!button || locked) return;
    const k = Number(button.dataset.k);
    const level = root.querySelector<HTMLInputElement>('input[value="level"]')!.checked;
    const set = level ? levellers : bypasses;
    const name = level ? 'Leveller' : 'Bypass';
    if (set.has(k)) {
      set.delete(k);
      api.announce(`${name} removed from station ${k + 1}.`);
    } else if (set.size < (level ? LEVELLERS : BYPASSES)) {
      set.add(k);
      api.announce(`${name} fitted at station ${k + 1}.`);
    } else api.announce(`No ${name.toLowerCase()} left. Remove one first.`);
    draw();
  }, { signal });

  test.addEventListener('click', () => {
    if (locked) return;
    locked = true;
    dial.disabled = test.disabled = true;
    const line = lines[index]!;
    const got = passed(line, setup());
    results.push(got);
    const failed = line.trials.map((fault) => troubles(run(line, setup(), fault))[0]).find(Boolean);
    const first = failed ? ` First failure: the ${failed.side} was too ${failed.loud ? 'loud' : 'quiet'} at station ${failed.station + 1}.` : '';
    const text = `${got} of ${TRIALS} tests passed. ${got >= NEED ? 'The line holds.' : 'The line fails.'}${first} ${explain(line, setup())}`;
    draw();
    part('text').textContent = text;
    part('total').textContent = `${total()} tests passed`;
    next.textContent = index + 1 < ROUNDS ? 'Next line' : 'See the result';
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
      dial.focus({ preventScroll: true });
    } else {
      next.disabled = true;
      index = ROUNDS - 1;
      api.complete({ score: total(), maxScore: ROUNDS * TRIALS, stars: stars(results) });
    }
  }, { signal });

  start();
  return () => {
    life.abort();
    root.innerHTML = '';
  };
}
