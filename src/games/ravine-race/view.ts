/** Draws Ravine Race and handles its controls. The rules and the maths are in logic.ts. */
import { fitCanvas, haloText } from '../../components/game/canvas';
import type { GameApi } from '../../lib/game';
import {
  BETAS, COURSES, explain, launch, loss, makeNoise, MAX_SCORE, points, rateAt, RATES, show, stars, START, TRIES,
  type Plan, type Run,
} from './logic';

const FONT = '"Atkinson Hyperlegible Next Variable", Verdana, sans-serif';
/** Seconds that a whole run takes on the screen. */
const WATCH = 2.5;
const NAMES = ['Rate at the first step', 'Rate half way', 'Rate at the last step'];
/** The part of the plane that the map shows. */
const VIEW = { left: -12, right: 4, bottom: -6.5, top: 4.5 };

const slider = (name: string, label: string, max: number, value: number) =>
  `<label><span>${label} <output data-out="${name}"></output></span><input type="range" min="0" max="${max}" step="1" value="${value}" data-slider="${name}" /></label>`;

const markup = `
  <div class="status"><p class="title" data-title tabindex="-1"></p><p data-score></p></div>
  <p class="task" data-task></p>
  <div class="board">
    <div class="side">
      <canvas role="img" data-map></canvas>
      <p class="said" data-said></p>
    </div>
    <form data-form>
      ${slider('beta', 'Speed kept', BETAS.length - 1, 0)}
      <canvas role="img" data-plan></canvas>
      ${NAMES.map((name, i) => slider(String(i), name, RATES.length - 1, 3)).join('')}
      <button class="button" data-go>Launch</button>
      <button type="button" class="button" data-next hidden></button>
    </form>
  </div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const map = part<HTMLCanvasElement>('map');
  const chart = part<HTMLCanvasElement>('plan');
  const form = part<HTMLFormElement>('form');
  const go = part<HTMLButtonElement>('go');
  const next = part<HTMLButtonElement>('next');
  const inputs = ['beta', '0', '1', '2'].map((name) => root.querySelector<HTMLInputElement>(`[data-slider="${name}"]`)!);

  const noises = COURSES.map((course) => makeNoise(course, api.rng));
  let index = 0;
  let tries = 0;
  let score = 0;
  let run: Run | null = null;
  /** The frame of the run that is on the screen. */
  let frame = 0;
  let stopWatch = () => {};
  let dragged: number | null = null;

  const course = () => COURSES[index]!;
  const plan = (): Plan => {
    const [beta, a, b, c] = inputs.map((input) => Number(input.value)) as [number, number, number, number];
    return { beta: BETAS[beta]!, rates: [RATES[a]!, RATES[b]!, RATES[c]!] };
  };
  const width = (canvas: HTMLCanvasElement) => Math.max(240, Math.round(canvas.parentElement!.clientWidth));

  function drawMap(): void {
    const w = width(map);
    const unit = w / (VIEW.right - VIEW.left);
    const h = Math.round(unit * (VIEW.top - VIEW.bottom));
    const context = fitCanvas(map, w, h);
    const at = (x: number, y: number): [number, number] => [(x - VIEW.left) * unit, (VIEW.top - y) * unit];
    context.fillStyle = api.color('--bg');
    context.fillRect(0, 0, w, h);
    context.strokeStyle = api.color('--contour');
    context.lineWidth = 1;
    const [fx, fy] = at(0, 0);
    for (const level of [0.5, 4, 12, 25, 50, 90]) {
      context.beginPath();
      // A positive angle turns anticlockwise in the plane, which is negative on a canvas.
      context.ellipse(fx, fy, Math.sqrt(2 * level) * unit, Math.sqrt((2 * level) / course().sharp) * unit, -Math.PI / 9, 0, 2 * Math.PI);
      context.stroke();
    }
    const dot = (x: number, y: number, radius: number, fill: string) => {
      context.beginPath();
      context.arc(...at(x, y), radius, 0, 2 * Math.PI);
      context.fillStyle = fill;
      context.fill();
    };
    if (run) {
      const ink = api.color('--ink-2');
      context.strokeStyle = ink;
      context.lineWidth = 1.5;
      context.beginPath();
      run.frames.slice(0, frame + 1).forEach((balls, i) => {
        const p = at(balls[0]!.x, balls[0]!.y);
        if (i) context.lineTo(...p);
        else context.moveTo(...p);
      });
      context.stroke();
      for (const ball of run.frames[frame]!) dot(ball.x, ball.y, 4, api.color('--blaze'));
    } else dot(START.x, START.y, 6, api.color('--blaze'));
    context.strokeStyle = api.color('--ink');
    context.fillStyle = api.color('--water');
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(fx, fy);
    context.lineTo(fx, fy - 26);
    context.lineTo(fx + 15, fy - 20);
    context.lineTo(fx, fy - 14);
    context.fill();
    context.stroke();
    context.font = `500 14px ${FONT}`;
    context.textAlign = 'left';
    const height = run ? run.heights[frame]! : loss(course(), START);
    haloText(context, `height ${show(height)}, goal ${course().goal}`, 10, h - 10, api.color('--ink'), api.color('--bg'));
    map.setAttribute('aria-label', `Contour map of the valley with a flag at its lowest point. Average height of the balls: ${show(height)}. Goal: ${course().goal}.`);
  }

  /* ---------- The rate curve ---------- */

  const CHART = 150;
  const pointX = (i: number, w: number) => 22 + ((w - 44) * i) / 2;
  const pointY = (level: number) => CHART - 30 - ((CHART - 52) * level) / (RATES.length - 1);

  function drawPlan(): void {
    const w = width(chart);
    const context = fitCanvas(chart, w, CHART);
    const chosen = plan();
    context.fillStyle = api.color('--bg');
    context.fillRect(0, 0, w, CHART);
    const levels = inputs.slice(1).map((input) => Number(input.value));
    context.strokeStyle = api.color('--ink');
    context.lineWidth = 2;
    context.beginPath();
    levels.forEach((level, i) => (i ? context.lineTo(pointX(i, w), pointY(level)) : context.moveTo(pointX(i, w), pointY(level))));
    context.stroke();
    levels.forEach((level, i) => {
      context.beginPath();
      context.arc(pointX(i, w), pointY(level), 10, 0, 2 * Math.PI);
      context.fillStyle = api.color('--blaze');
      context.fill();
    });
    context.font = `400 14px ${FONT}`;
    context.fillStyle = api.color('--ink-2');
    context.textAlign = 'left';
    context.fillText(`first of ${course().steps} steps`, 8, CHART - 8);
    context.textAlign = 'right';
    context.fillText('last', w - 8, CHART - 8);
    // The points are placed by their rank among the rates, so that small rates can still be told apart.
    chart.setAttribute('aria-label', `Learning rate over the run: ${chosen.rates.join(', then ')}. Use the sliders below to change it.`);
  }

  function showPlan(): void {
    const { beta, rates } = plan();
    [beta, ...rates].forEach((value, i) => {
      const name = i === 0 ? 'beta' : String(i - 1);
      root.querySelector(`[data-out="${name}"]`)!.textContent = String(value);
      inputs[i]!.setAttribute('aria-valuetext', String(value));
    });
    drawPlan();
  }

  const redraw = () => {
    drawMap();
    drawPlan();
  };

  function openRound(): void {
    tries = 0;
    run = null;
    frame = 0;
    part('title').textContent = `Map ${index + 1} of ${COURSES.length}: ${course().title.toLowerCase()}`;
    part('task').textContent = course().task;
    part('said').textContent = `Make your plan, then launch. You have ${TRIES} launches.`;
    part('score').textContent = `${score} of ${MAX_SCORE} points`;
    next.hidden = true;
    go.hidden = false;
    go.disabled = false;
    showPlan();
    drawMap();
  }

  function arrive(): void {
    stopWatch();
    stopWatch = () => {};
    const result = run!;
    frame = result.frames.length - 1;
    drawMap();
    const over = result.won || tries === TRIES;
    if (result.won) score += points(tries);
    const after = result.won
      ? ` Won on launch ${tries}: ${points(tries)} points.`
      : over ? ' No launches left on this map.' : ` Launches left: ${TRIES - tries}.`;
    const words = `${explain(course(), plan(), result)}${after}`;
    part('said').textContent = words;
    part('score').textContent = `${score} of ${MAX_SCORE} points`;
    api.announce(words);
    go.disabled = false;
    if (over) {
      go.hidden = true;
      next.hidden = false;
      next.textContent = index === COURSES.length - 1 ? 'Finish' : 'Next map';
      next.focus({ preventScroll: true });
    }
  }

  function start(): void {
    if (go.disabled || go.hidden) return;
    tries++;
    go.disabled = true;
    run = launch(course(), plan(), noises[index]!);
    frame = 0;
    if (api.reducedMotion) return arrive();
    let time = 0;
    stopWatch = api.loop((seconds) => {
      time += seconds;
      const last = run!.frames.length - 1;
      frame = Math.min(last, Math.floor((time / WATCH) * last));
      if (time >= WATCH) arrive();
      else drawMap();
    });
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    start();
  });
  form.addEventListener('input', showPlan);
  next.addEventListener('click', () => {
    if (index < COURSES.length - 1) {
      index++;
      openRound();
      part('title').focus({ preventScroll: true });
      return;
    }
    next.disabled = true;
    part('said').textContent = 'What to take with you: kept speed adds up where slopes agree and cancels where they swing. Large steps travel, and small steps at the end let noise die down.';
    api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
  });

  /** Moves the grabbed point to the rank of rate nearest to the pointer. */
  const drag = (event: PointerEvent) => {
    if (dragged === null) return;
    const y = event.clientY - chart.getBoundingClientRect().top;
    const level = Math.round(((CHART - 30 - y) / (CHART - 52)) * (RATES.length - 1));
    inputs[dragged + 1]!.value = String(Math.max(0, Math.min(RATES.length - 1, level)));
    showPlan();
  };
  chart.addEventListener('pointerdown', (event) => {
    const box = chart.getBoundingClientRect();
    dragged = Math.max(0, Math.min(2, Math.round((2 * (event.clientX - box.left)) / box.width)));
    chart.setPointerCapture?.(event.pointerId);
    drag(event);
  });
  chart.addEventListener('pointermove', drag);
  chart.addEventListener('pointerup', () => (dragged = null));
  chart.addEventListener('pointercancel', () => (dragged = null));

  const stopTheme = api.onThemeChange(redraw);
  let drawnAt = 0;
  const resize = new ResizeObserver(() => {
    const now = width(map) + width(chart);
    if (now === drawnAt) return;
    drawnAt = now;
    redraw();
  });
  openRound();
  resize.observe(root);
  let open = true;
  void document.fonts?.load(`500 14px ${FONT}`).then(() => open && redraw(), () => {});

  return () => {
    open = false;
    stopWatch();
    stopTheme();
    resize.disconnect();
  };
}
