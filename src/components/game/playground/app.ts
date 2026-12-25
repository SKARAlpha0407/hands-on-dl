/** Behaviour of the playground page. The markup is in src/pages/playground.astro. */
import type { ActivationName, DatasetName, OptimizerName, PenaltyName } from '../../../lib/nn';
import { EXTENT, makePoints, seeded } from '../../../lib/nn';
import { announcer, colorReader, frameLoop, prefersReducedMotion, watchTheme, watchVisible } from '../../../lib/game';
import { fitCanvas } from '../canvas';
import { FEATURES, formatConfig, holdsConfig, MAX_LAYERS, MAX_NEURONS, parseConfig, type Config } from './config';
import { drawChart, drawMap, drawThumb, mapFrame, momentAt, paintPoints, readPalette, shrink, toScale, type Palette } from './draw';
import { EXPERIMENTS } from './experiments';
import { sampleAt, Session, type Moment, type Response } from './session';
import { decimals, describeChance, describeNeuron, describeTraining } from './words';

const EPOCHS_PER_SECOND = 20;
/** Training stops here by itself, so a forgotten tab does not drain a battery. Run goes on from there. */
const REST = 2000;
/** Samples along one side of the big map. Every third one is used for the small maps. */
const SIZE = 61;
const THUMB = 48;

export function initPlayground(host: HTMLElement): () => void {
  const part = <T extends HTMLElement = HTMLElement>(name: string) => host.querySelector<T>(`[data-${name}]`)!;
  const cleanup = new AbortController();
  const { signal } = cleanup;
  const listen = (target: EventTarget, type: string, fn: (event: Event) => void) => target.addEventListener(type, fn, { signal });
  const say = announcer(part('live'));
  const color = colorReader(host);

  const map = part<HTMLCanvasElement>('map');
  const chart = part<HTMLCanvasElement>('chart');
  const net = part('net');
  const wires = net.querySelector('svg')!;

  let config = parseConfig(location.hash);
  const seeds = { data: 1, weights: 1 };
  let session = new Session(config, seeds);
  let palette: Palette = readPalette(color);
  let response: Response;
  /** The neuron shown on the big map instead of the whole network. */
  let chosen: { layer: number; neuron: number } | null = null;
  let probe: { x1: number; x2: number } | null = null;
  let pointed: Moment | null = null;
  let running = false;
  let visible = true;

  /* ---------- Drawing ---------- */

  const widthOf = (canvas: HTMLCanvasElement) => Math.max(200, Math.floor(canvas.parentElement!.clientWidth));

  function mapField(): Float64Array {
    if (!chosen) return response.chance.map((chance) => 2 * chance - 1);
    const width = config.hidden[chosen.layer]!;
    const answers = response.layers[chosen.layer]!;
    return toScale(Float64Array.from({ length: SIZE * SIZE }, (_, i) => answers[i * width + chosen!.neuron]!), config.activation);
  }

  function drawBigMap(): void {
    drawMap(map, widthOf(map), palette, {
      field: mapField(), size: SIZE, train: session.train, test: part<HTMLInputElement>('show-test').checked ? session.test : null, probe,
    });
  }

  function drawLoss(): void {
    drawChart(chart, widthOf(chart), palette, session.history, pointed);
    const shown = pointed ?? session.now;
    part('train-loss').textContent = decimals(shown.train);
    part('test-loss').textContent = decimals(shown.test);
    const first = session.history[0]!;
    chart.setAttribute('aria-label', `Loss chart. Training loss went from ${decimals(first.train)} to ${decimals(session.now.train)}, test loss from ${decimals(first.test)} to ${decimals(session.now.test)}, in ${session.epoch} epochs.`);
  }

  function drawNeurons(): void {
    for (const canvas of net.querySelectorAll<HTMLCanvasElement>('canvas[data-neuron]')) {
      const [layer, neuron] = canvas.dataset.neuron!.split('.').map(Number) as [number, number];
      const width = config.hidden[layer]!;
      const answers = response.layers[layer]!;
      const own = shrink(Float64Array.from({ length: SIZE * SIZE }, (_, i) => answers[i * width + neuron]!), SIZE, 3);
      drawThumb(canvas, THUMB, palette, toScale(own.field, config.activation), own.size);
    }
    const whole = shrink(response.chance.map((chance) => 2 * chance - 1), SIZE, 3);
    drawThumb(net.querySelector<HTMLCanvasElement>('canvas[data-output]')!, THUMB, palette, whole.field, whole.size);
    for (const path of wires.querySelectorAll('path')) {
      const [layer, from, to] = path.dataset.wire!.split('.').map(Number) as [number, number, number];
      const own = session.network.layers[layer]!;
      const weight = own.weights.value[to * own.inputs + from]!;
      path.style.strokeWidth = String(Math.min(7, 0.75 + 2 * Math.abs(weight)));
      path.classList.toggle('minus', weight < 0);
    }
  }

  /** Numbers and pictures that change while the network learns. */
  function refresh(): void {
    response = session.response(SIZE);
    drawBigMap();
    drawLoss();
    drawNeurons();
    part('epoch').textContent = session.epoch.toLocaleString('en');
    part('reading').textContent = describeTraining(session);
    showProbe(false);
    if (chosen) part('neuron-sum').textContent = describeNeuron(session, config, chosen.layer, chosen.neuron);
  }

  function drawFeatures(): void {
    const n = 21;
    for (const canvas of net.querySelectorAll<HTMLCanvasElement>('canvas[data-feature]')) {
      const feature = FEATURES.find((each) => each.value === canvas.dataset.feature)!;
      const field = Float64Array.from({ length: n * n }, (_, i) => feature.of(sampleAt(i % n, n), -sampleAt(Math.floor(i / n), n)));
      drawThumb(canvas, THUMB, palette, toScale(field, 'linear'), n);
    }
  }

  function drawDatasets(): void {
    for (const canvas of host.querySelectorAll<HTMLCanvasElement>('canvas[data-dataset]')) {
      const side = 56;
      const context = fitCanvas(canvas, side, side);
      const points = makePoints(canvas.dataset.dataset as DatasetName, 60, 0, seeded(4));
      paintPoints(context, points, palette, (a, b) => [side / 2 + (a * side) / (2 * EXTENT + 0.3), side / 2 - (b * side) / (2 * EXTENT + 0.3)], 2.2);
    }
  }

  /* ---------- The network diagram ---------- */

  const el = <K extends keyof HTMLElementTagNameMap>(tag: K, className: string, attributes: Record<string, string>, ...children: (Node | string)[]): HTMLElementTagNameMap[K] => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    node.append(...children);
    return node;
  };
  const thumb = (name: string, value: string) =>
    el('canvas', '', { [name]: value, width: String(THUMB), height: String(THUMB), 'aria-hidden': 'true' });
  /** A small square button whose sign is drawn, so its name is given separately. `key` finds it again after a redraw. */
  const signButton = (key: string, sign: '+' | '−', name: string, disabled: boolean, act: () => void) => {
    const button = el('button', 'sign', { type: 'button', 'data-key': key, 'aria-label': name }, sign);
    button.disabled = disabled;
    button.addEventListener('click', act);
    return button;
  };

  function buildNet(): void {
    const focused = (document.activeElement as HTMLElement | null)?.dataset?.key;

    const features = part('features');
    features.replaceChildren(...FEATURES.map((feature) => {
      const on = config.features.includes(feature.value);
      const input = el('input', '', { type: 'checkbox', 'data-key': feature.value, 'aria-label': feature.spoken });
      input.checked = on;
      // The network needs at least one input, so the last one cannot be switched off.
      input.disabled = on && config.features.length === 1;
      input.addEventListener('change', () => {
        const features = FEATURES.map((each) => each.value).filter((name) => (name === feature.value ? input.checked : config.features.includes(name)));
        rebuild({ features });
      });
      return el('label', 'feature', {}, input, thumb('data-feature', feature.value), el('span', '', {}, feature.label));
    }));

    for (const old of net.querySelectorAll('.count, .neurons')) old.remove();
    net.style.setProperty('--layers', String(config.hidden.length));
    config.hidden.forEach((count, layer) => {
      const name = `layer ${layer + 1}`;
      const change = (by: number) => rebuild({ hidden: config.hidden.map((n, i) => (i === layer ? n + by : n)) });
      const controls = el('div', 'count', { style: `--layer: ${layer}` },
        el('p', 'layer-name', {}, `Layer ${layer + 1}`),
        signButton(`less${layer}`, '−', `Remove a neuron from ${name}`, count === 1, () => change(-1)),
        el('span', '', {}, String(count)),
        signButton(`more${layer}`, '+', `Add a neuron to ${name}`, count === MAX_NEURONS, () => change(1)));
      const neurons = Array.from({ length: count }, (_, neuron) => {
        const button = el('button', 'neuron', {
          type: 'button', 'data-key': `n${layer}.${neuron}`, 'aria-pressed': 'false', 'aria-label': `Neuron ${neuron + 1} in ${name}: show it on the map`,
        }, thumb('data-neuron', `${layer}.${neuron}`));
        button.addEventListener('click', () => choose(chosen?.layer === layer && chosen.neuron === neuron ? null : { layer, neuron }));
        return button;
      });
      part('inputs').before(controls);
      part('output-node').before(el('div', 'neurons', {
        role: 'group', style: `--layer: ${layer}`, 'aria-label': `Layer ${layer + 1}, ${count} ${count === 1 ? 'neuron' : 'neurons'}`,
      }, ...neurons));
    });
    part<HTMLButtonElement>('less-layers').disabled = config.hidden.length === 0;
    part<HTMLButtonElement>('more-layers').disabled = config.hidden.length === MAX_LAYERS;
    part('layer-count').textContent = config.hidden.length === 0 ? 'No hidden layers' : `${config.hidden.length} hidden ${config.hidden.length === 1 ? 'layer' : 'layers'}`;

    if (focused) {
      const again = net.querySelector<HTMLButtonElement | HTMLInputElement>(`[data-key="${CSS.escape(focused)}"]`);
      // A button that has just reached its limit is switched off, so its neighbour takes over the focus.
      const twin = again?.disabled ? again.parentElement?.querySelector<HTMLElement>('button:not(:disabled)') : again;
      (twin ?? net.querySelector<HTMLElement>('button:not(:disabled)'))?.focus({ preventScroll: true });
    }
    drawFeatures();
    drawWires();
  }

  /** One curve per weight, from every active input to every neuron of the next layer. */
  function drawWires(): void {
    const frame = net.getBoundingClientRect();
    const boxes = (selector: string, within: ParentNode = net) => [...within.querySelectorAll(selector)].map((node) => node.getBoundingClientRect());
    const columns = [
      boxes('.feature:has(:checked) canvas'),
      ...[...net.querySelectorAll('.neurons')].map((layer) => boxes('.neuron', layer)),
      boxes('canvas[data-output]'),
    ];
    const sideways = getComputedStyle(net).getPropertyValue('--flow').trim() === 'row';
    wires.setAttribute('viewBox', `0 0 ${frame.width} ${frame.height}`);
    const paths: SVGPathElement[] = [];
    for (let layer = 0; layer < columns.length - 1; layer++) {
      columns[layer + 1]!.forEach((to, t) => columns[layer]!.forEach((from, f) => {
        const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        const [x1, y1, x2, y2] = sideways
          ? [from.right, from.top + from.height / 2, to.left, to.top + to.height / 2]
          : [from.left + from.width / 2, from.bottom, to.left + to.width / 2, to.top];
        const [ax, ay, bx, by] = [x1 - frame.left, y1 - frame.top, x2 - frame.left, y2 - frame.top].map((v) => Math.round(v * 10) / 10) as [number, number, number, number];
        path.setAttribute('d', sideways
          ? `M${ax} ${ay}C${(ax + bx) / 2} ${ay} ${(ax + bx) / 2} ${by} ${bx} ${by}`
          : `M${ax} ${ay}C${ax} ${(ay + by) / 2} ${bx} ${(ay + by) / 2} ${bx} ${by}`);
        path.dataset.wire = `${layer}.${f}.${t}`;
        paths.push(path);
      }));
    }
    wires.replaceChildren(...paths);
  }

  function choose(next: typeof chosen): void {
    chosen = next;
    for (const button of net.querySelectorAll<HTMLElement>('.neuron')) {
      button.setAttribute('aria-pressed', String(next !== null && button.dataset.key === `n${next.layer}.${next.neuron}`));
    }
    part('neuron').hidden = next === null;
    part('map-title').textContent = next ? `Neuron ${next.neuron + 1} in layer ${next.layer + 1}` : 'What the network answers';
    part('shoreline').hidden = next !== null;
    map.setAttribute('aria-label', next
      ? `Map of what neuron ${next.neuron + 1} in layer ${next.layer + 1} answers. Arrow keys move a marker.`
      : 'Map of what the network answers. Arrow keys move a marker that reads out the answer.');
    refresh();
  }

  /* ---------- Settings ---------- */

  const field = <T extends HTMLInputElement | HTMLSelectElement>(name: string) => host.querySelector<T>(`[name="${name}"]`)!;

  /** Makes the controls match the settings. */
  function showSettings(): void {
    for (const input of host.querySelectorAll<HTMLInputElement>('[name="data"]')) input.checked = input.value === config.data;
    field('noise').value = String(config.noise);
    part('noise-value').textContent = config.noise === 0 ? 'none' : config.noise.toFixed(2);
    for (const [name, value] of Object.entries({ activation: config.activation, optimizer: config.optimizer, rate: config.rate, penalty: config.penalty, strength: config.strength })) field(name).value = String(value);
    field<HTMLSelectElement>('strength').disabled = config.penalty === 'none';
  }

  let addressTimer = 0;
  function saveAddress(): void {
    clearTimeout(addressTimer);
    addressTimer = window.setTimeout(() => history.replaceState(history.state, '', `#${formatConfig(config)}`), 250);
  }

  /** Changes that need a new network, or new points, start the training again. */
  function rebuild(changes: Partial<Config>): void {
    config = { ...config, ...changes };
    if (chosen && !(chosen.neuron < (config.hidden[chosen.layer] ?? 0))) chosen = null;
    restart();
    buildNet();
    showSettings();
    choose(chosen);
    saveAddress();
  }

  function restart(): void {
    session = new Session(config, seeds);
    pointed = null;
  }

  /** Changes to how it learns take effect at once, in the middle of training. */
  function retune(changes: Partial<Config>): void {
    config = { ...config, ...changes };
    session.retune(config);
    showSettings();
    saveAddress();
  }

  listen(host, 'change', ({ target }) => {
    if (!(target instanceof HTMLInputElement || target instanceof HTMLSelectElement)) return;
    const { name, value } = target;
    if (name === 'data') rebuild({ data: value as DatasetName });
    else if (name === 'activation') rebuild({ activation: value as ActivationName });
    else if (name === 'optimizer') retune({ optimizer: value as OptimizerName });
    else if (name === 'rate') retune({ rate: Number(value) });
    else if (name === 'penalty') retune({ penalty: value as PenaltyName });
    else if (name === 'strength') retune({ strength: Number(value) });
    else if (target === part('show-test')) drawBigMap();
  });
  listen(field('noise'), 'input', () => rebuild({ noise: Number(field('noise').value) }));
  listen(part('less-layers'), 'click', () => rebuild({ hidden: config.hidden.slice(0, -1) }));
  listen(part('more-layers'), 'click', () => rebuild({ hidden: [...config.hidden, config.hidden.at(-1) ?? 4] }));
  listen(part('new-points'), 'click', () => {
    seeds.data++;
    rebuild({});
    say('New points.');
  });
  listen(part('whole'), 'click', () => {
    const key = chosen && `n${chosen.layer}.${chosen.neuron}`;
    choose(null);
    net.querySelector<HTMLElement>(`[data-key="${key}"]`)?.focus({ preventScroll: true });
  });

  /* ---------- Running ---------- */

  let owed = 0;
  let sinceDraw = 0;
  let sinceWords = 0;
  const loop = frameLoop((seconds) => {
    owed += seconds * EPOCHS_PER_SECOND;
    sinceDraw += seconds;
    sinceWords += seconds;
    const epochs = Math.min(Math.floor(owed), REST - (session.epoch % REST));
    if (epochs < 1) return;
    owed -= epochs;
    session.learn(epochs);
    const stop = session.broken || session.epoch % REST === 0;
    if (stop || !prefersReducedMotion() || sinceDraw > 0.5) {
      sinceDraw = 0;
      refresh();
    }
    if (stop) setRunning(false);
    else if (sinceWords > 15) {
      sinceWords = 0;
      say(describeTraining(session));
    }
  });
  loop.hold(true);

  function setRunning(on: boolean): void {
    if (on && session.broken) {
      say(describeTraining(session));
      return;
    }
    running = on;
    owed = sinceWords = 0;
    loop.hold(!running || !visible);
    const button = part('run');
    button.textContent = on ? 'Pause' : session.epoch ? 'Go on' : 'Run';
    if (!on) refresh();
    say(on ? 'Training.' : describeTraining(session));
  }
  listen(part('run'), 'click', () => setRunning(!running));
  listen(part('step'), 'click', () => {
    if (running) setRunning(false);
    session.learn(1);
    refresh();
    part('run').textContent = 'Go on';
    say(describeTraining(session));
  });
  listen(part('reset'), 'click', () => {
    if (running) setRunning(false);
    seeds.weights++;
    restart();
    refresh();
    part('run').textContent = 'Run';
    say(`New random weights. ${describeTraining(session)}`);
  });
  const unwatch = watchVisible(host, (now) => {
    visible = now;
    loop.hold(!running || !visible);
  });

  /* ---------- Looking at one place ---------- */

  function showProbe(speak: boolean): void {
    if (!probe) return;
    const text = chosen
      ? `At x₁ = ${decimals(probe.x1, 1)}, x₂ = ${decimals(probe.x2, 1)}: ${neuronAnswer(probe.x1, probe.x2)}`
      : describeChance(probe.x1, probe.x2, session.chanceAt(probe.x1, probe.x2));
    part('probe').textContent = text;
    if (speak) say(text);
  }
  function neuronAnswer(x1: number, x2: number): string {
    session.chanceAt(x1, x2); // A forward pass for this one place leaves every neuron's answer behind.
    return `this neuron answers ${decimals(session.network.layers[chosen!.layer]!.activity[chosen!.neuron]!)}`;
  }
  function moveProbe(x1: number, x2: number, speak: boolean): void {
    const fit = (v: number) => Math.min(EXTENT, Math.max(-EXTENT, Math.round(v * 10) / 10));
    probe = { x1: fit(x1), x2: fit(x2) };
    showProbe(speak);
    drawBigMap();
  }
  const pointAt = (event: Event) => {
    const { clientX, clientY } = event as PointerEvent;
    const box = map.getBoundingClientRect();
    const [x1, x2] = mapFrame(box.width).unplace(clientX - box.left, clientY - box.top);
    moveProbe(x1, x2, false);
  };
  listen(map, 'pointerdown', pointAt);
  listen(map, 'pointermove', (event) => {
    if ((event as PointerEvent).pointerType === 'mouse') pointAt(event);
  });
  listen(map, 'keydown', (event) => {
    const { key, shiftKey } = event as KeyboardEvent;
    const by = shiftKey ? 0.5 : 0.1;
    const move = ({ ArrowLeft: [-by, 0], ArrowRight: [by, 0], ArrowUp: [0, by], ArrowDown: [0, -by] } as Record<string, [number, number]>)[key];
    if (!move) return;
    event.preventDefault();
    const from = probe ?? { x1: 0, x2: 0 };
    moveProbe(from.x1 + move[0], from.x2 + move[1], true);
  });
  listen(chart, 'pointermove', (event) => {
    pointed = momentAt(session.history, widthOf(chart), (event as PointerEvent).offsetX);
    drawLoss();
  });
  listen(chart, 'pointerleave', () => {
    pointed = null;
    drawLoss();
  });

  /* ---------- Experiments and the address ---------- */

  function load(next: Config): void {
    if (running) setRunning(false);
    config = next;
    seeds.data = seeds.weights = 1;
    chosen = null;
    restart();
    buildNet();
    showSettings();
    choose(null);
    part('run').textContent = 'Run';
  }

  function openExperiment(id: string): void {
    const experiment = EXPERIMENTS.find((each) => each.id === id)!;
    load({ ...experiment.config });
    saveAddress();
    part('note-title').textContent = experiment.title;
    part('note-before').textContent = experiment.before;
    part('note-after').textContent = experiment.after;
    part<HTMLDetailsElement>('note-answer').open = false;
    part('note').hidden = false;
    part('note').focus({ preventScroll: true });
    host.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  }
  for (const button of document.querySelectorAll<HTMLElement>('[data-experiment]')) listen(button, 'click', () => openExperiment(button.dataset.experiment!));
  listen(part('note-close'), 'click', () => {
    part('note').hidden = true;
    part('run').focus();
  });
  listen(window, 'hashchange', () => {
    if (holdsConfig(location.hash)) load(parseConfig(location.hash));
    // A jump inside the page. The training goes on, and the address gets its setup back for a reload.
    else saveAddress();
  });

  /* ---------- Size and theme ---------- */

  const stopTheme = watchTheme(() => {
    palette = readPalette(color);
    drawDatasets();
    drawFeatures();
    refresh();
  });
  let lastWidth = 0;
  const resize = new ResizeObserver(() => {
    if (host.clientWidth === lastWidth) return;
    lastWidth = host.clientWidth;
    drawWires();
    refresh();
  });

  buildNet();
  showSettings();
  drawDatasets();
  choose(null);
  resize.observe(host);
  void document.fonts?.ready.then(() => {
    if (signal.aborted) return;
    drawWires();
    refresh();
  });

  return () => {
    cleanup.abort();
    clearTimeout(addressTimer);
    loop.stop();
    unwatch();
    stopTheme();
    resize.disconnect();
  };
}

