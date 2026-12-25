/** Draws Comb the Field and handles its controls. The rules are in logic.ts. */
import type { GameApi } from '../../lib/game';
import {
  DIRECTIONS, emptyFields, explain, judge, MAX_SCORE, release, ROUNDS, scatter, SIZE, starsFor, tileAt,
  type Arrow, type Cell, type Field,
} from './logic';

/** Steps of the walk shown in one second. */
const SPEED = 16;
const ARROW = '<svg viewBox="-10 -10 20 20" aria-hidden="true"><path d="M-7 0H5M1-5L7 0L1 5" fill="none" stroke="currentColor" stroke-width="2.5"/></svg>';

const markup = `
  <p class="title" data-title tabindex="-1"></p>
  <p data-task></p>
  <div class="row phases" role="group" aria-label="Which field you are combing" data-phases></div>
  <div class="board" data-board>
    <div class="cells" role="group" aria-label="The field" data-cells></div>
    <svg class="dots" viewBox="0 0 ${SIZE} ${SIZE}" aria-hidden="true" data-dots></svg>
  </div>
  <div class="row brushes" role="group" aria-label="Direction of the comb" data-brushes></div>
  <div class="row">
    <button type="button" class="button" data-go>Release the dots</button>
    <button type="button" class="button quiet" data-next hidden></button>
  </div>
  <p class="said" data-said></p>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const cells = part('cells');
  const board = part('board');
  const dots = root.querySelector<SVGSVGElement>('[data-dots]')!;
  const go = part<HTMLButtonElement>('go');
  const next = part<HTMLButtonElement>('next');
  const said = part('said');

  let index = 0;
  let score = 0;
  let phase = 0;
  let brush: Arrow = 0;
  let fields: Field[] = [];
  let start: Cell[] = [];
  let locked = false;
  let focused = 0;
  let stop = () => {};
  let dragged: Cell | null = null;
  let moved = false;

  const round = () => ROUNDS[index]!;
  const grid = () => round().phases[phase]!.grid;
  const isTarget = (i: number) =>
    round().targets.some((t) => tileAt(grid(), t.x + 0.5, t.y + 0.5) === i);

  const drawCell = (i: number) => {
    const button = cells.children[i] as HTMLButtonElement;
    const arrow = fields[phase]![i] ?? null;
    button.innerHTML = arrow === null ? '' : ARROW;
    if (arrow !== null) button.querySelector('svg')!.style.transform = `rotate(${arrow * 45}deg)`;
    const where = `Row ${Math.floor(i / grid()) + 1}, column ${(i % grid()) + 1}`;
    button.setAttribute('aria-label', `${where}: ${arrow === null ? 'no arrow' : `arrow ${DIRECTIONS[arrow]!.name}`}${isTarget(i) ? ', part of the shape' : ''}`);
  };

  const drawDots = (where: Cell[]) => {
    dots.innerHTML = where.map((d) => `<circle cx="${d.x.toFixed(2)}" cy="${d.y.toFixed(2)}" r="0.06"/>`).join('');
  };

  const drawField = () => {
    const n = grid();
    cells.style.gridTemplate = `repeat(${n}, 1fr) / repeat(${n}, 1fr)`;
    cells.replaceChildren(
      ...Array.from({ length: n * n }, (_, i) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = isTarget(i) ? 'cell target' : 'cell';
        button.dataset.cell = String(i);
        button.tabIndex = i === 0 ? 0 : -1;
        return button;
      }),
    );
    focused = 0;
    for (let i = 0; i < n * n; i++) drawCell(i);
    root.querySelectorAll<HTMLButtonElement>('[data-phase]').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.phase) === phase)));
  };

  const paint = (i: number, arrow: Arrow) => {
    if (locked) return;
    fields[phase]![i] = arrow;
    drawCell(i);
  };

  const pick = (arrow: Arrow) => {
    brush = arrow;
    root.querySelectorAll<HTMLButtonElement>('[data-brush]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.brush === String(arrow))));
  };

  const begin = () => {
    stop();
    locked = false;
    phase = 0;
    fields = emptyFields(round());
    start = scatter(api.rng);
    part('title').textContent = `Round ${index + 1} of ${ROUNDS.length}: ${round().title}`;
    part('task').textContent = round().task;
    const phases = part('phases');
    phases.hidden = round().phases.length < 2;
    phases.innerHTML = round().phases.map((p, k) => `<button type="button" class="button quiet" data-phase="${k}">${p.label}</button>`).join('');
    drawField();
    drawDots(start);
    go.hidden = false;
    next.hidden = true;
    said.textContent = '';
  };

  const finish = (end: Cell[]) => {
    stop();
    const result = judge(round(), end);
    score += result.points;
    said.textContent = `${result.points} points. ${explain(round(), result)}`;
    api.announce(said.textContent);
    next.textContent = index + 1 < ROUNDS.length ? 'Next round' : 'See your result';
    next.hidden = false;
    next.focus({ preventScroll: true });
  };

  go.addEventListener('click', () => {
    if (locked) return;
    locked = true;
    go.hidden = true;
    const frames = release(round(), fields, start, api.rng);
    if (api.reducedMotion) {
      drawDots(frames.at(-1)!);
      finish(frames.at(-1)!);
      return;
    }
    let time = 0;
    stop = api.loop((seconds) => {
      time += seconds * SPEED;
      const frame = Math.min(frames.length - 1, Math.floor(time));
      drawDots(frames[frame]!);
      if (frame === frames.length - 1) finish(frames[frame]!);
    });
  });

  next.addEventListener('click', () => {
    if (index + 1 < ROUNDS.length) {
      index++;
      begin();
      part('title').focus({ preventScroll: true });
    } else {
      next.hidden = true;
      api.complete({ score, maxScore: MAX_SCORE, stars: starsFor(score) });
    }
  });

  const brushes: Arrow[] = [0, 1, 2, 3, 4, 5, 6, 7, null];
  part('brushes').replaceChildren(
    ...brushes.map((arrow) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'button quiet';
      button.dataset.brush = String(arrow);
      button.textContent = arrow === null ? 'Erase' : DIRECTIONS[arrow]!.short;
      button.setAttribute('aria-description', arrow === null ? 'Take an arrow away' : `Comb towards the ${DIRECTIONS[arrow]!.name}, key ${arrow + 1}`);
      button.addEventListener('click', () => pick(arrow));
      return button;
    }),
  );
  pick(brush);

  part('phases').addEventListener('click', (event) => {
    const button = (event.target as Element).closest<HTMLElement>('[data-phase]');
    if (!button) return;
    phase = Number(button.dataset.phase);
    drawField();
  });

  cells.addEventListener('click', (event) => {
    const button = (event.target as Element).closest<HTMLElement>('[data-cell]');
    // The click that ends a drag must not paint over what the drag has combed.
    if (button && !(moved && event.detail > 0)) paint(Number(button.dataset.cell), brush);
    moved = false;
  });

  root.addEventListener('keydown', (event) => {
    if (/^[0-8]$/.test(event.key) && !event.ctrlKey && !event.metaKey) {
      pick(event.key === '0' ? null : Number(event.key) - 1);
      return;
    }
    const button = (event.target as Element).closest<HTMLElement>('[data-cell]');
    const n = grid();
    const step = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, number[]>)[event.key];
    if (!button || !step) return;
    event.preventDefault();
    const x = Math.min(n - 1, Math.max(0, (focused % n) + step[0]!));
    const y = Math.min(n - 1, Math.max(0, Math.floor(focused / n) + step[1]!));
    (cells.children[y * n + x] as HTMLElement).focus();
  });

  cells.addEventListener('focusin', (event) => {
    const i = Number((event.target as HTMLElement).dataset.cell);
    (cells.children[focused] as HTMLElement).tabIndex = -1;
    focused = i;
    (cells.children[i] as HTMLElement).tabIndex = 0;
  });

  /* Dragging combs each cell it crosses, in the direction of the drag. */
  const at = (event: PointerEvent): Cell => {
    const box = board.getBoundingClientRect();
    return { x: ((event.clientX - box.left) / box.width) * SIZE, y: ((event.clientY - box.top) / box.height) * SIZE };
  };
  board.addEventListener('pointerdown', (event) => {
    dragged = at(event);
    moved = false;
  });
  board.addEventListener('pointermove', (event) => {
    if (!dragged) return;
    if (event.pointerType === 'mouse' && event.buttons === 0) {
      dragged = null;
      return;
    }
    const now = at(event);
    const dx = now.x - dragged.x;
    const dy = now.y - dragged.y;
    if (Math.hypot(dx, dy) < 0.45 || dragged.x < 0 || dragged.x >= SIZE || dragged.y < 0 || dragged.y >= SIZE) return;
    moved = true;
    paint(tileAt(grid(), dragged.x, dragged.y), (Math.round(Math.atan2(dy, dx) / (Math.PI / 4)) + 8) % 8);
    dragged = now;
  });
  const lift = () => (dragged = null);
  board.addEventListener('pointerup', lift);
  board.addEventListener('pointercancel', lift);
  board.addEventListener('pointerleave', lift);

  begin();
  return () => stop();
}
