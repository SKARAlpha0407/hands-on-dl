/** Behaviour of the map on the home page: drop a marker, and gradient descent walks it downhill. */
import { pace, profile, SCALE, trail } from './loss-map-draw';
import { clampToMap, descend, describe, FIRST_START, HEIGHT, hollowOf, HOLLOWS, loss, WIDTH, type Point } from './terrain';

const KEPT = 6;

function init(map: HTMLElement, legend: HTMLElement): void {
  const within = <T extends Element>(root: ParentNode, name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const surface = within<HTMLElement>(map, 'surface');
  const drawing = within<SVGSVGElement>(map, 'drawing');
  const now = within<SVGGElement>(map, 'trail');
  const old = within<SVGGElement>(map, 'old');
  const cross = within<SVGGElement>(map, 'cross');
  const say = within<HTMLElement>(legend, 'say');
  const live = within<HTMLElement>(legend, 'live');
  const curve = within<SVGGElement>(legend, 'profile');
  const count = within<SVGTextElement>(legend, 'profile-steps');
  const calm = matchMedia('(prefers-reduced-motion: reduce)');

  let path: Point[] = descend(FIRST_START);
  let aim: Point | null = null;
  let timer = 0;
  const found = new Set<number>();

  /** The part of the map that is on the screen: a narrow screen cuts off both sides. */
  function visible() {
    const { width, height } = surface.getBoundingClientRect();
    const scale = Math.max(width / (WIDTH * SCALE), height / (HEIGHT * SCALE)) * SCALE || 1;
    const [w, h] = [Math.min(WIDTH, width / scale), Math.min(HEIGHT, height / scale)];
    return { left: (WIDTH - w) / 2, top: (HEIGHT - h) / 2, w, h };
  }
  function inView(p: Point): Point {
    const { left, top, w, h } = visible();
    return clampToMap({ x: Math.min(left + w - 0.2, Math.max(left + 0.2, p.x)), y: Math.min(top + h - 0.2, Math.max(top + 0.2, p.y)) });
  }
  const middle = (): Point => ({ x: WIDTH / 2, y: HEIGHT / 2 });
  function toMap(event: MouseEvent): Point {
    const box = surface.getBoundingClientRect();
    const { left, top, w, h } = visible();
    return clampToMap({ x: left + ((event.clientX - box.left) / box.width) * w, y: top + ((event.clientY - box.top) / box.height) * h });
  }

  function finish(): void {
    const hollow = hollowOf(path.at(-1)!);
    if (hollow >= 0) found.add(hollow);
    const all = found.size === HOLLOWS.length;
    const text = `${describe(path)}${hollow >= 0 && all ? ' You have now been in all three.' : ''}`;
    say.textContent = text;
    live.textContent = text;
  }

  function drop(start: Point): void {
    clearTimeout(timer);
    // The walk before this one stays on the map as a faint line, so that the slopes show where they lead.
    const before = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    before.setAttribute('d', `M${path.map((p) => `${(p.x * SCALE).toFixed(1)} ${(p.y * SCALE).toFixed(1)}`).join('L')}`);
    old.append(before);
    while (old.childElementCount > KEPT) old.firstElementChild!.remove();

    path = descend(start);
    const steps = path.length - 1;
    const step = pace(path.length);
    drawing.style.setProperty('--pace', `${step}ms`);
    curve.ownerSVGElement!.style.setProperty('--pace', `${step}ms`);
    now.innerHTML = trail(path);
    curve.innerHTML = profile(path);
    count.textContent = `${steps} ${steps === 1 ? 'step' : 'steps'}`;
    map.querySelector('[data-hint]')?.remove();
    if (calm.matches) return finish();
    say.textContent = `Walking downhill from loss ${loss(start).toFixed(2)}.`;
    timer = window.setTimeout(finish, steps * step + 150);
  }

  function point(p: Point | null): void {
    aim = p;
    cross.toggleAttribute('data-off', !p);
    if (p) cross.setAttribute('transform', `translate(${p.x * SCALE} ${p.y * SCALE})`);
  }

  // From a picture to something that takes keys. The words for it are in the page.
  old.classList.add('old');
  surface.setAttribute('role', 'application');
  surface.setAttribute('aria-roledescription', 'map');
  surface.setAttribute('aria-label', 'Map of a loss surface');
  surface.setAttribute('aria-describedby', 'map-keys');
  surface.tabIndex = 0;

  surface.addEventListener('click', (event) => {
    point(null);
    drop(toMap(event));
  });
  const MOVES: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  surface.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const move = MOVES[event.key];
    if (move) {
      const from = aim ?? middle();
      const far = event.shiftKey ? 1 : 0.25;
      point(aim ? inView({ x: from.x + move[0] * far, y: from.y + move[1] * far }) : from);
      live.textContent = `Loss here ${loss(aim!).toFixed(2)}`;
    } else if (event.key === 'Enter' || event.key === ' ') {
      drop(aim ?? middle());
    } else return;
    event.preventDefault();
  });
  surface.addEventListener('focus', () => { if (surface.matches(':focus-visible')) point(aim ?? middle()); });
  surface.addEventListener('blur', () => point(null));

  within<HTMLButtonElement>(legend, 'random').addEventListener('click', () => {
    const { left, top, w, h } = visible();
    // Not on top of where the last walk began.
    let start = path[0]!;
    for (let i = 0; i < 20 && Math.hypot(start.x - path[0]!.x, start.y - path[0]!.y) < 1.5; i += 1) {
      start = inView({ x: left + Math.random() * w, y: top + Math.random() * h });
    }
    drop(start);
  });
}

const map = document.querySelector<HTMLElement>('[data-loss-map]');
const legend = document.querySelector<HTMLElement>('[data-loss-legend]');
if (map && legend) init(map, legend);
