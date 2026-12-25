import type { GameApi } from '../../lib/game';
import { clamp, explain, play, ROUNDS, stars, start, type Cloud, type Dart, type Result } from './logic';

const markup = `
  <div class="status"><p class="title" data-round></p><p data-total></p></div>
  <p data-brief></p>
  <svg data-map viewBox="-2.4 -2.4 4.8 4.8" tabindex="0" role="application"></svg>
  <p class="key">Darts: dot = clean, cross = mixed, square = gap.</p>
  <div class="picks" role="group" aria-label="Choose a cloud">
    ${Array.from({ length: 10 }, (_, i) => `<button type="button" data-pick="${i}" aria-pressed="false">${i}</button>`).join('')}
  </div>
  <div class="actions">
    <button type="button" class="button" data-size="-0.05">Smaller</button>
    <button type="button" class="button" data-size="0.05">Larger</button>
    <button type="button" class="button" data-throw>Throw darts</button>
  </div>
  <div class="said" data-said hidden><p data-text></p><button type="button" class="button" data-next></button></div>`;

const mark = ({ x, y, fate }: Dart) =>
  fate === 'clean'
    ? `<circle class="clean" cx="${x}" cy="${y}" r="0.03"/>`
    : fate === 'mixed'
      ? `<path class="mixed" d="M${x - 0.035} ${y - 0.035}l0.07 0.07m0 -0.07l-0.07 0.07"/>`
      : `<rect class="gap" x="${x - 0.03}" y="${y - 0.03}" width="0.06" height="0.06"/>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends Element = HTMLElement>(name: string) => root.querySelector(`[data-${name}]`) as unknown as T;
  const map = part<SVGSVGElement>('map');
  const said = part('said');
  const next = part<HTMLButtonElement>('next');
  const throwButton = part<HTMLButtonElement>('throw');
  const picks = [...root.querySelectorAll<HTMLButtonElement>('[data-pick]')];
  const sizers = [...root.querySelectorAll<HTMLButtonElement>('[data-size]')];
  const life = new AbortController();
  const { signal } = life;
  let index = 0;
  let total = 0;
  let clouds: Cloud[] = [];
  let chosen = 0;
  let thrown: Result | null = null;
  let dragging = false;
  let stop = () => {};

  const where = (i: number) => {
    const c = clouds[i]!;
    return `Cloud ${i}: ${c.x.toFixed(1)} across, ${(-c.y).toFixed(1)} up, size ${c.r.toFixed(2)}.`;
  };

  function draw(shown = 0): void {
    const round = ROUNDS[index]!;
    const ring = round.reach < round.target ? `<circle class="reach" r="${round.reach}"/>` : '';
    const order = [...clouds.keys()].sort((a, b) => Number(a === chosen) - Number(b === chosen));
    map.innerHTML =
      `<circle class="target" r="${round.target}"/>${ring}` +
      order
        .map((i) => {
          const c = clouds[i]!;
          return `<g class="cloud${i === chosen ? ' chosen' : ''}" data-cloud="${i}"><circle cx="${c.x}" cy="${c.y}" r="${c.r}"/><text x="${c.x}" y="${c.y + 0.09}" font-size="0.26">${i}</text></g>`;
        })
        .join('') +
      (thrown ? thrown.darts.slice(0, shown).map(mark).join('') : '');
    map.setAttribute('aria-label', `Map with ten clouds. ${where(chosen)}`);
    picks.forEach((button, i) => button.setAttribute('aria-pressed', String(i === chosen)));
  }

  function change(edit: Partial<Cloud>, say = true): void {
    if (thrown) return;
    clouds[chosen] = clamp({ ...clouds[chosen]!, ...edit }, ROUNDS[index]!);
    draw();
    if (say) api.announce(where(chosen));
  }

  function begin(): void {
    const round = ROUNDS[index]!;
    clouds = start();
    chosen = 0;
    thrown = null;
    part('round').textContent = `Round ${index + 1} of ${ROUNDS.length}: ${round.name}`;
    part('total').textContent = `${total} points`;
    part('brief').textContent = round.brief;
    said.hidden = true;
    for (const b of [throwButton, ...sizers]) b.disabled = false;
    draw();
  }

  function finish(result: Result): void {
    total += result.points;
    draw(result.darts.length);
    const text = explain(result);
    part('text').textContent = text;
    part('total').textContent = `${total} points`;
    next.textContent = index + 1 < ROUNDS.length ? 'Next round' : 'See the result';
    next.disabled = false;
    said.hidden = false;
    next.focus({ preventScroll: true });
    api.announce(text);
  }

  /** Pointer position in map units. */
  const at = (event: PointerEvent) => new DOMPoint(event.clientX, event.clientY).matrixTransform(map.getScreenCTM()!.inverse());

  map.addEventListener('pointerdown', (event) => {
    const hit = (event.target as Element).closest('[data-cloud]');
    if (!hit || thrown) return;
    chosen = Number(hit.getAttribute('data-cloud'));
    dragging = true;
    map.setPointerCapture(event.pointerId);
    draw();
  }, { signal });
  map.addEventListener('pointermove', (event) => {
    if (!dragging) return;
    const { x, y } = at(event);
    change({ x, y }, false);
  }, { signal });
  const drop = () => {
    if (dragging) api.announce(where(chosen));
    dragging = false;
  };
  map.addEventListener('pointerup', drop, { signal });
  map.addEventListener('pointercancel', drop, { signal });

  root.addEventListener('keydown', (event) => {
    if (thrown || event.ctrlKey || event.metaKey || event.altKey) return;
    if (/^[0-9]$/.test(event.key)) {
      chosen = Number(event.key);
      draw();
      return api.announce(where(chosen));
    }
    if (event.target !== map) return;
    const c = clouds[chosen]!;
    const moves: Record<string, Partial<Cloud>> = {
      ArrowLeft: { x: c.x - 0.1 }, ArrowRight: { x: c.x + 0.1 }, ArrowUp: { y: c.y - 0.1 }, ArrowDown: { y: c.y + 0.1 },
      '+': { r: c.r + 0.05 }, '=': { r: c.r + 0.05 }, '-': { r: c.r - 0.05 },
    };
    const edit = moves[event.key];
    if (!edit) return;
    event.preventDefault();
    change(edit);
  }, { signal });

  for (const button of picks)
    button.addEventListener('click', () => {
      chosen = Number(button.dataset.pick);
      draw(thrown ? thrown.darts.length : 0);
      api.announce(where(chosen));
    }, { signal });
  for (const button of sizers)
    button.addEventListener('click', () => change({ r: clouds[chosen]!.r + Number(button.dataset.size) }), { signal });

  throwButton.addEventListener('click', () => {
    if (thrown) return;
    const result = play(ROUNDS[index]!, clouds, api.rng);
    thrown = result;
    for (const b of [throwButton, ...sizers]) b.disabled = true;
    if (api.reducedMotion) return finish(result);
    let shown = 0;
    stop = api.loop((seconds) => {
      shown += seconds * 200;
      if (shown >= result.darts.length) {
        stop();
        finish(result);
      } else draw(Math.floor(shown));
    });
  }, { signal });

  next.addEventListener('click', () => {
    index++;
    if (index < ROUNDS.length) {
      begin();
      map.focus({ preventScroll: true });
    } else {
      index--;
      next.disabled = true;
      api.complete({ score: total, maxScore: 100 * ROUNDS.length, stars: stars(total) });
    }
  }, { signal });

  begin();
  return () => {
    life.abort();
    stop();
    root.innerHTML = '';
  };
}
