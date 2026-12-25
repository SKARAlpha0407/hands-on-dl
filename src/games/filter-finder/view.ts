import type { GameApi } from '../../lib/game';
import { MAX_SCORE, OUT, SIZE, featureMap, judge, newGame, stars, type Verdict, type Weight } from './logic';

const SIGN = { '-1': '−', '0': '0', '1': '+' } as const;
const WORD = { '-1': 'negative', '0': 'zero', '1': 'positive' } as const;

const cells = (count: number) => '<i></i>'.repeat(count);
const picture = (ink: readonly number[]) => `<span class="mini" aria-hidden="true">${ink.map((v) => `<i${v ? ' data-ink' : ''}></i>`).join('')}</span>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  const game = newGame(api.rng);
  const verdicts: Verdict[] = [];
  let index = 0;
  let locked = false;
  let filter: Weight[] = new Array<Weight>(9).fill(0);

  root.innerHTML = `
    <p class="head" data-head></p>
    <div class="cards" data-cards></div>
    <div class="board">
      <div class="paint">
        <p id="ff-filter">Your filter</p>
        <div class="filter" role="group" aria-labelledby="ff-filter">${Array.from({ length: 9 }, (_, i) => `<button type="button" data-cell="${i}"></button>`).join('')}</div>
        <p class="count" data-count></p>
        <button type="button" class="go" data-go></button>
        <p class="said" data-said></p>
      </div>
      <figure><div class="scene" role="img" data-scene>${cells(SIZE * SIZE)}</div><figcaption>Scene: ringed cells are the centres of places that glow</figcaption></figure>
      <figure><div class="map" role="img" data-map>${cells(OUT * OUT)}</div><figcaption>Feature map: darker is higher, a dot glows</figcaption></figure>
    </div>`;

  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const buttons = [...root.querySelectorAll<HTMLButtonElement>('[data-cell]')];
  const sceneCells = [...part('scene').children] as HTMLElement[];
  const mapCells = [...part('map').children] as HTMLElement[];

  function draw(): void {
    const round = game[index]!;
    const verdict = judge(filter, round);
    const values = featureMap(filter, round.scene);
    const lit = new Set(verdict.lit);
    buttons.forEach((button, i) => {
      const weight = filter[i]!;
      button.textContent = SIGN[weight];
      button.dataset.weight = String(weight);
      button.disabled = locked;
      button.setAttribute('aria-label', `${SIGN[weight]} ${WORD[weight]}, row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}`);
    });
    sceneCells.forEach((cell, i) => {
      cell.toggleAttribute('data-ink', round.scene[i] === 1);
      cell.removeAttribute('data-glow');
    });
    mapCells.forEach((cell, place) => {
      const value = values[place]!;
      cell.style.setProperty('--level', `${Math.max(0, Math.min(1, value / round.bar)) * 85}%`);
      cell.toggleAttribute('data-glow', lit.has(place));
      if (lit.has(place)) sceneCells[(Math.floor(place / OUT) + 1) * SIZE + (place % OUT) + 1]!.setAttribute('data-glow', '');
    });
    const count = `Targets glowing: ${verdict.found} of ${round.targets.length}. False glows: ${verdict.wrong}.`;
    part('count').textContent = count;
    part('scene').setAttribute('aria-label', `The scene. ${count}`);
    part('map').setAttribute('aria-label', `The feature map. ${count}`);
  }

  function start(): void {
    const round = game[index]!;
    locked = false;
    filter = new Array<Weight>(9).fill(0);
    part('head').textContent = `Round ${index + 1} of 3. Find the ${round.target.name}. The bar is ${round.bar}.`;
    part('cards').innerHTML = `<figure>${picture(round.target.cells)}<figcaption>Target: ${round.target.name}</figcaption></figure>${round.decoys
      .map((d) => `<figure>${picture(d.cells)}<figcaption>Keep dark: ${d.name}</figcaption></figure>`)
      .join('')}`;
    part('go').textContent = 'Lock in filter';
    part('said').textContent = '';
    draw();
  }

  function set(i: number, weight: Weight): void {
    if (locked) return;
    filter[i] = weight;
    draw();
    api.announce(`${WORD[weight]}. ${part('count').textContent}`);
  }

  function explain(v: Verdict): string {
    if (v.perfect) return `Solved, ${v.points} points. Your one filter found the target in three places, because the same nine weights are used everywhere. The − cells pulled the look-alikes under the bar.`;
    if (v.wrong > 0) return `${v.points} points. ${v.wrong} false glows. A look-alike has all the ink of the target and more. A 0 ignores that extra ink: a − takes points away for it.`;
    return `${v.points} points. ${v.missed} targets stayed dark. The sum must reach the bar, so put a + wherever the target has ink, and no − there.`;
  }

  function go(): void {
    if (!locked) {
      locked = true;
      const verdict = judge(filter, game[index]!);
      verdicts.push(verdict);
      part('said').textContent = explain(verdict);
      part('go').textContent = index < 2 ? 'Next round' : 'See result';
      draw();
      api.announce(explain(verdict));
    } else if (index < 2) {
      index++;
      start();
      buttons[0]!.focus({ preventScroll: true });
      api.announce(part('head').textContent!);
    } else if (verdicts.length === 3) {
      part<HTMLButtonElement>('go').disabled = true;
      api.complete({ score: verdicts.reduce((sum, v) => sum + v.points, 0), maxScore: MAX_SCORE, stars: stars(verdicts) });
    }
  }

  root.addEventListener('click', (event) => {
    const button = (event.target as HTMLElement).closest('button');
    if (!button) return;
    if (button.dataset.cell !== undefined) {
      const i = Number(button.dataset.cell);
      set(i, filter[i] === 0 ? 1 : filter[i] === 1 ? -1 : 0);
    } else go();
  });
  root.addEventListener('keydown', (event) => {
    const at = (event.target as HTMLElement).dataset.cell;
    if (at === undefined) return;
    const i = Number(at);
    const move = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -3, ArrowDown: 3 }[event.key];
    const weight = ({ '+': 1, '=': 1, '-': -1, '−': -1, '0': 0 } as Record<string, Weight>)[event.key];
    if (move !== undefined) buttons[i + move]?.focus();
    else if (weight !== undefined) set(i, weight);
    else return;
    event.preventDefault();
  });

  start();
  return () => root.replaceChildren();
}
