/** Draws Next Letter, Please and handles its controls. The counts are in logic.ts. */
import type { GameApi } from '../../lib/game';
import { ALPHABET, answer, context, longest, MAX_SCORE, NAMES, newGame, PER_ROUND, PLACES, rivals, ROUNDS, score, stars, starCuts, START, WEATHER, wrong, type Puzzle } from './logic';

const label = (c: string) => (c === ' ' ? 'space' : c);
const shown = (text: string) => text.replace(START, '▸');

const markup = `
  <div class="status"><p class="title" data-round></p><p data-total></p></div>
  <details class="guide" open><summary>Field guide: every line has this form</summary>
    <p><code>Name: N km to Place in weather, grade.</code></p>
    <p>Names: ${NAMES.join(', ')}.</p><p>Places: ${PLACES.join(', ')}.</p>
    <p>Weather: ${WEATHER.join(', ')}. Distance: 1 to 19 km. Grade: easy below 5 km, fair below 10, hard from 10.</p></details>
  <p class="line" data-line tabindex="-1"></p>
  <p data-tried></p>
  <div class="buttons"><button class="button" type="button" data-more>Uncover one more letter</button></div>
  <div class="keys" data-keys>${ALPHABET.map((c) => `<button type="button" data-char="${c}" aria-description="guess this character">${label(c)}</button>`).join('')}</div>
  <div class="said" data-said hidden><p data-text></p><ul data-rivals></ul><button class="button" type="button" data-next></button></div>`;

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = markup;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const more = part<HTMLButtonElement>('more');
  const next = part<HTMLButtonElement>('next');
  const keys = [...root.querySelectorAll<HTMLButtonElement>('[data-char]')];
  const rounds = newGame(api.rng);
  const all: Puzzle[] = rounds.flat();
  let index = 0;
  let cost = 0;
  let k = 1;
  let tried: string[] = [];
  let solved = false;
  const life = new AbortController();
  const { signal } = life;
  const puzzle = () => all[index]!;

  function draw(): void {
    const p = puzzle();
    const seen = shown(context(p, k));
    const hidden = longest(p) - k;
    part('line').textContent = `${hidden ? '…' : ''}${seen}${solved ? answer(p) : '?'}`;
    part('line').setAttribute('aria-label', `You see: ${seen.replace('▸', 'start of line, ')}. ${hidden} further back are covered.`);
    part('tried').textContent = tried.length ? `Not it: ${tried.map(label).join(' ')}` : 'No guesses yet. Guess the character at the question mark.';
    part('round').textContent = `Round ${Math.floor(index / PER_ROUND) + 1} of ${ROUNDS}, letter ${(index % PER_ROUND) + 1} of ${PER_ROUND}`;
    part('total').textContent = `${cost} points paid`;
    // A button that is disabled while it has the focus drops it, and typing would stop working.
    const focused = document.activeElement;
    more.disabled = solved || k >= longest(p);
    for (const key of keys) key.disabled = solved || tried.includes(key.dataset.char!);
    if (focused instanceof HTMLButtonElement && focused.disabled && root.contains(focused)) part('line').focus({ preventScroll: true });
  }

  function start(): void {
    k = 1;
    tried = [];
    solved = false;
    part('said').hidden = true;
    draw();
  }

  function guess(c: string): void {
    if (solved || tried.includes(c)) return;
    if (c !== answer(puzzle())) {
      tried.push(c);
      cost++;
      draw();
      api.announce(`${label(c)} is wrong. ${cost} points paid.`);
      return;
    }
    solved = true;
    const p = puzzle();
    const mine = `You: ${tried.length} wrong, ${k - 1} uncovered, ${tried.length + k - 1} points.`;
    let text = `It was "${label(c)}". ${mine} ${wrong(p, longest(p)) < wrong(p, 1) ? 'More context moved the answer up the list.' : ''}`;
    if ((index + 1) % PER_ROUND === 0) {
      const done = all.slice(index + 1 - PER_ROUND, index + 1);
      const sum = (i: number) => done.reduce((s, q) => s + rivals(q)[i]!.wrong, 0);
      text += ` Round over. Wrong guesses of the models in these four: one letter ${sum(0)}, four letters ${sum(1)}, whole line ${sum(2)}. They pay nothing for context. You pay, so buy only what moves the answer up.`;
    }
    part('text').textContent = text;
    part('rivals').innerHTML = rivals(p).map((r) => `<li>${r.name}: ${r.wrong} wrong</li>`).join('');
    next.textContent = index + 1 < all.length ? 'Next letter' : 'See the result';
    next.disabled = false;
    part('said').hidden = false;
    draw();
    next.focus({ preventScroll: true });
    api.announce(text);
  }

  function uncover(): void {
    if (solved || k >= longest(puzzle())) return;
    k++;
    cost++;
    draw();
    api.announce(`Now you see ${shown(context(puzzle(), k))}. ${cost} points paid.`);
  }

  for (const key of keys) key.addEventListener('click', () => guess(key.dataset.char!), { signal });
  more.addEventListener('click', uncover, { signal });
  root.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === 'ArrowLeft') uncover();
    else if (ALPHABET.includes(event.key) && !(event.key === ' ' && event.target instanceof HTMLElement && event.target.closest('button, summary'))) guess(event.key);
    else return;
    event.preventDefault();
  }, { signal });
  next.addEventListener('click', () => {
    if (next.disabled) return;
    if (index + 1 < all.length) {
      index++;
      start();
      more.focus({ preventScroll: true });
    } else {
      next.disabled = true;
      part('text').textContent += ` You paid ${cost} points. Three stars need ${starCuts(all)[0]} or fewer.`;
      api.complete({ score: score(cost), maxScore: MAX_SCORE, stars: stars(cost, all) });
    }
  }, { signal });

  start();
  return () => {
    life.abort();
    root.innerHTML = '';
  };
}
