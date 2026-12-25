/** Draws Deal the Split and handles its controls. The rules and the model are in logic.ts. */
import type { GameApi } from '../../lib/game';
import {
  explain, futureCards, inTray, judge, makeDeck, MAX_SCORE, MONTHS, NAMES, NEEDS, percent, problem, ROUNDS, stars, TASKS, TITLES, TRAYS,
  type Card, type Tray,
} from './logic';

const SHORT: Record<Tray, string> = { train: 'Train', valid: 'Valid', test: 'Test' };

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = `
    <p class="title" data-title tabindex="-1"></p>
    <p data-task></p>
    <fieldset data-picker><legend>Tapping a card sends it to</legend>
      ${TRAYS.map((tray) => `<label><input type="radio" name="dts-tray" value="${tray}"${tray === 'test' ? ' checked' : ''}> ${NAMES[tray]} <span data-count="${tray}"></span></label>`).join('')}
    </fieldset>
    <ul class="cards" data-cards></ul>
    <p data-status></p>
    <div data-actions><button type="button" class="button" data-score>Train and score</button></div>
    <div class="debrief" data-debrief role="group" aria-label="How this round went" tabindex="-1" hidden></div>`;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const list = part('cards');
  const debrief = part('debrief');
  const scoreButton = part<HTMLButtonElement>('score');

  let index = 0;
  let total = 0;
  let deck: Card[] = [];
  let trays: Tray[] = [];
  let scored = false;

  const chosen = () => root.querySelector<HTMLInputElement>('input[name="dts-tray"]:checked')!.value as Tray;
  const words = (card: Card) =>
    `Patient ${card.patient}, ${MONTHS[card.month]}, ${card.cough ? 'cough' : 'no cough'}, ${card.ill ? 'ill' : 'healthy'}${card.copyOf ? `, near copy of a card of patient ${card.copyOf}` : ''}`;

  function show(): void {
    deck.forEach((card, i) => {
      const button = list.children[i]!.firstElementChild as HTMLButtonElement;
      const tray = trays[i]!;
      button.dataset.tray = tray;
      // The name is what the card shows; the full wording comes after it.
      button.setAttribute('aria-description', `${words(card)}. In ${NAMES[tray]}.`);
      button.querySelector('b')!.textContent = SHORT[tray];
      button.disabled = scored;
    });
    for (const tray of TRAYS) part(`count="${tray}"`).textContent = `${inTray(deck, trays, tray).length} (at least ${NEEDS[tray]})`;
    const wrong = problem(deck, trays);
    part('status').textContent = scored ? '' : wrong || 'Ready. You get one test per round.';
    scoreButton.disabled = scored || wrong !== '';
    scoreButton.hidden = scored;
  }

  function move(i: number, tray: Tray): void {
    if (scored) return;
    // A second tap on the same tray takes the card back to training.
    trays[i] = trays[i] === tray ? 'train' : tray;
    show();
    api.announce(`Patient ${deck[i]!.patient} is in ${NAMES[trays[i]!]}.`);
  }

  function open(): void {
    const round = ROUNDS[index]!;
    deck = makeDeck(round, api.rng);
    trays = deck.map(() => 'train');
    scored = false;
    part('title').textContent = `Round ${index + 1} of ${ROUNDS.length}: ${TITLES[round]}`;
    part('task').textContent = TASKS[round];
    part<HTMLFieldSetElement>('picker').disabled = false;
    debrief.hidden = true;
    list.replaceChildren(
      ...deck.map((card, i) => {
        const item = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button';
        const lines = [`#${card.patient} · ${MONTHS[card.month]!.slice(0, 3)}`, `${card.cough ? 'cough' : 'no cough'} · ${card.ill ? 'ill' : 'healthy'}`];
        if (card.copyOf) lines.push(`copy of #${card.copyOf}`);
        button.append(...lines.map((line) => Object.assign(document.createElement('span'), { textContent: line })), document.createElement('b'));
        button.addEventListener('click', () => move(i, chosen()));
        button.addEventListener('keydown', (event) => {
          const tray = TRAYS[['1', '2', '3'].indexOf(event.key)];
          if (!tray || scored) return;
          event.preventDefault();
          trays[i] = tray;
          show();
          api.announce(`Patient ${card.patient} is in ${NAMES[tray]}.`);
        });
        item.append(button);
        return item;
      }),
    );
    show();
  }

  const text = (tag: string, content: string, className = '') => Object.assign(document.createElement(tag), { textContent: content, className });

  scoreButton.addEventListener('click', () => {
    if (scored || problem(deck, trays)) return;
    const round = ROUNDS[index]!;
    const result = judge(round, deck, trays, futureCards(api.rng));
    scored = true;
    total += result.points;
    part<HTMLFieldSetElement>('picker').disabled = true;
    show();
    const scores = document.createElement('dl');
    for (const [name, value] of [['Validation score', result.valid], ['Test score', result.test], [round === 'time' ? 'Later months' : 'New patients', result.future]] as const) {
      const row = document.createElement('div');
      const bar = document.createElement('i');
      bar.style.width = `${100 * value}%`;
      const cell = text('dd', '');
      cell.append(bar, text('span', percent(value)));
      row.append(text('dt', name), cell);
      scores.append(row);
    }
    const next = text('button', index + 1 < ROUNDS.length ? 'Next round' : 'Finish', 'button') as HTMLButtonElement;
    next.type = 'button';
    next.addEventListener('click', () => {
      if (index + 1 < ROUNDS.length) {
        index++;
        open();
        part('title').focus({ preventScroll: true });
        root.scrollIntoView?.({ block: 'nearest' });
        return;
      }
      next.remove();
      debrief.append(text('p', 'Split the way the model will be used: by person for new people, by time for the future.'));
      api.complete({ score: total, maxScore: MAX_SCORE, stars: stars(total) });
    });
    debrief.replaceChildren(text('p', `${result.points} of 100 points`, 'title'), scores, text('p', explain(round, result)), next);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    api.announce(`Test score ${percent(result.test)}, later score ${percent(result.future)}. ${result.points} points. ${explain(round, result)}`);
  });

  open();
  return () => root.replaceChildren();
}
