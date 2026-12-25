/** Draws Pocket Notebook and handles its controls. The rules are in logic.ts. */
import type { GameApi } from '../../lib/game';
import {
  apply, emptyNotebook, explain, judge, makeRound, MAX_SCORE, NAMES, POINTS, ROUNDS, SLOTS, stars,
  type Move, type Notebook, type Round,
} from './logic';

const SLOT_NUMBERS = Array.from({ length: SLOTS }, (_, i) => i);
const BLEND_KEYS = ['q', 'w', 'e'];
const shown = (value: number) => String(Math.round(value * 100) / 100);

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = `
    <p class="title" data-title tabindex="-1"></p>
    <p data-asked></p>
    <p class="note" data-note></p>
    <ol class="slots">${SLOT_NUMBERS.map(
      (i) => `<li><span>Slot ${i + 1}</span><b data-slot="${i}"></b>
        <button type="button" class="button" data-write="${i}" aria-description="Replace slot ${i + 1} with this note. Key ${i + 1}">Write ${i + 1}</button>
        <button type="button" class="button" data-blend="${i}" aria-description="Average this note into slot ${i + 1}. Key ${BLEND_KEYS[i]!.toUpperCase()}">Blend ${i + 1}</button></li>`,
    ).join('')}</ol>
    <p data-actions><button type="button" class="button" data-pass aria-description="Keep every slot as it is. Key 0">Let it pass</button></p>
    <div data-debrief role="group" aria-label="How this round went" tabindex="-1" hidden></div>`;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const buttons = [...root.querySelectorAll('button')];
  const debrief = part('debrief');

  let index = 0;
  let total = 0;
  let step = 0;
  let round: Round;
  let book: Notebook = emptyNotebook();
  let over = false;

  const describe = (i: number) => {
    const slot = book[i];
    return slot ? `${NAMES[slot.topic]}: ${shown(slot.value)}` : 'empty';
  };

  function show(): void {
    SLOT_NUMBERS.forEach((i) => (part(`slot="${i}"`).textContent = describe(i)));
    part('note').textContent = over ? 'The story is over.' : `Note ${step + 1} of ${round.notes.length}: ${round.notes[step]!.text}`;
    for (const button of buttons) button.disabled = over;
  }

  const text = (tag: string, content: string, className = '') => Object.assign(document.createElement(tag), { textContent: content, className });

  function finishRound(): void {
    over = true;
    show();
    const results = judge(round, book);
    const right = results.filter((r) => r.right).length;
    total += right * POINTS;
    const list = document.createElement('ul');
    for (const r of results) {
      list.append(text('li', `${r.ask} Notebook: ${r.got ?? 'no answer'}. Truth: ${r.truth}. ${r.right ? 'Right.' : 'Wrong.'}`));
    }
    const next = text('button', index + 1 < ROUNDS ? 'Next round' : 'Finish', 'button') as HTMLButtonElement;
    next.type = 'button';
    next.addEventListener('click', () => {
      if (index + 1 < ROUNDS) {
        index++;
        open();
        part('title').focus({ preventScroll: true });
        root.scrollIntoView?.({ block: 'nearest' });
        return;
      }
      next.remove();
      debrief.append(text('p', 'A recurrent network faces the same choice at every position, and its gates learn it from data.'));
      api.complete({ score: total, maxScore: MAX_SCORE, stars: stars(total) });
    });
    const why = explain(results);
    debrief.replaceChildren(text('p', `${right} of ${SLOTS} right`, 'title'), list, text('p', why), next);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    api.announce(`The story is over. ${right} of ${SLOTS} answers right. ${why}`);
  }

  function play(move: Move): void {
    if (over) return;
    book = apply(book, round.notes[step]!, move);
    step++;
    if (step === round.notes.length) return finishRound();
    show();
    const changed = move.kind === 'pass' ? '' : `Slot ${move.slot + 1} holds ${describe(move.slot)}. `;
    api.announce(`${changed}${part('note').textContent}`);
  }

  function open(): void {
    round = makeRound(index, api.rng);
    step = 0;
    over = false;
    book = emptyNotebook();
    part('title').textContent = `Round ${index + 1} of ${ROUNDS}: ${round.title}`;
    part('asked').textContent = `At the end you will be asked: ${round.questions.map((q) => q.ask).join(' ')}`;
    debrief.hidden = true;
    show();
  }

  part('pass').addEventListener('click', () => play({ kind: 'pass' }));
  for (const i of SLOT_NUMBERS) {
    part(`write="${i}"`).addEventListener('click', () => play({ kind: 'write', slot: i }));
    part(`blend="${i}"`).addEventListener('click', () => play({ kind: 'blend', slot: i }));
  }
  const onKey = (event: KeyboardEvent) => {
    if (over || event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
    const key = event.key.toLowerCase();
    const write = ['1', '2', '3'].indexOf(key);
    const blend = BLEND_KEYS.indexOf(key);
    if (key !== '0' && write < 0 && blend < 0) return;
    event.preventDefault();
    play(key === '0' ? { kind: 'pass' } : write >= 0 ? { kind: 'write', slot: write } : { kind: 'blend', slot: blend });
  };
  root.addEventListener('keydown', onKey);

  open();
  return () => {
    root.removeEventListener('keydown', onKey);
    root.replaceChildren();
  };
}
