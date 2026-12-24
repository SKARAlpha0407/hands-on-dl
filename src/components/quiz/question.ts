/** Runs one question form made by Question.astro: answering, checking, ordering and feedback. */
import { grade, incomplete, parseNumber, type AnswerKey, type Response, type Verdict } from '../../lib/quiz/grade';
import { optionOrder } from '../../lib/quiz/shuffle';

export interface QuestionHost {
  /**
   * Called once for each answer. Returns the label of the button that follows, and optionally something
   * to add below the feedback.
   */
  onAnswer(verdict: Verdict): { next: string; note?: Node };
  /** The learner pressed that button. */
  onNext(): void;
}

const ICONS = { good: 'm5 12.5 4.5 4.5L19 7.5', partly: 'M5 12h14', bad: 'm6 6 12 12M18 6 6 18' } as const;
type Tone = keyof typeof ICONS;

function icon(tone: Tone): SVGSVGElement {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  for (const [name, value] of Object.entries({
    width: '20', height: '20', viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
    'stroke-width': '2.2', 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true',
  })) svg.setAttribute(name, value);
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  path.setAttribute('d', ICONS[tone]);
  svg.append(path);
  return svg;
}

/** A small element builder: text is always text, never HTML. */
export function make(tag: string, className = '', ...content: (Node | string)[]): HTMLElement {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...content);
  return element;
}

export class QuestionView {
  readonly id: string;
  readonly lesson: string;
  readonly form: HTMLFormElement;
  readonly #key: AnswerKey;
  readonly #host: QuestionHost;
  #answered = false;
  #stopDrag: (() => void) | null = null;

  constructor(form: HTMLFormElement, host: QuestionHost) {
    this.form = form;
    this.id = form.dataset.question!;
    this.lesson = form.dataset.lesson!;
    this.#key = JSON.parse(form.dataset.key!) as AnswerKey;
    this.#host = host;

    form.addEventListener('submit', (event) => {
      event.preventDefault();
      this.#check();
    });
    form.addEventListener('input', () => this.#setProblem(''));
    const next = this.#part('next');
    next.addEventListener('click', () => host.onNext());
    // Enter, held down to submit an answer, must not run on into the next question.
    next.addEventListener('keydown', (event) => { if (event.repeat) event.preventDefault(); });
    if (this.#key.type === 'order') this.#setUpOrdering();
  }

  /** Shows the question afresh. `turn` names the shuffle: the same turn always gives the same order. */
  ask(turn: string): void {
    this.#stopDrag?.();
    this.#answered = false;
    this.form.reset();
    delete this.form.dataset.result;
    delete this.form.dataset.waiting;
    for (const input of this.#inputs()) input.disabled = false;
    for (const tag of this.form.querySelectorAll('[data-tag]')) tag.remove();
    for (const choice of this.#choices()) delete choice.dataset.state;
    for (const moves of this.form.querySelectorAll<HTMLElement>('[data-moves]')) moves.hidden = false;
    this.#part('feedback').replaceChildren();
    this.#part('moved').textContent = '';
    this.#setProblem('');
    this.#part('check').hidden = false;
    this.#part('next').hidden = true;

    if (this.#key.type === 'numeric') return;
    const order = optionOrder(this.lesson, this.id, turn, this.#key.count, this.#key.type === 'order');
    if (order.some((index, place) => this.#order()[place] !== index)) {
      const byIndex = new Map(this.#choices().map((choice) => [Number(choice.dataset.index), choice]));
      this.#part('choices').append(...order.map((index) => byIndex.get(index)!));
    }
    if (this.#key.type === 'order') this.#updateMoves();
  }

  /** Moves the reader to the prompt. */
  focus(): void {
    this.form.querySelector<HTMLElement>('legend')?.focus();
  }

  /** Puts the question away until it is asked again. */
  putAway(): void {
    this.form.dataset.waiting = '';
  }

  #part(name: string): HTMLElement {
    return this.form.querySelector<HTMLElement>(`[data-${name}]`)!;
  }
  #inputs = () => [...this.form.querySelectorAll<HTMLInputElement>('input[name="answer"]')];
  #choices = () => [...this.form.querySelectorAll<HTMLElement>('[data-choices] > [data-index]')];
  #order = () => this.#choices().map((choice) => Number(choice.dataset.index));

  #response(): Response {
    if (this.#key.type === 'numeric') return this.#inputs()[0]!.value;
    if (this.#key.type === 'order') return this.#order();
    return this.#inputs().filter((input) => input.checked).map((input) => Number(input.value));
  }

  #setProblem(text: string): void {
    const problem = this.#part('problem');
    if (problem.textContent !== text) problem.textContent = text;
    if (this.#key.type !== 'numeric') return;
    if (text) this.#inputs()[0]!.setAttribute('aria-invalid', 'true');
    else this.#inputs()[0]!.removeAttribute('aria-invalid');
  }

  #check(): void {
    if (this.#answered) return;
    this.#stopDrag?.();
    const response = this.#response();
    const problem = incomplete(this.#key, response);
    if (problem) {
      this.#setProblem(problem);
      this.#inputs()[0]?.focus();
      return;
    }
    this.#answered = true;
    const verdict = grade(this.#key, response);
    this.form.dataset.result = verdict.right ? 'right' : 'wrong';
    for (const input of this.#inputs()) input.disabled = true;
    for (const moves of this.form.querySelectorAll<HTMLElement>('[data-moves]')) moves.hidden = true;
    this.#markChoices(response);

    const { next: label, note } = this.#host.onAnswer(verdict);
    this.#part('feedback').replaceChildren(...this.#explain(verdict, response), ...(note ? [note] : []));
    const next = this.#part('next');
    next.textContent = label;
    next.hidden = false;
    this.#part('check').hidden = true;
    next.focus({ preventScroll: true });
    // On a small screen the explanation can start below the fold.
    this.#part('feedback').scrollIntoView({ block: 'nearest' });
  }

  /** Says beside each option or item how it turned out, in words as well as colour. */
  #markChoices(response: Response): void {
    const key = this.#key;
    if (key.type === 'numeric') return;
    this.#choices().forEach((choice, place) => {
      const index = Number(choice.dataset.index);
      let tone: Tone;
      let text: string;
      if (key.type === 'order') {
        tone = index === place ? 'good' : 'bad';
        text = index === place ? 'Right place' : `Belongs in place ${index + 1}`;
      } else {
        const correct = key.type === 'single' ? key.correct === index : key.correct.includes(index);
        const chosen = (response as number[]).includes(index);
        if (!correct && !chosen) return;
        tone = correct ? 'good' : 'bad';
        text = chosen ? (correct ? 'Your choice: right' : 'Your choice: wrong') : 'Right answer';
        if (correct && !chosen && key.type === 'multi') text = 'Right, and you missed it';
      }
      choice.dataset.state = tone;
      const tag = make('span', 'tag', icon(tone), text);
      tag.dataset.tag = '';
      (choice.querySelector('label') ?? choice).append(tag);
    });
  }

  #explain(verdict: Verdict, response: Response): Node[] {
    const key = this.#key;
    const tone: Tone = verdict.right ? 'good' : verdict.partly ? 'partly' : 'bad';
    const nodes: Node[] = [];
    const line = make('p', 'verdict', icon(tone), verdict.right ? 'That is right.' : verdict.partly ? 'Partly right.' : 'Not this time.');
    line.dataset.tone = tone;
    nodes.push(line);
    if (verdict.detail) nodes.push(make('p', '', verdict.detail));

    const copy = (selector: string) => {
      const source = this.form.querySelector(`.answer-key ${selector}`)!.cloneNode(true) as HTMLElement;
      for (const name of [...source.getAttributeNames()]) if (name.startsWith('data-')) source.removeAttribute(name);
      return source;
    };

    if (key.type === 'single') {
      nodes.push(copy(`[data-why="${(response as number[])[0]}"]`));
    } else if (key.type === 'multi') {
      const chosen = response as number[];
      const list = make('ul', 'whys');
      for (const index of this.#order()) {
        const missed = key.correct.includes(index) && !chosen.includes(index);
        if (!chosen.includes(index) && !missed) continue;
        const text = this.form.querySelector(`[data-index="${index}"] [data-text]`)!;
        const name = make('strong', '', ...[...text.childNodes].map((node) => node.cloneNode(true)));
        list.append(make('li', '', make('p', '', missed ? 'You missed: ' : 'You chose: ', name), copy(`[data-why="${index}"]`)));
      }
      nodes.push(list);
    } else if (!verdict.right || (key.type === 'numeric' && !parseNumber(String(response), key.unit).includes(key.answer))) {
      nodes.push(copy('[data-solution]'));
    }
    nodes.push(copy('[data-explanation]'));
    return nodes;
  }

  /* ---------- Ordering ---------- */

  #setUpOrdering(): void {
    const list = this.#part('choices');
    const itemOf = (event: Event) => (event.target as Element).closest<HTMLElement>('[data-index]');

    list.addEventListener('click', (event) => {
      const button = (event.target as Element).closest<HTMLElement>('[data-move]');
      if (button) this.#move(itemOf(event)!, button.dataset.move === 'up' ? -1 : 1);
    });
    list.addEventListener('keydown', (event) => {
      if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
      if (!(event.target as Element).closest('[data-move]')) return;
      event.preventDefault();
      this.#move(itemOf(event)!, event.key === 'ArrowUp' ? -1 : 1);
    });
    list.addEventListener('pointerdown', (event) => {
      const target = event.target as Element;
      const item = itemOf(event);
      if (this.#answered || this.#stopDrag || !item || event.button !== 0 || target.closest('button')) return;
      // A finger on the text scrolls the page, so touch and pen drag by the handle only.
      if (event.pointerType !== 'mouse' && !target.closest('[data-grip]')) return;
      this.#drag(list, item, event);
    });
  }

  /** Moves the neighbour round the item, so the item itself, and focus inside it, stay put. */
  #move(item: HTMLElement, step: -1 | 1): void {
    if (this.#answered) return;
    const neighbour = (step < 0 ? item.previousElementSibling : item.nextElementSibling) as HTMLElement | null;
    if (!neighbour) return;
    if (step < 0) item.after(neighbour);
    else item.before(neighbour);
    this.#moved(item);
  }

  #moved(item: HTMLElement): void {
    this.#updateMoves();
    const place = this.#choices().indexOf(item) + 1;
    this.#part('moved').textContent = `${item.dataset.label}: now ${place} of ${this.#choices().length}.`;
  }

  /** The end buttons stay focusable, so the keyboard does not lose its place at the top or bottom. */
  #updateMoves(): void {
    const choices = this.#choices();
    choices.forEach((choice, place) => {
      choice.querySelector('[data-move="up"]')!.setAttribute('aria-disabled', String(place === 0));
      choice.querySelector('[data-move="down"]')!.setAttribute('aria-disabled', String(place === choices.length - 1));
    });
  }

  #drag(list: HTMLElement, item: HTMLElement, start: PointerEvent): void {
    const before = this.#choices();
    let origin = start.pageY;
    list.setPointerCapture(start.pointerId);
    item.dataset.dragging = '';

    const place = (pageY: number) => { item.style.transform = `translateY(${pageY - origin}px)`; };
    /** Lets the neighbour pass, and keeps the item under the pointer although its place in the list changed. */
    const pass = (neighbour: Element, step: -1 | 1, pageY: number) => {
      const top = item.offsetTop;
      if (step < 0) item.after(neighbour);
      else item.before(neighbour);
      origin += item.offsetTop - top;
      place(pageY);
    };
    const middle = (element: Element) => {
      const box = element.getBoundingClientRect();
      return box.top + box.height / 2;
    };

    const onMove = (event: PointerEvent) => {
      if (event.pointerId !== start.pointerId) return;
      place(event.pageY);
      for (let next = item.nextElementSibling; next && item.getBoundingClientRect().bottom > middle(next); next = item.nextElementSibling) pass(next, 1, event.pageY);
      for (let previous = item.previousElementSibling; previous && item.getBoundingClientRect().top < middle(previous); previous = item.previousElementSibling) pass(previous, -1, event.pageY);
    };
    const onEnd = (event: PointerEvent) => { if (event.pointerId === start.pointerId) stop(); };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      list.append(...before);
      stop();
    };
    const stop = () => {
      list.removeEventListener('pointermove', onMove);
      for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) list.removeEventListener(type, onEnd);
      removeEventListener('keydown', onKey);
      if (list.hasPointerCapture(start.pointerId)) list.releasePointerCapture(start.pointerId);
      item.style.transform = '';
      delete item.dataset.dragging;
      this.#stopDrag = null;
      if (this.#choices().some((choice, index) => choice !== before[index])) this.#moved(item);
      else this.#updateMoves();
    };
    this.#stopDrag = stop;
    list.addEventListener('pointermove', onMove);
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) list.addEventListener(type, onEnd);
    addEventListener('keydown', onKey);
  }
}
