// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { QuestionView } from '../../src/components/quiz/question';
import type { AnswerKey, Verdict } from '../../src/lib/quiz/grade';
import { optionOrder } from '../../src/lib/quiz/shuffle';

/** The parts of Question.astro's markup that the script relies on. */
function markup(key: AnswerKey): string {
  const count = key.type === 'numeric' ? 0 : key.count;
  const each = (make: (index: number) => string) => Array.from({ length: count }, (_, index) => make(index)).join('');
  const choices = {
    numeric: '<input name="answer" type="text">',
    order: `<ol data-choices>${each((i) => `<li data-index="${i}" data-label="Item ${i}"><span data-grip></span><span data-text>Item ${i}</span><span data-moves><button type="button" data-move="up">up</button><button type="button" data-move="down">down</button></span></li>`)}</ol>`,
    single: '', multi: '',
  }[key.type] || `<ul data-choices>${each((i) => `<li data-index="${i}"><label><input type="${key.type === 'multi' ? 'checkbox' : 'radio'}" name="answer" value="${i}"><span data-text>Option ${i}</span></label></li>`)}</ul>`;
  return `<form data-question="q" data-lesson="04-x" data-key='${JSON.stringify(key)}' data-waiting>
    <fieldset><legend tabindex="-1">Prompt</legend>${choices}</fieldset>
    <p data-problem></p><p data-moved></p><div data-feedback role="status"></div>
    <button type="submit" data-check>Check answer</button><button type="button" data-next hidden></button>
    <details class="answer-key"><p data-solution>The solution</p>${each((i) => `<p data-why="${i}">Why ${i}</p>`)}<p data-explanation>Explanation</p></details>
  </form>`;
}

let verdicts: Verdict[];
let onNext: () => void;
function open(key: AnswerKey, turn = '0') {
  document.body.innerHTML = markup(key);
  const form = document.querySelector('form')!;
  const view = new QuestionView(form, { onAnswer: (verdict) => { verdicts.push(verdict); return { next: 'Next question' }; }, onNext });
  view.ask(turn);
  const find = <T extends HTMLElement>(selector: string) => form.querySelector<T>(selector)!;
  return {
    view, form, find,
    order: () => [...form.querySelectorAll<HTMLElement>('[data-choices] > li')].map((item) => Number(item.dataset.index)),
    choose: (index: number) => find<HTMLInputElement>(`[data-index="${index}"] input`).click(),
    check: () => form.dispatchEvent(new Event('submit', { cancelable: true })),
    feedback: () => [...find('[data-feedback]').querySelectorAll('p')].map((line) => line.textContent),
    press: (selector: string, key: string) => find(selector).dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })),
  };
}
beforeEach(() => { verdicts = []; onNext = vi.fn<() => void>(); });

describe('answering', () => {
  const single: AnswerKey = { type: 'single', count: 4, correct: 1 };

  it('asks for a choice before it grades', () => {
    const q = open(single);
    q.check();
    expect(q.find('[data-problem]').textContent).toMatch(/Choose an option/);
    expect(verdicts).toEqual([]);
  });

  it('shows the verdict, the why of the chosen option and the explanation, then locks', () => {
    const q = open(single);
    q.choose(2);
    q.check();
    q.check();
    expect(verdicts).toHaveLength(1);
    expect(q.feedback()).toEqual(['Not this time.', 'Why 2', 'Explanation']);
    expect(q.find('[data-index="2"] [data-tag]').textContent).toBe('Your choice: wrong');
    expect(q.find('[data-index="1"] [data-tag]').textContent).toBe('Right answer');
    expect(q.find('[data-index="0"] [data-tag]')).toBeNull();
    expect(q.find<HTMLInputElement>('input').disabled).toBe(true);
    expect(document.activeElement).toBe(q.find('[data-next]'));
    q.find('[data-next]').click();
    expect(onNext).toHaveBeenCalledOnce();
  });

  it('copies feedback without its hooks, so nothing is found twice', () => {
    const q = open(single);
    q.choose(1);
    q.check();
    expect(q.feedback()[0]).toBe('That is right.');
    expect(q.form.querySelectorAll('[data-why="1"], [data-explanation]')).toHaveLength(2);
  });

  it('starts clean when asked again, in the order of the new turn', () => {
    const q = open(single);
    expect(q.order()).toEqual(optionOrder('04-x', 'q', '0', 4));
    q.choose(1);
    q.check();
    q.view.ask('1');
    expect(q.order()).toEqual(optionOrder('04-x', 'q', '1', 4));
    expect(q.form.querySelector('[data-tag], [data-state], :checked, :disabled')).toBeNull();
    expect(q.feedback()).toEqual([]);
    expect([q.find('[data-check]').hidden, q.find('[data-next]').hidden]).toEqual([false, true]);
  });

  it('explains each tick and each miss of a partly right answer', () => {
    const q = open({ type: 'multi', count: 4, correct: [0, 3] });
    q.choose(0);
    q.choose(2);
    q.check();
    expect(verdicts[0]).toMatchObject({ right: false, partly: true });
    const text = q.feedback().join('|');
    expect(text).toContain('Partly right.');
    for (const part of ['You chose: Option 0|Why 0', 'You chose: Option 2|Why 2', 'You missed: Option 3|Why 3']) expect(text).toContain(part);
    expect(text).not.toContain('Why 1');
  });

  it('gives a number a second chance when it cannot be read, and shows the answer when it is wrong', () => {
    const q = open({ type: 'numeric', answer: 0.25, tolerance: 0.01 });
    const input = q.find<HTMLInputElement>('input');
    input.value = 'a quarter';
    q.check();
    expect(verdicts).toEqual([]);
    expect(input.getAttribute('aria-invalid')).toBe('true');
    input.value = '0,3';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    expect(input.hasAttribute('aria-invalid')).toBe(false);
    q.check();
    expect(q.feedback()).toEqual(['Not this time.', 'The solution', 'Explanation']);
    q.view.ask('1');
    input.value = '1/4';
    q.check();
    expect(q.feedback()).toEqual(['That is right.', 'Explanation']);
  });
});

describe('ordering', () => {
  const key: AnswerKey = { type: 'order', count: 4 };

  it('moves items with the buttons and the arrow keys, and says where they went', () => {
    const q = open(key);
    const start = q.order();
    expect(start).not.toEqual([0, 1, 2, 3]);
    const item = `[data-index="${start[0]}"]`;
    expect(q.find(`${item} [data-move="up"]`).getAttribute('aria-disabled')).toBe('true');
    q.find(`${item} [data-move="up"]`).click();
    expect(q.order()).toEqual(start);
    q.find(`${item} [data-move="down"]`).click();
    expect(q.order()).toEqual([start[1], start[0], start[2], start[3]]);
    expect(q.find('[data-moved]').textContent).toBe(`Item ${start[0]}: now 2 of 4.`);
    q.press(`${item} [data-move="up"]`, 'ArrowDown');
    q.press(`${item} [data-move="up"]`, 'ArrowDown');
    q.press(`${item} [data-move="up"]`, 'ArrowDown');
    expect(q.order()).toEqual([start[1], start[2], start[3], start[0]]);
    q.press(`${item} [data-move="up"]`, 'ArrowUp');
    expect(q.order()).toEqual([start[1], start[2], start[0], start[3]]);
  });

  it('is right when sorted, and stays put afterwards', () => {
    const q = open(key);
    for (let place = 0; place < 4; place++) while (q.order()[place] !== place) q.find(`[data-index="${place}"] [data-move="up"]`).click();
    q.check();
    expect(verdicts[0]!.right).toBe(true);
    q.press('[data-index="0"] [data-move="down"]', 'ArrowDown');
    expect(q.order()).toEqual([0, 1, 2, 3]);
  });
});
