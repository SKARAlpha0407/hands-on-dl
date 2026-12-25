/** Draws Training Clinic and handles its controls. The network and the rules are in logic.ts. */
import type { GameApi } from '../../lib/game';
import {
  allKinds, BUDGET, CLASS_NAMES, COSTS, fed, FAULT_NAMES, FAULTS, makeCase, MAX_SCORE, pickFaults, points, report, ROUNDS,
  runTest, stars, suspects, TEST_NAMES, TESTS, type Case, type Fault, type Kinds, type TestId,
} from './logic';

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = `
    <p class="title" data-title tabindex="-1"></p>
    <p data-symptom></p>
    <p data-time></p>
    <div class="tests" role="group" aria-label="Tests" data-tests></div>
    <ul class="log" data-log></ul>
    <div data-batch></div>
    <p class="title">Name the fault</p>
    <div class="chart" role="group" aria-label="Chart of causes" data-chart></div>
    <div class="debrief" data-debrief role="group" aria-label="How this patient went" tabindex="-1" hidden></div>`;
  const part = (name: string) => root.querySelector<HTMLElement>(`[data-${name}]`)!;
  const el = <T extends keyof HTMLElementTagNameMap>(tag: T, text = '', className = '') =>
    Object.assign(document.createElement(tag), { textContent: text, className }) as HTMLElementTagNameMap[T];

  const faults = pickFaults(api.rng);
  let index = 0;
  let total = 0;
  let patient: Case;
  let kinds: Kinds;
  let found: [TestId, string][] = [];
  let spent = 0;
  let over = false;

  function show(): void {
    part('time').textContent = `Minutes left: ${BUDGET - spent} of ${BUDGET}.`;
    for (const button of part('tests').querySelectorAll('button')) {
      const test = button.dataset.test as TestId;
      button.disabled = over || found.some(([t]) => t === test) || COSTS[test] > BUDGET - spent;
    }
    const left = suspects(kinds, found);
    for (const button of part('chart').querySelectorAll('button')) {
      const out = !left.includes(button.dataset.fault as Fault);
      button.dataset.out = String(out);
      button.querySelector('span')!.textContent = out ? 'ruled out' : 'possible';
      button.disabled = over;
    }
  }

  function drawBatch(): void {
    const data = fed(patient, faults[index]!);
    const top = faults[index] === 'pixels' ? 255 : 1;
    const list = el('ul', '', 'batch');
    for (let r = 0; r < 8; r++) {
      const item = el('li');
      const picture = el('div', '', 'picture');
      picture.setAttribute('role', 'img');
      picture.setAttribute('aria-label', `Picture ${r + 1}`);
      for (const value of data.X[r]!) {
        const cell = el('i');
        cell.style.opacity = String(value / top);
        picture.append(cell);
      }
      item.append(picture, el('span', CLASS_NAMES[data.y[r]!]));
      list.append(item);
    }
    part('batch').replaceChildren(list, el('p', 'A bar lies flat, a post stands, a slash leans and a ring is a square loop.'));
  }

  function run(test: TestId): void {
    if (over || COSTS[test] > BUDGET - spent || found.some(([t]) => t === test)) return;
    const result = runTest(patient, faults[index]!, test);
    spent += COSTS[test];
    found.push([test, result.kind]);
    part('log').append(el('li', `${TEST_NAMES[test]}: ${result.text}`));
    if (test === 'look') drawBatch();
    show();
    const left = suspects(kinds, found).length;
    api.announce(`${result.text} ${left} ${left === 1 ? 'cause' : 'causes'} possible. ${BUDGET - spent} minutes left.`);
  }

  function name(fault: Fault): void {
    if (over) return;
    over = true;
    const truth = faults[index]!;
    const left = suspects(kinds, found);
    const won = points(truth, fault, left);
    total += won;
    show();
    const why = won === 100
      ? `Right, and proven: your results left only this cause.`
      : won
        ? `Right, but a lucky pick: ${left.length} causes still fitted your results. A test that splits them was needed.`
        : `Not this one. The fault was: ${FAULT_NAMES[truth]}. ${left.includes(truth) ? 'It was still on your chart.' : 'Your results had ruled your pick out.'}`;
    const next = el('button', index + 1 < ROUNDS ? 'Next patient' : 'Finish', 'button');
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
      part('debrief').append(el('p', 'Start with the test that splits what is left, and let its result choose the next one.'));
      api.complete({ score: total, maxScore: MAX_SCORE, stars: stars(total) });
    });
    const debrief = part('debrief');
    debrief.replaceChildren(el('p', `${won} of 100 points`, 'title'), el('p', why), next);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    api.announce(`${won} points. ${why}`);
  }

  function open(): void {
    patient = makeCase(api.rng);
    kinds = allKinds(patient);
    found = [];
    spent = 0;
    over = false;
    part('title').textContent = `Patient ${index + 1} of ${ROUNDS}`;
    const { loss, score } = report(patient, faults[index]!);
    part('symptom').textContent = `The run ended without an error, with a training loss of ${loss.toFixed(2)}. On new pictures of four shapes the model gets ${Math.round(100 * score)}% right.`;
    part('log').replaceChildren();
    part('batch').replaceChildren();
    part('debrief').hidden = true;
    show();
  }

  for (const test of TESTS) {
    const button = el('button', `${TEST_NAMES[test]} (${COSTS[test]} min)`, 'button');
    button.type = 'button';
    button.dataset.test = test;
    button.addEventListener('click', () => run(test));
    part('tests').append(button);
  }
  for (const fault of FAULTS) {
    const button = el('button');
    button.type = 'button';
    button.dataset.fault = fault;
    button.append(el('b', FAULT_NAMES[fault]), el('span'));
    button.addEventListener('click', () => name(fault));
    part('chart').append(button);
  }
  open();
  return () => root.replaceChildren();
}
