/** Draws Release Gate and handles its controls. The rules and the model are in logic.ts. */
import type { GameApi } from '../../lib/game';
import {
  BITS, explain, FLOOR, GROUPS, judge, makeRound, MAX_SCORE, PER_ROUND, percent, ROUNDS, SIZES, stars,
  type Bits, type Choice, type Report, type Round,
} from './logic';

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = `
    <p class="title" data-title tabindex="-1"></p>
    <p data-task></p>
    ${SIZES.map((n, l) => `<fieldset data-layer="${l}"><legend>Layer ${l + 1}: ${n} weights, bits for each</legend>
      ${BITS.map((b) => `<label><input type="radio" name="rg-layer-${l}" value="${b}"> ${b}</label>`).join('')}</fieldset>`).join('')}
    <p data-status></p>
    <div data-report></div>
    <div class="actions">
      <button type="button" class="button" data-groups aria-expanded="false">Report by group</button>
      <button type="button" class="button" data-send>Send to the gate</button>
    </div>
    <div class="debrief" data-debrief role="group" aria-label="What the gate said" tabindex="-1" hidden></div>`;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => root.querySelector<T>(`[data-${name}]`)!;
  const send = part<HTMLButtonElement>('send');
  const toggle = part<HTMLButtonElement>('groups');
  const debrief = part('debrief');
  const radios = [...root.querySelectorAll<HTMLInputElement>('input')];

  let index = 0;
  let score = 0;
  let round: Round;
  let sent = false;
  let open = false;

  const choice = (): Choice => SIZES.map((_, l) => Number(radios.find((r) => r.name === `rg-layer-${l}` && r.checked)!.value) as Bits) as unknown as Choice;

  function show(): Report {
    const result = judge(round, choice());
    part('status').textContent = `Average ${percent(result.average)}. Size ${result.bytes} of ${round.budget} bytes: ${result.fits ? 'it fits' : 'too big'}.`;
    const report = part('report');
    report.replaceChildren();
    toggle.setAttribute('aria-expanded', String(open));
    if (open) {
      const list = document.createElement('ul');
      GROUPS.forEach(({ name, rows }, g) => {
        const value = result.groups[g]!;
        const item = document.createElement('li');
        item.textContent = `${name}, ${rows} patients: ${percent(value)}, ${value >= FLOOR ? 'above the floor' : 'BELOW the floor'}`;
        item.className = value >= FLOOR ? '' : 'low';
        list.append(item);
      });
      report.append(list);
    }
    send.disabled = sent || !result.fits;
    toggle.disabled = sent;
    for (const radio of radios) radio.disabled = sent;
    return result;
  }

  function start(): void {
    round = makeRound(ROUNDS[index]!);
    sent = false;
    open = false;
    for (const radio of radios) radio.checked = radio.value === '32';
    part('title').textContent = `Round ${index + 1} of ${ROUNDS.length}`;
    part('task').textContent = `The device holds ${round.budget} bytes of weights. Every clinic needs at least ${percent(FLOOR)}.`;
    debrief.hidden = true;
    show();
  }

  for (const radio of radios) {
    radio.addEventListener('change', () => {
      const result = show();
      api.announce(`Average ${percent(result.average)}, ${result.bytes} bytes, ${result.fits ? 'fits' : 'too big'}.`);
    });
  }
  toggle.addEventListener('click', () => {
    open = !open;
    const result = show();
    if (open) api.announce(GROUPS.map((g, i) => `${g.name} ${percent(result.groups[i]!)}`).join(', '));
  });
  send.addEventListener('click', () => {
    if (sent) return;
    sent = true;
    open = true;
    const result = show();
    if (result.passed) score += PER_ROUND;
    const words = explain(result);
    const next = document.createElement('button');
    next.type = 'button';
    next.className = 'button';
    next.textContent = index + 1 < ROUNDS.length ? 'Next round' : 'Finish';
    next.addEventListener('click', () => {
      if (index + 1 < ROUNDS.length) {
        index++;
        start();
        part('title').focus({ preventScroll: true });
        root.scrollIntoView?.({ block: 'nearest' });
        return;
      }
      next.remove();
      api.complete({ score, maxScore: MAX_SCORE, stars: stars(score) });
    });
    const head = Object.assign(document.createElement('p'), { textContent: result.passed ? `Accepted: ${PER_ROUND} points` : 'Refused: 0 points', className: 'title' });
    debrief.replaceChildren(head, Object.assign(document.createElement('p'), { textContent: words }), next);
    debrief.hidden = false;
    debrief.focus({ preventScroll: true });
    api.announce(`${head.textContent}. ${words}`);
  });

  start();
  return () => root.replaceChildren();
}
