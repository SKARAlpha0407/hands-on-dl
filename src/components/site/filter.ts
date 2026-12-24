/**
 * Filters for the pages that list lessons, labs, games, quizzes, assignments, facts and terms.
 *
 * The page marks up:
 *   form[data-filter]                      fields named "q", "part" and "show"; an output [data-count]
 *   [data-list="lessons"]                  the list; the value says what "done" means, see DONE
 *   [data-entry][data-key][data-words]     one entry, with data-part and data-ready where they apply
 *   [data-group]                           a heading and its entries, hidden together
 *   [data-none]                            shown when nothing is left, with a button [data-clear]
 *
 * The choice is kept in the address, so a filtered list can be shared and survives going back.
 */
import { getState, subscribe, type State } from '../../lib/progress';

export interface Choice { q: string; part: string; show: string }
export interface Entry { key: string; words: string; part: string; ready: boolean }

/** What counts as done for each kind of list. */
export const DONE: Record<string, (state: Readonly<State>, key: string) => boolean> = {
  lessons: (state, key) => Boolean(state.lessons[key]),
  assignments: (state, key) => Boolean(state.assignments[key]),
  quizzes: (state, key) => Boolean(state.quizzes[key]),
  games: (state, key) => (state.games[key]?.stars ?? 0) > 0,
};

/** Without accents and in lower case, so that what is typed matches what is written. */
export const plain = (text: string): string => text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase();

export function matches(entry: Entry, choice: Choice, done: boolean): boolean {
  if (choice.part && entry.part !== choice.part) return false;
  if (choice.show === 'ready' && !entry.ready) return false;
  if (choice.show === 'todo' && (done || !entry.ready)) return false;
  if (choice.show === 'done' && !done) return false;
  return plain(choice.q).split(/\s+/).every((word) => entry.words.includes(word));
}

export function initFilter(): void {
  const form = document.querySelector<HTMLFormElement>('form[data-filter]');
  const list = document.querySelector<HTMLElement>('[data-list]');
  if (!form || !list) return;
  const kind = DONE[list.dataset.list!];
  const count = form.querySelector<HTMLElement>('[data-count]')!;
  const none = document.querySelector<HTMLElement>('[data-none]');
  const field = (name: string) => form.elements.namedItem(name) as HTMLInputElement | HTMLSelectElement | RadioNodeList | null;
  const names = ['q', 'part', 'show'] as const;
  /** A group of radio buttons cannot be set to an empty value the way a field can, so look for the button. */
  const put = (name: string, value: string) => {
    const control = field(name);
    if (control instanceof RadioNodeList) for (const radio of control as NodeListOf<HTMLInputElement>) radio.checked = radio.value === value;
    else if (control) control.value = value;
  };
  const rows = [...list.querySelectorAll<HTMLElement>('[data-entry]')].map((element) => ({
    element,
    entry: {
      key: element.dataset.key ?? '', part: element.dataset.part ?? '', ready: element.dataset.ready !== undefined,
      words: plain(element.dataset.words ?? element.textContent ?? ''),
    },
  }));
  const groups = [...list.querySelectorAll<HTMLElement>('[data-group]')];

  const read = (): Choice => ({ q: field('q')?.value.trim() ?? '', part: field('part')?.value ?? '', show: field('show')?.value ?? '' });
  function apply(): void {
    const choice = read();
    const state = getState();
    let shown = 0;
    for (const { element, entry } of rows) {
      const fits = matches(entry, choice, kind?.(state, entry.key) ?? false);
      element.hidden = !fits;
      if (fits) shown += 1;
    }
    for (const group of groups) group.hidden = !group.querySelector('[data-entry]:not([hidden])');
    count.textContent = shown === rows.length ? `All ${rows.length} shown` : `${shown} of ${rows.length} shown`;
    if (none) none.hidden = shown > 0;
  }
  function remember(): void {
    const address = new URL(location.href);
    for (const [name, value] of Object.entries(read())) {
      if (value) address.searchParams.set(name, value);
      else address.searchParams.delete(name);
    }
    history.replaceState(history.state, '', address);
  }
  function clear(): void {
    for (const name of names) put(name, '');
    apply();
    remember();
  }

  const asked = new URL(location.href).searchParams;
  for (const name of names) {
    const value = asked.get(name);
    if (value !== null) put(name, value);
    // An address with a choice that does not exist must not leave the menu empty or every button off.
    const control = field(name);
    if ((control instanceof HTMLSelectElement && control.selectedIndex < 0) || (control instanceof RadioNodeList && ![...control as NodeListOf<HTMLInputElement>].some((radio) => radio.checked))) put(name, '');
  }
  form.addEventListener('input', () => { apply(); remember(); });
  form.addEventListener('submit', (event) => event.preventDefault());
  none?.querySelector('[data-clear]')?.addEventListener('click', () => { clear(); form.querySelector<HTMLInputElement>('input[name="q"]')?.focus(); });
  // A link to one entry must work even when a filter is hiding it.
  addEventListener('hashchange', () => {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (!target || !list.contains(target)) return;
    clear();
    target.scrollIntoView();
  });
  subscribe(apply);
  apply();
}
