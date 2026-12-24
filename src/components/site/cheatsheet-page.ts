/** Behaviour of the cheatsheet: finding a task, showing one framework or both, and printing. */
import { plain } from './filter';

export function initCheatsheet(): void {
  const page = document.querySelector<HTMLElement>('[data-cheatsheet]');
  const form = page?.querySelector<HTMLFormElement>('[data-tools]');
  if (!page || !form) return;
  const words = form.querySelector<HTMLInputElement>('input[name="q"]')!;
  const found = form.querySelector<HTMLElement>('[data-found]')!;
  const nothing = page.querySelector<HTMLElement>('[data-nothing]')!;
  const topics = [...page.querySelectorAll<HTMLElement>('[data-topic]')];
  const parts = [...page.querySelectorAll<HTMLElement>('[data-part]')];

  const find = () => {
    const wanted = plain(words.value).split(/\s+/).filter(Boolean);
    for (const topic of topics) topic.hidden = !wanted.every((word) => topic.dataset.words!.includes(word));
    for (const part of parts) part.hidden = !part.querySelector('[data-topic]:not([hidden])');
    const count = topics.filter((topic) => !topic.hidden).length;
    nothing.hidden = count > 0;
    found.textContent = wanted.length ? `${count} of ${topics.length} shown` : '';
  };
  const view = () => { page.dataset.view = String(new FormData(form).get('view') ?? 'both'); };

  words.addEventListener('input', find);
  form.addEventListener('change', view);
  form.addEventListener('submit', (event) => event.preventDefault());
  form.querySelector('[data-print]')!.addEventListener('click', () => print());
  // A link to a section must work even when the search is hiding it.
  addEventListener('hashchange', () => {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (!target?.closest('[hidden]')) return;
    words.value = '';
    find();
    target.scrollIntoView();
  });
  find();
  view();
}
