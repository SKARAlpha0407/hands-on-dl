/**
 * Behaviour of the search page. Pagefind finds the pages; this file asks it and shows what it finds. The
 * words and the kind are in the address, so a search can be shared and survives going back. Terms of the
 * glossary come from the page itself, so they show up at once, also while the index is loading.
 */
import { plain } from './filter';

interface Part { title: string; url: string; excerpt: string }
interface Result { url: string; excerpt: string; meta: { title?: string }; sub_results: Part[] }
interface Hit { data(): Promise<Result> }
interface Index {
  init(): Promise<void>;
  /** Null when a newer search has started. */
  debouncedSearch(words: string): Promise<{ results: Hit[] } | null>;
}
export interface Term { term: string; also: string[]; href: string }
export type Kind = 'lessons' | 'assignments' | 'games' | 'reference';

const STEP = 10;
const NAMES: Record<Kind, string> = { lessons: 'Lesson', assignments: 'Assignment', games: 'Game', reference: 'Reference' };

/** What a page is, from its address: /lessons/04-gradient-descent/ is a lesson, /cheatsheet/ is reference. */
export function kindOf(address: string): Kind {
  const [section, item] = address.replace(/[?#].*$/, '').split('/').filter(Boolean).slice(-2);
  return item && (section === 'lessons' || section === 'assignments' || section === 'games') ? section : 'reference';
}

/** Terms that hold every word, the ones that begin with what was typed first. */
export function findTerms(terms: readonly Term[], typed: string, most = 6): Term[] {
  const wanted = plain(typed).trim();
  if (wanted.length < 2) return [];
  const rank = ({ term, also }: Term) => {
    const names = [term, ...also].map(plain);
    if (names.includes(wanted)) return 0;
    if (names.some((name) => name.startsWith(wanted))) return 1;
    return names.some((name) => wanted.split(/\s+/).every((word) => name.includes(word))) ? 2 : 3;
  };
  return terms.map((term) => ({ term, order: rank(term) })).filter(({ order }) => order < 3)
    .sort((a, b) => a.order - b.order || a.term.term.localeCompare(b.term.term)).slice(0, most).map(({ term }) => term);
}

/**
 * Pagefind always tries to find something: when no page has "qqxzv", it offers pages with the word "q". A page
 * fits when a marked word shares its first three letters with a word that was typed.
 */
export function fits({ excerpt, sub_results }: Pick<Result, 'excerpt' | 'sub_results'>, typed: string): boolean {
  const marks = [excerpt, ...sub_results.map((part) => part.excerpt)].flatMap((text) => [...text.matchAll(/<mark>(.*?)<\/mark>/g)]).map(([, word]) => plain(word!));
  if (!marks.length) return true;
  const beginnings = plain(typed).split(/\s+/).filter(Boolean).map((word) => word.slice(0, 3));
  return beginnings.some((beginning) => marks.some((mark) => mark.replace(/^[^\p{L}\p{N}]+/u, '').startsWith(beginning)));
}

export function initSearch(): void {
  const page = document.querySelector<HTMLElement>('[data-search-page]');
  if (!page) return;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => page.querySelector<T>(`[data-${name}]`)!;
  const form = page.querySelector('form')!;
  const input = form.querySelector<HTMLInputElement>('input[type="search"]')!;
  const [count, list, more, glossary, start] = [part('count'), part('results'), part('more'), part('terms'), part('start')];
  const terms = JSON.parse(document.getElementById('search-terms')!.textContent!) as Term[];

  let loading: Promise<Index> | undefined;
  /** The index is made after the build, so it is not something the bundler could know about. */
  const index = () => (loading ??= import(/* @vite-ignore */ page.dataset.index!).then(async (module: Index) => {
    await module.init();
    return module;
  }));
  let latest = 0;
  let found: Hit[] = [];

  const link = (text: string, href: string) => {
    const anchor = document.createElement('a');
    anchor.href = href;
    anchor.textContent = text;
    return anchor;
  };
  function entry({ url, excerpt, meta, sub_results }: Result): HTMLElement {
    const item = document.createElement('li');
    const kind = document.createElement('p');
    kind.className = 'kind';
    kind.textContent = NAMES[kindOf(url)];
    const title = document.createElement('h2');
    title.append(link(meta.title ?? url, url));
    const text = document.createElement('p');
    text.innerHTML = excerpt; // Pagefind escapes the text of our own pages and adds <mark>.
    item.append(kind, title, text);
    // Headings inside the page, so that a long lesson opens at the right place.
    const sections = sub_results.filter((section) => section.url !== url).slice(0, 3);
    if (sections.length) {
      const parts = document.createElement('ul');
      parts.setAttribute('role', 'list');
      for (const section of sections) {
        const row = document.createElement('li');
        row.append(link(section.title, section.url));
        parts.append(row);
      }
      item.append(parts);
    }
    return item;
  }

  async function show(run: number): Promise<void> {
    const from = list.childElementCount;
    const next = await Promise.all(found.slice(from, from + STEP).map((hit) => hit.data()));
    if (run !== latest) return;
    const items = next.map(entry);
    list.append(...items);
    more.hidden = list.childElementCount >= found.length;
    if (from > 0) items[0]?.querySelector('a')?.focus();
  }

  function showTerms(words: string): void {
    const hits = findTerms(terms, words);
    glossary.hidden = hits.length === 0;
    glossary.querySelector('ul')!.replaceChildren(...hits.map(({ term, href }) => {
      const row = document.createElement('li');
      row.append(link(term, href));
      return row;
    }));
  }

  async function search(): Promise<void> {
    const words = input.value.trim();
    const kind = String(new FormData(form).get('in') ?? '') as Kind | '';
    const run = ++latest;
    const address = new URL(location.href);
    for (const [name, value] of [['q', words], ['in', kind]] as const) {
      if (value) address.searchParams.set(name, value);
      else address.searchParams.delete(name);
    }
    history.replaceState(history.state, '', address);
    start.hidden = Boolean(words);
    showTerms(words);
    if (!words) {
      list.replaceChildren();
      more.hidden = true;
      count.textContent = '';
      return;
    }
    try {
      const answer = await (await index()).debouncedSearch(words);
      if (!answer || run !== latest) return;
      let hits = answer.results;
      if (kind) {
        const addresses = await Promise.all(hits.map(async (hit) => (await hit.data()).url));
        if (run !== latest) return;
        hits = hits.filter((_, i) => kindOf(addresses[i]!) === kind);
      }
      // The best matches come first, so when none of the first ones fits, none does.
      const best = await Promise.all(hits.slice(0, STEP).map((hit) => hit.data()));
      if (run !== latest) return;
      found = best.some((result) => fits(result, words)) ? hits : [];
      list.replaceChildren();
      count.textContent = found.length > 0 ? `${found.length} ${found.length === 1 ? 'page' : 'pages'} for "${words}"`
        : kind && hits.length < answer.results.length ? `Nothing found for "${words}" here, but there is something under Everything.`
        : `Nothing found for "${words}". Try fewer words, or another word for the same thing.`;
      await show(run);
    } catch (error) {
      loading = undefined; // so that the next key press tries again
      if (run !== latest) return;
      list.replaceChildren();
      more.hidden = true;
      count.textContent = import.meta.env.DEV
        ? 'The search index is made by "npm run build", so search does not work on the development server. Try "npm run preview".'
        : 'The search index did not load. Check your connection, then try again.';
      if (!import.meta.env.DEV) console.warn(error);
    }
  }

  const asked = new URLSearchParams(location.search);
  input.value = asked.get('q') ?? '';
  const kind = form.querySelector<HTMLInputElement>(`input[name="in"][value="${CSS.escape(asked.get('in') ?? '')}"]`);
  if (kind) kind.checked = true;
  form.addEventListener('input', () => void search());
  form.addEventListener('submit', (event) => { event.preventDefault(); void search(); });
  more.addEventListener('click', () => void show(latest));
  for (const idea of start.querySelectorAll<HTMLButtonElement>('button')) {
    idea.addEventListener('click', () => {
      input.value = idea.textContent!.trim();
      input.focus();
      void search();
    });
  }
  if (input.value) void search();
}
