/** Behaviour of the search page. The words are in the address, so a search can be shared and survives going back. */

interface Part { title: string; url: string; excerpt: string }
interface Result { url: string; excerpt: string; meta: { title?: string }; sub_results: Part[] }
interface Index {
  init(): Promise<void>;
  /** Null when a newer search has started. */
  debouncedSearch(words: string): Promise<{ results: { data(): Promise<Result> }[] } | null>;
}
const STEP = 10;

export function initSearch(): void {
  const page = document.querySelector<HTMLElement>('[data-search-page]');
  if (!page) return;
  const form = page.querySelector('form')!;
  const input = form.querySelector('input')!;
  const count = page.querySelector<HTMLElement>('[data-count]')!;
  const list = page.querySelector<HTMLElement>('[data-results]')!;
  const more = page.querySelector<HTMLButtonElement>('[data-more]')!;

  let loading: Promise<Index> | undefined;
  /** The index is made after the build, so it is not something the bundler could know about. */
  const index = () => (loading ??= import(/* @vite-ignore */ page.dataset.index!).then(async (module: Index) => {
    await module.init();
    return module;
  }));

  let latest = 0;
  let found: { data(): Promise<Result> }[] = [];

  function entry({ url, excerpt, meta, sub_results }: Result): HTMLElement {
    const item = document.createElement('li');
    const link = (text: string, href: string) => {
      const anchor = document.createElement('a');
      anchor.href = href;
      anchor.textContent = text;
      return anchor;
    };
    const title = document.createElement('h2');
    title.append(link(meta.title ?? url, url));
    const text = document.createElement('p');
    text.innerHTML = excerpt; // Pagefind escapes the text of our own pages and adds <mark>.
    item.append(title, text);
    // Headings inside the page, so that a long lesson opens at the right place.
    const sections = sub_results.filter((part) => part.url !== url).slice(0, 3);
    if (sections.length) {
      const parts = document.createElement('ul');
      parts.setAttribute('role', 'list');
      for (const part of sections) {
        const row = document.createElement('li');
        row.append(link(part.title, part.url));
        parts.append(row);
      }
      item.append(parts);
    }
    return item;
  }

  async function show(run: number): Promise<void> {
    const from = list.childElementCount;
    const next = await Promise.all(found.slice(from, from + STEP).map((result) => result.data()));
    if (run !== latest) return;
    const items = next.map(entry);
    list.append(...items);
    more.hidden = list.childElementCount >= found.length;
    if (from > 0) items[0]?.querySelector('a')?.focus();
  }

  async function search(): Promise<void> {
    const words = input.value.trim();
    const run = ++latest;
    const address = new URL(location.href);
    if (words) address.searchParams.set('q', words);
    else address.searchParams.delete('q');
    history.replaceState(history.state, '', address);
    if (!words) {
      list.replaceChildren();
      more.hidden = true;
      count.textContent = '';
      return;
    }
    try {
      const answer = await (await index()).debouncedSearch(words);
      if (!answer || run !== latest) return;
      found = answer.results;
      list.replaceChildren();
      count.textContent = found.length === 0 ? `Nothing found for "${words}". Try fewer words, or another word for the same thing.`
        : `${found.length} ${found.length === 1 ? 'page' : 'pages'} for "${words}"`;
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

  input.value = new URLSearchParams(location.search).get('q') ?? '';
  input.addEventListener('input', () => void search());
  form.addEventListener('submit', (event) => { event.preventDefault(); void search(); });
  more.addEventListener('click', () => void show(latest));
  if (input.value) void search();
}
