/** Behaviour of a lesson page: "mark as done", and the current section in the table of contents. */
import { initFinish } from './finish';

function initCurrentSection(): void {
  const links = new Map<string, HTMLAnchorElement[]>();
  for (const link of document.querySelectorAll<HTMLAnchorElement>('.toc-list a')) {
    const slug = decodeURIComponent(link.hash.slice(1));
    links.set(slug, [...(links.get(slug) ?? []), link]);
  }
  const targets = [...links.keys()].map((slug) => document.getElementById(slug)).filter((el) => el !== null);
  if (!targets.length) return;

  let current = '';
  const update = () => {
    // The section being read is the last one whose heading has passed the top third of the window.
    const line = innerHeight / 3;
    let slug = '';
    for (const target of targets) {
      if (target.getBoundingClientRect().top > line) break;
      slug = target.id;
    }
    if (scrollY + innerHeight >= document.documentElement.scrollHeight - 2) slug = targets.at(-1)!.id;
    if (slug === current) return;
    for (const link of links.get(current) ?? []) link.removeAttribute('aria-current');
    for (const link of links.get(slug) ?? []) link.setAttribute('aria-current', 'location');
    current = slug;
  };
  let queued = false;
  const queue = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; update(); });
  };
  addEventListener('scroll', queue, { passive: true });
  addEventListener('resize', queue, { passive: true });
  update();

  // On a phone the list covers the text it points to, so choosing an entry closes it.
  const phone = document.querySelector<HTMLDetailsElement>('.toc-phone');
  phone?.addEventListener('click', (event) => {
    if ((event.target as Element).closest('a')) phone.open = false;
  });
}

export function initLesson(): void {
  const id = document.querySelector<HTMLElement>('[data-lesson]')?.dataset.lesson;
  if (id) initFinish('lesson', id);
  initCurrentSection();
}
