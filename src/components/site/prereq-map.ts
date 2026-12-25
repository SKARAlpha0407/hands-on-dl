/** Behaviour of the roadmap: choosing a lesson lights up what it needs and what it opens up. */
import { getState, subscribe } from '../../lib/progress';
import { ancestors, opensUp, ranges } from './graph';

interface Stop { id: string; number: number; title: string; needs: string[]; opens: string[]; minutes: number; part: string; href: string | null }

class PrereqMap extends HTMLElement {
  #stop: (() => void) | null = null;

  connectedCallback(): void {
    const stops = JSON.parse(this.dataset.stops!) as Stop[];
    const byId = new Map(stops.map((stop) => [stop.id, stop]));
    const panel = this.querySelector<HTMLElement>('[data-panel]')!;
    const empty = [...panel.childNodes];
    const items = [...this.querySelectorAll<HTMLElement>('[data-stop]')];
    let chosen: string | null = null;

    /** The numbers, and on a wide screen the titles too. */
    const line = (kind: string, words: string, ids: readonly string[], titles = true) => {
      const text = document.createElement('p');
      const dot = document.createElement('span');
      dot.className = `dot ${kind}`;
      const lead = document.createElement('b');
      lead.textContent = `${words}: `;
      text.append(dot, lead);
      if (!titles) text.append(ranges(ids.map((id) => byId.get(id)!.number)));
      else ids.forEach((id, i) => {
        const title = document.createElement('span');
        title.className = 'title';
        title.textContent = ` ${byId.get(id)!.title}`;
        text.append(i ? ', ' : '', String(byId.get(id)!.number), title);
      });
      return text;
    };

    const choose = (id: string | null) => {
      chosen = id;
      this.toggleAttribute('data-chosen', id !== null);
      const before = id ? ancestors(stops, id) : new Set<string>();
      const needs = id ? byId.get(id)!.needs : [];
      const opens = id ? opensUp(stops, id) : [];
      for (const item of items) {
        const own = item.dataset.stop!;
        item.querySelector('button')!.setAttribute('aria-pressed', String(own === id));
        const role = needs.includes(own) ? 'needs' : before.has(own) ? 'before' : opens.includes(own) ? 'opens' : '';
        if (role) item.dataset.role = role;
        else delete item.dataset.role;
      }
      for (const edge of this.querySelectorAll<SVGPathElement>('.edge')) {
        const { from, to } = edge.dataset;
        edge.toggleAttribute('data-on', Boolean(id) && before.has(from!) && (to === id || before.has(to!)));
      }
      if (!id) return panel.replaceChildren(...empty);
      const stop = byId.get(id)!;
      const name = document.createElement('p');
      name.className = 'name';
      name.textContent = `Lesson ${stop.number}: ${stop.title}`;
      const lines = [name];
      if (needs.length) lines.push(line('needs', 'Uses directly', needs));
      else {
        const first = document.createElement('p');
        first.textContent = 'Needs nothing but a little Python. Begin here.';
        lines.push(first);
      }
      const earlier = [...before].filter((other) => !needs.includes(other)).sort();
      if (earlier.length) lines.push(line('before', 'And before those', earlier, false));
      if (opens.length) lines.push(line('opens', 'Opens up', opens));
      panel.replaceChildren(...lines);
    };

    for (const item of items) {
      item.querySelector('button')!.addEventListener('click', () => choose(chosen === item.dataset.stop ? null : item.dataset.stop!));
    }
    this.addEventListener('keydown', (event) => { if (event.key === 'Escape' && chosen) choose(null); });

    const showDone = () => {
      const { lessons } = getState();
      for (const item of items) {
        const done = Boolean(lessons[item.dataset.stop!]);
        item.toggleAttribute('data-done', done);
        item.querySelector('[data-done-text]')!.textContent = done ? ', done' : '';
      }
    };
    this.#stop = subscribe(showDone);
    showDone();
  }

  disconnectedCallback(): void {
    this.#stop?.();
  }
}
customElements.define('prereq-map', PrereqMap);
