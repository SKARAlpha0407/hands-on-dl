/** Behaviour of <LabCode>: the framework tabs and the copy button. */
import { copyCode } from './copy';
import { onFramework, setFramework, type Framework } from './framework';

class LabCode extends HTMLElement {
  #stop: (() => void) | null = null;

  connectedCallback() {
    const tabs = [...this.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
    if (tabs.length) {
      this.#stop = onFramework((framework) => {
        for (const tab of tabs) {
          const selected = tab.dataset.framework === framework;
          tab.setAttribute('aria-selected', String(selected));
          tab.tabIndex = selected ? 0 : -1;
        }
      });
      for (const tab of tabs) {
        tab.onclick = () => choose(tab);
        tab.onkeydown = (event) => {
          const target = neighbour(tabs, tabs.indexOf(tab), event);
          if (!target) return;
          event.preventDefault();
          choose(target);
          target.focus({ preventScroll: true });
        };
      }
    }
    const copy = this.querySelector<HTMLButtonElement>('[data-copy]');
    if (copy) copy.onclick = () => this.#copy(copy);
  }

  disconnectedCallback() {
    this.#stop?.();
  }

  #copy(button: HTMLButtonElement) {
    const code = [...this.querySelectorAll<HTMLElement>('.panel pre code')].find((node) => node.checkVisibility());
    const status = this.querySelector<HTMLElement>('[data-copied]');
    if (code && status) void copyCode(code, button, status);
  }
}

/** The tab that an arrow key, Home or End leads to. */
function neighbour(tabs: HTMLButtonElement[], index: number, event: KeyboardEvent) {
  if (event.altKey || event.ctrlKey || event.metaKey) return undefined;
  const last = tabs.length - 1;
  const targets: Record<string, number> = {
    ArrowRight: index === last ? 0 : index + 1,
    ArrowLeft: index === 0 ? last : index - 1,
    Home: 0,
    End: last,
  };
  return tabs[targets[event.key] ?? -1];
}

/** Every block on the page changes height, so hold the pressed tab where it is on the screen. */
function choose(tab: HTMLButtonElement) {
  const root = document.documentElement;
  const before = tab.getBoundingClientRect().top;
  root.style.overflowAnchor = 'none';
  setFramework(tab.dataset.framework as Framework);
  scrollBy({ top: tab.getBoundingClientRect().top - before, behavior: 'instant' });
  requestAnimationFrame(() => requestAnimationFrame(() => root.style.removeProperty('overflow-anchor')));
}

if (!customElements.get('lab-code')) customElements.define('lab-code', LabCode);
