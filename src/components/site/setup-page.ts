/** The tabs of the setup page. The address remembers the system, and the first visit guesses it. */
const guess = (): string => {
  const text = navigator.userAgent;
  // Phones and tablets cannot run the labs, but Colab works there.
  if (/iphone|ipad|android/i.test(text) || (/macintosh/i.test(text) && navigator.maxTouchPoints > 1)) return 'colab';
  if (/windows/i.test(text)) return 'windows';
  if (/linux|x11|cros/i.test(text)) return 'linux';
  return 'macos';
};

export function initSetup(): void {
  const page = document.querySelector<HTMLElement>('[data-setup]');
  if (!page) return;
  const tabs = [...page.querySelectorAll<HTMLButtonElement>('[role="tab"]')];
  const panels = [...page.querySelectorAll<HTMLElement>('[data-panel]')];
  for (const panel of panels) {
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', `tab-${panel.id}`);
  }
  const choose = (id: string) => {
    for (const tab of tabs) {
      const on = tab.dataset.system === id;
      tab.setAttribute('aria-selected', String(on));
      tab.tabIndex = on ? 0 : -1;
    }
    for (const panel of panels) panel.hidden = panel.id !== id;
  };
  const asked = () => tabs.find((tab) => tab.dataset.system === location.hash.slice(1))?.dataset.system;

  for (const [i, tab] of tabs.entries()) {
    tab.addEventListener('click', () => {
      choose(tab.dataset.system!);
      // replaceState, because a real jump to the panel would scroll the tabs out of sight.
      history.replaceState(history.state, '', `#${tab.dataset.system}`);
    });
    tab.addEventListener('keydown', (event) => {
      const to = { ArrowRight: i + 1, ArrowLeft: i - 1 + tabs.length, Home: 0, End: tabs.length - 1 }[event.key];
      if (to === undefined) return;
      event.preventDefault();
      const next = tabs[to % tabs.length]!;
      next.focus();
      next.click();
    });
  }
  addEventListener('hashchange', () => { const id = asked(); if (id) choose(id); });
  choose(asked() ?? guess());
}
