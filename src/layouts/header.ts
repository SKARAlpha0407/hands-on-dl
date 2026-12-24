/** Behaviour of the site header: the phone menu and the theme switch. */

type Theme = 'system' | 'light' | 'dark';
const KEY = 'hodl:theme';
/** The page background of each theme (--bg), for the browser's own toolbar. */
const TOOLBAR = { light: '#ffffff', dark: '#101a17' };

const asTheme = (value: unknown): Theme => (value === 'light' || value === 'dark' ? value : 'system');

function savedTheme(): Theme {
  try {
    return asTheme(localStorage.getItem(KEY));
  } catch {
    return asTheme(document.documentElement.dataset.theme);
  }
}

export function applyTheme(theme: Theme): void {
  const root = document.documentElement;
  if (theme === 'system') delete root.dataset.theme;
  else root.dataset.theme = theme;

  const dark = theme === 'dark' || (theme === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
  let meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  if (!meta) {
    meta = document.createElement('meta');
    meta.name = 'theme-color';
    document.head.append(meta);
  }
  meta.content = dark ? TOOLBAR.dark : TOOLBAR.light;

  for (const input of document.querySelectorAll<HTMLInputElement>('input[name="theme"]')) {
    input.checked = input.value === theme;
  }
}

function initTheme(): void {
  applyTheme(savedTheme());
  document.addEventListener('change', (event) => {
    const input = event.target;
    if (!(input instanceof HTMLInputElement) || input.name !== 'theme') return;
    const theme = asTheme(input.value);
    try {
      if (theme === 'system') localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, theme);
    } catch { /* storage is blocked: the choice lasts until the page is closed */ }
    applyTheme(theme);
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => applyTheme(savedTheme()));
  // Another tab changed the theme, or the browser restored this page from its back/forward cache.
  addEventListener('storage', (event) => {
    if (event.key === KEY || event.key === null) applyTheme(savedTheme());
  });
  addEventListener('pageshow', (event) => {
    if (event.persisted) applyTheme(savedTheme());
  });
}

function initMenu(): void {
  const button = document.querySelector<HTMLButtonElement>('button[aria-controls="site-menu"]');
  const panel = document.getElementById('site-menu');
  if (!button || !panel) return;
  const setOpen = (open: boolean) => button.setAttribute('aria-expanded', String(open));
  button.addEventListener('click', () => setOpen(button.getAttribute('aria-expanded') !== 'true'));
  for (const element of [button, panel]) {
    element.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape' || button.getAttribute('aria-expanded') !== 'true') return;
      setOpen(false);
      button.focus();
    });
  }
  addEventListener('pageshow', (event) => {
    if (event.persisted) setOpen(false);
  });
}

export function initHeader(): void {
  initTheme();
  initMenu();
}
