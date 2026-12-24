/** The `test` that every spec uses. It fails a test when the page complains, whatever the test was about. */
import { AxeBuilder } from '@axe-core/playwright';
import { expect, test as base, type Page } from '@playwright/test';
import { BASE, PORT } from './site';

export { expect };

interface Options {
  /** Problems a test causes on purpose, such as a page that does not exist. */
  expected: RegExp | null;
  /** Other servers a test may use. Everything else on another server is a mistake: the site promises no tracking. */
  outside: RegExp | null;
}

export const test = base.extend<Options & { complaints: string[] }>({
  expected: [null, { option: true }],
  outside: [null, { option: true }],
  complaints: [async ({ page, expected, outside }, use) => {
    const complaints: string[] = [];
    const here = `http://127.0.0.1:${PORT}`;
    const note = (text: string) => { if (!expected?.test(text)) complaints.push(text); };
    page.on('console', (message) => {
      // A failed request is reported below, with its address.
      if (message.type() === 'error' && !message.text().startsWith('Failed to load resource')) note(`console error: ${message.text()}`);
    });
    page.on('pageerror', (error) => note(`uncaught error: ${error.stack ?? error.message}`));
    page.on('response', (response) => { if (response.status() >= 400) note(`HTTP ${response.status()}: ${response.url()}`); });
    page.on('requestfailed', (request) => {
      const reason = request.failure()?.errorText ?? '';
      if (reason !== 'net::ERR_ABORTED') note(`failed request: ${request.url()} ${reason}`);
    });
    page.on('request', (request) => {
      const url = request.url();
      if (/^(?:data|blob):/.test(url) || url.startsWith(`${here}/`)) return;
      if (!outside?.test(url)) note(`request to another server: ${url}`);
    });
    await use(complaints);
    expect(complaints, 'the page should stay quiet').toEqual([]);
  }, { auto: true }],
});

/**
 * For tests of something that this build may not have. A half-finished site on your computer skips them.
 * In CI the whole course has to be there, so there it is a failure: a skipped test proves nothing.
 */
export function needs(there: unknown, what: string): void {
  if (!there && process.env.CI) throw new Error(`The build has no ${what}, so this would test nothing.`);
  test.skip(!there, `the build has no ${what}`);
}

/** Opens a page of the site. `route` is written without the base path. */
export async function open(page: Page, route: string): Promise<void> {
  const response = await page.goto(`${BASE}${route}`);
  expect(response?.status(), route).toBe(200);
  await page.evaluate(() => document.fonts.ready);
}

/** Lets colour changes and other animations end, so that what is measured next is what stays. */
export async function settle(page: Page): Promise<void> {
  await page.evaluate(async () => {
    const frame = () => new Promise((done) => { requestAnimationFrame(done); });
    await frame();
    await frame();
    for (const animation of document.getAnimations()) {
      try {
        animation.finish();
      } catch {
        animation.cancel(); // one that never ends
      }
    }
    await frame();
  });
}

/** Scrolls through the whole page, so that everything that loads when it comes near the screen has loaded. */
export async function visitAll(page: Page): Promise<void> {
  await page.evaluate(async () => {
    const wait = () => new Promise((done) => { requestAnimationFrame(() => setTimeout(done, 15)); });
    for (let y = 0; y < document.documentElement.scrollHeight; y += innerHeight * 0.9) {
      scrollTo(0, y);
      await wait();
    }
    scrollTo(0, 0);
    await wait();
  });
  await page.waitForLoadState('networkidle');
}

/** Scrolls everything on the page out of sight, also on a short page. */
export async function scrollAway(page: Page): Promise<void> {
  await page.evaluate(() => {
    // An element, not padding: with less motion every style change waits for the next frame.
    const filler = document.createElement('div');
    filler.style.height = '3000px';
    document.body.append(filler);
    scrollTo({ top: document.documentElement.scrollHeight, behavior: 'instant' });
  });
}

/** How far the page scrolls sideways, and what sticks out. Empty when it fits. */
export function overflow(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const root = document.documentElement;
    const extra = root.scrollWidth - root.clientWidth;
    if (extra <= 0) return [];
    const clipped = (element: Element) => {
      for (let up = element.parentElement; up && up !== document.body; up = up.parentElement) {
        if (getComputedStyle(up).overflowX !== 'visible') return true;
      }
      return false;
    };
    const wide = [...document.body.querySelectorAll('*')]
      .filter((element) => element.getBoundingClientRect().right > root.clientWidth + 0.5 && !clipped(element))
      .map((element) => `${element.tagName.toLowerCase()}${element.id ? `#${element.id}` : ''}${typeof element.className === 'string' && element.className ? `.${element.className.trim().split(/\s+/).join('.')}` : ''}`);
    return [`the page is ${extra} px too wide`, ...new Set(wide)].slice(0, 8);
  });
}

const WCAG = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'];
/** The rules whose result depends on the theme. */
const COLOUR = ['color-contrast', 'link-in-text-block'];

/** Accessibility mistakes in both themes, one line each. Every rule runs once; the colour rules run twice. */
export async function axe(page: Page, scope?: string): Promise<string[]> {
  const found: string[] = [];
  for (const theme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme: theme, reducedMotion: 'reduce' });
    await settle(page);
    let builder = new AxeBuilder({ page });
    builder = theme === 'light' ? builder.withTags(WCAG) : builder.withRules(COLOUR);
    if (scope) builder = builder.include(scope);
    const { violations } = await builder.analyze();
    for (const { id, help, nodes } of violations) {
      for (const node of nodes.slice(0, 5)) {
        const detail = node.any[0]?.message ?? node.all[0]?.message ?? node.none[0]?.message ?? '';
        found.push(`${theme}: ${id} (${help}) at ${node.target.join(' ')}: ${detail}`);
      }
      if (nodes.length > 5) found.push(`${theme}: ${id}, and ${nodes.length - 5} more`);
    }
  }
  return found;
}
