/** Every mini game starts, fits, pauses, survives a theme change and a restart, and cleans up after itself. */
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Page } from '@playwright/test';
import { DIST, GAMES } from './site';
import { axe, expect, needs, open, overflow, scrollAway, test } from './test';

needs(GAMES.size, 'mini games');

/** Opens the page of a game and starts it with the keyboard. The seed makes every run the same. */
async function start(page: Page, slug: string, route: string) {
  await open(page, `${route}?seed=1`);
  const game = page.locator(`[data-game="${slug}"]`).first();
  await expect(game).toHaveAttribute('data-ready', '');
  await game.getByRole('button', { name: 'Start' }).press('Enter');
  const stage = game.locator('[data-stage]');
  await expect(stage).toBeVisible();
  return { game, stage };
}

/**
 * Counts what a page keeps alive outside the elements of a game: listeners on the window and the document,
 * observers, intervals and animation frames. A game that forgets one adds to these numbers on every restart.
 */
function countWhatLives(): void {
  const live = { listeners: new Set<string>(), observers: new Set<object>(), intervals: new Set<number>(), frames: new Set<number>() };
  const names = new Map<object, number>();
  const nameOf = (thing: object) => names.get(thing) ?? (names.set(thing, names.size), names.size - 1);
  const isPage = (target: unknown) => target === window || target === document || target === document.documentElement || target === document.body || target instanceof MediaQueryList;
  const { addEventListener: add, removeEventListener: remove } = EventTarget.prototype;
  const label = (target: object, type: string, listener: object, options: unknown) =>
    `${type} ${nameOf(target)} ${nameOf(listener)} ${typeof options === 'object' && options ? Boolean((options as AddEventListenerOptions).capture) : Boolean(options)}`;
  EventTarget.prototype.addEventListener = function (this: EventTarget | undefined, type: string, listener: any, options?: any) {
    const target = this ?? window;
    if (isPage(target) && listener && !options?.once && !options?.signal?.aborted) {
      const name = label(target, type, listener, options);
      live.listeners.add(name);
      if (options?.signal) add.call(options.signal, 'abort', () => live.listeners.delete(name));
    }
    return add.call(target, type, listener, options);
  };
  EventTarget.prototype.removeEventListener = function (this: EventTarget | undefined, type: string, listener: any, options?: any) {
    const target = this ?? window;
    if (isPage(target) && listener) live.listeners.delete(label(target, type, listener, options));
    return remove.call(target, type, listener, options);
  };
  for (const Observer of [IntersectionObserver, MutationObserver, ResizeObserver]) {
    const { observe, disconnect } = Observer.prototype as any;
    Object.assign(Observer.prototype, {
      observe(this: object, ...args: unknown[]) { live.observers.add(this); return observe.apply(this, args); },
      disconnect(this: object) { live.observers.delete(this); return disconnect.call(this); },
    });
  }
  const { setInterval: every, clearInterval: stopEvery, requestAnimationFrame: frame, cancelAnimationFrame: cancel } = window;
  Object.assign(window, {
    setInterval: (...args: Parameters<typeof setInterval>) => { const id = every(...args) as unknown as number; live.intervals.add(id); return id; },
    clearInterval: (id: number) => { live.intervals.delete(id); stopEvery(id); },
    requestAnimationFrame: (fn: FrameRequestCallback) => { const id = frame((now) => { live.frames.delete(id); fn(now); }); live.frames.add(id); return id; },
    cancelAnimationFrame: (id: number) => { live.frames.delete(id); cancel(id); },
    whatLives: () => ({ listeners: live.listeners.size, observers: live.observers.size, intervals: live.intervals.size, frames: live.frames.size }),
  });
}

for (const [slug, route] of GAMES) {
  test(`${slug} starts, fits and can be restarted`, async ({ page }) => {
    const { game, stage } = await start(page, slug, route);
    expect(await stage.evaluate((element) => element.childElementCount)).toBeGreaterThan(0);
    // The Start button is gone, so the keyboard has to be somewhere useful.
    expect(await stage.evaluate((element) => element.contains(document.activeElement))).toBe(true);
    expect(await overflow(page)).toEqual([]);
    // Its own style sheet is here, and no other game's.
    expect(await page.locator('style[data-game-style]').evaluateAll((all) => all.map((style) => (style as HTMLElement).dataset.gameStyle))).toEqual([slug]);

    // Something in the game can be reached with the keyboard.
    const controls = stage.locator('button:visible, input:visible, select:visible, [tabindex="0"]:visible');
    expect(await controls.count()).toBeGreaterThan(0);

    await page.emulateMedia({ colorScheme: 'dark' });
    await page.emulateMedia({ colorScheme: 'light' });
    await game.getByRole('button', { name: 'Restart' }).click();
    await expect(stage).toBeVisible();
    await expect(game.locator('[data-problem]')).toBeHidden();
  });

  // The rules above the game close when it starts, and everything below them moves up.
  for (const [where, share] of [['high up', 0.2], ['in the middle', 0.5], ['low down', 0.85]] as const) {
    test(`${slug} is on the screen after pressing Start ${where}`, async ({ page }) => {
      await open(page, `${route}?seed=1`);
      const game = page.locator(`[data-game="${slug}"]`).first();
      await expect(game).toHaveAttribute('data-ready', '');
      const button = game.getByRole('button', { name: 'Start' });
      await button.evaluate((element, part) => {
        const { top, height } = element.getBoundingClientRect();
        scrollBy({ top: top + height / 2 - innerHeight * part, behavior: 'instant' });
      }, share);
      const box = (await button.boundingBox())!;
      await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
      const stage = game.locator('[data-stage]');
      await expect(stage).toBeVisible();
      const { top, bottom, screen } = await stage.evaluate((element) => ({ ...element.getBoundingClientRect().toJSON(), screen: innerHeight }));
      expect(top, 'the top of the game').toBeGreaterThanOrEqual(0);
      // All of it fits, or it begins at the top of the screen.
      if (bottom > screen) expect(top).toBeLessThan(40);
    });
  }

  test(`${slug} is accessible while it is played @a11y`, async ({ page }) => {
    await start(page, slug, route);
    expect(await axe(page, `[data-game="${slug}"]`)).toEqual([]);
  });

  test(`${slug} pauses off-screen and leaves nothing running`, async ({ page }) => {
    await page.addInitScript(countWhatLives);
    const { game, stage } = await start(page, slug, route);
    const count = async () => {
      await page.waitForTimeout(300);
      return page.evaluate(() => (window as unknown as { whatLives(): Record<string, number> }).whatLives());
    };
    const before = await count();
    for (let again = 0; again < 3; again++) await game.getByRole('button', { name: 'Restart' }).click();
    for (const [what, number] of Object.entries(await count())) expect(number, `${what} alive after three restarts`).toBeLessThanOrEqual(before[what]!);

    await scrollAway(page);
    await expect(stage).toHaveAttribute('data-paused', '');
    await stage.evaluate((element) => element.scrollIntoView({ behavior: 'instant' }));
    await expect(stage).not.toHaveAttribute('data-paused');
  });
}

test('pages without a game do not carry the styles of games', () => {
  const sheets = readdirSync(join(DIST, '_astro')).filter((name) => name.endsWith('.css'));
  expect(sheets.length).toBeGreaterThan(0);
  expect(sheets.filter((name) => /\.game-[a-z]/.test(readFileSync(join(DIST, '_astro', name), 'utf8')))).toEqual([]);
});

test.describe('a game that breaks', () => {
  test.use({ expected: /planted/ });
  test('says so, and can be tried again', async ({ page }) => {
    const { game, stage } = await start(page, ...[...GAMES][0]!);
    await stage.evaluate((element) => element.firstElementChild!.addEventListener('click', () => { throw new Error('planted'); }));
    await stage.evaluate((element) => (element.firstElementChild as HTMLElement).click());
    await expect(game.getByRole('alert')).toContainText('Something in this game broke');
    await expect(stage).toBeHidden();
    await game.getByRole('button', { name: 'Try again' }).click();
    await expect(stage).toBeVisible();
  });
});
