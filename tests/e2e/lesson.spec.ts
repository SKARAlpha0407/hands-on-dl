/** What a reader touches while reading: the way in with the keyboard, the menu, word notes, and code to copy. */
import { lessonId, LESSONS, routesWith } from './site';
import { expect, needs, open, test } from './test';

needs(LESSONS[0], 'lessons');

test('the first Tab offers a way past the header', async ({ page }) => {
  await open(page, LESSONS[0]!);
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('main')).toBeFocused();
});

test('the menu on a phone opens, closes with Escape, and gives the focus back', async ({ page, isMobile }) => {
  test.skip(!isMobile, 'a large screen has no menu button');
  await open(page, LESSONS[0]!);
  const menu = page.getByRole('button', { name: 'Menu' });
  const links = page.getByRole('navigation', { name: 'Main' });
  await expect(links).toBeHidden();
  await menu.click();
  await expect(links).toBeVisible();
  await links.getByRole('link').first().focus();
  await page.keyboard.press('Escape');
  await expect(links).toBeHidden();
  await expect(menu).toBeFocused();
});

test('a word opens its note, and Escape closes it', async ({ page }) => {
  const route = LESSONS.find((lesson) => routesWith(/class="term"/).includes(lesson));
  needs(route, 'lesson that explains a word');
  await open(page, route!);
  const term = page.locator('main .term').first();
  const note = page.locator(`[id="${await term.getAttribute('popovertarget')}"]`);
  await expect(note).toBeHidden();
  await term.press('Enter');
  await expect(note.getByRole('link', { name: 'See it in the glossary' })).toBeVisible();
  const box = (await note.boundingBox())!;
  expect(box.x).toBeGreaterThanOrEqual(0);
  expect(box.x + box.width).toBeLessThanOrEqual(page.viewportSize()!.width);
  await page.keyboard.press('Escape');
  await expect(note).toBeHidden();
  await expect(term).toBeFocused();
});

test('the boxes of a lesson end on one line', async ({ page, isMobile }) => {
  test.skip(isMobile, 'on a phone everything is as wide as the screen');
  await open(page, LESSONS[0]!);
  const edges = await page.locator('[data-prose]').evaluate((prose) => {
    const boxes = '.callout, .key-idea, .fact, .details, .quiz-panel, .figure .canvas, .code-card, [data-game]';
    return [...prose.querySelectorAll(boxes)].filter((box) => box.checkVisibility() && box.parentElement?.closest(boxes) === null).map((box) => Math.round(box.getBoundingClientRect().right));
  });
  expect(edges.length).toBeGreaterThan(10);
  expect(Math.max(...edges) - Math.min(...edges)).toBeLessThanOrEqual(1);
});

test('a diagram shows all of itself on a phone', async ({ page, isMobile }) => {
  test.skip(!isMobile, 'a large screen has room');
  const routes = routesWith(/class="figure adapts/);
  needs(routes[0], 'diagram with a phone version');
  for (const route of routes) {
    await open(page, route);
    const hidden = await page.locator('.figure.adapts').evaluateAll((all) => all.flatMap((figure) => {
      const canvas = figure.querySelector('.canvas')!;
      const label = figure.querySelector('svg')?.getAttribute('aria-label') ?? '';
      const shown = [...canvas.children].filter((child) => child.checkVisibility());
      return shown.length === 1 && canvas.scrollWidth <= canvas.clientWidth + 1 ? [] : [`${label.slice(0, 50)}: ${canvas.scrollWidth} in ${canvas.clientWidth} px, ${shown.length} versions`];
    }));
    expect(hidden, route).toEqual([]);
  }
});

test('code is copied as it is, and the lab can be downloaded', async ({ page, context }) => {
  const route = LESSONS.find((lesson) => routesWith(/Download the full file/).includes(lesson));
  needs(route, 'lesson with lab code');
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await open(page, route!);
  const card = page.locator('lab-code').first();
  await card.getByRole('button', { name: 'Copy' }).first().click();
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  expect(copied.trim().split('\n').length).toBeGreaterThan(0);
  const download = page.waitForEvent('download');
  await card.getByRole('link', { name: 'Download the full file' }).first().click();
  const file = await download;
  expect(file.suggestedFilename()).toMatch(new RegExp(`^${lessonId(route!)}.*\\.py$`));
  const text = await (await file.createReadStream()).setEncoding('utf8').reduce((all: string, part: string) => all + part, '');
  expect(text).toContain(copied.trim().split('\n')[0]!);
});
