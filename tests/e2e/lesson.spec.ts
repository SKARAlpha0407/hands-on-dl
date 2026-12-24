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
