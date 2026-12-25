/** What the browser remembers: finished lessons, the theme, the framework, and a copy to take along. */
import { readFile } from 'node:fs/promises';
import { BASE, exists, LESSONS, lessonId, routesWith } from './site';
import { expect, needs, open, settle, test } from './test';

const lesson = LESSONS[0];
needs(lesson, 'lessons');

test('a finished lesson stays finished, here and on the progress page', async ({ page }) => {
  await open(page, lesson!);
  await page.getByRole('button', { name: 'Mark as done' }).click();
  await expect(page.getByRole('heading', { name: 'Lesson done' })).toBeVisible();
  await page.reload();
  await expect(page.locator('[data-done-badge]')).toBeVisible();

  needs(exists('/progress/'), 'progress page');
  await open(page, '/progress/');
  await expect(page.locator('[data-lessons-done]')).toHaveText('1');
  await expect(page.locator(`[data-row="${lessonId(lesson!)}"]`)).toContainText('Quiz');
  // The trail shows the whole course, with this lesson where it belongs.
  const dots = page.locator('[data-stop]');
  expect(await dots.count()).toBeGreaterThanOrEqual(22);
  await expect(page.locator('[data-stop][data-done]')).toHaveAttribute('data-stop', lessonId(lesson!));
  await expect(page.locator('[data-lead]')).toContainText(`1 of ${await dots.count()} lessons finished`);
  if (exists('/roadmap/')) {
    await open(page, '/roadmap/');
    await expect(page.locator('prereq-map [data-stop][data-done]')).toHaveAttribute('data-stop', lessonId(lesson!));
    await expect(page.locator(`prereq-map [data-stop="${lessonId(lesson!)}"]`)).toContainText(', done');
  }

  await open(page, lesson!);
  await page.getByRole('button', { name: 'Mark as not done' }).click();
  await page.reload();
  await expect(page.locator('[data-done-badge]')).toBeHidden();
});

test('progress can be downloaded, erased and added back', async ({ page }) => {
  needs(exists('/progress/'), 'progress page');
  await open(page, lesson!);
  await page.getByRole('button', { name: 'Mark as done' }).click();
  await open(page, '/progress/');

  const download = page.waitForEvent('download');
  await page.locator('#your-data').getByRole('button', { name: 'Download a copy' }).click();
  const copy = await (await download).path();
  expect(await readFile(copy, 'utf8')).toContain(lessonId(lesson!));

  // Edited exercise code and the framework are traces of study too. The theme is a setting.
  await page.evaluate(() => {
    localStorage.setItem('hodl:code:any/exercise', 'x = 1');
    localStorage.setItem('hodl:framework', 'tensorflow');
    localStorage.setItem('hodl:theme', 'light');
  });
  await page.getByRole('button', { name: 'Erase everything' }).click();
  await expect(page.getByRole('dialog')).toContainText('Your own code in 1 exercise goes too');
  await page.getByRole('dialog').getByRole('button', { name: 'Erase everything' }).click();
  await expect(page.locator('[data-empty]')).toBeVisible();
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.startsWith('hodl:')))).toEqual(['hodl:theme']);

  await page.locator('[data-file]').setInputFiles({ name: 'progress.json', mimeType: 'application/json', buffer: await readFile(copy) });
  await page.getByRole('dialog').getByRole('button', { name: 'Add it' }).click();
  await expect(page.locator('[data-lessons-done]')).toHaveText('1');
});

test('an assignment can be marked as done, and the mark can be taken back', async ({ page }) => {
  const route = routesWith(/data-assignment="[\w-]+"/)[0];
  needs(route, 'assignments');
  await open(page, route!);
  await page.getByRole('button', { name: 'Mark as done' }).click();
  await expect(page.getByRole('heading', { name: 'Assignment done' })).toBeVisible();
  const item = page.locator(`[data-item="${lessonId(route!)}"]`);
  await open(page, '/assignments/');
  await expect(item.locator('[data-done]')).toBeVisible();
  await item.locator(`a[href="${BASE}${route}"]`).click();
  await page.getByRole('button', { name: 'Mark as not done' }).click();
  await expect(page.locator('[data-done-badge]')).toBeHidden();
  await open(page, '/assignments/');
  await expect(item.locator('[data-done]')).toBeHidden();
});

test('after every lesson that is ready, the home page offers something one can do now', async ({ page }) => {
  await open(page, '/');
  const { ready, planned } = await page.locator('[data-home]').evaluate((home: HTMLElement) => ({ ready: JSON.parse(home.dataset.lessons!).map(({ id }: { id: string }) => id) as string[], planned: Number(home.dataset.planned) }));
  await page.evaluate((ids) => localStorage.setItem('hodl:v1', JSON.stringify({ version: 1, lessons: Object.fromEntries(ids.map((id) => [id, '2026-12-01'])) })), ready);
  await page.reload();
  const button = page.locator('[data-continue]');
  if (ready.length === planned) await expect(button).toHaveText(/capstone/);
  else {
    await expect(button).toHaveText(/assignment|Review|playground/);
    await expect(page.locator('[data-where]')).toContainText('More are being written.');
  }
  await button.click();
  await expect(page.locator('h1')).toBeVisible();
});

test('damaged or blocked storage does not break a page', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('hodl:v1', '{"lessons": {"01'));
  await open(page, lesson!);
  await expect(page.getByRole('button', { name: 'Mark as done' })).toBeVisible();
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', { get() { throw new DOMException('blocked', 'SecurityError'); } });
  });
  await open(page, lesson!);
  await page.getByRole('button', { name: 'Mark as done' }).click();
  await expect(page.getByRole('heading', { name: 'Lesson done' })).toBeVisible();
});

test('the theme is remembered and is there before the first paint', async ({ page, isMobile }) => {
  await open(page, '/');
  if (isMobile) await page.getByRole('button', { name: 'Menu' }).click();
  await page.locator('label:has(input[name="theme"][value="dark"])').click();
  await settle(page);
  const background = () => page.evaluate(() => getComputedStyle(document.documentElement).backgroundColor);
  const dark = await background();
  expect(dark).not.toBe('rgb(255, 255, 255)');
  // The colour is read when the HTML has been parsed and before any module has run.
  await page.addInitScript(() => addEventListener('DOMContentLoaded', () => {
    document.documentElement.dataset.firstPaint = getComputedStyle(document.documentElement).backgroundColor;
  }));
  await open(page, lesson!);
  await expect(page.locator('html')).toHaveAttribute('data-first-paint', dark);
  expect(await background()).toBe(dark);
});

test('the chosen framework is used on every page', async ({ page }) => {
  const labs = routesWith(/role="tablist"/).filter((route) => LESSONS.includes(route));
  needs(labs[0], 'lab code');
  await open(page, labs[0]!);
  await page.getByRole('tab', { name: 'TensorFlow' }).first().click();
  await open(page, labs.at(-1)!);
  const tab = page.getByRole('tab', { name: 'TensorFlow' }).first();
  await expect(tab).toHaveAttribute('aria-selected', 'true');
  await tab.press('ArrowLeft');
  await expect(page.getByRole('tab', { name: 'PyTorch' }).first()).toHaveAttribute('aria-selected', 'true');
});
