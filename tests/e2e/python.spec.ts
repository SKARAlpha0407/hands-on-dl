/** Python in the browser. Tests tagged @network need the internet: they download Pyodide from its CDN. */
import type { Locator, Page } from '@playwright/test';
import { BASE, LESSONS, routesWith } from './site';
import { expect, needs, open, test } from './test';

const route = LESSONS.find((lesson) => routesWith(/<py-runner[\s\S]*data-check/).includes(lesson));
needs(route, 'lesson with a coding exercise');

/** The first exercise of the page, with its editor loaded. */
async function exercise(page: Page): Promise<{ runner: Locator; editor: Locator; status: Locator }> {
  const runner = page.locator('py-runner:has([data-check])').first();
  await runner.scrollIntoViewIfNeeded();
  const editor = runner.locator('.cm-content');
  await expect(editor).toBeVisible();
  return { runner, editor, status: runner.locator('[data-status]') };
}

/** Replaces the code in the editor the way a person does: select everything, paste. */
async function paste(editor: Locator, code: string): Promise<void> {
  await editor.click();
  await editor.press('ControlOrMeta+a');
  await editor.evaluate((element, text) => {
    const data = new DataTransfer();
    data.setData('text/plain', text);
    element.dispatchEvent(new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true }));
  }, code);
}

test.describe('with the internet', () => {
  test.use({ outside: /^https:\/\/cdn\.jsdelivr\.net\/pyodide\/v314\.0\.8\// });
  test('an exercise runs, fails its checks, and is solved by its solution @network', async ({ page }) => {
    test.setTimeout(180_000);
    await open(page, route!);
    const { runner, editor, status } = await exercise(page);
    await runner.getByRole('button', { name: 'Check my code' }).click();
    await expect(status).toHaveText(/checks? passed\. Start with|^Stopped/, { timeout: 150_000 });
    await expect(runner.locator('[data-solved]')).toBeHidden();

    // Python is here now, so the rest is quick. An error names the learner's own line.
    await paste(editor, 'import numpy as np\nprint(np.arange(3))\nnp.ones(3) @ np.ones(4)');
    await runner.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(status).toHaveText(/line 3/);
    await expect(runner.locator('[data-output]')).toContainText('[0 1 2]');
    await expect(runner.locator('[data-output]')).not.toContainText('harness');

    await paste(editor, 'import torch');
    await runner.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(runner.locator('[data-output]')).toContainText('PyTorch does not run in the browser');

    await paste(editor, 'print("before")\nwhile True:\n    pass');
    await runner.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(runner.locator('[data-output]')).toContainText('before');
    await runner.getByRole('button', { name: 'Stop' }).click();
    await expect(status).toHaveText(/Stopped/);

    await runner.locator('details').filter({ hasText: 'Yours can look different' }).locator('summary').click();
    await paste(editor, await runner.locator('details[open] pre').last().innerText());
    await runner.getByRole('button', { name: 'Check my code' }).click();
    await expect(status).toHaveText(/Exercise solved\./, { timeout: 60_000 });
    await page.reload();
    await expect(page.locator('py-runner:has([data-check])').first().locator('[data-solved]')).toBeVisible();
  });
});

test.describe('without the internet', () => {
  test.use({ expected: /cdn\.jsdelivr\.net/, outside: /^https:\/\/cdn\.jsdelivr\.net\// });
  test('a run explains itself, and typed code is still there after a reload', async ({ page }) => {
    await page.route(/cdn\.jsdelivr\.net/, (request) => request.abort('internetdisconnected'));
    await open(page, route!);
    const { runner, editor, status } = await exercise(page);
    await paste(editor, 'print("mine")');
    await runner.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(status).toHaveText(/could not be downloaded|You are offline/, { timeout: 30_000 });
    await page.reload();
    await expect((await exercise(page)).editor).toHaveText('print("mine")');
  });
});

test('Python is only downloaded when somebody asks for it', async ({ page }) => {
  // Any request to the CDN would be a complaint: see `outside` in test.ts.
  await open(page, route!);
  const { editor } = await exercise(page);
  await editor.click();
  await page.waitForLoadState('networkidle');
});

test('Reset brings the starting code back, and can be undone', async ({ page }) => {
  await open(page, route!);
  const { runner, editor } = await exercise(page);
  const before = await editor.innerText();
  await paste(editor, 'print("mine")');
  await runner.getByRole('button', { name: 'Reset' }).click();
  expect(await editor.innerText()).toBe(before);
  await runner.getByRole('button', { name: 'Undo the reset' }).click();
  await expect(editor).toHaveText('print("mine")');
});

test('a second tab that was only read never undoes the work of the first', async ({ page, context }) => {
  const saved = () => page.evaluate(() => Object.entries(localStorage).filter(([key]) => key.startsWith('hodl:code:')).map(([, code]) => code));
  await open(page, route!);
  const reader = await context.newPage();
  await open(reader, route!);
  const other = (await exercise(reader)).editor;
  const before = await other.innerText();

  await paste((await exercise(page)).editor, 'print("mine")');
  await expect.poll(saved).toEqual(['print("mine")']);
  await expect(other).toHaveText('print("mine")'); // it follows along
  await reader.goto(`${BASE}/`); // leaving a page is when it saves
  expect(await saved()).toEqual(['print("mine")']);

  // The same the other way round: what was erased stays erased, also when a lesson is still open.
  await open(reader, route!);
  await expect((await exercise(reader)).editor).toHaveText('print("mine")');
  await open(page, '/progress/');
  await page.getByRole('button', { name: 'Erase everything' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Erase everything' }).click();
  await expect.poll(saved).toEqual([]);
  await expect.poll(() => (reader.locator('py-runner:has([data-check]) .cm-content').first().innerText())).toBe(before);
  await reader.goto(`${BASE}/`);
  expect(await saved()).toEqual([]);
});

test('whoever reaches the code with Tab before the editor is there goes on in the editor', async ({ page, isMobile }) => {
  test.skip(isMobile, 'this is about a real keyboard');
  await open(page, route!);
  // Focus from a script scrolls the block into view, which is what loads the editor.
  await page.locator('py-runner:has([data-check])').first().locator('[data-code] pre').focus();
  await expect(page.locator('py-runner:has([data-check])').first().locator('.cm-content')).toBeFocused();
});

test('the keyboard can get into the editor and out again', async ({ page, isMobile }) => {
  test.skip(isMobile, 'this is about a real keyboard');
  await open(page, route!);
  const { runner, editor } = await exercise(page);
  await editor.focus();
  await page.keyboard.press('ControlOrMeta+Home');
  await page.keyboard.press('Tab');
  await expect(editor).toBeFocused(); // Tab indents
  await page.keyboard.press('Escape');
  await expect(runner.locator('[data-tab-leaves]')).toBeVisible();
  await page.keyboard.press('Tab');
  await expect(runner.getByRole('button', { name: 'Run', exact: true })).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await expect(editor).toBeFocused();
});
