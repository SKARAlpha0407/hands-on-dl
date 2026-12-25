/** The neural network playground: it trains, remembers its settings in the address, and rests when nobody looks. */
import type { Page } from '@playwright/test';
import { exists } from './site';
import { axe, expect, needs, open, scrollAway, test } from './test';

needs(exists('/playground/'), 'playground');

/** Epochs trained in half a second. */
const speed = async (page: Page) => {
  const before = await epochs(page);
  await page.waitForTimeout(500);
  return (await epochs(page)) - before;
};
const epochs = async (page: Page) => Number((await page.locator('[data-epoch]').innerText()).replace(/\D/g, ''));

test('trains, pauses, and stands still off-screen', async ({ page }) => {
  await open(page, '/playground/');
  const run = page.locator('[data-run]');
  await run.press('Enter');
  await expect.poll(() => epochs(page), { timeout: 20_000 }).toBeGreaterThan(10);

  await scrollAway(page);
  await expect.poll(() => speed(page)).toBe(0);
  await page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' }));
  await expect.poll(() => speed(page)).toBeGreaterThan(0);
  await run.press('Enter');
  expect(await speed(page)).toBe(0);
});

test('the skip link leaves the setup and the training alone', async ({ page }) => {
  await open(page, '/playground/#data=moons&hidden=6.6&act=relu&opt=adam');
  await page.locator('[data-step]').press('Enter');
  expect(await epochs(page)).toBe(1);
  await page.getByRole('link', { name: 'Skip to content' }).press('Enter');
  await expect(page.locator('main')).toBeFocused();
  await expect(page).toHaveURL(/#data=moons.*hidden=6\.6/); // the address holds the setup again
  expect(await epochs(page)).toBe(1);
  await expect(page.locator('[name="data"][value="moons"]')).toBeChecked();
});

test('the address keeps the settings, so a lesson can link to a setup @a11y', async ({ page }) => {
  await open(page, '/playground/#data=corners&hidden=none&in=x1.x2.x1x2');
  await expect(page.locator('[name="data"][value="corners"]')).toBeChecked();
  await expect(page.locator('[data-layer-count]')).toHaveText(/^(?:No|0) /i);
  await page.locator('label:has([name="data"][value="moons"])').click();
  await page.locator('[data-more-layers]').click();
  await expect(page).toHaveURL(/data=moons.*hidden=\d/);
  await page.reload();
  await expect(page.locator('[name="data"][value="moons"]')).toBeChecked();
  await expect(page.locator('[data-layer-count]')).toHaveText(/^1 /);
  expect(await axe(page, '[data-playground]')).toEqual([]);
});
