/** Every page of the build: it loads, makes no noise, fits the screen, and can be used by everyone. */
import type { Page } from '@playwright/test';
import { BASE, LESSONS, ROUTES, exists, lessonId, routesWith } from './site';
import { axe, expect, needs, open, overflow, test, visitAll } from './test';

/** Text the reader has to squint at: under 14 px, the smallest size the contract allows. */
function smallText(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const found = new Set<string>();
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const element = walker.currentNode.parentElement!;
      if (!walker.currentNode.textContent!.trim() || element.closest('script, style, noscript, .visually-hidden')) continue;
      // Exponents and indices are smaller by nature, and diagrams have their own check in the validator.
      if (element.closest('.katex, sub, sup, svg') || !element.checkVisibility()) continue;
      const size = parseFloat(getComputedStyle(element).fontSize);
      if (size < 13.99) found.add(`${size} px: "${walker.currentNode.textContent!.trim().slice(0, 40)}"`);
    }
    return [...found].slice(0, 8);
  });
}

/** Buttons and fields too small for a thumb. Links and terms inside a sentence are exempt, as in WCAG. */
function smallTargets(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const found = new Set<string>();
    for (const element of document.querySelectorAll<HTMLElement>('button, summary, select, input, textarea, [role="tab"], a.button, nav a')) {
      if (!element.checkVisibility() || element.matches('.term, [type="hidden"], [type="file"]') || element.closest('.katex')) continue;
      const box = (element.closest('label') ?? element).getBoundingClientRect();
      if (box.width === 0 || (box.width >= 43.5 && box.height >= 43.5)) continue;
      const name = (element.getAttribute('aria-label') ?? element.textContent ?? '').trim().replace(/\s+/g, ' ').slice(0, 30);
      found.add(`${element.tagName.toLowerCase()} "${name}" is ${Math.round(box.width)} by ${Math.round(box.height)} px`);
    }
    return [...found].slice(0, 8);
  });
}

/** Labels that stick out of their diagram, where they would be cut off. */
function lostLabels(page: Page): Promise<string[]> {
  return page.evaluate(() => [...document.querySelectorAll<SVGTextElement>('figure svg text')].flatMap((label) => {
    const text = label.getBoundingClientRect();
    const frame = label.closest('svg[role="img"]')?.getBoundingClientRect();
    if (!frame || text.width === 0) return [];
    const outside = text.left < frame.left - 1 || text.right > frame.right + 1 || text.top < frame.top - 1 || text.bottom > frame.bottom + 1;
    return outside ? [`"${label.textContent!.trim()}" leaves its diagram`] : [];
  }));
}

for (const route of ROUTES) {
  test(`${route} loads and fits`, async ({ page, isMobile }) => {
    await open(page, route);
    await expect(page).toHaveTitle(/Hands on DL/);
    await expect(page.locator('h1')).toHaveCount(1);
    await expect(page.locator('main')).toHaveCount(1);
    await expect(page.locator('meta[name="description"]')).toHaveAttribute('content', /\S.{20,}/);
    await visitAll(page);
    // Soft, so that one run names everything that is wrong with a page.
    expect.soft(await overflow(page), 'sideways scrolling').toEqual([]);
    expect.soft(await smallText(page), 'text under 14 px').toEqual([]);
    expect.soft(await lostLabels(page), 'diagram labels').toEqual([]);
    if (isMobile) expect.soft(await smallTargets(page), 'targets under 44 px').toEqual([]);
  });

  test(`${route} is accessible in both themes @a11y`, async ({ page }) => {
    await open(page, route);
    await visitAll(page);
    // Closed parts are skipped by axe, so open them all.
    await page.evaluate(() => { for (const details of document.querySelectorAll('details')) details.open = true; });
    expect(await axe(page)).toEqual([]);
  });
}

test.describe('an address that does not exist', () => {
  test.use({ expected: /HTTP 404: .*\/nowhere\// });
  test('shows the 404 page, with a way back', async ({ page }) => {
    const response = await page.goto(`${BASE}/nowhere/at/all/`);
    expect(response?.status()).toBe(404);
    await expect(page.locator('h1')).toBeVisible();
    expect(await overflow(page)).toEqual([]);
    expect(await axe(page)).toEqual([]);
    await page.locator(`main a[href="${BASE}/"], main a[href="${BASE}/lessons/"]`).first().click();
    await expect(page.locator('h1')).toBeVisible();
    expect(page.url()).not.toContain('nowhere');
  });
});

test('a lesson can be read without JavaScript', async ({ browser }) => {
  needs(LESSONS[0], 'lessons');
  const context = await browser.newContext({ javaScriptEnabled: false });
  const page = await context.newPage();
  await page.goto(`${BASE}${LESSONS[0]}`);
  await expect(page.locator('h1')).toBeVisible();
  // Buttons that need a script are gone, and every quiz answer can still be opened.
  await expect(page.getByRole('button', { name: 'Check answer' })).toHaveCount(0);
  await page.getByText('Show the answer').first().click();
  await expect(page.locator('.answer-key[open] [data-explanation]').first()).toBeVisible();
  await context.close();
});

test('the way from the home page into a lesson', async ({ page, isMobile }) => {
  needs(exists('/lessons/') && LESSONS[0], 'page with all lessons');
  await open(page, '/');
  if (isMobile) await page.getByRole('button', { name: 'Menu' }).click();
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Lessons' }).click();
  await expect(page).toHaveURL(new RegExp(`${BASE}/lessons/$`));
  await page.locator(`main a[href="${BASE}${LESSONS[0]}"]`).first().click();
  await expect(page.locator('article[data-lesson]')).toBeVisible();
});

test('search finds a lesson, keeps the words in the address, and says when there is nothing', async ({ page }) => {
  needs(exists('/search/') && LESSONS[0], 'search page and lessons');
  await open(page, LESSONS[0]!);
  const title = (await page.locator('h1').innerText()).trim();
  await open(page, '/search/');
  await page.getByRole('searchbox').fill(title);
  const result = page.locator('[data-results] h2 a').filter({ hasText: title }).first();
  await expect(result).toHaveAttribute('href', `${BASE}${LESSONS[0]}`);
  expect(await axe(page, 'main')).toEqual([]);
  await page.reload(); // the address holds the words
  await expect(result).toBeVisible();
  await page.getByRole('searchbox').fill('qqxzv');
  await expect(page.locator('[data-count]')).toContainText('Nothing found');
  await expect(result).toBeHidden();
});

test('search quotes sentences, not buttons or exercise code', async ({ page }) => {
  needs(exists('/search/') && LESSONS[0], 'search page and lessons');
  for (const words of ['learning rate', 'exploding loss', 'your code here']) {
    await open(page, `/search/?q=${encodeURIComponent(words)}`);
    await expect(page.locator('[data-count]')).not.toBeEmpty();
    const text = await page.locator('[data-results]').innerText();
    expect(text, words).not.toMatch(/Solved|your code here|Try it\b/);
  }
});

test('commands on the setup page can be copied, and the notebook steps have an address', async ({ page, context }) => {
  needs(exists('/setup/'), 'setup page');
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await open(page, '/setup/#open-a-notebook');
  await expect(page.getByRole('heading', { name: 'Open a notebook', level: 2 })).toBeInViewport();
  await page.getByRole('button', { name: 'Copy: Command that checks the installation' }).click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe('python labs/cheatsheet/check_setup.py');
  await expect(page.getByRole('status').filter({ hasText: 'Code copied' })).toBeAttached();
  // Every command has a button of its own. The other blocks show what a program prints.
  expect(await page.locator('[data-setup] pre.astro-code').count()).toBe(await page.locator('[data-setup] [data-copy-block]').count());
});

test('an assignment gives out its files before the extras', async ({ page }) => {
  const route = routesWith(/id="starter-files"/)[0];
  needs(route, 'assignment with code');
  await open(page, route!);
  const headings = await page.locator('main h2').evaluateAll((all) => all.map((heading) => heading.id));
  expect(headings.indexOf('starter-files')).toBe(headings.indexOf('go-further') - 1);
});

test('the glossary can be filtered, and a link to a term finds it', async ({ page }) => {
  const lesson = routesWith(/\/glossary\/#[\w-]+"/).find((route) => LESSONS.includes(route));
  needs(exists('/glossary/') && lesson, 'glossary and a lesson with terms');
  await open(page, lesson!);
  const link = page.locator('#lesson-terms dt a').first();
  const term = (await link.innerText()).trim();
  await link.click();
  await expect(page.locator('dl > div:target dt')).toHaveText(term);
  await expect(page.locator('dl > div:target')).toBeInViewport();
  await page.getByLabel('Find a term').fill(term);
  await expect(page.locator('[data-words]:visible dt').getByText(term, { exact: true })).toHaveCount(1);
  await page.getByLabel('Find a term').fill('qqxzv');
  await expect(page.locator('[data-words]:visible')).toHaveCount(0);
  await expect(page.locator('[data-found]')).toContainText('No term');
});

test('every lesson leads on to the next one, and back', async ({ page }) => {
  needs(LESSONS[0], 'lesson');
  for (const route of LESSONS) {
    await open(page, route);
    const pager = page.getByRole('navigation', { name: 'Previous and next lesson' });
    await expect(pager.getByRole('link', { name: /Next lesson|last lesson/ }), route).toBeVisible();
    await expect(pager.getByRole('link', { name: /Previous lesson/ }), route).toHaveCount(lessonId(route).startsWith('00-') ? 0 : 1);
  }
  await page.getByRole('link', { name: /Previous lesson/ }).click();
  await expect(page).toHaveURL(/\/lessons\/\d\d-/);
});
