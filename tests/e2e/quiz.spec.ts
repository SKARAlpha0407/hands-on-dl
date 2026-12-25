/** The end-of-lesson quiz and the quick checks, from the first question to the saved score. */
import type { Locator, Page } from '@playwright/test';
import { LESSONS, lessonWith, routesWith } from './site';
import { axe, expect, needs, open, test } from './test';

type Key =
  | { type: 'single'; correct: number }
  | { type: 'multi'; correct: number[] }
  | { type: 'numeric'; answer: number }
  | { type: 'order'; count: number };

const route = LESSONS.find((lesson) => routesWith(/data-quiz="/).includes(lesson));
needs(route, 'lesson with a quiz');

const keyOf = async (form: Locator) => JSON.parse((await form.getAttribute('data-key'))!) as Key;
const placeOf = (item: Locator) => item.evaluate((node) => [...node.parentElement!.children].indexOf(node));
/** The quiz question that is on the screen. */
const current = (page: Page) => page.locator('[data-quiz] form[data-question]:not([data-waiting])');
/** The best score of the quiz. The mini game on the same page has one of its own. */
const best = (page: Page) => page.locator('[data-quiz] [data-best]');

/** Answers the question that is on the screen, from the key that the page itself carries. */
async function answer(form: Locator, right: boolean): Promise<void> {
  const key = await keyOf(form);
  if (key.type === 'numeric') await form.getByLabel('Your answer').fill(String(right ? key.answer : key.answer + 1000));
  else if (key.type === 'order') {
    // Sorting by hand, one step at a time; then one step back for a wrong answer.
    for (let place = 0; place < key.count; place++) {
      const item = form.locator(`[data-choices] > [data-index="${place}"]`);
      for (let at = await placeOf(item); at > place; at = await placeOf(item)) await item.locator('[data-move="up"]').click();
    }
    if (!right) await form.locator('[data-choices] > [data-index="0"] [data-move="down"]').click();
  } else {
    const correct = [key.correct].flat();
    for (const input of await form.locator('input[name="answer"]').all()) {
      if (correct.includes(Number(await input.inputValue())) === right) {
        await input.check();
        if (key.type === 'single') break;
      }
    }
  }
  await form.getByRole('button', { name: 'Check answer' }).click();
  await expect(form).toHaveAttribute('data-result', right ? 'right' : 'wrong');
}

/** Takes the quiz to the end. Returns the number of questions. */
async function takeQuiz(page: Page, wrong: number[] = []): Promise<number> {
  const quiz = page.locator('[data-quiz]');
  const total = await quiz.locator('[data-trail] > li').count();
  for (let index = 0; index < total; index++) {
    await expect(quiz.locator('[data-count]')).toHaveText(`Question ${index + 1} of ${total}`);
    const form = current(page);
    await expect(form).toHaveCount(1);
    await answer(form, !wrong.includes(index));
    await form.getByRole('button', { name: index === total - 1 ? 'See how you did' : 'Next question' }).click();
  }
  return total;
}

/** Answers the quiz of a lesson up to its first question of this type, which stays open. */
async function goTo(page: Page, type: Key['type']): Promise<Locator> {
  const lesson = lessonWith(type, 'quiz');
  needs(lesson, `quiz with a question of type "${type}"`);
  await open(page, lesson!);
  const form = current(page);
  while ((await keyOf(form)).type !== type) {
    await answer(form, true);
    await form.getByRole('button', { name: 'Next question' }).click();
  }
  return form;
}

test('every question right: full marks, kept after a reload', async ({ page }) => {
  await open(page, route!);
  const total = await takeQuiz(page);
  await expect(page.getByRole('heading', { name: `You got ${total} of ${total}` })).toBeFocused();
  await page.reload();
  await page.getByRole('button', { name: 'Take the whole quiz again' }).or(page.locator('[data-quiz] [data-best]')).first().waitFor();
  await expect(page.locator('[data-quiz] [data-best]')).toHaveText(`Best score: ${total} of ${total}`);
});

test('two questions wrong: they can be tried again, and the score stands', async ({ page }) => {
  await open(page, route!);
  const total = await takeQuiz(page, [0, 2]);
  await expect(page.getByRole('heading', { name: `You got ${total - 2} of ${total}` })).toBeVisible();
  await page.getByRole('button', { name: 'Retry the 2 you missed' }).click();
  for (const label of ['Next question', 'See how you did']) {
    await answer(current(page), true);
    await current(page).getByRole('button', { name: label }).click();
  }
  await expect(page.getByRole('heading', { name: 'You fixed 2 of the 2 you missed' })).toBeVisible();
  await page.reload();
  await expect(page.locator('[data-quiz] [data-best]')).toHaveText(`Best score: ${total - 2} of ${total}`);
});

test('an unfinished quiz picks up where it was after a reload', async ({ page }) => {
  await open(page, route!);
  await answer(current(page), true);
  await current(page).getByRole('button', { name: 'Next question' }).click();
  await page.reload();
  await expect(page.locator('[data-count]')).toHaveText(/^Question 2 of/);
});

test('feedback is readable and accessible, right or wrong @a11y', async ({ page }) => {
  await open(page, route!);
  const check = page.locator('[data-quick-check]').first().locator('form');
  await answer(check, false);
  await expect(check.locator('[data-feedback]')).toContainText(/Not this time|Partly right/);
  await answer(current(page), true);
  await expect(page.locator('[data-quiz] [data-feedback]').first()).toContainText('That is right.');
  expect(await axe(page, '[data-quick-check]')).toEqual([]);
  expect(await axe(page, '[data-quiz]')).toEqual([]);

  await check.getByRole('button', { name: 'Try again' }).click();
  await answer(check, true);
});

test('checking without an answer asks for one', async ({ page }) => {
  await open(page, route!);
  const form = page.locator('[data-quick-check] form:has(input)').first();
  await form.getByRole('button', { name: 'Check answer' }).click();
  await expect(form.getByRole('alert')).not.toBeEmpty();
  await expect(form).not.toHaveAttribute('data-result');
});

test('text that is not a number is asked for again, not marked wrong', async ({ page }) => {
  const form = await goTo(page, 'numeric');
  const field = form.getByLabel('Your answer');
  await field.fill('a third');
  await field.press('Enter');
  await expect(form.getByRole('alert')).toContainText('not a number');
  await expect(field).toHaveAttribute('aria-invalid', 'true');
  await expect(field).toBeFocused();
  await expect(form).not.toHaveAttribute('data-result');
});

test('the keyboard is enough for a choice', async ({ page }) => {
  const lesson = lessonWith('single', 'checks');
  needs(lesson, 'quick check with one right answer');
  await open(page, lesson!);
  const form = page.locator('[data-quick-check] form:has(input[type="radio"])').first();
  await form.locator('input').first().focus();
  await page.keyboard.press('Space');
  await page.keyboard.press('Enter');
  await expect(form).toHaveAttribute('data-result', /right|wrong/);
  await expect(form.locator('[data-next]')).toBeFocused();
});

test('items can be put in order with the keyboard, and each move is spoken', async ({ page }) => {
  const form = await goTo(page, 'order');
  const items = form.locator('[data-choices] > li');
  const item = form.locator(`[data-index="${await items.first().getAttribute('data-index')}"]`);
  const down = item.locator('[data-move="down"]');
  await down.focus();
  await page.keyboard.press('ArrowDown');
  await page.keyboard.press('ArrowDown');
  expect(await placeOf(item)).toBe(2);
  await expect(down).toBeFocused();
  await expect(form.locator('[data-moved]')).toContainText(`now 3 of ${await items.count()}.`);
  await page.keyboard.press('ArrowUp');
  expect(await placeOf(item)).toBe(1);
});

test('items can be dragged, and Escape puts them back', async ({ page, isMobile }) => {
  test.skip(isMobile, 'this is about the mouse');
  const form = await goTo(page, 'order');
  const items = form.locator('[data-choices] > li');
  const last = form.locator(`[data-index="${await items.last().getAttribute('data-index')}"]`);
  await form.locator('[data-choices]').evaluate((list) => list.scrollIntoView({ block: 'center', behavior: 'instant' }));
  const drag = async () => {
    const from = (await last.boundingBox())!;
    const to = (await items.first().boundingBox())!;
    await page.mouse.move(from.x + 90, from.y + from.height / 2);
    await page.mouse.down();
    await page.mouse.move(from.x + 90, to.y - 4, { steps: 10 });
  };
  await drag();
  expect(await placeOf(last)).toBe(0);
  await page.keyboard.press('Escape');
  await page.mouse.up();
  expect(await placeOf(last)).toBe(await items.count() - 1);
  await drag();
  await page.mouse.up();
  expect(await placeOf(last)).toBe(0);
  await expect(form.locator('[data-moved]')).toContainText('now 1 of');
});

test('a missed question comes back the next day, and moves on once it is right', async ({ page }) => {
  await page.clock.setFixedTime(new Date(2027, 0, 11, 22, 30));
  await open(page, route!);
  await answer(page.locator('[data-quick-check]').first().locator('form'), false);
  await open(page, '/review/');
  const title = page.locator('[data-now] [data-title]');
  await expect(title).toHaveText('Nothing is due today');

  await page.clock.setFixedTime(new Date(2027, 0, 12, 7, 0));
  await page.reload();
  await expect(title).toHaveText('One question is ready');
  await page.getByRole('button', { name: 'Review 1 question' }).click();
  const form = page.locator('[data-stage] form');
  await answer(form, true);
  await expect(form.locator('[data-feedback]')).toContainText('It moves to box 2 and comes back in 3 days.');
  expect(await axe(page)).toEqual([]);
  await form.getByRole('button', { name: 'Finish' }).click();
  await expect(title).toHaveText('Review done: 1 of 1 right');
  await expect(page.locator('[data-box="2"]')).toHaveText('1 question');
});

test.describe('when the lesson pages cannot be loaded', () => {
  test.use({ expected: /failed request: .*\/lessons\// });
  test('the review page says so and forgets nothing', async ({ page }) => {
    await page.clock.setFixedTime(new Date(2027, 0, 11, 12, 0));
    await open(page, route!);
    await answer(page.locator('[data-quick-check]').first().locator('form'), false);
    await page.clock.setFixedTime(new Date(2027, 0, 12, 12, 0));
    await open(page, '/review/');
    await page.route('**/lessons/**', (request) => request.abort('internetdisconnected'));
    await page.getByRole('button', { name: 'Review 1 question' }).click();
    await expect(page.locator('[data-now] [data-title]')).toHaveText('The questions did not load');
    await page.unroute('**/lessons/**');
    await page.getByRole('button', { name: 'Try again' }).click();
    await expect(page.locator('[data-stage] form')).toBeVisible();
  });
});
