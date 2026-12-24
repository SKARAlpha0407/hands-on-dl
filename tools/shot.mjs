// Takes a screenshot of a page from a server that is already running, after some clicks and key
// presses, and reports console errors, failed requests and sideways scrolling.
//
//   python3 tools/withlock.py chrome 2 -- node tools/shot.mjs /playground/ --width 360 --theme dark
//   ... node tools/shot.mjs /games/downhill/?seed=3 --click '[data-start]' --key ArrowRight --key Enter --wait 800 --only .game
//
// Run it with --help for every option. Exit code: 0 fine, 1 problems found on the page, 2 no screenshot.
import { mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { chromium } from '@playwright/test';

const HELP = `node tools/shot.mjs PATH [options]

PATH                a path on the site, such as /playground/, or a full http://localhost address
--base URL          address of the running server (default: $HODL_URL or http://localhost:4321)
--out FILE          where to save the PNG (default: a file in the temporary folder, printed at the end)
--width N           viewport width in CSS pixels (default 1280)
--height N          viewport height (default 900)
--theme light|dark  the site's own theme switch, set before the page loads (default light)
--motion            allow animation (default: the page is told to reduce motion)
--only SELECTOR     capture this element instead of the screen
--full              capture the whole page
--scale N           pixels per CSS pixel (default 1; use 2 to judge fine detail)

Actions, done in the order you write them, before the picture is taken:
--click SELECTOR    --hover SELECTOR    --focus SELECTOR    --scroll SELECTOR
--key KEY           a Playwright key name: Tab, Enter, ArrowRight, Shift+Tab
--fill SELECTOR=TEXT
--wait MS
--text SELECTOR     print the text of this element
--eval EXPRESSION   run JavaScript in the page and print its value, if it has one`;

const settings = { base: process.env.HODL_URL ?? 'http://localhost:4321', width: 1280, height: 900, theme: 'light', scale: 1 };
const actions = [];
let path = null;

function stop(message) {
  console.error(`${message}\nRun node tools/shot.mjs --help for the options.`);
  process.exit(2);
}

const args = process.argv.slice(2);
if (args.includes('--help') || args.length === 0) {
  console.log(HELP);
  process.exit(args.length === 0 ? 2 : 0);
}
while (args.length) {
  const arg = args.shift();
  if (!arg.startsWith('--')) {
    if (path !== null) stop(`Two paths given: ${path} and ${arg}`);
    path = arg;
    continue;
  }
  const name = arg.slice(2);
  if (name === 'full' || name === 'motion') {
    settings[name] = true;
    continue;
  }
  const value = args.shift();
  if (value === undefined) stop(`${arg} needs a value.`);
  if (['click', 'hover', 'focus', 'scroll', 'key', 'fill', 'wait', 'text', 'eval'].includes(name)) actions.push([name, value]);
  else if (['width', 'height', 'scale'].includes(name)) {
    settings[name] = Number(value);
    if (!(settings[name] > 0)) stop(`${arg} needs a number above 0, not ${value}`);
  } else if (['base', 'out', 'theme', 'only'].includes(name)) settings[name] = value;
  else stop(`Unknown option ${arg}.`);
}
if (path === null) stop('Which page? Give a path such as /playground/.');
if (!['light', 'dark'].includes(settings.theme)) stop(`--theme is light or dark, not ${settings.theme}`);

const address = new URL(path, settings.base).href;
const name = new URL(address).pathname.replace(/[^a-z0-9]+/gi, '-').replace(/^-|-$/g, '') || 'home';
const out = resolve(settings.out ?? join(tmpdir(), 'hodl-shots', `${name}-${settings.width}-${settings.theme}-${process.pid}.png`));

const browser = await chromium.launch();
const problems = [];
try {
  const context = await browser.newContext({
    viewport: { width: settings.width, height: settings.height },
    deviceScaleFactor: settings.scale,
    colorScheme: settings.theme,
    reducedMotion: settings.motion ? 'no-preference' : 'reduce',
    hasTouch: settings.width < 768,
  });
  await context.addInitScript((theme) => {
    try {
      localStorage.setItem('hodl:theme', theme);
    } catch { /* the colour scheme set above still applies */ }
  }, settings.theme);
  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  page.on('console', (message) => {
    if (message.type() === 'error' || message.type() === 'warning') problems.push(`console ${message.type()}: ${message.text()}`);
  });
  page.on('pageerror', (error) => problems.push(`page error: ${error.stack ?? error.message}`));
  page.on('requestfailed', (request) => {
    // A page that is still fetching something when the browser closes is not a problem.
    if (request.failure()?.errorText !== 'net::ERR_ABORTED') problems.push(`request failed: ${request.url()} ${request.failure()?.errorText}`);
  });
  page.on('response', (response) => {
    if (response.status() >= 400) problems.push(`HTTP ${response.status()}: ${response.url()}`);
  });

  await page.goto(address, { waitUntil: 'load', timeout: 30_000 }).catch((error) => {
    if (/ERR_CONNECTION_REFUSED/.test(error.message)) throw new Error(`No server answers at ${settings.base}. Start one with "npm run dev" or "npm run preview", or pass --base.`);
    throw error;
  });
  // The development server reloads a page once when it meets a package for the first time.
  await page.evaluate(() => document.fonts.ready).catch(async (error) => {
    if (!/Execution context was destroyed/.test(error.message)) throw error;
    await page.waitForLoadState('load');
    await page.evaluate(() => document.fonts.ready);
  });

  for (const [action, value] of actions) {
    if (action === 'click') await page.locator(value).first().click();
    else if (action === 'hover') await page.locator(value).first().hover();
    else if (action === 'focus') await page.locator(value).first().focus();
    else if (action === 'scroll') await page.locator(value).first().scrollIntoViewIfNeeded();
    else if (action === 'key') await page.keyboard.press(value);
    else if (action === 'wait') await page.waitForTimeout(Number(value));
    else if (action === 'text') console.log(`${value}: ${await page.locator(value).first().innerText()}`);
    else if (action === 'eval') {
      const result = await page.evaluate(value);
      if (result !== undefined) console.log(JSON.stringify(result));
    }
    else {
      const split = value.lastIndexOf('=');
      if (split < 1) throw new Error(`--fill needs SELECTOR=TEXT, not ${value}`);
      await page.locator(value.slice(0, split)).first().fill(value.slice(split + 1));
    }
  }
  if (settings.full) {
    // Pictures and editors load when they come near the screen, so pass by all of them first.
    await page.evaluate(async () => {
      for (let y = 0; y < document.documentElement.scrollHeight; y += innerHeight * 0.9) {
        scrollTo({ top: y, behavior: 'instant' });
        await new Promise((done) => { setTimeout(done, 40); });
      }
      const images = [...document.images].filter((image) => image.checkVisibility() && !image.complete);
      await Promise.race([Promise.all(images.map((image) => image.decode().catch(() => {}))), new Promise((done) => { setTimeout(done, 5000); })]);
      scrollTo({ top: 0, behavior: 'instant' });
    });
  }
  await page.waitForTimeout(150);

  const extra = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  if (extra > 0) problems.push(`the page scrolls sideways by ${extra} px at width ${settings.width}`);

  await mkdir(dirname(out), { recursive: true });
  if (settings.only) await page.locator(settings.only).first().screenshot({ path: out });
  else await page.screenshot({ path: out, fullPage: settings.full === true });

  console.log(out);
} catch (error) {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 2;
} finally {
  await browser.close();
}
for (const problem of new Set(problems)) console.error(`PROBLEM ${problem}`);
if (problems.length && !process.exitCode) process.exitCode = 1;
