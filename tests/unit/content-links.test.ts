/** Small built sites, right and wrong, for tools/check-links.mjs. */
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { checkLinks, cleanBase, detectBase } from '../../tools/check-links.mjs';

const page = (body: string, head = '') =>
  `<!DOCTYPE html><html lang="en"><head><link rel="stylesheet" href="/repo/_astro/site.css">${head}</head><body>${body}</body></html>`;

const GOOD: Record<string, string> = {
  'index.html': page(
    '<a href="/repo/lessons/01-a/">A</a> <a href="/repo/lessons/01-a/#part">B</a> <a href="#here">C</a><p id="here"></p>'
    + '<a href="https://example.com/x">D</a> <a href="mailto:a@example.com">E</a> <img src="/repo/a%20b.png" srcset="/repo/a%20b.png 1x, /repo/a%20b.png 2x" alt="">',
    '<link rel="canonical" href="https://me.example/repo/">',
  ),
  'lessons/01-a/index.html': page('<h2 id="part">Part</h2> <a href="../../">Up</a> <svg><defs><g id="g"></g></defs><use href="#g"></use></svg> <a href="/repo/notes.ipynb" download>Get</a>'),
  '404.html': page('<a href="/repo/">Home</a>'),
  'a b.png': '', 'notes.ipynb': '', '_astro/font.woff2': '',
  '_astro/site.css': '@font-face { src: url(/repo/_astro/font.woff2) } a { mask: url("data:image/svg+xml,x"); clip-path: url(#g) }',
};

const roots: string[] = [];
afterEach(() => { for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true }); });

function site(changes: Record<string, string> = {}): string {
  const root = mkdtempSync(join(tmpdir(), 'hodl-links-'));
  roots.push(root);
  for (const [file, text] of Object.entries({ ...GOOD, ...changes })) {
    mkdirSync(dirname(join(root, file)), { recursive: true });
    writeFileSync(join(root, file), text);
  }
  return root;
}
const lesson = (body: string) => ({ 'lessons/01-a/index.html': page(`<h2 id="part">Part</h2>${body}`) });
const messages = (changes: Record<string, string>, base?: string) =>
  checkLinks({ dist: site(changes), base }).problems.map(({ page: on, message }) => `${on} ${message}`);

describe('a site without mistakes', () => {
  it('has nothing to report, and its base path is found', () => {
    expect(checkLinks({ dist: site() })).toMatchObject({ base: '/repo', pages: 3, problems: [] });
  });
  it('may be told its base path in any spelling', () => {
    for (const base of ['repo', '/repo', '/repo/']) expect(messages({}, base)).toEqual([]);
    expect(['', '/', 'a/b/'].map(cleanBase)).toEqual(['', '', '/a/b']);
  });
  it('may live at the root', () => {
    const root = Object.fromEntries(Object.entries(GOOD).map(([file, text]) => [file, text.replaceAll('/repo/', '/')]));
    expect(checkLinks({ dist: site(root) })).toMatchObject({ base: '', problems: [] });
    expect(detectBase('<p>nothing</p>')).toBeNull();
  });
});

describe('mistakes', () => {
  it.each<[string, Record<string, string>, RegExp]>([
    ['a link to a page that does not exist', lesson('<a href="/repo/lessons/02-b/">x</a>'), /^\/lessons\/01-a\/ <a href> \/repo\/lessons\/02-b\/ leads nowhere: lessons\/02-b\/index\.html is not in the build/],
    ['a missing picture', lesson('<img src="/repo/c.png" alt="">'), /<img src> \/repo\/c\.png leads nowhere/],
    ['a missing picture in srcset', lesson('<img srcset="/repo/a%20b.png 1x, /repo/c.png 2x" alt="">'), /<img srcset> \/repo\/c\.png leads nowhere/],
    ['a missing script', lesson('<script type="module" src="/repo/_astro/x.js"></script>'), /<script src> .*x\.js leads nowhere/],
    ['a missing file in the styles', { '_astro/site.css': 'a { background: url(../b.png) }' }, /^\/_astro\/site\.css url\(\) \.\.\/b\.png leads nowhere/],
    ['an anchor on another page', { 'index.html': page('<a href="/repo/lessons/01-a/#gone">x</a>') }, /\/lessons\/01-a\/ has no id "gone"/],
    ['an anchor on this page', lesson('<a href="#gone">x</a>'), /this page has no id "gone"/],
    ['a link that forgets the base path', lesson('<a href="/lessons/01-a/">x</a>'), /<a href> \/lessons\/01-a\/ ignores the base path \/repo\. Build the address with url\(\)/],
    ['an address for a script that forgets the base path', lesson('<div data-review-url="/review/"></div>'), /<div dataReviewUrl> \/review\/ ignores the base path/],
    ['a base path that only starts the same', lesson('<a href="/report/">x</a>'), /ignores the base path/],
    ['a relative link that climbs out of the site', lesson('<a href="../../../x/">x</a>'), /ignores the base path/],
    ['a missing slash at the end', lesson('<a href="/repo/lessons/01-a">x</a>'), /needs a slash at the end/],
    ['the wrong capitals', lesson('<img src="/repo/A%20b.png" alt="">'), /There is a b\.png; capitals matter/],
    ['an id used twice', lesson('<p id="x"></p><p id="x"></p>'), /the id "x" is used more than once/],
    ['an insecure link', lesson('<a href="http://example.com/">x</a>'), /use https/],
  ])('%s', (_, changes, expected) => expect(messages(changes)).toEqual([expect.stringMatching(expected)]));

  it('a build made for another base path', () => {
    expect(messages({}, '/other')).toEqual([expect.stringMatching(/built for the base path "\/repo", not "\/other"/)]);
  });
  it('a canonical address of a page that does not exist', () => {
    expect(messages({ '404.html': page('', '<link rel="canonical" href="https://me.example/repo/gone/">') })).toEqual([expect.stringMatching(/gone\/ leads nowhere/)]);
  });
});

it('the command says a mistake once, however many pages share it, and fails', () => {
  const broken = page('<a href="/repo/gone/">x</a>');
  const { status, stdout } = spawnSync('node', [resolve('tools/check-links.mjs'), '--dist', site({ 'a/index.html': broken, 'b/index.html': broken })], { encoding: 'utf8', env: { ...process.env, BASE_PATH: '/repo' } });
  expect(status).toBe(1);
  expect(stdout).toMatch(/^\/a\/ and 1 more: <a href> \/repo\/gone\/ leads nowhere/);
  expect(stdout).toMatch(/2 problems in \d+ links on 5 pages, base path \/repo/);
});
