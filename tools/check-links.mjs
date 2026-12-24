#!/usr/bin/env node
/**
 * Checks the built site in dist/ without a browser: broken internal links and files, anchors that do
 * not exist, ids used twice on a page, and addresses that forget the base path.
 *
 *   node tools/check-links.mjs                       the base path is read from the build itself
 *   node tools/check-links.mjs --base /hands-on-dl   also proves that the build used this base path
 *   node tools/check-links.mjs --dist some/folder
 *
 * Links to other sites are not fetched. Exit code 1 means at least one problem.
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join, posix, relative, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { htmlToHast } from 'satteri';

/** Attributes that hold one address, as the HTML parser names them. */
const URL_PROPERTIES = ['href', 'src', 'poster', 'action', 'formAction', 'data', 'xLinkHref'];
const HOST = 'https://site.invalid';

/** "/repo" from "repo", "/repo/" and so on; "" for the root. */
export const cleanBase = (/** @type {string} */ base) => {
  const name = base.replace(/^\/+|\/+$/g, '');
  return name ? `/${name}` : '';
};

/** Every file in dist, as a set of paths. A set is case-sensitive, like the server and unlike macOS. */
function filesIn(/** @type {string} */ dist) {
  return new Set(readdirSync(dist, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => relative(dist, join(entry.parentPath, entry.name)).split('\\').join('/')));
}

/** The base path of a build, from the address of its own assets on the home page. */
export function detectBase(/** @type {string} */ html) {
  return /(?:href|src)="((?:\/[^/"]+)*)\/_astro\//.exec(html)?.[1] ?? null;
}

/** The page address of an HTML file: "lessons/04-x/index.html" is "/lessons/04-x/". */
const pagePath = (/** @type {string} */ file) => `/${file.replace(/(?:^|\/)index\.html$/, (end) => (end.startsWith('/') ? '/' : ''))}`;

/**
 * What one page holds: ids, and every address with the element it came from.
 * @returns {{ ids: Set<string>, twice: Set<string>, links: { url: string, from: string }[], origin: string | null }}
 */
export function readPage(/** @type {string} */ html) {
  /** @type {Set<string>} */
  const ids = new Set();
  /** @type {Set<string>} */
  const twice = new Set();
  /** @type {{ url: string, from: string }[]} */
  const links = [];
  /** @type {string | null} */
  let origin = null;
  const visit = (/** @type {any} */ node) => {
    const properties = node.properties ?? {};
    const tag = node.tagName;
    if (properties.id !== undefined && properties.id !== '') {
      const id = String(properties.id);
      if (ids.has(id)) twice.add(id);
      ids.add(id);
    }
    if (tag === 'a' && properties.name) ids.add(String(properties.name));
    if (tag === 'link' && [properties.rel].flat().includes('canonical')) {
      try { origin = new URL(String(properties.href)).origin; } catch { /* reported below as a link */ }
    }
    for (const [name, value] of Object.entries(properties)) {
      if (typeof value !== 'string') continue;
      // data-review-url and the like: an address that a script will use.
      const holdsUrl = (URL_PROPERTIES.includes(name) && (name !== 'data' || tag === 'object')) || /^data.*(?:Url|Href|Src)$/.test(name);
      if (holdsUrl) links.push({ url: value.trim(), from: `<${tag} ${name}>` });
      else if (name === 'srcSet') for (const part of value.split(/,\s+/)) links.push({ url: part.trim().split(/\s+/)[0], from: `<${tag} srcset>` });
      else if (name === 'style') for (const url of cssUrls(value)) links.push({ url, from: `<${tag} style>` });
      else if (name === 'content' && tag === 'meta' && /^\s*\d+\s*;\s*url=/i.test(value)) links.push({ url: value.replace(/^[^=]*=\s*/, '').replace(/^['"]|['"]$/g, ''), from: '<meta refresh>' });
    }
    if (tag === 'style') for (const child of node.children) for (const url of cssUrls(child.value ?? '')) links.push({ url, from: '<style>' });
    for (const child of node.children ?? []) visit(child);
    if (node.content) visit(node.content);
  };
  visit(htmlToHast(html));
  return { ids, twice, links, origin };
}

const cssUrls = (/** @type {string} */ css) =>
  [...css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/url\(\s*(?:"([^"]*)"|'([^']*)'|([^)"'\s]+))\s*\)|@import\s+["']([^"']+)["']/g)]
    .map((match) => match[1] ?? match[2] ?? match[3] ?? match[4]);

/**
 * @param {{ dist: string, base?: string | null }} options
 * @returns {{ base: string, pages: number, links: number, problems: { page: string, message: string }[] }}
 */
export function checkLinks({ dist, base = null }) {
  /** @type {{ page: string, message: string }[]} */
  const problems = [];
  const files = filesIn(dist);
  const html = [...files].filter((file) => file.endsWith('.html')).sort();
  const tell = (/** @type {string} */ page, /** @type {string} */ message) => problems.push({ page, message });
  if (!files.has('index.html')) {
    tell('/', 'index.html does not exist, so the site has no home page.');
    return { base: base ?? '', pages: html.length, links: 0, problems };
  }

  const found = detectBase(readFileSync(join(dist, 'index.html'), 'utf8'));
  const prefix = base === null ? (found ?? '') : cleanBase(base);
  if (base !== null && found !== null && found !== prefix) {
    tell('/', `the site was built for the base path "${found || '/'}", not "${prefix || '/'}". Build it again with BASE_PATH=${prefix || '/'}.`);
    return { base: prefix, pages: html.length, links: 0, problems };
  }

  const pages = new Map(html.map((file) => [file, readPage(readFileSync(join(dist, file), 'utf8'))]));
  let count = 0;

  /** Checks one address, seen on `file`. */
  const check = (/** @type {string} */ file, /** @type {string} */ url, /** @type {string} */ from) => {
    const here = pagePath(file);
    const origin = pages.get(file)?.origin;
    let address = url;
    if (origin && (address === origin || address.startsWith(`${origin}/`))) address = address.slice(origin.length) || '/';
    if (address.startsWith('//') || /^(?!https:\/\/site\.invalid)[a-z][a-z0-9+.-]*:/i.test(address)) {
      if (address.startsWith('http:') && from.startsWith('<a')) tell(here, `${from} ${url}: use https.`);
      return;
    }
    count++;
    let target;
    try {
      target = new URL(address, `${HOST}${prefix}${here}`);
    } catch {
      return tell(here, `${from} "${url}" is not a valid address.`);
    }
    let path;
    let hash;
    try {
      path = decodeURIComponent(target.pathname);
      hash = decodeURIComponent(target.hash.slice(1));
    } catch {
      return tell(here, `${from} ${url}: the % signs in it do not decode.`);
    }
    if (prefix && path !== prefix && !path.startsWith(`${prefix}/`)) {
      return tell(here, `${from} ${url} ignores the base path ${prefix}. Build the address with url() from src/lib/url.ts.`);
    }
    const inside = posix.normalize(path.slice(prefix.length) || '/').slice(1);
    let goal = inside === '' || inside.endsWith('/') ? `${inside}index.html` : inside;
    if (!files.has(goal)) {
      if (files.has(`${inside}/index.html`)) return tell(here, `${from} ${url} needs a slash at the end, or every click costs a redirect.`);
      const other = [...files].find((name) => name.toLowerCase() === goal.toLowerCase());
      return tell(here, `${from} ${url} leads nowhere: ${goal} is not in the build.${other ? ` There is ${other}; capitals matter.` : ''}`);
    }
    if (!hash || hash === 'top' || hash.startsWith(':~:')) return;
    const page = pages.get(goal);
    if (page && !page.ids.has(hash.replace(/:~:.*$/, ''))) tell(here, `${from} ${url}: ${goal === file ? 'this page' : pagePath(goal)} has no id "${hash}".`);
  };

  for (const [file, page] of pages) {
    for (const id of page.twice) tell(pagePath(file), `the id "${id}" is used more than once.`);
    const seen = new Set();
    for (const { url, from } of page.links) {
      const key = `${from} ${url}`;
      if (seen.has(key)) continue;
      seen.add(key);
      check(file, url, from);
    }
  }
  for (const file of files) {
    if (!file.endsWith('.css') || file.startsWith('pagefind/')) continue;
    for (const url of new Set(cssUrls(readFileSync(join(dist, file), 'utf8')))) if (!url.startsWith('#')) check(file, url, 'url()');
  }
  return { base: prefix, pages: html.length, links: count, problems };
}

function main() {
  const { values } = parseArgs({ options: { dist: { type: 'string', default: 'dist' }, base: { type: 'string' }, help: { type: 'boolean', short: 'h' } } });
  if (values.help) {
    console.log('usage: node tools/check-links.mjs [--dist folder] [--base /path]');
    return 0;
  }
  const dist = resolve(values.dist);
  if (!existsSync(dist)) {
    console.error(`${dist} does not exist. Run "npm run build" first.`);
    return 1;
  }
  const start = performance.now();
  const { base, pages, links, problems } = checkLinks({ dist, base: values.base ?? process.env.BASE_PATH ?? null });
  // A mistake in the header is on every page. Say it once, with the number of pages.
  /** @type {Map<string, string[]>} */
  const grouped = new Map();
  for (const { page, message } of problems) grouped.set(message, [...(grouped.get(message) ?? []), page]);
  for (const [message, on] of grouped) {
    console.log(`${on[0]}${on.length > 1 ? ` and ${on.length - 1} more` : ''}: ${message}`);
    if (process.env.GITHUB_ACTIONS === 'true') console.log(`::error title=${on[0]}::${message.replaceAll('%', '%25')}`);
  }
  console.log(`${problems.length ? '\n' : ''}${problems.length} problem${problems.length === 1 ? '' : 's'} in ${links} links on ${pages} pages, base path ${base || '/'}, in ${((performance.now() - start) / 1000).toFixed(1)} s.`);
  return problems.length ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) process.exitCode = main();
