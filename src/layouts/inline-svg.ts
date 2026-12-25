/**
 * Prepares a diagram file for inlining. Inline SVG can use the site's colour tokens and fonts, but it
 * also shares ids and class names with the rest of the page, so both are made private here.
 */
export interface InlineSvg { width: number; html: string }

const escapeAttribute = (text: string) =>
  text.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');

export function inlineSvg(source: string, id: string, alt: string, file: string): InlineSvg {
  const fail = (message: string): never => { throw new Error(`${file}: ${message}`); };
  const svg = source.replace(/<\?xml[\s\S]*?\?>|<!DOCTYPE[^>]*>|<!--[\s\S]*?-->/gi, '').trim();
  const open = /^<svg\b([^>]*)>/i.exec(svg);
  if (!open || !/<\/svg>$/i.test(svg)) return fail('this is not a single <svg> element.');
  if (/<script\b|\son[a-z]+\s*=|<foreignObject\b/i.test(svg)) fail('scripts, event handlers and foreignObject are not allowed.');

  const viewBox = /\bviewBox\s*=\s*["']([^"']+)["']/.exec(open[1]!)?.[1]?.trim().split(/[\s,]+/).map(Number);
  if (viewBox?.length !== 4 || !viewBox.every(Number.isFinite)) return fail('the <svg> needs a viewBox.');
  const width = viewBox[2]!;

  let body = svg.slice(open[0].length, -'</svg>'.length)
    // The figure has one accessible name (its alt text). A <title> would add a second one and a tooltip.
    .replace(/<(title|desc)\b[^>]*>[\s\S]*?<\/\1>/gi, '');

  for (const name of new Set([...body.matchAll(/\sid\s*=\s*["']([^"']+)["']/g)].map((m) => m[1]!))) {
    const n = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    body = body
      .replace(new RegExp(`(\\sid\\s*=\\s*["'])${n}(["'])`, 'g'), `$1${id}-${name}$2`)
      .replace(new RegExp(`(href\\s*=\\s*["']#)${n}(["'])`, 'g'), `$1${id}-${name}$2`)
      .replace(new RegExp(`(url\\(\\s*["']?#)${n}(["']?\\s*\\))`, 'g'), `$1${id}-${name}$2`)
      .replace(/<style[^>]*>[\s\S]*?<\/style>/gi, (style) => style.replace(new RegExp(`#${n}(?![\\w-])`, 'g'), `#${id}-${name}`));
  }
  body = body.replace(/(<style[^>]*>)([\s\S]*?)(<\/style>)/gi, (_, start: string, css: string, end: string) => {
    const text = css.replace(/<!\[CDATA\[|\]\]>|\/\*[\s\S]*?\*\//g, '');
    const animations: string[] = [];
    const rules = text
      .replace(/@keyframes\s+[\w-]+\s*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}/g, (block) => { animations.push(block); return ''; })
      .replace(/(^|[{},;]\s*)(?:svg|:root)(?=[\s{.,:>])/g, '$1&');
    return `${start}${animations.join('')}#${id}{${rules.trim()}}${end}`;
  });

  // Size and naming belong to the figure; every other attribute on the root stays.
  const attributes = open[1]!.replace(/\s(?:id|width|height|role|aria-[a-z]+|focusable|preserveAspectRatio)\s*=\s*(?:"[^"]*"|'[^']*')/gi, '');
  return {
    width,
    html: `<svg id="${id}" role="img" aria-label="${escapeAttribute(alt)}"${attributes}>${body}</svg>`,
  };
}
