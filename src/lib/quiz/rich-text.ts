/**
 * Turns the text of a question into HTML. Two kinds of markup mean something: `code` in backticks and
 * $math$, which KaTeX renders. Everything else is escaped, so `<b>` in a question reads as "<b>".
 *
 * Build time only: importing this in the browser would ship KaTeX to every reader.
 */
import katex from 'katex';
import { TAIL, tieMath } from '../math-tail.ts';

const ENTITIES: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export const escapeHtml = (text: string) => text.replace(/[&<>"']/g, (character) => ENTITIES[character]!);

/**
 * In order: an escaped mark (`\$` or a backslash and a backtick), code, math. A dollar sign opens math only
 * when a character follows it directly, and closes it only when one stands directly before it and no digit
 * comes after. So "it costs $5, or $6 with tax" is plain text.
 */
const MARKUP = /\\([$`])|(`+)(.+?)\2(?!`)|\$(?=[^\s$])((?:\\.|[^$\\])+?)(?<!\s)\$(?!\d)/gs;

export function richText(source: string): string {
  let html = '';
  let end = 0;
  for (const match of source.matchAll(MARKUP)) {
    const [whole, escaped, , code, tex] = match;
    html += escapeHtml(source.slice(end, match.index));
    end = match.index + whole.length;
    if (escaped) html += escaped;
    else if (code !== undefined) html += `<code>${escapeHtml(code.length > 2 && code.startsWith(' ') && code.endsWith(' ') ? code.slice(1, -1) : code)}</code>`;
    else {
      const tail = TAIL.exec(source.slice(end))?.[0] ?? '';
      html += tieMath(renderTex(tex!), escapeHtml(tail));
      end += tail.length;
    }
  }
  return html + escapeHtml(source.slice(end));
}

function renderTex(tex: string): string {
  try {
    return katex.renderToString(tex, { strict: 'error', throwOnError: true, trust: false });
  } catch (error) {
    throw new Error(`the math $${tex}$ does not render: ${error instanceof Error ? error.message : error}`);
  }
}

/**
 * A name for a control whose label is nothing but math, or undefined when the label has words. Browsers do not
 * agree on whether a formula counts as a name, so without this a radio button could be announced as "radio button".
 */
export function mathOnlyName(source: string): string | undefined {
  if (!source.includes('$') || /[\p{L}\p{N}]/u.test(source.replace(MARKUP, (_, escaped, _ticks, code) => escaped ?? code ?? ''))) return undefined;
  return plainText(source).replace(/\\times/g, 'times').replace(/\^2(?!\d)/g, ' squared').replace(/\^3(?!\d)/g, ' cubed').replace(/[\\{}]/g, '').replace(/\s+/g, ' ').trim();
}

/** The same text without markup, for places that hold no HTML, such as an accessible name. */
export function plainText(source: string): string {
  return source.replace(MARKUP, (_, escaped, _ticks, code, tex) => escaped ?? code?.trim() ?? tex);
}
