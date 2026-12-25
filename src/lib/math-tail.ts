/**
 * Keeps punctuation with the formula in front of it. KaTeX draws a formula as a row of boxes, and a browser
 * may start a new line after any box, so a full stop could end up alone at the start of the next line.
 */

/** What may follow a formula and must not begin a line: "$x$.", "$x$)," and so on. */
export const TAIL = /^[.,;:!?)\]”’"']+/;

const BOX = '<span class="katex-base">';

/**
 * KaTeX's HTML with `tail`, which is HTML too, held to its last box. Long formulas still break between their
 * other boxes. The rules for the two classes are in src/styles/base.css.
 */
export function tieMath(html: string, tail: string): string {
  if (!tail) return html;
  const first = html.indexOf(BOX);
  const last = html.lastIndexOf(BOX);
  const head = html.slice(first, last);
  return `<span class="math-tied">${html.slice(0, first)}${head && `<span class="math-head">${head}</span>`}${html.slice(last)}${tail}</span>`;
}
