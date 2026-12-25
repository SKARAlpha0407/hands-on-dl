import { describe, expect, it } from 'vitest';
import { escapeHtml, mathOnlyName, plainText, richText } from '../../src/lib/quiz/rich-text';

describe('richText', () => {
  it('escapes everything that is not code or math', () => {
    expect(richText('<b>5 > 3</b> & "so on"')).toBe('&lt;b&gt;5 &gt; 3&lt;/b&gt; &amp; &quot;so on&quot;');
    expect(richText('<img src=x onerror=alert(1)>')).not.toContain('<img');
    expect(richText('**not bold** and [no](link)')).toBe('**not bold** and [no](link)');
  });

  it('renders code, escaped, and leaves dollars in it alone', () => {
    expect(richText('Call `x.sum()` now')).toBe('Call <code>x.sum()</code> now');
    expect(richText('`a < b && "$x$"`')).toBe('<code>a &lt; b &amp;&amp; &quot;$x$&quot;</code>');
    expect(richText('``a ` b``')).toBe('<code>a ` b</code>');
    expect(richText('`` `x` ``')).toBe('<code>`x`</code>');
  });

  it('renders math with KaTeX', () => {
    const html = richText('The slope is $2x$ and $\\frac{a}{b}$.');
    expect(html.match(/class="katex"/g)).toHaveLength(2);
    expect(html).toContain('<mfrac>');
    expect(html.startsWith('The slope is <span')).toBe(true);
    expect(html.endsWith('</span>.</span>')).toBe(true);
    expect(richText('$x < y$')).toContain('&lt;');
  });

  it('keeps punctuation on the line of the formula in front of it', () => {
    const html = richText('It is $3 + 4 = 7$. A slope ($h$), or $x$ and "$y$"');
    expect(html.match(/math-tied/g)).toHaveLength(3);
    // Everything but the last box of a formula may still move to the next line.
    expect(html.match(/<span class="math-head">/g)).toHaveLength(1);
    expect(html).toMatch(/<span class="math-head">.*=.*<\/span><span class="katex-base">.*7<\/span><\/span><\/span><\/span>\.<\/span> A slope \(/);
    expect(html).toContain('),</span> or <span class="katex">');
    expect(html).toMatch(/&quot;<\/span>$/);
    expect(html.replace(/<math[\s\S]*?<\/math>|<[^>]*>/g, '')).toBe('It is 3+4=7. A slope (h), or x and &quot;y&quot;');
  });

  it('tells money from math', () => {
    expect(richText('It costs $5, or $6 with tax')).toBe('It costs $5, or $6 with tax');
    expect(richText('from $5-$6 a day')).toBe('from $5-$6 a day');
    expect(richText('a lone $ sign')).toBe('a lone $ sign');
    expect(richText('literally \\$x\\$ and \\`y\\`')).toBe('literally $x$ and `y`');
    expect(richText('one `tick')).toBe('one `tick');
  });

  it('stops on math that does not render, and names it', () => {
    expect(() => richText('$\\frac{a}$')).toThrow(/\\frac\{a\}/);
    expect(() => richText('$\\nosuchthing$')).toThrow(/nosuchthing/);
  });

  it('never lets math open a hole for HTML', () => {
    const html = richText('$\\href{javascript:alert(1)}{x}$');
    expect(html).not.toMatch(/<a\b|href=/);
    expect(richText('$\\text{<img src=x>}$')).not.toContain('<img');
  });
});

describe('plainText', () => {
  it('drops the markup and keeps the words', () => {
    expect(plainText('Call `loss.backward()` with $x$')).toBe('Call loss.backward() with x');
    expect(plainText('It costs \\$5')).toBe('It costs $5');
  });
});

it('escapeHtml covers quotes, so text is safe in attributes too', () => {
  expect(escapeHtml(`<a title="x" class='y'>&`)).toBe('&lt;a title=&quot;x&quot; class=&#39;y&#39;&gt;&amp;');
});

describe('the name of an option that is only a formula', () => {
  it('reads the formula, and leaves options with words alone', () => {
    expect(mathOnlyName('$-12$')).toBe('-12');
    expect(mathOnlyName('$3 \\times (2 \\times 6)$')).toBe('3 times (2 times 6)');
    expect(mathOnlyName('$12x^2$')).toBe('12x squared');
    expect(mathOnlyName('It is $4$')).toBeUndefined();
    expect(mathOnlyName('`x`')).toBeUndefined();
  });
});
