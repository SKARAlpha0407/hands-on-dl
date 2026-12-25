import { mdxToJs } from 'satteri';
import { describe, expect, it } from 'vitest';
import { basePathPlugin, katexPlugin, withBase } from './mdx-plugins';

function compile(source: string, base = '/repo'): string {
  const result = mdxToJs(source, {
    features: { math: true },
    hastPlugins: [katexPlugin(), basePathPlugin(base)],
    fileURL: new URL('file:///site/src/content/lessons/04-x.mdx'),
  });
  if (result instanceof Promise) throw new Error('These plugins are expected to run synchronously.');
  return result.code;
}

describe('withBase', () => {
  it.each([
    ['/lessons/04-x/', '/repo', '/repo/lessons/04-x/'],
    ['/lessons/04-x/#step', '/repo/', '/repo/lessons/04-x/#step'],
    ['/lessons/', '/', '/lessons/'],
    ['/', '/repo', '/repo/'],
    ['/repo/lessons/', '/repo', '/repo/lessons/'],
    ['/report/', '/repo', '/repo/report/'],
    ['//cdn.example/x', '/repo', '//cdn.example/x'],
    ['https://example.com/a', '/repo', 'https://example.com/a'],
    ['#here', '/repo', '#here'],
    ['../up/', '/repo', '../up/'],
  ])('%s at %s is %s', (path, base, expected) => expect(withBase(path, base)).toBe(expected));
});

describe('links and images in MDX', () => {
  it('prefixes Markdown links, Markdown images and JSX tags', () => {
    const code = compile('[a](/one/) ![b](/two.png) <a href="/three/">c</a>\n\n<img src="/four.png" alt="d" />');
    for (const path of ['/repo/one/', '/repo/two.png', '/repo/three/', '/repo/four.png']) expect(code).toContain(`"${path}"`);
  });
  it('leaves component props and code alone', () => {
    const code = compile('<Term href="/five/">x</Term> and `/six/`');
    expect(code).toContain('"/five/"');
    expect(code).toContain('"/six/"');
  });
});

describe('math', () => {
  it('holds a full stop to the formula in front of it, once', () => {
    const code = compile('So $w = 5$. Then ($h$), and $x$ goes on.');
    expect(code.match(/math-tied/g)).toHaveLength(2);
    expect(code).toMatch(/"\)?[^"]*\),"/);
    expect(code).toContain('" Then ("');
    expect(code).toContain('" and "');
    expect(code).toContain('" goes on."');
  });
  it('renders inline and block math', () => {
    const code = compile('Slope $\\frac{a}{b}$.\n\n$$\nw \\leftarrow w - \\eta g\n$$');
    expect(code).toContain('katex-display');
    expect(code).toContain('mfrac');
    expect(code).not.toContain('language-math');
  });
  it('leaves escaped dollars and code alone', () => {
    expect(compile('It costs \\$5 or `$x$`.')).not.toContain('katex');
  });
  it('keeps formulas in headings readable as text', () => {
    const code = compile('## The rule for $w_1$');
    expect(code).toContain('"math"');
    expect(code).not.toContain('annotation');
    expect(code).not.toContain('katex-html');
  });
  it.each([
    ['an unknown command', '$\\nosuchcommand$'],
    ['an unclosed brace', '$$\n\\frac{1}{2\n$$'],
    ['input LaTeX would reject', '$5 € per step$'],
    ['a mistake inside a heading', '## Rule $\\nosuchcommand$'],
  ])('stops the build and names the file for %s', (_, source) => {
    expect(() => compile(source)).toThrow(/Math error in .*04-x\.mdx/s);
  });
});
