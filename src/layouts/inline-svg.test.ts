import { describe, expect, it } from 'vitest';
import { inlineSvg } from './inline-svg';

const wrap = (body: string, attributes = 'viewBox="0 0 640 260"') => `<svg xmlns="http://www.w3.org/2000/svg" ${attributes}>${body}</svg>`;
const html = (source: string, alt = 'A curve') => inlineSvg(source, 'figure-a', alt, 'a.svg').html;

describe('inlineSvg', () => {
  it('names the image, escapes the name and drops the fixed size', () => {
    const { width, html: out } = inlineSvg(`<?xml version="1.0"?>\n${wrap('<title>old</title><path/>', 'width="10" height="5" viewBox="0 0 640 260"')}`, 'figure-a', 'x < "y"', 'a.svg');
    expect(width).toBe(640);
    expect(out).toMatch(/^<svg id="figure-a" role="img" aria-label="x &lt; &quot;y&quot;"/);
    expect(out).not.toMatch(/<title>|width="10"|<\?xml/);
    expect(out).toContain('viewBox="0 0 640 260"');
  });

  it('makes ids private, wherever they are used', () => {
    const out = html(wrap('<style>#tip{fill:red}</style><marker id="tip"/><path marker-end="url(#tip)"/><use href="#tip"/><path id="tip-2"/>'));
    expect(out).toContain('id="figure-a-tip"');
    expect(out).toContain('url(#figure-a-tip)');
    expect(out).toContain('href="#figure-a-tip"');
    expect(out).toContain('#figure-a-tip{fill:red}');
    expect(out).toContain('id="figure-a-tip-2"');
    expect(out).not.toContain('figure-a-figure-a');
  });

  it('makes an id private in every rule that uses it', () => {
    const out = html(wrap('<style>#dot { fill: red } #dot:hover, .a #dot-2 { fill: blue }</style><style>#dot { r: 2px }</style><circle id="dot"/><circle id="dot-2"/>'));
    expect(out).toContain('#figure-a-dot { fill: red } #figure-a-dot:hover, .a #figure-a-dot-2 { fill: blue }');
    expect(out).toContain('#figure-a-dot { r: 2px }');
    expect(out).not.toMatch(/#dot|figure-a-figure-a/);
  });

  it('keeps styles inside the figure and animations outside the nesting', () => {
    const out = html(wrap('<style>svg text{fill:red} .dot{animation:go 1s} @keyframes go{from{opacity:0}to{opacity:1}}</style>'));
    expect(out).toContain('@keyframes go{from{opacity:0}to{opacity:1}}#figure-a{& text{fill:red} .dot{animation:go 1s}}');
  });

  it.each([
    ['no viewBox', wrap('<path/>', 'width="10"'), /viewBox/],
    ['a script', wrap('<script>1</script>'), /not allowed/],
    ['an event handler', wrap('<path onclick="x()"/>'), /not allowed/],
    ['something else', '<div></div>', /single <svg>/],
  ])('refuses %s', (_, source, message) => expect(() => html(source)).toThrow(message));
});
