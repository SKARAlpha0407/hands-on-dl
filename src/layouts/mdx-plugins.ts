/**
 * Two Markdown plugins for the lesson pipeline (Astro's Sätteri processor):
 *
 *  - `katexPlugin` turns $inline$ and $$block$$ math into KaTeX markup at build time. It is
 *    strict: anything KaTeX would warn about stops the build and names the file.
 *  - `basePathPlugin` prefixes root-relative links and images with the site's base path, so
 *    `/lessons/04-gradient-descent/` works at `/` and at `/repo/`.
 */
import { fileURLToPath } from 'node:url';
import katex, { type KatexOptions } from 'katex';
import { htmlToHast, type HastNode, type HastPluginDefinition } from 'satteri';
import { TAIL, tieMath } from '../lib/math-tail.ts';

const HEADINGS = ['h1', 'h2', 'h3', 'h4', 'h5', 'h6'];

/** Attributes that hold a URL, per tag. Anything else is left alone. */
const URL_ATTRIBUTES: Record<string, string[]> = {
  a: ['href'],
  img: ['src'],
  source: ['src'],
  video: ['src', 'poster'],
  audio: ['src'],
};

/** `/x/` becomes `/repo/x/`. Full URLs, `#hash`, `//host` and relative paths are returned as they are. */
export function withBase(path: string, base: string): string {
  const prefix = base.replace(/\/+$/, '');
  if (!prefix || !path.startsWith('/') || path.startsWith('//')) return path;
  if (path === prefix || path.startsWith(`${prefix}/`)) return path;
  return prefix + path;
}

export function basePathPlugin(base: string): HastPluginDefinition {
  const tags = Object.keys(URL_ATTRIBUTES);
  return {
    name: 'hodl-base-path',
    element: {
      filter: tags,
      visit(node, ctx) {
        for (const key of URL_ATTRIBUTES[node.tagName] ?? []) {
          const value = node.properties?.[key];
          if (typeof value === 'string') ctx.setProperty(node, key, withBase(value, base));
        }
      },
    },
    // The same tags written as JSX inside MDX arrive as a different node type.
    mdxJsxTextElement: { filter: tags, visit: prefixJsx },
    mdxJsxFlowElement: { filter: tags, visit: prefixJsx },
  };

  function prefixJsx(
    node: Readonly<{ name: string | null; attributes: readonly unknown[] }> & Readonly<HastNode>,
    ctx: { setAttribute(node: Readonly<HastNode>, name: string, value: unknown): void },
  ) {
    for (const attribute of node.attributes as { type: string; name?: string; value?: unknown }[]) {
      if (attribute.type !== 'mdxJsxAttribute' || typeof attribute.value !== 'string') continue;
      if (!URL_ATTRIBUTES[node.name ?? '']?.includes(attribute.name ?? '')) continue;
      ctx.setAttribute(node, attribute.name!, withBase(attribute.value, base));
    }
  }
}

/** Render TeX or throw. `strict: 'error'` also rejects input that KaTeX accepts but LaTeX would not. */
export function renderMath(tex: string, options: KatexOptions = {}): string {
  return katex.renderToString(tex, { strict: 'error', throwOnError: true, trust: false, ...options });
}

function toNodes(html: string): HastNode[] {
  const tree = htmlToHast(html, { fragment: true });
  return 'children' in tree ? (tree.children as HastNode[]) : [];
}

export function katexPlugin(): HastPluginDefinition {
  const render = (tex: string, options: KatexOptions, file: URL | undefined): string => {
    try {
      return renderMath(tex, options);
    } catch (error) {
      const where = file ? fileURLToPath(file) : 'unknown file';
      // KaTeX underlines the mistake with combining characters, which terminals show as noise.
      const reason = (error instanceof Error ? error.message : String(error)).replaceAll('\u0332', '');
      throw new Error(`Math error in ${where}\n  in: ${tex}\n  ${reason}`);
    }
  };
  const classes = (node: { properties?: Record<string, unknown> }) =>
    Array.isArray(node.properties?.className) ? (node.properties.className as string[]) : [];

  return {
    name: 'hodl-katex',
    element: [
      {
        filter: ['pre'],
        visit(node, ctx) {
          const code = node.children.find((child) => child.type === 'element' && child.tagName === 'code');
          if (code?.type !== 'element' || !classes(code).includes('math-display')) return;
          ctx.replaceNode(node, {
            type: 'element',
            tagName: 'div',
            properties: { className: ['math-block'], dataScroll: 'Formula' },
            children: toNodes(render(ctx.textContent(code), { displayMode: true }, ctx.fileURL)),
          } as HastNode);
        },
      },
      {
        filter: ['code'],
        visit(node, ctx) {
          if (!classes(node).includes('math-inline')) return;
          const tex = ctx.textContent(node);
          const parent = ctx.parent(node);
          if (parent?.type === 'element' && HEADINGS.includes(parent.tagName)) {
            // KaTeX's usual markup says a formula three times: HTML, MathML and the TeX source.
            // A heading's id and its entry in the table of contents are made from its text, so
            // here we keep the MathML only and the formula reads once.
            const mathml = render(tex, { output: 'mathml' }, ctx.fileURL);
            ctx.replaceNode(node, toNodes(mathml.replace(/<annotation[\s\S]*?<\/annotation>/g, '')));
          } else {
            const next = parent.children[(ctx.indexOf(node) ?? 0) + 1];
            const tail = (next?.type === 'text' && TAIL.exec(next.value)?.[0]) || '';
            if (next?.type === 'text' && tail) ctx.setField(next, 'value', next.value.slice(tail.length));
            ctx.replaceNode(node, toNodes(tieMath(render(tex, {}, ctx.fileURL), tail)));
          }
        },
      },
    ],
  };
}
