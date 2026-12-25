import { satteri } from '@astrojs/markdown-satteri';
import mdx from '@astrojs/mdx';
import { defineConfig } from 'astro/config';
import { loadEnv } from 'vite';
import { basePathPlugin, katexPlugin } from './src/layouts/mdx-plugins.ts';

// SITE_URL   full origin of the deployed site, for example https://name.github.io
// BASE_PATH  folder it is served from, for example /hands-on-dl (default: /)
// Both can come from the shell, CI, or a local .env file.
const env = loadEnv(process.env.NODE_ENV ?? 'production', process.cwd(), '');
const base = `/${(env.BASE_PATH ?? '').replace(/^\/+|\/+$/g, '')}`;

export default defineConfig({
  site: env.SITE_URL || undefined,
  base,
  trailingSlash: 'always',
  output: 'static',
  build: { format: 'directory' },
  devToolbar: { enabled: false },
  integrations: [
    // Collapses static markup into strings. Math produces hundreds of nested spans per formula,
    // so this is what keeps the build inside 8 GB. Tags that a component replaces are left out.
    mdx({ optimize: { ignoreElementNames: ['table', 'h2'] } }),
  ],
  markdown: {
    processor: satteri({
      features: { math: true },
      hastPlugins: [katexPlugin(), basePathPlugin(base)],
    }),
    // One theme made of CSS variables. src/components/code/code.css maps them to the site's tokens,
    // which switch between light and dark and are all at least 4.5:1 on --code-bg in both.
    shikiConfig: { theme: 'css-variables' },
  },
});
