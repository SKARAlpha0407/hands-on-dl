/**
 * Serves a built site the way GitHub Pages does: under its base path only, with 404.html and status 404
 * for everything else, and a redirect from /page to /page/. "astro preview" is more forgiving, and
 * would hide exactly the mistakes these tests look for.
 *
 *   node tests/e2e/serve.mjs [dist folder] [port]
 */
import { createReadStream, readFileSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, resolve, sep } from 'node:path';
import { detectBase } from '../../tools/check-links.mjs';

const dist = resolve(process.argv[2] ?? 'dist');
const port = Number(process.argv[3] ?? 4183);
const base = detectBase(readFileSync(join(dist, 'index.html'), 'utf8')) ?? '';

/** @type {Record<string, string>} */
const TYPES = {
  '.css': 'text/css; charset=utf-8', '.html': 'text/html; charset=utf-8', '.ico': 'image/x-icon', '.ipynb': 'application/json',
  '.js': 'text/javascript; charset=utf-8', '.json': 'application/json', '.mjs': 'text/javascript; charset=utf-8', '.png': 'image/png',
  '.py': 'text/x-python; charset=utf-8', '.svg': 'image/svg+xml', '.txt': 'text/plain; charset=utf-8', '.wasm': 'application/wasm',
  '.webp': 'image/webp', '.woff': 'font/woff', '.woff2': 'font/woff2', '.xml': 'application/xml',
};
const isFile = (/** @type {string} */ path) => statSync(path, { throwIfNoEntry: false })?.isFile() ?? false;

createServer((request, response) => {
  const send = (/** @type {number} */ status, /** @type {string} */ file) => {
    response.writeHead(status, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-store' });
    if (request.method === 'HEAD') response.end();
    else createReadStream(file).pipe(response);
  };
  let path;
  try {
    path = decodeURIComponent(new URL(request.url ?? '/', 'http://localhost').pathname);
  } catch {
    path = '';
  }
  const file = join(dist, path.slice(base.length));
  const inside = path.startsWith(`${base}/`) && (file === dist || file.startsWith(dist + sep));
  if (inside && isFile(file)) return send(200, file);
  if (inside && path.endsWith('/') && isFile(join(file, 'index.html'))) return send(200, join(file, 'index.html'));
  if ((inside || path === base) && isFile(join(file, 'index.html'))) {
    response.writeHead(301, { location: `${path}/` });
    return response.end();
  }
  // Outside the base path another site answers, so our 404 page would not be shown there.
  if (inside && isFile(join(dist, '404.html'))) return send(404, join(dist, '404.html'));
  response.writeHead(404, { 'content-type': 'text/plain' });
  response.end('Not on this site');
}).listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}${base}/`));
