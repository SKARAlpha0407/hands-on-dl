/**
 * Module Web Worker that owns one Pyodide instance. The page terminates it to stop a program that
 * never ends, so nothing in here has to be interruptible.
 */
import harnessSource from './harness.py?raw';
import { PYODIDE_URL, type FromWorker, type RunOutput, type ToWorker } from './protocol.ts';

interface PyProxy {
  (...args: unknown[]): unknown;
  get(name: string): PyProxy;
  toJs(): unknown;
  destroy(): void;
}

interface Pyodide {
  loadedPackages: Record<string, string>;
  loadPackagesFromImports(
    code: string,
    options: {
      checkIntegrity: boolean;
      messageCallback(text: string): void;
      errorCallback(text: string): void;
    },
  ): Promise<unknown>;
  runPython(code: string, options: { globals: PyProxy; filename: string }): unknown;
  toPy(value: unknown): PyProxy;
}

interface Python {
  pyodide: Pyodide;
  prepare: PyProxy;
  run: PyProxy;
}

const scope = self as unknown as {
  postMessage(message: FromWorker, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<ToWorker>) => void) | null;
  fetch: typeof fetch;
};

class NetworkError extends Error {}

/* ---------- download progress ---------- */

/** Unpacked bytes of the files Pyodide fetches to start, so the percentage is a real one. */
const CORE_BYTES = 9_597_892 + 2_545_550 + 119_077;

const progress = {
  text: '',
  /** How much there is to do, in bytes or in files; 0 when that is not known. */
  total: 0,
  unit: 'bytes' as 'bytes' | 'files',
  done: 0,
  shown: '',
  begin(text: string, total = 0, unit: 'bytes' | 'files' = 'bytes') {
    Object.assign(this, { text, total, unit, done: 0, shown: '' });
    scope.postMessage({ type: 'progress', text, percent: null, detail: '' });
  },
  add(unit: 'bytes' | 'files', amount: number) {
    if (!this.total || unit !== this.unit) return;
    this.done += amount;
    // 100% is left for the moment the work is finished; the page then shows the next step.
    const percent = Math.min(99, Math.floor((100 * this.done) / this.total));
    const detail = unit === 'files' ? `${this.done} of ${this.total} files` : `${percent}%`;
    if (detail === this.shown) return;
    this.shown = detail;
    scope.postMessage({ type: 'progress', text: this.text, percent, detail });
  },
};

const originalFetch = scope.fetch.bind(self);

/** Pyodide does its own fetching. Wrapping fetch is the one way to see the bytes arrive. */
scope.fetch = async (input, init) => {
  const response = await originalFetch(input, init);
  if (!response.ok || !response.body) return response;
  const counter = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      progress.add('bytes', chunk.byteLength);
      controller.enqueue(chunk);
    },
    flush: () => progress.add('files', 1),
  });
  return new Response(response.body.pipeThrough(counter), {
    status: response.status,
    statusText: response.statusText,
    headers: response.headers,
  });
};

/* ---------- loading ---------- */

let python: Promise<Python> | null = null;

async function load(): Promise<Python> {
  progress.begin('Downloading Python', CORE_BYTES);
  let start: (options: { indexURL: string }) => Promise<Pyodide>;
  try {
    ({ loadPyodide: start } = await import(/* @vite-ignore */ `${PYODIDE_URL}pyodide.mjs`));
  } catch (error) {
    throw new NetworkError(text(error));
  }
  const pyodide = await start({ indexURL: PYODIDE_URL });
  const globals = pyodide.toPy({ __name__: 'hodl_harness' });
  pyodide.runPython(harnessSource, { globals, filename: 'harness.py' });
  return { pyodide, prepare: globals.get('prepare'), run: globals.get('run') };
}

async function loadPackages({ pyodide, prepare }: Python, sources: string[]) {
  const before = Object.keys(pyodide.loadedPackages).length;
  const errors: string[] = [];
  for (const source of sources) {
    await pyodide.loadPackagesFromImports(source, {
      checkIntegrity: true,
      messageCallback: (message) => {
        const names = /^Loading (.+)$/.exec(message)?.[1]?.split(', ');
        // The browser holds a package back until its hash is checked, so files are all we can count.
        if (names) progress.begin(`Downloading ${describe(names)}`, names.length > 1 ? names.length : 0, 'files');
      },
      errorCallback: (message) => errors.push(message),
    });
  }
  // Pyodide reports a failed download through the callback and then carries on.
  if (errors.length) throw new NetworkError(errors.join('\n'));
  if (Object.keys(pyodide.loadedPackages).length > before) {
    progress.begin('Starting Python');
    prepare();
  }
}

/** Name what the learner asked for, not the dozen packages it depends on. */
function describe(packages: string[]): string {
  const known: Record<string, string> = { numpy: 'NumPy', matplotlib: 'Matplotlib', 'scikit-learn': 'scikit-learn' };
  const named = packages.filter((name) => name in known).map((name) => known[name]!);
  return named.length ? named.join(' and ') : packages.slice(0, 3).join(', ');
}

/* ---------- running ---------- */

async function run(id: number, code: string, tests: string | null) {
  const current = await (python ??= load());
  await loadPackages(current, tests === null ? [code] : [code, tests]);
  scope.postMessage({ type: 'started', run: id });

  const emit = (kind: string, value: string | PyProxy, width = 0, height = 0, alt = '') => {
    if (typeof value === 'string') {
      const output = { kind, text: value } as RunOutput;
      scope.postMessage({ type: 'output', run: id, output });
      return;
    }
    const png = (value.toJs() as Uint8Array<ArrayBuffer>).slice().buffer;
    scope.postMessage({ type: 'output', run: id, output: { kind: 'figure', png, width, height, alt } }, [png]);
  };
  // Python sees undefined as None, but null as a value of its own.
  const result = JSON.parse(current.run(code, tests ?? undefined, emit) as string);
  scope.postMessage({ type: 'done', run: id, result });
}

function text(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function giveUp(error: unknown, running: boolean) {
  const detail = text(error);
  const network =
    error instanceof NetworkError || !navigator.onLine || /failed to fetch|networkerror|load failed|request failed/i.test(detail);
  const reason = typeof WebAssembly === 'undefined' ? 'unsupported' : network ? 'network' : running ? 'crash' : 'unsupported';
  scope.postMessage({ type: 'broken', reason, detail });
}

scope.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      await (python ??= load());
      scope.postMessage({ type: 'ready' });
    } else {
      await run(data.run, data.code, data.tests);
    }
  } catch (error) {
    giveUp(error, data.type === 'run' && python !== null && (await python.then(() => true, () => false)));
  }
};
