import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { downloadSize, type FromWorker, type RunResult, type ToWorker } from '../../src/lib/pyodide/protocol';
import { PythonRunner, type RunHandle, type RunStatus, type WorkerLike } from '../../src/lib/pyodide/runner';

class FakeWorker implements WorkerLike {
  onmessage: WorkerLike['onmessage'] = null;
  onerror: WorkerLike['onerror'] = null;
  sent: ToWorker[] = [];
  terminated = false;
  postMessage(message: ToWorker) {
    this.sent.push(message);
  }
  terminate() {
    this.terminated = true;
  }
  reply(message: FromWorker) {
    this.onmessage?.({ data: message } as MessageEvent<FromWorker>);
  }
  get lastRun() {
    return this.sent.findLast((message) => message.type === 'run')!.run;
  }
}

const result: RunResult = { ok: true, error: null, limit: null, tests: null, seconds: 0.1 };
const progress: FromWorker = { type: 'progress', text: 'Downloading Python', percent: 40, detail: '40%' };

let workers: FakeWorker[];
let runner: PythonRunner;
const start = (code = 'print(1)', tests: string | null = null) => {
  const statuses: RunStatus[] = [];
  const output: string[] = [];
  const handle: RunHandle = runner.run({
    code,
    tests,
    onStatus: (status) => statuses.push(status),
    onOutput: (chunk) => output.push(chunk.kind === 'figure' ? 'figure' : chunk.text),
  });
  return { ...handle, statuses, output };
};

beforeEach(() => {
  vi.useFakeTimers();
  workers = [];
  runner = new PythonRunner({
    timeoutMs: 20_000,
    stallMs: 60_000,
    createWorker: () => {
      const worker = new FakeWorker();
      workers.push(worker);
      return worker;
    },
  });
});
afterEach(() => vi.useRealTimers());

describe('PythonRunner', () => {
  it('starts nothing until the first run', () => {
    expect(workers).toHaveLength(0);
    start();
    expect(workers).toHaveLength(1);
  });

  it('passes on progress, output and the result', async () => {
    const run = start('print(1)', 'def test_a(): pass');
    const worker = workers[0]!;
    expect(worker.sent).toEqual([{ type: 'run', run: 1, code: 'print(1)', tests: 'def test_a(): pass' }]);
    worker.reply(progress);
    worker.reply({ type: 'started', run: 1 });
    worker.reply({ type: 'output', run: 1, output: { kind: 'stdout', text: '1\n' } });
    worker.reply({ type: 'done', run: 1, result });
    expect(await run.outcome).toEqual({ kind: 'done', result });
    expect(run.statuses.map(({ phase }) => phase)).toEqual(['loading', 'loading', 'running']);
    expect(run.statuses[1]).toMatchObject({ text: 'Downloading Python', percent: 40, detail: '40%' });
    expect(run.output).toEqual(['1\n']);
  });

  it('does not announce loading again once Python is there, unless there is more to load', async () => {
    const first = start();
    workers[0]!.reply({ type: 'started', run: 1 });
    workers[0]!.reply({ type: 'done', run: 1, result });
    await first.outcome;
    const second = start('import matplotlib');
    expect(second.statuses).toEqual([]);
    workers[0]!.reply({ type: 'progress', text: 'Downloading Matplotlib', percent: null, detail: '' });
    workers[0]!.reply({ type: 'started', run: 2 });
    expect(second.statuses.map(({ phase }) => phase)).toEqual(['loading', 'running']);
  });

  it('uses one worker, and runs one program at a time', async () => {
    const first = start('a');
    const second = start('b');
    expect(second.statuses).toEqual([{ phase: 'waiting' }]);
    expect(workers[0]!.sent).toHaveLength(1);
    workers[0]!.reply({ type: 'done', run: 1, result });
    await first.outcome;
    expect(workers).toHaveLength(1);
    expect(workers[0]!.sent.at(-1)).toMatchObject({ code: 'b' });
  });

  it('stops a running program by replacing its worker, and gets the next one ready', async () => {
    const run = start('while True: pass');
    workers[0]!.reply({ type: 'started', run: 1 });
    run.stop();
    expect(await run.outcome).toEqual({ kind: 'stopped' });
    expect(workers[0]!.terminated).toBe(true);
    expect(workers[1]!.sent).toEqual([{ type: 'load' }]);
  });

  it('stops a download without starting another', async () => {
    const run = start();
    workers[0]!.reply(progress);
    run.stop();
    expect(await run.outcome).toEqual({ kind: 'stopped' });
    expect(workers[0]!.terminated).toBe(true);
    expect(workers).toHaveLength(1);
  });

  it('takes a waiting program out of the queue', async () => {
    start('a');
    const second = start('b');
    second.stop();
    expect(await second.outcome).toEqual({ kind: 'stopped' });
    workers[0]!.reply({ type: 'done', run: 1, result });
    expect(workers[0]!.sent).toHaveLength(1);
    expect(workers[0]!.terminated).toBe(false);
  });

  it('ignores late messages from a worker it has replaced', async () => {
    const first = start('while True: print(1)');
    const [old] = workers;
    old!.reply({ type: 'started', run: 1 });
    first.stop();
    const second = start('b');
    old!.reply({ type: 'output', run: 2, output: { kind: 'stdout', text: 'stale' } });
    old!.reply({ type: 'done', run: 2, result });
    expect(second.output).toEqual([]);
    workers[1]!.reply({ type: 'done', run: 2, result });
    expect((await second.outcome).kind).toBe('done');
  });

  it('ends a program after the time limit, which does not include loading', async () => {
    const run = start('while True: pass');
    vi.advanceTimersByTime(30_000);
    workers[0]!.reply({ type: 'started', run: 1 });
    vi.advanceTimersByTime(19_999);
    expect(workers[0]!.terminated).toBe(false);
    vi.advanceTimersByTime(1);
    expect(await run.outcome).toEqual({ kind: 'timeout', seconds: 20 });
    expect(workers[0]!.terminated).toBe(true);
  });

  it('gives up on a download that stands still, but not on a slow one', async () => {
    const run = start();
    for (let i = 0; i < 5; i += 1) {
      vi.advanceTimersByTime(50_000);
      workers[0]!.reply(progress);
    }
    expect(workers[0]!.terminated).toBe(false);
    vi.advanceTimersByTime(60_000);
    expect(await run.outcome).toEqual({ kind: 'offline' });
  });

  it('reports a failed download, then tries again with a new worker', async () => {
    const first = start();
    workers[0]!.reply({ type: 'broken', reason: 'network', detail: 'Failed to fetch' });
    expect(await first.outcome).toEqual({ kind: 'offline' });
    start();
    expect(workers).toHaveLength(2);
  });

  it('reports a crash and carries on with the next program', async () => {
    const first = start('a');
    const second = start('b');
    workers[0]!.reply({ type: 'started', run: 1 });
    workers[0]!.reply({ type: 'broken', reason: 'crash', detail: 'memory access out of bounds' });
    expect(await first.outcome).toMatchObject({ kind: 'failed', reason: 'crash' });
    workers[1]!.reply({ type: 'done', run: workers[1]!.lastRun, result });
    expect((await second.outcome).kind).toBe('done');
  });

  it('treats a worker file that does not load as a connection problem', async () => {
    const run = start();
    workers[0]!.onerror?.({ message: '' } as ErrorEvent);
    expect(await run.outcome).toEqual({ kind: 'offline' });
  });

  it('reports a browser that cannot create the worker', async () => {
    runner = new PythonRunner({
      createWorker: () => {
        throw new Error('no module workers');
      },
    });
    expect(await start().outcome).toMatchObject({ kind: 'failed', reason: 'unsupported' });
  });

  it('tells listeners once when Python is ready', () => {
    const early = vi.fn();
    runner.onReady(early);
    start();
    workers[0]!.reply({ type: 'started', run: 1 });
    workers[0]!.reply({ type: 'done', run: 1, result });
    start();
    workers[0]!.reply({ type: 'started', run: 2 });
    expect(early).toHaveBeenCalledTimes(1);
    const late = vi.fn();
    runner.onReady(late);
    expect(late).toHaveBeenCalledTimes(1);
  });
});

describe('downloadSize', () => {
  it('adds up what the code imports', () => {
    expect(downloadSize('print(1)')).toBe('about 6 MB');
    expect(downloadSize('import numpy as np')).toBe('about 9 MB');
    expect(downloadSize('import numpy as np\nimport matplotlib.pyplot as plt')).toBe('about 19 MB');
    expect(downloadSize('# import numpy would be larger')).toBe('about 6 MB');
  });
});
