/**
 * The page's side of the Python worker. One worker serves every code block on the page: runs wait
 * their turn, and a run is stopped by ending the worker and starting a fresh one.
 *
 * Nothing is downloaded until the first `run()`. The class has no DOM in it, so it is unit tested
 * with a fake worker.
 */
import type { FromWorker, Progress, RunOutput, RunResult, ToWorker } from './protocol.ts';

export type RunStatus =
  | { phase: 'waiting' }
  | ({ phase: 'loading' } & Progress)
  | { phase: 'running' };

export type RunOutcome =
  | { kind: 'done'; result: RunResult }
  | { kind: 'stopped' }
  | { kind: 'timeout'; seconds: number }
  | { kind: 'offline' }
  | { kind: 'failed'; reason: 'unsupported' | 'crash'; detail: string };

export interface RunRequest {
  code: string;
  /** Source of the checks to run after the code, or null to only run it. */
  tests: string | null;
  onStatus(status: RunStatus): void;
  onOutput(output: RunOutput): void;
}

export interface RunHandle {
  outcome: Promise<RunOutcome>;
  stop(): void;
}

export interface WorkerLike {
  onmessage: ((event: MessageEvent<FromWorker>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  postMessage(message: ToWorker): void;
  terminate(): void;
}

export interface RunnerOptions {
  createWorker(): WorkerLike;
  /** How long the learner's code may run. Loading does not count. */
  timeoutMs?: number;
  /** How long loading may go without any progress before we call it a lost connection. */
  stallMs?: number;
}

interface Job {
  id: number;
  request: RunRequest;
  settle(outcome: RunOutcome): void;
  phase: RunStatus['phase'];
  timer: ReturnType<typeof setTimeout> | undefined;
}

export const RUN_TIMEOUT_MS = 20_000;
const STALL_MS = 60_000;

export class PythonRunner {
  /** True once Python has been downloaded and started on this page. */
  ready = false;

  #options: Required<RunnerOptions>;
  #worker: WorkerLike | null = null;
  #queue: Job[] = [];
  #current: Job | null = null;
  #nextId = 1;
  #readyListeners = new Set<() => void>();

  constructor(options: RunnerOptions) {
    this.#options = { timeoutMs: RUN_TIMEOUT_MS, stallMs: STALL_MS, ...options };
  }

  run(request: RunRequest): RunHandle {
    let settle!: Job['settle'];
    const outcome = new Promise<RunOutcome>((resolve) => (settle = resolve));
    const job: Job = { id: this.#nextId++, request, settle, phase: 'waiting', timer: undefined };
    this.#queue.push(job);
    if (this.#current) request.onStatus({ phase: 'waiting' });
    this.#next();
    return { outcome, stop: () => this.#stop(job) };
  }

  /** Calls `listener` once, when Python is ready; at once if it already is. */
  onReady(listener: () => void): () => void {
    if (this.ready) listener();
    else this.#readyListeners.add(listener);
    return () => this.#readyListeners.delete(listener);
  }

  #next() {
    if (this.#current) return;
    const job = this.#queue.shift();
    if (!job) return;
    this.#current = job;
    job.phase = 'loading';
    // Once Python is here a run starts within milliseconds. A message would only flicker by, and if
    // there is more to download after all, the worker says so.
    if (!this.ready) this.#setStatus(job, { phase: 'loading', text: 'Starting Python', percent: null, detail: '' });
    this.#restartStallTimer(job);
    try {
      this.#worker ??= this.#start();
      const { code, tests } = job.request;
      this.#worker.postMessage({ type: 'run', run: job.id, code, tests });
    } catch (error) {
      this.#discardWorker();
      this.#finish(job, { kind: 'failed', reason: 'unsupported', detail: String(error) });
    }
  }

  #start(): WorkerLike {
    const worker = this.#options.createWorker();
    // A worker that was replaced can still have messages in flight. They no longer count.
    worker.onmessage = ({ data }) => {
      if (worker === this.#worker) this.#receive(data);
    };
    worker.onerror = (event) => {
      event.preventDefault?.();
      if (worker !== this.#worker) return;
      this.#discardWorker();
      const job = this.#current;
      if (!job) return;
      // Before Python has started, the one likely reason is that the worker file did not arrive.
      this.#finish(
        job,
        job.phase === 'running'
          ? { kind: 'failed', reason: 'crash', detail: event.message ?? '' }
          : { kind: 'offline' },
      );
    };
    return worker;
  }

  #receive(message: FromWorker) {
    const job = this.#current;
    const mine = 'run' in message && message.run === job?.id;
    switch (message.type) {
      case 'progress':
        if (!job || job.phase === 'running') return;
        this.#restartStallTimer(job);
        this.#setStatus(job, { ...message, phase: 'loading' });
        return;
      case 'ready':
        this.#announceReady();
        return;
      case 'started':
        if (!mine) return;
        this.#announceReady();
        this.#setStatus(job!, { phase: 'running' });
        clearTimeout(job!.timer);
        job!.timer = setTimeout(() => {
          this.#replaceWorker();
          this.#finish(job!, { kind: 'timeout', seconds: this.#options.timeoutMs / 1000 });
        }, this.#options.timeoutMs);
        return;
      case 'output':
        if (mine) job!.request.onOutput(message.output);
        return;
      case 'done':
        if (mine) this.#finish(job!, { kind: 'done', result: message.result });
        return;
      case 'broken':
        // A failed import is remembered by the worker, so trying again needs a new one.
        this.#discardWorker();
        if (!job) return;
        this.#finish(
          job,
          message.reason === 'network'
            ? { kind: 'offline' }
            : { kind: 'failed', reason: message.reason, detail: message.detail },
        );
    }
  }

  #stop(job: Job) {
    if (job === this.#current) {
      if (job.phase === 'running') this.#replaceWorker();
      else this.#discardWorker();
      this.#finish(job, { kind: 'stopped' });
      return;
    }
    const index = this.#queue.indexOf(job);
    if (index < 0) return;
    this.#queue.splice(index, 1);
    job.settle({ kind: 'stopped' });
  }

  #finish(job: Job, outcome: RunOutcome) {
    clearTimeout(job.timer);
    this.#current = null;
    job.settle(outcome);
    this.#next();
  }

  #setStatus(job: Job, status: RunStatus) {
    job.phase = status.phase;
    job.request.onStatus(status);
  }

  #restartStallTimer(job: Job) {
    clearTimeout(job.timer);
    job.timer = setTimeout(() => {
      this.#discardWorker();
      this.#finish(job, { kind: 'offline' });
    }, this.#options.stallMs);
  }

  #announceReady() {
    if (this.ready) return;
    this.ready = true;
    for (const listener of this.#readyListeners) listener();
    this.#readyListeners.clear();
  }

  #discardWorker() {
    this.#worker?.terminate();
    this.#worker = null;
  }

  /** End the worker and get the next one ready, so the learner's next run starts quickly. */
  #replaceWorker() {
    this.#discardWorker();
    this.#worker = this.#start();
    this.#worker.postMessage({ type: 'load' });
  }
}

/** The one runner every code block on the page shares. */
export const python = new PythonRunner({
  createWorker: () =>
    new Worker(new URL('./worker.ts', import.meta.url), { type: 'module', name: 'python' }) as WorkerLike,
});
