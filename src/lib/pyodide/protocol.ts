/** Types and constants shared by the page and the Python worker. */

/** Pinned. jsDelivr serves a published version unchanged, and Pyodide checks each package's hash. */
export const PYODIDE_VERSION = '314.0.8';
export const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

/**
 * Compressed download sizes in MB for that version, measured with curl against the CDN:
 * Python itself (4 files), NumPy, and Matplotlib with everything it needs except NumPy.
 */
const DOWNLOAD_MB = { python: 6.2, numpy: 2.9, matplotlib: 9.9 };

/** What the first run of this code will download, rounded for people. */
export function downloadSize(code: string): string {
  const uses = (name: string) => new RegExp(`^\\s*(?:import|from)\\s+${name}\\b`, 'm').test(code);
  let size = DOWNLOAD_MB.python;
  if (uses('numpy') || uses('matplotlib')) size += DOWNLOAD_MB.numpy;
  if (uses('matplotlib')) size += DOWNLOAD_MB.matplotlib;
  return `about ${Math.round(size)} MB`;
}

export interface PythonError {
  type: string;
  message: string;
  /** Line in the learner's code, or null when the mistake is not on one of their lines. */
  line: number | null;
  /** Traceback without frames from libraries or from the runner itself. */
  trace: string;
  note: string | null;
}

export interface CheckResult {
  name: string;
  label: string;
  passed: boolean;
  error: PythonError | null;
  /** What the code printed during a check that failed. */
  printed: string;
}

/** The JSON that `run()` in harness.py returns. */
export interface RunResult {
  ok: boolean;
  error: PythonError | null;
  /** Set when the run was ended because it produced too much. */
  limit: 'output' | 'figures' | null;
  tests: CheckResult[] | null;
  seconds: number;
}

export type RunOutput =
  | { kind: 'stdout' | 'stderr'; text: string }
  | { kind: 'figure'; png: ArrayBuffer; width: number; height: number; alt: string };

export interface Progress {
  /** What is happening, such as "Downloading Python". */
  text: string;
  /** Null while there is nothing to measure. */
  percent: number | null;
  /** The number to show next to the text: "45%", "3 of 12 files", or nothing. */
  detail: string;
}

export type ToWorker =
  | { type: 'load' }
  | { type: 'run'; run: number; code: string; tests: string | null };

export type FromWorker =
  | ({ type: 'progress' } & Progress)
  | { type: 'ready' }
  | { type: 'started'; run: number }
  | { type: 'output'; run: number; output: RunOutput }
  | { type: 'done'; run: number; result: RunResult }
  /** Python could not be loaded, or it crashed. The worker is of no use after this. */
  | { type: 'broken'; reason: 'network' | 'unsupported' | 'crash'; detail: string };
