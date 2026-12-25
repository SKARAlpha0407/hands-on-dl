/**
 * Turns the bytes and files that arrive in the worker into progress messages for the page. Pure, so that
 * it can be tested without a worker.
 */
import type { Progress } from './protocol.ts';

type Unit = 'bytes' | 'files';

/** The page gives up after a minute without a message (STALL_MS in runner.ts), so a slow download has to speak up sooner. */
export const ALIVE_MS = 5_000;

export function downloadProgress(post: (progress: Progress) => void, now: () => number = () => performance.now()) {
  let last: Progress = { text: '', percent: null, detail: '' };
  let told = 0;
  /** How much there is to do; 0 when that is not known. */
  let total = 0;
  let unit: Unit = 'bytes';
  let done = 0;

  const tell = (progress: Progress) => {
    last = progress;
    told = now();
    post(progress);
  };

  return {
    /** Starts a step, such as "Downloading NumPy". */
    begin(text: string, amount = 0, counted: Unit = 'bytes') {
      [total, unit, done] = [amount, counted, 0];
      tell({ text, percent: null, detail: '' });
    },
    /** Something arrived. It moves the number if this step counts it, and shows in any case that the connection lives. */
    add(kind: Unit, amount: number) {
      if (total && kind === unit) {
        done += amount;
        // 100% is left for the moment the work is finished; the page then shows the next step.
        const percent = Math.min(99, Math.floor((100 * done) / total));
        const detail = unit === 'files' ? `${done} of ${total} files` : `${percent}%`;
        if (detail !== last.detail) return tell({ text: last.text, percent, detail });
      }
      if (now() - told >= ALIVE_MS) tell(last);
    },
  };
}
