import { describe, expect, it } from 'vitest';
import { ALIVE_MS, downloadProgress } from '../../src/lib/pyodide/download';
import type { Progress } from '../../src/lib/pyodide/protocol';

function setUp() {
  const posted: Progress[] = [];
  const clock = { now: 0 };
  return { posted, clock, progress: downloadProgress((message) => posted.push(message), () => clock.now) };
}

describe('download progress', () => {
  it('counts bytes in per cent, says each number once, and never claims to be finished', () => {
    const { posted, progress } = setUp();
    progress.begin('Downloading Python', 1000);
    for (const bytes of [4, 4, 4, 488, 9999]) progress.add('bytes', bytes);
    expect(posted.map(({ percent, detail }) => [percent, detail])).toEqual([[null, ''], [0, '0%'], [1, '1%'], [50, '50%'], [99, '99%']]);
    expect(new Set(posted.map(({ text }) => text))).toEqual(new Set(['Downloading Python']));
  });

  it('counts files when the bytes are not known', () => {
    const { posted, progress } = setUp();
    progress.begin('Downloading NumPy and Matplotlib', 12, 'files');
    progress.add('bytes', 5000);
    progress.add('files', 1);
    expect(posted.at(-1)).toEqual({ text: 'Downloading NumPy and Matplotlib', percent: 8, detail: '1 of 12 files' });
  });

  it.each([['one package, whose size is not known', 0], ['many files', 12]])('gives a sign of life while bytes trickle in: %s', (_, files) => {
    const { posted, clock, progress } = setUp();
    progress.begin('Downloading NumPy', files, 'files');
    // 3 MB at 40 KB a second: 74 seconds, which is longer than the page waits without a message.
    let longest = 0;
    let before = 0;
    for (let second = 1; second <= 74; second++) {
      clock.now = second * 1000;
      const count = posted.length;
      progress.add('bytes', 40_000);
      if (posted.length > count) [longest, before] = [Math.max(longest, clock.now - before), clock.now];
    }
    expect(longest).toBe(ALIVE_MS);
    expect(posted.length).toBeLessThan(20);
    expect(posted.at(-1)).toEqual(posted[0]);
  });

  it('stays silent when nothing arrives, so that a lost connection is noticed', () => {
    const { posted, clock, progress } = setUp();
    progress.begin('Downloading NumPy', 0, 'files');
    clock.now = 70_000;
    expect(posted).toHaveLength(1);
  });
});
