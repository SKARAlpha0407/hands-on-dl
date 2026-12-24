// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { contourLines, mix, niceStep, parseRgb } from '../../src/components/game/canvas';
import { startHarness, type GameApi, type GameModule } from '../../src/lib/game';
import { getState, reset } from '../../src/lib/progress';

/* ---------- Drawing helpers ---------- */

describe('contour lines', () => {
  const sample = (cols: number, rows: number, f: (c: number, r: number) => number) =>
    Float64Array.from({ length: cols * rows }, (_, i) => f(i % cols, Math.floor(i / cols)));

  it('trace a circle as one closed line at the right distance', () => {
    const lines = contourLines(sample(41, 41, (c, r) => Math.hypot(c - 20, r - 20)), 41, 41, 12);
    expect(lines).toHaveLength(1);
    const line = lines[0]!;
    expect(line.slice(0, 2)).toEqual(line.slice(-2));
    for (let i = 0; i < line.length; i += 2) expect(Math.hypot(line[i]! - 20, line[i + 1]! - 20)).toBeCloseTo(12, 1);
  });

  it('follow an open line from edge to edge', () => {
    const lines = contourLines(sample(11, 6, (c, r) => c + 0.1 * r), 11, 6, 4.2);
    expect(lines).toHaveLength(1);
    const ys = lines[0]!.filter((_, i) => i % 2 === 1);
    expect(Math.min(...ys)).toBe(0);
    expect(Math.max(...ys)).toBe(5);
    for (let i = 0; i < lines[0]!.length; i += 2) expect(lines[0]![i]! + 0.1 * lines[0]![i + 1]!).toBeCloseTo(4.2, 9);
  });

  it('keep two hills apart, join a saddle one way only, and return nothing for a flat field', () => {
    const hills = (c: number, r: number) => Math.exp(-((c - 8) ** 2 + (r - 10) ** 2) / 12) + Math.exp(-((c - 24) ** 2 + (r - 10) ** 2) / 12);
    expect(contourLines(sample(33, 21, hills), 33, 21, 0.5)).toHaveLength(2);
    expect(contourLines(Float64Array.of(0, 1, 1, 0), 2, 2, 0.5)).toHaveLength(2);
    expect(contourLines(sample(9, 9, () => 1), 9, 9, 1)).toEqual([]);
  });

  it('use every crossing exactly once on a rough field', () => {
    const cols = 40;
    const field = sample(cols, 30, (c, r) => Math.sin(c * 1.7) * Math.cos(r * 2.3) + 0.3 * Math.sin(c * r));
    let crossings = 0;
    for (let r = 0; r < 30; r++) {
      for (let c = 0; c < cols; c++) {
        const low = (cc: number, rr: number) => field[rr * cols + cc]! < 0.1;
        if (c < cols - 1 && low(c, r) !== low(c + 1, r)) crossings++;
        if (r < 29 && low(c, r) !== low(c, r + 1)) crossings++;
      }
    }
    const points = contourLines(field, cols, 30, 0.1).reduce((sum, line) => {
      const closed = line[0] === line.at(-2) && line[1] === line.at(-1);
      return sum + line.length / 2 - (closed ? 1 : 0);
    }, 0);
    expect(points).toBe(crossings);
  });
});

it('reads and mixes colours, and picks round steps', () => {
  expect(parseRgb('rgb(23, 35, 30)')).toEqual([23, 35, 30]);
  expect(parseRgb('rgba(1, 2, 3, 0.5)')).toEqual([1, 2, 3]);
  expect(() => parseRgb('light-dark(#fff, #000)')).toThrow(/Not an rgb/);
  expect(mix([0, 0, 0], [100, 200, 50], 0.5)).toEqual([50, 100, 25]);
  expect([0.03, 0.2, 0.65, 7, 1.2, 100].map(niceStep).map((v) => Number(v.toPrecision(6)))).toEqual([0.05, 0.2, 1, 10, 2, 100]);
});

/* ---------- The harness ---------- */

const markup = `
  <section data-game="demo">
    <p data-best hidden><span data-best-text></span></p>
    <button data-pause hidden>Pause</button><button data-restart hidden>Restart</button>
    <details data-help open><summary>How to play</summary></details>
    <div data-intro-actions><button data-start>Start</button></div>
    <div data-stage tabindex="-1" hidden></div>
    <div data-result tabindex="-1" hidden>
      <i data-star></i><i data-star></i><i data-star></i><b data-result-stars></b><span data-result-score></span><button data-again>Play again</button>
    </div>
    <div data-problem hidden><p data-problem-text></p><button data-retry>Try again</button></div>
    <p data-live role="status"></p>
  </section><button id="elsewhere">Elsewhere</button>`;

type Seen = { callback: IntersectionObserverCallback; options?: IntersectionObserverInit };
let observers: Seen[] = [];
let frames: FrameRequestCallback[] = [];
let clock = 0;
/** Tells every observer watching the game whether it is on (or near) the screen. */
const scroll = (visible: boolean) => {
  for (const { callback } of observers) callback([{ isIntersecting: visible } as IntersectionObserverEntry], {} as IntersectionObserver);
};
const nextFrame = (ms = 20) => {
  clock += ms;
  const due = frames;
  frames = [];
  for (const fn of due) fn(clock);
};
const settle = () => vi.waitFor(() => expect(part('start').textContent).toBe('Start'));

const part = <T extends HTMLElement = HTMLElement>(name: string) => document.querySelector<T>(`[data-${name}]`)!;
const click = async (name: string) => {
  part(name).focus();
  part(name).click();
  await Promise.resolve();
  await settle();
};

/** Starts a harness around a game made of one mount function. */
function start(mount: GameModule['mount'], load = vi.fn(async () => ({ mount }))) {
  const stop = startHarness(part('game'), load);
  return { stop, load };
}

beforeEach(() => {
  observers = [];
  frames = [];
  clock = 0;
  document.body.innerHTML = markup;
  reset();
  vi.stubGlobal('IntersectionObserver', class {
    #own: Seen;
    constructor(callback: IntersectionObserverCallback, options?: IntersectionObserverInit) {
      observers.push((this.#own = { callback, options }));
    }
    observe() {}
    disconnect() { observers = observers.filter((each) => each !== this.#own); }
  });
  vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
  vi.stubGlobal('cancelAnimationFrame', () => { frames = []; });
  vi.spyOn(console, 'error').mockImplementation(() => {});
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('the game harness', () => {
  it('loads the code when the reader comes near, and mounts it on Start', async () => {
    const mount = vi.fn((root: HTMLElement) => { root.textContent = 'playing'; return () => {}; });
    const { load } = start(mount);
    expect(load).not.toHaveBeenCalled();
    scroll(true);
    expect(load).toHaveBeenCalledTimes(1);
    expect(mount).not.toHaveBeenCalled();
    await click('start');
    expect(load).toHaveBeenCalledTimes(1);
    expect(mount).toHaveBeenCalledTimes(1);
    expect(part('stage').hidden).toBe(false);
    expect(part('intro-actions').hidden).toBe(true);
    expect(part<HTMLDetailsElement>('help').open).toBe(false);
    expect(document.activeElement).toBe(part('stage'));
  });

  it('shows and saves the result, keeps the best one, and gives the game its best score', async () => {
    let api!: GameApi;
    start((_root, given) => { api = given; return () => {}; });
    await click('start');
    expect(api.best).toBeNull();
    api.complete({ score: 80, maxScore: 100, stars: 2 });
    expect(part('result').hidden).toBe(false);
    expect(part('result-stars').textContent).toBe('2 of 3 stars');
    expect(part('result-score').textContent).toBe('80 of 100 points');
    expect(document.querySelectorAll('[data-won]')).toHaveLength(2);
    expect(document.activeElement).toBe(part('result'));
    expect(getState().games.demo).toEqual({ score: 80, stars: 2 });
    expect(api.best).toEqual({ score: 80, stars: 2 });

    await click('again');
    expect(part('result').hidden).toBe(true);
    api.complete({ score: 40, maxScore: 100, stars: 1 });
    expect(document.querySelectorAll('[data-won]')).toHaveLength(1);
    expect(part('best-text').textContent).toBe('Your best: 80 points, 2 of 3 stars');
    await click('again');
    api.complete({ score: 90, maxScore: 100, stars: 3 });
    expect(part('result-score').textContent).toBe('90 of 100 points, your best so far');
  });

  it('leaves the keyboard alone when the reader has moved on', async () => {
    let api!: GameApi;
    start((_root, given) => { api = given; return () => {}; });
    await click('start');
    document.getElementById('elsewhere')!.focus();
    api.complete({ score: 1, maxScore: 1, stars: 3 });
    expect(document.activeElement!.id).toBe('elsewhere');
  });

  it('cleans up before a restart, and an old game can no longer do anything', async () => {
    const cleanup = vi.fn();
    const apis: GameApi[] = [];
    start((root, api) => { root.append('x'); apis.push(api); return cleanup; });
    await click('start');
    await click('restart');
    expect(cleanup).toHaveBeenCalledTimes(1);
    expect(part('stage').textContent).toBe('x');
    apis[0]!.complete({ score: 1, maxScore: 1, stars: 3 });
    expect(part('result').hidden).toBe(true);
    expect(getState().games.demo).toBeUndefined();
  });

  it('holds loops and tells the game when it scrolls away or the tab is hidden', async () => {
    const step = vi.fn();
    const paused: boolean[] = [];
    let api!: GameApi;
    start((_root, given) => {
      api = given;
      api.loop(step);
      api.onPauseChange((now) => paused.push(now));
      return () => {};
    });
    await click('start');
    nextFrame();
    nextFrame(20);
    expect(step.mock.lastCall).toEqual([0.02]);
    nextFrame(5000);
    expect(step.mock.lastCall).toEqual([0.1]);

    scroll(false);
    expect(api.paused).toBe(true);
    expect(part('stage').hasAttribute('data-paused')).toBe(true);
    const calls = step.mock.calls.length;
    nextFrame();
    expect(step).toHaveBeenCalledTimes(calls);
    scroll(true);
    nextFrame();
    expect(step.mock.lastCall).toEqual([0]);

    const hidden = vi.spyOn(document, 'hidden', 'get').mockReturnValue(true);
    document.dispatchEvent(new Event('visibilitychange'));
    hidden.mockReturnValue(false);
    document.dispatchEvent(new Event('visibilitychange'));
    expect(paused).toEqual([true, false, true, false]);
  });

  it('offers a Pause button only while something runs against the clock', async () => {
    const step = vi.fn();
    let stopLoop!: () => void;
    let api!: GameApi;
    start((_root, given) => {
      api = given;
      stopLoop = api.loop(step, { realtime: true });
      return () => {};
    });
    await click('start');
    expect(part('pause').hidden).toBe(false);
    part('pause').click();
    expect(part('pause').textContent).toBe('Continue');
    expect(api.paused).toBe(true);
    scroll(false);
    scroll(true);
    expect(api.paused).toBe(true);
    part('pause').click();
    expect(api.paused).toBe(false);
    stopLoop();
    expect(part('pause').hidden).toBe(true);
  });

  it.each<[string, GameModule['mount'], () => void]>([
    ['while it opens', () => { throw new Error('boom'); }, () => {}],
    ['in a loop', (_root, api) => { api.loop(() => { throw new Error('boom'); }); return () => {}; }, () => nextFrame()],
    ['because of a bad result', (_root, api) => { api.loop(() => api.complete({ score: 5, maxScore: 1, stars: 3 })); return () => {}; }, () => nextFrame()],
  ])('shows a message instead of a blank box when the game breaks %s', async (_when, mount, trigger) => {
    start(mount);
    await click('start');
    trigger();
    expect(part('problem').hidden).toBe(false);
    expect(part('problem-text').textContent).toMatch(/Something in this game broke/);
    expect(part('stage').hidden).toBe(true);
    expect(frames).toHaveLength(0);
  });

  it('catches errors from the game\'s own event listeners, but not from the rest of the page', async () => {
    start((root) => {
      const button = document.createElement('button');
      // In a browser an error in a listener is reported on window while the event is being delivered.
      button.addEventListener('click', () => dispatchEvent(new ErrorEvent('error', { error: new Error('boom'), message: 'boom' })));
      root.append(button);
      return () => {};
    });
    await click('start');
    dispatchEvent(new ErrorEvent('error', { message: 'from an extension' }));
    expect(part('problem').hidden).toBe(true);
    part('stage').querySelector('button')!.click();
    expect(part('problem').hidden).toBe(false);
  });

  it('can try again after a failed download', async () => {
    const load = vi.fn<() => Promise<GameModule>>().mockRejectedValueOnce(new Error('offline')).mockResolvedValue({ mount: () => () => {} });
    startHarness(part('game'), load);
    await click('start');
    expect(part('problem-text').textContent).toMatch(/could not be loaded/);
    await click('retry');
    expect(part('problem').hidden).toBe(true);
    expect(part('stage').hidden).toBe(false);
  });

  it('starts a new game even when the old one fails to close', async () => {
    const mount = vi.fn(() => () => { throw new Error('stuck'); });
    start(mount);
    await click('start');
    await click('restart');
    expect(mount).toHaveBeenCalledTimes(2);
    expect(part('problem').hidden).toBe(true);
  });

  it('speaks, repeats itself when asked to, and joins messages sent together', async () => {
    let api!: GameApi;
    start((_root, given) => { api = given; return () => {}; });
    await click('start');
    api.announce('Too far.');
    api.announce('9 steps left.');
    await vi.waitFor(() => expect(part('live').textContent).toBe('Too far. 9 steps left.'));
    api.announce('Too far. 9 steps left.');
    expect(part('live').textContent).toBe('');
    await vi.waitFor(() => expect(part('live').textContent).toBe('Too far. 9 steps left.'));
  });

  it('repeats a game exactly when the address names a seed', async () => {
    history.replaceState(null, '', '?seed=12');
    const draws: number[] = [];
    start((_root, api) => { draws.push(api.rng()); return () => {}; });
    await click('start');
    await click('restart');
    history.replaceState(null, '', '?');
    await click('restart');
    expect(draws[0]).toBe(draws[1]);
    expect(draws[2]).not.toBe(draws[0]);
  });

  it('passes on theme changes until the game ends', async () => {
    const themed = vi.fn();
    const { stop } = start((_root, api) => { api.onThemeChange(themed); return () => {}; });
    await click('start');
    document.documentElement.dataset.theme = 'dark';
    await vi.waitFor(() => expect(themed).toHaveBeenCalledTimes(1));
    stop();
    document.documentElement.dataset.theme = 'light';
    await new Promise((done) => setTimeout(done, 20));
    expect(themed).toHaveBeenCalledTimes(1);
    expect(part('stage').childElementCount).toBe(0);
  });
});
