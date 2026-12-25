/**
 * The mini-game harness: everything around a game that is the same for all of them. It loads the game
 * when the reader comes near it, starts, pauses and restarts it, shows the result, saves the best score,
 * speaks to screen readers, passes on theme changes, and turns a crash into a message.
 *
 * A game is src/games/<slug>/view.ts with
 *
 *   export function mount(root: HTMLElement, api: GameApi): () => void
 *
 * `root` is empty and has the class `game-<slug>`. The returned function must remove every listener and
 * timer the game added outside `root`. The harness loads style.css next to view.ts, and only on the pages
 * that show the game.
 *
 * The page markup comes from src/components/game/Game.astro.
 */
import { seeded } from './nn/random';
import { getState, recordGame } from './progress';

export interface GameResult { score: number; maxScore: number; stars: number }

export interface GameApi {
  /** Call when the whole game is over. Shows the result panel and saves the best score. */
  complete(result: GameResult): void;
  /** Says something to screen readers. Use it for what a sighted player would notice on the screen. */
  announce(text: string): void;
  /** Random numbers in [0, 1). Use nothing else, so that `?seed=1` in the address repeats a game. */
  rng: () => number;
  /** True when the reader asked for less motion: show the end state instead of animating to it. */
  readonly reducedMotion: boolean;
  /** The current value of a colour token, ready for a canvas: color('--ink') is 'rgb(23, 35, 30)'. */
  color(token: string): string;
  /** Runs `fn` after every theme change. Returns a function that stops it. */
  onThemeChange(fn: () => void): () => void;
  /** The best result so far, or null. */
  readonly best: { score: number; stars: number } | null;

  /**
   * Runs `step(seconds since the last call)` on every animation frame until the returned function is
   * called or the game ends. It stands still while the game is paused, so a game that animates with
   * `loop` needs no pause code. Pass { realtime: true } when the player is under time pressure: the
   * player then gets a Pause button.
   */
  loop(step: (seconds: number) => void, options?: { realtime?: boolean }): () => void;
  /** True while the game is off-screen, in a hidden tab, or paused by the player. */
  readonly paused: boolean;
  /** For anything `loop` does not cover, such as a running setTimeout. Never use setInterval. Returns a function that stops it. */
  onPauseChange(fn: (paused: boolean) => void): () => void;
}

export interface GameModule { mount(root: HTMLElement, api: GameApi): () => void }

/* ---------- Pieces that also work outside a game ---------- */

const REDUCED = '(prefers-reduced-motion: reduce)';
export const prefersReducedMotion = (): boolean => matchMedia(REDUCED).matches;

/** Reads colour tokens as plain rgb() values. Canvas cannot use var() or light-dark(). */
export function colorReader(inside: HTMLElement): (token: string) => string {
  return (token) => {
    const name = token.startsWith('--') ? token : `--${token}`;
    if (!getComputedStyle(inside).getPropertyValue(name)) throw new Error(`There is no colour token ${name} in src/styles/tokens.css.`);
    const probe = document.createElement('span');
    probe.hidden = true;
    probe.style.color = `var(${name})`;
    inside.append(probe);
    const value = getComputedStyle(probe).color;
    probe.remove();
    return value;
  };
}

/** Calls `fn` when the reader switches the theme, or the system does. */
export function watchTheme(fn: () => void): () => void {
  const observer = new MutationObserver(fn);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  const system = matchMedia('(prefers-color-scheme: dark)');
  system.addEventListener('change', fn);
  return () => {
    observer.disconnect();
    system.removeEventListener('change', fn);
  };
}

/** Writes to a live region. Messages sent close together are read together, and a repeat is read again. */
export function announcer(region: HTMLElement): (text: string) => void {
  let waiting: string[] = [];
  let timer = 0;
  return (text) => {
    waiting.push(text);
    region.textContent = '';
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      region.textContent = waiting.join(' ');
      waiting = [];
    }, 80);
  };
}

/** Longest time a single frame may report, so a stall does not make things jump. */
const LONGEST_FRAME = 0.1;

/** An animation loop that can be held. `step` gets the seconds since the last frame that ran. */
export function frameLoop(step: (seconds: number) => void): { hold(held: boolean): void; stop(): void } {
  let frame = 0;
  let last: number | null = null;
  const tick = (now: number) => {
    frame = requestAnimationFrame(tick);
    const seconds = last === null ? 0 : Math.min(LONGEST_FRAME, (now - last) / 1000);
    last = now;
    step(seconds);
  };
  const stop = () => {
    cancelAnimationFrame(frame);
    frame = 0;
    last = null;
  };
  frame = requestAnimationFrame(tick);
  return {
    hold(held) {
      if (held) stop();
      else if (!frame) frame = requestAnimationFrame(tick);
    },
    stop,
  };
}

/** Tells `fn` whether the element can be seen: on the screen, in a tab that is showing. */
export function watchVisible(element: Element, fn: (visible: boolean) => void): () => void {
  let onScreen = true;
  let known: boolean | null = null;
  const report = () => {
    const visible = onScreen && !document.hidden;
    if (visible === known) return;
    known = visible;
    fn(visible);
  };
  const observer = new IntersectionObserver((entries) => {
    onScreen = entries.at(-1)!.isIntersecting;
    report();
  });
  observer.observe(element);
  document.addEventListener('visibilitychange', report);
  return () => {
    observer.disconnect();
    document.removeEventListener('visibilitychange', report);
  };
}

/* ---------- The harness ---------- */

function checkResult({ score, maxScore, stars }: GameResult): void {
  if (!Number.isFinite(score) || !(maxScore > 0) || score < 0 || score > maxScore || ![0, 1, 2, 3].includes(stars)) {
    throw new Error(`complete() needs 0 <= score <= maxScore and 0 to 3 stars. Got ${JSON.stringify({ score, maxScore, stars })}.`);
  }
}

/** A new seed for each play, or the one in the address (?seed=7) to repeat a game exactly. */
function nextSeed(): number {
  const fixed = new URLSearchParams(location.search).get('seed');
  return fixed !== null && /^\d+$/.test(fixed) ? Number(fixed) : Math.floor(Math.random() * 2 ** 32);
}

const starsText = (stars: number) => `${stars} of 3 stars`;

/** Runs the game in `host`. `load` fetches the game's code. Returns a function that removes the game. */
export function startHarness(host: HTMLElement, load: () => Promise<GameModule>): () => void {
  const slug = host.dataset.game!;
  const part = <T extends HTMLElement = HTMLElement>(name: string) => host.querySelector<T>(`[data-${name}]`)!;
  const help = part<HTMLDetailsElement>('help');
  const start = part<HTMLButtonElement>('start');
  const restart = part<HTMLButtonElement>('restart');
  const pause = part<HTMLButtonElement>('pause');
  const stage = part('stage');
  const result = part('result');
  const problem = part('problem');
  const announce = announcer(part('live'));

  const cleanup = new AbortController();
  const { signal } = cleanup;
  let module: Promise<GameModule> | null = null;
  let end: (() => void) | null = null;

  const fetchGame = () => {
    module ??= load();
    // A failed download must not be remembered, or "Try again" could never work.
    module.catch(() => (module = null));
    return module;
  };

  const showBest = () => {
    const best = getState().games[slug];
    part('best').hidden = !best;
    if (best) part('best-text').textContent = `Your best: ${best.score} points, ${starsText(best.stars)}`;
  };

  /** Stops the game that is running, if any. A game that fails to clean up must not block the next one. */
  const finish = () => {
    const stop = end;
    end = null;
    try {
      stop?.();
    } catch (error) {
      console.error(`The game "${slug}" failed while closing.`, error);
    }
    stage.replaceChildren();
  };

  const fail = (error: unknown, message: string) => {
    console.error(`The game "${slug}" stopped.`, error);
    finish();
    stage.hidden = true;
    result.hidden = true;
    pause.hidden = true;
    restart.hidden = true;
    part('problem-text').textContent = message;
    problem.hidden = false;
  };
  const crashed = (error: unknown) => fail(error, 'Something in this game broke. The rest of the page still works, and your saved scores are safe.');

  /** Moves the keyboard to `target`, unless the reader has gone to another part of the page. */
  const focusOn = (target: HTMLElement) => {
    const now = document.activeElement;
    if (now === null || now === document.body || host.contains(now)) target.focus({ preventScroll: true });
  };

  /** Closing the rules above the stage moves it up, on a phone often off the screen. Show it from its top, unless all of it is in view. */
  const showStage = () => {
    const { top, bottom } = stage.getBoundingClientRect();
    if (top < 0 || bottom > innerHeight) stage.scrollIntoView?.({ block: 'start', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  };

  const showResult = (outcome: GameResult) => {
    checkResult(outcome);
    const { score, maxScore, stars } = outcome;
    const before = getState().games[slug];
    recordGame(slug, { score, stars });
    showBest();
    result.querySelectorAll('[data-star]').forEach((star, i) => star.toggleAttribute('data-won', i < stars));
    part('result-stars').textContent = starsText(stars);
    part('result-score').textContent = `${score} of ${maxScore} points${before && score > before.score ? ', your best so far' : ''}`;
    result.hidden = false;
    // Focus is what makes a screen reader read the panel, so it is not announced as well.
    focusOn(result);
    result.scrollIntoView?.({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  };

  const run = (game: GameModule) => {
    finish();
    result.hidden = true;
    problem.hidden = true;
    stage.hidden = false;
    restart.hidden = false;
    help.open = false;

    const life = new AbortController();
    const loops = new Set<ReturnType<typeof frameLoop>>();
    const pauseListeners = new Set<(paused: boolean) => void>();
    const reasons = new Set<'player' | 'unseen'>();
    let realtime = 0;
    const alive = () => !life.signal.aborted;
    /** Runs game code. An error ends the game with a message instead of leaving it half alive. */
    const guard = <A extends unknown[]>(fn: (...args: A) => void) => (...args: A) => {
      if (!alive()) return;
      try {
        fn(...args);
      } catch (error) {
        crashed(error);
      }
    };

    const setPaused = (reason: 'player' | 'unseen', on: boolean) => {
      const before = reasons.size > 0;
      if (on) reasons.add(reason);
      else reasons.delete(reason);
      const paused = reasons.size > 0;
      pause.textContent = reasons.has('player') ? 'Continue' : 'Pause';
      if (paused === before) return;
      stage.toggleAttribute('data-paused', paused);
      for (const loop of loops) loop.hold(paused);
      for (const fn of pauseListeners) guard(fn)(paused);
    };
    pause.hidden = true;
    pause.addEventListener('click', () => setPaused('player', !reasons.has('player')), { signal: life.signal });
    const unwatch = watchVisible(host, (visible) => setPaused('unseen', !visible));

    const stopThemes: (() => void)[] = [];
    const color = colorReader(stage);
    const colors = new Map<string, string>();
    stopThemes.push(watchTheme(() => colors.clear()));

    // Errors in the game's own event listeners reach `window`. They belong to this game if they happen
    // while an event that passed through the stage is still being delivered.
    let current: Event | null = null;
    const seen = (event: Event) => (current = event);
    for (const type of ['click', 'input', 'change', 'submit', 'keydown', 'keyup', 'pointerdown', 'pointermove', 'pointerup', 'pointercancel']) {
      stage.addEventListener(type, seen, { capture: true, passive: true, signal: life.signal });
    }
    addEventListener('error', (event) => {
      if (current && current !== event && current.eventPhase !== Event.NONE) crashed(event.error ?? event.message);
    }, { signal: life.signal });

    const api: GameApi = {
      complete: (outcome) => {
        if (alive()) showResult(outcome);
      },
      announce: (text) => {
        if (alive()) announce(text);
      },
      rng: seeded(nextSeed()),
      get reducedMotion() {
        return prefersReducedMotion();
      },
      color(token) {
        let value = colors.get(token);
        if (!value) colors.set(token, (value = color(token)));
        return value;
      },
      onThemeChange(fn) {
        const stop = watchTheme(guard(fn));
        stopThemes.push(stop);
        return stop;
      },
      get best() {
        const best = getState().games[slug];
        return best ? { ...best } : null;
      },
      loop(step, options) {
        const loop = frameLoop(guard(step));
        loops.add(loop);
        loop.hold(reasons.size > 0);
        if (options?.realtime) realtime++;
        pause.hidden = realtime === 0;
        return () => {
          if (!loops.delete(loop)) return;
          loop.stop();
          if (options?.realtime) realtime--;
          pause.hidden = realtime === 0;
          if (realtime === 0) setPaused('player', false);
        };
      },
      get paused() {
        return reasons.size > 0;
      },
      onPauseChange(fn) {
        pauseListeners.add(fn);
        return () => pauseListeners.delete(fn);
      },
    };

    let close: (() => void) | undefined;
    end = () => {
      life.abort();
      unwatch();
      for (const loop of loops) loop.stop();
      for (const stop of stopThemes) stop();
      pause.hidden = true;
      stage.removeAttribute('data-paused');
      close?.();
    };
    try {
      close = game.mount(stage, api);
    } catch (error) {
      crashed(error);
      return;
    }
    // The start button has gone, so the keyboard needs a new place, unless the game chose one itself.
    if (alive() && !stage.contains(document.activeElement)) focusOn(stage);
    if (alive()) showStage();
  };

  const begin = async () => {
    start.disabled = true;
    start.textContent = 'Loading';
    try {
      const game = await fetchGame();
      if (signal.aborted) return;
      part('intro-actions').hidden = true;
      run(game);
    } catch (error) {
      if (!signal.aborted) fail(error, 'This game could not be loaded. Check your connection and try again. If that does not help, reload the page.');
    } finally {
      start.disabled = false;
      start.textContent = 'Start';
    }
  };

  for (const button of [start, restart, part('again'), part('retry')]) {
    button.addEventListener('click', () => void begin(), { signal });
  }

  // Fetch the code shortly before it is needed, so that Start answers at once.
  const near = new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    near.disconnect();
    fetchGame().catch(() => {}); // Start tries again and shows the problem.
  }, { rootMargin: '600px' });
  near.observe(host);

  showBest();
  host.toggleAttribute('data-ready', true);

  return () => {
    cleanup.abort();
    near.disconnect();
    finish();
  };
}
