/**
 * Whisper Chain: a whisper goes up 20 stations and an echo comes back. Each station multiplies the
 * volume, so what arrives is a long product, as in a deep network. No DOM in this file.
 */
import type { Rng } from '../../lib/nn/random';

export const STATIONS = 20;
export const ROUNDS = 3;
export const TRIALS = 10;
/** Tests that must pass, out of TRIALS, to win a line. */
export const NEED = 8;
/** Usable volume at every station: from 1 / BAND to BAND. */
export const BAND = 4;
export const LEVELLERS = 3;
export const BYPASSES = 3;
export const BROKEN = 0.03;
const FAULT_SPREAD = 0.22;
export const DIAL = { min: 0.5, max: 2, step: 0.05 };

export interface Faults { up: number[]; echo: number[] }
export interface Line { base: number; broken: number[]; sample: Faults; trials: Faults[] }
/** Stations are numbered from 0. A leveller sits just after its station. */
export interface Setup { gain: number; levellers: ReadonlySet<number>; bypasses: ReadonlySet<number> }
export interface Volumes { up: number[]; echo: number[] }

function normal(rng: Rng): number {
  return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
}

function faults(rng: Rng): Faults {
  const side = () => Array.from({ length: STATIONS }, () => Math.exp(FAULT_SPREAD * normal(rng)));
  return { up: side(), echo: side() };
}

function pick(rng: Rng, n: number): number[] {
  const all = Array.from({ length: STATIONS }, (_, i) => i);
  return Array.from({ length: n }, () => all.splice(Math.floor(rng() * all.length), 1)[0]!).sort((a, b) => a - b);
}

/** A quiet line, a line with broken stations, and a loud line with broken stations. */
export function newGame(rng: Rng): Line[] {
  return [
    { base: 0.75, broken: 0 },
    { base: 1, broken: 3 },
    { base: 1.33, broken: 3 },
  ].map(({ base, broken }) => ({
    base,
    broken: pick(rng, broken),
    sample: faults(rng),
    trials: Array.from({ length: TRIALS }, () => faults(rng)),
  }));
}

export function run(line: Line, setup: Setup, fault: Faults): Volumes {
  const factor = (k: number, f: number) => {
    const through = setup.gain * line.base * f * (line.broken.includes(k) ? BROKEN : 1);
    // A bypass adds what came in to what the station puts out.
    return setup.bypasses.has(k) ? 1 + through : through;
  };
  const up: number[] = [];
  const echo = new Array<number>(STATIONS);
  let v = 1;
  for (let k = 0; k < STATIONS; k++) {
    v *= factor(k, fault.up[k]!);
    up.push(v);
    if (setup.levellers.has(k)) v = 1;
  }
  v = 1;
  for (let k = STATIONS - 1; k >= 0; k--) {
    if (setup.levellers.has(k)) v = 1;
    v *= factor(k, fault.echo[k]!);
    echo[k] = v;
  }
  return { up, echo };
}

export const usable = (v: number): boolean => v >= 1 / BAND && v <= BAND;

export interface Trouble { side: 'whisper' | 'echo'; station: number; loud: boolean }

/** The first station, along the way of travel, where a signal stops being usable. */
export function troubles({ up, echo }: Volumes): Trouble[] {
  const found: Trouble[] = [];
  const a = up.findIndex((v) => !usable(v));
  if (a >= 0) found.push({ side: 'whisper', station: a, loud: up[a]! > 1 });
  for (let k = STATIONS - 1; k >= 0; k--) {
    if (usable(echo[k]!)) continue;
    found.push({ side: 'echo', station: k, loud: echo[k]! > 1 });
    break;
  }
  return found;
}

export const passed = (line: Line, setup: Setup): number =>
  line.trials.filter((fault) => troubles(run(line, setup, fault)).length === 0).length;

/** What to say after a test, in the words of the lesson. */
export function explain(line: Line, setup: Setup): string {
  const open = line.broken.filter((k) => !setup.bypasses.has(k));
  if (open.length) return `Station ${open[0]! + 1} is broken and lets almost nothing through. One factor near 0 ruins the whole product, so it needs a bypass.`;
  const doubled = [...setup.bypasses].filter((k) => !line.broken.includes(k));
  if (doubled.length) return `The bypass at station ${doubled[0]! + 1} is on a healthy station. The path adds to the station, so the volume about doubles there.`;
  const typical = setup.gain * line.base;
  if (typical < 0.9) return `Each healthy station multiplies by about ${typical.toFixed(2)}. Below 1, many factors fade. Turn the dial up.`;
  if (typical > 1.1) return `Each healthy station multiplies by about ${typical.toFixed(2)}. Above 1, many factors blow up. Turn the dial down.`;
  if (setup.levellers.size < LEVELLERS) return 'Small faults multiply too. A leveller starts the volume again at 1, so that faults cannot pile up past it.';
  if (passed(line, setup) >= NEED) return 'The dial keeps each factor near 1, levellers stop faults from piling up, and bypasses carry the signal past dead stations.';
  const cuts = [-1, ...[...setup.levellers].sort((x, y) => x - y), STATIONS - 1];
  const longest = Math.max(...cuts.slice(1).map((k, i) => k - cuts[i]!));
  return longest > 6
    ? `The dial is good, but ${longest} stations in a row have no leveller. Spread the levellers more evenly.`
    : 'Dial and levellers are sound. This set of faults was unlucky: small faults still multiply between levellers.';
}

export const stars = (results: readonly number[]): number => results.filter((n) => n >= NEED).length;
