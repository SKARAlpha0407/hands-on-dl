/** Every setting of the playground, and how a setup is written in the page's address. */
import type { ActivationName, DatasetName, OptimizerName, PenaltyName } from '../../../lib/nn';

export type FeatureName = 'x1' | 'x2' | 'x1sq' | 'x2sq' | 'x1x2' | 'sinx1' | 'sinx2';

export interface Config {
  data: DatasetName;
  /** Standard deviation of the push given to every point, in map units. */
  noise: number;
  /** In the order of FEATURES. At least one. */
  features: FeatureName[];
  /** Neurons in each hidden layer, first layer first. Empty for no hidden layer. */
  hidden: number[];
  activation: ActivationName;
  optimizer: OptimizerName;
  rate: number;
  penalty: PenaltyName;
  strength: number;
}

export interface Choice<T> { value: T; label: string }

export const DATASETS: readonly Choice<DatasetName>[] = [
  { value: 'clumps', label: 'Two clumps' },
  { value: 'ring', label: 'Island' },
  { value: 'corners', label: 'Four corners' },
  { value: 'moons', label: 'Two moons' },
  { value: 'spiral', label: 'Spiral' },
];

export interface Feature extends Choice<FeatureName> {
  /** The name for screen readers. */
  spoken: string;
  of(x1: number, x2: number): number;
}
export const FEATURES: readonly Feature[] = [
  { value: 'x1', label: 'x₁', spoken: 'x1, left to right', of: (a) => a },
  { value: 'x2', label: 'x₂', spoken: 'x2, bottom to top', of: (_a, b) => b },
  { value: 'x1sq', label: 'x₁²', spoken: 'x1 squared', of: (a) => a * a },
  { value: 'x2sq', label: 'x₂²', spoken: 'x2 squared', of: (_a, b) => b * b },
  { value: 'x1x2', label: 'x₁x₂', spoken: 'x1 times x2', of: (a, b) => a * b },
  { value: 'sinx1', label: 'sin πx₁', spoken: 'sine of pi x1', of: (a) => Math.sin(Math.PI * a) },
  { value: 'sinx2', label: 'sin πx₂', spoken: 'sine of pi x2', of: (_a, b) => Math.sin(Math.PI * b) },
];

export const ACTIVATIONS: readonly Choice<ActivationName>[] = [
  { value: 'tanh', label: 'Tanh' },
  { value: 'relu', label: 'ReLU' },
  { value: 'leakyRelu', label: 'Leaky ReLU' },
  { value: 'sigmoid', label: 'Sigmoid' },
  { value: 'linear', label: 'None (linear)' },
];
export const OPTIMIZERS: readonly Choice<OptimizerName>[] = [
  { value: 'sgd', label: 'SGD' },
  { value: 'momentum', label: 'SGD with momentum' },
  { value: 'adam', label: 'Adam' },
];
export const RATES: readonly number[] = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3];
export const PENALTIES: readonly Choice<PenaltyName>[] = [
  { value: 'none', label: 'None' },
  { value: 'l2', label: 'L2 (shrinks all weights)' },
  { value: 'l1', label: 'L1 (pushes weights to 0)' },
];
export const STRENGTHS: readonly number[] = [0.001, 0.003, 0.01, 0.03, 0.1];
/** The slider moves in steps of 0.05. */
export const MAX_NOISE = 0.5;
export const MAX_LAYERS = 4;
export const MAX_NEURONS = 6;

export const DEFAULTS: Config = {
  data: 'ring', noise: 0.1, features: ['x1', 'x2'], hidden: [4, 2], activation: 'tanh', optimizer: 'sgd', rate: 0.1,
  penalty: 'none', strength: 0.003,
};

/** 'data=ring&noise=0.1&in=x1.x2&hidden=4.2&act=tanh&opt=sgd&rate=0.1&reg=none&strength=0.003' */
export function formatConfig(config: Config): string {
  return Object.entries({
    data: config.data, noise: config.noise, in: config.features.join('.'), hidden: config.hidden.join('.') || 'none',
    act: config.activation, opt: config.optimizer, rate: config.rate, reg: config.penalty, strength: config.strength,
  }).map(([key, value]) => `${key}=${value}`).join('&');
}

const KEYS = formatConfig(DEFAULTS).split('&').map((part) => part.split('=')[0]!);
/** Whether an address holds a setup. "#main", where the skip link leads, does not. */
export function holdsConfig(text: string): boolean {
  const query = new URLSearchParams(text.replace(/^[#?]/, ''));
  return KEYS.some((key) => query.has(key));
}

/** Reads a setup from the address. Anything missing or not on offer falls back to `base`. */
export function parseConfig(text: string, base: Config = DEFAULTS): Config {
  const query = new URLSearchParams(text.replace(/^[#?]/, ''));
  const pick = <T extends string>(key: string, choices: readonly Choice<T>[], fallback: T) =>
    choices.find((choice) => choice.value === query.get(key))?.value ?? fallback;
  const number = (key: string, allowed: readonly number[], fallback: number) =>
    allowed.find((value) => query.has(key) && value === Number(query.get(key))) ?? fallback;

  const wanted = query.get('in')?.split('.') ?? [];
  const features = FEATURES.map((feature) => feature.value).filter((name) => wanted.includes(name));
  const noise = Number(query.get('noise') ?? NaN);
  const text_ = query.get('hidden');
  const layers = text_ === 'none' ? [] : text_?.split('.').map(Number);
  const layersFit = layers && layers.length <= MAX_LAYERS && layers.every((n) => Number.isInteger(n) && n >= 1 && n <= MAX_NEURONS);
  return {
    data: pick('data', DATASETS, base.data),
    noise: noise >= 0 && noise <= MAX_NOISE ? Math.round(noise * 20) / 20 : base.noise,
    features: features.length ? features : [...base.features],
    hidden: layersFit ? layers : [...base.hidden],
    activation: pick('act', ACTIVATIONS, base.activation),
    optimizer: pick('opt', OPTIMIZERS, base.optimizer),
    rate: number('rate', RATES, base.rate),
    penalty: pick('reg', PENALTIES, base.penalty),
    strength: number('strength', STRENGTHS, base.strength),
  };
}
