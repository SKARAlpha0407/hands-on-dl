import { describe, expect, it } from 'vitest';
import { DEFAULTS, FEATURES, formatConfig, holdsConfig, MAX_NEURONS, parseConfig, type Config } from '../../src/components/game/playground/config';
import { EXPERIMENTS } from '../../src/components/game/playground/experiments';
import { bestTest, overfits, POINTS, Session, type Moment } from '../../src/components/game/playground/session';
import { describeChance, describeNeuron, describeTraining } from '../../src/components/game/playground/words';

const train = (config: Partial<Config>, epochs: number, seed = 1) => {
  const session = new Session({ ...DEFAULTS, ...config }, { data: seed, weights: seed });
  session.learn(epochs);
  return session;
};

describe('a setup in the address', () => {
  it('survives the round trip', () => {
    const setups: Config[] = [DEFAULTS, ...EXPERIMENTS.map((experiment) => experiment.config), {
      data: 'spiral', noise: 0.45, features: ['x2', 'sinx1'], hidden: [6, 1, 3, 2], activation: 'leakyRelu', optimizer: 'momentum', rate: 0.003, penalty: 'l1', strength: 0.1,
    }];
    for (const setup of setups) expect(parseConfig(`#${formatConfig(setup)}`)).toEqual(setup);
  });

  it('falls back to the defaults for anything missing, unknown or out of range', () => {
    expect(parseConfig('')).toEqual(DEFAULTS);
    expect(parseConfig('#data=moon&noise=7&in=x9&hidden=4.99&act=<script>&rate=1e9&reg=l3&strength=-1&opt=')).toEqual(DEFAULTS);
    expect(parseConfig('hidden=1.2.3.4.5').hidden).toEqual(DEFAULTS.hidden);
    expect(parseConfig('hidden=none').hidden).toEqual([]);
    expect(parseConfig('hidden=').hidden).toEqual(DEFAULTS.hidden);
    expect(parseConfig('noise=0').noise).toBe(0);
    expect(parseConfig('in=x2.x1').features).toEqual(['x1', 'x2']);
  });

  it('is told apart from a jump inside the page', () => {
    for (const setup of [`#${formatConfig(DEFAULTS)}`, '#data=moons', 'hidden=none']) expect(holdsConfig(setup), setup).toBe(true);
    for (const other of ['', '#', '#main', '#experiments', '#main=1']) expect(holdsConfig(other), other).toBe(false);
  });

  it('never hands out arrays that belong to the defaults', () => {
    parseConfig('').hidden.push(3);
    expect(DEFAULTS.hidden).toEqual([4, 2]);
  });
});

describe('a training session', () => {
  it('repeats exactly for the same seeds and starts from other weights for another seed', () => {
    expect(train({}, 30).history).toEqual(train({}, 30).history);
    const other = new Session(DEFAULTS, { data: 1, weights: 2 });
    expect(other.train).toEqual(train({}, 0).train);
    expect(other.now.train).not.toBe(train({}, 0).now.train);
  });

  it('never trains on the test points', () => {
    const { train: learned, test } = train({}, 0);
    const places = new Set(Array.from({ length: POINTS }, (_, i) => `${learned.x[2 * i]},${learned.x[2 * i + 1]}`));
    expect(Array.from({ length: POINTS }, (_, i) => `${test.x[2 * i]},${test.x[2 * i + 1]}`).some((place) => places.has(place))).toBe(false);
  });

  it('solves the default setup within 200 epochs for almost any start', () => {
    const good = Array.from({ length: 12 }, (_, seed) => train({}, 200, seed + 1)).filter((session) => session.testRight >= 0.93);
    expect(good.length).toBeGreaterThanOrEqual(11);
  });

  it('keeps a short, evenly spaced history that always ends with now', () => {
    const { history } = train({ hidden: [2] }, 1500);
    expect(history.length).toBeLessThanOrEqual(400);
    expect(history[0]!.epoch).toBe(0);
    expect(history.at(-1)!.epoch).toBe(1500);
    const gaps = history.slice(1, -1).map((moment, i) => moment.epoch - history[i]!.epoch);
    expect(new Set(gaps).size).toBe(1);
  });

  it('takes a new learning rate and optimiser in the middle of training', () => {
    const session = train({}, 10);
    session.retune({ ...DEFAULTS, optimizer: 'adam', rate: 0.03 });
    session.learn(150);
    expect(session.epoch).toBe(160);
    expect(session.testRight).toBeGreaterThan(0.93);
  });

  it('answers the same on the grid as at single places, for the answer and for every neuron', () => {
    const session = train({ features: FEATURES.map((feature) => feature.value), hidden: [5, 3] }, 20);
    const { chance, layers } = session.response(5);
    expect(chance).toHaveLength(25);
    expect(layers.map((layer) => layer.length)).toEqual([25 * 5, 25 * 3]);
    // Row 1, column 3 of a 5 by 5 grid over -2..2 is x1 = 1, x2 = 1: the top row is the largest x2.
    expect(session.chanceAt(1, 1)).toBeCloseTo(chance[8]!, 12);
    expect(session.network.layers[1]!.activity[2]).toBeCloseTo(layers[1]![8 * 3 + 2]!, 12);
  });

  it('stops with an explanation when the numbers blow up', () => {
    const session = train({ activation: 'linear', hidden: [6, 6, 6, 6], features: FEATURES.map((feature) => feature.value), optimizer: 'momentum', rate: 3 }, 400);
    expect(session.broken).toBe(true);
    expect(session.history.every((moment) => Number.isFinite(moment.train) && Number.isFinite(moment.test))).toBe(true);
    expect(describeTraining(session)).toMatch(/learning rate is too high/);
    const { epoch } = session;
    session.learn(5);
    expect(session.epoch).toBe(epoch);
  });
});

/* Each check below is a promise made in the text of an experiment. */
describe('the experiments do what their text says', () => {
  const SEEDS = Array.from({ length: 10 }, (_, i) => i + 1);
  const run = (id: string, changes: Partial<Config>, epochs: number) => {
    const { config } = EXPERIMENTS.find((experiment) => experiment.id === id)!;
    return SEEDS.map((seed) => train({ ...config, ...changes }, epochs, seed));
  };
  /** The page always starts an experiment with seed 1, so that one must work. So must nearly all others. */
  const holds = (sessions: Session[], check: (session: Session) => boolean) => {
    expect(check(sessions[0]!)).toBe(true);
    expect(sessions.filter(check).length).toBeGreaterThanOrEqual(8);
  };
  const guessing = (session: Session) => Math.abs(session.now.train - Math.log(2)) < 0.035;

  it('line: stuck at 0.69 without a hidden layer, solved with 4 neurons', () => {
    holds(run('line', {}, 200), guessing);
    holds(run('line', { hidden: [4] }, 200), (session) => session.testRight >= 0.87);
  });

  it('clue: x1 times x2 makes 50 epochs enough, and is what the text says it is', () => {
    holds(run('clue', {}, 50), (session) => session.testRight >= 0.95);
    const { train: points } = run('clue', { noise: 0 }, 0)[0]!;
    for (let i = 0; i < points.count; i++) expect(points.x[2 * i]! * points.x[2 * i + 1]! > 0).toBe(points.y[i] === 1);
  });

  it('linear: near 0.69 without an activation, solved with Tanh', () => {
    holds(run('linear', {}, 200), guessing);
    holds(run('linear', { activation: 'tanh' }, 200), (session) => session.testRight >= 0.93);
  });

  it('heart: the test loss climbs while the training loss falls, and L2 at 0.01 prevents it', () => {
    holds(run('heart', {}, 200), (session) => overfits(session.history));
    holds(run('heart', { penalty: 'l2', strength: 0.01 }, 200), (session) => !overfits(session.history) && session.now.test < bestTest(session.history).test * 1.25);
  });

  it('stride: a rate of 3 jumps about, 0.003 barely moves, 0.3 does well', () => {
    const jumps = (session: Session) => session.history.slice(100).filter((moment, i, all) => i > 0 && moment.train > all[i - 1]!.train * 1.2).length >= 10;
    holds(run('stride', {}, 200), jumps);
    holds(run('stride', {}, 200), (session) => session.now.train > 0.2);
    holds(run('stride', { rate: 0.003 }, 200), (session) => session.testRight < 0.8 && session.now.train > 0.5);
    holds(run('stride', { rate: 0.3 }, 200), (session) => session.testRight >= 0.9);
  });

  it('deep: sigmoid stays at 0.69 because the correction fades on its way back, Tanh does not', () => {
    const stuck = run('deep', {}, 200);
    holds(stuck, guessing);
    const size = (values: Float64Array) => Math.sqrt(values.reduce((sum, v) => sum + v * v, 0) / values.length);
    const fading = (session: Session) => size(session.network.layers[0]!.weights.grad) / size(session.network.layers.at(-1)!.weights.grad);
    holds(run('deep', {}, 1), (session) => fading(session) < 0.02);
    holds(run('deep', { activation: 'tanh' }, 1), (session) => fading(session) > 0.1);
    holds(run('deep', { activation: 'tanh' }, 200), (session) => session.testRight >= 0.93);
  });

  it('are all setups the controls can show', () => {
    for (const { config } of EXPERIMENTS) {
      expect(parseConfig(formatConfig(config))).toEqual(config);
      expect(config.hidden.every((count) => count <= MAX_NEURONS)).toBe(true);
    }
  });
});

describe('the words', () => {
  const history = (pairs: [number, number, number][]): Moment[] => pairs.map(([epoch, trained, test]) => ({ epoch, train: trained, test }));

  it('call it overfitting only when the test loss rises and the training loss falls', () => {
    expect(overfits(history([[0, 0.7, 0.7], [50, 0.3, 0.3], [100, 0.1, 0.5]]))).toBe(true);
    expect(overfits(history([[0, 0.7, 0.7], [50, 0.3, 0.3], [100, 0.5, 0.5]]))).toBe(false);
    expect(overfits(history([[0, 0.7, 0.7], [50, 0.3, 0.3], [100, 0.1, 0.31]]))).toBe(false);
    expect(overfits(history([[0, 0.7, 0.7]]))).toBe(false);
  });

  it('describe the state of the training', () => {
    expect(describeTraining(train({}, 0))).toMatch(/^Not trained yet\..* \d+ of 100 test points/);
    expect(describeTraining(train({}, 1))).toMatch(/^After 1 epoch, /);
    expect(describeTraining(train({ data: 'corners', hidden: [] }, 120))).toMatch(/what guessing scores/);
  });

  it('write out the sum of a neuron with the weights it really has', () => {
    const session = train({ hidden: [2, 1] }, 0);
    session.network.layers[0]!.weights.value.set([0.5, -1.234, 0, 0]);
    session.network.layers[0]!.bias.value.set([-0.1, 0]);
    expect(describeNeuron(session, { ...DEFAULTS, hidden: [2, 1] }, 0, 0)).toBe('It works out 0.50 x₁ − 1.23 x₂ − 0.10 and puts the result through Tanh.');
    expect(describeNeuron(session, { ...DEFAULTS, hidden: [2, 1] }, 1, 0)).toMatch(/n1 .* n2 .*first neuron of layer 1/);
  });

  it('name water, land and the shoreline', () => {
    expect(describeChance(1, -0.5, 0.83)).toBe('At x₁ = 1.0, x₂ = −0.5: land, 83% sure');
    expect(describeChance(0, 0, 0.1)).toMatch(/water, 90% sure/);
    expect(describeChance(0, 0, 0.501)).toMatch(/shoreline/);
  });
});
