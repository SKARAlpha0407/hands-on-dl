/**
 * Loop Builder: a training loop made of cards. A real network from src/lib/nn obeys the cards, 40 laps
 * long, and nothing here pretends: the loss curve, the gradients in the pack and the faults all come
 * from running the program. No DOM in this file.
 *
 * The network draws a height map from 24 survey posts. "The pack" is the place where gradients wait,
 * the `.grad` of PyTorch: backward adds to it, the step reads it, and only clearing empties it.
 */
import { mse } from '../../lib/nn/losses';
import { Network } from '../../lib/nn/network';
import { sgd } from '../../lib/nn/optimizers';
import { shuffle, type Rng } from '../../lib/nn/random';

export const LAPS = 40;
/** The loss has to stay at or below this for the last five laps. */
export const GOAL = 0.1;
const RATE = 0.25;
const HIDDEN = 8;
/** The map runs from -WEST_EAST to WEST_EAST and from -NORTH_SOUTH to NORTH_SOUTH. */
export const WEST_EAST = 2;
export const NORTH_SOUTH = 1.4;

/* ---------- Cards ---------- */

export type CardId =
  | 'clear' | 'predict' | 'measure' | 'backward' | 'step'
  | 'clear-loss' | 'halve'
  | 'spare-clear' | 'predict-west' | 'backward-west' | 'predict-east' | 'backward-east';
/** The line in a list of cards. What stands below it lies beside the trail and is not run. */
export const BESIDE = 'beside';
export type Item = CardId | typeof BESIDE;

export const CARDS: Record<CardId, { name: string; does: string }> = {
  clear: { name: 'Clear gradients', does: 'Empties the pack' },
  'spare-clear': { name: 'Clear gradients', does: 'Empties the pack' },
  predict: { name: 'Predict', does: 'Weights and posts give predictions' },
  measure: { name: 'Measure loss', does: 'Compares them with the true heights' },
  backward: { name: 'Backward', does: 'Adds the gradient to the pack' },
  step: { name: 'Step', does: 'Moves the weights, using the pack' },
  'clear-loss': { name: 'Clear the loss', does: 'Forgets the loss, back to 0' },
  halve: { name: 'Halve the rate', does: 'Makes every later step half as long' },
  'predict-west': { name: 'Predict west', does: 'And measures the loss. Fills the memory' },
  'backward-west': { name: 'Backward west', does: 'Adds to the pack. Frees the memory' },
  'predict-east': { name: 'Predict east', does: 'And measures the loss. Fills the memory' },
  'backward-east': { name: 'Backward east', does: 'Adds to the pack. Frees the memory' },
};

/** The cards that are run, in order. */
export const program = (order: readonly Item[]): CardId[] => {
  const end = order.indexOf(BESIDE);
  return (end < 0 ? order : order.slice(0, end)) as CardId[];
};

/* ---------- The land and the network ---------- */

export type Half = 'west' | 'east';
export interface Post { x: number; y: number; height: number }

export interface Survey {
  posts: readonly Post[];
  /** The starting weights, one array for each weight or bias array of the network. */
  start: readonly Float64Array[];
}

const between = (rng: Rng, low: number, high: number) => low + (high - low) * rng();

/** A hill on one side of the map and a hollow on the other, so that half the posts teach half the land. */
function drawSurvey(rng: Rng): Survey {
  const side = rng() < 0.5 ? -1 : 1;
  const bump = (where: number) => ({ x: where * between(rng, 0.85, 1.2), y: between(rng, -0.5, 0.5), size: between(rng, 0.75, 0.95) });
  const hill = bump(side);
  const hollow = bump(-side);
  const rise = (x: number, y: number, b: typeof hill) => 1.3 * Math.exp(-((x - b.x) ** 2 + (y - b.y) ** 2) / (2 * b.size ** 2));
  const posts: Post[] = [];
  while (posts.length < 24) {
    const x = (posts.length < 12 ? -1 : 1) * between(rng, 0.14, 1.85);
    const y = between(rng, -1.25, 1.25);
    if (posts.some((p) => Math.hypot(p.x - x, p.y - y) < 0.33)) continue;
    posts.push({ x, y, height: rise(x, y, hill) - rise(x, y, hollow) });
  }
  const { params } = new Network({ sizes: [2, HIDDEN, 1], activation: 'tanh', rng });
  return { posts, start: params.map((p) => p.value.slice()) };
}

/** A network with the given weights. */
export function networkWith(weights: readonly Float64Array[]): Network {
  const net = new Network({ sizes: [2, HIDDEN, 1], activation: 'tanh', init: () => 0, rng: () => 0 });
  net.params.forEach((param, i) => param.value.set(weights[i]!));
  return net;
}

const ofHalf = (posts: readonly Post[], half?: Half) => posts.filter((p) => !half || (half === 'west' ? p.x < 0 : p.x > 0));

/** The mean squared miss of these weights over all posts. */
export function lossOf(survey: Survey, weights: readonly Float64Array[]): number {
  const { posts } = survey;
  const outputs = networkWith(weights).forward(new Float64Array(posts.flatMap((p) => [p.x, p.y])), posts.length);
  return mse(outputs, posts.map((p) => p.height)).loss;
}

/* ---------- Running a program ---------- */

/** One gradient in the pack. */
export interface Stone {
  lap: number;
  half?: Half;
  /** How often the weights had moved when it was measured. */
  version: number;
}

export type Halt = 'nothing-to-measure' | 'nothing-to-go-back-from' | 'weights-changed' | 'memory-full';

/** What one card did. */
export interface Moment { lap: number; card: CardId; pack: readonly Stone[]; length: number }

export interface Run {
  program: readonly CardId[];
  /** The loss over all posts at the start and after each finished lap. */
  losses: number[];
  /** The weights at the start and after each finished lap. */
  weights: (readonly Float64Array[])[];
  /** Every card of the first three laps. */
  moments: Moment[];
  /** What each step found in the pack, one entry for each lap in which a step ran. */
  used: { lap: number; stones: readonly Stone[]; version: number }[];
  halted: { lap: number; card: CardId; why: Halt } | null;
  /** Whether the loss stayed at or below the goal for the last five laps. */
  reached: boolean;
}

/** Laps that the walker shows card by card. */
export const SLOW_LAPS = 3;

export function execute(survey: Survey, cards: readonly CardId[], laps = LAPS): Run {
  const net = networkWith(survey.start);
  const optimiser = sgd(RATE);
  const copy = () => net.params.map((p) => p.value.slice());
  const run: Run = { program: [...cards], losses: [lossOf(survey, survey.start)], weights: [copy()], moments: [], used: [], halted: null, reached: false };
  let pack: Stone[] = [];
  let version = 0;
  /** What predict left behind for backward: its predictions belong to these posts and these weights. */
  let kept: { half?: Half; version: number; outputs: Float64Array; targets: number[]; grad: Float64Array | null } | null = null;

  const predict = (half?: Half): Halt | null => {
    if (half && kept) return 'memory-full';
    const posts = ofHalf(survey.posts, half);
    const outputs = net.forward(new Float64Array(posts.flatMap((p) => [p.x, p.y])), posts.length).slice();
    kept = { half, version, outputs, targets: posts.map((p) => p.height), grad: null };
    return null;
  };
  const measure = (): Halt | null => {
    if (!kept) return 'nothing-to-measure';
    // Each half counts for half, so the gradients of both add up to the gradient of the whole.
    const share = kept.half ? 0.5 : 1;
    kept.grad = mse(kept.outputs, kept.targets).grad.map((g) => g * share);
    return null;
  };
  const backward = (lap: number, half?: Half): Halt | null => {
    if (!kept?.grad || kept.half !== half) return 'nothing-to-go-back-from';
    if (kept.version !== version) return 'weights-changed';
    net.backward(kept.grad);
    pack = [...pack, { lap, ...(half && { half }), version }];
    kept = null;
    return null;
  };

  const act = (card: CardId, lap: number): Halt | null => {
    switch (card) {
      case 'clear': case 'spare-clear':
        net.zeroGrad();
        pack = [];
        return null;
      case 'predict': return predict();
      case 'predict-west': return predict('west') ?? measure();
      case 'predict-east': return predict('east') ?? measure();
      case 'measure': return measure();
      case 'backward': return backward(lap);
      case 'backward-west': return backward(lap, 'west');
      case 'backward-east': return backward(lap, 'east');
      case 'step':
        run.used.push({ lap, stones: pack, version });
        // PyTorch skips weights that have no gradient, and a gradient of zero moves nothing either.
        if (pack.length) {
          optimiser.step(net.params);
          version++;
        }
        return null;
      case 'clear-loss':
        if (kept) kept.grad = null;
        return null;
      case 'halve':
        optimiser.rate /= 2;
        return null;
    }
  };

  for (let lap = 1; lap <= laps; lap++) {
    for (const card of cards) {
      const why = act(card, lap);
      if (why) {
        run.halted = { lap, card, why };
        return run;
      }
      if (lap <= SLOW_LAPS) {
        const length = Math.sqrt(net.params.reduce((sum, p) => p.grad.reduce((s, g) => s + g * g, sum), 0));
        run.moments.push({ lap, card, pack, length: pack.length ? length : 0 });
      }
    }
    run.weights.push(copy());
    run.losses.push(lossOf(survey, run.weights.at(-1)!));
  }
  run.reached = run.losses.slice(-5).every((loss) => loss <= GOAL);
  return run;
}

/* ---------- What was wrong ---------- */

export type Fault = 'halted' | 'no-step' | 'empty' | 'pile' | 'half' | 'halve';

/**
 * The fault in a run, read from what its steps found in the pack, or null for a sound loop. A sound step
 * uses every post exactly once, measured at the weights that it is about to move.
 */
export function fault(run: Run): Fault | null {
  if (run.halted) return 'halted';
  const last = run.used.at(-1);
  if (!last) return 'no-step';
  if (!last.stones.length) return 'empty';
  const halves = last.stones.map((s) => s.half ?? 'all');
  if (new Set(halves).size < halves.length || last.stones.some((s) => s.version !== last.version)) return 'pile';
  if (halves[0] !== 'all' && halves.length < 2) return 'half';
  return run.program.includes('halve') ? 'halve' : null;
}

/* ---------- Stages ---------- */

export type StageId = 'build' | 'call' | 'halves';
/** What the step of lap 3 finds in the pack. */
export type Call = 'nothing' | 'this' | 'last' | 'all';
export const CALLS: Record<Call, string> = {
  nothing: 'Nothing, the pack is empty',
  last: 'The gradient of lap 2',
  this: 'The gradient of lap 3',
  all: 'The gradients of laps 1, 2 and 3',
};

export interface Stage {
  id: StageId;
  survey: Survey;
  /** The order it began with. */
  first: readonly Item[];
  order: Item[];
  runs: Run[];
  /** Runs that the player may start. In a call stage these are repairs. */
  budget: number;
  /** Call stages only. */
  called?: Call;
  answer?: Call;
  /** The one card that has left its place. */
  moved?: CardId;
  done: boolean;
  won: boolean;
  points: number;
}

export const BUILD_POINTS: readonly number[] = [60, 40, 25, 10];
export const CALL_POINTS = 25;
export const REPAIR_POINTS: readonly number[] = [15, 5];
export const HALVES_POINTS: readonly number[] = [120, 80, 40, 20];
export const CALL_LOOPS = 3;
export const MAX_SCORE = BUILD_POINTS[0]! + CALL_LOOPS * (CALL_POINTS + REPAIR_POINTS[0]!) + HALVES_POINTS[0]!;

export function stars(score: number): number {
  return score >= 265 ? 3 : score >= 225 ? 2 : score >= 110 ? 1 : 0;
}

const TEXTBOOK: readonly CardId[] = ['clear', 'predict', 'measure', 'backward', 'step'];
const HALF_BY_HALF: readonly CardId[] = ['clear', 'predict-west', 'backward-west', 'predict-east', 'backward-east', 'step'];
const without = (cards: readonly CardId[], ...out: CardId[]) => cards.filter((card) => !out.includes(card));

/** Loops that must reach the goal, and faults that must miss it clearly, on every land a player sees. */
const MUST_WORK: readonly (readonly CardId[])[] = [TEXTBOOK, ['step', 'clear', 'predict', 'measure', 'backward']];
const MUST_FAIL: readonly (readonly CardId[])[] = [
  without(TEXTBOOK, 'clear'), ['step', 'predict', 'measure', 'backward'],
  [...without(TEXTBOOK, 'clear'), 'halve'], ['halve', ...without(TEXTBOOK, 'clear')],
  without(HALF_BY_HALF, 'predict-west', 'backward-west'), without(HALF_BY_HALF, 'predict-east', 'backward-east'),
  ['predict-west', 'backward-west', 'step', 'predict-east', 'backward-east'],
  ['predict-east', 'backward-east', 'step', 'predict-west', 'backward-west'],
];

/** The worst loss of the last five laps. */
export const settled = (run: Run): number => Math.max(...run.losses.slice(-5));

/** Draws land until the difference between sound and faulty loops is plain to see on the loss curve. */
export function newSurvey(rng: Rng): Survey {
  for (;;) {
    const survey = drawSurvey(rng);
    const first = lossOf(survey, survey.start);
    if (first < 4 * GOAL || first > 20 * GOAL) continue;
    if (MUST_WORK.every((cards) => settled(execute(survey, cards)) < 0.9 * GOAL)
      && MUST_FAIL.every((cards) => settled(execute(survey, cards)) > 1.4 * GOAL)) return survey;
  }
}

/** Whether the loop works, by what its steps use. The tests prove that the loss agrees. */
export const sound = (survey: Survey, order: readonly Item[]): boolean => fault(execute(survey, program(order), 4)) === null;

const stage = (id: StageId, survey: Survey, order: readonly Item[], budget: number): Stage =>
  ({ id, survey, first: [...order], order: [...order], runs: [], budget, done: false, won: false, points: 0 });

export function newBuild(rng: Rng, survey = newSurvey(rng)): Stage {
  for (;;) {
    const order = shuffle([...TEXTBOOK], rng);
    if (!sound(survey, order)) return stage('build', survey, order, BUILD_POINTS.length);
  }
}

export function newHalves(rng: Rng, survey = newSurvey(rng)): Stage {
  const order = shuffle(without(HALF_BY_HALF, 'clear'), rng);
  return stage('halves', survey, [...order, BESIDE, 'clear', 'spare-clear'], HALVES_POINTS.length);
}

/** The loops of round 2: gradients that pile up, a clear that comes too late, and one that looks odd. */
export function newCalls(rng: Rng, survey = newSurvey(rng)): Stage[] {
  const pick = <T>(from: readonly T[]): T => from[Math.floor(rng() * from.length)]!;
  const pile: Item[] = ['predict', 'measure', 'backward', 'step', BESIDE, ...shuffle<CardId[]>(['clear', 'clear-loss', 'halve'], rng)];
  const late: Item[] = ['predict', 'measure', 'backward', 'clear', 'step'];
  const odd = pick<Item[]>([
    // The step comes before backward, and clear has already removed the gradient of the lap before.
    ['predict', 'measure', 'step', 'backward', 'clear'], ['predict', 'step', 'measure', 'backward', 'clear'],
    // These work: the step uses the gradient of the lap before, and the weights have not moved since.
    ['step', 'clear', 'predict', 'measure', 'backward'], ['step', 'predict', 'clear', 'measure', 'backward'],
  ]);
  return [pile, ...shuffle([late, odd], rng)].map((order) => {
    const made = stage('call', survey, order, REPAIR_POINTS.length);
    made.answer = readCall(execute(survey, program(order), SLOW_LAPS));
    return made;
  });
}

/** What the step of lap 3 found. */
export function readCall(run: Run): Call {
  const laps = run.used.find((use) => use.lap === 3)!.stones.map((stone) => stone.lap);
  return laps.length === 0 ? 'nothing' : laps.length > 1 ? 'all' : laps[0] === 3 ? 'this' : 'last';
}

/** The whole game: one loop to build, three to call and repair, one to train by halves. */
export const newGame = (rng: Rng, land: (rng: Rng) => Survey = newSurvey): Stage[] =>
  [newBuild(rng, land(rng)), ...newCalls(rng, land(rng)), newHalves(rng, land(rng))];

/* ---------- Playing ---------- */

/** Whether the player may move this card now. In a call stage only one card may leave its place. */
export const canMove = (at: Stage, card: CardId): boolean =>
  !at.done && (at.id !== 'call' || (at.called !== undefined && (at.moved === undefined || at.moved === card)));

/** Moves a card one place up (-1) or down (1). Returns whether it could. */
export function shift(at: Stage, card: CardId, by: -1 | 1): boolean {
  const from = at.order.indexOf(card);
  const to = from + by;
  if (!canMove(at, card) || from < 0 || to < 0 || to >= at.order.length) return false;
  at.order.splice(from, 1);
  at.order.splice(to, 0, card);
  at.moved = at.order.every((item, i) => item === at.first[i]) ? undefined : card;
  return true;
}

export function putBack(at: Stage): void {
  at.order = [...at.first];
  at.moved = undefined;
}

/** Says what the step of lap 3 will find, then lets the loop run as it is. */
export function makeCall(at: Stage, call: Call): Run {
  if (at.id !== 'call' || at.called) throw new Error('There is nothing to call here.');
  at.called = call;
  if (call === at.answer) at.points += CALL_POINTS;
  const run = execute(at.survey, program(at.order));
  if (fault(run) === null) {
    // Nothing to repair, so the call is worth everything.
    if (call === at.answer) at.points += REPAIR_POINTS[0]!;
    at.done = true;
    at.won = call === at.answer;
  }
  return run;
}

/** Runs the player's own order and gives points for it. */
export function runLoop(at: Stage): Run {
  if (at.done || (at.id === 'call' && !at.called)) throw new Error('This loop cannot be run now.');
  const run = execute(at.survey, program(at.order));
  const table = at.id === 'build' ? BUILD_POINTS : at.id === 'call' ? REPAIR_POINTS : HALVES_POINTS;
  at.runs.push(run);
  if (fault(run) === null) {
    at.points += table[at.runs.length - 1]!;
    at.won = true;
  }
  at.done = at.won || at.runs.length >= at.budget;
  return run;
}

export const runsLeft = (at: Stage): number => at.budget - at.runs.length;

/** Every order that is one moved card away from this one. */
export function oneMoves(order: readonly Item[]): Item[][] {
  const found = new Map<string, Item[]>();
  for (const card of order) {
    if (card === BESIDE) continue;
    const rest = order.filter((item) => item !== card);
    order.forEach((_, to) => {
      const next = [...rest.slice(0, to), card, ...rest.slice(to)];
      found.set(next.join(), next);
    });
  }
  found.delete(order.join());
  return [...found.values()];
}

/** An order that works, for a player who has run out of runs. */
export function solution(at: Stage): Item[] {
  if (at.id === 'halves') return [...HALF_BY_HALF, BESIDE, 'spare-clear'];
  if (at.id === 'build') return [...TEXTBOOK];
  // One card may move in round 2. The usual order comes first, where one move leads to it.
  const works = oneMoves(at.first).filter((order) => sound(at.survey, order));
  return works.find((order) => program(order).join() === TEXTBOOK.join()) ?? works[0]!;
}

/* ---------- Words ---------- */

/** Two meaningful digits: 0.062, 0.85, 1.3, 12. */
export function show(value: number): string {
  if (value >= 10) return value >= 1000 ? 'over 1000' : String(Math.round(value));
  if (value >= 1) return value.toFixed(1);
  return value >= 0.1 ? value.toFixed(2) : value.toFixed(3);
}
export const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;
const list = (parts: readonly string[]) => (parts.length < 2 ? parts.join('') : `${parts.slice(0, -1).join(', ')} and ${parts.at(-1)}`);

/** 'the gradients of laps 1, 2 and 3', or for halves 'west and east of lap 3'. */
export function contents(stones: readonly Stone[]): string {
  if (!stones.length) return 'nothing';
  const laps = [...new Set(stones.map((s) => s.lap))];
  const lapWords = laps.length > 4 ? `${laps.length} laps` : `${laps.length === 1 ? 'lap' : 'laps'} ${list(laps.map(String))}`;
  const halves = [...new Set(stones.flatMap((s) => (s.half ? [s.half] : [])))];
  return `the ${stones.length === 1 ? 'gradient' : 'gradients'} of ${halves.length ? `the ${list(halves)} ${halves.length === 1 ? 'half' : 'halves'} from ` : ''}${lapWords}`;
}

/** What the loss did, in one sentence. */
export function curveWords(run: Run): string {
  const [first, last] = [run.losses[0]!, run.losses.at(-1)!];
  const tail = run.losses.slice(-10);
  const [low, high] = [Math.min(...tail), Math.max(...tail)];
  if (run.losses.every((loss) => loss === first)) return `The loss stayed at ${show(first)} for all ${LAPS} laps.`;
  if (run.reached) return `The loss fell from ${show(first)} to ${show(last)}, below the goal of ${GOAL}.`;
  if (high > 1000) return 'The loss exploded.';
  if (high > 1.3 * low) return `The loss never settled: in the last ten laps it moved between ${show(low)} and ${show(high)}.`;
  return `The loss went from ${show(first)} to ${show(last)} and missed the goal of ${GOAL}.`;
}

const HALTS: Record<Halt, (lap: number, card: CardId, cards: readonly CardId[]) => string> = {
  'nothing-to-measure': () => 'The loop stopped on lap 1 at Measure loss. There was no prediction to compare with the true heights yet, so Predict has to come first.',
  'nothing-to-go-back-from': (_lap, card, cards) => (cards.includes('clear-loss') && cards.indexOf('measure') < cards.indexOf('backward')
    ? 'The loop stopped on lap 1 at Backward. It works back from the loss, and Clear the loss had removed it. The loss is not what piles up.'
    : card === 'backward' ? 'The loop stopped on lap 1 at Backward. It works back from a loss, and no loss had been measured yet.'
    : `The loop stopped at ${CARDS[card].name}. It works back from the loss of that half, and that loss had not been measured yet.`),
  'weights-changed': (lap, card) => `The loop stopped on lap ${lap} at ${CARDS[card].name}. A step had changed the weights since Predict, so the values that Predict kept no longer fit. PyTorch stops with an error here too. Keep Step out of the stretch from Predict to Backward.`,
  'memory-full': (lap) => `The loop stopped on lap ${lap}: the memory is full. Predicting keeps its values until Backward has used them, and there is only room for one half. Finish one half before you start the other.`,
};

/** What a run did and why, in terms of the pack. */
export function explainRun(run: Run): string {
  const kind = fault(run);
  const cards = run.program;
  const at = (card: CardId) => cards.indexOf(card);
  const byHalves = cards.some((card) => card.endsWith('-west') || card.endsWith('-east'));
  const curve = curveWords(run);
  switch (kind) {
    case 'halted': return HALTS[run.halted!.why](run.halted!.lap, run.halted!.card, cards);
    case 'no-step': return `${curve} Step is not on the trail, so nothing ever moved the weights.`;
    case 'empty': {
      const backwards = cards.filter((card) => card.startsWith('backward'));
      if (!backwards.length) return `${curve} No Backward is on the trail, so every step found an empty pack.`;
      return backwards.some((card) => at(card) < at('step'))
        ? `${curve} Clear gradients emptied the pack after Backward had filled it and before Step could use it. A step with an empty pack moves nothing, and no error tells you.`
        : `${curve} Step came before Backward, so this lap's gradient was not there yet, and Clear gradients had already removed the one from the lap before. A step with an empty pack moves nothing, and no error tells you.`;
    }
    case 'pile': {
      const third = run.used.find((use) => use.lap === 3)!.stones;
      const cure = cards.includes('halve') ? ' Halving the rate makes the steps shorter, but the old gradients are still in the pack.'
        : cards.includes('clear-loss') ? ' Clear the loss does nothing about that: the loss is one number and is measured again on every lap. The pack is another thing.' : '';
      return `${curve} Nothing empties the pack, so on lap 3 the step used ${contents(third)} all together. Old slopes, measured at places that the weights have left, keep pushing.${cure}`;
    }
    case 'half': {
      const [used] = run.used.at(-1)!.stones;
      const missing = used!.half === 'west' ? 'east' : 'west';
      return `${curve} Every step used the ${used!.half} half alone. ${at(`backward-${missing}`) < 0
        ? `The cards of the ${missing} half lie beside the trail.`
        : `Backward did add the ${missing} half to the pack, but Clear gradients threw it away before the next step.`} Look at the ${missing} of the map: the rings there are still large.`;
    }
    case 'halve': return `${curve} The steps get shorter with every lap.`;
    case null: {
      const late = !run.used[0]!.stones.length || run.used.at(-1)!.stones.some((stone) => stone.lap < LAPS);
      if (!late) return `${curve} ${byHalves ? 'Every step found both halves in the pack, once each.' : 'Every step found one gradient in the pack: the one from its own lap.'}`;
      return `${curve} From lap 2 on, each step used a gradient that was still waiting from the lap before. That is fine, because the weights had not moved since it was measured. A loop has no real beginning.`;
    }
  }
}

/** Whether the call was right, and if not, what the pack held. */
export function explainCall(at: Stage): string {
  if (at.called === at.answer) return 'You called it.';
  const truth: Record<Call, string> = {
    nothing: 'nothing', this: 'only the gradient of lap 3', last: 'the gradient of lap 2', all: 'the gradients of laps 1, 2 and 3',
  };
  return `Not this time: on lap 3 the step found ${truth[at.answer!]}.`;
}

/** Which place a card has now, after the player moved it. */
export function explainMove(at: Stage, card: CardId): string {
  const cards = program(at.order);
  const place = cards.indexOf(card);
  const { name } = CARDS[card];
  if (place < 0) return `${name} lies beside the trail and will not run.`;
  const before = cards[place - 1];
  const after = cards[place + 1];
  return `${name} is card ${place + 1} of ${cards.length}. ${before ? `It comes after ${CARDS[before].name}` : 'It starts each lap'}${after ? ` and before ${CARDS[after].name}.` : before ? ' and ends the lap.' : '.'}`;
}

export const TITLES: Record<StageId, string> = { build: 'Build the loop', call: 'Call it, then repair it', halves: 'Half at a time' };
export const TASKS: Record<StageId, string> = {
  build: 'The network draws a height map from 24 survey posts. Order the five cards so that every lap makes the map a little better.',
  call: 'Read this loop before it runs. On lap 3, what will the step find in the pack?',
  halves: 'The memory now has room for only 12 of the 24 posts. Order the cards so that each step still uses all 24. The loss of each half is divided by 2, so the two gradients add up to the gradient of the whole.',
};

/** What a finished stage shows about training loops. */
export function explainStage(at: Stage): string {
  switch (at.id) {
    case 'build':
      return 'Predict, measure, backward, step: each card needs what the one before it made, so these four have one order around the loop. Clear gradients is freer. Anywhere is fine except between Backward and Step, where it destroys the gradient that Step needs.';
    case 'call':
      return {
        all: 'The gradients stay in the pack until something clears them. In PyTorch that something has to be a line in your loop.',
        nothing: 'A cleared pack gives no error. A loss that does not move at all is the sign to look at where the clearing stands.',
        last: 'It looks wrong and works. What counts is what the step finds in the pack, not which card stands first.',
        this: '',
      }[at.answer!];
    case 'halves':
      return 'Here the pile is useful. Because gradients stay until you clear them, two halves add up to one full gradient. This is called gradient accumulation: one clear, several backwards, one step.';
  }
}
