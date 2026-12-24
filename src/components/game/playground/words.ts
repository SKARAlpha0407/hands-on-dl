/** What the playground says in words, so that nothing is told by the picture alone. */
import { ACTIVATIONS, FEATURES, type Config } from './config';
import { bestTest, overfits, POINTS, type Session } from './session';

const minus = (text: string) => text.replace('-', '−');
export const decimals = (value: number, digits = 2): string => minus(value.toFixed(digits));

/** The state of the training, in one to three sentences. */
export function describeTraining(session: Session): string {
  const right = `${Math.round(session.testRight * POINTS)} of ${POINTS} test points are on the right side of the shoreline.`;
  if (session.broken) {
    return `Training broke at epoch ${session.epoch}: the weights grew too large for the computer to store. The learning rate is too high for this setup. Choose a smaller one, then press Reset.`;
  }
  if (session.epoch === 0) return `Not trained yet. The weights are random, so the map is a guess: ${right}`;
  const { now, history } = session;
  const start = `After ${session.epoch === 1 ? '1 epoch' : `${session.epoch} epochs`}, ${right}`;
  if (overfits(history)) {
    const best = bestTest(history);
    return `${start} The test loss was lowest around epoch ${best.epoch}, at ${decimals(best.test)}, and has climbed to ${decimals(now.test)} while the training loss kept falling. The network is learning its training points by heart.`;
  }
  if (session.epoch >= 100 && now.train > 0.66) return `${start} The training loss is ${decimals(now.train)}, about what guessing scores (0.69), so the network has found nothing to hold on to.`;
  return start;
}

/** The sum a hidden neuron works out: what comes in, times its weights, plus its bias. */
export function describeNeuron(session: Session, config: Config, layer: number, neuron: number): string {
  const own = session.network.layers[layer]!;
  const names = layer === 0
    ? FEATURES.filter((feature) => config.features.includes(feature.value)).map((feature) => feature.label)
    : Array.from({ length: own.inputs }, (_, i) => `n${i + 1}`);
  const sum = names.map((name, i) => {
    const weight = own.weights.value[neuron * own.inputs + i]!;
    const size = decimals(Math.abs(weight));
    return i === 0 ? `${weight < 0 ? '−' : ''}${size} ${name}` : `${weight < 0 ? '−' : '+'} ${size} ${name}`;
  }).join(' ');
  const bias = own.bias.value[neuron]!;
  const activation = ACTIVATIONS.find((choice) => choice.value === config.activation)!.label;
  const where = layer === 0 ? '' : ` Here n1 is the first neuron of layer ${layer}, and so on.`;
  const last = config.activation === 'linear' ? 'and passes it on unchanged.' : `and puts the result through ${activation}.`;
  return `It works out ${sum} ${bias < 0 ? '−' : '+'} ${decimals(Math.abs(bias))} ${last}${where}`;
}

/** The answer at one place on the map. */
export function describeChance(x1: number, x2: number, chance: number): string {
  const land = Math.round(chance * 100);
  const verdict = land === 50 ? 'on the shoreline, 50% land' : land > 50 ? `land, ${land}% sure` : `water, ${100 - land}% sure`;
  return `At x₁ = ${decimals(x1, 1)}, x₂ = ${decimals(x2, 1)}: ${verdict}`;
}
