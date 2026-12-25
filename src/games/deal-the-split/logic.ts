/** The rules of Deal the Split: the decks, a real nearest-neighbour model and the points. No DOM. */

export type Rng = () => number;
export type Tray = 'train' | 'valid' | 'test';
export const TRAYS: readonly Tray[] = ['train', 'valid', 'test'];
export const NAMES: Record<Tray, string> = { train: 'Training', valid: 'Validation', test: 'Test' };
export type RoundId = 'visits' | 'copies' | 'time';
export const ROUNDS: readonly RoundId[] = ['visits', 'copies', 'time'];
export const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June'] as const;
export const NEEDS: Record<Tray, number> = { train: 8, valid: 3, test: 3 };

export interface Card {
  /** Who it really is. Visits and copies of one person share it. */
  person: number;
  /** The patient number printed on the card. */
  patient: number;
  month: number;
  cough: boolean;
  ill: boolean;
  /** Set on a card that is a near copy of a card with this patient number. */
  copyOf?: number;
}

export const TITLES: Record<RoundId, string> = { visits: 'Patients come back', copies: 'One person, two numbers', time: 'Used next month' };
export const TASKS: Record<RoundId, string> = {
  visits: 'The model will be used on patients it has never seen. Make its scores tell you how it will do on them.',
  copies: 'Again for new patients. But some people were registered twice. A link on a card shows a near copy.',
  time: 'The model will be used in the months after June. The clinic changed over the spring.',
};

export function shuffle<T>(items: readonly T[], rng: Rng): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
}

/** Three visits of one person. For two of them the cough tells the truth, for one it does not. */
function visits(person: number, patient: number, ill: boolean, rng: Rng): Card[] {
  const wrong = Math.floor(rng() * 3);
  const months = shuffle([0, 1, 2, 3, 4, 5], rng).slice(0, 3);
  return months.map((month, i) => ({ person, patient, month, ill, cough: i === wrong ? !ill : ill }));
}

export function makeDeck(round: RoundId, rng: Rng): Card[] {
  const numbers = shuffle(Array.from({ length: 80 }, (_, i) => i + 11), rng);
  if (round === 'time') {
    // Until April the cough never misled. In May and June it does so once in three.
    const cards = MONTHS.flatMap((_, month) => {
      const first = rng() < 0.5;
      const wrong = Math.floor(rng() * 3);
      return [first, !first, rng() < 0.5].map((ill, i) => {
        const patient = numbers[month * 3 + i]!;
        return { person: patient, patient, month, ill, cough: month >= 4 && i === wrong ? !ill : ill };
      });
    });
    return shuffle(cards, rng);
  }
  const people = shuffle([true, true, true, false, false, false], rng).map((ill, person) => visits(person, numbers[person]!, ill, rng));
  if (round === 'copies') {
    for (const [person, cards] of people.entries()) {
      const card = cards[Math.floor(rng() * 3)]!;
      card.copyOf = card.patient;
      card.patient = numbers[6 + person]!;
    }
  }
  return shuffle(people.flat(), rng);
}

/** New patients after June, 20 ill or healthy people with three visits each. */
export function futureCards(rng: Rng): Card[] {
  return Array.from({ length: 20 }, (_, i) => visits(1000 + i, 1000 + i, i % 2 === 0, rng)).flat();
}

/** 0 for the same person. Anyone else is far away, and farther with another symptom. */
export const distance = (a: Card, b: Card): number => (a.person === b.person ? 0 : 10 + Number(a.cough !== b.cough));

/**
 * Nearest neighbour: the closest training cards vote. A vote for a class counts for less
 * when training holds many of that class, so that numbers alone do not win.
 */
export function predict(train: readonly Card[], card: Card): boolean {
  const near = Math.min(...train.map((other) => distance(card, other)));
  const tied = train.filter((other) => distance(card, other) === near);
  const share = (ill: boolean) => tied.filter((c) => c.ill === ill).length / Math.max(1, train.filter((c) => c.ill === ill).length);
  return share(true) > share(false);
}

export const accuracy = (train: readonly Card[], held: readonly Card[]): number =>
  held.filter((card) => predict(train, card) === card.ill).length / held.length;

export const inTray = (deck: readonly Card[], trays: readonly Tray[], tray: Tray): Card[] => deck.filter((_, i) => trays[i] === tray);

/** What still has to happen before the cards can be scored, or an empty string. */
export function problem(deck: readonly Card[], trays: readonly Tray[]): string {
  for (const tray of ['test', 'valid', 'train'] as const) {
    const short = NEEDS[tray] - inTray(deck, trays, tray).length;
    if (short > 0) return `${NAMES[tray]} needs ${short} more ${short === 1 ? 'card' : 'cards'}.`;
  }
  const train = inTray(deck, trays, 'train');
  if (train.every((c) => c.ill === train[0]!.ill)) return 'Training needs both ill and healthy cards.';
  return '';
}

export interface Result {
  valid: number;
  test: number;
  future: number;
  /** People with cards both in training and in validation or test. */
  leaked: number;
  /** Validation and test cards older than May. */
  old: number;
  points: number;
}

const near = (a: number, b: number) => Math.abs(a - b) < 0.095;

export function judge(round: RoundId, deck: readonly Card[], trays: readonly Tray[], future: readonly Card[]): Result {
  const train = inTray(deck, trays, 'train');
  const held = [...inTray(deck, trays, 'valid'), ...inTray(deck, trays, 'test')];
  const valid = accuracy(train, inTray(deck, trays, 'valid'));
  const test = accuracy(train, inTray(deck, trays, 'test'));
  const later = accuracy(train, future);
  const seen = new Set(train.map((c) => c.person));
  const leaked = new Set(held.filter((c) => seen.has(c.person)).map((c) => c.person)).size;
  const old = round === 'time' ? held.filter((c) => c.month < 4).length : 0;
  // A score that agrees only by luck earns nothing: its tray has to be new to the model.
  const honest = (tray: Tray) => inTray(deck, trays, tray).every((c) => !seen.has(c.person) && (round !== 'time' || c.month >= 4));
  const points = (honest('test') && near(test, later) ? 60 : 0) + (honest('valid') && near(valid, later) ? 40 : 0);
  return { valid, test, future: later, leaked, old, points };
}

export const percent = (share: number): string => `${Math.round(100 * share)}%`;

export function explain(round: RoundId, r: Result): string {
  if (r.leaked)
    return `${r.leaked} ${r.leaked === 1 ? 'person stands' : 'people stand'} in training and also in a scoring tray. The nearest card to such a visit is the same person, so the model remembers the answer. A new patient gives it no such help.`;
  if (r.old)
    return `${r.old} of your scoring cards are from before May, when the cough never misled. The months after June will not be like that. Score on the latest cards.`;
  if (r.points === 100)
    return round === 'time'
      ? 'You scored on the latest months, as the model will be used. Both scores promise what the later months gave.'
      : 'Every person is in one tray only, so your scoring cards are as new to the model as future patients. The scores agree.';
  return 'Nobody is in two places, yet the scores differ: a small tray can wobble.';
}

export const MAX_SCORE = 300;
export const stars = (score: number): number => (score >= 260 ? 3 : score >= 180 ? 2 : score >= 60 ? 1 : 0);
