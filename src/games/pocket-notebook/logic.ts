/** The rules of Pocket Notebook: a memory of three slots, and a reader that sees nothing else. */
export type Rng = () => number;
export type Topic = 'bunk' | 'supper' | 'boots' | 'mood' | 'chatter';
export interface Note { topic: Topic; value: number; text: string }
/** `mixed` marks a slot in which two different things were blended: nobody can read it. */
export interface Slot { topic: Topic | 'mixed'; value: number }
export type Notebook = readonly (Slot | null)[];
export type Move = { kind: 'pass' } | { kind: 'write' | 'blend'; slot: number };
export interface Question { topic: Topic; ask: string; truth: string }
export interface Round { title: string; notes: Note[]; questions: Question[] }

export const SLOTS = 3;
export const ROUNDS = 3;
export const POINTS = 100;
export const MAX_SCORE = ROUNDS * SLOTS * POINTS;
export const stars = (score: number): number => (score >= 800 ? 3 : score >= 600 ? 2 : score >= 300 ? 1 : 0);
export const emptyNotebook = (): Notebook => Array<Slot | null>(SLOTS).fill(null);

export const NAMES: Record<Topic | 'mixed', string> = {
  bunk: 'Ana’s bunk', supper: 'supper hour', boots: 'boot size', mood: 'mood', chatter: 'chatter', mixed: 'a muddle',
};

/** The gate of the game: pass keeps the slot (z = 1), write replaces it (z = 0), blend takes z = 0.5. */
export function apply(book: Notebook, note: Note, move: Move): Notebook {
  if (move.kind === 'pass') return book;
  const next = [...book];
  const old = book[move.slot];
  if (move.kind === 'write' || !old) next[move.slot] = { topic: note.topic, value: note.value };
  else next[move.slot] = { topic: old.topic === note.topic ? note.topic : 'mixed', value: (old.value + note.value) / 2 };
  return next;
}

const lean = (value: number): string => (value > 5 ? 'pleased' : 'unhappy');

/** Answers from the notebook alone. With two slots on one topic, the reader takes the first. */
export function answer(book: Notebook, topic: Topic): string | null {
  const slot = book.find((s) => s?.topic === topic);
  if (!slot) return null;
  return topic === 'mood' ? lean(slot.value) : String(slot.value);
}

const int = (rng: Rng, low: number, high: number) => low + Math.floor(rng() * (high - low + 1));

/** `count` different whole numbers. A correction must never repeat the number it corrects. */
function different(rng: Rng, low: number, high: number, count: number): number[] {
  const left = Array.from({ length: high - low + 1 }, (_, i) => low + i);
  return Array.from({ length: count }, () => left.splice(int(rng, 0, left.length - 1), 1)[0]!);
}

const CHATTER: readonly (readonly [string, number, number])[] = [
  ['The goat at the door is number', 1, 9], ['Ben’s bunk is', 1, 9], ['Metres of rope in the shed:', 5, 9],
  ['Degrees outside:', 1, 9], ['Cups on the shelf:', 5, 9], ['Page of the guest book:', 36, 45],
];

export function makeRound(index: number, rng: Rng): Round {
  const chatter = (): Note => {
    const [text, low, high] = CHATTER[int(rng, 0, CHATTER.length - 1)]!;
    const value = int(rng, low, high);
    return { topic: 'chatter', value, text: `${text} ${value}.` };
  };
  const bunks = different(rng, 1, 9, 3);
  const hours = different(rng, 5, 9, 2);
  const boots = int(rng, 36, 45);
  const bunk = (i: number): Note => ({
    topic: 'bunk', value: bunks[i]!,
    text: i === 0 ? `Ana has bunk ${bunks[i]}.` : `Change: Ana moves to bunk ${bunks[i]}.`,
  });
  const supper = (i: number): Note => ({
    topic: 'supper', value: hours[i]!,
    text: i === 0 ? `Supper is at ${hours[i]}.` : `Change: supper is now at ${hours[i]}.`,
  });
  // The first and the last mood note point the wrong way on purpose: only the mixture is right.
  const pleased = rng() < 0.5;
  const mood = (usual: number): Note => {
    const value = pleased ? usual : 10 - usual;
    return { topic: 'mood', value, text: `Mood note: ${value} out of 10.` };
  };
  const first = () => mood(int(rng, 2, 3));
  const middle = () => mood(int(rng, 9, 10));
  const last = () => mood(4);

  let notes: Note[];
  let asked: Topic[];
  let title: string;
  if (index === 0) {
    title = 'A short story';
    asked = ['bunk', 'supper', 'boots'];
    notes = [chatter(), bunk(0), chatter(), supper(0), { topic: 'boots', value: boots, text: `Ana’s boots are size ${boots}.` },
      chatter(), chatter(), chatter()];
  } else if (index === 1) {
    title = 'Plans change';
    asked = ['bunk', 'supper', 'mood'];
    notes = [chatter(), bunk(0), first(), supper(0), chatter(), middle(), bunk(1), chatter(), middle(), last(), chatter(), chatter(), chatter()];
  } else {
    title = 'A long evening';
    asked = ['bunk', 'supper', 'mood'];
    notes = [bunk(0), chatter(), first(), supper(0), chatter(), middle(), bunk(1), chatter(), chatter(), middle(),
      supper(1), chatter(), middle(), chatter(), bunk(2), last(), chatter(), chatter(), chatter()];
  }
  const truth: Record<Topic, string> = {
    bunk: String(bunks[index === 0 ? 0 : index]), supper: String(hours[index === 2 ? 1 : 0]), boots: String(boots),
    mood: pleased ? 'pleased' : 'unhappy', chatter: '',
  };
  const asks: Record<Topic, string> = {
    bunk: 'Which bunk is Ana in now?', supper: 'When is supper?', boots: 'What size are Ana’s boots?',
    mood: 'Overall, is Ana pleased or unhappy?', chatter: '',
  };
  return { title, notes, questions: asked.map((topic) => ({ topic, ask: asks[topic], truth: truth[topic] })) };
}

export const judge = (round: Round, book: Notebook) =>
  round.questions.map((q) => {
    const got = answer(book, q.topic);
    return { ...q, got, right: got === q.truth };
  });

export function explain(results: ReturnType<typeof judge>): string {
  const wrong = results.filter((r) => !r.right);
  if (!wrong.length) return 'Your gates did their work: you kept what mattered, replaced what was out of date and mixed what had to be mixed.';
  return wrong
    .map((r) => {
      if (r.got === null) return `The ${NAMES[r.topic]} is in no slot: it was overwritten, muddled or never written. A fixed memory loses what it replaces.`;
      if (r.topic === 'mood') return 'One or two late notes outweigh the rest. A mood is a mixture: write the first mood note, then blend each later one into it.';
      return `The ${NAMES[r.topic]} is out of date or averaged. A correction needs a gate near 0: write over the old number.`;
    })
    .join(' ');
}
