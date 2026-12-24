/**
 * One sitting of an end-of-lesson quiz: which questions are asked, and how each one went. Pure.
 *
 * Round 0 asks every question and is the only round that counts. Later rounds ask again what was missed.
 * They do not change the score, because the explanations have been read by then.
 */
export interface Session {
  /** How many times this quiz had been finished before. It decides the order of the options. */
  attempt: number;
  round: number;
  /** Ids of the questions in this round, in the order they are asked. */
  queue: string[];
  /** Question id to whether it was answered right. */
  results: Record<string, boolean>;
}

export const startSession = (ids: readonly string[], attempt: number): Session =>
  ({ attempt, round: 0, queue: [...ids], results: {} });

const has = (session: Session, id: string) => Object.hasOwn(session.results, id);

/** The question to ask now, or null when the round is over. */
export const currentQuestion = (session: Session): string | null =>
  session.queue.find((id) => !has(session, id)) ?? null;

/** Stores an answer. Only the first answer to a question counts. */
export const withAnswer = (session: Session, id: string, right: boolean): Session =>
  has(session, id) || !session.queue.includes(id) ? session : { ...session, results: { ...session.results, [id]: right } };

export const missedIn = (session: Session): string[] => session.queue.filter((id) => session.results[id] === false);
export const rightIn = (session: Session): number => session.queue.filter((id) => session.results[id] === true).length;

/** The next round: only what was missed in this one. */
export const retrySession = (session: Session): Session =>
  ({ attempt: session.attempt, round: session.round + 1, queue: missedIn(session), results: {} });

/** Names the shuffle, so a reload gives the same order and a new round a new one. */
export const turnOf = ({ attempt, round }: Session): string => (round ? `${attempt}-${round}` : `${attempt}`);

/**
 * Reads back a sitting that a reload interrupted. Anything that does not fit gives a fresh start: other
 * questions, an attempt that has been finished since, or a retry round.
 */
export function restoreSession(text: string | null, ids: readonly string[], attempt: number): Session {
  const fresh = startSession(ids, attempt);
  try {
    const saved = JSON.parse(text ?? 'null') as Partial<Session> | null;
    if (!saved || saved.attempt !== attempt || saved.round !== 0) return fresh;
    if (JSON.stringify(saved.queue) !== JSON.stringify(ids)) return fresh;
    const results = Object.entries(saved.results ?? {}).filter(([id, right]) => ids.includes(id) && typeof right === 'boolean');
    return { ...fresh, results: Object.fromEntries(results) };
  } catch {
    return fresh;
  }
}
