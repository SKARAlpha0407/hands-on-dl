/**
 * The review schedule: Leitner boxes.
 *
 * A missed question goes into box 1 and comes back the next day. Each time it is answered right, on or
 * after the day it is due, it moves up a box and the wait gets longer. One miss sends it back to box 1.
 * Right from the last box means it is learned, and it leaves the review.
 */
import { addDays, daysBetween } from './dates';

/** Days to wait in box 1, 2, 3 and 4. */
export const WAITS = [1, 3, 7, 21] as const;
/** The box number of a question that has been through every box. */
export const LEARNED = WAITS.length + 1;

/** `due` is the first day the question may move up. It is null once the question is learned. */
export interface Card { box: number; due: string | null }

const inBox = (box: number, today: string): Card =>
  box >= LEARNED ? { box: LEARNED, due: null } : { box, due: addDays(today, WAITS[box - 1]!) };

/** The card of a question that was missed today, whatever box it was in before. */
export const missedCard = (today: string): Card => inBox(1, today);

/**
 * The card after an answer in the review. A right answer before the day it is due is good practice, but it
 * does not show that the memory lasted, so the card stays where it is.
 */
export function answered(card: Card, right: boolean, today: string): Card {
  if (!right) return missedCard(today);
  return isDue(card, today) ? inBox(card.box + 1, today) : card;
}

export function isDue(card: Card, today: string): boolean {
  return card.due !== null && daysBetween(today, card.due) <= 0;
}

export interface Queue {
  /** Keys to review now: longest overdue first, and the weakest box first within a day. */
  due: string[];
  /** Keys that are waiting, soonest first. */
  waiting: string[];
  learned: number;
  /** How many questions sit in each box, box 1 first. */
  boxes: number[];
  /** The next day that brings a question back, if none is due now. */
  next: string | null;
}

export function queueOf(cards: Readonly<Record<string, Card>>, today: string): Queue {
  const active = Object.entries(cards)
    .filter((entry): entry is [string, { box: number; due: string }] => entry[1].due !== null)
    .sort(([keyA, a], [keyB, b]) => a.due.localeCompare(b.due) || a.box - b.box || keyA.localeCompare(keyB));
  const waiting = active.filter(([, card]) => !isDue(card, today));
  return {
    due: active.filter(([, card]) => isDue(card, today)).map(([key]) => key),
    waiting: waiting.map(([key]) => key),
    learned: Object.keys(cards).length - active.length,
    boxes: WAITS.map((_, index) => active.filter(([, card]) => card.box === index + 1).length),
    next: waiting[0]?.[1].due ?? null,
  };
}
