import { describe, expect, it } from 'vitest';
import { addDays, daysBetween, isDay, localDate, longDate, whenDue } from '../../src/lib/quiz/dates';
import { answered, isDue, LEARNED, missedCard, queueOf, WAITS, type Card } from '../../src/lib/quiz/leitner';

describe('calendar days', () => {
  it('uses the local day, not the day in London', () => {
    expect(localDate(new Date(2026, 0, 5, 0, 1))).toBe('2026-01-05');
    expect(localDate(new Date(2026, 11, 31, 23, 59))).toBe('2026-12-31');
  });
  it('adds days across months, years, leap days and clock changes', () => {
    expect(addDays('2026-12-31', 1)).toBe('2027-01-01');
    expect(addDays('2028-02-28', 1)).toBe('2028-02-29');
    expect(addDays('2026-03-01', -1)).toBe('2026-02-28');
    expect(addDays('2026-03-28', 2)).toBe('2026-03-30');
    expect(daysBetween('2026-10-24', '2026-10-26')).toBe(2);
    expect(daysBetween('2026-10-26', '2026-10-24')).toBe(-2);
  });
  it('knows a real day', () => {
    expect(['2026-02-28', '2028-02-29'].every(isDay)).toBe(true);
    expect(['2026-02-30', '2026-13-01', '2026-1-1', '', 'today', 5, null].some(isDay)).toBe(false);
  });
  it('speaks plainly', () => {
    expect(whenDue('2026-12-20', '2026-12-23')).toBe('today');
    expect(whenDue('2026-12-24', '2026-12-23')).toBe('tomorrow');
    expect(whenDue('2026-12-30', '2026-12-23')).toBe('in 7 days');
    expect(longDate('2026-12-23')).toBe('23 December 2026');
  });
});

describe('Leitner boxes', () => {
  const start = '2026-12-01';
  it('comes back the next day after a miss', () => {
    const card = missedCard(start);
    expect(card).toEqual({ box: 1, due: '2026-12-02' });
    expect(isDue(card, start)).toBe(false);
    expect(isDue(card, '2026-12-02')).toBe(true);
    expect(isDue(card, '2027-05-01')).toBe(true);
  });

  it('waits longer after each right answer, then counts as learned', () => {
    let card: Card = missedCard(start);
    let today = start;
    const waits: number[] = [];
    while (card.due) {
      waits.push(daysBetween(today, card.due));
      today = card.due;
      card = answered(card, true, today);
    }
    expect(waits).toEqual([...WAITS]);
    expect(card).toEqual({ box: LEARNED, due: null });
    expect(isDue(card, '2099-01-01')).toBe(false);
  });

  it('goes back to box 1 after a miss, from any box', () => {
    for (const box of [1, 2, 3, 4]) {
      expect(answered({ box, due: start }, false, start)).toEqual({ box: 1, due: '2026-12-02' });
    }
  });

  it('does not move up when practised early', () => {
    const card = { box: 3, due: '2026-12-08' };
    expect(answered(card, true, '2026-12-05')).toBe(card);
    expect(answered(card, false, '2026-12-05')).toEqual({ box: 1, due: '2026-12-06' });
  });

  it('counts the wait from the day of the answer, so a late review is not punished', () => {
    expect(answered({ box: 1, due: '2026-12-02' }, true, '2026-12-20')).toEqual({ box: 2, due: '2026-12-23' });
  });

  it('queues the longest overdue first and counts the boxes', () => {
    const queue = queueOf({
      'a/late': { box: 2, due: '2026-11-20' }, 'a/now': { box: 1, due: start }, 'a/strong': { box: 3, due: start },
      'b/soon': { box: 1, due: '2026-12-02' }, 'b/later': { box: 4, due: '2026-12-15' }, 'b/done': { box: LEARNED, due: null },
    }, start);
    expect(queue.due).toEqual(['a/late', 'a/now', 'a/strong']);
    expect(queue.waiting).toEqual(['b/soon', 'b/later']);
    expect(queue).toMatchObject({ learned: 1, boxes: [2, 1, 1, 1], next: '2026-12-02' });
    expect(queueOf({}, start)).toEqual({ due: [], waiting: [], learned: 0, boxes: [0, 0, 0, 0], next: null });
  });
});
