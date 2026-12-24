/**
 * Calendar days as "YYYY-MM-DD" text, in the learner's own time zone.
 *
 * `toISOString()` would give the day in London, which is the wrong day for most of the world for part
 * of every day. Sums are done on whole days in UTC, where every day is 24 hours long, so the two days
 * a year when the clocks change cannot make a streak skip or a review arrive late.
 */
const DAY = 86_400_000;
const SHAPE = /^(\d{4})-(\d{2})-(\d{2})$/;

const pad = (value: number, width = 2) => String(value).padStart(width, '0');

/** The local calendar day of a moment in time. */
export function localDate(moment = new Date()): string {
  return `${pad(moment.getFullYear(), 4)}-${pad(moment.getMonth() + 1)}-${pad(moment.getDate())}`;
}

const toUtc = (day: string): number => {
  const [, year, month, date] = SHAPE.exec(day) ?? [];
  return Date.UTC(Number(year), Number(month) - 1, Number(date));
};

export function addDays(day: string, count: number): string {
  const moved = new Date(toUtc(day) + count * DAY);
  return `${pad(moved.getUTCFullYear(), 4)}-${pad(moved.getUTCMonth() + 1)}-${pad(moved.getUTCDate())}`;
}

/** Whole days from `from` to `to`; negative when `to` is earlier. */
export function daysBetween(from: string, to: string): number {
  return Math.round((toUtc(to) - toUtc(from)) / DAY);
}

/** True for a real calendar day: "2026-02-30" is not one. */
export function isDay(value: unknown): value is string {
  return typeof value === 'string' && SHAPE.test(value) && addDays(value, 0) === value;
}

/** "today", "tomorrow", "in 3 days", and for days gone by "today" too: a late review is due now. */
export function whenDue(due: string, today: string): string {
  const days = daysBetween(today, due);
  if (days <= 0) return 'today';
  return days === 1 ? 'tomorrow' : `in ${days} days`;
}

/** "23 December 2026" */
export function longDate(day: string): string {
  return new Intl.DateTimeFormat('en-GB', { dateStyle: 'long', timeZone: 'UTC' }).format(toUtc(day));
}
