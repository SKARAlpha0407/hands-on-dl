/** Grading. Pure functions: a question's answer key and a response go in, a verdict comes out. */
import type { Question } from '../schemas';

/** What the page needs to grade a question. Options and items are named by their place in the quiz file. */
export type AnswerKey =
  | { type: 'single'; count: number; correct: number }
  | { type: 'multi'; count: number; correct: number[] }
  | { type: 'numeric'; answer: number; tolerance: number; unit?: string }
  | { type: 'order'; count: number };

/** Chosen options, items in the learner's order, or the text typed into a numeric question. */
export type Response = number[] | string;

export interface Verdict {
  /** The only thing that scores. A partly right answer scores 0. */
  right: boolean;
  /** Some of it was right. Worth telling the learner, worth no points. */
  partly: boolean;
  /** One plain sentence about the result, without the explanation. Plain text, not HTML. */
  detail: string;
}

/** Thrown for a quiz file that cannot be asked fairly. The message says what to fix. */
export function answerKey(question: Question): AnswerKey {
  switch (question.type) {
    case 'numeric':
      return { type: 'numeric', answer: question.answer, tolerance: question.tolerance, unit: question.unit };
    case 'order':
      if (new Set(question.items).size !== question.items.length) {
        throw new Error('two items are the same, so more than one order would be right');
      }
      return { type: 'order', count: question.items.length };
    default: {
      const count = question.options.length;
      if (new Set(question.options.map((option) => option.text)).size !== count) throw new Error('two options have the same text');
      const correct = question.options.flatMap((option, index) => (option.correct ? [index] : []));
      if (question.type === 'multi') {
        if (!correct.length) throw new Error('a "multi" question needs at least one correct option');
        return { type: 'multi', count, correct };
      }
      if (correct.length !== 1) throw new Error(`a "single" question needs exactly one correct option, not ${correct.length}`);
      return { type: 'single', count, correct: correct[0]! };
    }
  }
}

/* ---------- Numbers as people type them ---------- */

const UNSIGNED = String.raw`(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?`;
const NUMBER = new RegExp(`^[+-]?${UNSIGNED}$`, 'i');
/** 10^-3, 2.5x10^-3, 2.5*10**-3 */
const POWER = new RegExp(String.raw`^([+-]?)(?:(${UNSIGNED})[x×*·])?10(?:\^|\*\*)\(?([+-]?\d+)\)?$`, 'i');
const SUPERSCRIPT = '⁰¹²³⁴⁵⁶⁷⁸⁹';

/** Every reading of a plain number. Only "1,000" has two: one thousand, and 1 with three decimals. */
function readings(text: string): number[] {
  const commas = text.split(',').length - 1;
  const dots = text.split('.').length - 1;
  let forms = [text];
  if (commas && dots) {
    // Both marks: the last one is the decimal mark and the other groups thousands.
    const decimal = text.lastIndexOf(',') > text.lastIndexOf('.') ? ',' : '.';
    const group = decimal === ',' ? '.' : ',';
    const [whole = '', ...rest] = text.split(decimal);
    if (rest.length !== 1 || !grouped(whole, group) || rest[0]!.includes(group)) return [];
    forms = [`${whole.replaceAll(group, '')}.${rest[0]}`];
  } else if (commas > 1) {
    if (!grouped(text, ',')) return [];
    forms = [text.replaceAll(',', '')];
  } else if (commas === 1) {
    forms = [text.replace(',', '.')];
    if (grouped(text, ',') && !/^[+-]?0/.test(text)) forms.push(text.replace(',', ''));
  }
  return forms.filter((form) => NUMBER.test(form)).map(Number).filter(Number.isFinite);
}

/** 1,234,567: one to three digits, then groups of exactly three. */
function grouped(text: string, mark: string): boolean {
  const [first = '', ...rest] = text.split(mark);
  return /^[+-]?\d{1,3}$/.test(first) && rest.length > 0 && rest.every((part) => /^\d{3}$/.test(part));
}

/**
 * Reads a typed number: 0.5, 0,5, .5, 1/3, 1e-3, 10^-3, 2.5 x 10^-3, 1 000, 1,234.5, 25%.
 * Returns every sensible reading, and an empty list when the text is not a number.
 * `unit` is the question's own unit, which the learner may type too.
 */
export function parseNumber(input: string, unit?: string): number[] {
  let text = input.normalize('NFC').trim().replace(/[−–—]/g, '-').replace(/⁻/g, '^-')
    .replace(/[⁰¹²³⁴⁵⁶⁷⁸⁹]+/g, (run, offset: number, all: string) =>
      (all[offset - 1] === '-' && all[offset - 2] === '^' ? '' : '^') + [...run].map((c) => SUPERSCRIPT.indexOf(c)).join(''));
  if (unit && text.toLowerCase().endsWith(unit.trim().toLowerCase())) text = text.slice(0, -unit.trim().length).trim();
  let scale = 1;
  if (text.endsWith('%')) {
    text = text.slice(0, -1).trim();
    scale = 0.01;
  }
  // Spaces are fine around a sign or an operator and between groups of three digits, nowhere else.
  text = text
    .replace(/\s*(\*\*|[/x×*·^])\s*/gi, '$1')
    .replace(/^([+-])\s+/, '$1')
    .replace(/(?<=^[+-]?\d{1,3}(?:[\s_]\d{3})*)[\s_](?=\d{3}(?:\D|$))/g, '');
  if (/\s/.test(text)) return [];

  const power = POWER.exec(text);
  if (power) {
    const value = Number(`${power[1]}1`) * Number(power[2] ?? 1) * 10 ** Number(power[3]);
    return Number.isFinite(value) ? [value * scale] : [];
  }
  const parts = text.split('/');
  if (parts.length > 2) return [];
  const [top, bottom] = parts.map(readings);
  if (!bottom) return top!.map((value) => value * scale);
  return top!.flatMap((a) => bottom.filter((b) => b !== 0).map((b) => (a / b) * scale));
}

/** Inside the tolerance, with room for binary rounding: 0.4 is within 0.1 of 0.3. */
export function within(value: number, answer: number, tolerance: number): boolean {
  const slack = 4 * Number.EPSILON * Math.max(Math.abs(value), Math.abs(answer), tolerance);
  return Math.abs(value - answer) <= tolerance + slack;
}

/* ---------- Verdicts ---------- */

const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;

/** Why a response cannot be graded yet, as an instruction; null when it can. */
export function incomplete(key: AnswerKey, response: Response): string | null {
  if (key.type === 'numeric') {
    const text = String(response).trim();
    if (!text) return 'Type a number first.';
    return parseNumber(text, key.unit).length ? null : 'That is not a number we can read. Try a form like 0.25, 1/4 or 2.5e-1.';
  }
  if (key.type === 'order' || response.length) return null;
  return key.type === 'multi' ? 'Tick at least one option first.' : 'Choose an option first.';
}

export function grade(key: AnswerKey, response: Response): Verdict {
  switch (key.type) {
    case 'numeric': {
      const values = parseNumber(String(response), key.unit);
      const right = values.some((value) => within(value, key.answer, key.tolerance));
      const flipped = !right && values.some((value) => within(-value, key.answer, key.tolerance));
      return { right, partly: false, detail: flipped ? 'The size is right, but the sign is the wrong way round.' : '' };
    }
    case 'single':
      return { right: response.length === 1 && response[0] === key.correct, partly: false, detail: '' };
    case 'multi': {
      const chosen = new Set(response as number[]);
      const found = key.correct.filter((index) => chosen.has(index)).length;
      const extra = chosen.size - found;
      const right = found === key.correct.length && extra === 0;
      const partly = !right && found > 0;
      if (!partly) return { right, partly, detail: '' };
      const all = found === key.correct.length;
      const got = all ? `You found ${found === 1 ? 'the right one' : `all ${found} right ones`}` : `You found ${found} of the ${key.correct.length} right ones`;
      const but = extra ? `${all ? ', but' : ' and'} ticked ${extra} that ${extra === 1 ? 'does' : 'do'} not belong` : '';
      return { right, partly, detail: `${got}${but}. A question scores only when every tick is right.` };
    }
    case 'order': {
      const inPlace = (response as number[]).filter((item, place) => item === place).length;
      const right = inPlace === key.count && response.length === key.count;
      return { right, partly: false, detail: right ? '' : `${inPlace ? plural(inPlace, 'item') : 'No item'} of ${key.count} ${inPlace === 1 || !inPlace ? 'is' : 'are'} in the right place.` };
    }
  }
}
