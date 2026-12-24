import { describe, expect, it } from 'vitest';
import type { Question } from '../../src/lib/schemas';
import { answerKey, grade, incomplete, parseNumber, within, type AnswerKey } from '../../src/lib/quiz/grade';

const base = {
  id: 'q', prompt: 'A prompt long enough', explanation: 'An explanation that is long enough to pass.',
  objective: 0, difficulty: 'core' as const,
};
const option = (text: string, correct: boolean) => ({ text, correct, why: 'Because of a reason.' });
const numeric = (answer: number, tolerance: number, unit?: string): AnswerKey => ({ type: 'numeric', answer, tolerance, unit });

describe('parseNumber', () => {
  const cases: [string, number[]][] = [
    ['0.5', [0.5]], ['.5', [0.5]], ['5.', [5]], ['+3', [3]], ['  42  ', [42]],
    ['-2', [-2]], ['− 2', [-2]], ['–0.25', [-0.25]],
    // decimal comma
    ['0,5', [0.5]], ['3,14', [3.14]], ['0,125', [0.125]], ['-1,5', [-1.5]], ['12,3456', [12.3456]],
    // one comma and three digits can mean two things, so both readings stand
    ['1,000', [1, 1000]], ['-12,500', [-12.5, -12500]],
    // both marks: the last one is the decimal mark
    ['1,234.5', [1234.5]], ['1.234,5', [1234.5]], ['1,234,567', [1234567]], ['1.234.567,25', [1234567.25]],
    // fractions
    ['1/3', [1 / 3]], ['-1/4', [-0.25]], ['1 / 3', [1 / 3]], ['1/-4', [-0.25]], ['0,5/2', [0.25]], ['1e-3/2', [0.0005]],
    // scientific notation
    ['1e-3', [0.001]], ['1E3', [1000]], ['2,5e-1', [0.25]], ['10^-3', [0.001]], ['10**3', [1000]],
    ['2.5 x 10^-3', [0.0025]], ['2.5*10^3', [2500]], ['3×10⁻²', [0.03]], ['10³', [1000]], ['-10^2', [-100]],
    // grouped digits
    ['1 000', [1000]], ['12 345 678', [12345678]], ['60_000', [60000]],
    // per cent
    ['25%', [0.25]], ['12.5 %', [0.125]],
  ];
  it.each(cases)('reads %j', (text, expected) => {
    const values = parseNumber(text);
    expect(values).toHaveLength(expected.length);
    expected.forEach((value, index) => expect(values[index]).toBeCloseTo(value, 12));
  });

  it.each([
    '', '   ', 'abc', '1/0', '1/', '/3', '1/2/3', '1 1/2', '1 2', '--1', 'NaN', 'Infinity', '1e999', '0x10', '1,2,3',
    '1.2.3', '12,34,567', '1,5.5,5', 'e5', '.', '-', '5²', '3 apples', '1e', '2^3',
  ])('does not guess at %j', (text) => expect(parseNumber(text)).toEqual([]));

  it('accepts the unit of the question, typed along', () => {
    expect(parseNumber('5 MB', 'MB')).toEqual([5]);
    expect(parseNumber('5mb', 'MB')).toEqual([5]);
    expect(parseNumber('25%', '%')).toEqual([25]);
    expect(parseNumber('5 GB', 'MB')).toEqual([]);
  });
});

describe('numeric questions', () => {
  it('accepts the tolerance and nothing beyond it', () => {
    const key = numeric(0.3333, 0.01);
    for (const text of ['1/3', '0.33', '0,34', '3.3e-1', '33%']) expect(grade(key, text).right, text).toBe(true);
    for (const text of ['0.35', '0.3', '3/1', '-1/3']) expect(grade(key, text).right, text).toBe(false);
  });

  it('counts the edge of the tolerance in, whatever binary rounding does', () => {
    expect(0.4 - 0.3).toBeGreaterThan(0.1); // the trap
    expect(within(0.4, 0.3, 0.1)).toBe(true);
    expect(within(0.2, 0.3, 0.1)).toBe(true);
    expect(within(0.4001, 0.3, 0.1)).toBe(false);
    expect(within(1e-10, 0, 1e-12)).toBe(false);
  });

  it('works at very small and very large sizes', () => {
    expect(grade(numeric(1e-8, 1e-10), '1e-8').right).toBe(true);
    expect(grade(numeric(1e-8, 1e-10), '2e-8').right).toBe(false);
    expect(grade(numeric(109386, 0.5), '109,386').right).toBe(true);
    expect(grade(numeric(109386, 0.5), '109 386').right).toBe(true);
    expect(grade(numeric(109386, 0.5), '109387').right).toBe(false);
  });

  it('points out a flipped sign, without scoring it', () => {
    expect(grade(numeric(-0.4, 0.01), '0.4')).toMatchObject({ right: false, partly: false, detail: expect.stringContaining('sign') });
    expect(grade(numeric(-0.4, 0.01), '0.9').detail).toBe('');
  });

  it('asks again instead of marking an unreadable number wrong', () => {
    expect(incomplete(numeric(1, 0.1), '')).toMatch(/Type a number/);
    expect(incomplete(numeric(1, 0.1), 'one')).toMatch(/not a number/);
    expect(incomplete(numeric(1, 0.1), '1,0')).toBeNull();
  });
});

describe('single questions', () => {
  const key = answerKey({ ...base, type: 'single', options: [option('a', false), option('b', true), option('c', false)] });
  it('is right only for the one correct option', () => {
    expect(grade(key, [1]).right).toBe(true);
    expect(grade(key, [0]).right).toBe(false);
    expect(grade(key, [0, 1]).right).toBe(false);
    expect(grade(key, []).right).toBe(false);
  });
  it('needs a choice before it can be checked', () => {
    expect(incomplete(key, [])).toMatch(/Choose an option/);
    expect(incomplete(key, [2])).toBeNull();
  });
});

describe('multi questions', () => {
  const key = answerKey({ ...base, type: 'multi', options: [option('a', true), option('b', false), option('c', true), option('d', false)] });
  it('is right for exactly the correct set, in any order', () => {
    expect(grade(key, [2, 0])).toEqual({ right: true, partly: false, detail: '' });
  });
  it('says what was partly right, and scores it 0', () => {
    expect(grade(key, [0])).toMatchObject({ right: false, partly: true, detail: expect.stringContaining('You found 1 of the 2 right ones.') });
    expect(grade(key, [0, 1])).toMatchObject({ right: false, partly: true, detail: expect.stringContaining('1 of the 2 right ones and ticked 1 that does not belong') });
    expect(grade(key, [0, 1, 2, 3])).toMatchObject({ right: false, partly: true, detail: expect.stringContaining('all 2 right ones, but ticked 2 that do not belong') });
  });
  it('is plainly wrong when nothing ticked is right', () => {
    expect(grade(key, [1, 3])).toEqual({ right: false, partly: false, detail: '' });
  });
  it('needs at least one tick', () => expect(incomplete(key, [])).toMatch(/Tick at least one/));
});

describe('order questions', () => {
  const key = answerKey({ ...base, type: 'order', items: ['forward', 'loss', 'backward', 'step'] });
  it('is right only in full order', () => {
    expect(grade(key, [0, 1, 2, 3])).toEqual({ right: true, partly: false, detail: '' });
    expect(grade(key, [0, 1, 3, 2])).toEqual({ right: false, partly: false, detail: '2 items of 4 are in the right place.' });
    expect(grade(key, [0, 2, 3, 1]).detail).toBe('1 item of 4 is in the right place.');
    expect(grade(key, [3, 2, 1, 0]).detail).toBe('No item of 4 is in the right place.');
  });
  it('can always be checked', () => expect(incomplete(key, [3, 2, 1, 0])).toBeNull());
});

describe('answerKey refuses questions that cannot be asked fairly', () => {
  const single = (...options: ReturnType<typeof option>[]): Question => ({ ...base, type: 'single', options });
  it('names the fault', () => {
    expect(() => answerKey(single(option('a', false), option('b', false), option('c', false)))).toThrow(/exactly one correct option, not 0/);
    expect(() => answerKey(single(option('a', true), option('b', true), option('c', false)))).toThrow(/not 2/);
    expect(() => answerKey(single(option('a', true), option('a', false), option('c', false)))).toThrow(/same text/);
    expect(() => answerKey({ ...base, type: 'multi', options: [option('a', false), option('b', false), option('c', false)] })).toThrow(/at least one/);
    expect(() => answerKey({ ...base, type: 'order', items: ['a', 'b', 'a'] })).toThrow(/same/);
  });
});
