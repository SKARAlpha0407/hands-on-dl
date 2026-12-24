import { describe, expect, it } from 'vitest';
import { inlineCode, parseExercise } from '../../src/lib/exercise';

const header = `"""
title: Mean squared error
prompt: Finish \`mse\` so it returns
  the average: the squared difference.
hint: Subtract first.
"""
`;
const starter = '# --- starter ---\n\nimport numpy as np\n\n\ndef mse(p, t):\n    return 0.0\n\n';
const solution = '# --- solution ---\ndef mse(p, t):\n    """Mean."""\n    return ((p - t) ** 2).mean()\n';
const tests = '# --- tests ---\ndef test_zero():\n    "Zero"\n    assert True\n';

describe('parseExercise', () => {
  it('reads an exercise', () => {
    expect(parseExercise(header + starter + solution + tests)).toEqual({
      title: 'Mean squared error',
      prompt: 'Finish `mse` so it returns the average: the squared difference.',
      hint: 'Subtract first.',
      starter: 'import numpy as np\n\n\ndef mse(p, t):\n    return 0.0\n',
      solution: 'def mse(p, t):\n    """Mean."""\n    return ((p - t) ** 2).mean()\n',
      tests: 'def test_zero():\n    "Zero"\n    assert True\n',
    });
  });

  it('reads a demo, which has no solution, tests or hint', () => {
    const demo = parseExercise('"""\ntitle: Demo\nprompt: Run it.\n"""\n# --- starter ---\nprint(1)');
    expect(demo).toEqual({ title: 'Demo', prompt: 'Run it.', hint: null, starter: 'print(1)\n', solution: null, tests: null });
  });

  it('reads files with Windows line endings', () => {
    const source = header + starter + solution + tests;
    expect(parseExercise(source.replaceAll('\n', '\r\n'))).toEqual(parseExercise(source));
  });

  it.each([
    ['no docstring', starter, /must start with a docstring/],
    ['no title', `"""\nprompt: x\n"""\n${starter}`, /no "title:" line/],
    ['an empty prompt', `"""\ntitle: x\nprompt:\n"""\n${starter}`, /"prompt:" is empty/],
    ['no starter', header, /no "# --- starter ---" section/],
    ['a misspelt section', `${header}${starter}# --- soluton ---\nx`, /unknown section "soluton"/],
    ['tests without a solution', header + starter + tests, /tests but no solution/],
    ['a solution without tests', header + starter + solution, /solution but no tests/],
    ['tests that test nothing', `${header}${starter}${solution}# --- tests ---\nassert True\n`, /no "def test_/],
    ['sections in the wrong order', header + solution + starter + tests, /"starter" section is out of order/],
    ['a repeated section', header + starter + starter, /two "starter" sections/],
    ['an empty section', `${header}# --- starter ---\n\n`, /"starter" section is empty/],
    ['stray code', `${header}x = 1\n${starter}`, /"x = 1" comes before/],
  ])('rejects %s', (_what, source, message) => {
    expect(() => parseExercise(source, 'loss.py')).toThrow(message);
    expect(() => parseExercise(source, 'loss.py')).toThrow(/^loss\.py: /);
  });
});

describe('inlineCode', () => {
  it('splits text at backticks', () => {
    expect(inlineCode('Use `np.mean` here')).toEqual([
      { text: 'Use ', code: false },
      { text: 'np.mean', code: true },
      { text: ' here', code: false },
    ]);
  });

  it('leaves a lone backtick alone', () => {
    expect(inlineCode('a ` b')).toEqual([{ text: 'a ` b', code: false }]);
  });
});
