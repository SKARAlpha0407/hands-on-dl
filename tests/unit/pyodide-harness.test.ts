/**
 * Runs the worker's Python harness in ordinary Python. In the browser it runs inside Pyodide, but it
 * is written to need nothing from it, so most mistakes show up here in under two seconds.
 * Skipped, and reported as skipped, where Python with NumPy and Matplotlib is not installed.
 */
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import type { RunResult } from '../../src/lib/pyodide/protocol';

const python = [resolve('.venv/bin/python'), 'python3', 'python'].find(
  (command) =>
    (!command.includes('/') || existsSync(command)) &&
    spawnSync(command, ['-c', 'import numpy, matplotlib'], { timeout: 30_000 }).status === 0,
);

const DRIVER = `
import json, sys
sys.path.insert(0, "src/lib/pyodide")
sys.modules["torch"] = None  # Not importable here either, as in the browser.
import harness
harness.prepare()  # as the worker does once the libraries are there
outcomes = []
for code, tests in json.load(sys.stdin):
    events = []
    def emit(kind, value, *rest):
        events.append([kind, value if isinstance(value, str) else "png" if value[1:4] == b"PNG" else "?", *rest])
    outcomes.append({"events": events, "result": json.loads(harness.run(code, tests, emit))})
print(json.dumps(outcomes))
`;

interface Outcome {
  events: [kind: string, value: string, ...rest: unknown[]][];
  result: RunResult;
}

const MSE = 'def mse(p, t):\n    print("debug")\n    return ((p - t) ** 2).mean()';
const PLOT = 'import matplotlib.pyplot as plt\nplt.plot([1, 2], label="run")\nplt.title("Loss")\nplt.xlabel("step")\nplt.legend()';

const programs = {
  prints: ['print("a")\nprint("b", end="")', null],
  setsName: ['secret = 1\nprint(__name__)', null],
  readsName: ['print(secret)', null],
  warns: ['import numpy as np\nnp.log(np.zeros(1))', null],
  raises: ['import numpy as np\ndef f(a):\n    return a.reshape(5)\nf(np.ones(3))', null],
  chained: ['try:\n    {}["a"]\nexcept KeyError as e:\n    raise ValueError("bad") from e', null],
  syntax: ['x = 1\ndef f(:\n    pass', null],
  torch: ['import torch.nn as nn', null],
  input: ['input()', null],
  exits: ['print(1)\nraise SystemExit\nprint(2)', null],
  floods: ['try:\n    while True:\n        print("x")\nexcept Exception:\n    pass', null],
  plots: [`print("before")\n${PLOT}\nplt.show()\nprint("after")\nplt.figure()`, null],
  plotsTooMuch: [`${PLOT}\nfor _ in range(50):\n    plt.figure()\n    plt.show()`, null],
  passes: [MSE, 'import numpy as np\ndef test_zero():\n    "Same in, zero out"\n    assert mse(np.ones(2), np.ones(2)) == 0'],
  fails: [
    MSE,
    'import numpy as np\ndef test_message():\n    assert False, "Expected 5"\ndef test_plain():\n    p = np.ones(2)\n    assert mse(p, p + 1) == 7\ndef test_raises():\n    mse(1, 2)',
  ],
  missing: ['x = 1', 'import numpy as np\nmse\ndef test_a(): pass'],
  noChecks: ['oops', 'def test_a(): pass'],
  shadowed: ['def test_mine(): pass', 'def test_theirs(): pass'],
  // Slips that replace a function of a library by a value. The run after each must not notice.
  slipSeed: ['import numpy as np\nnp.random.seed = 42\nnp.random = 1', null],
  afterSlipSeed: ['import numpy as np\nnp.random.seed(42)\nprint(np.random.rand() < 1)', null],
  slipMean: ['import math, random\nimport numpy as np\nnp.mean = 0.5\nmath.sqrt = random.seed = 3\ndel np.std', null],
  afterSlipMean: ['import math\nimport numpy as np\nprint(np.mean(np.ones(3)), np.std(np.ones(3)), math.sqrt(4))', 'def test_mean():\n    assert np.mean([1, 3]) == 2'],
  slipTitle: ['import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.title = "Loss"\nplt.close = plt.show = True', null],
  afterSlipTitle: [`${PLOT}\nplt.show()`, null],
} satisfies Record<string, [string, string | null]>;

describe.skipIf(!python)('harness.py', () => {
  let outcomes: Record<keyof typeof programs, Outcome>;
  beforeAll(() => {
    const names = Object.keys(programs) as (keyof typeof programs)[];
    const child = spawnSync(python!, ['-c', DRIVER], { input: JSON.stringify(Object.values(programs)), encoding: 'utf8', timeout: 60_000 });
    expect(child.stderr).toBe('');
    const list = JSON.parse(child.stdout) as Outcome[];
    outcomes = Object.fromEntries(names.map((name, index) => [name, list[index]])) as typeof outcomes;
  }, 90_000);

  const text = (name: keyof typeof programs, kind = 'stdout') =>
    outcomes[name].events.filter(([k]) => k === kind).map(([, value]) => value).join('');

  it('streams what the code prints, including a last line without an end', () => {
    expect(text('prints')).toBe('a\nb');
    expect(outcomes.prints.result).toMatchObject({ ok: true, error: null, tests: null });
  });

  it('gives every run a clean namespace that looks like a script', () => {
    expect(text('setsName')).toBe('__main__\n');
    expect(outcomes.readsName.result.error).toMatchObject({ type: 'NameError', line: 1 });
  });

  it('shows warnings with the line that caused them', () => {
    expect(text('warns', 'stderr')).toContain('your_code.py:2: RuntimeWarning: divide by zero');
  });

  it('points at the learner\'s line and leaves out library and harness frames', () => {
    const { error } = outcomes.raises.result;
    expect(error).toMatchObject({ type: 'ValueError', line: 3 });
    expect(error!.trace).toContain('File "your_code.py", line 3, in f\n    return a.reshape(5)');
    expect(error!.trace).not.toMatch(/harness|site-packages/);
  });

  it('trims chained exceptions too', () => {
    const { trace } = outcomes.chained.result.error!;
    expect(trace).toContain("KeyError: 'a'");
    expect(trace).toContain('direct cause');
    expect(trace).not.toContain('harness');
  });

  it('points at a syntax error', () => {
    expect(outcomes.syntax.result.error).toMatchObject({ type: 'SyntaxError', line: 2 });
  });

  it('explains what cannot work in a browser', () => {
    expect(outcomes.torch.result.error!.note).toContain('PyTorch does not run in the browser');
    expect(outcomes.input.result.error!.message).toContain('Put the value in your code');
  });

  it('treats exit() as a normal end', () => {
    expect(text('exits')).toBe('1\n');
    expect(outcomes.exits.result.ok).toBe(true);
  });

  it('ends a program that prints without end, even inside "except Exception"', () => {
    expect(outcomes.floods.result.limit).toBe('output');
    expect(text('floods').split('\n').length).toBeLessThan(2100);
  });

  it('sends figures in order, described by their own labels', () => {
    expect(outcomes.plots.events.map(([kind]) => kind).join(' ')).toMatch(/^(stdout )+figure (stdout )+figure$/);
    const [, value, width, height, alt] = outcomes.plots.events.find(([kind]) => kind === 'figure')!;
    expect(value).toBe('png');
    expect(width).toBeGreaterThan(400);
    expect(height).toBeGreaterThan(300);
    expect(alt).toBe('Plot drawn by your code. Loss. Horizontal axis: step. Legend: run.');
  });

  it('repairs a library that an earlier run broke', () => {
    for (const name of ['slipSeed', 'slipMean'] as const) expect(outcomes[name].result.error, name).toBeNull();
    expect(text('afterSlipSeed')).toBe('True\n');
    expect(text('afterSlipMean')).toBe('1.0 0.0 2.0\n');
    expect(outcomes.afterSlipMean.result.tests).toMatchObject([{ passed: true }]);
    expect(outcomes.afterSlipTitle.result.error).toBeNull();
    expect(outcomes.afterSlipTitle.events.find(([kind]) => kind === 'figure')!.at(-1)).toContain('Loss.');
  });

  it('stops after a dozen figures', () => {
    expect(outcomes.plotsTooMuch.result.limit).toBe('figures');
    expect(outcomes.plotsTooMuch.events.filter(([kind]) => kind === 'figure')).toHaveLength(12);
  });

  it('reports a check that passes, without what it printed', () => {
    expect(outcomes.passes.result.tests).toEqual([
      { name: 'test_zero', label: 'Same in, zero out', passed: true, error: null, printed: '' },
    ]);
    expect(outcomes.passes.events).toEqual([]);
  });

  it('says why a check fails', () => {
    const [message, plain, raises] = outcomes.fails.result.tests!;
    expect(message!.error!.message).toBe('Expected 5');
    expect(plain!.error!.message).toBe('This should be true: `mse(p, p + 1) == 7`');
    expect(plain!.printed).toBe('debug\n');
    expect(raises!.error).toMatchObject({ type: 'AttributeError', line: 3 });
  });

  it('fails every check when they cannot start', () => {
    expect(outcomes.missing.result.tests).toMatchObject([{ passed: false, error: { type: 'NameError' } }]);
  });

  it('does not run the checks when the code itself fails', () => {
    expect(outcomes.noChecks.result).toMatchObject({ ok: false, tests: null, error: { type: 'NameError', line: 1 } });
  });

  it('runs its own checks only, not functions the learner named test_', () => {
    expect(outcomes.shadowed.result.tests!.map(({ name }) => name)).toEqual(['test_theirs']);
  });
});
