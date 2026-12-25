/**
 * A tiny project with one of everything passes tools/validate-content.mjs. Then each test breaks one
 * thing and expects one clear message, at the right line.
 */
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  checkDownloads, checkGameScript, checkGameStyle, checkSvg, checkVoice, closest, colourProblem, COMPONENTS, pointsAtPlace, strayMarkup, validate,
} from '../../tools/validate-content.mjs';
import { sourceHash } from '../../src/lib/labs';

const ID = '01-slope';
const LESSON = `src/content/lessons/${ID}.mdx`;
const QUIZ = `src/content/quizzes/${ID}.json`;
const FACTS = `src/content/facts/${ID}.json`;
const GLOSSARY = `src/content/glossary/${ID}.json`;
const BRIEF = `src/content/assignments/${ID}.mdx`;
const DIAGRAM = `src/diagrams/${ID}--hill.svg`;
const PHONE = `src/diagrams/${ID}--hill--phone.svg`;
const TORCH = `labs/pytorch/${ID}.py`;
const KERAS = `labs/tensorflow/${ID}.py`;

const option = (text: string, correct = false) => ({ text, correct, why: 'Because of the slope there.' });
const single = (id: string, objective = 0) => ({
  id, type: 'single', prompt: 'Which way is down?', explanation: 'Down is against the gradient, always.', objective, difficulty: 'core',
  options: [option('Against the gradient', true), option('Along the gradient, uphill'), option('Sideways')],
});
const json = (value: unknown) => `${JSON.stringify(value, null, 2)}\n`;
const lab = '# %%\n# region model\nprint("hi")\n# endregion\n\n# %%\n# region checks\nassert True\n# endregion\n';
const run = json({ versions: { torch: '2.16.0' }, python: '3.11', seconds: 1, smoke: false, source_sha256: sourceHash(Buffer.from(lab)), regions: { model: { stdout: 'hi\n', figures: [] } } });

const drawing = (width: number) => `<svg viewBox="0 0 ${width} 360" xmlns="http://www.w3.org/2000/svg">
  <style>.label { font-size: 16px; fill: var(--ink); }</style>
  <path d="M0 0L10 10" fill="none" stroke="var(--contour)" />
  <text class="label" x="10" y="20">down</text>
</svg>
`;

const GOOD: Record<string, string> = {
  [LESSON]: `---
id: ${ID}
order: 1
part: Foundations
title: Slopes
summary: What a slope is, and how to walk down one without falling over your own feet.
minutes: 20
objectives:
  - Read a slope from a graph
  - Say which way is down
  - Compute a slope by hand
game: hill
sources:
  - title: An Easy Paper
    url: https://example.com/a
  - title: Another
    url: https://example.com/b
---

## What a slope is

A <Term id="slope">slope</Term> says how steep a hill is. For $y = 2x$ it is $2$. See the
[same page](/lessons/${ID}/#walking-down), [Just a title](https://example.com/) and the [glossary](/glossary/#slope).

<KeyIdea>
Walk against the gradient, and [look again](/lessons/${ID}/).
</KeyIdea>

<Figure name="hill" alt="A hill with an arrow pointing down its left side" caption="Down is left here." />

$$
w \\leftarrow w - \\eta g
$$

## Walking down

<LabCode region="model" />

<LabOutput region="model" only="pytorch" />

<PyRunner exercise="step" />

<QuickCheck id="down" />

<QuickCheck id="up" />

<Callout type="tip" title="A tip">
Press <kbd>Enter</kbd>.
</Callout>

<Steps>
1. Look.
2. Step.
</Steps>

\`\`\`text
(32, 10) -> (32, 1)
\`\`\`

<Fact id="one" />

<Fact id="two" />

<Fact id="three" />

<Game slug="hill" />
`,
  [QUIZ]: json({
    lesson: ID,
    checks: [single('down'), single('up', 1)],
    questions: [
      { ...single('q-one', 2), type: 'multi', options: [option('Yes', true), option('Also `easy`', true), option('No')] },
      { id: 'q-two', type: 'numeric', prompt: 'What is the slope of $y = 3x$?', explanation: 'It rises by three for each step to the right.', objective: 2, difficulty: 'core', answer: 3, tolerance: 0.01, verify: '(6 - 3) / (2 - 1)' },
      { id: 'q-three', type: 'order', prompt: 'Put the steps in order.', explanation: 'Look before you step, every single time.', objective: 0, difficulty: 'warmup', items: ['Look', 'Step', 'Repeat'] },
      ...['q-four', 'q-five', 'q-six', 'q-seven', 'q-eight'].map((id) => single(id)),
    ],
  }),
  [FACTS]: json({
    lesson: ID,
    facts: ['one', 'two', 'three'].map((id) => ({ id, title: `Fact ${id}`, body: 'Hills have been walked down for as long as there have been hills.', source: { title: 'A simply amazing paper', url: 'https://example.com/fact' } })),
  }),
  [GLOSSARY]: json({
    lesson: ID,
    terms: ['slope', 'gradient', 'step', 'hill'].map((id) => ({ id, term: id, short: `What a ${id} is, in one short sentence.` })),
  }),
  [BRIEF]: `---
id: ${ID}
title: Walk down a hill
summary: Three questions about slopes, and then a program that walks down a hill.
minutes: 60
hasCode: true
---

## Questions
${['One', 'Two', 'Three'].map((n) => `\n${n}?\n\n<Details summary="Show answer">\nBecause it is.\n</Details>\n`).join('')}
The [starter files](#starter-files) wait.

## Go further

Walk up again.
`,
  [DIAGRAM]: drawing(720),
  [PHONE]: drawing(340),
  [TORCH]: lab,
  [KERAS]: lab,
  [`labs/outputs/pytorch/${ID}.json`]: run,
  [`labs/browser/${ID}/step.py`]: '"""\ntitle: One step\nprompt: Take one step down.\n"""\n# --- starter ---\nprint(1)\n',
  'src/data/curriculum.json': json({ parts: [{ title: 'Foundations', lessons: [{ id: ID, title: 'Slopes' }] }] }),
  'src/pages/glossary.astro': '',
  'src/pages/lessons/[...id].astro': '',
  'src/games/hill/meta.json': json({
    slug: 'hill', title: 'Hill', lesson: ID, blurb: 'Walk down a hill, one step at a time, and stop at the bottom.', skill: 'Picking a step size',
    howto: ['Look at the slope.', 'Take a step.'], controls: [{ input: 'Enter', action: 'Take the step' }], minutes: 3,
  }),
  'src/games/hill/logic.ts': '/** Pure: no document here. */\nexport const down = (window: number[]) => window[0]! - 1;\n',
  'src/games/hill/logic.test.ts': 'setInterval(() => {}, 1); // tests may do what they like\n',
  'src/games/hill/view.ts': `// Never requestAnimationFrame.
import type { GameApi } from '../../lib/game';

export function mount(root: HTMLElement, api: GameApi): () => void {
  root.innerHTML = '<svg><rect fill="var(--land)" /></svg><a href="#abc">Map &#128;</a>';
  root.style.setProperty('--size', '2rem');
  const ctx = root.querySelector('canvas#add')! as unknown as CanvasRenderingContext2D;
  ctx.fillStyle = api.color('--ink');
  ctx.strokeStyle = \`rgb(\${api.rng()} 0 0)\`;
  ctx.font = '600 14px sans-serif';
  return api.loop(() => {});
}
`,
  'src/games/hill/style.css': `.game-hill {
  --cell: 2rem;
  width: var(--size);
  .cell { height: var(--cell); border: 1px solid var(--rule); font: 600 0.875rem/1.4 var(--font-body); }
  @container (min-width: 40rem) { .cell { color: var(--ink); } }
}
@media (min-width: 40rem) { .game-hill > :is(a, b) { fill: currentColor; } }
@keyframes hop { from { opacity: 0; } 50% { opacity: 1; } }
`,
  ...Object.fromEntries(['starter_pytorch', 'starter_tensorflow', 'solution_pytorch', 'solution_tensorflow', 'test_assignment'].map((name) => [`assignments/${ID}/${name}.py`, ''])),
};

const roots: string[] = [];
afterEach(() => { for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true }); });

/** Writes the good project with some files changed (null removes one) and returns its folder. */
function project(changes: Record<string, string | null> = {}): string {
  const root = mkdtempSync(join(tmpdir(), 'hodl-content-'));
  roots.push(root);
  for (const [file, text] of Object.entries({ ...GOOD, ...changes })) {
    if (text === null) continue;
    mkdirSync(dirname(join(root, file)), { recursive: true });
    writeFileSync(join(root, file), text);
  }
  return root;
}
const check = async (changes: Record<string, string | null> = {}, ids: string[] = []) =>
  (await validate({ root: project(changes), ids, allowMissingOutput: false, complete: true })).problems;

/** The good file with one passage replaced. Fails when the passage is not there, so no test goes stale. */
function edit(file: string, from: string, to: string): Record<string, string> {
  const text = GOOD[file]!;
  if (!text.includes(from)) throw new Error(`${file} does not contain ${from}`);
  return { [file]: text.replace(from, () => to) };
}
const lineOf = (text: string, part: string) => text.slice(0, text.indexOf(part)).split('\n').length;
const show = (problems: { file: string; line: number; level: string; message: string }[]) =>
  problems.map(({ file, line, level, message }) => `${level} ${file}:${line}: ${message}`);

describe('a good project', () => {
  it('has nothing to report', async () => expect(show(await check())).toEqual([]));
  it('has nothing to report for one lesson either', async () => expect(show(await check({}, [ID]))).toEqual([]));
  it('knows a lesson by its number', async () => {
    const problems = await check(edit(LESSON, 'order: 1', 'order: 7'), ['01']);
    expect(problems).toHaveLength(1);
  });
});

describe('mistakes in a lesson', () => {
  it.each<[string, string, string, RegExp]>([
    ['an unknown component', '<Fact id="one" />', '<Facts id="one" />', /<Facts> is not available in lessons\. Did you mean "Fact"/],
    ['an HTML block', '<Fact id="one" />', '<div>one</div>\n\n<Fact id="one" />', /<div> is not available/],
    ['an unknown prop', 'only="pytorch"', 'framework="pytorch"', /<LabOutput> has no prop "framework"\. It takes: region, id, only/],
    ['a prop value that is not allowed', 'type="tip"', 'type="warning"', /<Callout type="warning">: use tip, pitfall, math, history, debug/],
    ['a computed prop', 'only="pytorch"', 'only={framework}', /<LabOutput only>: give it plain text in quotes/],
    ['a missing prop', ' alt="A hill with an arrow pointing down its left side"', '', /<Figure> needs alt="\.\.\."/],
    ['empty alt text', 'alt="A hill with an arrow pointing down its left side"', 'alt=" "', /<Figure>: "alt" is empty/],
    ['alt text that says nothing', 'alt="A hill with an arrow pointing down its left side"', 'alt="A hill"', /alt text has to say what the picture shows/],
    ['a component inside a sentence', '<Fact id="one" />', 'See <Fact id="one" /> here.', /<Fact> stands inside a sentence/],
    ['text in a component that takes none', '<Fact id="one" />', '<Fact id="one">\nx\n</Fact>', /<Fact> takes no text/],
    ['steps without a list', '1. Look.\n2. Step.', 'Look, then step.', /<Steps> wraps exactly one numbered list/],
    ['an unknown region', '<LabCode region="model" />', '<LabCode region="modle" />', /labs\/pytorch\/01-slope\.py has no such region\. Did you mean "model"/],
    ['an unknown exercise', 'exercise="step"', 'exercise="steps"', /labs\/browser\/01-slope\/steps\.py does not exist\. Did you mean "step"/],
    ['an unknown quick check', '<QuickCheck id="down" />', '<QuickCheck id="q-four" />', /It is under "questions"/],
    ['an unknown fact', '<Fact id="one" />', '<Fact id="none" />', /has no such fact/],
    ['an unknown figure', '<Figure name="hill"', '<Figure name="valley"', /src\/diagrams\/01-slope--valley\.svg does not exist/],
    ['an unknown term', '<Term id="slope">', '<Term id="slpe">', /no glossary file defines it\. Did you mean "slope"/],
    ['an unknown game', '<Game slug="hill" />', '<Game slug="cliff" />', /src\/games\/cliff\/meta\.json does not exist/],
    ['a formula that KaTeX refuses', 'w \\leftarrow w', 'w \\leftarow w', /the math "w \\leftarow.*does not render/],
    ['a formula in the text that KaTeX refuses', '$y = 2x$', '$y = \\frac{2x$', /does not render/],
    ['Python in a Python block', '```text\n(32, 10) -> (32, 1)', '```python\nprint(1)', /a python block: code on a page comes from a file that has been run/],
    ['Python in a text block', '(32, 10) -> (32, 1)', 'import torch\nx = torch.ones(3)', /this looks like Python/],
    ['a block without a language', '```text', '```', /say what this block is/],
    ['a banned word', 'Press <kbd>', 'You simply press <kbd>', /"simply" does not fit the voice rules/],
    ['a heading that is too big', '## Walking down', '# Walking down', /Start at "##"/],
    ['a skipped heading level', '## Walking down', '#### Walking down', /skips a level/],
    ['a heading that takes an id of the page', '## Walking down', '## Objectives', /the lesson page already uses the id "objectives"/],
    ['a heading that takes the id of a component', '## Walking down', '## Key idea', /the lesson page already uses the id "key-idea"/],
    ['a heading that takes the id of the second one', '## Walking down', '## Key idea 2', /the lesson page already uses the id "key-idea-2"/],
    ['an import', '## Walking down', "import X from './x'\n\n## Walking down", /no import or export/],
    ['a brace that would run', 'Press <kbd>', 'The set {1, 2}. Press <kbd>', /would run as JavaScript/],
    ['an open brace', 'Press <kbd>', 'The set {1, 2. Press <kbd>', /MDX does not compile/],
    ['a tag that is not closed', '</KeyIdea>', '', /MDX does not compile/],
    ['a link to nowhere', '[same page](/lessons/01-slope/#walking-down)', '[that](/lessons/02-hill/)', /there is no such page/],
    ['a link to a missing heading', '#walking-down', '#walking-dwn', /no heading "walking-dwn"\. Did you mean "walking-down"/],
    ['a link to a missing term', '/glossary/#slope', '/glossary/#slop', /the glossary has no term "slop"\. Did you mean "slope"/],
    ['a link without its last slash', '/lessons/01-slope/#walking-down', '/lessons/01-slope#walking-down', /needs a slash after the path: \/lessons\/01-slope\/#walking-down/],
    ['a relative link', '/lessons/01-slope/#walking-down', '../01-slope/', /is relative/],
    ['an insecure link', 'https://example.com/)', 'http://example.com/)', /not secure/],
    ['an image without alt text', '<Fact id="one" />', '![](/x.png)\n\n<Fact id="one" />', /has no alt text/],
    ['a second fact with the same id', '<Fact id="two" />', '<Fact id="one" />', /<Fact> "one" is already on line/],
  ])('%s', async (_, from, to, expected) => {
    const changes = edit(LESSON, from, to);
    const found = (await check(changes)).filter((problem) => problem.file === LESSON && expected.test(problem.message));
    expect(found.map((problem) => problem.level)).toContain('error');
    // Reported where the change is, give or take the lines that the edit itself adds.
    const line = lineOf(GOOD[LESSON]!, from);
    expect(Math.min(...found.map((problem) => Math.abs(problem.line - line)))).toBeLessThanOrEqual(3);
  });

  it('a term that is explained twice', async () => {
    const problems = await check({ [LESSON]: `${GOOD[LESSON]}\nA <Term id="slope">slope</Term> again.\n` });
    const first = lineOf(GOOD[LESSON]!, '<Term id="slope">');
    expect(show(problems)).toEqual([expect.stringContaining(`"slope" was already explained on line ${first}.`)]);
  });
  it.each([
    ['a missing field', 'minutes: 20\n', '', 2, /minutes: Invalid input/],
    ['too few objectives', '  - Compute a slope by hand\n', '', 9, /objectives: Too small/],
    ['the wrong id', `id: ${ID}`, 'id: 01-slop', 2, /"id" says 01-slop/],
    ['the wrong order', 'order: 1', 'order: 7', 3, /"order" is 7, but the id starts with 01/],
    ['a banned word in the summary', 'What a slope is', 'Obviously, what a slope is', 6, /"Obviously" does not fit/],
    ['code marks in plain text', 'title: Slopes', 'title: "`Slopes`"', 5, /`Slopes` would be shown as typed/],
    ['a prerequisite that does not exist', 'game: hill', 'game: hill\nprerequisites:\n  - 00-hello', 14, /the prerequisite 00-hello is not a lesson/],
    ['YAML that does not parse', 'title: Slopes', 'title: Slopes: a story', 5, /the frontmatter is not valid YAML/],
  ])('frontmatter with %s', async (_, from, to, line, expected) => {
    const found = (await check(edit(LESSON, from, to))).find((problem) => expected.test(problem.message));
    expect(found).toMatchObject({ file: LESSON, line, level: 'error' });
  });
  it('names a key that nothing reads', async () => {
    expect(show(await check(edit(LESSON, 'game: hill', 'game: hill\nprerequisite: []'))))
      .toEqual([`warning ${LESSON}:13: "prerequisite" is not in the schema, so nothing reads it.`]);
  });
  it('needs one or two key ideas', async () => {
    const text = GOOD[LESSON]!.replace(/<KeyIdea>[\s\S]*?<\/KeyIdea>/, '');
    expect(show(await check({ [LESSON]: text }))).toEqual([expect.stringContaining('0 <KeyIdea>. It needs one or two')]);
  });
  it('leaves code, math, formal terms and other people\'s titles alone', async () => {
    const extra = '\nUse `just` or `easy`, a just-in-time compiler, and easy examples. Then $easy$.\n';
    expect(show(await check({ [LESSON]: GOOD[LESSON]! + extra }))).toEqual([]);
  });
  it('accepts an error message that quotes Python', async () => {
    const extra = '\n```text\nTraceback (most recent call last):\n  File "a.py", line 1, in <module>\n    import torch\nModuleNotFoundError: No module named \'torch\'\n```\n';
    expect(show(await check({ [LESSON]: GOOD[LESSON]! + extra }))).toEqual([]);
  });
});

describe('mistakes around a lesson', () => {
  const one = async (changes: Record<string, string | null>) => show(await check(changes));

  it('a region that only one lab has', async () => {
    const problems = await one({ [KERAS]: lab.replaceAll('region model', 'region net') });
    expect(problems).toContainEqual(expect.stringMatching(/error src\/content.*<LabCode region="model">: labs\/tensorflow\/01-slope\.py has no such region\. There is: net, checks/));
    expect(problems).toContainEqual(expect.stringMatching(/error labs\/pytorch.*that labs\/tensorflow\/01-slope\.py has and this lab does not: net/));
  });
  it('a missing lab, a broken lab, and a lab that proves nothing', async () => {
    expect(await one({ [KERAS]: null })).toContainEqual(expect.stringContaining('labs/tensorflow/01-slope.py does not exist. Write the lab'));
    expect(await one({ [TORCH]: '# region model\nx = 1\n' })).toContainEqual(`error ${TORCH}:1: region "model" is never closed.`);
    expect(await one({ [TORCH]: lab.replace('region checks', 'region end'), [KERAS]: lab.replace('region checks', 'region end') }))
      .toContainEqual(expect.stringContaining('does not end with a "# region checks"'));
  });
  it('output that is missing or comes from a smoke run', async () => {
    const output = `labs/outputs/pytorch/${ID}.json`;
    expect(await one({ [output]: null })).toEqual([expect.stringMatching(/^error .*labs\/outputs\/pytorch\/01-slope\.json does not exist/)]);
    expect(await one({ [output]: run.replace('"smoke": false', '"smoke": true') })).toEqual([expect.stringContaining('comes from a smoke run')]);
    const { problems } = await validate({ root: project({ [output]: null }), allowMissingOutput: true });
    expect(problems.map((problem) => problem.level)).toEqual(['warning']);
  });
  it('output from code that has changed since, and figures nobody can describe', async () => {
    const newer = lab.replace('print("hi")', 'print("hello")');
    expect(await one({ [TORCH]: newer })).toEqual([expect.stringMatching(/^error .*LabOutput region="model">: labs\/pytorch\/01-slope\.py has changed since/)]);
    expect(await one({ [TORCH]: lab.replaceAll('\n', '\r\n') })).toEqual([]); // git may do this
    const drawn = (alt: string) => run.replace('"figures": []', `"figures": [{ "file": "model-1.png", "alt": ${JSON.stringify(alt)} }]`);
    const files = (alt: string) => ({ [`labs/outputs/pytorch/${ID}.json`]: drawn(alt), [`labs/outputs/pytorch/${ID}/model-1.png`]: '' });
    expect(await one(files('The loss falls from 2 to 0.1'))).toEqual([]);
    expect(await one(files('A figure from the "model" part of the lab.'))).toEqual([expect.stringContaining('model-1.png has no title or axis labels')]);
  });
  it('things that exist and are not used', async () => {
    const without = (part: string) => ({ [LESSON]: GOOD[LESSON]!.replace(part, '') });
    expect(await one(without('<QuickCheck id="up" />'))).toEqual([expect.stringMatching(/error .*quizzes.*"up" is on no page/)]);
    expect(await one(without('<Fact id="two" />'))).toEqual([expect.stringMatching(/error .*facts.*"two" is on no page/)]);
    expect(await one({ [`src/diagrams/${ID}--spare.svg`]: GOOD[DIAGRAM]!, [`src/diagrams/${ID}--spare--phone.svg`]: GOOD[PHONE]! })).toEqual([expect.stringMatching(/"spare" is on no page/)]);
    expect(await one(without('<PyRunner exercise="step" />'))).toEqual([expect.stringMatching(/^warning .*"step" is on no page/)]);
    expect(await one(without('<Game slug="hill" />'))).toEqual([expect.stringMatching(/names the game "hill", but no <Game/)]);
  });
  it('a lesson without its quiz, facts or glossary', async () => {
    const problems = await one({ [QUIZ]: null });
    expect(problems).toContain(`error ${LESSON}:1: ${QUIZ} does not exist.`);
  });
  it('a diagram that a phone cannot show whole', async () => {
    expect(await one({ [PHONE]: null })).toEqual([expect.stringMatching(/^error .*01-slope--hill\.svg:1: a phone shows only half of this diagram at a time\. Draw 01-slope--hill--phone\.svg/)]);
    // The wide version scrolls, so this need not hold up a course that is still growing.
    expect(show((await validate({ root: project({ [PHONE]: null }), allowMissingOutput: false, complete: false })).problems)).toEqual([expect.stringMatching(/^warning .*Draw 01-slope--hill--phone\.svg/)]);
    expect(await one({ [PHONE]: null, [DIAGRAM]: GOOD[DIAGRAM]!.replace('<svg ', '<svg data-phone="scroll" ') })).toEqual([]);
    expect(await one({ [PHONE]: drawing(720) })).toEqual([expect.stringMatching(/^error .*--phone\.svg:1: the viewBox is 720 wide, so the diagram gets too small to read on a phone/)]);
    expect(await one({ [`src/diagrams/${ID}--other--phone.svg`]: GOOD[PHONE]! })).toEqual([expect.stringContaining('this is the phone version of 01-slope--other.svg, which does not exist')]);
  });
  it('a fact id that two lessons use, because one page shows all facts', async () => {
    const root = project({ 'src/content/facts/02-hill.json': GOOD[FACTS]!.replace(`"${ID}"`, '"02-hill"').replace('"id": "one"', '"id": "four"').replace('"id": "two"', '"id": "five"') });
    const { problems } = await validate({ root });
    expect(show(problems)).toContainEqual(expect.stringMatching(/^error src\/content\/facts\/02-hill\.json:\d+: src\/content\/facts\/01-slope\.json already has a fact "three"/));
    expect((await validate({ root, ids: [ID] })).problems.some((problem) => problem.message.includes('the fact "three" has the same id in'))).toBe(true);
  });
  it('prerequisites that differ from the syllabus: a warning while the other lesson is unwritten, an error once it exists', async () => {
    const other = '00-start';
    const syllabus = (prerequisites: string[]) => ({ 'src/data/curriculum.json': json({ lessons: [{ id: other }, { id: ID, prerequisites }] }) });
    const listed = edit(LESSON, 'game: hill', `game: hill\nprerequisites:\n  - ${other}`);
    const about = async (changes: Record<string, string | null>) => (await one(changes)).filter((text) => text.includes(LESSON) && /needs|written/.test(text));
    expect(await about(syllabus([other]))).toEqual([expect.stringMatching(/^warning .*the syllabus says that this lesson needs 00-start\. Add it to "prerequisites"\. It is not written yet/)]);
    const written = { [`src/content/lessons/${other}.mdx`]: GOOD[LESSON]!.replaceAll(ID, other) };
    expect(await about({ ...syllabus([other]), ...written })).toEqual([expect.stringMatching(/^error .*needs 00-start\. Add it to "prerequisites"\.$/)]);
    expect(await about({ ...syllabus([other]), ...written, ...listed })).toEqual([]);
    expect(await about({ ...syllabus([]), ...written, ...listed })).toEqual([expect.stringMatching(/^error .*mdx:14: the syllabus does not say that this lesson needs 00-start/)]);
  });
  it('a glossary id that two lessons define', async () => {
    const second = '02-hill';
    const changes = {
      [`src/content/glossary/${second}.json`]: GOOD[GLOSSARY]!.replace(`"${ID}"`, `"${second}"`).replace('"gradient"', '"other"').replace('"step"', '"other-step"').replace('"hill"', '"other-hill"'),
    };
    const root = project(changes);
    const { problems } = await validate({ root });
    expect(show(problems)).toContainEqual(expect.stringMatching(/glossary\/02-hill\.json:5: the term "slope" is already defined in src\/content\/glossary\/01-slope\.json/));
    // The writer of either lesson hears about it.
    expect((await validate({ root, ids: [ID] })).problems.some((problem) => problem.message.includes('is also defined in'))).toBe(true);
  });
  it('an assignment without worked answers or without its files', async () => {
    expect(await one(edit(BRIEF, 'Three?\n\n<Details summary="Show answer">', 'Three?\n\n<Details summary="More">'))).toEqual([expect.stringContaining('2 worked answers')]);
    expect(await one(edit(BRIEF, '## Go further', '## Extras'))).toEqual([expect.stringContaining('the brief has no heading "## Go further"')]);
    expect(await one(edit(BRIEF, '## Go further', '## Starter files\n\n## Go further'))).toEqual([expect.stringContaining('the assignment page already uses the id "starter-files"')]);
    expect(await one({ [`assignments/${ID}/starter_pytorch.py`]: null })).toEqual([expect.stringContaining('starter_pytorch.py does not exist')]);
  });
  it('a broken game, exercise or syllabus', async () => {
    const meta = 'src/games/hill/meta.json';
    expect(await one({ [meta]: GOOD[meta]!.replace('"hill"', '"cliff"') })).toContainEqual(expect.stringContaining('"slug" says cliff, but the folder is hill'));
    expect(await one({ 'src/games/hill/view.ts': null })).toContainEqual(expect.stringContaining('src/games/hill/view.ts does not exist'));
    expect(await one({ [`labs/browser/${ID}/step.py`]: '"""\ntitle: x\n"""\n# --- starter ---\nx = 1\n' })).toEqual([expect.stringContaining('no "prompt:" line')]);
    expect(await one({ 'src/data/curriculum.json': null })).toEqual([expect.stringContaining('the syllabus does not exist')]);
    expect(await one({ [`labs/browser/${ID}/Step 2.py`]: GOOD[`labs/browser/${ID}/step.py`]! })).toContainEqual(expect.stringMatching(/^error .*"Step 2\.py" is not an exercise name/));
    const planned = GOOD['src/data/curriculum.json']!.replace(`"${ID}"`, '"02-hill"');
    expect(await one({ 'src/data/curriculum.json': planned })).toEqual([
      expect.stringContaining('01-slope is not in src/data/curriculum.json'),
      expect.stringContaining('src/data/curriculum.json:7: src/content/lessons/02-hill.mdx is not written yet'),
    ]);
  });
  it('a lesson that is planned but not written: a warning while the course grows, an error when it has to be complete', async () => {
    const next = '02-hill';
    const root = project({
      ...edit(LESSON, '[Just a title](https://example.com/)', `[the next one](/lessons/${next}/)`),
      'src/data/curriculum.json': json({ lessons: [{ id: ID }, { id: next, game: { slug: 'slide' } }] }),
      'src/games/slide/meta.json': GOOD['src/games/hill/meta.json']!.replace('"hill"', '"slide"').replace(ID, next),
      ...Object.fromEntries(['logic.ts', 'logic.test.ts', 'view.ts'].map((name) => [`src/games/slide/${name}`, GOOD[`src/games/hill/${name}`]!])),
      'src/games/slide/style.css': '',
      [`src/content/glossary/${next}.json`]: GOOD[GLOSSARY]!.replaceAll('"id": "', '"id": "next-').replaceAll('"term": "', '"term": "next ').replace(ID, next),
    });
    for (const [complete, level] of [[false, 'warning'], [true, 'error']] as const) {
      expect(show((await validate({ root, complete })).problems), level).toEqual([
        expect.stringMatching(new RegExp(`^${level} ${LESSON}:.* this lesson is planned but not written yet`)),
        expect.stringMatching(new RegExp(`^${level} src/data/curriculum\\.json:.*02-hill\\.mdx is not written yet`)),
        expect.stringMatching(new RegExp(`^${level} src/games/slide/meta\\.json:4: the lesson 02-hill is not written yet`)),
      ]);
    }
  });
  it('a game in another lesson than the syllabus says, and a part title in place of its id', async () => {
    const syllabus = (entry: object) => ({ 'src/data/curriculum.json': json({ lessons: [{ id: '00-start', game: { slug: 'hill' } }, { id: ID, ...entry }] }) });
    expect(await one(syllabus({}))).toContainEqual(expect.stringMatching(/^error src\/games\/hill\/meta\.json:4: the syllabus gives this game to the lesson 00-start/));
    expect(await one(syllabus({ part: 'base-camp' }))).toContainEqual(expect.stringMatching(/^error .*mdx:4: the syllabus puts this lesson in the part "base-camp"/));
  });
  it('a title or a game that differs from the syllabus', async () => {
    const syllabus = json({ lessons: [{ id: ID, title: 'All about slopes', game: { slug: 'cliff' } }] });
    expect(show(await check({ 'src/data/curriculum.json': syllabus }, [ID]))).toEqual([
      `error ${LESSON}:5: the syllabus calls this lesson "All about slopes". Use the same title.`,
      `error ${LESSON}:12: the syllabus gives this lesson the game "cliff", and the frontmatter "hill".`,
    ]);
  });
  it('a lesson id that does not exist', async () => {
    expect(show(await check({}, ['01-slop']))).toEqual([expect.stringContaining('the file does not exist. Did you mean "01-slope"?')]);
  });
  it('only reports the lessons that were asked for', async () => {
    const changes = { ...edit(LESSON, 'Press <kbd>', 'You simply press <kbd>'), 'src/content/lessons/02-hill.mdx': GOOD[LESSON]!.replaceAll(ID, '02-hill') };
    const files = new Set((await check(changes, [ID])).map((problem) => problem.file));
    expect([...files]).toEqual([LESSON]);
  });
});

describe('mistakes in a quiz', () => {
  const change = (mutate: (quiz: any) => void) => {
    const quiz = JSON.parse(GOOD[QUIZ]!);
    mutate(quiz);
    return check({ [QUIZ]: json(quiz) });
  };
  it.each<[string, (quiz: any) => void, RegExp, string]>([
    ['two right answers in a single', (quiz) => { quiz.checks[0].options[1].correct = true; }, /needs exactly one correct option, not 2/, '"down"'],
    ['no right answer', (quiz) => { quiz.checks[0].options[0].correct = false; }, /needs exactly one correct option, not 0/, '"down"'],
    ['no right answer in a multi', (quiz) => { for (const option of quiz.questions[0].options) option.correct = false; }, /at least one correct option/, '"q-one"'],
    ['an objective that does not exist', (quiz) => { quiz.checks[1].objective = 3; }, /there is no objective 3\. The lesson has 3, counted from 0/, '"objective": 3'],
    ['the same id twice', (quiz) => { quiz.questions[3].id = 'down'; }, /the same id is used on line/, ''],
    ['math that does not render', (quiz) => { quiz.checks[0].prompt = 'What is $\\frac{1}{2$ of it?'; }, /does not render/, '"What is'],
    ['a banned word', (quiz) => { quiz.checks[0].explanation = 'It is just the way that hills are made here.'; }, /"just" does not fit/, 'the way that hills'],
    ['an option that needs the order', (quiz) => { quiz.checks[0].options[2].text = 'All of the above'; }, /"All of the above" points at a place in the list/, 'All of the above'],
    ['an explanation that needs the order', (quiz) => { quiz.checks[0].explanation = 'The first option is right, since down is against the gradient.'; }, /"The first option" points at a place/, 'The first option'],
    ['a tag that would show', (quiz) => { quiz.checks[0].options[1].text = 'Along <b>g</b>'; }, /<b> would be shown as typed/, 'Along <b>'],
    ['Markdown that would show', (quiz) => { quiz.checks[0].prompt = 'Which way is **down** here?'; }, /\*\*down\*\* would be shown as typed/, '**down**'],
    ['a check that only repeats the answer', (quiz) => { quiz.questions[1].verify = '-3.0'; }, /question "q-two": "verify" only repeats the answer/, '"verify"'],
    ['too few questions', (quiz) => { quiz.questions.length = 7; }, /questions: Too small/, '"questions"'],
  ])('%s', async (_, mutate, expected, near) => {
    const quiz = JSON.parse(GOOD[QUIZ]!);
    mutate(quiz);
    const found = (await change(mutate)).filter((problem) => expected.test(problem.message));
    expect(found.map((problem) => problem.file)).toEqual([QUIZ]);
    if (near) expect(found[0]!.line).toBe(lineOf(json(quiz), near));
  });
  it.each<[string, number, string | undefined, 'error' | 'warning' | null]>([
    ['What is its accuracy, as a percentage?', 75, undefined, 'error'],
    ['What percentage of the rows is right?', 75, undefined, 'error'],
    ['How much of it is left, in %, after a day?', 20, undefined, 'error'],
    ['What is its accuracy, as a percentage?', 75, '%', null],
    ['What is its accuracy, not as a percentage?', 0.75, undefined, null],
    ['The loss of 50 falls by 20 per cent. What is it now?', 40, undefined, 'warning'],
    ['80% of 50 pictures are right. How many is that?', 40, undefined, null],
  ])('a percentage without its unit: %s %s %s', async (prompt, answer, unit, level) => {
    const problems = await change((quiz) => { Object.assign(quiz.questions[1], { prompt, answer, unit }); });
    expect(show(problems)).toEqual(level ? [expect.stringMatching(new RegExp(`^${level} .*without "unit": "%" a reader who types ${answer}% is marked wrong`))] : []);
  });
  it('a right option that its length gives away', async () => {
    const long = 'Against the gradient, because the gradient points uphill and we want to go the other way';
    const one = await change((quiz) => { quiz.checks[0].options[0].text = long; });
    expect(show(one)).toEqual([expect.stringMatching(/^warning .*question "down": the right option is 88 characters long and the longest wrong one 26\./)]);
    const most = await change((quiz) => { for (const question of [...quiz.checks, ...quiz.questions]) if (question.type === 'single') question.options[0].text = 'Straight against the gradient, always'; });
    expect(show(most)).toEqual([`warning ${QUIZ}:1: the right option is the longest in 7 of 7 questions. A reader who picks the longest one passes.`]);
  });
  it('finds every kind of markup, and nothing else', () => {
    const found = ['**bold**', 'so **`x`** is', 'an *important* word', '[a](https://b.c)', '<em>x</em>', 'x<sub>1</sub>'].map(strayMarkup);
    expect(found).toEqual(['**bold**', '**`x`**', '*important*', '[a](https://b.c)', '<em>', '<sub>']);
    for (const fine of ['2 * 3 * 4', '`**kwargs` and `*args`', '$a * b * c$', 'a[0](x)', 'f(*args, **kwargs)', 'when 1 < b and b > 0', 'x ** 2 ** 3']) expect(strayMarkup(fine), fine).toBeNull();
  });
  it('finds words that point at a place in the list, and nothing else', () => {
    for (const bad of ['None of the above', 'Both A and B', 'Option 2 is a trap', 'See the last option', 'All of the other options', 'As the option above says', 'Answer C']) expect(pointsAtPlace(bad), bad).not.toBeNull();
    for (const bad of ['All of these', 'A and C', 'Neither of them.', 'A, B, and C']) expect(pointsAtPlace(bad, true), bad).not.toBeNull();
    for (const fine of [
      'Which one of the following is true?', 'Values above 0.5', 'Both $A$ and $B$ are matrices', 'The first layer', 'The answer 3 is too large', 'None of these layers has a bias', 'A better option',
      'Both `A` and `B`', 'Its options are fixed',
    ]) expect(pointsAtPlace(fine, true), fine).toBeNull();
  });
  it('JSON that does not parse, with its line', async () => {
    const problems = await check({ [QUIZ]: GOOD[QUIZ]!.replace('"checks": [', '"checks": [,') });
    expect(show(problems)).toContainEqual(expect.stringMatching(/quizzes\/01-slope\.json:3: not valid JSON: Unexpected token ','\.$/));
  });
});

describe('diagrams', () => {
  const tokens = new Set(['--ink', '--land', '--contour']);
  const svg = (body: string, attributes = 'viewBox="0 0 720 360"') => {
    const found: string[] = [];
    checkSvg(`<svg ${attributes}>\n${body}\n</svg>`, tokens, (line, message) => { found.push(`${line}: ${message}`); });
    return found;
  };
  it('accepts tokens, inherited paint and local references', () => {
    expect(svg(`<defs><marker id="m"><path d="M0 0" fill="context-stroke" /></marker></defs>
      <g fill="none" stroke="currentColor" style="stroke: color-mix(in srgb, var(--ink) 40%, transparent)"><path d="M0 0" marker-end="url(#m)" /></g>
      <g font-size="20"><text fill="var(--ink)">big <tspan font-size="0.8em">enough</tspan></text>
      <text fill="var(--ink)">w<tspan dy="5" font-size="13">12</tspan></text></g>`)).toEqual([]);
  });
  it.each([
    ['no viewBox', '<g />', /needs a viewBox/, 'width="10"'],
    ['a script', '<script>1</script>', /scripts, event handlers/, undefined],
    ['an event handler', '<g onclick="x()" />', /scripts, event handlers/, undefined],
    ['a hex colour', '<g fill="#ff0000" />', /^2: <g> fill: the colour #ff0000 is hard-coded/, undefined],
    ['a named colour', '<g stroke="red" />', /^2: <g> stroke: the colour "red" is hard-coded/, undefined],
    ['a colour in a style attribute', '<g style="fill: rgb(1, 2, 3)" />', /the colour rgb\(1, 2, 3\) is hard-coded/, undefined],
    ['a colour in a style element', '<style>\n.a { fill: white; }\n</style>', /^3: \.a \{ fill \}: the colour "white"/, undefined],
    ['a colour as a fallback', '<g fill="var(--ink, #000)" />', /#000 is hard-coded/, undefined],
    ['a token that does not exist', '<g fill="var(--inc)" />', /--inc is not defined in src\/styles\/tokens\.css/, undefined],
    ['small text', '<text fill="var(--ink)" font-size="12">tiny</text>', /^2: the text "tiny" is 12 units high\. The smallest is 16/, undefined],
    ['text that was large enough before', '<text fill="var(--ink)" font-size="15">almost</text>', /is 15 units high/, undefined],
    ['an index nobody can read', '<text fill="var(--ink)" font-size="20">w<tspan dy="4" font-size="9">1</tspan></text>', /"1" is 9 units high\. The smallest is 11 for an index/, undefined],
    ['a drawing that is too wide', '<g />', /^1: the viewBox is 1200 wide, so the diagram scrolls sideways/, 'viewBox="0 0 1200 600"'],
    ['a drawing that is too narrow', '<g />', /^1: the viewBox is 300 wide/, 'viewBox="0,0,300,100"'],
    ['a colour in a nested rule', '<style>.a {\n  font-size: 20px;\n  .b { fill: white }\n}</style>', /^4: \.b \{ fill \}: the colour "white"/, undefined],
    ['small text through a class', '<style>.s { font: 600 13px var(--font-body) } </style><text class="s" fill="var(--ink)">tiny</text>', /is 13 units high/, undefined],
    ['small text through a scale', '<g transform="translate(1 2) scale(0.5)"><text fill="var(--ink)" font-size="20">tiny</text></g>', /is 10 units high/, undefined],
    ['a shape without a fill', '<path d="M0 0" stroke="var(--ink)" />', /has no fill, so it is black in both themes/, undefined],
    ['a picture from elsewhere', '<image href="https://example.com/a.png" />', /from outside the file/, undefined],
    ['a font of its own', '<text fill="var(--ink)" font-family="Arial">x</text>', /use var\(--font-body\)/, undefined],
    ['a tag that is not closed', '<g>', /<\/svg> closes nothing; the open element is <g>/, undefined],
  ])('rejects %s', (_, body, expected, attributes) => expect(svg(body, attributes)).toContainEqual(expect.stringMatching(expected)));
  it('knows a colour from a word that only looks like one', () => {
    expect(colourProblem('font-weight', 'bold', tokens)).toBeNull();
    expect(colourProblem('fill', 'url(#red)', tokens)).toBeNull();
    expect(colourProblem('marker-end', 'url(#abc)', tokens)).toBeNull();
  });
});

describe('Python that downloads', () => {
  const downloads = (source: string) => {
    const found: string[] = [];
    checkDownloads(source, (line, message) => { found.push(`${line}: ${message}`); });
    return found;
  };
  it.each([
    ['a scikit-learn set', 'from sklearn.datasets import (\n    load_digits,\n    fetch_openml,\n)', /^3: fetch_openml downloads data/],
    ['torchvision sets', 'from torchvision import datasets, transforms', /^1: from torchvision import datasets downloads data/],
    ['Keras sets', 'x = 1\n(a, b), _ = tf.keras.datasets.mnist.load_data()', /^2: keras\.datasets downloads data/],
    ['another package', '    import tensorflow_datasets as tfds', /^1: import tensorflow_datasets downloads/],
    ['a file helper', 'keras.utils.get_file("a", "https://b")', /^1: get_file downloads data/],
    ['torchvision weights', 'resnet18(weights=ResNet18_Weights.DEFAULT)', /^1: ResNet18_Weights downloads weights/],
    ['weights by name', 'models.resnet18(\n    weights="DEFAULT",\n)', /^2: weights="DEFAULT" downloads weights/],
    ['weights that come unasked', 'from keras.applications import MobileNetV2\n\nbase = MobileNetV2(\n    input_shape=(96, 96, 3),\n)', /^3: MobileNetV2\(\.\.\.\) without weights=None/],
    ['weights that come unasked, by their full name', 'keras.applications.vgg16.VGG16(include_top=False)', /^1: applications\.vgg16\.VGG16\(\.\.\.\) without/],
    ['a hub', 'torch.hub.load("a", "b")', /^1: torch\.hub downloads weights/],
    ['the bare network', 'from urllib.request import urlopen\nurlopen("https://example.com/a.csv")', /^2: urlopen downloads data/],
  ])('%s', (_, source, expected) => expect(downloads(source)).toEqual([expect.stringMatching(expected)]));
  it('leaves comments, texts and local code alone', () => {
    expect(downloads(`"""
fetch_openml would download.
"""
from sklearn.datasets import load_digits  # not fetch_openml
from keras.applications import MobileNetV2
model = MobileNetV2(input_shape=(96, 96, 3), weights=None)
print("torchvision.datasets", 'weights="DEFAULT"')  # weights="DEFAULT"
mean = np.average(x, weights=counts)
early = keras.callbacks.EarlyStopping(restore_best_weights=True)
urlopen("http://127.0.0.1:8000/predict")
`)).toEqual([]);
  });
  it('is found in labs, exercises and assignments', async () => {
    const bad = 'import torchvision.datasets\n';
    const start = (await check({ [TORCH]: bad + lab })).concat(await check({ [`labs/browser/${ID}/step.py`]: GOOD[`labs/browser/${ID}/step.py`]! + bad }), await check({ [`assignments/${ID}/solution_pytorch.py`]: bad }));
    expect(show(start)).toEqual([
      expect.stringContaining(`error ${TORCH}:1: torchvision.datasets downloads`), expect.stringContaining('01-slope.py has changed since'), expect.stringContaining(`error labs/browser/${ID}/step.py:7: torchvision.datasets downloads`),
      expect.stringContaining(`error assignments/${ID}/solution_pytorch.py:1: torchvision.datasets downloads`),
    ]);
  });
});

describe('games', () => {
  const tokens = new Set(['--ink', '--land']);
  const script = async (source: string, file = 'src/games/hill/view.ts') => {
    const found: string[] = [];
    await checkGameScript(file, `export function mount(root: any, api: any) {\n${source}\n}`, tokens, (line, message) => { found.push(`${line}: ${message}`); });
    return found;
  };
  it.each([
    ['requestAnimationFrame', 'requestAnimationFrame(() => {});', /^2: requestAnimationFrame: Animate with api\.loop/],
    ['setInterval', 'const t = window.setInterval(() => {}, 9);', /^2: setInterval: Animate with api\.loop/],
    ['setInterval as a value', 'const every = setInterval;', /^2: setInterval/],
    ['Math.random', 'const x = 1;\nreturn Math.random() + x;', /^3: Math\.random: use api\.rng/],
    ['a hex colour', "ctx.fillStyle = '#17231e';", /^2: the colour #17231e is hard-coded/],
    ['a named colour', "ctx.strokeStyle = won ? 'green' : api.color('--ink');", /^2: the colour green is hard-coded/],
    ['a colour for an attribute', "dot.setAttribute('fill', 'tomato');", /^2: the colour tomato is hard-coded/],
    ['a colour in HTML', 'root.innerHTML = `\n  <b>a</b>\n  <i style="color: #f00">b</i>`;', /^4: the colour #f00 is hard-coded/],
    ['a colour in SVG', "root.innerHTML = '<path fill=\"white\" />';", /^2: the colour white is hard-coded/],
    ['a colour function', "const c = 'rgb(1 2 3)';", /^2: the colour rgb\(1\.\.\.\) is hard-coded/],
    ['a token that does not exist', "api.color('--lnk');", /^2: there is no token --lnk .*Did you mean "--ink"/],
    ['a token without dashes that does not exist', "api.color('sea');", /^2: there is no token --sea/],
    ['a token in HTML that does not exist', "root.innerHTML = '<p style=\"color: var(--sea)\">';", /^2: --sea is not defined/],
    ['small text on a canvas', 'ctx.font = `500 12px ${FONT}`;', /^2: text of 12 px on the canvas\. The smallest is 14/],
    ['an emoji', "root.textContent = 'Won \u{1F389}';", /^2: "\u{1F389}": the site uses no emoji/u],
  ])('rejects %s', async (_, source, expected) => expect(await script(source)).toEqual([expect.stringMatching(expected)]));
  it('accepts names, comments and data that only look alike', async () => {
    expect(await script(`
      // requestAnimationFrame, setInterval, #fff
      const colours = ['orange', 'red']; // the names of two classes of points
      const ids = root.querySelectorAll('#fade, #bed');
      root.textContent = 'Neuron #100 learned: 3 of 4';
      const mine = { setInterval: 1 }.setInterval;
      root.innerHTML = '<use href="#abc" /><p>&#160;</p><g fill="url(#fab)" stroke="none">';
      ctx.fillStyle = 'transparent';`)).toEqual([]);
  });
  it('keeps the page out of logic.ts', async () => {
    expect(await script('document.title = String(window.innerWidth);', 'src/games/hill/logic.ts'))
      .toEqual([expect.stringMatching(/^2: document: logic\.ts holds the rules/), expect.stringMatching(/^2: window: logic\.ts/)]);
    expect(await script('const window = [1]; return window.length + { document: 1 }.document;', 'src/games/hill/logic.ts')).toEqual([]);
  });
  it('needs a view that parses and exports mount', async () => {
    const found: string[] = [];
    await checkGameScript('view.ts', 'const a = 1;\nexport { a };', tokens, (line, message) => { found.push(`${line}: ${message}`); });
    await checkGameScript('view.ts', 'const a = 1;\nconst = 2;', tokens, (line, message) => { found.push(`${line}: ${message}`); });
    expect(found).toEqual([expect.stringMatching(/^1: the file does not export mount/), expect.stringMatching(/^2: does not parse/)]);
  });

  const style = (source: string) => {
    const found: string[] = [];
    checkGameStyle(source, 'game-hill', tokens, (line, message) => { found.push(`${line}: ${message}`); });
    return found;
  };
  it.each([
    ['a rule for the whole page', 'button { margin: 0; }', /^1: "button" also changes the rest of the page/],
    ['a rule for another game', '.game-hills { margin: 0; }', /^1: "\.game-hills" also changes/],
    ['a rule for the page inside @media', '@media print {\n  p { margin: 0; }\n}', /^2: "p" also changes/],
    ['a hex colour', '.game-hill {\n  a {\n    border: 1px solid #ccc; } }', /^3: border: the colour #ccc is hard-coded/],
    ['a named colour', '.game-hill { box-shadow: 0 0 2px black; }', /^1: box-shadow: the colour "black" is hard-coded/],
    ['a token that does not exist', '.game-hill { color: var(--sea); }', /^1: color: --sea is not defined/],
    ['small text', '.game-hill { font-size: 0.8rem; }', /^1: font-size: 0\.8rem is 13\.6 px\. The smallest text is 14 px/],
    ['a font from elsewhere', '.game-hill { background: url(https://example.com/a.png); }', /^1: background: a game loads nothing from other sites/],
  ])('rejects %s in the styles', (_, source, expected) => expect(style(source)).toEqual([expect.stringMatching(expected)]));
  it('accepts words that only look like colours', () => {
    expect(style('.game-hill { font-family: Tan, sans-serif; animation: snow 1s; background: var(--land) no-repeat center; mask-image: linear-gradient(#000, transparent); font-size: 0.875rem; }')).toEqual([]);
  });
  it('are read by the command, with their own names for things', async () => {
    const view = 'src/games/hill/view.ts';
    expect(show(await check({ [view]: GOOD[view]!.replace('api.loop(', 'setInterval(') }))).toEqual([expect.stringMatching(/^error src\/games\/hill\/view\.ts:11: setInterval/)]);
    expect(show(await check({ [view]: GOOD[view]!.replace(/.*--size.*\n/, '') }))).toEqual([expect.stringMatching(/^error src\/games\/hill\/style\.css:3: width: --size is not defined/)]);
  });
});

describe('the rules themselves', () => {
  it('know every component that lessons can use', () => {
    const source = readFileSync('src/components/mdx.ts', 'utf8');
    const names = /export const components = \{([\s\S]*?)\}/.exec(source)![1]!.match(/\b[A-Z]\w+/g)!;
    expect(Object.keys(COMPONENTS).sort()).toEqual([...new Set(names)].filter((name) => name !== 'Table').sort());
  });
  it('find every banned word with its line', () => {
    const found: [number, string][] = [];
    checkVoice('It is easy.\nJust do it, easily.\nAn easier way is not hype. An easy example is a term.', 10, (line, message) => { found.push([line, message.split(' ')[0]!]); });
    expect(found.sort()).toEqual([[10, '"easy"'], [11, '"Just"'], [11, '"easily"']]);
  });
  it('guess what was meant', () => {
    expect(closest('modle', ['data', 'model', 'train'])).toBe('model');
    expect(closest('x', ['data', 'model'])).toBe('');
  });
});

describe('the command', () => {
  const tool = resolve('tools/validate-content.mjs');
  it('prints file:line: message, and fails', () => {
    const root = project(edit(LESSON, 'Press <kbd>', 'You simply press <kbd>'));
    const { status, stdout } = spawnSync('node', [tool, '--root', root], { encoding: 'utf8', env: { ...process.env, GITHUB_ACTIONS: 'true' } });
    const line = lineOf(GOOD[LESSON]!, 'Press <kbd>');
    expect(status).toBe(1);
    expect(stdout).toContain(`${LESSON}:${line}: "simply" does not fit the voice rules: leave it out.\n`);
    expect(stdout).toContain(`::error file=${LESSON},line=${line}::"simply"`);
    expect(stdout).toMatch(/1 error\. Read \d+ files for 1 lesson in/);
  });
  it('accepts a file name in place of an id, and succeeds', () => {
    const out = execFileSync('node', [tool, '--root', project(), LESSON], { encoding: 'utf8' });
    expect(out).toMatch(/^0 errors\./);
  });
});
