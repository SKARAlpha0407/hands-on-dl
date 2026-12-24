/**
 * Parser for the in-browser exercises in labs/browser/<lesson>/<exercise>.py.
 * The format is described in docs/CONTRACT.md. A file with a solution and tests is an exercise;
 * a file with neither is a demo. tools/check_browser_exercises.py reads files by the same rules, and
 * a test there compares the two on hundreds of files. The parser rejects anything in between, so a typo in a section
 * marker stops the build instead of quietly turning an exercise into a demo.
 */
export interface Exercise {
  title: string;
  prompt: string;
  hint: string | null;
  starter: string;
  solution: string | null;
  tests: string | null;
}

const KEYS = ['title', 'prompt', 'hint'] as const;
const SECTIONS = ['starter', 'solution', 'tests'] as const;
type Key = (typeof KEYS)[number];
type Section = (typeof SECTIONS)[number];

/** The file name without ".py". tools/check_browser_exercises.py has the same pattern. */
export const EXERCISE_NAME = /^[a-z0-9]+(?:[-_][a-z0-9]+)*$/;

// JavaScript and Python disagree about what \s and trim() remove, so white space is spelled out.
const HEADER = /^[ \t\n\f\v]*("""|''')([\s\S]*?)\1/;
const MARKER = /^# ---[ \t\f\v]*([^\n]*?)[ \t\f\v]*---[ \t\f\v]*$/;
const trim = (text: string) => text.replace(/^[ \t\n\f\v]+|[ \t\n\f\v]+$/g, '');

export function parseExercise(source: string, name = 'exercise'): Exercise {
  const fail = (message: string): never => {
    throw new Error(`${name}: ${message}`);
  };
  const text = source.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
  const header = HEADER.exec(text);
  if (!header) return fail('it must start with a docstring that has "title:" and "prompt:" lines.');
  const meta = parseHeader(header[2]!, fail);

  const sections = new Map<Section, string[]>();
  let current: string[] | null = null;
  for (const line of text.slice(header[0].length).split('\n')) {
    const marker = MARKER.exec(line);
    if (marker) {
      const section = marker[1]! as Section;
      if (!SECTIONS.includes(section)) fail(`unknown section "${section}". Use ${SECTIONS.join(', ')}.`);
      if (sections.has(section)) fail(`there are two "${section}" sections.`);
      const next = SECTIONS.indexOf(section);
      if ([...sections.keys()].some((seen) => SECTIONS.indexOf(seen) > next)) {
        fail(`the "${section}" section is out of order. Use ${SECTIONS.join(', ')}.`);
      }
      current = [];
      sections.set(section, current);
    } else if (current) {
      current.push(line);
    } else if (trim(line)) {
      fail(`"${trim(line)}" comes before the "# --- starter ---" line.`);
    }
  }

  const body = (section: Section): string | null => {
    const lines = sections.get(section);
    if (!lines) return null;
    const code = lines.join('\n').replace(/^(?:[ \t]*\n)+/, '').replace(/[ \t\n\f\v]+$/, '');
    return code ? `${code}\n` : fail(`the "${section}" section is empty.`);
  };
  const starter = body('starter') ?? fail('there is no "# --- starter ---" section.');
  const solution = body('solution');
  const tests = body('tests');
  if (tests && !solution) fail('it has tests but no solution.');
  if (solution && !tests) fail('it has a solution but no tests.');
  if (tests && !/^def test_\w+\([ \t\n\f\v]*\)/m.test(tests)) fail('the tests section has no "def test_...():" function.');

  return {
    title: meta.title ?? fail('the docstring has no "title:" line.'),
    prompt: meta.prompt ?? fail('the docstring has no "prompt:" line.'),
    hint: meta.hint ?? null,
    starter,
    solution,
    tests,
  };
}

/** `key: value` lines. A line without a known key continues the value above it. */
function parseHeader(text: string, fail: (message: string) => never): Partial<Record<Key, string>> {
  const meta: Partial<Record<Key, string>> = {};
  let key: Key | null = null;
  for (const raw of text.split('\n')) {
    const line = trim(raw);
    if (!line) continue;
    const match = /^([a-z]+):[ \t\f\v]*([^\n]*)$/.exec(line);
    if (match && (KEYS as readonly string[]).includes(match[1]!)) {
      key = match[1] as Key;
      if (key in meta) fail(`the docstring has two "${key}:" lines.`);
      meta[key] = match[2]!;
    } else if (key) {
      meta[key] = trim(`${meta[key]} ${line}`);
    } else {
      fail(`the docstring must start with "title:", but starts with "${line}".`);
    }
  }
  for (const name of KEYS) if (meta[name] === '') fail(`"${name}:" is empty.`);
  return meta;
}

export interface TextPart {
  text: string;
  code: boolean;
}

/** Split prose with `backticks` into plain and code parts, so a component can render it safely. */
export function inlineCode(text: string): TextPart[] {
  return text
    .split(/(`[^`]+`)/)
    .filter(Boolean)
    .map((part) =>
      part.length > 2 && part.startsWith('`') && part.endsWith('`')
        ? { text: part.slice(1, -1), code: true }
        : { text: part, code: false },
    );
}
