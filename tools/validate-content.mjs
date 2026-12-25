#!/usr/bin/env node
/**
 * Checks everything a lesson is made of, in a second or two and without building the site.
 *
 *   node tools/validate-content.mjs                     every lesson, plus the checks that span lessons
 *   node tools/validate-content.mjs 04-gradient-descent only this lesson; "04" will do, and so will several
 *   node tools/validate-content.mjs --complete          also fail for lessons of the syllabus that nobody wrote yet
 *   node tools/validate-content.mjs --root some/folder  another project folder, used by the tests
 *
 * An unwritten lesson is a warning while the course grows. HODL_COMPLETE=1 means --complete: set it in ci.yml when the last lesson is in.
 * It writes nothing. It reuses the schemas, parsers and Markdown pipeline of the site itself, so
 * "valid" means the same thing here and in the build. Exit code 1 means at least one error.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { basename, join, relative, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { mdxToMdast } from 'satteri';
import { LineCounter, parseDocument } from 'yaml';
import { inlineSvg } from '../src/layouts/inline-svg.ts';
import { renderMath } from '../src/layouts/mdx-plugins.ts';
import { EXERCISE_NAME, parseExercise } from '../src/lib/exercise.ts';
import { FRAMEWORKS, outputProblem, parseRegions } from '../src/lib/labs.ts';
import { answerKey } from '../src/lib/quiz/grade.ts';
import { plainText as questionText, richText } from '../src/lib/quiz/rich-text.ts';
import {
  assignmentSchema, factsSchema, gameMetaSchema, glossarySchema, LESSON_ID, lessonSchema, quizSchema,
} from '../src/lib/schemas.ts';

const TOOL_ROOT = fileURLToPath(new URL('..', import.meta.url));

/* ---------- The rules, as data ---------- */

/**
 * The components of docs/CONTRACT.md. A list means "one of these". `body` says whether text goes
 * between the tags. `inline` components may stand inside a sentence; the others need their own line.
 *
 * @type {Record<string, { props: Record<string, { required?: boolean, oneOf?: readonly string[] }>, body: 'none' | 'required' | 'optional', inline?: boolean }>}
 */
export const COMPONENTS = {
  LabCode: { props: { region: { required: true }, id: {}, only: { oneOf: FRAMEWORKS } }, body: 'none' },
  LabOutput: { props: { region: { required: true }, id: {}, only: { oneOf: FRAMEWORKS } }, body: 'none' },
  PyRunner: { props: { exercise: { required: true }, id: {} }, body: 'none' },
  QuickCheck: { props: { id: { required: true } }, body: 'none' },
  Game: { props: { slug: { required: true } }, body: 'none' },
  Fact: { props: { id: { required: true } }, body: 'none' },
  Term: { props: { id: { required: true } }, body: 'optional', inline: true },
  Figure: { props: { name: { required: true }, alt: { required: true }, caption: {}, id: {} }, body: 'none' },
  Callout: { props: { type: { oneOf: ['tip', 'pitfall', 'math', 'history', 'debug'] }, title: {} }, body: 'required' },
  KeyIdea: { props: {}, body: 'required' },
  Steps: { props: {}, body: 'required' },
  Details: { props: { summary: { required: true } }, body: 'required' },
};

/** Plain HTML that Markdown has no syntax for. Everything else is a component's job. */
const INLINE_HTML = new Set(['abbr', 'br', 'code', 'em', 'kbd', 'strong', 'sub', 'sup']);

/** Languages a fenced block may use. Python is missing on purpose: it comes from files that ran. */
const FENCE_LANGUAGES = new Set(['text', 'bash', 'sh', 'shell', 'console', 'powershell', 'json', 'yaml', 'toml', 'ini', 'diff']);
const PYTHON = [
  /^\s*(?:import [\w.]+(?: as \w+)?(?:, *[\w.]+)*|from [\w.]+ import .+)\s*$/m,
  /^\s*(?:async )?def \w+\(.*\)(?: *->.*)?:\s*(?:#.*)?$/m,
  /^\s*class \w+(?:\(.*\))?:\s*(?:#.*)?$/m,
  /^\s*(?:>>> |print\(|[\w.]+ *= *(?:torch|tf|keras|np|nn|plt|F)\.\w+)/m,
];
/** Error messages quote Python, and quoting an error message is fine. */
const TRACEBACK = /^Traceback \(most recent call last\):|^\w*(?:Error|Exception|Warning): /m;

/** The Voice section of the contract. "Just-in-time" compilation and "easy examples" are terms. */
const BANNED = [
  { pattern: /\bsimply\b/gi, why: 'leave it out' },
  { pattern: /\bjust\b(?![- ]in[- ]time\b)/gi, why: 'leave it out, or say "only"' },
  { pattern: /\bobviously\b/gi, why: 'leave it out' },
  { pattern: /\beas(?:y|ily)\b(?! (?:examples?|negatives?|positives?|samples?)\b)/gi, why: 'say what makes it so' },
  {
    pattern: /\b(?:amazing(?:ly)?|awesome|incredibl[ey]|revolutionary|game[- ]chang(?:er|ing)|mind-blowing|jaw-dropping|cutting-edge|effortless(?:ly)?|seamless(?:ly)?|blazing(?:ly)?|insanely|supercharged?|unleash(?:ed|es)?)\b/gi,
    why: 'the voice rules leave out hype',
  },
  { pattern: /\b(?:TODO|FIXME|TBD|XXX|lorem ipsum)\b/g, why: 'finish it' },
  { pattern: /\p{Emoji_Presentation}/gu, why: 'the site uses no emoji' },
];

/** Units of the viewBox. The page shows a diagram at 7/8 of its drawn size or more, and 16 * 7/8 is 14 px. */
const SVG_MIN_TEXT = 16;
const SVG_MIN_INDEX = 11;
/** "About 720 wide": a wider drawing scrolls sideways, even on a large screen. A phone version is about 340 wide. */
const SVG_WIDTH = { least: 480, most: 800, about: 720 };
const SVG_PHONE_WIDTH = { least: 300, most: 360, about: 340 };
/** Pixels, for the games. */
const MIN_TEXT = 14;
/** 1rem on this site: `html { font-size: 1.0625rem }` in src/styles/base.css. */
const REM = 17;

/** Code that would load data or weights from the internet. Seen without comments and texts, so naming one in a sentence is fine. */
const DOWNLOADS = [
  { pattern: /\bfetch_\w+/g, instead: 'data' },
  { pattern: /\b(?:torchvision|torchaudio|torchtext|keras)\.datasets\b/g, instead: 'data' },
  { pattern: /\bfrom\s+(?:torchvision|torchaudio|torchtext|(?:tensorflow\.)?keras)\s+import\s+(?:\([^)]*|[^\n]*)\bdatasets\b/g, instead: 'data' },
  { pattern: /^[ \t]*(?:import|from)\s+(?:tensorflow_datasets|datasets|gdown|wget|pooch|kaggle|kagglehub|huggingface_hub)\b/gm, instead: 'data' },
  { pattern: /\b(?:get_file|urlretrieve|download_url|download_and_extract_archive|load_dataset)(?=\s*\()/g, instead: 'data' },
  { pattern: /\b\w+_Weights\b/g, instead: 'weights' },
  { pattern: /\btorch\.hub\b|\b(?:from_pretrained|from_preset|load_state_dict_from_url|decode_predictions)(?=\s*\()/g, instead: 'weights' },
  { pattern: /^[ \t]*(?:import|from)\s+(?:tensorflow_hub|keras_hub|transformers|timm)\b/gm, instead: 'weights' },
];
const INSTEAD = {
  data: 'Make the data in the code, or use a set that comes with scikit-learn, such as load_digits.',
  weights: 'Use weights=None, and pretrain a small network in the lab instead.',
};

/** Phrases that point at a place in a list of options. The page shuffles the options for every reader. */
const PLACES = [
  /\b(?:all|none|any|both|some|neither|either|one|most)(?: \w+)? of the (?:above|other (?:options|answers|choices))\b/i,
  /\b(?:options?|answers?|choices?) (?:above|below)\b|\b(?:above|previous|preceding) (?:options?|answers?|choices?)\b/i,
  /\bthe (?:first|second|third|fourth|fifth|last|top|bottom) (?:two |three )?(?:option|answer|choice)s?\b/i,
  /\b[Oo]ptions? (?:[A-F]|[1-6])\b|\b(?:[Aa]nswer|[Cc]hoice)s? [A-F]\b/,
  /\b(?:[Bb]oth|[Ee]ither|[Nn]either|[Oo]nly) [A-F] (?:and|or|nor|&) [A-F]\b/,
];
/** The same, when it is the whole option. */
const PLACE_ONLY = /^(?:(?:all|none|both|any|either|neither) of (?:these|them|those|the (?:options|answers|choices|others))|[A-F](?:(?:, ?|(?:, ?| )(?:and|or|&) )[A-F])+)\.?$/i;

/** A question that asks for a number of per cent, and one that only talks about some. */
const ASKS_PERCENT = /\b(?:as|in|what|which|how many) (?:an? )?(?:percentages?|per ?cent\b|%)|\bwhat (?:is|was) the percentage\b/i;
const NAMES_PERCENT = /\b(?:percentages?|per ?cent)\b/i;

/** Every colour that CSS knows by name. */
const COLOUR_NAMES = new Set(`aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue blueviolet brown burlywood cadetblue chartreuse
  chocolate coral cornflowerblue cornsilk crimson cyan darkblue darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki darkmagenta darkolivegreen
  darkorange darkorchid darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink deepskyblue dimgray
  dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite gold goldenrod gray green greenyellow grey honeydew hotpink indianred
  indigo ivory khaki lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan lightgoldenrodyellow lightgray lightgreen lightgrey
  lightpink lightsalmon lightseagreen lightskyblue lightslategray lightslategrey lightsteelblue lightyellow lime limegreen linen magenta maroon
  mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue
  mintcream mistyrose moccasin navajowhite navy oldlace olive olivedrab orange orangered orchid palegoldenrod palegreen paleturquoise palevioletred
  papayawhip peachpuff peru pink plum powderblue purple rebeccapurple red rosybrown royalblue saddlebrown salmon sandybrown seagreen seashell sienna silver
  skyblue slateblue slategray slategrey snow springgreen steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow yellowgreen`.split(/\s+/));

/* ---------- Small helpers ---------- */

/**
 * @typedef {{ file: string, line: number, level: 'error' | 'warning', message: string }} Problem
 * @typedef {(line: number, message: string, level?: 'error' | 'warning') => void} Tell
 */

const list = (/** @type {Iterable<string>} */ items) => [...items].join(', ') || 'none';
const errorText = (/** @type {unknown} */ error) => (error instanceof Error ? error.message : String(error));

/** "Did you mean" for ids: the closest name, if it is close. */
export function closest(/** @type {string} */ name, /** @type {Iterable<string>} */ names) {
  let best = '';
  let least = Math.max(2, Math.floor(name.length / 3)) + 1;
  for (const candidate of names) {
    let row = Array.from({ length: candidate.length + 1 }, (_, i) => i);
    for (let i = 1; i <= name.length; i++) {
      const next = [i];
      for (let j = 1; j <= candidate.length; j++) {
        next[j] = Math.min(next[j - 1] + 1, row[j] + 1, row[j - 1] + (name[i - 1] === candidate[j - 1] ? 0 : 1));
      }
      row = next;
    }
    if (row[candidate.length] < least) [best, least] = [candidate, row[candidate.length]];
  }
  return best;
}

const unknown = (/** @type {string} */ name, /** @type {Iterable<string>} */ choices) => {
  const names = [...choices]; // an iterator, such as map.keys(), can be read only once
  const guess = closest(name, names);
  return guess ? `Did you mean "${guess}"?` : `There is: ${list(names)}.`;
};

/** The same text with every character replaced, except line breaks, so that offsets and line numbers stay true. */
const blank = (/** @type {string} */ text, filler = ' ') => text.replace(/[^\n]/g, filler);

/** The same text with code and math blanked out. */
const proseOnly = (/** @type {string} */ text, filler = ' ') =>
  text.replace(/(`+)[\s\S]+?\1|\$\$[\s\S]+?\$\$|\$(?=\S)[^$\n]+?(?<=\S)\$(?!\d)/g, (code) => blank(code, filler));

const lineAt = (/** @type {string} */ text, /** @type {number} */ index) => text.slice(0, index).split('\n').length;

/** Reports words the contract bans. `line` is the line the text starts on. */
export function checkVoice(/** @type {string} */ text, /** @type {number} */ line, /** @type {Tell} */ tell) {
  for (const { pattern, why } of BANNED) {
    for (const match of text.matchAll(pattern)) {
      tell(line + lineAt(text, match.index) - 1, `"${match[0]}" does not fit the voice rules: ${why}.`);
    }
  }
}

/* ---------- JSON and YAML with line numbers ---------- */

/**
 * Parses JSON or YAML and remembers where every value stands.
 * @returns {{ data: any, lineOf: (path: PropertyKey[]) => number }}
 */
function parseWithLines(/** @type {string} */ text, /** @type {'json' | 'yaml'} */ kind) {
  if (kind === 'json') JSON.parse(text); // YAML forgives what JSON does not, such as trailing commas.
  const lines = new LineCounter();
  const doc = parseDocument(text, { lineCounter: lines, prettyErrors: false });
  if (doc.errors[0]) {
    const { line } = lines.linePos(doc.errors[0].pos[0]);
    throw Object.assign(new Error(doc.errors[0].message), { line });
  }
  /** The closest line known for a path: a missing key is reported at the object that lacks it. */
  const lineOf = (/** @type {PropertyKey[]} */ path) => {
    for (let depth = path.length; depth >= 0; depth--) {
      const node = /** @type {any} */ (depth ? doc.getIn(path.slice(0, depth), true) : doc.contents);
      if (node?.range) return lines.linePos(node.range[0]).line;
    }
    return 1;
  };
  return { data: doc.toJS(), lineOf };
}

/** A JSON syntax error in one short sentence, with its line. V8 names a position or quotes the text around the mistake. */
function explainJsonError(/** @type {string} */ text, /** @type {string} */ message) {
  const position = / in JSON at position (\d+)[\s\S]*$/.exec(message);
  const quote = /, (\.\.\.)?"([\s\S]*)"(?:\.\.\.)? is not valid JSON$/.exec(message);
  // The quotation starts ten characters before the mistake, or at the start of the file.
  const index = position ? Number(position[1]) : quote ? Math.max(0, text.indexOf(quote[2])) + (quote[1] ? 10 : 0) : 0;
  return { line: lineAt(text, index), reason: message.replace((position ?? quote)?.[0] ?? '', '') };
}

/** Calls `visit` for every string in a JSON value. Skips what the reader never sees, and names of other people's work. */
function eachText(/** @type {any} */ value, /** @type {(text: string, path: PropertyKey[]) => void} */ visit, /** @type {PropertyKey[]} */ path = []) {
  if (typeof value === 'string') visit(value, path);
  else if (value && typeof value === 'object') {
    for (const [key, child] of Object.entries(value)) {
      if (!Array.isArray(value) && ['id', 'lesson', 'slug', 'type', 'difficulty', 'verify', 'code', 'source', 'sources', 'url', 'prerequisites', 'game'].includes(key)) continue;
      eachText(child, visit, [...path, Array.isArray(value) ? Number(key) : key]);
    }
  }
}

/**
 * Keys that the schema dropped, which is what happens to a misspelt optional key.
 * @returns {Generator<PropertyKey[], void, undefined>}
 */
function* droppedKeys(/** @type {any} */ input, /** @type {any} */ output, /** @type {PropertyKey[]} */ path = []) {
  if (!input || !output || typeof input !== 'object' || typeof output !== 'object') return;
  for (const key of Object.keys(input)) {
    if (!(key in output)) yield [...path, key];
    else yield* droppedKeys(input[key], output[key], [...path, Array.isArray(input) ? Number(key) : key]);
  }
}

/* ---------- SVG ---------- */

/**
 * @typedef {{ name: string, line: number, attributes: Record<string, string>, children: Element[], parent: Element | null, text: string }} Element
 */

/** A strict little XML reader: enough for a diagram file, and it knows its line numbers. */
export function parseXml(/** @type {string} */ source) {
  /** @type {Element} */
  const root = { name: '#root', line: 1, attributes: {}, children: [], parent: null, text: '' };
  let open = root;
  const fail = (/** @type {number} */ index, /** @type {string} */ message) => {
    throw Object.assign(new Error(message), { line: lineAt(source, index) });
  };
  const token = /<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!DOCTYPE[^>]*>|<!\[CDATA\[([\s\S]*?)\]\]>|<\/([\w:.-]+)\s*>|<([\w:.-]+)((?:\s+[\w:.-]+\s*=\s*(?:"[^"]*"|'[^']*'))*)\s*(\/?)>|([^<]+)|</g;
  for (const match of source.matchAll(token)) {
    const [whole, cdata, close, name, attributes, selfClosing, text] = match;
    if (text !== undefined || cdata !== undefined) open.text += text ?? cdata;
    else if (close) {
      if (open.name !== close) fail(match.index, `</${close}> closes nothing; the open element is <${open.name}>.`);
      open = /** @type {Element} */ (open.parent);
    } else if (name) {
      /** @type {Element} */
      const element = { name, line: lineAt(source, match.index), attributes: {}, children: [], parent: open, text: '' };
      for (const [, key, double, single] of attributes.matchAll(/([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g)) {
        if (key in element.attributes) fail(match.index, `<${name}> has two "${key}" attributes.`);
        element.attributes[key] = double ?? single;
      }
      open.children.push(element);
      open.text += '\uFFFC'; // keeps words on both sides of a child apart
      if (!selfClosing) open = element;
    } else if (whole === '<') fail(match.index, 'there is a "<" that does not start a tag. Write &lt; in text, and quote every attribute.');
  }
  if (open !== root) fail(source.length, `<${open.name}> from line ${open.line} is never closed.`);
  return root;
}

const PAINT = new Set(['fill', 'stroke', 'color', 'stop-color', 'flood-color', 'lighting-color', 'background', 'background-color', 'border-color', 'outline-color']);
const PAINT_WORDS = new Set(['none', 'currentcolor', 'inherit', 'transparent', 'context-fill', 'context-stroke', 'unset', 'in', 'srgb', 'oklab', 'oklch']);

/** What is wrong with a CSS value as a colour, or null. Colours come from tokens.css or the text around the drawing. */
export function colourProblem(/** @type {string} */ property, /** @type {string} */ value, /** @type {Set<string>} */ tokens, anyWord = true) {
  const bare = value.replace(/url\([^)]*\)/g, ' ').replace(/!important/g, ' ');
  const literal = /#[0-9a-f]{3,8}\b|\b(?:rgba?|hsla?|hwb|lab|lch)\([^)]*\)|\bokl(?:ab|ch)\([^)]*\)/i.exec(bare);
  if (literal) return `the colour ${literal[0]} is hard-coded. Use a token, such as var(--ink)`;
  for (const [, name] of bare.matchAll(/var\(\s*(--[\w-]+)/g)) {
    if (!tokens.has(name)) return `${name} is not defined in src/styles/tokens.css`;
  }
  if (!anyWord || !PAINT.has(property)) return null;
  for (const [word] of bare.replace(/--[\w-]+/g, ' ').replace(/\b(?:var|color-mix|light-dark)\(/g, ' ').matchAll(/[a-z][a-z-]*/gi)) {
    if (!PAINT_WORDS.has(word.toLowerCase())) return `the colour "${word}" is hard-coded. Use a token, such as var(--ink)`;
  }
  return null;
}

const declarations = (/** @type {string} */ css) =>
  [...css.matchAll(/(--[\w-]+|[a-z-]+)\s*:\s*([^;{}]+)/gi)].map(([, property, value]) => /** @type {const} */ ([property.toLowerCase(), value.trim()]));

/**
 * The rules of a style sheet, nested ones included. `conditional` ones stand inside @media, @keyframes and the like.
 * @typedef {{ selectors: string[], body: { property: string, value: string, line: number }[], conditional: boolean, nested: boolean, at: boolean, line: number }} Rule
 * @returns {Rule[]}
 */
function parseCss(/** @type {string} */ css) {
  const plain = css.replace(/\/\*[\s\S]*?\*\//g, (comment) => blank(comment)).replace(/"[^"\n]*"|'[^'\n]*'/g, (text) => text.replace(/[{};]/g, ' '));
  /** @type {Rule[]} */
  const rules = [];
  /** @type {Rule[]} */
  const open = [];
  let start = 0;
  for (const mark of plain.matchAll(/[{};]/g)) {
    const text = plain.slice(start, mark.index);
    const line = lineAt(plain, start + text.length - text.trimStart().length);
    start = mark.index + 1;
    if (mark[0] === '{') {
      const at = text.trim().startsWith('@');
      /** @type {Rule} */
      const rule = { selectors: at ? [text.trim()] : text.split(/,(?![^(]*\))/).map((part) => part.trim()), body: [], conditional: open.some((outer) => outer.at), nested: open.some((outer) => !outer.at), at, line };
      open.push(rule);
      rules.push(rule);
      continue;
    }
    const [, property, value] = /^\s*(--[\w-]+|[a-z-]+)\s*:\s*([\s\S]*\S)\s*$/i.exec(text) ?? [];
    if (property) open.at(-1)?.body.push({ property: property.toLowerCase(), value, line });
    if (mark[0] === '}') open.pop();
  }
  return rules;
}

/** Type, class, id and * selectors, joined by a space or ">". Anything cleverer never matches. */
function matches(/** @type {Element} */ element, /** @type {string} */ selector) {
  const parts = selector.replace(/\s*>\s*/g, ' > ').split(/\s+/);
  const one = (/** @type {Element} */ node, /** @type {string} */ part) => {
    if (!/^(?:\*|[\w-]+)?(?:[.#][\w-]+)*$/.test(part)) return false;
    const type = /^[\w-]+/.exec(part)?.[0];
    const classes = (node.attributes.class ?? '').split(/\s+/);
    return (!type || type === node.name)
      && [...part.matchAll(/\.([\w-]+)/g)].every(([, name]) => classes.includes(name))
      && [...part.matchAll(/#([\w-]+)/g)].every(([, id]) => id === node.attributes.id);
  };
  const from = (/** @type {Element | null} */ node, /** @type {number} */ index) => {
    if (!node || !one(node, parts[index])) return false;
    if (index === 0) return true;
    if (parts[index - 1] === '>') return from(node.parent, index - 2);
    for (let up = node.parent; up; up = up.parent) if (from(up, index - 1)) return true;
    return false;
  };
  return from(element, parts.length - 1);
}

const weight = (/** @type {string} */ selector) =>
  (selector.match(/#/g)?.length ?? 0) * 100 + (selector.match(/\./g)?.length ?? 0) * 10 + (selector.match(/(?:^|[\s>])[a-z]/gi)?.length ?? 0);

/** Checks one diagram file. Everything found is reported through `tell`. `phone` says that it is the version for narrow screens. */
export function checkSvg(/** @type {string} */ source, /** @type {Set<string>} */ tokens, /** @type {Tell} */ tell, phone = false) {
  let root;
  try {
    root = parseXml(source);
    inlineSvg(source, 'check', 'check', 'x'); // the site's own rules: one <svg>, a viewBox, no scripts
  } catch (error) {
    const line = /** @type {any} */ (error).line;
    return tell(line ?? 1, errorText(error).replace(/^x: /, ''));
  }
  /** @type {Element[]} */
  const all = [];
  const collect = (/** @type {Element} */ element) => { for (const child of element.children) { all.push(child); collect(child); } };
  collect(root);

  const known = new Set(tokens);
  const styles = all.filter((element) => element.name === 'style');
  const rules = styles.flatMap((style) => parseCss(style.text).map((rule) => ({ ...rule, offset: style.line - 1 })));
  for (const { property } of rules.flatMap((rule) => rule.body)) if (property.startsWith('--')) known.add(property);
  for (const [property] of all.flatMap((element) => declarations(element.attributes.style ?? ''))) if (property.startsWith('--')) known.add(property);
  for (const { selectors, body, offset } of rules) {
    for (const { property, value, line } of body) {
      const problem = colourProblem(property, value, known);
      if (problem) tell(offset + line, `${selectors.join(', ')} { ${property} }: ${problem}.`);
    }
  }
  const width = Number(/** @type {string} */ (all[0].attributes.viewBox).trim().split(/[\s,]+/)[2]);
  const fit = phone ? SVG_PHONE_WIDTH : SVG_WIDTH;
  if (width > fit.most) tell(all[0].line, `the viewBox is ${width} wide, so the diagram ${phone ? 'gets too small to read on a phone' : 'scrolls sideways on every screen'}. Draw it about ${fit.about} wide.`);
  else if (width < fit.least) tell(all[0].line, `the viewBox is ${width} wide. ${phone ? 'Phone versions' : 'Diagrams'} are about ${fit.about} wide, so that their labels look alike.`, 'warning');

  const own = (/** @type {Element} */ element, /** @type {string} */ property) => {
    const inline = declarations(element.attributes.style ?? '').filter(([name]) => name === property).at(-1)?.[1];
    if (inline) return inline;
    let best = -1;
    let value = element.attributes[property];
    for (const rule of rules) {
      if (rule.conditional || rule.at) continue;
      const found = rule.body.filter(({ property: name }) => name === property || (property === 'font-size' && name === 'font')).at(-1);
      if (!found) continue;
      for (const selector of rule.selectors) {
        if (weight(selector) < best || !matches(element, selector)) continue;
        const size = found.property === 'font' ? /([\d.]+(?:px|rem|em|%))/.exec(found.value)?.[1] : found.value;
        if (size) [best, value] = [weight(selector), size];
      }
    }
    return value;
  };
  const inherited = (/** @type {Element | null} */ element, /** @type {string} */ property) => {
    for (let node = element; node && node.name !== '#root'; node = node.parent) {
      const value = own(node, property);
      if (value && value !== 'inherit') return value;
    }
    return undefined;
  };
  /** @returns {number | null} the size in viewBox units, or null when it cannot be worked out */
  const fontSize = (/** @type {Element | null} */ element) => {
    if (!element || element.name === '#root') return REM;
    const value = own(element, 'font-size');
    if (!value || value === 'inherit') return fontSize(element.parent);
    const [, number, unit] = /^([\d.]+)(px|rem|em|%)?$/.exec(value.trim()) ?? [];
    if (!number) return null;
    if (unit === 'rem') return Number(number) * REM;
    if (unit === 'em' || unit === '%') {
      const parent = fontSize(element.parent);
      return parent === null ? null : (parent * Number(number)) / (unit === '%' ? 100 : 1);
    }
    return Number(number);
  };
  const scale = (/** @type {Element | null} */ element) => {
    let factor = 1;
    for (let node = element; node; node = node.parent) {
      for (const [, x, y] of (node.attributes.transform ?? '').matchAll(/scale\(\s*(-?[\d.]+)(?:[\s,]+(-?[\d.]+))?/g)) factor *= Math.abs(Number(y ?? x));
    }
    return factor;
  };
  const within = (/** @type {Element} */ element, /** @type {string[]} */ names) => {
    for (let node = element.parent; node; node = node.parent) if (names.includes(node.name)) return true;
    return false;
  };

  for (const element of all) {
    const { name, line, attributes } = element;
    const animation = name.startsWith('animate') || name === 'set';
    for (const [property, value] of [...Object.entries(attributes), ...declarations(attributes.style ?? '')]) {
      if (property === 'style' || property === 'id' || property.endsWith('href') || (animation && property === 'fill')) continue;
      const problem = colourProblem(property, value, known);
      if (problem) tell(line, `<${name}> ${property}: ${problem}.`);
      if (property === 'font-family' && !/^var\(--font-/.test(value)) tell(line, `<${name}> font-family: use var(--font-body), var(--font-head) or var(--font-code), or leave it out.`);
    }
    const link = attributes.href ?? attributes['xlink:href'];
    if (link && name !== 'a' && !link.startsWith('#')) tell(line, `<${name}> loads "${link.slice(0, 40)}" from outside the file. Draw it instead.`);

    const isText = name === 'text' || name === 'tspan' || name === 'textPath';
    if (isText && /[^\s\uFFFC]/.test(element.text)) {
      const size = fontSize(element);
      const shown = size === null ? null : Math.round(size * scale(element) * 100) / 100;
      const words = element.text.replace(/\uFFFC/g, ' ').trim().slice(0, 30);
      // The 1 of w₁ may be smaller than the w, as in any formula.
      const index = name === 'tspan' && words.length <= 4 && (attributes.dy || attributes['baseline-shift']);
      const least = index ? SVG_MIN_INDEX : SVG_MIN_TEXT;
      if (shown !== null && shown < least) tell(line, `the text "${words}" is ${shown} units high. The smallest is ${least}${index ? ' for an index' : ''}.`);
      checkVoice(element.text, line, tell);
    }
    const drawn = isText || ['path', 'rect', 'circle', 'ellipse', 'polygon', 'polyline'].includes(name);
    if (drawn && !inherited(element, 'fill') && !within(element, ['clipPath', 'mask', 'defs', 'symbol'])) {
      tell(line, `<${name}> has no fill, so it is black in both themes. Set fill="none" or a token.`);
    }
  }
}

/* ---------- Python ---------- */

/** Python with its comments and the insides of its texts blanked out. */
const pythonCode = (/** @type {string} */ source) =>
  source.replace(/#[^\n]*|("""|''')[\s\S]*?\1|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/g, (text) => blank(text));

/** Reports code that would download data or pretrained weights, once for each line. */
export function checkDownloads(/** @type {string} */ source, /** @type {Tell} */ tell) {
  const code = pythonCode(source);
  /** @type {Map<number, string>} */
  const found = new Map();
  const note = (/** @type {number} */ index, /** @type {string} */ what, /** @type {'data' | 'weights'} */ instead) => {
    const line = lineAt(source, index);
    if (!found.has(line)) found.set(line, `${what.trim().replace(/\s+/g, ' ')} downloads ${instead}, and nothing in the course may. ${INSTEAD[instead]}`);
  };
  for (const { pattern, instead } of DOWNLOADS) {
    for (const match of code.matchAll(pattern)) note(match.index + match[0].search(/\S/), match[0], /** @type {'data' | 'weights'} */ (instead));
  }
  // Models by name: weights="DEFAULT" in torchvision; in keras.applications the weights come along unless you refuse them.
  for (const match of source.matchAll(/\bweights\s*=\s*(["'])(?:DEFAULT|imagenet|IMAGENET\w*|noisy-student)\1|\bpretrained\s*=\s*True\b/g)) {
    if (/\w/.test(code[match.index])) note(match.index, match[0], 'weights');
  }
  const imported = [...code.matchAll(/\bfrom\s+[\w.]*\bapplications(?:\.\w+)?\s+import\s+(\([^)]*\)|[^\n]*)/g)].flatMap(([, names]) => names.match(/\b[A-Z]\w+/g) ?? []);
  const model = new RegExp(`\\bapplications\\.(?:\\w+\\.)?[A-Z]\\w*(?=\\s*\\()${imported.length ? `|(?<![\\w.])(?:${imported.join('|')})(?=\\s*\\()` : ''}`, 'g');
  for (const match of code.matchAll(model)) {
    const start = code.indexOf('(', match.index);
    let depth = 0;
    let end = start;
    do depth += code[end] === '(' ? 1 : code[end] === ')' ? -1 : 0; while (depth > 0 && ++end < code.length);
    if (!/\bweights\s*=\s*None\b/.test(code.slice(start, end))) note(match.index, `${match[0]}(...) without weights=None`, 'weights');
  }
  // A lab may talk to a server that it started itself.
  if (!/\b(?:localhost|127\.0\.0\.1)\b/.test(source)) {
    for (const match of code.matchAll(/\b(?:urlopen|(?:requests|httpx)\.(?:get|post|stream))(?=\s*\()/g)) note(match.index, match[0], 'data');
  }
  for (const [line, message] of found) tell(line, message);
}

/* ---------- Questions ---------- */

/** Markup that a question does not know, and so would show as typed: emphasis, links and HTML tags. */
export function strayMarkup(/** @type {string} */ text) {
  // Code and math count as a letter, because **`x`** is bold text as well.
  const bare = proseOnly(text, 'x');
  const match = /\*\*(?=\S)[^*]*?\S\*\*|(?<![\w*])\*(?=[^\s*])[^*\n]*[^\s*]\*(?![\w*])|\[[^\]]+\]\((?:https?:|\/)[^)]+\)|<\/?(?:a|b|br|code|em|i|li|p|strong|sub|sup|ul)\b[^>]*>/.exec(bare);
  return match ? text.slice(match.index, match.index + match[0].length) : null;
}

/** The first words that only make sense while the options stand in the order in which they were written, or null. */
export function pointsAtPlace(/** @type {string} */ text, wholeOption = false) {
  const prose = proseOnly(text);
  return (wholeOption && PLACE_ONLY.test(prose.trim()) ? prose.trim() : null) ?? PLACES.map((pattern) => pattern.exec(prose)?.[0]).find(Boolean) ?? null;
}

/** How much longer the right option is than the longest wrong one, in characters as the reader sees them. */
function lead(/** @type {{ options: { text: string, correct: boolean }[] }} */ question) {
  const longest = (/** @type {boolean} */ correct) => Math.max(...question.options.filter((option) => option.correct === correct).map((option) => questionText(option.text).length));
  return { right: longest(true), wrong: longest(false) };
}

/* ---------- Games ---------- */

const ANIMATE = 'Animate with api.loop, or the game does not pause.';
/** @type {Record<string, string>} */
const GAME_GLOBALS = { requestAnimationFrame: ANIMATE, cancelAnimationFrame: ANIMATE, setInterval: ANIMATE, clearInterval: ANIMATE };
/** What a file without a page cannot have. */
const PAGE_GLOBALS = new Set(['document', 'window', 'localStorage', 'sessionStorage', 'HTMLElement', 'HTMLCanvasElement', 'CanvasRenderingContext2D']);
/** Properties that take a colour: canvas, element.style, and names given to setAttribute() or setProperty(). */
const PAINTED = /^(?:(?:fill|stroke)(?:Style)?|(?:shadow|background|border|outline|text|stop|caret|accent)?-?color|background)$/i;

/** Hard-coded colours in a piece of HTML, SVG or CSS inside a script. `whole` says that the text is itself a colour value. */
function colourInText(/** @type {string} */ text, whole = false) {
  if (whole && COLOUR_NAMES.has(text.trim().toLowerCase())) return text.trim();
  const hex = '#(?:[0-9a-f]{8}|[0-9a-f]{6}|[0-9a-f]{3,4})(?![\\w-])';
  return new RegExp(`^\\s*(${hex})\\s*$`, 'i').exec(text)?.[1]
    ?? new RegExp(`(?<!href=["']|url\\(["']?)(?<=[:=,(]\\s*["']?)(${hex})`, 'i').exec(text)?.[1]
    ?? /\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch)\(\s*[\d.]/i.exec(text)?.[0].concat('...)')
    ?? [...text.matchAll(/\b(?:fill|stroke|color|stop-color|background(?:-color)?)\s*(?:=\s*["']|:)\s*([a-z]+)/gi)].map(([, word]) => word).find((word) => COLOUR_NAMES.has(word.toLowerCase()))
    ?? null;
}

/**
 * Checks one script of a game. The file is parsed, so comments and longer names that contain a banned one do not count.
 * @param {string} file only its name matters: logic.ts has stricter rules, and view.ts must export mount()
 * @param {string} source
 * @param {Set<string>} tokens
 * @param {Tell} tell
 */
export async function checkGameScript(file, source, tokens, tell) {
  const { parseSync } = await import('vite');
  const { program, errors } = parseSync(file, source);
  const at = (/** @type {number} */ index) => lineAt(source, index);
  if (errors.length) return tell(at(/** @type {any} */ (errors[0]).labels?.[0]?.start ?? 0), `does not parse: ${errors[0].message}.`);
  const pure = basename(file) === 'logic.ts';

  /** Names the file gives to its own things, such as a parameter called "window". */
  const mine = new Set();
  /** @type {(node: any, visit: (node: any, parents: any[], key: string) => void, parents?: any[], key?: string) => void} */
  const walk = (node, visit, parents = [], key = '') => {
    if (Array.isArray(node)) { for (const child of node) walk(child, visit, parents, key); return; }
    if (!node || typeof node !== 'object' || typeof node.type !== 'string') return;
    visit(node, parents, key);
    for (const [name, child] of Object.entries(node)) if (child && typeof child === 'object') walk(child, visit, [...parents, node], name);
  };
  walk(program, (node, parents, key) => {
    if (node.type === 'Identifier' && (key === 'params' || key === 'id' || key === 'local' || parents.some((parent) => parent.type.endsWith('Pattern')))) mine.add(node.name);
  });

  let mounts = false;
  walk(program, (node, parents, key) => {
    const parent = parents.at(-1);
    if (node.type === 'ExportNamedDeclaration') {
      const names = [node.declaration?.id?.name, ...(node.declaration?.declarations ?? []).map((/** @type {any} */ one) => one.id.name), ...node.specifiers.map((/** @type {any} */ one) => one.exported.name)];
      mounts ||= names.includes('mount');
    }
    if (node.type === 'Identifier' && !mine.has(node.name)) {
      const property = (key === 'property' && !parent.computed) || (key === 'key' && !parent.computed && !parent.shorthand);
      const onGlobal = key === 'property' && ['window', 'globalThis', 'self'].includes(parent.object?.name);
      if (Object.hasOwn(GAME_GLOBALS, node.name) && (!property || onGlobal)) tell(at(node.start), `${node.name}: ${GAME_GLOBALS[node.name]}`);
      if (pure && PAGE_GLOBALS.has(node.name) && !property) tell(at(node.start), `${node.name}: logic.ts holds the rules and nothing of the page. Move this to view.ts.`);
    }
    if (node.type === 'MemberExpression' && node.object.name === 'Math' && node.property.name === 'random') tell(at(node.start), 'Math.random: use api.rng, so that ?seed=1 in the address repeats a game.');

    const text = node.type === 'TemplateElement' ? node.value.cooked : node.type === 'Literal' && typeof node.value === 'string' ? node.value : null;
    if (text === null) return;
    const line = (/** @type {number} */ index) => at(node.start) + lineAt(text, Math.max(0, index)) - 1;
    const call = parents.findLast((one) => one.type === 'CallExpression');
    const method = call?.callee.property?.name ?? call?.callee.name ?? '';
    const selector = /^(?:querySelector|querySelectorAll|closest|matches|getElementById|part)$/.test(method);
    // Where the text ends up: ctx.fillStyle = "red", or element.setAttribute("fill", "red").
    const target = parents.findLast((one) => one.type === 'AssignmentExpression')?.left.property?.name ?? '';
    const painted = PAINTED.test(target) || method === 'addColorStop' || (/^(?:setAttribute|setProperty)$/.test(method) && call.arguments[1] === node && PAINTED.test(call.arguments[0].value ?? ''));
    const colour = selector ? null : colourInText(text, painted);
    if (colour) tell(line(text.indexOf(colour.replace(/\.\.\.\)$/, ''))), `the colour ${colour} is hard-coded. Use a token: api.color('--ink') on a canvas, var(--ink) in HTML.`);
    for (const match of text.matchAll(/var\(\s*(--[\w-]+)/g)) if (!tokens.has(match[1])) tell(line(match.index), `${match[1]} is not defined in src/styles/tokens.css or in the game's style.css.`);
    const token = /^--[\w-]+$/.test(text) ? text : method === 'color' && call.arguments[0] === node ? `--${text}` : null;
    if (token && !tokens.has(token) && !/^(?:set|remove|getPropertyV)/.test(method)) tell(at(node.start), `there is no token ${token} in src/styles/tokens.css.${closest(token, tokens) && ` ${unknown(token, tokens)}`}`);
    const small = target === 'font' ? /(?:^|\s)([\d.]+)px\b/.exec(text) : null;
    if (small && Number(small[1]) < MIN_TEXT) tell(at(node.start), `text of ${small[1]} px on the canvas. The smallest is ${MIN_TEXT}.`);
    const emoji = /\p{Emoji_Presentation}/u.exec(text);
    if (emoji) tell(line(emoji.index), `"${emoji[0]}": the site uses no emoji.`);
  });
  if (basename(file) === 'view.ts' && !mounts) tell(1, 'the file does not export mount(root, api), so the game cannot start.');
}

/** Checks the style sheet of a game: only its own elements, only colours from tokens.css, no small text, nothing from elsewhere. */
export function checkGameStyle(/** @type {string} */ source, /** @type {string} */ scope, /** @type {Set<string>} */ tokens, /** @type {Tell} */ tell) {
  for (const { selectors, body, nested, conditional, at, line } of parseCss(source)) {
    const steps = selectors.every((selector) => /^(?:from|to|[\d.]+%)$/.test(selector));
    if (!at && !nested && !(conditional && steps)) {
      for (const selector of selectors) if (!new RegExp(`\\.${scope}(?![\\w-])`).test(selector)) tell(line, `"${selector}" also changes the rest of the page. Put it inside .${scope}.`);
    }
    for (const { property, value, line: here } of body) {
      const bare = value.replace(/url\([^)]*\)/g, ' ').replace(/--[\w-]+/g, ' ');
      const named = /^(?:--|color|fill|stroke|background|border|outline|.*-color$|.*-shadow$|text-decoration|column-rule)/.test(property) && bare.match(/[a-z][a-z-]*/gi)?.find((word) => COLOUR_NAMES.has(word.toLowerCase()));
      const problem = property.startsWith('mask') ? null : colourProblem(property, named ? '' : value, tokens, false);
      if (named) tell(here, `${property}: the colour "${named}" is hard-coded. Use a token, such as var(--ink).`);
      else if (problem) tell(here, `${property}: ${problem}.`);
      const [, number, unit] = (property === 'font-size' || property === 'font') && /(?:^|\s)([\d.]+)(px|rem)\b/.exec(value) || [];
      const pixels = Number(number) * (unit === 'rem' ? REM : 1);
      if (pixels < MIN_TEXT) tell(here, `${property}: ${number}${unit} is ${Math.round(pixels * 10) / 10} px. The smallest text is ${MIN_TEXT} px.`);
      if (/url\(\s*["']?(?:https?:)?\/\//.test(value)) tell(here, `${property}: a game loads nothing from other sites.`);
    }
  }
}

/* ---------- MDX ---------- */

/** The value of a JSX attribute when it is a plain literal; undefined for anything computed. */
function literal(/** @type {any} */ attribute) {
  if (attribute.value === null || attribute.value === undefined) return true;
  if (typeof attribute.value === 'string') return attribute.value;
  const code = String(attribute.value.value).trim();
  const quoted = /^(["'`])((?:(?!\1)[^\\$])*)\1$/.exec(code);
  if (quoted) return quoted[2];
  if (code === 'true' || code === 'false') return code === 'true';
  return undefined;
}

/** All text below a node, without code and math. */
const plainText = (/** @type {any} */ node) =>
  node.type === 'text' ? node.value : ['inlineCode', 'code', 'math', 'inlineMath'].includes(node.type) ? 'x' : (node.children ?? []).map(plainText).join('');

/**
 * One lesson or assignment, read once.
 * @typedef {{ name: string, line: number, props: Record<string, string>, node: any, parents: any[] }} Use
 * @typedef {{ kind: 'lessons' | 'assignments', id: string, file: string, data: any, lineOf: (path: PropertyKey[]) => number, body: string, tree: any, uses: Use[], links: { url: string, line: number }[] }} Doc
 */

/** @type {Promise<any> | undefined} */
let renderer;
/** The site's own MDX pipeline, taken from astro.config.mjs. Highlighting is left out: it finds no mistakes and costs a second. */
function mdxRenderer() {
  return (renderer ??= import(/* @vite-ignore */ pathToFileURL(join(TOOL_ROOT, 'astro.config.mjs')).href).then(({ default: config }) =>
    config.markdown.processor.createMdxRenderer(
      { syntaxHighlight: false, shikiConfig: {}, gfm: true, smartypants: true },
      { optimize: false, srcDir: pathToFileURL(join(TOOL_ROOT, 'src/')) },
    )));
}

/* ---------- The project ---------- */

/**
 * @param {{ root?: string, ids?: string[], allowMissingOutput?: boolean, complete?: boolean }} [options]
 * @returns {Promise<{ problems: Problem[], lessons: number, files: number }>}
 */
export async function validate({ root = process.cwd(), ids: asked = [], allowMissingOutput = process.env.HODL_ALLOW_MISSING_OUTPUT === '1', complete = process.env.HODL_COMPLETE === '1' } = {}) {
  /** @type {Problem[]} */
  const problems = [];
  const all = asked.length === 0;
  /** How bad it is that a part of the course is still missing: a lesson that others point at, or the phone version of a diagram. */
  const later = all && complete ? 'error' : 'warning';
  // "04" is enough, as in the Python tools.
  const lessonFiles = existsSync(join(root, 'src/content/lessons')) ? readdirSync(join(root, 'src/content/lessons')) : [];
  const ids = asked.map((id) => (/^\d{2}$/.test(id) && lessonFiles.find((name) => name.startsWith(`${id}-`))?.replace(/\.mdx$/, '')) || id);
  const wanted = (/** @type {string} */ id) => all || ids.includes(id);
  const read = new Set();
  const at = (/** @type {string} */ file) => join(root, file);
  const text = (/** @type {string} */ file) => { read.add(file); return readFileSync(at(file), 'utf8'); };
  const files = (/** @type {string} */ dir) => (existsSync(at(dir)) ? readdirSync(at(dir)).filter((name) => !name.startsWith('.')).sort() : []);
  /** @returns {Tell} */
  const teller = (/** @type {string} */ file) => (line, message, level = 'error') => {
    if (!problems.some((p) => p.file === file && p.line === line && p.message === message)) problems.push({ file, line, level, message });
  };
  const silent = () => {};

  const design = existsSync(at('src/styles/tokens.css')) ? root : TOOL_ROOT;
  const tokens = new Set([...readFileSync(join(design, 'src/styles/tokens.css'), 'utf8').matchAll(/(--[\w-]+)\s*:/g)].map((match) => match[1]));
  /** Ids that the page around a document uses itself, so no heading may turn into one of them. */
  const idsIn = (/** @type {string[]} */ parts) => new Set(parts.flatMap((part) =>
    [...readFileSync(join(TOOL_ROOT, `src/${part}.astro`), 'utf8').matchAll(/\sid="([\w-]+)"/g)].map((match) => match[1])));
  const pageIds = {
    lessons: idsIn(['layouts/Base', 'layouts/Lesson', 'components/Finish']),
    assignments: idsIn(['layouts/Base', 'pages/assignments/[...id]', 'components/StarterFiles', 'components/Finish']),
  };
  /** Ids that components give themselves, such as "key-idea", and "key-idea-2" for the second one on a page. */
  const componentIds = new Set(readdirSync(join(TOOL_ROOT, 'src/components'), { recursive: true, encoding: 'utf8' }).filter((name) => name.endsWith('.astro'))
    .flatMap((name) => [...readFileSync(join(TOOL_ROOT, 'src/components', name), 'utf8').matchAll(/\buniqueId\(Astro\.request, '([\w-]+)'\)/g)].map((match) => match[1])));
  const taken = (/** @type {Doc} */ doc, /** @type {string} */ slug) => pageIds[doc.kind].has(slug) || componentIds.has(slug.replace(/-\d+$/, ''));

  /** Checks data against a schema and reports in the reader's terms. */
  function checkSchema(/** @type {any} */ schema, /** @type {any} */ data, /** @type {(path: PropertyKey[]) => number} */ lineOf, /** @type {Tell} */ tell) {
    const result = schema.safeParse(data);
    if (!result.success) {
      for (const issue of result.error.issues) tell(lineOf(issue.path), `${issue.path.join('.') || 'the file'}: ${issue.message}.`.replace(/\.\.$/, '.'));
      return null;
    }
    for (const path of droppedKeys(data, result.data)) tell(lineOf(path), `"${path.join('.')}" is not in the schema, so nothing reads it.`, 'warning');
    return result.data;
  }

  /** @returns {{ data: any, lineOf: (path: PropertyKey[]) => number } | null} */
  function readJson(/** @type {string} */ file, /** @type {any} */ schema, /** @type {Tell} */ tell) {
    const source = text(file);
    let parsed;
    try {
      parsed = parseWithLines(source, 'json');
    } catch (error) {
      const { line, reason } = explainJsonError(source, errorText(error));
      tell(/** @type {any} */ (error).line ?? line, `not valid JSON: ${reason}.`);
      return null;
    }
    const data = checkSchema(schema, parsed.data, parsed.lineOf, tell);
    return data && { data, lineOf: parsed.lineOf };
  }

  /** The JSON files of one collection, by lesson id. */
  function collection(/** @type {string} */ dir, /** @type {any} */ schema) {
    /** @type {Map<string, { file: string, data: any, lineOf: (path: PropertyKey[]) => number }>} */
    const found = new Map();
    for (const name of files(`src/content/${dir}`)) {
      const file = `src/content/${dir}/${name}`;
      const id = name.replace(/\.json$/, '');
      const tell = wanted(id) ? teller(file) : silent;
      if (id === name || !LESSON_ID.test(id)) { tell(1, `"${name}" should be called <lesson id>.json.`); continue; }
      const entry = readJson(file, schema, tell);
      if (!entry) { found.set(id, { file, data: null, lineOf: () => 1 }); continue; }
      if (entry.data.lesson !== id) tell(entry.lineOf(['lesson']), `"lesson" says ${entry.data.lesson}, but the file is ${name}.`);
      found.set(id, { file, ...entry });
    }
    return found;
  }

  /** @returns {Map<string, Doc>} */
  function documents(/** @type {'lessons' | 'assignments'} */ kind, /** @type {any} */ schema) {
    const found = new Map();
    for (const name of files(`src/content/${kind}`)) {
      const file = `src/content/${kind}/${name}`;
      const id = name.replace(/\.mdx$/, '');
      const tell = wanted(id) ? teller(file) : silent;
      if (id === name || !LESSON_ID.test(id)) { tell(1, `"${name}" should be called <lesson id>.mdx, such as 04-gradient-descent.mdx.`); continue; }
      const source = text(file).replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n');
      const front = /^---\n([\s\S]*?)\n---[ \t]*(?:\n|$)/.exec(source);
      // The frontmatter becomes blank lines, so that every position in the body is a position in the file.
      const body = front ? front[0].replace(/[^\n]/g, '') + source.slice(front[0].length) : source;
      /** @type {Doc} */
      const doc = { kind, id, file, data: null, lineOf: () => 1, body, tree: null, uses: [], links: [] };
      found.set(id, doc);
      if (!front) tell(1, 'the file does not start with frontmatter between two "---" lines.');
      else {
        try {
          const { data, lineOf } = parseWithLines(front[1], 'yaml');
          doc.lineOf = (path) => lineOf(path) + 1;
          doc.data = checkSchema(schema, data, doc.lineOf, tell);
          if (doc.data && doc.data.id !== id) tell(doc.lineOf(['id']), `"id" says ${doc.data.id}, but the file is ${name}.`);
        } catch (error) {
          tell((/** @type {any} */ (error).line ?? 0) + 1, `the frontmatter is not valid YAML: ${errorText(error)}.`);
        }
      }
      try {
        doc.tree = mdxToMdast(body, { features: { math: true } });
      } catch (error) {
        const [, line, message] = /^(\d+):\d+: ([\s\S]*)$/.exec(errorText(error)) ?? [undefined, '1', errorText(error)];
        tell(Number(line), `MDX does not compile: ${message.replace(/ \(mdx[\w:-]*\)$/, '')}.`);
        continue;
      }
      const walk = (/** @type {any} */ node, /** @type {any[]} */ parents) => {
        const line = node.position?.start.line ?? 1;
        if (node.type.startsWith('mdxJsx') && node.name) {
          /** @type {Record<string, string>} */
          const props = {};
          for (const attribute of node.attributes) {
            const value = attribute.type === 'mdxJsxAttribute' ? literal(attribute) : undefined;
            if (typeof value === 'string') props[attribute.name] = value;
          }
          doc.uses.push({ name: node.name, line, props, node, parents });
        } else if (node.type === 'link' || node.type === 'definition' || node.type === 'image') doc.links.push({ url: node.url, line });
        for (const child of node.children ?? []) walk(child, [...parents, node]);
      };
      walk(doc.tree, []);
    }
    return found;
  }

  const lessons = documents('lessons', lessonSchema);
  const assignments = documents('assignments', assignmentSchema);
  const quizzes = collection('quizzes', quizSchema);
  const facts = collection('facts', factsSchema);
  const glossary = collection('glossary', glossarySchema);
  const docs = [...lessons.values(), ...assignments.values()];

  /* The syllabus: every id it names is a lesson that exists or will. */
  /** @type {Set<string>} */
  const planned = new Set();
  /** @type {Map<string, string>} the lesson each planned game belongs to */
  const plannedGames = new Map();
  const syllabus = 'src/data/curriculum.json';
  if (!existsSync(at(syllabus))) {
    if (all) teller(syllabus)(1, 'the syllabus does not exist. It decides which lessons the course has.');
  } else {
    const tell = all ? teller(syllabus) : silent;
    try {
      const { data, lineOf } = parseWithLines(text(syllabus), 'json');
      for (const { id, path, entry } of syllabusLessons(data)) {
        if (planned.has(id)) tell(lineOf(path), `the lesson ${id} is listed twice.`);
        planned.add(id);
        const game = typeof entry.game === 'string' ? entry.game : entry.game?.slug;
        if (game) plannedGames.set(game, id);
        const doc = lessons.get(id);
        if (!doc) tell(lineOf(path), `src/content/lessons/${id}.mdx is not written yet.`, later);
        else if (doc.data && wanted(id)) {
          if (typeof entry.part === 'string' && entry.part !== doc.data.part) teller(doc.file)(doc.lineOf(['part']), `the syllabus puts this lesson in the part "${entry.part}". Write that id; the page looks up the title.`);
          if (typeof entry.title === 'string' && entry.title !== doc.data.title) teller(doc.file)(doc.lineOf(['title']), `the syllabus calls this lesson "${entry.title}". Use the same title.`);
          if (Array.isArray(entry.prerequisites)) {
            const line = doc.lineOf(['prerequisites']);
            for (const needed of entry.prerequisites) {
              if (!doc.data.prerequisites.includes(needed)) teller(doc.file)(line, `the syllabus says that this lesson needs ${needed}. Add it to "prerequisites".${lessons.has(needed) ? '' : ' It is not written yet, and the page will say so.'}`, lessons.has(needed) ? 'error' : 'warning');
            }
            for (const needed of doc.data.prerequisites) if (planned.has(needed) && !entry.prerequisites.includes(needed)) teller(doc.file)(line, `the syllabus does not say that this lesson needs ${needed}. Make them agree.`);
          }
          if (game && game !== doc.data.game) teller(doc.file)(doc.lineOf(['game']), `the syllabus gives this lesson the game "${game}", and the frontmatter ${doc.data.game ? `"${doc.data.game}"` : 'none'}.`);
        }
      }
      if (!planned.size) tell(1, 'no lesson ids found. Each lesson needs an "id" such as "04-gradient-descent".');
      else if (all) for (const doc of lessons.values()) if (!planned.has(doc.id)) teller(doc.file)(1, `${doc.id} is not in ${syllabus}.`);
    } catch (error) {
      const { line, reason } = explainJsonError(text(syllabus), errorText(error));
      tell(line, `not valid JSON: ${reason}.`);
    }
  }

  for (const id of ids) {
    if (!lessons.has(id)) teller(`src/content/lessons/${id}.mdx`)(1, `the file does not exist. ${unknown(id, lessons.keys())}`);
  }

  /* Diagrams, exercises and games on disk. */
  /** @type {Map<string, Set<string>>} */
  const diagrams = new Map();
  const drawings = files('src/diagrams');
  for (const name of drawings) {
    const file = `src/diagrams/${name}`;
    const [, id, figure, phone] = /^(\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*)--([a-z0-9]+(?:-[a-z0-9]+)*)(--phone)?\.svg$/.exec(name) ?? [];
    if (!id) { if (all) teller(file)(1, `"${name}" should be called <lesson id>--<name>.svg, in lower case, or <lesson id>--<name>--phone.svg.`); continue; }
    const wide = `${id}--${figure}.svg`;
    if (!phone) diagrams.set(id, (diagrams.get(id) ?? new Set()).add(figure));
    if (!wanted(id)) continue;
    const source = text(file);
    checkSvg(source, tokens, teller(file), Boolean(phone));
    if (phone && !drawings.includes(wide)) teller(file)(1, `this is the phone version of ${wide}, which does not exist.`);
    if (!phone && !drawings.includes(`${id}--${figure}--phone.svg`) && !/^[^<]*<svg\b[^>]*\sdata-phone="scroll"/.test(source.replace(/<\?[\s\S]*?\?>|<!--[\s\S]*?-->/g, ''))) {
      teller(file)(1, `a phone shows only half of this diagram at a time. Draw ${id}--${figure}--phone.svg, about ${SVG_PHONE_WIDTH.about} wide, with its parts one below the other. If one half makes sense without the other, write data-phone="scroll" in the <svg> tag instead.`, later);
    }
  }

  /** @type {Map<string, Set<string>>} */
  const exercises = new Map();
  for (const id of files('labs/browser')) {
    if (!statSync(at(`labs/browser/${id}`)).isDirectory()) continue;
    for (const name of files(`labs/browser/${id}`)) {
      if (!name.endsWith('.py')) continue;
      const file = `labs/browser/${id}/${name}`;
      exercises.set(id, (exercises.get(id) ?? new Set()).add(name.slice(0, -3)));
      if (!wanted(id)) continue;
      const tell = teller(file);
      const source = text(file);
      if (!EXERCISE_NAME.test(name.slice(0, -3))) tell(1, `"${name}" is not an exercise name. Use lower-case words, such as mean-squared-error.py.`);
      checkDownloads(source, tell);
      try {
        const exercise = parseExercise(source, 'x');
        for (const key of /** @type {const} */ (['title', 'prompt', 'hint'])) {
          const line = source.split('\n').findIndex((row) => row.trim().startsWith(`${key}:`)) + 1;
          checkVoice(proseOnly(exercise[key] ?? ''), line, tell);
        }
      } catch (error) {
        tell(1, errorText(error).replace(/^x: /, ''));
      }
    }
  }

  for (const [dir, id] of [...FRAMEWORKS.flatMap((framework) => files(`labs/${framework}`).map((name) => [`labs/${framework}`, name.replace(/\.py$/, '')])), ...files('assignments').map((id) => [`assignments/${id}`, id])]) {
    if (!LESSON_ID.test(id) || !wanted(id)) continue;
    for (const name of dir.startsWith('labs/') ? [`${id}.py`] : files(dir)) {
      if (name.endsWith('.py')) checkDownloads(text(`${dir}/${name}`), teller(`${dir}/${name}`));
    }
  }

  /** @type {Map<string, { file: string, data: any, lineOf: (path: PropertyKey[]) => number }>} */
  const games = new Map();
  for (const slug of files('src/games')) {
    if (!statSync(at(`src/games/${slug}`)).isDirectory()) continue;
    const file = `src/games/${slug}/meta.json`;
    if (!existsSync(at(file))) { if (all) teller(`src/games/${slug}`)(1, 'the game has no meta.json.'); continue; }
    /** @type {Problem[]} */
    const found = [];
    const entry = readJson(file, gameMetaSchema, (line, message, level = 'error') => found.push({ file, line, level, message }));
    if (all || (entry && wanted(entry.data.lesson))) for (const { line, message, level } of found) teller(file)(line, message, level);
    games.set(slug, { file, data: entry?.data ?? null, lineOf: entry?.lineOf ?? (() => 1) });
    if (!entry || !wanted(entry.data.lesson)) continue;
    const tell = teller(file);
    if (entry.data.slug !== slug) tell(entry.lineOf(['slug']), `"slug" says ${entry.data.slug}, but the folder is ${slug}.`);
    for (const part of ['logic.ts', 'logic.test.ts', 'view.ts', 'style.css']) {
      if (!existsSync(at(`src/games/${slug}/${part}`))) tell(1, `src/games/${slug}/${part} does not exist.`);
    }
    const style = existsSync(at(`src/games/${slug}/style.css`)) ? text(`src/games/${slug}/style.css`) : '';
    const scripts = files(`src/games/${slug}`).filter((name) => name.endsWith('.ts') && !name.endsWith('.test.ts'))
      .map((name) => /** @type {const} */ ([`src/games/${slug}/${name}`, text(`src/games/${slug}/${name}`)]));
    // The tokens, and the names that the game defines for itself: "--cell: 2rem", or setProperty('--cell', ...).
    const known = new Set([...tokens, ...[style, ...scripts.map(([, source]) => source)]
      .flatMap((source) => [...source.matchAll(/(?<=setProperty\(\s*["'`])--[\w-]+|--[\w-]+(?=["']?\s*:)/g)].map(([name]) => name))]);
    checkGameStyle(style, `game-${slug}`, known, teller(`src/games/${slug}/style.css`));
    for (const [script, source] of scripts) await checkGameScript(script, source, known, teller(script));
    const lesson = lessons.get(entry.data.lesson);
    const home = plannedGames.get(slug);
    if (home && home !== entry.data.lesson) tell(entry.lineOf(['lesson']), `the syllabus gives this game to the lesson ${home}.`);
    else if (!lesson) {
      const known = planned.has(entry.data.lesson);
      if (all || !known) tell(entry.lineOf(['lesson']), known ? `the lesson ${entry.data.lesson} is not written yet.` : `there is no lesson ${entry.data.lesson}.`, known ? later : 'error');
    } else if (lesson.data && lesson.data.game !== slug) {
      tell(entry.lineOf(['lesson']), `${lesson.file} does not name this game. Add "game: ${slug}" to its frontmatter.`);
    }
    eachText(entry.data, (value, path) => checkPlain(value, entry.lineOf(path), tell));
  }

  /** Text that a page shows as it is: no Markdown, code marks or math. */
  function checkPlain(/** @type {string} */ value, /** @type {number} */ line, /** @type {Tell} */ tell) {
    checkVoice(value, line, tell);
    const markup = /`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\)|\$\\?[a-z][^$]*\$/i.exec(value);
    if (markup) tell(line, `${markup[0]} would be shown as typed: this field is plain text.`);
  }

  /* Labs, read when a page first needs them. */
  /** @type {Map<string, { regions: string[], problem?: [number, string] } | null>} */
  const labs = new Map();
  const lab = (/** @type {string} */ framework, /** @type {string} */ id) => {
    const file = `labs/${framework}/${id}.py`;
    if (!labs.has(file)) {
      if (!existsSync(at(file))) labs.set(file, null);
      else {
        try {
          labs.set(file, { regions: [...parseRegions(text(file), 'x').keys()] });
        } catch (error) {
          const [, line, message] = /^x:(\d+): (.*)$/s.exec(errorText(error)) ?? [undefined, '1', errorText(error)];
          labs.set(file, { regions: [], problem: [Number(line), message] });
        }
      }
    }
    return labs.get(file) ?? null;
  };

  /* Pages that exist, for internal links. */
  const routes = pageRoutes(at('src/pages'));
  /** @type {Record<string, string[]>} */
  const dynamic = { lessons: [...lessons.keys()], assignments: [...assignments.keys()], games: [...games.keys()] };
  /** @type {Map<string, Promise<Set<string> | null>>} */
  const headingCache = new Map();

  /** Heading ids of a lesson or assignment, as the site will generate them; null if it does not compile. */
  function headingIds(/** @type {Doc} */ doc) {
    let slugs = headingCache.get(doc.file);
    if (!slugs) {
      slugs = compile(doc).then((result) => (result.code === null ? null : result.slugs));
      headingCache.set(doc.file, slugs);
    }
    return slugs;
  }

  async function compile(/** @type {Doc} */ doc) {
    try {
      const { code } = await (await mdxRenderer()).process(doc.body, resolve(at(doc.file)), {});
      const headings = JSON.parse(/getHeadings\(\) \{ return (\[.*\]); \}/.exec(code)?.[1] ?? '[]');
      return { code, slugs: new Set(headings.map((/** @type {{ slug: string }} */ heading) => heading.slug)), message: '' };
    } catch (error) {
      return { code: null, slugs: new Set(), message: errorText(error) };
    }
  }

  async function checkLink(/** @type {Doc} */ doc, /** @type {string} */ url, /** @type {number} */ line, /** @type {Tell} */ tell) {
    if (/^(?:https:|mailto:)/.test(url)) return;
    if (url.startsWith('http:')) return tell(line, `${url} is not secure. Use the https address.`);
    if (/^[a-z][a-z+.-]*:|^\/\//i.test(url)) return tell(line, `${url} is not a link this site uses. Write a full https address.`);
    const [, path, , hash] = /^([^#?]*)(\?[^#]*)?(?:#(.*))?$/.exec(url) ?? [];
    if (path && !path.startsWith('/')) return tell(line, `${url} is relative. Internal links start with a slash, such as /lessons/04-gradient-descent/.`);
    let target = /** @type {Doc | undefined} */ (doc);
    if (path) {
      if (/\.\w+$/.test(path)) {
        if (!existsSync(at(`public${path}`))) tell(line, `${path}: public${path} does not exist.`);
        return;
      }
      if (!path.endsWith('/')) return tell(line, `${url} needs a slash after the path: ${path}/${url.slice(path.length)}`);
      const [, section, id] = /^\/([\w-]+)\/([^/]+)\/$/.exec(path) ?? [];
      target = section === 'lessons' ? lessons.get(id) : section === 'assignments' ? assignments.get(id) : undefined;
      if (section && section in dynamic && routes.dynamic.has(section)) {
        const names = dynamic[section];
        if (!names.includes(id)) {
          const known = planned.has(id);
          return tell(line, known ? `${url}: this ${section.slice(0, -1)} is planned but not written yet.` : `${url}: there is no such page. ${unknown(id, names)}`, known ? later : 'error');
        }
      } else if (!routes.fixed.has(path) && !routes.dynamic.has(section)) {
        return tell(line, `${url}: there is no such page. ${unknown(path, routes.fixed)}`);
      }
    }
    if (!hash) return;
    if (path === '/glossary/') {
      const terms = [...glossary.values()].flatMap((entry) => entry.data?.terms.map((/** @type {{ id: string }} */ term) => term.id) ?? []);
      if (!terms.includes(hash)) tell(line, `${url}: the glossary has no term "${hash}". ${closest(hash, terms) && unknown(hash, terms)}`.trim());
    } else if (target) {
      const slugs = await headingIds(target);
      const known = slugs && new Set([...slugs, ...pageIds[target.kind]]);
      if (known && !known.has(hash)) tell(line, `${url}: that page has no heading "${hash}". ${unknown(hash, known)}`);
    }
  }

  /* ---------- One document ---------- */

  /** The ids a document may show, for "exists" and "is used". */
  const own = (/** @type {Map<string, { data: any }>} */ source, /** @type {string} */ id, /** @type {string} */ key) =>
    /** @type {{ id: string }[]} */ (source.get(id)?.data?.[key] ?? []).map((entry) => entry.id);

  function checkUse(/** @type {Doc} */ doc, /** @type {Use} */ use, /** @type {Tell} */ tell) {
    const { name, line, node, props } = use;
    const spec = COMPONENTS[name];
    if (!spec) {
      if (/^[a-z]/.test(name) && INLINE_HTML.has(name)) return;
      const hint = name === 'img' ? 'Use <Figure> or a Markdown image.' : /^[a-z]/.test(name) ? 'Use Markdown or a component.' : unknown(name, Object.keys(COMPONENTS));
      return tell(line, `<${name}> is not available in lessons. ${hint}`);
    }
    for (const attribute of node.attributes) {
      if (attribute.type !== 'mdxJsxAttribute') { tell(line, `<${name}>: write each prop out instead of {${attribute.value}}.`); continue; }
      const rule = spec.props[attribute.name];
      if (!rule) { tell(line, `<${name}> has no prop "${attribute.name}". It takes: ${list(Object.keys(spec.props))}.`); continue; }
      const value = literal(attribute);
      if (typeof value !== 'string') tell(line, `<${name} ${attribute.name}>: give it plain text in quotes.`);
      else if (rule.oneOf && !rule.oneOf.includes(value)) tell(line, `<${name} ${attribute.name}="${value}">: use ${rule.oneOf.join(', ')}.`);
      else if (!value.trim()) tell(line, `<${name}>: "${attribute.name}" is empty.`);
      else if (['alt', 'caption', 'title', 'summary'].includes(attribute.name)) checkPlain(value, line, tell);
    }
    for (const [prop, rule] of Object.entries(spec.props)) {
      if (rule.required && !node.attributes.some((/** @type {any} */ attribute) => attribute.name === prop)) tell(line, `<${name}> needs ${prop}="...".`);
    }
    const filled = (node.children ?? []).length > 0;
    if (spec.body === 'none' && filled) tell(line, `<${name}> takes no text between its tags. Close it with "/>".`);
    if (spec.body === 'required' && !filled) tell(line, `<${name}> is empty.`);
    if (!spec.inline && node.type === 'mdxJsxTextElement') tell(line, `<${name}> stands inside a sentence. Put it on its own line, with an empty line before and after.`);

    const lesson = props.id && ['LabCode', 'LabOutput', 'PyRunner', 'Figure'].includes(name) ? props.id : doc.id;
    if (name === 'LabCode' || name === 'LabOutput') checkRegion(name, lesson, props, line, tell);
    else if (name === 'PyRunner' && props.exercise) {
      const names = exercises.get(lesson) ?? new Set();
      if (!names.has(props.exercise)) tell(line, `<PyRunner exercise="${props.exercise}">: labs/browser/${lesson}/${props.exercise}.py does not exist. ${unknown(props.exercise, names)}`);
    } else if (name === 'QuickCheck' && props.id) {
      const names = own(quizzes, doc.id, 'checks');
      if (!names.includes(props.id)) {
        const inQuiz = own(quizzes, doc.id, 'questions').includes(props.id);
        tell(line, `<QuickCheck id="${props.id}">: src/content/quizzes/${doc.id}.json has no such check. ${inQuiz ? 'It is under "questions"; quick checks go under "checks".' : unknown(props.id, names)}`);
      }
    } else if (name === 'Fact' && props.id) {
      const names = own(facts, doc.id, 'facts');
      if (!names.includes(props.id)) tell(line, `<Fact id="${props.id}">: src/content/facts/${doc.id}.json has no such fact. ${unknown(props.id, names)}`);
    } else if (name === 'Term' && props.id) {
      const names = [...glossary.keys()].flatMap((id) => own(glossary, id, 'terms'));
      if (!names.includes(props.id)) {
        const guess = closest(props.id, names);
        tell(line, `<Term id="${props.id}">: no glossary file defines it.${guess ? ` Did you mean "${guess}"?` : ` Add it to src/content/glossary/${doc.id}.json.`}`);
      }
    } else if (name === 'Figure' && props.name) {
      const names = diagrams.get(lesson) ?? new Set();
      if (!names.has(props.name)) tell(line, `<Figure name="${props.name}">: src/diagrams/${lesson}--${props.name}.svg does not exist. ${unknown(props.name, names)}`);
      const alt = props.alt?.trim() ?? '';
      if (alt && (alt.length < 15 || alt === props.caption?.trim())) tell(line, `<Figure name="${props.name}">: the alt text has to say what the picture shows${alt.length < 15 ? '' : ', not repeat the caption'}.`);
    } else if (name === 'Game' && props.slug) {
      const game = games.get(props.slug);
      if (!game) tell(line, `<Game slug="${props.slug}">: src/games/${props.slug}/meta.json does not exist. ${unknown(props.slug, games.keys())}`);
      else if (doc.kind === 'lessons' && doc.data && doc.data.game !== props.slug) tell(line, `<Game slug="${props.slug}">: the frontmatter says ${doc.data.game ? `game: ${doc.data.game}` : 'nothing about a game'}. Make them agree.`);
    } else if (name === 'Steps') {
      const blocks = node.children.filter((/** @type {any} */ child) => child.type !== 'text' || child.value.trim());
      if (blocks.length !== 1 || blocks[0].type !== 'list' || !blocks[0].ordered) tell(line, '<Steps> wraps exactly one numbered list ("1. ...").');
    }
  }

  function checkRegion(/** @type {string} */ name, /** @type {string} */ id, /** @type {Record<string, string>} */ props, /** @type {number} */ line, /** @type {Tell} */ tell) {
    const { region, only } = props;
    if (!region) return;
    for (const framework of FRAMEWORKS) {
      if (only && only !== framework) continue;
      const file = `labs/${framework}/${id}.py`;
      const found = lab(framework, id);
      if (!found) { tell(line, `<${name} region="${region}">: ${file} does not exist.`); continue; }
      if (found.problem) continue; // reported at the lab itself
      if (!found.regions.includes(region)) { tell(line, `<${name} region="${region}">: ${file} has no such region. ${unknown(region, found.regions)}`); continue; }
      if (name !== 'LabOutput') continue;
      const output = `labs/outputs/${framework}/${id}.json`;
      const level = allowMissingOutput ? 'warning' : 'error';
      if (existsSync(at(output))) read.add(output);
      try {
        const problem = outputProblem(framework, id, region, root);
        if (problem) tell(line, `<LabOutput region="${region}">: ${problem}. Do a full run with tools/run_labs.py.`, level);
      } catch (error) {
        tell(line, `<LabOutput region="${region}">: ${errorText(error)}`);
      }
    }
  }

  async function checkDocument(/** @type {Doc} */ doc) {
    const tell = teller(doc.file);
    if (doc.data) {
      for (const [key, value] of Object.entries(doc.data)) {
        if (!['title', 'summary', 'objectives', 'part'].includes(key)) continue;
        for (const [index, item] of [value].flat().entries()) checkPlain(item, doc.lineOf(Array.isArray(value) ? [key, index] : [key]), tell);
      }
    }
    if (!doc.tree) return;

    let mathBroken = false;
    let depth = 1;
    const walk = (/** @type {any} */ node, /** @type {any[]} */ parents) => {
      const line = node.position?.start.line ?? 1;
      switch (node.type) {
        case 'text':
          // The name of someone else's page is a quotation.
          if (!parents.some((parent) => parent.type === 'link' && /^https?:/.test(parent.url))) checkVoice(node.value, line, tell);
          break;
        case 'heading':
          if (node.depth === 1) tell(line, 'the page already has a title. Start at "##".');
          else if (node.depth > depth + 1) tell(line, `this heading skips a level: "${'#'.repeat(node.depth)}" after "${'#'.repeat(depth)}".`);
          depth = Math.max(node.depth, 1);
          break;
        case 'code': {
          const language = (node.lang ?? '').toLowerCase();
          if (!language) tell(line, 'say what this block is, such as ```text or ```bash.');
          else if (!FENCE_LANGUAGES.has(language)) tell(line, `a ${language} block: code on a page comes from a file that has been run. Use <LabCode> or <PyRunner>. Fences are for ${list(FENCE_LANGUAGES)}.`);
          else if (PYTHON.some((pattern) => pattern.test(node.value)) && !TRACEBACK.test(node.value)) tell(line, 'this looks like Python. Code on a page comes from a file that has been run: use <LabCode> or <PyRunner>.');
          break;
        }
        case 'math':
        case 'inlineMath':
          try {
            renderMath(node.value, { displayMode: node.type === 'math' });
          } catch (error) {
            mathBroken = true;
            tell(line, `the math "${node.value.trim().slice(0, 60)}" does not render: ${errorText(error).replaceAll('\u0332', '')}`);
          }
          break;
        case 'image':
          if (!node.alt?.trim()) tell(line, `the image ${node.url} has no alt text.`);
          break;
        case 'mdxjsEsm':
          tell(line, 'no import or export here. Every component is already available.');
          break;
        case 'mdxFlowExpression':
        case 'mdxTextExpression':
          if (!/^\s*(?:\/\*[\s\S]*\*\/\s*)*$/.test(node.value)) tell(line, `{${node.value.slice(0, 40)}} would run as JavaScript. To show a brace, write \\{.`);
          break;
      }
      for (const child of node.children ?? []) walk(child, [...parents, node]);
    };
    walk(doc.tree, []);
    for (const use of doc.uses) checkUse(doc, use, tell);
    for (const { url, line } of doc.links) await checkLink(doc, url, line, tell);

    const { code, slugs, message } = await compile(doc);
    if (code === null) {
      if (!mathBroken) {
        const [, line, rest] = /^(\d+):\d+: ([\s\S]*)$/.exec(message) ?? [undefined, '1', message];
        tell(Number(line), `MDX does not compile: ${rest.replace(/ \(mdx[\w:-]*\)$/, '')}.`);
      }
    } else {
      for (const slug of slugs) {
        if (!taken(doc, slug)) continue;
        const heading = doc.tree.children.find((/** @type {any} */ node) => node.type === 'heading' && plainText(node).toLowerCase().trim().replace(/\s+/g, '-') === slug);
        tell(heading?.position.start.line ?? 1, `the ${doc.kind.slice(0, -1)} page already uses the id "${slug}". Word this heading differently.`);
      }
    }

    // Things that belong on a page once.
    /** @type {Map<string, number>} */
    const first = new Map();
    for (const { name, line, props } of doc.uses) {
      const id = props.id ?? props.slug;
      if (!id || !['Term', 'QuickCheck', 'Fact', 'Game'].includes(name)) continue;
      const seen = first.get(`${name} ${id}`);
      if (seen) tell(line, name === 'Term' ? `"${id}" was already explained on line ${seen}. Mark a term at its first mention only.` : `<${name}> "${id}" is already on line ${seen}.`);
      else first.set(`${name} ${id}`, line);
    }
  }

  /* ---------- One lesson ---------- */

  function checkLesson(/** @type {Doc} */ doc) {
    const { id, data } = doc;
    const tell = teller(doc.file);
    const uses = docs.flatMap((other) => other.uses.map((use) => ({ ...use, on: other.id })));
    const used = (/** @type {string} */ name, /** @type {string} */ prop, /** @type {string} */ value) =>
      uses.some((use) => use.name === name && use.props[prop] === value && ((name === 'Figure' && use.props.id) || use.on) === id);

    if (data) {
      if (data.order !== Number(id.slice(0, 2))) tell(doc.lineOf(['order']), `"order" is ${data.order}, but the id starts with ${id.slice(0, 2)}.`);
      data.prerequisites.forEach((/** @type {string} */ needed, /** @type {number} */ index) => {
        const line = doc.lineOf(['prerequisites', index]);
        if (needed === id) tell(line, 'a lesson cannot come before itself.');
        else if (!lessons.has(needed)) tell(line, `the prerequisite ${needed} ${planned.has(needed) ? 'is planned but not written yet' : `is not a lesson. ${unknown(needed, lessons.keys())}`}.`.replace(/\.\.$/, '.'), planned.has(needed) ? later : 'error');
        else if (needed.slice(0, 2) >= id.slice(0, 2)) tell(line, `the prerequisite ${needed} comes later than this lesson.`);
      });
      if (data.game && !games.has(data.game)) tell(doc.lineOf(['game']), `game: src/games/${data.game}/meta.json does not exist. ${unknown(data.game, games.keys())}`);
      else if (data.game && !used('Game', 'slug', data.game)) tell(doc.lineOf(['game']), `the frontmatter names the game "${data.game}", but no <Game slug="${data.game}" /> shows it.`);
      if (data.hasLab) checkLabs(doc);
    }
    if (doc.tree) {
      const ideas = doc.uses.filter((use) => use.name === 'KeyIdea');
      if (ideas.length < 1 || ideas.length > 2) tell(ideas[2]?.line ?? 1, `the lesson has ${ideas.length} <KeyIdea>. It needs one or two.`);
    }

    for (const [name, source] of /** @type {const} */ ([['quizzes', quizzes], ['facts', facts], ['glossary', glossary]])) {
      if (!source.has(id)) tell(1, `src/content/${name}/${id}.json does not exist.`);
    }
    for (const [source, key, name, what] of /** @type {const} */ ([[quizzes, 'checks', 'QuickCheck', 'quick check'], [facts, 'facts', 'Fact', 'fact']])) {
      const entry = source.get(id);
      own(source, id, key).forEach((item, index) => {
        if (!used(name, 'id', item)) teller(/** @type {any} */ (entry).file)(/** @type {any} */ (entry).lineOf([key, index]), `the ${what} "${item}" is on no page. Add <${name} id="${item}" />.`);
      });
    }
    for (const figure of diagrams.get(id) ?? []) {
      if (!used('Figure', 'name', figure)) teller(`src/diagrams/${id}--${figure}.svg`)(1, `the figure "${figure}" is on no page. Add <Figure name="${figure}" alt="..." />.`);
    }
    for (const exercise of exercises.get(id) ?? []) {
      if (!uses.some((use) => use.name === 'PyRunner' && use.props.exercise === exercise && (use.props.id ?? use.on) === id)) {
        teller(`labs/browser/${id}/${exercise}.py`)(1, `the exercise "${exercise}" is on no page. Add <PyRunner exercise="${exercise}" />.`, 'warning');
      }
    }
  }

  function checkLabs(/** @type {Doc} */ doc) {
    const found = FRAMEWORKS.map((framework) => ({ framework, file: `labs/${framework}/${doc.id}.py`, lab: lab(framework, doc.id) }));
    for (const { file, lab: one } of found) {
      if (!one) teller(doc.file)(doc.lineOf(['hasLab']), `${file} does not exist. Write the lab, or set "hasLab: false".`);
      else if (one.problem) teller(file)(...one.problem);
      else if (one.regions.at(-1) !== 'checks') teller(file)(1, 'the lab does not end with a "# region checks" that proves what it teaches.');
    }
    const [a, b] = found;
    if (!a.lab || !b.lab || a.lab.problem || b.lab.problem) return;
    for (const [here, there] of [[a, b], [b, a]]) {
      const missing = /** @type {any} */ (there.lab).regions.filter((/** @type {string} */ region) => !(/** @type {any} */ (here.lab).regions.includes(region)));
      if (missing.length) teller(here.file)(1, `regions that ${there.file} has and this lab does not: ${list(missing)}. Both labs use the same names.`);
    }
  }

  function checkQuiz(/** @type {string} */ id) {
    const entry = quizzes.get(id);
    if (!entry?.data) return;
    const { data, lineOf } = entry;
    const tell = teller(entry.file);
    const objectives = lessons.get(id)?.data?.objectives;
    /** @type {Map<string, number>} */
    const seen = new Map();
    const tested = new Set();
    /** @type {boolean[]} */
    const singles = [];
    for (const key of ['checks', 'questions']) {
      data[key].forEach((/** @type {any} */ question, /** @type {number} */ index) => {
        const path = [key, index];
        const line = lineOf([...path, 'id']);
        const name = `question "${question.id}"`;
        if (seen.has(question.id)) tell(line, `${name}: the same id is used on line ${seen.get(question.id)}.`);
        seen.set(question.id, line);
        tested.add(question.objective);
        if (objectives && question.objective >= objectives.length) tell(lineOf([...path, 'objective']), `${name}: there is no objective ${question.objective}. The lesson has ${objectives.length}, counted from 0.`);
        try {
          answerKey(question);
        } catch (error) {
          tell(line, `${name}: ${errorText(error)}.`);
        }
        if (question.verify && /^[-+\s]*(?:[\d._]+(?:e[-+]?\d+)?|True|False)\s*$/i.test(question.verify)) {
          tell(lineOf([...path, 'verify']), `${name}: "verify" only repeats the answer. Write the calculation that leads to it.`);
        }
        if (question.type === 'numeric' && Math.abs(question.answer) > 1 && question.unit !== '%') {
          const asks = ASKS_PERCENT.test(question.prompt);
          if (asks || NAMES_PERCENT.test(question.prompt)) tell(lineOf([...path, 'answer']), `${name}: ${asks ? 'the answer is a percentage' : 'the prompt speaks of per cent'}, and without "unit": "%" a reader who types ${question.answer}% is marked wrong.${asks ? '' : ' Add the unit if the answer is a percentage.'}`, asks ? 'error' : 'warning');
        }
        if (question.type === 'multi') {
          const right = question.options.filter((/** @type {any} */ option) => option.correct).length;
          if (right === 1) tell(line, `${name}: only one option is correct, so "single" fits better.`, 'warning');
          else if (right === question.options.length) tell(line, `${name}: every option is correct, so there is nothing to decide.`, 'warning');
        }
        eachText(question, (value, inner) => {
          const place = lineOf([...path, ...inner]);
          checkVoice(proseOnly(value), place, tell);
          const markup = strayMarkup(value);
          if (markup) tell(place, `${name}: ${markup} would be shown as typed. Questions know \`code\` and $math$ only.`);
          const words = question.options && pointsAtPlace(value, inner[0] === 'options' && inner.at(-1) === 'text');
          if (words) tell(place, `${name}: "${words}" points at a place in the list, but every reader gets the options in another order. Say what you mean in words.`);
          try {
            richText(value);
          } catch (error) {
            tell(place, `${name}: ${errorText(error).replaceAll('\u0332', '')}`);
          }
        });
        if (question.type === 'single' && question.options.some((/** @type {any} */ option) => option.correct)) {
          const { right, wrong } = lead(question);
          singles.push(right > 1.1 * wrong);
          if (right > 1.5 * wrong && right - wrong > 20) tell(lineOf([...path, 'options']), `${name}: the right option is ${right} characters long and the longest wrong one ${wrong}. The length gives it away.`, 'warning');
        }
      });
    }
    const longest = singles.filter(Boolean).length;
    if (singles.length >= 5 && longest > 0.6 * singles.length) tell(1, `the right option is the longest in ${longest} of ${singles.length} questions. A reader who picks the longest one passes.`, 'warning');
    objectives?.forEach((/** @type {string} */ objective, /** @type {number} */ index) => {
      if (!tested.has(index)) tell(1, `no question tests objective ${index}, "${objective}".`, 'warning');
    });
  }

  /** Ids inside one list of a JSON file must differ; returns nothing, reports the second one. */
  function checkEntries(/** @type {Map<string, { file: string, data: any, lineOf: (path: PropertyKey[]) => number }>} */ source, /** @type {string} */ id, /** @type {string} */ key) {
    const entry = source.get(id);
    if (!entry?.data) return;
    const tell = teller(entry.file);
    const names = own(source, id, key);
    names.forEach((name, index) => {
      if (names.indexOf(name) !== index) tell(entry.lineOf([key, index, 'id']), `the id "${name}" is used twice in this file.`);
    });
    eachText(entry.data[key], (value, path) => checkPlain(value, entry.lineOf([key, ...path]), tell));
  }

  /** The page with all fun facts uses their ids as element ids, so they must differ across lessons too. */
  function checkFacts() {
    /** @type {Map<string, string>} */
    const owner = new Map();
    for (const [id, { file, data, lineOf }] of facts) {
      data?.facts.forEach((/** @type {{ id: string }} */ fact, /** @type {number} */ index) => {
        const other = owner.get(fact.id);
        if (!other) owner.set(fact.id, id);
        else if (other !== id && wanted(id)) teller(file)(lineOf(['facts', index, 'id']), `src/content/facts/${other}.json already has a fact "${fact.id}". The page with all facts needs a different id for each.`);
        else if (other !== id && wanted(other)) teller(`src/content/facts/${other}.json`)(1, `the fact "${fact.id}" has the same id in ${file}. The page with all facts needs a different id for each.`);
      });
    }
  }

  function checkGlossary() {
    /** @type {Map<string, string>} */
    const owner = new Map();
    /** @type {Map<string, string>} */
    const words = new Map();
    for (const [id, { file, data, lineOf }] of glossary) {
      data?.terms.forEach((/** @type {{ id: string, term: string }} */ term, /** @type {number} */ index) => {
        const other = owner.get(term.id);
        const word = term.term.toLowerCase();
        const same = words.get(word);
        if (other && other !== id) {
          if (wanted(id)) teller(file)(lineOf(['terms', index, 'id']), `the term "${term.id}" is already defined in src/content/glossary/${other}.json. Keep it in one place.`);
          else if (wanted(other)) teller(`src/content/glossary/${other}.json`)(1, `the term "${term.id}" is also defined in ${file}. Keep it in one place.`);
        } else if (same && same !== id && wanted(id)) teller(file)(lineOf(['terms', index, 'term']), `"${term.term}" is also explained in src/content/glossary/${same}.json, under another id.`, 'warning');
        if (!other) owner.set(term.id, id);
        if (!same) words.set(word, id);
      });
    }
  }

  function checkAssignment(/** @type {Doc} */ doc) {
    const tell = teller(doc.file);
    if (!lessons.has(doc.id) && !planned.has(doc.id)) tell(1, `there is no lesson ${doc.id}.`);
    if (doc.tree) {
      const answers = doc.uses.filter((use) => use.name === 'Details' && use.props.summary === 'Show answer').length;
      if (answers < 3 || answers > 5) tell(1, `${answers} worked answers in <Details summary="Show answer">. A brief has 3 to 5 theory questions.`);
    }
    if (!doc.data?.hasCode) return;
    if (doc.tree && !doc.tree.children.some((/** @type {any} */ node) => node.type === 'heading' && node.depth === 2 && plainText(node).trim() === 'Go further')) {
      tell(1, 'the brief has no heading "## Go further". The page puts the starter files and the test commands in front of it, so that they come before the extras.');
    }
    for (const name of ['starter_pytorch.py', 'starter_tensorflow.py', 'solution_pytorch.py', 'solution_tensorflow.py', 'test_assignment.py']) {
      if (!existsSync(at(`assignments/${doc.id}/${name}`))) tell(doc.lineOf(['hasCode']), `assignments/${doc.id}/${name} does not exist. Write it, or set "hasCode: false".`);
    }
  }

  /* ---------- Go ---------- */

  for (const doc of docs) if (wanted(doc.id)) await checkDocument(doc);
  for (const doc of lessons.values()) if (wanted(doc.id)) checkLesson(doc);
  for (const doc of assignments.values()) if (wanted(doc.id)) checkAssignment(doc);
  for (const id of quizzes.keys()) if (wanted(id)) checkQuiz(id);
  for (const id of facts.keys()) if (wanted(id)) checkEntries(facts, id, 'facts');
  for (const id of glossary.keys()) if (wanted(id)) checkEntries(glossary, id, 'terms');
  checkFacts();
  checkGlossary();
  if (all) {
    // A file that waits for its lesson is fine: the missing lesson itself is reported above.
    const orphan = (/** @type {string} */ id) => !lessons.has(id) && !planned.has(id);
    for (const source of [quizzes, facts, glossary]) {
      for (const [id, { file }] of source) if (orphan(id)) teller(file)(1, `there is no lesson ${id}.`);
    }
    for (const [id, names] of diagrams) if (orphan(id)) for (const name of names) teller(`src/diagrams/${id}--${name}.svg`)(1, `there is no lesson ${id}.`);
    for (const id of exercises.keys()) if (orphan(id)) teller(`labs/browser/${id}`)(1, `there is no lesson ${id}.`);
  }

  problems.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line);
  return { problems, lessons: [...lessons.keys()].filter(wanted).length, files: read.size };
}

/**
 * Every lesson in the syllabus, wherever it is nested: any object whose "id" looks like a lesson id.
 * @returns {Generator<{ id: string, path: PropertyKey[], entry: any }, void, undefined>}
 */
function* syllabusLessons(/** @type {any} */ data, /** @type {PropertyKey[]} */ path = []) {
  if (!data || typeof data !== 'object') return;
  if (typeof data.id === 'string' && LESSON_ID.test(data.id)) {
    yield { id: data.id, path: [...path, 'id'], entry: data };
    return;
  }
  for (const [key, value] of Object.entries(data)) {
    yield* syllabusLessons(value, [...path, Array.isArray(data) ? Number(key) : key]);
  }
}

/** Fixed pages, and the folders that hold one page per item, from the files in src/pages. */
function pageRoutes(/** @type {string} */ dir) {
  /** @type {Set<string>} */
  const fixed = new Set();
  /** @type {Set<string>} */
  const dynamic = new Set();
  if (!existsSync(dir)) return { fixed, dynamic };
  for (const entry of readdirSync(dir, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile() || !/\.(?:astro|mdx?)$/.test(entry.name)) continue;
    const path = relative(dir, join(entry.parentPath, basename(entry.name).replace(/\.\w+$/, ''))).split('\\').join('/');
    if (path.includes('[')) dynamic.add(path.split('/')[0]);
    else fixed.add(`/${path.replace(/(?:^|\/)index$/, '')}/`.replace('//', '/'));
  }
  fixed.delete('/404/');
  return { fixed, dynamic };
}

/* ---------- Command line ---------- */

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { root: { type: 'string' }, complete: { type: 'boolean', default: process.env.HODL_COMPLETE === '1' }, help: { type: 'boolean', short: 'h' } },
  });
  if (values.help) {
    console.log('usage: node tools/validate-content.mjs [lesson id...] [--complete] [--root folder]');
    return 0;
  }
  // "npm run validate -- src/content/lessons/04-x.mdx" is what a shell completes, so accept paths too.
  const ids = positionals.map((name) => /\d{2}-[a-z0-9-]*[a-z0-9]/.exec(basename(name).split('--')[0])?.[0] ?? name);
  const start = performance.now();
  const { problems, lessons, files } = await validate({ root: resolve(values.root ?? process.cwd()), ids, complete: values.complete });
  const errors = problems.filter((problem) => problem.level === 'error').length;
  for (const { file, line, level, message } of problems) {
    console.log(`${file}:${line}: ${level === 'warning' ? 'warning: ' : ''}${message}`);
    if (process.env.GITHUB_ACTIONS === 'true') {
      const escaped = message.replaceAll('%', '%25').replaceAll('\r', '%0D').replaceAll('\n', '%0A');
      console.log(`::${level} file=${file},line=${line}::${escaped}`);
    }
  }
  const seconds = ((performance.now() - start) / 1000).toFixed(1);
  const count = (/** @type {number} */ n, /** @type {string} */ word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const warnings = problems.length - errors;
  console.log(`${problems.length ? '\n' : ''}${count(errors, 'error')}${warnings ? ` and ${count(warnings, 'warning')}` : ''}. Read ${count(files, 'file')} for ${count(lessons, 'lesson')} in ${seconds} s.`);
  return errors ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) process.exitCode = await main();
