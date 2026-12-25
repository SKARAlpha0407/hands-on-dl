/**
 * Reads the lab files and their captured output at build time.
 *
 * Nothing here is cached: a page render reads a handful of small files, and `astro dev` then shows
 * a changed lab after a refresh. Only import this from code that runs in Node, never in the browser.
 */
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { LESSON_ID } from './schemas.ts';

export const FRAMEWORKS = ['pytorch', 'tensorflow'] as const;
export type Framework = (typeof FRAMEWORKS)[number];
export const FRAMEWORK_NAMES: Record<Framework, string> = { pytorch: 'PyTorch', tensorflow: 'TensorFlow' };

export interface LabFigure {
  /** PNG file name inside labs/outputs/<framework>/<id>/ */
  file: string;
  /** What the figure shows, for people who cannot see it. Never empty. */
  alt: string;
  /** Height of the smallest text in it, in pixels of the file. Null in a run from before this was measured. */
  textPx: number | null;
}

export interface LabRegionOutput {
  stdout: string;
  figures: LabFigure[];
}

/** One captured run: labs/outputs/<framework>/<id>.json, written by tools/run_labs.py. */
export interface LabRun {
  /** Library versions that matter to the reader, main one first, such as { torch: "2.16.0" }. */
  versions: Record<string, string>;
  python: string | null;
  seconds: number | null;
  /** True when the run used the shortened settings meant for quick checks. */
  smoke: boolean;
  /** Fingerprint of the code that ran, or null in a file that tools/run_labs.py did not write. */
  source_sha256: string | null;
  regions: Record<string, LabRegionOutput>;
}

export interface LabInfo {
  framework: Framework;
  id: string;
  /** Path from the project root, with forward slashes. */
  file: string;
  regions: string[];
}

const NAME = /^[a-z0-9]+(?:[-_][a-z0-9]+)*$/;
const START = /^# region\b\s*(.*?)\s*$/;
const END = /^# endregion\b/;
const CELL = /^# %%/;

const projectRoot = () => process.cwd();
const labPath = (framework: Framework, id: string, root: string) => join(root, 'labs', framework, `${id}.py`);

/** Split a lab into its regions. Throws, with the line number, on anything that is not well formed. */
export function parseRegions(source: string, name = 'lab'): Map<string, string> {
  const regions = new Map<string, string>();
  let open: { name: string; line: number; body: string[] } | null = null;
  const fail = (line: number, message: string): never => {
    throw new Error(`${name}:${line}: ${message}`);
  };

  source.split(/\r?\n/).forEach((text, index) => {
    const line = index + 1;
    const start = START.exec(text);
    if (start) {
      const region = start[1]!;
      if (open) fail(line, `region "${region}" starts inside region "${open.name}". Regions cannot nest.`);
      if (!NAME.test(region)) fail(line, `"${region}" is not a region name. Use lower-case words, such as "train".`);
      if (regions.has(region)) fail(line, `there are two regions called "${region}".`);
      open = { name: region, line, body: [] };
    } else if (END.test(text)) {
      if (!open) return fail(line, '"# endregion" without a region.');
      regions.set(open.name, tidy(open.body));
      open = null;
    } else if (open && !CELL.test(text)) {
      open.body.push(text);
    }
  });

  // TypeScript cannot see the assignment inside the callback above.
  const left = open as { name: string; line: number } | null;
  if (left) fail(left.line, `region "${left.name}" is never closed.`);
  return regions;
}

/** Drop blank lines at both ends, and squeeze the gap that a removed cell marker leaves behind. */
function tidy(lines: string[]): string {
  return lines
    .join('\n')
    .replace(/^(?:[ \t]*\n)+/, '')
    .replace(/\s+$/, '')
    .replace(/\n{4,}/g, '\n\n\n');
}

export function hasLab(framework: Framework, id: string, root = projectRoot()): boolean {
  return existsSync(labPath(framework, id, root));
}

/** The code of one region, exactly as it was executed. */
export function getRegion(framework: Framework, id: string, region: string, root = projectRoot()): string {
  const path = labPath(framework, id, root);
  const shown = relative(root, path);
  if (!existsSync(path)) throw new Error(`${shown} does not exist, but a page shows its region "${region}".`);
  const regions = parseRegions(readFileSync(path, 'utf8'), shown);
  const code = regions.get(region);
  if (code === undefined) {
    throw new Error(`${shown} has no region "${region}". It has: ${[...regions.keys()].join(', ') || 'none'}.`);
  }
  if (!code) throw new Error(`Region "${region}" in ${shown} is empty.`);
  return code;
}

/** The same fingerprint as source_hash() in tools/run_labs.py. Line endings do not count: git may change them. */
export const sourceHash = (source: Buffer): string =>
  createHash('sha256').update(source.toString('latin1').replaceAll('\r\n', '\n'), 'latin1').digest('hex');

/** Alt text that tools/run_labs.py writes when a figure says nothing about itself. It helps nobody. */
const EMPTY_ALT = /^A figure from the "[^"]*" part of the lab\.$/;

/**
 * Why the captured output of a region cannot be shown, or null when it can. The page and the validator
 * both ask this, so they never disagree.
 */
export function outputProblem(framework: Framework, id: string, region: string, root = projectRoot()): string | null {
  const file = `labs/outputs/${framework}/${id}.json`;
  const run = getOutput(framework, id, root);
  if (!run) return `${file} does not exist`;
  if (run.smoke) return `${file} comes from a smoke run`;
  if (run.source_sha256 !== sourceHash(readFileSync(labPath(framework, id, root)))) return `labs/${framework}/${id}.py has changed since ${file} was captured`;
  const found = run.regions[region];
  if (!found) return `${file} has no region "${region}"`;
  const figures = `labs/outputs/${framework}/${id}`;
  for (const { file: name, alt } of found.figures) {
    if (!existsSync(join(root, figures, name))) return `${figures}/${name} does not exist`;
    if (EMPTY_ALT.test(alt)) return `the figure ${name} has no title or axis labels, so there is no alt text for it`;
  }
  return null;
}

/** The captured run of a lab, or null when tools/run_labs.py has not produced one yet. */
export function getOutput(framework: Framework, id: string, root = projectRoot()): LabRun | null {
  const path = join(root, 'labs', 'outputs', framework, `${id}.json`);
  if (!existsSync(path)) return null;
  return parseRun(readFileSync(path, 'utf8'), relative(root, path));
}

export function parseRun(json: string, name = 'output'): LabRun {
  const fail = (message: string): never => {
    throw new Error(`${name}: ${message} Run tools/run_labs.py again.`);
  };
  let data: any;
  try {
    data = JSON.parse(json);
  } catch (error) {
    return fail(`not valid JSON (${(error as Error).message}).`);
  }
  if (!data || typeof data !== 'object') return fail('not a JSON object.');
  if (!data.versions || typeof data.versions !== 'object' || !Object.keys(data.versions).length) {
    return fail('"versions" is missing.');
  }
  if (!data.regions || typeof data.regions !== 'object') return fail('"regions" is missing.');

  const regions: Record<string, LabRegionOutput> = {};
  for (const [region, value] of Object.entries<any>(data.regions)) {
    if (typeof value?.stdout !== 'string' || !Array.isArray(value.figures)) {
      return fail(`region "${region}" needs "stdout" and "figures".`);
    }
    regions[region] = {
      stdout: value.stdout,
      figures: value.figures.map((figure: any): LabFigure => {
        if (typeof figure?.file !== 'string') return fail(`a figure in region "${region}" has no "file".`);
        if (typeof figure.alt !== 'string' || !figure.alt.trim()) {
          return fail(`figure ${figure.file} in region "${region}" has no alt text.`);
        }
        return { file: figure.file.split('/').pop()!, alt: figure.alt.trim(), textPx: figure.text_px > 0 ? figure.text_px : null };
      }),
    };
  }
  return {
    versions: data.versions,
    python: typeof data.python === 'string' ? data.python : null,
    seconds: typeof data.seconds === 'number' ? data.seconds : null,
    smoke: data.smoke === true,
    source_sha256: typeof data.source_sha256 === 'string' ? data.source_sha256 : null,
    regions,
  };
}

/** Every lab on disk with its region names, sorted by lesson and then framework. */
export function listLabs(root = projectRoot()): LabInfo[] {
  const labs: LabInfo[] = [];
  for (const framework of FRAMEWORKS) {
    const folder = join(root, 'labs', framework);
    if (!existsSync(folder)) continue;
    for (const entry of readdirSync(folder)) {
      const id = entry.replace(/\.py$/, '');
      if (id === entry || !LESSON_ID.test(id)) continue;
      const file = `labs/${framework}/${entry}`;
      const regions = [...parseRegions(readFileSync(join(folder, entry), 'utf8'), file).keys()];
      labs.push({ framework, id, file, regions });
    }
  }
  return labs.sort((a, b) => a.id.localeCompare(b.id) || a.framework.localeCompare(b.framework));
}
