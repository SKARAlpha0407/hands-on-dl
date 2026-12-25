/**
 * Reads the cheatsheet: code from labs/cheatsheet/*.py, and what it printed from labs/cheatsheet/outputs/.
 * labs/cheatsheet/run.py makes the outputs. When the code has changed since, a build fails and the
 * development server says so on the page. Runs at build time only.
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { FRAMEWORKS, parseRegions, parseRun, sourceHash, type Framework, type LabRun } from '../../lib/labs';

const folder = () => join(process.cwd(), 'labs', 'cheatsheet');
const HOW = 'Run .venv/bin/python labs/cheatsheet/run.py.';

/** Stops a build, and only warns while somebody is editing. */
function complain(message: string): void {
  if (import.meta.env?.PROD) throw new Error(message);
  console.warn(message);
}

export interface Snippet { code: string; output: string }
export interface Sheet { regions: Map<string, Snippet>; versions: LabRun['versions'] }

function read(framework: Framework): Sheet {
  const name = `labs/cheatsheet/cheatsheet_${framework}.py`;
  const source = readFileSync(join(process.cwd(), name));
  const output = join(folder(), 'outputs', `${framework}.json`);
  if (!existsSync(output)) throw new Error(`labs/cheatsheet/outputs/${framework}.json does not exist. ${HOW}`);
  const run = parseRun(readFileSync(output, 'utf8'), `labs/cheatsheet/outputs/${framework}.json`);
  if (run.source_sha256 !== sourceHash(source)) complain(`${name} has changed since its output was captured. ${HOW}`);
  const regions = new Map([...parseRegions(source.toString('utf8'), name)].map(([region, code]) => [region, { code, output: run.regions[region]?.stdout.trimEnd() ?? '' }]));
  return { regions, versions: run.versions };
}

export function getSheets(): Record<Framework, Sheet> {
  const sheets = Object.fromEntries(FRAMEWORKS.map((framework) => [framework, read(framework)])) as Record<Framework, Sheet>;
  const [a, b] = FRAMEWORKS.map((framework) => [...sheets[framework].regions.keys()].join());
  if (a !== b) throw new Error('The two files in labs/cheatsheet/ do not have the same regions in the same order.');
  return sheets;
}

/** The default settings that both files look up and print, as rows: what, PyTorch, Keras. */
export function getDefaults(sheets = getSheets()): { what: string; values: Record<Framework, string> }[] {
  const tables = FRAMEWORKS.map((framework) => new Map(sheets[framework].regions.get('defaults')!.output.split('\n').map((line) => {
    const cut = line.lastIndexOf(': ');
    return [line.slice(0, cut), line.slice(cut + 2)] as const;
  })));
  return [...tables[0]!].map(([what, value]) => {
    const other = tables[1]!.get(what);
    if (other === undefined) throw new Error(`labs/cheatsheet: only one file prints the default "${what}".`);
    return { what, values: { pytorch: value.replace(/^torch\./, ''), tensorflow: other } };
  });
}

/** labs/cheatsheet/check_setup.py and what it printed when labs/cheatsheet/run.py last ran it, on our Mac. */
export function getSetupCheck(): { output: string } {
  const source = readFileSync(join(folder(), 'check_setup.py'));
  const kept = JSON.parse(readFileSync(join(folder(), 'outputs', 'check_setup.json'), 'utf8')) as { source_sha256: string; stdout: string };
  if (kept.source_sha256 !== sourceHash(source)) complain(`labs/cheatsheet/check_setup.py has changed since its output was captured. ${HOW}`);
  return { output: kept.stdout.trimEnd() };
}
