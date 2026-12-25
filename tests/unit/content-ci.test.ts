/** Mistakes in the workflows that GitHub accepts without a word. */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parse } from 'yaml';

const FOLDER = '.github/workflows';
const workflows = readdirSync(FOLDER).map((name) => [name, readFileSync(`${FOLDER}/${name}`, 'utf8')] as const);
const actions = readdirSync('.github/actions').map((name) => [name, readFileSync(`.github/actions/${name}/action.yml`, 'utf8')] as const);
const ci = parse(readFileSync(`${FOLDER}/ci.yml`, 'utf8'));
interface Step { name?: string; uses?: string; run?: string; env?: Record<string, string>; with?: Record<string, string> }
const stepsOf = (job: string): Step[] => ci.jobs[job].steps;
const runs = Object.values<{ steps: Step[] }>(ci.jobs).flatMap((job) => job.steps.map((step) => step.run ?? '')).join('\n');

describe('workflows', () => {
  it('all-green waits for every other job, and fails when one of them was skipped', () => {
    const { needs, if: condition, steps } = ci.jobs['all-green'];
    expect([...needs].sort()).toEqual(Object.keys(ci.jobs).filter((name) => name !== 'all-green').sort());
    expect(condition).toBe('always()');
    expect(steps[0].run).toContain('all(.[]; .result == "success")');
  });
  it.each([...workflows, ...actions])('%s pins every action to a commit and says which version that is', (_, text) => {
    const uses = [...text.matchAll(/^\s*-?\s*uses:\s*(.+)$/gm)].map((match) => match[1]!).filter((use) => !use.startsWith('./'));
    for (const use of uses) expect(use).toMatch(/^[\w-]+\/[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+$/);
  });
  it('one action has one version everywhere', () => {
    const versions = new Map<string, Set<string>>();
    for (const [, text] of [...workflows, ...actions]) {
      for (const [, name, version] of text.matchAll(/uses:\s*([\w./-]+)@(\S+)/g)) versions.set(name!, (versions.get(name!) ?? new Set()).add(version!));
    }
    for (const [name, found] of versions) expect([...found], name).toHaveLength(1);
  });
  it.each(workflows)('%s starts with no more rights than reading, and every job has a time limit', (_, text) => {
    const { permissions, jobs } = parse(text);
    expect([{}, { contents: 'read' }]).toContainEqual(permissions);
    for (const [name, job] of Object.entries<any>(jobs)) expect(job['timeout-minutes'], name).toBeGreaterThan(0);
  });
  it.each(workflows)('%s only runs files and scripts that exist', (_, text) => {
    const { scripts } = JSON.parse(readFileSync('package.json', 'utf8'));
    for (const [, file] of text.matchAll(/\b(?:python|node) ([\w./-]+\.(?:py|mjs))/g)) expect(existsSync(file!), file).toBe(true);
    for (const [, script] of text.matchAll(/\bnpm run ([\w:-]+)/g)) expect(scripts, script).toHaveProperty([script!]);
  });
  it('the site is only published after CI passed for a push to main', () => {
    const deploy = parse(readFileSync(`${FOLDER}/deploy.yml`, 'utf8'));
    expect(deploy.on).toEqual({ workflow_run: { workflows: [ci.name], types: ['completed'], branches: ['main'] } });
    for (const part of ["conclusion == 'success'", "event == 'push'", 'head_repository.full_name == github.repository']) expect(deploy.jobs.package.if).toContain(part);
    expect(deploy.jobs.deploy.needs).toBe('package');
    // Each job may do one thing, and nothing of the repository runs next to the right to publish.
    expect(deploy.jobs.package.permissions).toEqual({ actions: 'read' });
    expect(deploy.jobs.deploy.permissions).toEqual({ pages: 'write', 'id-token': 'write' });
    for (const job of Object.values<{ steps: Step[] }>(deploy.jobs)) for (const step of job.steps) expect(step.run).toBeUndefined();
  });
});

describe('what CI checks', () => {
  it.each([
    'npm run check', 'npm test', 'npm run validate', 'npm run build', 'npm run linkcheck', 'npx playwright test --shard',
    'ruff check .', 'ruff format --check .', 'pytest -ra', 'tools/check_browser_exercises.py', 'tools/verify_quiz_numbers.py',
    'tools/build_notebooks.py --check', 'tools/run_labs.py --check-fresh', '--solution', '--check-starters', 'tools/check_api_notes.py',
  ])('%s', (command) => expect(runs).toContain(command));

  it('runs the labs in both frameworks, strictly, and without the internet', () => {
    expect(ci.jobs.labs.strategy.matrix.framework).toEqual(['pytorch', 'tensorflow']);
    const run = stepsOf('labs').find((step) => step.run?.includes('run_labs.py'))!;
    expect(run.run).toMatch(/--smoke --strict/);
    for (const step of [run, ...stepsOf('assignments').filter((each) => each.run)]) {
      // Without NO_PROXY, Python would send requests to a lab's own local server to the dead address too.
      expect(step.env, step.name).toMatchObject({ HTTP_PROXY: 'http://127.0.0.1:9', HTTPS_PROXY: 'http://127.0.0.1:9', NO_PROXY: '127.0.0.1,localhost' });
    }
  });
  it.each([[1, '[1]'], [2, '[1,2]'], [3, '[1,2,3]'], [22, '[1,2,3]']])('shares %i labs out without an empty job', (count, shards) => {
    const { matrix } = ci.jobs.labs.strategy;
    expect([ci.jobs.labs.needs, matrix.shard]).toEqual(['plan', '${{ fromJSON(needs.plan.outputs.shards) }}']);
    expect(stepsOf('labs').find((step) => step.run?.includes('run_labs.py'))!.run).toContain('--shard ${{ matrix.shard }}/${{ needs.plan.outputs.parts }} ');
    const folder = mkdtempSync(join(tmpdir(), 'hodl-ci-'));
    try {
      mkdirSync(join(folder, 'labs/pytorch'), { recursive: true });
      for (let lab = 0; lab < count; lab++) writeFileSync(join(folder, `labs/pytorch/${String(lab).padStart(2, '0')}-x.py`), '');
      const output = join(folder, 'output');
      // The same flags that GitHub gives to bash.
      execFileSync('bash', ['--noprofile', '--norc', '-eo', 'pipefail', '-c', stepsOf('plan').find((step) => step.run)!.run!], { cwd: folder, env: { ...process.env, GITHUB_OUTPUT: output } });
      expect(readFileSync(output, 'utf8')).toBe(`parts=${JSON.parse(shards).length}\nshards=${shards}\n`);
    } finally {
      rmSync(folder, { recursive: true });
    }
  });
  it('has Python ready for the unit tests, which skip a part of themselves without it', () => {
    const steps = stepsOf('python');
    const at = (test: (step: Step) => boolean | undefined) => steps.findIndex(test);
    expect(at((step) => step.uses?.endsWith('/python-env'))).toBeGreaterThan(-1);
    expect(at((step) => step.run === 'npm test')).toBeGreaterThan(at((step) => step.uses?.endsWith('/python-env')));
    expect(runs.match(/npm test/g)).toHaveLength(1);
  });
  it('knows every pinned Python package, so that a job never installs a framework it does not use', () => {
    const [, action] = actions.find(([name]) => name === 'python-env')!;
    const skipped = (framework: string) => new RegExp(`^\\s+${framework}\\) skip='([^']*)'`, 'm').exec(action)![1]!.split('|');
    const pinned = [...readFileSync('requirements.txt', 'utf8').matchAll(/^([\w-]+)==/gm)].map((match) => match[1]!);
    for (const framework of ['pytorch', 'tensorflow', 'none']) for (const name of skipped(framework)) expect(pinned, name).toContain(name);
    expect(skipped('none')).toEqual(expect.arrayContaining(pinned.filter((name) => /torch|tensorflow|keras|onnx|litert/.test(name))));
  });
});
