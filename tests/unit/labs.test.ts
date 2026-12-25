import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { getOutput, getRegion, hasLab, listLabs, outputProblem, parseRegions, parseRun, sourceHash } from '../../src/lib/labs';

const lab = `# %% [markdown]
# # A lab

# %%
import os

# %%
# region data

import torch
x = torch.ones(3)

# endregion

# %%
# region train
for step in range(2):

    print(step)  # region of interest
# %%
print("done")
# endregion
`;

const run = {
  versions: { torch: '2.16.0' },
  python: '3.11.9',
  seconds: 4.2,
  smoke: false,
  source_sha256: sourceHash(Buffer.from(lab)),
  regions: { data: { stdout: 'hi\n', figures: [{ file: 'data-1.png', alt: 'Three points' }] } },
};

describe('parseRegions', () => {
  it('returns the code of each region without the lines around it', () => {
    const regions = parseRegions(lab);
    expect([...regions.keys()]).toEqual(['data', 'train']);
    expect(regions.get('data')).toBe('import torch\nx = torch.ones(3)');
  });

  it('keeps indentation and blank lines, and drops cell markers', () => {
    expect(parseRegions(lab).get('train')).toBe(
      'for step in range(2):\n\n    print(step)  # region of interest\nprint("done")',
    );
  });

  it('reads files with Windows line endings', () => {
    expect(parseRegions(lab.replaceAll('\n', '\r\n')).get('data')).toBe('import torch\nx = torch.ones(3)');
  });

  it.each([
    ['nested regions', '# region a\n# region b\n# endregion\n# endregion', /lab\.py:2: region "b" starts inside region "a"/],
    ['a region left open', 'x = 1\n# region a\ny = 2', /lab\.py:2: region "a" is never closed/],
    ['an end without a start', '# endregion', /lab\.py:1: "# endregion" without a region/],
    ['a repeated name', '# region a\n# endregion\n# region a\n# endregion', /lab\.py:3: there are two regions called "a"/],
    ['a missing name', '# region\n# endregion', /lab\.py:1: "" is not a region name/],
  ])('rejects %s and names the line', (_what, source, message) => {
    expect(() => parseRegions(source, 'lab.py')).toThrow(message);
  });
});

describe('parseRun', () => {
  it('reads a captured run', () => {
    expect(parseRun(JSON.stringify(run))).toMatchObject(run);
  });

  it('knows how large the text of a figure is, once a run has measured it', () => {
    const measured = structuredClone(run) as any;
    measured.regions.data.figures[0].text_px = 38.9;
    expect(parseRun(JSON.stringify(measured)).regions.data!.figures[0]!.textPx).toBe(38.9);
    expect(parseRun(JSON.stringify(run)).regions.data!.figures[0]!.textPx).toBeNull();
  });

  it('keeps only the file name of a figure', () => {
    const nested = structuredClone(run);
    nested.regions.data.figures[0]!.file = '04-gradient-descent/data-1.png';
    expect(parseRun(JSON.stringify(nested)).regions.data!.figures[0]!.file).toBe('data-1.png');
  });

  it('marks a smoke run, so that it is never shown as the real thing', () => {
    expect(parseRun(JSON.stringify({ ...run, smoke: true })).smoke).toBe(true);
  });

  it.each([
    ['broken JSON', '{', /not valid JSON/],
    ['no versions', JSON.stringify({ ...run, versions: {} }), /"versions" is missing/],
    ['a figure without alt text', JSON.stringify({ ...run, regions: { data: { stdout: '', figures: [{ file: 'a.png', alt: ' ' }] } } }), /a\.png in region "data" has no alt text/],
  ])('rejects %s', (_what, json, message) => {
    expect(() => parseRun(json, 'out.json')).toThrow(message);
  });
});

describe('files on disk', () => {
  const root = mkdtempSync(join(tmpdir(), 'hodl-labs-'));
  beforeAll(() => {
    mkdirSync(join(root, 'labs/pytorch'), { recursive: true });
    mkdirSync(join(root, 'labs/outputs/pytorch'), { recursive: true });
    writeFileSync(join(root, 'labs/pytorch/04-gradient-descent.py'), lab);
    writeFileSync(join(root, 'labs/pytorch/helpers.py'), 'not a lab');
    writeFileSync(join(root, 'labs/outputs/pytorch/04-gradient-descent.json'), JSON.stringify(run));
  });
  afterAll(() => rmSync(root, { recursive: true, force: true }));

  it('finds a region', () => {
    expect(getRegion('pytorch', '04-gradient-descent', 'data', root)).toContain('torch.ones');
  });

  it('says which regions exist when the name is wrong', () => {
    expect(() => getRegion('pytorch', '04-gradient-descent', 'dta', root)).toThrow(/no region "dta".*data, train/);
  });

  it('says which file is missing', () => {
    expect(() => getRegion('tensorflow', '04-gradient-descent', 'data', root)).toThrow(/tensorflow.04-gradient-descent\.py does not exist/);
    expect(hasLab('tensorflow', '04-gradient-descent', root)).toBe(false);
  });

  it('returns null, not an error, when a lab has not been run', () => {
    expect(getOutput('tensorflow', '04-gradient-descent', root)).toBeNull();
    expect(getOutput('pytorch', '04-gradient-descent', root)?.regions.data?.stdout).toBe('hi\n');
  });

  it('says why an output cannot be shown', () => {
    const id = '04-gradient-descent';
    const json = join(root, `labs/outputs/pytorch/${id}.json`);
    const why = (change: object, region = 'data') => {
      writeFileSync(json, JSON.stringify({ ...run, ...change }));
      return outputProblem('pytorch', id, region, root);
    };
    expect(outputProblem('tensorflow', id, 'data', root)).toMatch(/does not exist/);
    expect(why({})).toMatch(/data-1\.png does not exist/);
    mkdirSync(join(root, `labs/outputs/pytorch/${id}`));
    writeFileSync(join(root, `labs/outputs/pytorch/${id}/data-1.png`), '');
    expect(why({}, 'train')).toMatch(/has no region "train"/);
    expect(why({ smoke: true })).toMatch(/smoke run/);
    expect(why({ source_sha256: '0'.repeat(64) })).toMatch(/has changed since/);
    expect(why({ source_sha256: undefined })).toMatch(/has changed since/);
    expect(why({})).toBeNull();
  });

  it('lists labs, and skips files that are not lessons', () => {
    expect(listLabs(root)).toEqual([
      { framework: 'pytorch', id: '04-gradient-descent', file: 'labs/pytorch/04-gradient-descent.py', regions: ['data', 'train'] },
    ]);
  });
});
