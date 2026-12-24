import { defineConfig } from 'vitest/config';
import type { Reporter } from 'vitest/node';

const CI = Boolean(process.env.CI);

/**
 * Some tests skip themselves when Python, NumPy or Matplotlib is not installed. That is a kindness on
 * your computer, and a hole in CI: the run would be green although nothing was tested.
 */
const noSkippedTests: Reporter = {
  onTestRunEnd(modules) {
    const skipped = modules.flatMap((module) => [...module.children.allTests('skipped')].map((test) => `${module.relativeModuleId}: ${test.fullName}`));
    if (!skipped.length) return;
    console.error(`\nSkipped tests count as failures in CI. ${skipped.length} did not run:\n  ${skipped.slice(0, 10).join('\n  ')}${skipped.length > 10 ? '\n  ...' : ''}`);
    process.exitCode = 1;
  },
};

export default defineConfig({
  test: {
    include: ['src/**/*.test.ts', 'tests/unit/**/*.test.ts'],
    // Everything that needs a browser or a build is in tests/e2e and runs with Playwright.
    exclude: ['tests/e2e/**', 'node_modules/**', 'dist/**', '.venv/**'],
    environment: 'node',
    // Pure logic, so a slow test is a broken test. A few start a real process and set their own limit.
    testTimeout: 10_000,
    // Several people share one 8 GB machine; CI has its own.
    maxWorkers: CI ? undefined : 4,
    // A lone `it.only` must not turn CI green, and neither must a test that did not run.
    allowOnly: !CI,
    reporters: CI ? ['default', 'github-actions', noSkippedTests] : ['default'],
    restoreMocks: true,
  },
});
