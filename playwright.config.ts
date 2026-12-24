import { defineConfig, devices } from '@playwright/test';
import { BASE, DIST, PORT } from './tests/e2e/site';

/**
 * Browser tests against a finished build. Build with a base path, because that is how GitHub Pages
 * serves the site and because a link that forgets the base path only breaks then:
 *
 *   BASE_PATH=/hands-on-dl python3 tools/withlock.py build 1 -- npm run build
 *   python3 tools/withlock.py chrome 2 -- npx playwright test --grep-invert @network
 *
 * HODL_DIST tests another folder than dist, HODL_PORT uses another port.
 */
const CI = Boolean(process.env.CI);
const address = `http://127.0.0.1:${PORT}${BASE}/`;

export default defineConfig({
  testDir: 'tests/e2e',
  fullyParallel: true,
  forbidOnly: CI,
  // One retry, so that a trace of the failure exists. A test that needs it is reported as flaky.
  retries: CI ? 1 : 0,
  workers: CI ? 4 : 2,
  timeout: 45_000,
  expect: { timeout: 7_500 },
  reporter: CI ? [['list'], ['github'], ['html', { open: 'never' }]] : [['list']],
  use: {
    baseURL: address,
    // Animation makes tests slow and unsure. The rules for people who ask for less motion are tested with it.
    contextOptions: { reducedMotion: 'reduce' },
    trace: CI ? 'on-first-retry' : 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1280, height: 800 } } },
    // 360 px is the narrowest width that the contract promises.
    { name: 'phone', use: { ...devices['Pixel 5'], viewport: { width: 360, height: 740 } } },
  ],
  webServer: {
    command: `node tests/e2e/serve.mjs ${JSON.stringify(DIST)} ${PORT}`,
    url: address,
    reuseExistingServer: false,
    timeout: 15_000,
  },
});
