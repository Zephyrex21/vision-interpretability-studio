import { defineConfig, devices } from '@playwright/test';

// Opt-in production check, never deploys or changes remote state.
export default defineConfig({
  testDir: './e2e',
  testMatch: /release-smoke\.spec\.ts/,
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 15_000 },
  reporter: 'list',
  use: {
    ...devices['Desktop Chrome'],
    baseURL: 'https://vision-interpretability-studio.vercel.app',
    trace: 'retain-on-failure',
  },
});
