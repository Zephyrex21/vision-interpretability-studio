import { test, expect } from './fixtures';

test('preserves shared sample and target and exports completed experiments', async ({ page }) => {
  await page.goto('/app');
  await expect(page.getByTestId('gradcam-result')).toBeVisible({ timeout: 90_000 });
  await page.getByLabel('Shared image', { exact: true }).selectOption('sample_01_parachute.jpg');
  await expect(page.getByTestId('gradcam-result')).toContainText('parachute', { timeout: 30_000 });
  await page.getByRole('button', { name: 'church', exact: true }).click();
  await expect(page.getByTestId('gradcam-result')).toBeVisible({ timeout: 30_000 });
  await page.getByTestId('tab-model-lab').click();
  await expect(page.getByLabel('Target class')).toHaveValue('4');
  await expect(page.getByLabel('Shared image', { exact: true })).toHaveValue(
    'sample_01_parachute.jpg',
  );
  await page.getByText('Experiment history', { exact: false }).click();
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export JSON' }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe('vision-studio-experiments.json');
});
