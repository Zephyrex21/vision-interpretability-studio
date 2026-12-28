import { test, expect } from './fixtures';

test('changes selected regions, runs real predictions, sweeps and invalidates old results', async ({
  page,
}) => {
  await page.goto('/app?tab=what-if');
  await expect(page.getByRole('heading', { name: 'What if the image changed?' })).toBeVisible();
  await expect(page.getByTestId('what-if-preview')).toBeVisible({ timeout: 90_000 });
  await page.getByRole('button', { name: 'Clear', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Test change', exact: true })).toBeDisabled();
  const region = page.getByRole('button', { name: 'Region row 1 column 1', exact: true });
  await region.click();
  await expect(region).toHaveAttribute('aria-pressed', 'true');
  const preview = page.getByTestId('what-if-preview');
  const strong = await preview.getAttribute('src');
  await page.getByRole('button', { name: 'Mild', exact: true }).click();
  await expect(preview).not.toHaveAttribute('src', strong!);
  await page.getByRole('button', { name: 'Test change', exact: true }).click();
  await expect(page.getByTestId('what-if-result')).toContainText('percentage points', {
    timeout: 30_000,
  });
  await page.getByRole('button', { name: 'Darken', exact: false }).click();
  await expect(page.getByTestId('what-if-result')).toHaveCount(0);
  await page.getByRole('button', { name: 'Test all strengths', exact: true }).click();
  await expect(page.getByTestId('what-if-sweep')).toContainText('40% brightness', {
    timeout: 30_000,
  });
  await page.getByLabel('Shared image', { exact: true }).selectOption('sample_01_parachute.jpg');
  await expect(page.getByTestId('what-if-sweep')).toHaveCount(0);
});
