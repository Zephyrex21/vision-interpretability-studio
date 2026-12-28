import { test, expect } from './fixtures';

test('compares three real models and renders compact CNN attribution', async ({ page }) => {
  await page.goto('/app?tab=model-lab');
  await page.getByLabel('Explanation model').selectOption('compact-cnn');
  await expect(page.getByRole('option', { name: 'Integrated Gradients' })).toHaveAttribute(
    'disabled',
    '',
  );
  await page.getByRole('button', { name: 'Run comparison' }).click();
  const results = page.getByTestId('model-lab-results');
  await expect(results.getByRole('heading', { name: 'Compact CNN', exact: true })).toBeVisible({
    timeout: 90_000,
  });
  await expect(results.getByRole('heading', { name: 'ResNet-18', exact: true })).toBeVisible();
  await expect(results.getByRole('heading', { name: 'Pooled MLP', exact: true })).toBeVisible();
  await expect(page.getByText('Grad-CAM ·', { exact: false })).toBeVisible();
});
