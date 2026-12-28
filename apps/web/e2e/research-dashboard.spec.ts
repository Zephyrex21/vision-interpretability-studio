import { test, expect } from './fixtures';

test('research dashboard switches evidence views, changes model matrix and exports without inference', async ({
  page,
}) => {
  const weights: string[] = [];
  page.on('request', (req) => {
    if (
      /\/models\/(model_gradcam\.onnx|compact-cnn\.json|pooled-mlp\.json|tfjs\/weights\.bin)/.test(
        req.url(),
      )
    )
      weights.push(req.url());
  });
  await page.goto('/app?tab=research');
  await expect(
    page.getByRole('heading', { name: 'Research dashboard', exact: true }),
  ).toBeVisible();
  await expect(page.getByText('Validation evidence · not an independent test')).toBeVisible();
  await page.getByRole('button', { name: 'Classification', exact: true }).click();
  const matrix = page.getByTestId('research-confusion');
  await expect(matrix).toBeVisible();
  await expect(
    matrix.getByRole('button', { name: 'tench predicted as tench: 48 images', exact: true }),
  ).toBeVisible();
  await page.getByLabel('Model', { exact: true }).selectOption('compact-cnn');
  await expect(matrix.locator('caption')).toContainText('Compact CNN');
  await page.getByLabel('Row percentages').check();
  await matrix.getByRole('button', { name: /tench predicted as tench:/ }).click();
  await expect(matrix.getByText(/tench → tench/)).toBeVisible();
  await page.getByRole('button', { name: 'Explanations', exact: true }).click();
  await page.getByRole('button', { name: 'Deletion', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Deletion response' })).toBeVisible();
  await page.getByRole('button', { name: 'Robustness', exact: true }).click();
  await page.getByRole('button', { name: 'FGSM · 10', exact: true }).click();
  await expect(page.getByText('ε = 0.03', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Evidence', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Reproduction sources' })).toBeVisible();
  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export research JSON' }).click();
  expect((await download).suggestedFilename()).toBe('vision-studio-research-dashboard.json');
  expect(weights).toEqual([]);
});
