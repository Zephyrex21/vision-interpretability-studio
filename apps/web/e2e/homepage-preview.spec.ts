import { expect, test } from '@playwright/test';

test('homepage preview, theme and mobile layout work without downloading models', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const modelRequests: string[] = [];
  page.on('request', (request) => {
    if (/model_gradcam\.onnx|weights\.bin/.test(request.url())) {
      modelRequests.push(request.url());
    }
  });
  await page.goto('/');
  await expect(page.getByRole('heading', { name: /see beyond the prediction/i })).toBeVisible();
  const original = page.getByRole('button', { name: 'Original', exact: true });
  const explanation = page.getByRole('button', { name: 'Explanation', exact: true });
  await expect(explanation).toHaveAttribute('aria-pressed', 'true');
  await original.click();
  await expect(original).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByText('Original sample', { exact: true })).toBeVisible();
  await explanation.click();
  await expect(explanation).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('link', { name: /compare live/i })).toHaveAttribute(
    'href',
    '/app?tab=compare',
  );
  const themeBefore = await page.locator('html').getAttribute('data-theme');
  await page.getByRole('button', { name: /switch to .* theme/i }).click();
  await expect(page.locator('html')).not.toHaveAttribute('data-theme', themeBefore ?? '');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );
  expect(modelRequests).toEqual([]);
});
