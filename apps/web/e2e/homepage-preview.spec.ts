import { expect, test } from '@playwright/test';

test('neural hero, theme and mobile layout work without downloading models', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const modelRequests: string[] = [];
  page.on('request', (request) => {
    if (/model_gradcam\.onnx|weights\.bin/.test(request.url())) {
      modelRequests.push(request.url());
    }
  });
  await page.goto('/');
  await expect(page.getByRole('heading', { name: /see beyond the prediction/i })).toBeVisible();
  await expect(page.getByTestId('neural-network-visual').locator('canvas')).toBeVisible();
  await expect(page.getByText('Illustrative neural signal flow')).toBeVisible();
  const launchLinks = page.getByRole('link', { name: 'Launch the Studio', exact: true });
  await expect(launchLinks).toHaveCount(2);
  for (const link of await launchLinks.all()) {
    await expect(link).toHaveAttribute('href', '/app');
  }
  await expect(page.locator('link[rel="icon"]')).toHaveAttribute('href', '/favicon.svg?v=2');
  await expect(page.getByTestId('rotating-headline')).toHaveText('the pixels.', {
    timeout: 7000,
  });
  const themeBefore = await page.locator('html').getAttribute('data-theme');
  await page.getByRole('button', { name: /switch to .* theme/i }).click();
  await expect(page.locator('html')).not.toHaveAttribute('data-theme', themeBefore ?? '');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  );
  expect(modelRequests).toEqual([]);
});
