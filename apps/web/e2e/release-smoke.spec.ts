import { test, expect } from './fixtures';

test('release journey: read evidence without weights, then run genuine inference', async ({
  page,
}) => {
  const weightRequests: string[] = [];
  const errors: string[] = [];
  page.on('request', (request) => {
    if (
      /\/models\/(model_gradcam\.onnx|compact-cnn\.json|pooled-mlp\.json|tfjs\/weights\.bin)/.test(
        request.url(),
      )
    ) {
      weightRequests.push(request.url());
    }
  });
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/app?tab=research');
  await expect(
    page.getByRole('heading', { name: 'Research dashboard', exact: true }),
  ).toBeVisible();
  await page.getByRole('button', { name: 'Classification', exact: true }).click();
  await page.getByLabel('Model', { exact: true }).selectOption('compact-cnn');
  await expect(page.getByRole('table', { name: 'Confusion matrix, Compact CNN' })).toBeVisible();
  expect(weightRequests).toEqual([]);

  await page.getByTestId('tab-gradcam').click();
  await expect(page.getByTestId('gradcam-result')).toContainText('Chain Saw', {
    ignoreCase: true,
    timeout: 90_000,
  });
  await expect(page.getByTestId('gradcam-canvas')).toBeVisible();
  expect(weightRequests.filter((url) => url.includes('model_gradcam.onnx'))).toHaveLength(1);
  await page.getByRole('button', { name: /Use sample image: parachute/i }).click();
  await expect(page.getByTestId('gradcam-result')).toContainText('parachute', {
    ignoreCase: true,
    timeout: 30_000,
  });
  expect(weightRequests.filter((url) => url.includes('model_gradcam.onnx'))).toHaveLength(1);
  expect(errors).toEqual([]);
});
