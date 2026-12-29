import { test, expect } from './fixtures';

// ONNX IR8/opset11 fixture: ReduceMean over spatial axes, [1,3,32,32] -> [1,3].
// The fixture is a deterministic compatibility probe, not a trained model.
const RGB_MODEL =
  'CAg6igEKOwoFaW5wdXQSBmxvZ2l0cyIKUmVkdWNlTWVhbioNCgRheGVzQgICA6ABByoPCghrZWVwZGltcxgAoAECEhBSR0IgbWVhbiBmaXh0dXJlWh8KBWlucHV0EhYKFAgBEhAKAggBCgIIAwoCCCAKAgggYhgKBmxvZ2l0cxIOCgwIARIICgIIAQoCCANCAhAL';

test('advanced workspace runs real audit, probes, embeddings, runtime and local archive', async ({
  page,
}) => {
  test.setTimeout(180_000);
  await page.goto('/app?tab=intelligence');
  await expect(page.getByRole('heading', { name: 'Intelligence Lab' })).toBeVisible();
  await page.getByRole('button', { name: 'Validation', exact: true }).click();
  await expect(page.getByText('96.0%', { exact: true })).toBeVisible();
  await expect(page.getByTestId('research-attribution')).toContainText('Grad-CAM');
  await page.getByRole('button', { name: 'Audit', exact: true }).click();
  await page.getByRole('button', { name: 'Analyze model decision' }).click();
  await expect(page.getByTestId('intelligence-audit-result')).toContainText('ResNet-18', {
    timeout: 90_000,
  });
  await page.getByRole('button', { name: 'Save audit locally' }).click();
  await page.getByRole('button', { name: 'Unfamiliar inputs' }).click();
  await expect(page.getByTestId('research-ood')).toContainText('0.959');
  await expect(page.getByTestId('research-ood')).toContainText('86/300');
  await page.getByRole('button', { name: 'Run synthetic unfamiliar-input probes' }).click();
  await expect(page.getByTestId('intelligence-probes')).toContainText('Seeded RGB noise', {
    timeout: 30_000,
  });
  await page.getByRole('button', { name: 'Feature space', exact: true }).click();
  await page.getByRole('button', { name: 'Extract & project embeddings' }).click();
  await expect(page.getByTestId('intelligence-features')).toContainText('512', { timeout: 60_000 });
  await page.getByRole('button', { name: 'Runtime', exact: true }).click();
  await page.getByRole('button', { name: 'Benchmark on this device' }).click();
  await expect(page.getByTestId('intelligence-runtime')).toContainText('WASM warm p50', {
    timeout: 30_000,
  });
  await page.getByRole('button', { name: 'Import model', exact: true }).click();
  await page.getByLabel('ONNX model').setInputFiles({
    name: 'rgb-mean.onnx',
    mimeType: 'application/octet-stream',
    buffer: Buffer.from(RGB_MODEL, 'base64'),
  });
  await page.getByLabel('Input size').fill('32');
  await page.getByLabel('Class labels in output order').fill('Red\nGreen\nBlue');
  await page.getByRole('button', { name: 'Inspect & run model' }).click();
  await expect(page.getByTestId('intelligence-custom')).toContainText('rgb-mean.onnx', {
    timeout: 30_000,
  });
  await page.reload();
  await page.getByRole('button', { name: 'Archive', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Remove', exact: true })).toBeVisible();
});
