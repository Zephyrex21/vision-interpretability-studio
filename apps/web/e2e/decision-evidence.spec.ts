import { test, expect } from './fixtures';

test('explains a real prediction and compares equal-area masks on the chosen class', async ({
  page,
}) => {
  await page.goto('/app');
  await expect(page.getByTestId('gradcam-result')).toBeVisible({ timeout: 90_000 });
  await expect(page.getByTestId('gradcam-result')).toContainText('next closest class');
  await page.getByRole('button', { name: 'Original crop', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Original crop', exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  await page.getByRole('button', { name: 'Heatmap', exact: true }).click();
  await page.getByRole('button', { name: 'Test highlighted regions', exact: true }).click();
  const result = page.getByTestId('region-evidence-result');
  await expect(result).toBeVisible({ timeout: 30_000 });
  await expect(result).toContainText('Both masks cover 20%');
  await expect(result.getByRole('img')).toHaveCount(3);
  await expect(result).toContainText('not proof');
  await page
    .getByLabel('Explanation detail')
    .getByRole('button', { name: 'Research', exact: true })
    .click();
  await expect(result).toContainText('Signed score drop');
  await page.getByRole('button', { name: /Use sample image: parachute/i }).click();
  await expect(result).toHaveCount(0);
  await expect(page.getByTestId('gradcam-result')).toContainText('parachute', {
    ignoreCase: true,
    timeout: 30_000,
  });
});
