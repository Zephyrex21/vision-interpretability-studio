import { test, expect } from './fixtures';

test('mobile navigation fits and guided examples retain their shared image across history', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/app?tab=research');
  const nav = page.getByRole('navigation', { name: 'Visualization mode' });
  await expect(nav.getByRole('button')).toHaveCount(10);
  const bounds = await nav.evaluate((el) => {
    const rect = el.getBoundingClientRect();
    return {
      fits: rect.left >= 0 && rect.right <= window.innerWidth,
      buttonsFit: [...el.querySelectorAll('button')].every((button) => {
        const r = button.getBoundingClientRect();
        return r.left >= 0 && r.right <= window.innerWidth && r.height >= 44;
      }),
    };
  });
  expect(bounds).toEqual({ fits: true, buttonsFit: true });
  await page.getByText('Guided examples', { exact: true }).click();
  await page.getByRole('button', { name: 'Hide parts of a dog' }).click();
  await expect(page).toHaveURL(/tab=what-if/);
  await expect(page.getByLabel('Shared image', { exact: true })).toHaveValue(
    'sample_02_English_springer.jpg',
  );
  await page.goBack();
  await expect(page.getByTestId('tab-research')).toHaveAttribute('aria-pressed', 'true');
  await page.goForward();
  await expect(page.getByTestId('tab-what-if')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByLabel('Shared image', { exact: true })).toHaveValue(
    'sample_02_English_springer.jpg',
  );
});
