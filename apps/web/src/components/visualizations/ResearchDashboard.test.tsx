import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it } from 'vitest';
import { ResearchDashboard } from './ResearchDashboard';
import research from '../../data/researchDashboard.json';

it('switches model metrics, selects a matrix cell, and toggles percentages', async () => {
  const user = userEvent.setup();
  render(<ResearchDashboard />);
  expect(screen.getByText('Validation evidence · not an independent test')).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Classification' }));
  const matrix = screen.getByTestId('research-confusion');
  expect(
    within(matrix).getByRole('button', { name: 'tench predicted as tench: 48 images' }),
  ).toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText('Model'), 'compact-cnn');
  const expected = research.models['compact-cnn'].classification.confusion_matrix[0][0];
  const target = within(matrix).getByRole('button', {
    name: `tench predicted as tench: ${expected} images`,
  });
  await user.click(target);
  expect(target).toHaveAttribute('aria-pressed', 'true');
  await user.click(screen.getByLabelText('Row percentages'));
  expect(target).toHaveTextContent(String(Math.round((expected / 50) * 100)) + '%');
});

it('keeps faithfulness and stress-test protocols separate and provides source hashes', async () => {
  const user = userEvent.setup();
  render(<ResearchDashboard />);
  await user.click(screen.getByRole('button', { name: 'Explanations' }));
  await user.click(screen.getByRole('button', { name: 'Deletion' }));
  expect(screen.getByRole('heading', { name: 'Deletion response' })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Robustness' }));
  await user.click(screen.getByRole('button', { name: 'FGSM · 10' }));
  expect(screen.getByText('ε = 0.03')).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Evidence' }));
  expect(screen.getByRole('heading', { name: 'Reproduction sources' })).toBeInTheDocument();
  expect(screen.getByText('SHA-256: ' + research.sources[0].sha256)).toBeInTheDocument();
});
