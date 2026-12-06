import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import TrainingBatchOverview from '../TrainingBatchOverview'
import type { EducationRun } from '../../services/education'

const run = (overrides: Partial<EducationRun> = {}): EducationRun => ({
  id: 'recorded-training', status: 'completed',
  request: { graph: { nodes: [], edges: [] }, task: {}, training: { batch_size: 64, epochs: 3 } },
  events: [
    { type: 'dataset', splits: { train: 54_000 } },
    { type: 'metric', step: 0, epoch: 0, train_count: 54_000 },
    { type: 'observation', step: 1, epoch: 1, batch_size: 64 },
    { type: 'metric', step: 844, epoch: 1 },
    { type: 'observation', step: 845, epoch: 2, batch_size: 64 },
  ], ...overrides,
})
const text = (label: string) => screen.getByLabelText(label).textContent

describe('TrainingBatchOverview', () => {
  it('derives batch counts and the total target from the saved training request', () => {
    const recorded = run()
    const before = JSON.stringify(recorded)
    const { rerender } = render(<TrainingBatchOverview run={recorded} locale="en"/>)
    expect(text('Training examples')).toBe('54,000')
    expect(text('Recorded batch size')).toBe('64')
    expect(text('Batches per epoch')).toBe('844')
    expect(text('Planned updates')).toBe('2,532')
    expect(text('Latest recorded update')).toBe('845')
    expect(screen.getByText(/first batch of each epoch/)).toBeTruthy()
    expect(JSON.stringify(recorded)).toBe(before)
    rerender(<TrainingBatchOverview run={run({ events: [...recorded.events, { type: 'metric', step: 2532, epoch: 3 }] })} locale="en"/>)
    expect(text('Latest recorded update')).toBe('2,532')
  })

  it('uses the exact training count from metrics when dataset metadata is missing and retains resumed steps', () => {
    render(<TrainingBatchOverview run={run({
      request: { graph: { nodes: [], edges: [] }, task: {}, training: { batch_size: 64, epochs: 500 } },
      events: [
      { type: 'resumed', step: 800, next_batch: 800 },
      { type: 'metric', step: 800, evaluation_stage: 'resumed_checkpoint', train_count: 100 },
      { type: 'observation', step: 801, epoch: 401 },
    ] })} locale="en"/>)
    expect(text('Training examples')).toBe('100')
    expect(text('Batches per epoch')).toBe('2')
    expect(text('Latest recorded update')).toBe('801')
  })

  it('does not infer training counts from displayed examples or use missing settings as defaults', () => {
    render(<TrainingBatchOverview run={run({ request: undefined, events: [
      { type: 'dataset', examples: [{}, {}], total_examples: 70_000 },
      { type: 'checkpoint', step: 99 },
    ] })} locale="en"/>)
    expect(text('Training examples')).toBe('—')
    expect(text('Recorded batch size')).toBe('—')
    expect(text('Batches per epoch')).toBe('—')
    expect(text('Latest recorded update')).toBe('—')
    expect(screen.queryByLabelText('Planned updates')).toBeNull()
  })

  it('rejects invalid counts without hiding a recorded zero before the first update', () => {
    render(<TrainingBatchOverview run={run({
      request: { graph: { nodes: [], edges: [] }, task: {}, training: { batch_size: 0, epochs: 2.5 } },
      events: [
        { type: 'dataset', splits: { train: null } },
        { type: 'metric', train_count: 100, step: 0 },
        { type: 'observation', step: NaN },
        { type: 'observation', step: -1 },
        { type: 'metric', step: '900' },
      ],
    })} locale="en"/>)
    expect(text('Training examples')).toBe('100')
    expect(text('Recorded batch size')).toBe('—')
    expect(text('Batches per epoch')).toBe('—')
    expect(text('Latest recorded update')).toBe('0')
    expect(screen.queryByLabelText('Planned updates')).toBeNull()
  })

  it('explains the batch cycle and epoch in French with recorded counters', () => {
    render(<TrainingBatchOverview run={run()} locale="fr"/>)
    expect(screen.getByRole('region', { name: 'Des batchs aux mises à jour' })).toBeTruthy()
    expect(text('Taille de batch enregistrée')).toBe('64')
    expect(text('Dernière mise à jour suivie')).toBe('845')
    expect(screen.getByText('Prédictions du batch → perte moyenne → gradients → mise à jour des poids → batch suivant')).toBeTruthy()
    expect(screen.getByText(/Une époque correspond à un passage/)).toBeTruthy()
  })
})
