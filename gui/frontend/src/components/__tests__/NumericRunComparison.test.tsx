import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import NumericRunComparison from '../NumericRunComparison'
import type { EducationRun } from '../../services/education'

function run(id: string): EducationRun {
  return {
    id, status: 'completed', events: [],
    request: {
      graph: { nodes: [{ id: 'input', kind: 'input', params: { features: 64 } }, { id: 'linear', kind: 'linear', params: { in_features: 64, out_features: 10 } }], edges: [{ source: 'input', target: 'linear' }] },
      task: { dataset: 'digits' },
      training: { optimizer: 'sgd', learning_rate: 0.05, weight_decay: 0, seed: 42, batch_size: 32, epochs: 2, device: 'cpu' },
    },
    result: { epoch: 2, step: 80, evaluation: { train: { loss: 0.8, accuracy: 0.8 }, validation: { loss: 1, accuracy: 0.75 } } },
  }
}
function report(a: EducationRun, b: EducationRun) {
  return {
    run_a: a.id, run_b: b.id, metrics_comparable: true,
    checks: { dataset_fingerprint: { status: 'equal' } },
    metrics: Object.fromEntries(['train', 'validation'].map(split => [split, { comparable: true, values: {
      loss: { a: a.result!.evaluation[split].loss, b: b.result!.evaluation[split].loss, delta: b.result!.evaluation[split].loss - a.result!.evaluation[split].loss },
      accuracy: { a: a.result!.evaluation[split].accuracy, b: b.result!.evaluation[split].accuracy, delta: b.result!.evaluation[split].accuracy - a.result!.evaluation[split].accuracy },
    } }])),
  }
}
const cells = (name: string | RegExp) => within(screen.getByRole('row', { name })).getAllByRole('cell').map(cell => cell.textContent)

describe('NumericRunComparison', () => {
  it('shows both recorded settings, counts and measurements with selected/comparison labels', () => {
    const a = run('aaaaaaaa-full-id'), b = run('bbbbbbbb-full-id')
    Object.assign(b.request!.training, { optimizer: 'adam', learning_rate: 0.001, weight_decay: 0.01, seed: 43, batch_size: 16, epochs: 10 })
    Object.assign(b.result!, { epoch: 10, step: 800 })
    b.result!.evaluation.validation = { loss: 0.9, accuracy: 0.77 }
    render(<NumericRunComparison a={a} b={b} report={report(a, b)} locale="fr" />)
    expect(screen.getByText('A : tentative sélectionnée · B : tentative comparée')).toBeTruthy()
    expect(screen.getByTitle(a.id).textContent).toBe('aaaaaaaa')
    expect(screen.getByTitle(b.id).textContent).toBe('bbbbbbbb')
    expect(cells('Optimiseur sgd adam —')).toEqual(['sgd', 'adam', '—'])
    expect(cells('Taux d’apprentissage 0,05 0,001 —')).toEqual(['0,05', '0,001', '—'])
    expect(cells('Pénalité des poids 0 0,01 —')).toEqual(['0', '0,01', '—'])
    expect(cells('Graine aléatoire 42 43 —')).toEqual(['42', '43', '—'])
    expect(cells('Taille de batch 32 16 —')).toEqual(['32', '16', '—'])
    expect(cells('Époques demandées 2 10 —')).toEqual(['2', '10', '—'])
    expect(cells('Mises à jour effectuées 80 800 —')).toEqual(['80', '800', '—'])
    expect(cells('Validation · perte 1 0,9 -0,1')).toEqual(['1', '0,9', '-0,1'])
    expect(cells(/^Validation · exactitude/)).toEqual(['75 %', '77 %', '+2 pts'])
    expect(screen.getByText(/Si plusieurs réglages changent/)).toBeTruthy()
    expect(screen.getByText(/Réglages enregistrés différents/).textContent).toContain('Optimiseur, Taux d’apprentissage')
    expect(screen.queryByText(/perplex/i)).toBeNull()
  })

  it('hides numeric differences when data or protocol are not comparable even if a delta was supplied', () => {
    const a = run('a'), b = run('b'), saved = report(a, b)
    saved.metrics_comparable = false
    saved.checks.dataset_fingerprint.status = 'different'
    saved.metrics.validation.values.loss.delta = 123
    render(<NumericRunComparison a={a} b={b} report={saved} locale="en" />)
    expect(screen.getByRole('status').textContent).toContain('Data or their split differ')
    expect(cells('Validation · loss 1 1 —')).toEqual(['1', '1', '—'])
    expect(screen.queryByText('123')).toBeNull()
  })

  it('leaves absent settings unknown instead of injecting seed or training defaults', () => {
    const a = run('a'), b = run('b')
    delete a.request!.training.seed
    delete b.request!.training.seed
    delete a.request!.training.optimizer
    delete b.request!.training.optimizer
    render(<NumericRunComparison a={a} b={b} locale="en" />)
    expect(cells('Random seed — — —')).toEqual(['—', '—', '—'])
    expect(cells('Optimizer — — —')).toEqual(['—', '—', '—'])
    expect(screen.getByRole('status').textContent).toContain('Data compatibility is unknown')
    expect(screen.getByText(/their equality cannot be established/)).toBeTruthy()
    expect(screen.queryByText('42')).toBeNull()
  })

  it('requires an explicitly comparable split and finite delta, and does not display unrecorded metrics', () => {
    const a = run('a'), b = run('b'), saved = report(a, b)
    saved.metrics.validation.comparable = false
    saved.metrics.train.values.loss.delta = Number.NaN
    delete a.result!.evaluation.train.accuracy
    render(<NumericRunComparison a={a} b={b} report={saved} locale="en" />)
    expect(cells('Validation · loss 1 1 —')).toEqual(['1', '1', '—'])
    expect(cells('Training · loss 0.8 0.8 —')).toEqual(['0.8', '0.8', '—'])
    expect(cells('Training · accuracy — 80% —')).toEqual(['—', '80%', '—'])
    expect(screen.queryByText('NaN')).toBeNull()
  })

  it('rejects a stale report bound to another pair', () => {
    const a = run('a'), b = run('b'), saved = report(a, b)
    saved.run_b = 'another-run'
    render(<NumericRunComparison a={a} b={b} report={saved} locale="en" />)
    expect(screen.getByRole('status').textContent).toContain('Data compatibility is unknown')
    expect(cells('Validation · loss 1 1 —')).toEqual(['1', '1', '—'])
  })

  it('describes architecture differences while ignoring canvas positions and arbitrary node IDs', () => {
    const a = run('a'), b = run('b')
    b.request!.graph.nodes[0].id = 'new-input'
    b.request!.graph.nodes[1].id = 'new-linear'
    b.request!.graph.nodes[1].position = { x: 100, y: 200 }
    b.request!.graph.edges = [{ source: 'new-input', target: 'new-linear' }]
    b.request!.graph.nodes.reverse()
    const { rerender } = render(<NumericRunComparison a={a} b={b} report={report(a, b)} locale="en" />)
    expect(screen.getByText('Recorded construction matches, excluding brick placement.')).toBeTruthy()
    expect(screen.getAllByText('64 inputs · 64 → 10')).toHaveLength(2)
    b.request!.graph.nodes[0].params.out_features = 12
    rerender(<NumericRunComparison a={a} b={b} report={report(a, b)} locale="en" />)
    expect(screen.getByText('Recorded constructions differ.')).toBeTruthy()
    expect(screen.getByText('64 inputs · 64 → 12')).toBeTruthy()
  })
})
