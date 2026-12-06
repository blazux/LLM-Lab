import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import CurriculumLab from '../CurriculumLab'
import * as api from '../../services/education'
import * as achievements from '../../services/achievements'
import type { EducationProject, EducationRun } from '../../services/education'

vi.mock('../../services/education', () => ({
  listEducationProjects: vi.fn(), saveEducationProject: vi.fn(), listEducationRuns: vi.fn(),
  getEducationRun: vi.fn(), startEducationRun: vi.fn(), stopEducationRun: vi.fn(),
  predictEducationRun: vi.fn(), inspectEducationNeuron: vi.fn(), getEducationArtifact: vi.fn(),
  compareEducationRuns: vi.fn(), getEducationProject: vi.fn(), verifyEducationResume: vi.fn(),
  educationExportUrl: (id: string) => `/api/education/runs/${id}/export`,
  educationLogUrl: (id: string) => `/api/education/runs/${id}/log`,
  previewEducationDataset: vi.fn(), educationError: (error: any) => error?.message || String(error),
}))
vi.mock('../../services/achievements', () => ({ getEducationAchievements: vi.fn(), acknowledgeEducationAchievements: vi.fn() }))
vi.mock('../FlowControls', () => ({ default: () => null }))
vi.mock('reactflow', () => ({
  default: ({ nodes, onNodeClick }: any) => <div>{nodes.map((node: any) => <button key={node.id} onClick={(event) => onNodeClick(event, node)}>{node.data.title} {node.data.summary}</button>)}</div>,
  Handle: () => null, Background: () => null, Controls: () => null, Position: { Left: 'left', Right: 'right' },
  applyNodeChanges: (_: any, nodes: any) => nodes, applyEdgeChanges: (_: any, edges: any) => edges,
}))

function draft(): EducationProject {
  return {
    id: 'chapter-two-project', revision: 1, chapter_id: '02', name: 'Weight study',
    graph: { nodes: [{ id: 'input', kind: 'input', params: { features: 2 } },
      { id: 'scores', kind: 'linear', params: { in_features: 2, out_features: 2 } }],
      edges: [{ source: 'input', target: 'scores' }] },
    task: { dataset: 'circles', normalization: 'unit', noise: 0, train_fraction: .7, validation_fraction: .15 },
    training: { optimizer: 'adam', learning_rate: .9, weight_decay: .2, seed: 42, batch_size: 2, epochs: 2, device: 'cpu' },
  }
}
function savedRun(id: string, optimizer = 'sgd', rate = .05): EducationRun {
  const project = draft()
  return {
    id, project_id: project.id, chapter_id: '02', status: 'completed',
    request: { graph: structuredClone(project.graph), task: structuredClone(project.task),
      training: { ...project.training, optimizer, learning_rate: rate, weight_decay: 0 } },
    events: [{ type: 'checkpoint', artifact: 'checkpoint.pt' },
      { type: 'observation', artifact: 'observations/update-1.json', step: 1, epoch: 1 }],
    result: { checkpoint: 'checkpoint.pt', epoch: 2, step: 10, dataset_fingerprint: 'same-data',
      evaluation: { train: { count: 300, loss: .7, accuracy: .8 },
        validation: { count: 100, loss: .9, accuracy: .75 }, test: { count: 100, loss: 1, accuracy: .7 } } },
  }
}
function capture() {
  return {
    phase: 'training', step: 1, epoch: 1, gradient_scope: 'batch', loss_reduction: 'mean', batch_size: 2,
    update_applied: true, batch_loss: .7,
    sample: { index: 3, label: 0, inputs: [.5, .25], normalized_inputs: [.5, .25], loss: .9,
      logits: [.2, -.1], probabilities: [.5744, .4256] },
    layers: [{ node_id: 'scores', kind: 'linear', activations: [.2, -.1], gradients: [.01, -.01],
      activation_shape: [2, 2], gradient_shape: [2, 2], weight_shape: [2, 2],
      weights_before: [[1.2, -.4], [.1, .2]], weight_gradients: [[.4, .1], [.2, -.3]],
      weights_after: [[1.18, -.405], [.09, .215]],
      bias_before: [0, 0], bias_gradients: [.1, -.1], bias_after: [-.005, .005] }],
  }
}
function comparison(a: EducationRun, b: EducationRun) {
  return { run_a: a.id, run_b: b.id, metrics_comparable: true,
    checks: { dataset_fingerprint: { status: 'equal' } },
    metrics: Object.fromEntries(['train', 'validation'].map(split => [split, { comparable: true, values: {
      loss: { a: a.result!.evaluation[split].loss, b: b.result!.evaluation[split].loss,
        delta: b.result!.evaluation[split].loss - a.result!.evaluation[split].loss },
      accuracy: { a: a.result!.evaluation[split].accuracy, b: b.result!.evaluation[split].accuracy,
        delta: b.result!.evaluation[split].accuracy - a.result!.evaluation[split].accuracy },
    } }])),
  }
}

beforeEach(() => {
  localStorage.clear()
  window.history.replaceState(null, '', '/')
  vi.resetAllMocks()
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  vi.mocked(achievements.getEducationAchievements).mockResolvedValue({ catalog_version: '1', achievements: [], totals: { unlocked: 0, total: 0, secret: 0 } })
  vi.mocked(achievements.acknowledgeEducationAchievements).mockResolvedValue()
  vi.mocked(api.listEducationProjects).mockResolvedValue([])
  vi.mocked(api.getEducationArtifact).mockResolvedValue(capture())
})

async function openStudy(records: EducationRun[]) {
  localStorage.setItem('llmlab-education-draft:02', JSON.stringify(draft()))
  vi.mocked(api.listEducationRuns).mockResolvedValue(records)
  vi.mocked(api.getEducationRun).mockImplementation(async id => records.find(record => record.id === id)!)
  render(<CurriculumLab chapterId="02" />)
  await within(screen.getByLabelText('Entraînement enregistré')).findByRole('option', { name: new RegExp(`^${records[0].id.slice(0, 8)} ·`) })
  fireEvent.change(screen.getByLabelText('Entraînement enregistré'), { target: { value: records[0].id } })
  await screen.findByRole('slider', { name: 'Capture d’entraînement' })
  const calculation = await screen.findByText('Vérifier le calcul de mise à jour', { selector: 'summary' })
  if (!calculation.closest('details')!.open) fireEvent.click(calculation)
}

function chooseComparison(id: string) {
  fireEvent.click(screen.getByText('Comparer des entraînements (facultatif)', { selector: 'summary' }))
  fireEvent.change(screen.getByLabelText('Entraînement de comparaison'), { target: { value: id } })
  fireEvent.click(screen.getByRole('button', { name: 'Superposer et comparer' }))
}

describe('Chapter two numerical learning integration', { timeout: 10_000 }, () => {
  it('uses the captured attempt settings even while its editable draft has another optimizer and learning rate', async () => {
    const saved = savedRun('sgd-run-0001')
    await openStudy([saved])
    expect((screen.getByRole('spinbutton', { name: 'Taux d’apprentissage' }) as HTMLInputElement).value).toBe('0.9')
    expect((screen.getByLabelText('Optimiseur') as HTMLSelectElement).value).toBe('adam')
    fireEvent.change(screen.getByRole('slider', { name: 'Capture d’entraînement' }), { target: { value: '1' } })
    const panel = within(await screen.findByRole('region', { name: 'Suivre une mise à jour' }))
    expect(panel.getByText('SGD sans momentum')).toBeTruthy()
    expect(panel.getByLabelText('Taux d’apprentissage').textContent).toBe('0,05')
    expect(panel.getByLabelText('Poids après enregistré').textContent).toBe('1,18')
    const draftRate = document.getElementById('education-setting-learning_rate') as HTMLInputElement
    fireEvent.change(draftRate, { target: { value: '0.2' } })
    expect(draftRate.value).toBe('0.2')
    expect(panel.getByLabelText('Taux d’apprentissage').textContent).toBe('0,05')
    expect(panel.getByLabelText('Perte de l’exemple affiché').textContent).toBe('0,9')
    expect(panel.getByLabelText('Perte moyenne du batch').textContent).toBe('0,7')
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('keeps missing values at their captured indices when inspecting gradients', async () => {
    const observation = capture()
    observation.layers[0].weight_gradients = [[.4, null], [.2, -.3]] as any
    vi.mocked(api.getEducationArtifact).mockResolvedValue(observation)
    await openStudy([savedRun('sgd-run-0001')])
    fireEvent.change(screen.getByRole('slider', { name: 'Capture d’entraînement' }), { target: { value: '1' } })
    await screen.findByLabelText('Valeur du gradient')
    const row = screen.getByRole('spinbutton', { name: 'Ligne capturée' })
    const column = screen.getByRole('spinbutton', { name: 'Colonne capturée' })
    fireEvent.change(row, { target: { value: '0' } })
    fireEvent.change(column, { target: { value: '1' } })
    expect(screen.getByLabelText('Valeur du gradient').textContent).toBe('Non fini')
    fireEvent.change(row, { target: { value: '1' } })
    fireEvent.change(column, { target: { value: '0' } })
    expect(screen.getByLabelText('Valeur du gradient').textContent).toBe('0,2')
    fireEvent.change(column, { target: { value: '1' } })
    expect(screen.getByLabelText('Valeur du gradient').textContent).toBe('-0,3')
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('renders the saved SGD and Adam settings from the requested comparison, not from the draft', async () => {
    const a = savedRun('sgd-run-0001'), b = savedRun('adam-run-0002', 'adam', .001)
    b.result!.evaluation.validation.loss = .8
    vi.mocked(api.compareEducationRuns).mockResolvedValue(comparison(a, b))
    await openStudy([a, b])
    chooseComparison(b.id)
    const panel = within(await screen.findByRole('region', { name: 'Comparaison des entraînements numériques' }))
    expect(api.compareEducationRuns).toHaveBeenCalledWith(a.id, b.id)
    const row = (name: string) => within(panel.getByRole('rowheader', { name }).closest('tr')!).getAllByRole('cell').map(cell => cell.textContent)
    expect(row('Optimiseur')).toEqual(['sgd', 'adam', '—'])
    expect(row('Taux d’apprentissage')).toEqual(['0,05', '0,001', '—'])
    expect(row('Mises à jour effectuées')).toEqual(['10', '10', '—'])
    expect(row('Validation · perte')).toEqual(['0,9', '0,8', '-0,1'])
    expect(panel.getByText(/Si plusieurs réglages changent/)).toBeTruthy()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it.each(['attempt', 'comparison'] as const)('ignores a late comparison response after the %s selection changes', async changed => {
    const a = savedRun('sgd-run-0001'), b = savedRun('adam-run-0002', 'adam', .001), c = savedRun('third-run-0003', 'sgd', .02)
    let finish!: (value: Record<string, any>) => void
    vi.mocked(api.compareEducationRuns).mockImplementation(() => new Promise(resolve => { finish = resolve }))
    await openStudy([a, b, c])
    chooseComparison(b.id)
    await waitFor(() => expect(api.compareEducationRuns).toHaveBeenCalledWith(a.id, b.id))
    if (changed === 'attempt') {
      fireEvent.change(screen.getByLabelText('Entraînement enregistré'), { target: { value: c.id } })
      await waitFor(() => expect((screen.getByLabelText('Entraînement enregistré') as HTMLSelectElement).value).toBe(c.id))
    } else {
      fireEvent.change(screen.getByLabelText('Entraînement de comparaison'), { target: { value: c.id } })
    }
    await act(async () => { finish(comparison(a, b)) })
    expect(screen.queryByRole('region', { name: 'Comparaison des entraînements numériques' })).toBeNull()
    expect((screen.getByLabelText('Entraînement enregistré') as HTMLSelectElement).value).toBe(changed === 'attempt' ? c.id : a.id)
    expect((screen.getByLabelText('Entraînement de comparaison') as HTMLSelectElement).value).toBe(changed === 'attempt' ? '' : c.id)
    expect(api.compareEducationRuns).toHaveBeenCalledTimes(1)
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })
})
