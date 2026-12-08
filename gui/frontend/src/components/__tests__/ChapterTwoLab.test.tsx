import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { resetCurriculumTestStore } from '../../test-curriculum-store'

import * as api from '../../services/education'
import * as achievements from '../../services/achievements'
import type { EducationProject, EducationRun } from '../../services/education'

let CurriculumLab: typeof import('../CurriculumLab')['default']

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
    graph: { nodes: [{ id: 'input', kind: 'input', params: { features: 784 } },
      { id: 'scores', kind: 'linear', params: { in_features: 784, out_features: 10 } }],
      edges: [{ source: 'input', target: 'scores' }] },
    task: { dataset: 'mnist', normalization: 'unit', noise: 0, train_fraction: .7, validation_fraction: .15 },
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
async function openStudy(records: EducationRun[]) {
  localStorage.setItem('llmlab-education-draft:02', JSON.stringify(draft()))
  vi.mocked(api.listEducationProjects).mockResolvedValue([structuredClone(draft())])
  vi.mocked(api.listEducationRuns).mockResolvedValue(records)
  vi.mocked(api.getEducationRun).mockImplementation(async id => records.find(record => record.id === id)!)
  render(<CurriculumLab chapterId="02"/>)
  await waitFor(() => expect(api.getEducationRun).toHaveBeenCalledWith(records[0].id))
  await screen.findByRole('slider', { name: 'Capture d’entraînement' })
}

beforeEach(async () => {
  localStorage.clear()
  window.history.replaceState(null, '', '/')
  vi.clearAllMocks()
  await resetCurriculumTestStore()
  CurriculumLab = (await import('../CurriculumLab')).default
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  vi.mocked(achievements.getEducationAchievements).mockResolvedValue({ catalog_version: '1', achievements: [], totals: { unlocked: 0, total: 0, secret: 0 } })
  vi.mocked(achievements.acknowledgeEducationAchievements).mockResolvedValue()
  vi.mocked(api.listEducationProjects).mockResolvedValue([])
  vi.mocked(api.getEducationProject).mockImplementation(async () => structuredClone(draft()))
  vi.mocked(api.saveEducationProject).mockImplementation(async project => ({ ...structuredClone(project), id: project.id || 'new-chapter-two', revision: (project.revision || 0) + 1 }))
  vi.mocked(api.listEducationRuns).mockResolvedValue([])
  vi.mocked(api.getEducationArtifact).mockReset().mockResolvedValue(capture())
})

describe('Chapter two numerical learning integration', () => {
  it('uses the captured SGD settings while the editable draft selects Adam and another learning rate', async () => {
    await openStudy([savedRun('sgd-run-0001')])
    expect((screen.getByRole('spinbutton', { name: 'Taux d’apprentissage' }) as HTMLInputElement).value).toBe('0.9')
    expect((screen.getByLabelText('Optimiseur') as HTMLSelectElement).value).toBe('adam')
    const panel = within(await screen.findByRole('region', { name: 'Du gradient au poids' }))
    await waitFor(() => expect(panel.getByLabelText('Après').textContent).toBe('1,18'))
    expect(panel.getByLabelText('Avant').textContent).toBe('1,2')
    expect(panel.getByLabelText('Gradient').textContent).toBe('0,4')
    expect(panel.getByText(/1,2 − 0,05 ×/)).toBeTruthy()
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Taux d’apprentissage' }), { target: { value: '0.2' } })
    expect(panel.getByLabelText('Après').textContent).toBe('1,18')
    expect(panel.getByText(/1,2 − 0,05 ×/)).toBeTruthy()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('keeps missing gradients at their captured indices when following a connection', async () => {
    const frame = capture()
    frame.layers[0].weight_gradients = [[null, 2, null]] as any
    frame.layers[0].weights_before = [[1.2, 1, 1]]
    frame.layers[0].weights_after = [[1.18, .9, .8]]
    vi.mocked(api.getEducationArtifact).mockResolvedValue(frame)
    await openStudy([savedRun('missing-gradient')])
    const panel = within(await screen.findByRole('region', { name: 'Du gradient au poids' }))
    await waitFor(() => expect(panel.getByLabelText('Gradient').textContent).toBe('Valeur indéfinie ou infinie'))
    const map = panel.getByRole('img', { name: /Gradients du batch/ })
    fireEvent.keyDown(map, { key: 'ArrowRight' })
    expect(panel.getByLabelText('Gradient').textContent).toBe('2')
    fireEvent.keyDown(map, { key: 'ArrowRight' })
    expect(panel.getByLabelText('Gradient').textContent).toBe('Valeur indéfinie ou infinie')
  })

  it('uses the selected saved optimizer when switching from SGD to Adam', async () => {
    const sgd = savedRun('sgd-run-0001')
    const adam = savedRun('adam-run-0002', 'adam', .001)
    vi.mocked(api.getEducationArtifact).mockImplementation(async id => {
      const frame = capture()
      if (id === adam.id) frame.layers[0].weights_after[0][0] = 1.199
      return frame
    })
    await openStudy([sgd, adam])
    await waitFor(() => expect(screen.getByLabelText('Après').textContent).toBe('1,18'))
    const selector = await screen.findByLabelText('Entraînement enregistré')
    fireEvent.change(selector, { target: { value: adam.id } })
    await waitFor(() => expect(screen.getByLabelText('Après').textContent).toBe('1,199'))
    expect(screen.getByText(/Adam utilise aussi les gradients des étapes précédentes/)).toBeTruthy()
    expect(screen.queryByText(/Avec SGD sans momentum/)).toBeNull()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('ignores a late capture after selecting another saved run', async () => {
    const old = savedRun('old-run-0001')
    const current = savedRun('new-run-0002')
    let finish!: (value: ReturnType<typeof capture>) => void
    const pending = new Promise<ReturnType<typeof capture>>(resolve => { finish = resolve })
    vi.mocked(api.getEducationArtifact).mockImplementation(async id => {
      if (id === old.id) return pending
      const frame = capture()
      frame.layers[0].weights_after[0][0] = 1.48
      return frame
    })
    await openStudy([old, current])
    await waitFor(() => expect(api.getEducationArtifact).toHaveBeenCalledWith(old.id, 'observations/update-1.json'))
    fireEvent.change(await screen.findByLabelText('Entraînement enregistré'), { target: { value: current.id } })
    await waitFor(() => expect(screen.getByLabelText('Après').textContent).toBe('1,48'))
    await act(async () => { finish(capture()) })
    expect(screen.getByLabelText('Après').textContent).toBe('1,48')
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('shows read-only weight maps and a single capture slider without exposing a second graph editor', async () => {
    await openStudy([savedRun('read-only-capture')])
    await waitFor(() => expect(screen.getByLabelText('Après').textContent).toBe('1,18'))
    expect(screen.getByRole('img', { name: /Poids après la mise à jour/ })).toBeTruthy()
    expect(screen.getByRole('img', { name: /Gradients du batch/ })).toBeTruthy()
    expect(screen.getAllByRole('slider', { name: 'Capture d’entraînement' })).toHaveLength(1)
    expect(screen.queryByRole('button', { name: /Prédire/ })).toBeNull()
    expect(screen.queryByText('Modifier l’architecture et les données')).toBeNull()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })
})
