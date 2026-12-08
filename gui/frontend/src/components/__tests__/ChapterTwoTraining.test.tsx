import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { resetCurriculumTestStore } from '../../test-curriculum-store'

import * as api from '../../services/education'
import * as achievements from '../../services/achievements'
import type { EducationProject, EducationRun } from '../../services/education'

let CurriculumLab: typeof import('../CurriculumLab')['default']

vi.mock('../../services/education', () => ({
  listEducationProjects: vi.fn(), saveEducationProject: vi.fn(), listEducationRuns: vi.fn(), getEducationRun: vi.fn(), startEducationRun: vi.fn(),
  stopEducationRun: vi.fn(), predictEducationRun: vi.fn(), inspectEducationNeuron: vi.fn(), getEducationArtifact: vi.fn(),
  compareEducationRuns: vi.fn(), getEducationProject: vi.fn(), verifyEducationResume: vi.fn(),
  previewEducationDataset: vi.fn(), educationDatasetExamples: vi.fn(),
  educationExportUrl: (id: string) => `/api/education/runs/${id}/export`,
  educationLogUrl: (id: string) => `/api/education/runs/${id}/log`,
  educationError: (error: Error) => error.message,
}))
vi.mock('../../services/achievements', () => ({ getEducationAchievements: vi.fn(), acknowledgeEducationAchievements: vi.fn() }))
vi.mock('../FlowControls', () => ({ default: () => null }))
vi.mock('reactflow', () => ({
  default: () => <div />,
  Handle: () => null, Background: () => null, Position: { Left: 'left', Right: 'right' },
  applyNodeChanges: (_: unknown, nodes: unknown) => nodes,
  applyEdgeChanges: (_: unknown, edges: unknown) => edges,
}))

const draftKey = (chapter: string) => `llmlab-education-draft:${chapter}`
const readDraft = (chapter: string): EducationProject => JSON.parse(localStorage.getItem(draftKey(chapter))!)
const configuration = (chapter = '01'): EducationProject => ({
  id: `project-${chapter}`, revision: 3, chapter_id: chapter, name: `Saved configuration ${chapter}`,
  graph: {
    nodes: [{ id: 'pixels', kind: 'input', params: { features: 784 } }, { id: 'scores', kind: 'linear', params: { in_features: 784, out_features: 10 } }],
    edges: [{ source: 'pixels', target: 'scores' }],
  },
  task: { dataset: 'mnist', normalization: 'unit', noise: 0, train_fraction: .7, validation_fraction: .15 },
  training: { seed: 42, epochs: 2, batch_size: 4, learning_rate: .05, weight_decay: 0, optimizer: 'sgd', device: 'cpu' },
})


function captureValues(which: 1 | 2) {
  const before = which === 1 ? .5 : .8
  return {
    phase: 'training', step: which === 1 ? 1 : 4, epoch: which, batch_size: 4, batch_loss: 1 / which,
    gradient_scope: 'batch', loss_reduction: 'mean', update_applied: true,
    batch_indices: [0, 1, 2, 3], batch_labels: [0, 1, 2, 3],
    sample: { loss: 1.2 },
    layers: [{ node_id: 'scores', kind: 'linear', weight_shape: [10, 784], weights_before: [[before]], weight_gradients: [[-.2]], weights_after: [[before + .01]] }],
  }
}
function captureRun(id: string, events: EducationRun['events'] = [
  { type: 'observation', artifact: 'first.json', step: 1, epoch: 1 },
  { type: 'observation', artifact: 'second.json', step: 4, epoch: 2 },
]): EducationRun {
  const project = configuration('02')
  return { id, chapter_id: '02', project_id: project.id, status: 'completed',
    request: { graph: project.graph, task: project.task, training: project.training }, events }
}
async function openCaptureRun(record: EducationRun, records = [record]) {
  localStorage.setItem(draftKey('02'), JSON.stringify(configuration('02')))
  vi.mocked(api.listEducationProjects).mockResolvedValue([structuredClone(configuration('02'))])
  vi.mocked(api.listEducationRuns).mockResolvedValue(records)
  vi.mocked(api.getEducationRun).mockImplementation(async id => records.find(item => item.id === id)!)
  render(<CurriculumLab chapterId="02" />)
  await waitFor(() => expect(api.getEducationRun).toHaveBeenCalledWith(record.id))
  if (records.length > 1) {
    const selector = await screen.findByLabelText('Entraînement enregistré')
    await waitFor(() => expect(Array.from((selector as HTMLSelectElement).options).some(option => option.value === record.id)).toBe(true))
    if ((selector as HTMLSelectElement).value !== record.id) fireEvent.change(selector, { target: { value: record.id } })
  }
  await screen.findByRole('slider', { name: 'Capture d’entraînement' })
}

beforeEach(async () => {
  localStorage.clear()
  window.history.replaceState(null, '', '/')
  vi.clearAllMocks()
  await resetCurriculumTestStore()
  CurriculumLab = (await import('../CurriculumLab')).default
  vi.mocked(api.getEducationArtifact).mockReset()
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  vi.mocked(achievements.getEducationAchievements).mockResolvedValue({ catalog_version: '1', achievements: [], totals: { unlocked: 0, total: 0, secret: 0 } })
  vi.mocked(achievements.acknowledgeEducationAchievements).mockResolvedValue()
  vi.mocked(api.listEducationProjects).mockResolvedValue([])
  vi.mocked(api.getEducationProject).mockImplementation(async id => {
    const chapter = id.endsWith('01') ? '01' : '02'
    return structuredClone(configuration(chapter))
  })
  vi.mocked(api.listEducationRuns).mockResolvedValue([])
  vi.mocked(api.saveEducationProject).mockImplementation(async project => ({ ...structuredClone(project), id: project.id || 'new-chapter-two', revision: 1 }))
  vi.mocked(api.startEducationRun).mockImplementation(async project => ({
    id: 'chapter-two-training', chapter_id: project.chapter_id, project_id: project.id, status: 'failed',
    request: { graph: project.graph, task: project.task, training: project.training }, events: [],
    error: { code: 'worker_died', message: 'Fixture process exit' },
  }))
})

describe('chapter two training journey', () => {
  it.each(['fr', 'en'] as const)('separates training curves and recorded updates without a prediction exercise (%s)', async locale => {
    localStorage.setItem('llmlab-education-locale', locale)
    render(<CurriculumLab chapterId="02" />)
    const labels = locale === 'fr'
      ? ['Reprendre le réseau', 'Entraînement', 'Lire les courbes', 'Analyser les mises à jour']
      : ['Reuse the network', 'Training', 'Read the curves', 'Inspect weight updates']
    labels.forEach((label, index) => {
      expect(screen.getByRole('heading', { name: `${locale === 'fr' ? 'Étape' : 'Step'} ${index + 1} — ${label}` })).toBeTruthy()
    })
    expect(screen.queryByRole('heading', { name: /^(Test du modèle|Test the model)$/ })).toBeNull()
    expect(screen.queryByRole('group', { name: /^(Exemple à prédire|Example to predict)$/ })).toBeNull()
    expect(screen.queryByRole('button', { name: /^(Prédire l’exemple|Predict the example)$/ })).toBeNull()
    expect(document.getElementById('numeric-try')).toBeNull()
    const curveStage = within(document.getElementById('chapter-step-3')!)
    expect(curveStage.queryByLabelText(locale === 'fr' ? 'Entraînement enregistré' : 'Saved training run')).toBeNull()
    await waitFor(() => expect((screen.getByRole('button', { name: locale === 'fr' ? 'Entraîner' : 'Train' }) as HTMLButtonElement).disabled).toBe(false))
    expect(screen.queryByText(/^(Entrée|Input) \d+ →/)).toBeNull()
    expect((screen.getByLabelText(locale === 'fr' ? 'Taux d’apprentissage' : 'Learning rate') as HTMLInputElement).value).toBe('')
    expect((screen.getByLabelText(locale === 'fr' ? 'Optimiseur' : 'Optimizer') as HTMLSelectElement).value).toBe('')
    expect(api.saveEducationProject).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('reuses the chapter-one model explicitly and keeps its browser draft independent', async () => {
    const source = configuration()
    localStorage.setItem(draftKey('01'), JSON.stringify(source))
    render(<CurriculumLab chapterId="02"/>)
    await waitFor(() => expect((screen.getByRole('button', { name: 'Entraîner' }) as HTMLButtonElement).disabled).toBe(false))
    expect(screen.queryByText(/^Entrée \d+ →/)).toBeNull()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Reprendre le réseau du chapitre 1' }))
    await waitFor(() => expect(readDraft('02').graph).toEqual(source.graph))
    expect(readDraft('02').id).not.toBe(source.id)
    expect(readDraft('02').task.dataset).toBe('mnist')
    expect(readDraft('01')).toEqual(source)
    fireEvent.change(screen.getByLabelText('Taux d’apprentissage'), { target: { value: '.025' } })
    expect(readDraft('01').training.learning_rate).toBe(.05)
    fireEvent.click(screen.getByRole('button', { name: 'Entraîner' }))
    await waitFor(() => expect(api.startEducationRun).toHaveBeenCalledTimes(1))
    const [persisted, resume] = vi.mocked(api.startEducationRun).mock.calls[0]
    expect(persisted.graph).toEqual(source.graph)
    expect(persisted.training.learning_rate).toBe(.025)
    expect(resume).toBeUndefined()
    expect(api.saveEducationProject).toHaveBeenLastCalledWith(expect.objectContaining({ graph: source.graph, training: expect.objectContaining({ learning_rate: .025 }) }))
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('reuses a saved chapter-one model when no browser draft is available', async () => {
    const source = configuration()
    vi.mocked(api.listEducationProjects).mockResolvedValue([source])
    render(<CurriculumLab chapterId="02"/>)
    const reuse = await screen.findByRole('button', { name: 'Reprendre le réseau du chapitre 1' })
    await waitFor(() => expect((screen.getByRole('button', { name: 'Entraîner' }) as HTMLButtonElement).disabled).toBe(false))
    expect(screen.queryByText(/^Entrée \d+ →/)).toBeNull()
    fireEvent.click(reuse)
    expect(readDraft('02').graph).toEqual(source.graph)
    expect(readDraft('02').chapter_id).toBe('02')
    await waitFor(() => expect(api.saveEducationProject).toHaveBeenCalledWith(expect.objectContaining({ chapter_id: '02', graph: source.graph })))
    expect(readDraft('02').id).not.toBe(source.id)
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('routes a captured construction error back to the chapter-one editor', async () => {
    const project = configuration('02')
    localStorage.setItem(draftKey('02'), JSON.stringify(project))
    vi.mocked(api.listEducationProjects).mockResolvedValue([structuredClone(project)])
    const record: EducationRun = { id: 'invalid-layer', chapter_id: '02', project_id: project.id, status: 'failed',
      request: { graph: project.graph, task: project.task, training: project.training }, events: [],
      error: { code: 'dimension_error', node_id: 'scores', message: 'Fixture incompatible layer dimensions' } }
    vi.mocked(api.listEducationRuns).mockResolvedValue([record])
    vi.mocked(api.getEducationRun).mockResolvedValue(record)
    const onChapter = vi.fn()
    render(<CurriculumLab chapterId="02" onChapter={onChapter}/>)
    fireEvent.click(await screen.findByRole('button', { name: 'Corriger le réseau au chapitre 1' }))
    expect(onChapter).toHaveBeenCalledWith('01')
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('keeps global loss curves in step three and replays genuine before/after weights in step four', async () => {
    const project = configuration('02')
    localStorage.setItem(draftKey('02'), JSON.stringify(project))
    vi.mocked(api.listEducationProjects).mockResolvedValue([structuredClone(project)])
    const record: EducationRun = {
      id: 'batch-study', chapter_id: '02', project_id: project.id, status: 'completed',
      request: { graph: project.graph, task: project.task, training: project.training },
      events: [
        { type: 'dataset', artifact: 'dataset.json' },
        { type: 'metric', step: 0, epoch: 0, train_loss: 2.3, validation_loss: 2.4, evaluation_stage: 'initial' },
        { type: 'observation', step: 1, epoch: 1, artifact: 'observations/first.json' },
        { type: 'metric', step: 3, epoch: 1, train_loss: 1.8, validation_loss: 1.9 },
        { type: 'observation', step: 4, epoch: 2, artifact: 'observations/second.json' },
        { type: 'metric', step: 6, epoch: 2, train_loss: 1.2, validation_loss: 1.4 },
        { type: 'checkpoint', artifact: 'checkpoint.pt' },
      ],
    }
    vi.mocked(api.listEducationRuns).mockResolvedValue([record])
    vi.mocked(api.getEducationRun).mockResolvedValue(record)
    vi.mocked(api.getEducationArtifact).mockImplementation(async (_id, name) => {
      if (name === 'dataset.json') return { dataset: 'mnist', splits: { train: 12, validation: 3, test: 2 }, examples: [{ inputs: Array(64).fill(0), label: 0, split: 'train' }] }
      const second = name === 'observations/second.json'
      return {
        phase: 'training', step: second ? 4 : 1, epoch: second ? 2 : 1, batch_size: 4, batch_loss: second ? 1.7 : 2.5,
        gradient_scope: 'batch', loss_reduction: 'mean', update_applied: true,
        batch_indices: [0, 1, 2, 3], batch_labels: [0, 1, 2, 3],
        sample: { inputs: Array(64).fill(0), label: 0, loss: 2.4, probabilities: Array(10).fill(.1) },
        layers: [{ node_id: 'scores', kind: 'linear', weight_shape: [10, 784], weights_before: [[second ? .51 : .5]], weight_gradients: [[second ? .3 : -.2]], weights_after: [[second ? .495 : .51]] }],
      }
    })
    render(<CurriculumLab chapterId="02" />)
    await waitFor(() => expect(api.getEducationRun).toHaveBeenCalledWith(record.id))
    const curves = within(document.getElementById('chapter-step-3')!)
    expect(await curves.findByRole('img', { name: 'Courbes de perte' })).toBeTruthy()
    const updates = within(document.getElementById('chapter-step-4')!)
    const captures = updates.getByRole('slider', { name: 'Capture d’entraînement' })
    fireEvent.change(captures, { target: { value: '1' } })
    expect(await updates.findByLabelText('Avant')).toHaveProperty('textContent', '0,5')
    expect(updates.getByLabelText('Gradient')).toHaveProperty('textContent', '-0,2')
    expect(updates.getByLabelText('Après')).toHaveProperty('textContent', '0,51')
    fireEvent.change(captures, { target: { value: '2' } })
    await waitFor(() => expect(updates.getByLabelText('Après').textContent).toBe('0,495'))
    expect(updates.getByLabelText('Avant').textContent).toBe('0,51')
    expect(api.getEducationArtifact).toHaveBeenCalledWith(record.id, 'observations/first.json')
    expect(api.getEducationArtifact).toHaveBeenCalledWith(record.id, 'observations/second.json')
    expect(screen.queryByRole('button', { name: 'Charger cet exemple à prédire' })).toBeNull()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('disables capture navigation when no training computation has been recorded', async () => {
    const record = captureRun('empty-captures', [])
    await openCaptureRun(record)
    const slider = screen.getByRole('slider', { name: 'Capture d’entraînement' }) as HTMLInputElement
    expect(slider.disabled).toBe(true)
    expect(screen.queryByRole('button', { name: 'Capture précédente' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Capture suivante' })).toBeNull()
    expect(api.getEducationArtifact).not.toHaveBeenCalled()
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

  it('ignores a slow first capture after the slider has moved to a newer update', async () => {
    const record = captureRun('late-capture')
    let finishFirst!: (value: Record<string, unknown>) => void
    const first = new Promise<Record<string, unknown>>(resolve => { finishFirst = resolve })
    vi.mocked(api.getEducationArtifact).mockImplementation(async (_id, name) => name === 'first.json' ? first : captureValues(2))
    await openCaptureRun(record)
    const slider = screen.getByRole('slider', { name: 'Capture d’entraînement' })
    await waitFor(() => expect(api.getEducationArtifact).toHaveBeenCalledWith(record.id, 'first.json'))
    const loading = within(screen.getByRole('region', { name: 'Parcourir l’entraînement' })).getByRole('status')
    expect(loading.getAttribute('role')).toBe('status')
    expect(screen.getByLabelText('Avant').textContent).toBe('—')
    fireEvent.change(slider, { target: { value: '2' } })
    await waitFor(() => expect(screen.getByLabelText('Avant').textContent).toBe('0,8'))
    await act(async () => { finishFirst(captureValues(1)) })
    expect(screen.getByLabelText('Avant').textContent).toBe('0,8')
    expect((slider as HTMLInputElement).value).toBe('2')
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('shows a capture loading failure locally and retries without restarting training', async () => {
    const record = captureRun('retry-capture', [{ type: 'observation', artifact: 'first.json', step: 1, epoch: 1 }])
    let unavailable = true
    vi.mocked(api.getEducationArtifact).mockImplementation(async () => {
      if (unavailable) throw new Error('Capture inaccessible')
      return captureValues(1)
    })
    await openCaptureRun(record)
    expect(await screen.findByText(/Capture inaccessible/)).toBeTruthy()
    expect(screen.getByLabelText('Avant').textContent).toBe('—')
    unavailable = false
    fireEvent.click(screen.getByRole('button', { name: 'Réessayer le chargement' }))
    await waitFor(() => expect(screen.getByLabelText('Avant').textContent).toBe('0,5'))
    expect(screen.queryByText(/Capture inaccessible/)).toBeNull()
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })

  it('does not display weights from a different run when its old capture request finishes late', async () => {
    const old = captureRun('old-capture-run')
    const current = captureRun('current-capture-run')
    let finishOld!: (value: Record<string, unknown>) => void
    const pending = new Promise<Record<string, unknown>>(resolve => { finishOld = resolve })
    vi.mocked(api.getEducationArtifact).mockImplementation(async (id) => id === old.id ? pending : captureValues(2))
    await openCaptureRun(old, [old, current])
    await waitFor(() => expect(api.getEducationArtifact).toHaveBeenCalledWith(old.id, 'first.json'))
    fireEvent.change(screen.getByLabelText('Entraînement enregistré'), { target: { value: current.id } })
    await waitFor(() => expect(screen.getByLabelText('Avant').textContent).toBe('0,8'))
    await act(async () => { finishOld(captureValues(1)) })
    expect(screen.getByLabelText('Avant').textContent).toBe('0,8')
    expect((screen.getByLabelText('Entraînement enregistré') as HTMLSelectElement).value).toBe(current.id)
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })


  it('loads the first capture when polling publishes it and retains the chosen frame as more arrive', async () => {
    const project = configuration('02')
    localStorage.setItem(draftKey('02'), JSON.stringify(project))
    vi.mocked(api.listEducationProjects).mockResolvedValue([structuredClone(project)])
    const record = { ...captureRun('live-captures', []), status: 'running' }
    const polls: ((value: EducationRun) => void)[] = []
    let reads = 0
    vi.mocked(api.listEducationRuns).mockResolvedValue([record])
    vi.mocked(api.getEducationRun).mockImplementation(async () => {
      if (++reads === 1) return record
      return new Promise<EducationRun>(resolve => { polls.push(resolve) })
    })
    vi.mocked(api.getEducationArtifact).mockImplementation(async (_id, name) => captureValues(name === 'first.json' ? 1 : 2))
    render(<CurriculumLab chapterId="02" />)
    await waitFor(() => expect(api.getEducationRun).toHaveBeenCalledWith(record.id))
    const slider = await screen.findByRole('slider', { name: 'Capture d’entraînement' }) as HTMLInputElement
    expect(slider.disabled).toBe(true)
    await waitFor(() => expect(polls.length).toBeGreaterThan(0))
    await act(async () => { polls.shift()!({ ...record, events: [{ type: 'observation', artifact: 'first.json', step: 1, epoch: 1 }] }) })
    await waitFor(() => expect(screen.getByLabelText('Avant').textContent).toBe('0,5'))
    expect(slider.disabled).toBe(false)
    expect(slider.value).toBe('1')
    await waitFor(() => expect(polls.length).toBeGreaterThan(0), { timeout: 1_500 })
    await act(async () => { polls.shift()!({ ...captureRun(record.id), status: 'completed' }) })
    await waitFor(() => expect(slider.max).toBe('2'))
    expect(slider.value).toBe('1')
    expect(screen.getByLabelText('Avant').textContent).toBe('0,5')
    fireEvent.change(slider, { target: { value: '2' } })
    await waitFor(() => expect(screen.getByLabelText('Avant').textContent).toBe('0,8'))
    expect(slider.value).toBe('2')
    expect(api.startEducationRun).not.toHaveBeenCalled()
    expect(api.predictEducationRun).not.toHaveBeenCalled()
  })


  it('reloads a selected observation when polling publishes its artifact at the same slider position', async () => {
    const project = configuration('02')
    localStorage.setItem(draftKey('02'), JSON.stringify(project))
    vi.mocked(api.listEducationProjects).mockResolvedValue([structuredClone(project)])
    const record = { ...captureRun('published-artifact', [{ type: 'observation', step: 1, epoch: 1, observation: captureValues(1) }]), status: 'running' }
    let publish!: (value: EducationRun) => void
    let reads = 0
    vi.mocked(api.listEducationRuns).mockResolvedValue([record])
    vi.mocked(api.getEducationRun).mockImplementation(async () => {
      if (++reads === 1) return record
      return new Promise<EducationRun>(resolve => { publish = resolve })
    })
    vi.mocked(api.getEducationArtifact).mockResolvedValue({ ...captureValues(2), step: 1, epoch: 1 })
    render(<CurriculumLab chapterId="02" />)
    await waitFor(() => expect(api.getEducationRun).toHaveBeenCalledWith(record.id))
    await waitFor(() => expect(screen.getByLabelText('Avant').textContent).toBe('0,5'))
    expect(api.getEducationArtifact).not.toHaveBeenCalled()
    const slider = screen.getByRole('slider', { name: 'Capture d’entraînement' }) as HTMLInputElement
    expect(slider.value).toBe('1')
    await waitFor(() => expect(publish).toBeTypeOf('function'))
    await act(async () => { publish({ ...record, status: 'completed', events: [{ type: 'observation', step: 1, epoch: 1, artifact: 'published-first.json' }] }) })
    await waitFor(() => expect(screen.getByLabelText('Avant').textContent).toBe('0,8'))
    expect(slider.value).toBe('1')
    expect(api.getEducationArtifact).toHaveBeenCalledWith(record.id, 'published-first.json')
    expect(api.startEducationRun).not.toHaveBeenCalled()
  })

})
