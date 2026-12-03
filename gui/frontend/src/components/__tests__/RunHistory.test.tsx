import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import RunStep from '../steps/RunStep'
import { defaultTrainingConfig, defaultTransformerConfig, type Project, type TrainingStatus } from '../../types'
import * as api from '../../services/api'

const state = vi.hoisted(() => ({ updateProject: vi.fn() }))
vi.mock('../../context/ProjectContext', () => ({ useProjects: () => ({ updateProject: state.updateProject }) }))
vi.mock('../MetricsPanel', () => ({ default: () => <div>Recorded metrics</div> }))
vi.mock('../../services/api', async original => ({ ...await original<typeof api>(),
  getTrainingStatus: vi.fn(), listRuns: vi.fn(), getRun: vi.fn(), listCheckpoints: vi.fn(),
  startPretraining: vi.fn(), startSFT: vi.fn(), startRLHF: vi.fn(), resumeRun: vi.fn(), stopTraining: vi.fn(),
  createMetricsStream: vi.fn(() => ({ close: vi.fn() })),
}))

const project: Project = { id: 'history-project', name: 'History project', type: 'pretrain',
  createdAt: '', updatedAt: '', currentStep: 3, lastRunId: 'latest-failed',
  modelConfig: defaultTransformerConfig(), trainingConfig: defaultTrainingConfig() }
const completed: TrainingStatus = { run_id: 'previous-completed', project_id: project.id,
  training_type: 'pretraining', status: 'completed', is_training: false,
  current_step: 200, max_steps: 200, current_loss: 2, current_ppl: 7.3, current_lr: 0,
  output_dir: '/saved/completed', created_at: '2026-11-20T12:00:00Z', error: null,
  model_config: { ...project.modelConfig }, training_config: { ...project.trainingConfig, max_steps: 200 } }
const failed: TrainingStatus = { ...completed, run_id: 'latest-failed', status: 'error', current_step: 0,
  output_dir: '/saved/failed', created_at: '2026-11-21T12:00:00Z', error: 'Could not read the configured training source.' }

beforeEach(() => {
  localStorage.setItem('llmlab-education-locale', 'en')
  vi.clearAllMocks()
  HTMLElement.prototype.scrollIntoView = vi.fn()
  vi.mocked(api.getTrainingStatus).mockResolvedValue({ ...failed, run_id: null, status: 'idle', error: null })
  vi.mocked(api.listRuns).mockResolvedValue([failed, completed])
  vi.mocked(api.getRun).mockImplementation(async id => id === completed.run_id ? completed : failed)
  vi.mocked(api.listCheckpoints).mockResolvedValue([])
})

function expectNoTraining() {
  expect(api.startPretraining).not.toHaveBeenCalled()
  expect(api.startSFT).not.toHaveBeenCalled()
  expect(api.startRLHF).not.toHaveBeenCalled()
  expect(api.resumeRun).not.toHaveBeenCalled()
}

describe('Recorded run recovery', () => {
  it('keeps a failed attempt visible and opens the last completed run of the same project on request', async () => {
    render(<RunStep project={project} />)
    await screen.findByText(failed.error!)
    fireEvent.click(screen.getByRole('button', { name: 'View last completed run' }))
    await waitFor(() => expect((screen.getByLabelText('Recorded run') as HTMLSelectElement).value).toBe(completed.run_id))
    expect(state.updateProject).toHaveBeenCalledWith(project.id, { lastRunId: completed.run_id })
    expect(await screen.findByText('Saved output: /saved/completed')).toBeTruthy()
    expectNoTraining()
  })

  it('reports an interrupted run error instead of silently showing an incomplete attempt', async () => {
    const interrupted = { ...failed, status: 'interrupted', error: 'The API stopped before this run finished. Resume from a saved checkpoint.' }
    vi.mocked(api.listRuns).mockResolvedValue([interrupted, completed])
    vi.mocked(api.getRun).mockResolvedValue(interrupted)
    render(<RunStep project={project} />)
    expect(await screen.findByText(interrupted.error)).toBeTruthy()
    expectNoTraining()
  })

  it('preserves available history and explains when the selected run cannot be loaded', async () => {
    vi.mocked(api.getRun).mockImplementation(async id => {
      if (id === failed.run_id) throw { response: { status: 404, data: { detail: 'Run not found' } } }
      return completed
    })
    render(<RunStep project={project} />)
    expect(await screen.findByRole('option', { name: /completed.*step 200/ })).toBeTruthy()
    expect(screen.getByText(/Could not load the selected run.*Run not found/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'View last completed run' }))
    expect(await screen.findByText('Saved output: /saved/completed')).toBeTruthy()
    expectNoTraining()
  })

  it('does not offer a completed run from another project as the recovery shortcut', async () => {
    vi.mocked(api.listRuns).mockResolvedValue([failed, { ...completed, project_id: 'someone-else' }])
    render(<RunStep project={project} />)
    await screen.findByText(failed.error!)
    expect(screen.queryByRole('button', { name: 'View last completed run' })).toBeNull()
    expectNoTraining()
  })

  it('hides resume without a saved checkpoint and checks the previous run without loading weights', async () => {
    vi.mocked(api.listCheckpoints).mockImplementation(async id => id === completed.run_id
      ? [{ name: 'completed / final_model.pt', path: '/saved/completed/checkpoints/final_model.pt', size_mb: 5, modified: 1 }]
      : [])
    render(<RunStep project={project} />)
    expect(await screen.findByText('No saved checkpoint is available for this run.')).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Resume saved checkpoint/ })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'View last completed run' }))
    expect(await screen.findByText('Latest checkpoint file: /saved/completed/checkpoints/final_model.pt')).toBeTruthy()
    expect(screen.getByText('The file is available. Its contents are checked before resuming.')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Resume saved checkpoint/ })).toBeTruthy()
    expect(api.listCheckpoints).toHaveBeenCalledWith(failed.run_id, false)
    expect(api.listCheckpoints).toHaveBeenCalledWith(completed.run_id, false)
    expectNoTraining()
  })

  it('does not advertise arbitrary weight files as resumable training checkpoints', async () => {
    vi.mocked(api.listCheckpoints).mockResolvedValue([
      { name: 'run / exported_weights.pt', path: '/saved/failed/exported_weights.pt', size_mb: 5, modified: 5 },
    ])
    render(<RunStep project={project} />)
    expect(await screen.findByText('No saved checkpoint is available for this run.')).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Resume saved checkpoint/ })).toBeNull()
    expectNoTraining()
  })

  it('offers the newest eligible checkpoint file rather than a newer unsupported export', async () => {
    vi.mocked(api.listCheckpoints).mockResolvedValue([
      { name: 'run / final_model.pt', path: '/saved/failed/final_model.pt', size_mb: 5, modified: 1 },
      { name: 'run / exported_weights.pt', path: '/saved/failed/exported_weights.pt', size_mb: 5, modified: 5 },
      { name: 'run / latest_checkpoint.pt', path: '/saved/failed/checkpoints/latest_checkpoint.pt', size_mb: 5, modified: 3 },
      { name: 'run / best_model.pt', path: '/saved/failed/best_model.pt', size_mb: 5, modified: 2 },
    ])
    render(<RunStep project={project} />)
    expect(await screen.findByText('Latest checkpoint file: /saved/failed/checkpoints/latest_checkpoint.pt')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Resume saved checkpoint/ })).toBeTruthy()
    expectNoTraining()
  })

  it('explains a checkpoint read failure and retries without starting or loading a model', async () => {
    vi.mocked(api.listCheckpoints).mockRejectedValueOnce(new Error('Storage unavailable'))
    render(<RunStep project={project} />)
    expect(await screen.findByText('Could not check saved checkpoints: Storage unavailable')).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Resume saved checkpoint/ })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry checkpoint check' }))
    expect(await screen.findByText('No saved checkpoint is available for this run.')).toBeTruthy()
    expect(api.listCheckpoints).toHaveBeenCalledTimes(2)
    expectNoTraining()
  })

  it('ignores a previous run’s checkpoint response after switching to the completed run', async () => {
    let finishPrevious!: (files: api.CheckpointInfo[]) => void
    vi.mocked(api.listCheckpoints).mockImplementation(id => id === failed.run_id
      ? new Promise(resolve => { finishPrevious = resolve }) : Promise.resolve([]))
    render(<RunStep project={project} />)
    await waitFor(() => expect(api.listCheckpoints).toHaveBeenCalledWith(failed.run_id, false))
    fireEvent.click(screen.getByRole('button', { name: 'View last completed run' }))
    await screen.findByText('No saved checkpoint is available for this run.')
    await act(async () => finishPrevious([{ name: 'old / final_model.pt', path: '/saved/failed/final_model.pt', size_mb: 5, modified: 5 }]))
    expect(screen.queryByText(/Latest checkpoint file/)).toBeNull()
    expect(screen.queryByRole('button', { name: /Resume saved checkpoint/ })).toBeNull()
    expectNoTraining()
  })

  it('keeps recorded history readable when global status fails and permits a read-only retry', async () => {
    vi.mocked(api.getTrainingStatus).mockRejectedValueOnce(new Error('API unavailable'))
    render(<RunStep project={project} />)
    expect(await screen.findByText('Could not refresh training status: API unavailable')).toBeTruthy()
    expect(screen.getByRole('option', { name: /completed.*step 200/ })).toBeTruthy()
    expect(screen.getByRole('button', { name: /Start new training/ }).hasAttribute('disabled')).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Retry status' }))
    await waitFor(() => expect(screen.queryByText('Could not refresh training status: API unavailable')).toBeNull())
    expect(screen.getByRole('button', { name: /Start new training/ }).hasAttribute('disabled')).toBe(false)
    expectNoTraining()
  })

  it('clears the previous project’s saved run while the next project is loading', async () => {
    const view = render(<RunStep project={project} />)
    await screen.findByText('Saved output: /saved/failed')
    vi.mocked(api.getRun).mockImplementation(id => id === 'second-project-run' ? new Promise(() => {}) : Promise.resolve(failed))
    view.rerender(<RunStep project={{ ...project, id: 'second-project', lastRunId: 'second-project-run' }} />)
    await waitFor(() => expect(api.getRun).toHaveBeenCalledWith('second-project-run'))
    expect(screen.queryByText('Saved output: /saved/failed')).toBeNull()
    expect(screen.queryByText(failed.error!)).toBeNull()
    expect(screen.queryByText('Saved run configuration')).toBeNull()
    expectNoTraining()
  })
})
