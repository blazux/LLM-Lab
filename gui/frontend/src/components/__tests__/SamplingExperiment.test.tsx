import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../../App'
import SamplingExperiment from '../SamplingExperiment'
import * as api from '../../services/sampling'
import { readySamplingSession, sampledSession, samplingCheckpoint, samplingComparison, samplingPreview, samplingSettings, secondSamplingSession } from './sampling-fixtures'
import type { SamplingSession } from '../../services/sampling'

vi.mock('../../services/sampling', async original => ({ ...await original<typeof api>(),
  getSamplingDescriptor: vi.fn(), getSamplingCheckpoints: vi.fn(), listSamplingSessions: vi.fn(), getSamplingSession: vi.fn(),
  createSamplingSession: vi.fn(), previewSamplingSession: vi.fn(), stepSamplingSession: vi.fn(), generateSamplingSession: vi.fn(), compareSamplingSessions: vi.fn(), deleteSamplingSession: vi.fn(),
}))
beforeEach(() => {
  vi.clearAllMocks()
  window.history.replaceState(null, '', '/')
  localStorage.clear()
  localStorage.setItem('llmlab-education-locale', 'en')
  vi.mocked(api.getSamplingDescriptor).mockResolvedValue({ id: 'sampling', default_settings: samplingSettings })
  vi.mocked(api.getSamplingCheckpoints).mockResolvedValue({ checkpoints: [samplingCheckpoint], available_devices: ['cpu', 'cuda'], default_device: 'cuda' })
  // Deliberately use summaries, not full session records, in the history endpoint.
  vi.mocked(api.listSamplingSessions).mockResolvedValue([sampledSession, secondSamplingSession].map(session => ({ session_id: session.session_id, checkpoint: session.checkpoint, prompt: session.prompt, seed: session.seed, status: session.status, stop_reason: session.stop_reason, created_at: session.created_at, updated_at: session.updated_at })))
  vi.mocked(api.getSamplingSession).mockImplementation(async id => id === 'session-b' ? secondSamplingSession : sampledSession)
  vi.mocked(api.createSamplingSession).mockResolvedValue(readySamplingSession)
  vi.mocked(api.previewSamplingSession).mockResolvedValue(samplingPreview)
  vi.mocked(api.stepSamplingSession).mockResolvedValue(sampledSession)
  vi.mocked(api.generateSamplingSession).mockResolvedValue({ ...sampledSession, status: 'completed', stop_reason: 'token_budget' })
  vi.mocked(api.compareSamplingSessions).mockResolvedValue(samplingComparison)
  vi.mocked(api.deleteSamplingSession).mockResolvedValue(undefined)
})

async function openEmptySession() {
  vi.mocked(api.getSamplingSession).mockResolvedValue(readySamplingSession)
  render(<SamplingExperiment onBack={vi.fn()} />)
  await screen.findByRole('option', { name: 'NVIDIA GPU' })
  fireEvent.click(screen.getByRole('button', { name: 'Open sampling session' }))
  await screen.findByRole('button', { name: 'Preview probabilities' })
  await waitFor(() => expect((screen.getByRole('button', { name: 'Draw next token' }) as HTMLButtonElement).disabled).toBe(false))
}
function recipeFile(overrides = {}) {
  return new File([JSON.stringify({ format: 'llm-lab-learning', version: 1, experiment_id: 'sampling', seed: 7,
    prompt: 'Ada finds', max_new_tokens: 24, temperature: 1.4, top_k: 7, top_p: .8, ...overrides })], 'sampling.json', { type: 'application/json' })
}

describe('Sampling on a recorded checkpoint', () => {
  it('opens through Learn or a deep link without starting inference and prefers the available GPU', async () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Learn' }))
    fireEvent.click(screen.getByRole('button', { name: 'Explore sampling' }))
    await screen.findByRole('option', { name: 'NVIDIA GPU' })
    expect(screen.getByRole('heading', { name: 'How does the model choose the next token?' })).toBeTruthy()
    expect((screen.getByLabelText('Compute device') as HTMLSelectElement).value).toBe('cuda')
    expect(api.createSamplingSession).not.toHaveBeenCalled()
    expect(api.previewSamplingSession).not.toHaveBeenCalled()
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
    expect(window.location.hash).toBe('#experiment=sampling')
  })
  it('opens an explicit session and keeps preview separate from random draws', async () => {
    await openEmptySession()
    expect(api.createSamplingSession).toHaveBeenCalledWith({ checkpoint_id: 'checkpoint-1', prompt: 'Ada finds', seed: 42, max_new_tokens: 32, device: 'cuda' })
    expect(api.previewSamplingSession).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Preview probabilities' }))
    await screen.findByRole('region', { name: 'Preview for generated token 1' })
    expect(api.previewSamplingSession).toHaveBeenCalledWith('session-a', samplingSettings)
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: 'Inspect token 1: ID 10' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Draw next token' }))
    await screen.findByRole('button', { name: 'Inspect token 1: ID 10' })
    expect(api.stepSamplingSession).toHaveBeenCalledWith('session-a', samplingSettings)
    expect(window.location.hash).toBe('#experiment=sampling&session=session-a')
  })
  it('preserves imported settings through session creation and uses them for the first preview and draw', async () => {
    vi.mocked(api.getSamplingSession).mockResolvedValue(readySamplingSession)
    render(<SamplingExperiment onBack={vi.fn()} />)
    await screen.findByRole('option', { name: 'NVIDIA GPU' })
    fireEvent.change(screen.getByLabelText('Import sampling recipe'), { target: { files: [recipeFile()] } })
    await screen.findByText(/Recipe loaded without opening a session/)
    expect(api.createSamplingSession).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Open sampling session' }))
    await screen.findByRole('button', { name: 'Preview probabilities' })
    await waitFor(() => expect((screen.getByRole('button', { name: 'Preview probabilities' }) as HTMLButtonElement).disabled).toBe(false))
    expect((screen.getByLabelText('Temperature value') as HTMLInputElement).value).toBe('1.4')
    expect((screen.getByLabelText('Top-k value') as HTMLInputElement).value).toBe('7')
    expect((screen.getByLabelText('Top-p value') as HTMLInputElement).value).toBe('0.8')
    fireEvent.click(screen.getByRole('button', { name: 'Preview probabilities' }))
    await waitFor(() => expect(api.previewSamplingSession).toHaveBeenCalledWith('session-a', { temperature: 1.4, top_k: 7, top_p: .8 }))
    await screen.findByText(/Preview updated/)
    fireEvent.click(screen.getByRole('button', { name: 'Draw next token' }))
    await waitFor(() => expect(api.stepSamplingSession).toHaveBeenCalledWith('session-a', { temperature: 1.4, top_k: 7, top_p: .8 }))
  })
  it('marks a preview stale after a control change and records only the deliberately selected step', async () => {
    await openEmptySession()
    fireEvent.click(screen.getByRole('button', { name: 'Preview probabilities' }))
    await screen.findByText(/Preview updated/)
    fireEvent.change(screen.getByLabelText('Temperature value'), { target: { value: '2' } })
    expect(screen.getByText(/The controls have changed/)).toBeTruthy()
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Draw next token' }))
    await waitFor(() => expect(api.stepSamplingSession).toHaveBeenCalledWith('session-a', { ...samplingSettings, temperature: 2 }))
  })
  it('restores saved token traces without requesting a new preview or consuming a draw', async () => {
    window.history.replaceState(null, '', '/#experiment=sampling&session=session-a')
    const view = render(<App />)
    await screen.findByRole('region', { name: 'Recorded choice for generated token 1' })
    expect(api.previewSamplingSession).not.toHaveBeenCalled()
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
    expect(api.createSamplingSession).not.toHaveBeenCalled()
    view.unmount()
    render(<App />)
    await screen.findByRole('region', { name: 'Recorded choice for generated token 1' })
    expect(api.getSamplingSession).toHaveBeenCalledTimes(2)
  })
  it('creates matching B without drawing, preserves controls and compares the first divergent token', async () => {
    window.history.replaceState(null, '', '/#experiment=sampling&session=session-a')
    const emptyB = { ...readySamplingSession, session_id: 'session-b' }
    vi.mocked(api.createSamplingSession).mockResolvedValue(emptyB)
    vi.mocked(api.getSamplingSession).mockImplementation(async id => id === 'session-b' ? emptyB : sampledSession)
    render(<SamplingExperiment onBack={vi.fn()} />)
    await screen.findByRole('button', { name: 'Inspect token 1: ID 10' })
    fireEvent.change(screen.getByLabelText('Temperature value'), { target: { value: '1.4' } })
    fireEvent.click(screen.getByRole('button', { name: 'Create matching session B' }))
    await waitFor(() => expect(api.createSamplingSession).toHaveBeenCalledWith({ checkpoint_id: 'checkpoint-1', prompt: 'Ada finds', seed: 42, max_new_tokens: 32, device: 'cuda' }))
    await screen.findByText('Working on session B')
    expect((screen.getByLabelText('Temperature value') as HTMLInputElement).value).toBe('1.4')
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
    expect(api.generateSamplingSession).not.toHaveBeenCalled()
    expect(window.location.hash).toBe('#experiment=sampling&session=session-a&compare=session-b&active=B')
    await screen.findByText(/first differ at token 1/)
    expect(screen.getByText(/After a divergence, the model reads different contexts/)).toBeTruthy()
    expect(api.compareSamplingSessions).toHaveBeenCalledWith('session-a', 'session-b')
  })
  it('does not act on an old B while a newly selected B is loading', async () => {
    let finish!: (session: SamplingSession) => void
    vi.mocked(api.listSamplingSessions).mockResolvedValue([sampledSession, secondSamplingSession, { ...secondSamplingSession, session_id: 'session-c' }])
    vi.mocked(api.getSamplingSession).mockImplementation(id => id === 'session-c' ? new Promise(resolve => { finish = resolve }) : Promise.resolve(id === 'session-b' ? secondSamplingSession : sampledSession))
    window.history.replaceState(null, '', '/#experiment=sampling&session=session-a&compare=session-b&active=B')
    render(<SamplingExperiment onBack={vi.fn()} />)
    await screen.findByRole('button', { name: 'Draw next token' })
    fireEvent.change(screen.getByLabelText('Session B'), { target: { value: 'session-c' } })
    expect(screen.queryByRole('button', { name: 'Draw next token' })).toBeNull()
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
    await act(async () => finish({ ...secondSamplingSession, session_id: 'session-c' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Draw next token' }))
    await waitFor(() => expect(api.stepSamplingSession).toHaveBeenCalledWith('session-c', secondSamplingSession.steps[0].settings))
  })
  it.each([
    ['different tokenizers', { checkpoint: { ...sampledSession.checkpoint, tokenizer_sha256: 'other-tokenizer' } }, 'The tokenizers differ or were not recorded.'],
    ['different prompt tokens', { prompt_token_ids: [8, 9] }, 'The prompt tokens differ, so these continuations start from different contexts.'],
  ])('does not claim a common token prefix with %s', async (_label, change, explanation) => {
    const b = { ...sampledSession, session_id: 'session-b', ...change }
    vi.mocked(api.compareSamplingSessions).mockResolvedValue({ ...samplingComparison, session_b: b, comparability: { comparable: false, checks: [], warnings: [] } })
    window.history.replaceState(null, '', '/#experiment=sampling&session=session-a&compare=session-b')
    render(<SamplingExperiment onBack={vi.fn()} />)
    await screen.findByText(content => content.startsWith(explanation))
    expect(screen.getByText(/Token IDs are shown without a shared-prefix highlight/)).toBeTruthy()
    expect(screen.queryByText(/recorded generated tokens match/)).toBeNull()
    expect(screen.queryByText(/first differ at token/)).toBeNull()
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
  })
  it.each([
    ['eos', 'The model selected EOS'],
    ['token_budget', 'The selected generation budget has been reached'],
    ['context_limit', 'The checkpoint’s context is full'],
  ] as const)('explains a %s stop and disables additional draws', async (stop, explanation) => {
    vi.mocked(api.getSamplingSession).mockResolvedValue({ ...sampledSession, status: 'completed', stop_reason: stop })
    window.history.replaceState(null, '', '/#experiment=sampling&session=session-a')
    render(<SamplingExperiment onBack={vi.fn()} />)
    await screen.findByText(content => content.startsWith(explanation))
    expect((screen.getByRole('button', { name: 'Draw next token' }) as HTMLButtonElement).disabled).toBe(true)
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
  })
  it('rejects imported execution paths and oversized files, and handles an unavailable checkpoint honestly', async () => {
    expect(() => api.parseSamplingPreset(JSON.stringify({ format: 'llm-lab-learning', version: 1, experiment_id: 'sampling', prompt: 'x', seed: 42, max_new_tokens: 32, temperature: 1, top_k: 0, top_p: .9, checkpoint_id: 'outside' }))).toThrow()
    render(<SamplingExperiment onBack={vi.fn()} />)
    await screen.findByRole('option', { name: 'NVIDIA GPU' })
    fireEvent.change(screen.getByLabelText('Import sampling recipe'), { target: { files: [new File(['x'.repeat(65537)], 'big.json')] } })
    await screen.findByText('The recipe must be 64 KB or smaller.')
    vi.mocked(api.createSamplingSession).mockRejectedValueOnce(new Error('Checkpoint is unavailable.'))
    fireEvent.click(screen.getByRole('button', { name: 'Open sampling session' }))
    await screen.findByText('Checkpoint is unavailable.')
    expect(api.stepSamplingSession).not.toHaveBeenCalled()
  })
  it('refreshes the selected saved session and deletes it only after explicit confirmation', async () => {
    window.history.replaceState(null, '', '/#experiment=sampling&session=session-a')
    vi.mocked(api.previewSamplingSession).mockRejectedValueOnce(new Error('Try loading the saved session again.'))
    render(<SamplingExperiment onBack={vi.fn()} />)
    await screen.findByRole('button', { name: 'Inspect token 1: ID 10' })
    fireEvent.click(screen.getByRole('button', { name: 'Preview probabilities' }))
    await screen.findByText('Try loading the saved session again.')
    fireEvent.click(screen.getByRole('button', { name: 'Reload saved data' }))
    await waitFor(() => expect(api.getSamplingSession).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole('button', { name: 'Delete session A' }))
    expect(api.deleteSamplingSession).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Delete session' }))
    await waitFor(() => expect(api.deleteSamplingSession).toHaveBeenCalledWith('session-a'))
    await screen.findByText(/Saved sampling session deleted/)
    expect(window.location.hash).toBe('#experiment=sampling')
  })
  it('links an empty checkpoint list to the first learning experience without creating a session', async () => {
    vi.mocked(api.getSamplingCheckpoints).mockResolvedValue({ checkpoints: [], available_devices: ['cpu'], default_device: 'cpu' })
    render(<SamplingExperiment onBack={vi.fn()} />)
    const link = await screen.findByRole('link', { name: 'Open the first learning experiment' })
    expect(link.getAttribute('href')).toBe('#experiment=small-model-learning')
    expect((screen.getByRole('button', { name: 'Open sampling session' }) as HTMLButtonElement).disabled).toBe(true)
    expect(api.createSamplingSession).not.toHaveBeenCalled()
  })
})
