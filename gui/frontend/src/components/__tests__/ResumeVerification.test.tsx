import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import ResumeVerification from '../ResumeVerification'
import { verifyEducationResume } from '../../services/education'
import type { EducationRun } from '../../services/education'

vi.mock('../../services/education', () => ({
  verifyEducationResume: vi.fn(),
  educationError: (error: any) => error?.response?.data?.detail || error.message,
}))

const baseline = (): EducationRun => ({
  id: 'continuous-run', project_id: 'same-project', status: 'completed', events: [],
  request: { graph: { nodes: [], edges: [] }, task: {}, training: {} },
})
const resumed = (): EducationRun => ({
  ...baseline(), id: 'resumed-run', request: { ...baseline().request!, resume_run_id: 'earlier-checkpoint-run' },
})

beforeEach(() => {
  vi.clearAllMocks()
})

describe('Explicit saved-checkpoint resume verification', () => {
  it('does not execute on opening and requires a completed continuous/resumed pair', () => {
    const first = baseline(), continuation = resumed()
    const view = render(<ResumeVerification run={first} locale="en"/>)
    expect((screen.getByRole('button', { name: 'Verify exact resume' }) as HTMLButtonElement).disabled).toBe(true)
    const invalid = [
      { run: first, comparison: { ...continuation, status: 'stopped' } },
      { run: { ...first, status: 'running' }, comparison: continuation },
      { run: first, comparison: { ...first, id: 'second-continuous-run' } },
      { run: continuation, comparison: { ...continuation, id: 'second-resumed-run' } },
    ]
    for (const pair of invalid) {
      view.rerender(<ResumeVerification {...pair} locale="en"/>)
      expect((screen.getByRole('button', { name: 'Verify exact resume' }) as HTMLButtonElement).disabled).toBe(true)
    }
    view.rerender(<ResumeVerification run={continuation} comparison={first} locale="en"/>)
    expect((screen.getByRole('button', { name: 'Verify exact resume' }) as HTMLButtonElement).disabled).toBe(false)
    expect(verifyEducationResume).not.toHaveBeenCalled()
  })

  it('orients a selected resumed run against the continuous reference and displays a passed check', async () => {
    const onVerified = vi.fn()
    let finish!: (value: Record<string, unknown>) => void
    vi.mocked(verifyEducationResume).mockImplementation(() => new Promise(resolve => { finish = resolve }))
    render(<ResumeVerification run={resumed()} comparison={baseline()} locale="en" onVerified={onVerified}/>)
    expect(verifyEducationResume).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Verify exact resume' }))
    expect(verifyEducationResume).toHaveBeenCalledWith('continuous-run', 'resumed-run')
    expect((screen.getByRole('button', { name: 'Checking checkpoints…' }) as HTMLButtonElement).disabled).toBe(true)
    expect(onVerified).not.toHaveBeenCalled()
    finish({ kind: 'resume_equivalence', passed: true, model_state_equal: true, saved_artifact: 'verifications/success.json' })
    expect(await screen.findByRole('status')).toHaveProperty('textContent', 'Identical final states: parameters, optimizer, progress and random generators verified.')
    expect(onVerified).toHaveBeenCalledTimes(1)
    expect(screen.getByText(/verifications\/success.json/)).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Verify exact resume' }) as HTMLButtonElement).disabled).toBe(false)
  })

  it('keeps reference/resume ordering when the continuous run is selected and displays a failed check in French', async () => {
    const onVerified = vi.fn()
    vi.mocked(verifyEducationResume).mockResolvedValue({ kind: 'resume_equivalence', passed: false, differences: ['optimizer_state'], saved_artifact: 'verifications/different.json' })
    render(<ResumeVerification run={baseline()} comparison={resumed()} locale="fr" onVerified={onVerified}/>)
    expect(verifyEducationResume).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Vérifier la reprise à l’identique' }))
    expect(verifyEducationResume).toHaveBeenCalledWith('continuous-run', 'resumed-run')
    expect(await screen.findByRole('status')).toHaveProperty('textContent', 'L’identité des états finaux n’est pas établie. Consulter les différences et les preuves manquantes.')
    expect(screen.queryByText(/États finaux identiques/)).toBeNull()
    expect(screen.getByText(/optimizer_state/)).toBeTruthy()
    expect(onVerified).toHaveBeenCalledTimes(1)
  })

  it('retains a calculation error visibly and allows an explicit retry without a false success', async () => {
    const onVerified = vi.fn()
    vi.mocked(verifyEducationResume).mockRejectedValueOnce({ response: { data: { detail: 'The saved checkpoint is unavailable.' } } })
    render(<ResumeVerification run={baseline()} comparison={resumed()} locale="en" onVerified={onVerified}/>)
    fireEvent.click(screen.getByRole('button', { name: 'Verify exact resume' }))
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'The saved checkpoint is unavailable.')
    expect(screen.queryByRole('status')).toBeNull()
    expect(onVerified).not.toHaveBeenCalled()
    expect(verifyEducationResume).toHaveBeenCalledTimes(1)
    await waitFor(() => expect((screen.getByRole('button', { name: 'Verify exact resume' }) as HTMLButtonElement).disabled).toBe(false))
  })
})
