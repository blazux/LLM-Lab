import { act, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { useState } from 'react'
import { openEducationEvidence, useEducationProject } from '../educationEvidence'
import * as api from '../../services/education'

vi.mock('../../services/education', () => ({ getEducationProject: vi.fn(), getEducationRun: vi.fn() }))
const project = { id: 'project-a', chapter_id: '05', name: 'Saved network', graph: { nodes: [], edges: [] }, task: {}, training: {} }
function View() { const [name, setName] = useState('Empty'); useEducationProject('05', value => setName(value.name), error => setName((error as Error).message)); return <p>{name}</p> }
beforeEach(() => { vi.resetAllMocks(); window.history.replaceState(null, '', '/#view=curriculum&chapter=05&project=project-a') })
describe('saved curriculum links', () => {
  it('restores a project by ID without starting any computation', async () => {
    vi.mocked(api.getEducationProject).mockResolvedValue(project)
    render(<View/>); expect(await screen.findByText('Saved network')).toBeTruthy()
    expect(api.getEducationProject).toHaveBeenCalledWith('project-a')
    expect(api.getEducationRun).not.toHaveBeenCalled()
  })
  it('rejects a project from a different chapter', async () => {
    vi.mocked(api.getEducationProject).mockResolvedValue({ ...project, chapter_id: '08' })
    render(<View/>); expect(await screen.findByText('The saved project does not belong to this chapter.')).toBeTruthy()
  })
  it('discards a pending project response after a different link is selected', async () => {
    let resolve!: (value: typeof project) => void
    vi.mocked(api.getEducationProject).mockReturnValueOnce(new Promise(done => { resolve = done }))
    render(<View/>)
    await act(async () => { window.history.pushState(null, '', '/#view=curriculum&chapter=05'); window.dispatchEvent(new Event('hashchange')); resolve(project) })
    expect(screen.getByText('Empty')).toBeTruthy()
  })
  it('does not navigate back to a proof after the user has left the source page', async () => {
    let resolve!: (value: any) => void
    vi.mocked(api.getEducationRun).mockReturnValue(new Promise(done => { resolve = done }))
    const pending = openEducationEvidence('run-a')
    window.history.pushState(null, '', '/#view=projects')
    resolve({ id: 'run-a', chapter_id: '05' }); await pending
    expect(window.location.hash).toBe('#view=projects')
  })
})
