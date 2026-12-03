import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { useState } from 'react'
import { ProjectProvider, useProjects } from '../ProjectContext'
import ProjectPersistenceNotice from '../../components/ProjectPersistenceNotice'
import ProjectView from '../../components/ProjectView'
import { defaultTrainingConfig, defaultTransformerConfig, type Project } from '../../types'
import * as api from '../../services/projects'
import { getProjectTestStore } from '../../test-setup'

vi.mock('../../components/steps/RunStep', () => ({ default: ({ project }: { project: Project }) => <h2>Run stage · {project.name}</h2> }))
vi.mock('../../components/steps/ModelStep', () => ({ default: () => <h2>Model stage</h2> }))
const store = getProjectTestStore()
const legacyKey = 'llmlab_v2_projects'
const fixture: Project = { id: 'server-project', name: 'Server project', type: 'pretrain', modelConfig: defaultTransformerConfig(), trainingConfig: defaultTrainingConfig(), currentStep: 3, createdAt: '2026-11-20T10:00:00Z', updatedAt: '2026-11-20T10:00:00Z', revision: 1 }
function Client({ label = 'client', initialId = fixture.id }: { label?: string; initialId?: string }) {
  const context = useProjects()
  const [id, setId] = useState(initialId)
  const project = context.getProject(id)
  return <section aria-label={label}><ProjectPersistenceNotice /><output aria-label="Project state">{JSON.stringify({ ...context, project })}</output>
    <button onClick={() => setId(context.createProject('New project', 'pretrain').id)}>Create</button>
    <button onClick={() => context.updateProject(id, { name: 'Local edit' })}>Rename</button>
    <button onClick={() => context.updateProject(id, { modelConfig: { ...project!.modelConfig, d_model: 256 } })}>Graph 256</button>
    <button onClick={() => context.updateProject(id, { modelConfig: { ...project!.modelConfig, d_model: 512 } })}>Graph 512</button>
    <button onClick={() => context.updateProject(id, { currentStep: 2 })}>Step 2</button>
    <button onClick={() => context.updateProject(id, { lastRunId: '' })}>Clear run link</button>
    <button onClick={() => context.deleteProject(id)}>Delete</button>
    <button onClick={() => void context.reloadProjects()}>Refresh</button>
  </section>
}
const client = (name = 'client') => within(screen.getByRole('region', { name }))
const state = (name = 'client') => JSON.parse(client(name).getByLabelText('Project state').textContent!) as { loaded: boolean; loading: boolean; saving: boolean; error: string | null; hasUnsavedChanges: boolean; projects: Project[]; project?: Project }
async function loaded(name = 'client') { await waitFor(() => expect(state(name).loaded).toBe(true)) }
function renderClient(label = 'client') { return render(<ProjectProvider><Client label={label} /></ProjectProvider>) }
function deferred<T>() { let resolve!: (value: T) => void, reject!: (reason: unknown) => void; const promise = new Promise<T>((done, fail) => { resolve = done; reject = fail }); return { promise, resolve, reject } }
beforeEach(() => { localStorage.clear(); store.records.set(fixture.id, structuredClone(fixture)) })

describe('Server-owned projects', () => {
  it('loads the same project in a second client without browser storage and waits for saved project steps on direct links', async () => {
    const first = renderClient('first'); await loaded('first')
    expect(state('first').project!.name).toBe('Server project')
    expect(localStorage.getItem(legacyKey)).toBeNull()
    first.unmount()
    const list = deferred<Project[]>()
    vi.mocked(api.listProjects).mockReturnValueOnce(list.promise)
    render(<ProjectProvider><ProjectView projectId={fixture.id} onBack={vi.fn()} /></ProjectProvider>)
    expect(screen.getByText('Loading project…')).toBeTruthy()
    expect(screen.queryByText('Project not found')).toBeNull()
    await act(async () => list.resolve([structuredClone(fixture)]))
    expect(await screen.findByRole('heading', { name: 'Run stage · Server project' })).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Model stage' })).toBeNull()
  })
  it('migrates only missing legacy projects and never overwrites current data or resurrects tombstones', async () => {
    const legacy = [{ ...fixture, name: 'Old browser version', revision: undefined }, { ...fixture, id: 'legacy-new', name: 'Older local project', revision: undefined }, { ...fixture, id: 'deleted', revision: undefined }]
    store.tombstones.add('deleted')
    localStorage.setItem(legacyKey, JSON.stringify(legacy))
    const migration = deferred<api.ProjectMigration>(), migrate = vi.mocked(api.migrateProjects).getMockImplementation()!
    vi.mocked(api.migrateProjects).mockImplementationOnce(async projects => { await migration.promise; return migrate(projects) })
    renderClient()
    await waitFor(() => expect(api.migrateProjects).toHaveBeenCalled())
    expect(localStorage.getItem(legacyKey)).toBe(JSON.stringify(legacy))
    await act(async () => migration.resolve({ projects: [], created_ids: [], existing_ids: [], deleted_ids: [] }))
    await loaded()
    expect(state().projects.map(project => project.name).sort()).toEqual(['Older local project', 'Server project'])
    expect(store.records.has('deleted')).toBe(false)
    expect(localStorage.getItem(legacyKey)).toBeNull()
    expect(localStorage.getItem(`${legacyKey}_migrated`)).toBe(JSON.stringify(legacy))
  })
  it('keeps successful server data usable when migration fails, then retries without losing the original browser data', async () => {
    const legacy = JSON.stringify([{ ...fixture, id: 'legacy-new', name: 'Pending migration' }]); localStorage.setItem(legacyKey, legacy)
    vi.mocked(api.migrateProjects).mockRejectedValueOnce(new Error('Migration offline'))
    renderClient(); await loaded()
    expect(state().project!.name).toBe('Server project')
    expect(client().getByRole('alert').textContent).toContain('Migration offline')
    expect(localStorage.getItem(legacyKey)).toBe(legacy)
    fireEvent.click(client().getByRole('button', { name: 'Retry loading' }))
    await waitFor(() => expect(state().projects.some(project => project.id === 'legacy-new')).toBe(true))
    expect(localStorage.getItem(legacyKey)).toBeNull()
    expect(state().error).toBeNull()
  })
  it('keeps server projects accessible and the original legacy content when JSON or archive storage is broken', async () => {
    localStorage.setItem(legacyKey, '{broken')
    const view = renderClient(); await loaded()
    expect(state().project!.name).toBe('Server project')
    expect(state().error).toContain('Older browser projects')
    expect(localStorage.getItem(legacyKey)).toBe('{broken')
    view.unmount()
    localStorage.setItem(legacyKey, JSON.stringify([{ ...fixture, id: 'legacy-new' }]))
    const original = Storage.prototype.setItem
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(function (this: Storage, key, value) { if (key === `${legacyKey}_migrated`) throw new Error('Storage quota'); original.call(this, key, value) })
    renderClient('next'); await loaded('next')
    expect(state('next').projects).toHaveLength(2)
    expect(state('next').error).toContain('Storage quota')
    expect(localStorage.getItem(legacyKey)).not.toBeNull()
    storage.mockRestore()
  })
  it('serializes edits behind optimistic creation and coalesces rapid graph and step changes into one partial patch', async () => {
    const created = deferred<Project>()
    vi.mocked(api.createProject).mockReturnValueOnce(created.promise)
    renderClient(); await loaded()
    fireEvent.click(client().getByRole('button', { name: 'Create' }))
    const draft = state().project!
    expect(draft.name).toBe('New project')
    expect(state().saving).toBe(true)
    fireEvent.click(client().getByRole('button', { name: 'Rename' }))
    fireEvent.click(client().getByRole('button', { name: 'Graph 256' }))
    fireEvent.click(client().getByRole('button', { name: 'Graph 512' }))
    fireEvent.click(client().getByRole('button', { name: 'Step 2' }))
    expect(api.patchProject).not.toHaveBeenCalled()
    await act(async () => { const saved = { ...draft, revision: 1 }; store.records.set(draft.id, saved); created.resolve(saved) })
    await waitFor(() => expect(api.patchProject).toHaveBeenCalledTimes(1))
    expect(api.patchProject).toHaveBeenCalledWith(draft.id, { name: 'Local edit', modelConfig: { ...draft.modelConfig, d_model: 512 }, currentStep: 2 }, 1)
    await waitFor(() => expect(state().hasUnsavedChanges).toBe(false))
    expect(store.records.get(draft.id)!.modelConfig.d_model).toBe(512)
    expect(store.records.get(draft.id)!.revision).toBe(2)
  })
  it('keeps a conflicting local draft and waits for explicit retry before updating the other client version', async () => {
    render(<><ProjectProvider><Client label="first" /></ProjectProvider><ProjectProvider><Client label="second" /></ProjectProvider></>)
    await loaded('first'); await loaded('second')
    fireEvent.click(client('first').getByRole('button', { name: 'Rename' }))
    await waitFor(() => expect(store.records.get(fixture.id)!.revision).toBe(2))
    fireEvent.click(client('second').getByRole('button', { name: 'Graph 512' }))
    await waitFor(() => expect(state('second').error).toContain('another browser'))
    expect(state('second').project!.modelConfig.d_model).toBe(512)
    expect(store.records.get(fixture.id)!.modelConfig.d_model).toBe(fixture.modelConfig.d_model)
    expect(api.patchProject).toHaveBeenCalledTimes(2)
    fireEvent.click(client('second').getByRole('button', { name: 'Retry save' }))
    await waitFor(() => expect(store.records.get(fixture.id)!.revision).toBe(3))
    expect(store.records.get(fixture.id)!.name).toBe('Local edit')
    expect(store.records.get(fixture.id)!.modelConfig.d_model).toBe(512)
    expect(api.patchProject).toHaveBeenLastCalledWith(fixture.id, { modelConfig: { ...fixture.modelConfig, d_model: 512 } }, 2)
    expect(state('second').error).toBeNull()
  })
  it('does not recreate a deleted project when an edit conflicts, and discards only through explicit action', async () => {
    renderClient(); await loaded()
    store.records.delete(fixture.id); store.tombstones.add(fixture.id)
    fireEvent.click(client().getByRole('button', { name: 'Rename' }))
    await waitFor(() => expect(state().error).toContain('deleted'))
    expect(state().project!.name).toBe('Local edit')
    expect(client().queryByRole('button', { name: 'Retry save' })).toBeNull()
    fireEvent.click(client().getByRole('button', { name: 'Discard unsaved changes and reload' }))
    await waitFor(() => expect(state().projects).toHaveLength(0))
    expect(api.createProject).not.toHaveBeenCalled()
    expect(store.records.has(fixture.id)).toBe(false)
  })
  it('recovers a create whose response was lost and then saves edits queued after its creation', async () => {
    vi.mocked(api.createProject).mockImplementationOnce(async project => { store.records.set(project.id, { ...structuredClone(project), revision: 1 }); throw new Error('Lost create response') })
    renderClient(); await loaded()
    fireEvent.click(client().getByRole('button', { name: 'Create' }))
    await waitFor(() => expect(state().error).toContain('Lost create response'))
    fireEvent.click(client().getByRole('button', { name: 'Rename' }))
    fireEvent.click(client().getByRole('button', { name: 'Retry save' }))
    await waitFor(() => expect(state().hasUnsavedChanges).toBe(false))
    expect(state().project!.name).toBe('Local edit')
    expect(store.records.get(state().project!.id)!.revision).toBe(2)
    expect(state().error).toBeNull()
  })
  it('recognizes an already completed deletion after a lost response', async () => {
    vi.mocked(api.deleteProject).mockImplementationOnce(async id => { store.records.delete(id); store.tombstones.add(id); throw new Error('Lost delete response') })
    renderClient(); await loaded()
    fireEvent.click(client().getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(state().error).toContain('Lost delete response'))
    fireEvent.click(client().getByRole('button', { name: 'Retry save' }))
    await waitFor(() => expect(state().hasUnsavedChanges).toBe(false))
    expect(state().projects).toHaveLength(0)
    expect(state().error).toBeNull()
  })
  it('protects pending edits from focus reloads, guards tab exit, and clears the guard after saving', async () => {
    const patch = deferred<Project>()
    vi.mocked(api.patchProject).mockReturnValueOnce(patch.promise)
    renderClient(); await loaded()
    fireEvent.click(client().getByRole('button', { name: 'Rename' }))
    const exit = new Event('beforeunload', { cancelable: true }); window.dispatchEvent(exit)
    expect(exit.defaultPrevented).toBe(true)
    store.records.set(fixture.id, { ...fixture, name: 'Remote edit', revision: 2 })
    act(() => window.dispatchEvent(new Event('focus')))
    await waitFor(() => expect(api.listProjects).toHaveBeenCalledTimes(2))
    expect(state().project!.name).toBe('Local edit')
    await waitFor(() => expect(api.patchProject).toHaveBeenCalledTimes(1))
    await act(async () => patch.resolve({ ...fixture, name: 'Local edit', revision: 2 }))
    await waitFor(() => expect(state().hasUnsavedChanges).toBe(false))
    const savedExit = new Event('beforeunload', { cancelable: true }); window.dispatchEvent(savedExit)
    expect(savedExit.defaultPrevented).toBe(false)
  })
  it('shows a loading error without a false not-found state, then retries the server list', async () => {
    vi.mocked(api.listProjects).mockRejectedValueOnce(new Error('Server offline'))
    render(<ProjectProvider><ProjectPersistenceNotice /><ProjectView projectId={fixture.id} onBack={vi.fn()} /></ProjectProvider>)
    await screen.findByText('Project data is unavailable.')
    expect(screen.queryByText('Project not found')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry loading' }))
    expect(await screen.findByRole('heading', { name: 'Run stage · Server project' })).toBeTruthy()
  })
  it('normalizes empty legacy run links and clears a saved selection with the API null contract', async () => {
    localStorage.setItem(legacyKey, JSON.stringify([{ ...fixture, id: 'older-project', lastRunId: '' }]))
    renderClient(); await loaded()
    expect(vi.mocked(api.migrateProjects).mock.calls[0][0][0].lastRunId).toBeUndefined()
    fireEvent.click(client().getByRole('button', { name: 'Clear run link' }))
    await waitFor(() => expect(api.patchProject).toHaveBeenCalledWith(fixture.id, { lastRunId: null }, 1))
    await waitFor(() => expect(state().hasUnsavedChanges).toBe(false))
    expect(state().project!.lastRunId).toBeUndefined()
  })
})
