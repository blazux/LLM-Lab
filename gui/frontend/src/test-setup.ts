import { afterEach, beforeEach, vi } from 'vitest'
import { cleanup } from '@testing-library/react'
import type { Project } from './types'
const projectTestStore = vi.hoisted(() => ({ records: new Map<string, Project>(), tombstones: new Set<string>(),
  api: { listProjects: vi.fn(), createProject: vi.fn(), patchProject: vi.fn(), deleteProject: vi.fn(), migrateProjects: vi.fn() } }))
vi.mock('./services/projects', () => projectTestStore.api)
export function getProjectTestStore() { return projectTestStore }
beforeEach(() => {
  projectTestStore.records.clear(); projectTestStore.tombstones.clear()
  const copy = <T,>(value: T): T => structuredClone(value)
  projectTestStore.api.listProjects.mockReset().mockImplementation(async () => copy([...projectTestStore.records.values()]))
  projectTestStore.api.createProject.mockReset().mockImplementation(async (project: Project) => {
    if (projectTestStore.records.has(project.id) || projectTestStore.tombstones.has(project.id)) throw { response: { status: 409, data: { detail: { current: copy(projectTestStore.records.get(project.id) || null), deleted: projectTestStore.tombstones.has(project.id) } } } }
    const saved = { ...copy(project), revision: 1 }; projectTestStore.records.set(saved.id, saved); return copy(saved)
  })
  projectTestStore.api.patchProject.mockReset().mockImplementation(async (id: string, changes: Partial<Project>, revision: number) => {
    const current = projectTestStore.records.get(id)
    if (!current || current.revision !== revision) throw { response: { status: 409, data: { detail: { current: copy(current || null), deleted: !current } } } }
    const saved = { ...current, ...copy(changes), revision: revision + 1, updatedAt: new Date().toISOString() }; projectTestStore.records.set(id, saved); return copy(saved)
  })
  projectTestStore.api.deleteProject.mockReset().mockImplementation(async (id: string, revision: number) => {
    const current = projectTestStore.records.get(id)
    if (!current || current.revision !== revision) throw { response: { status: 409, data: { detail: { current: copy(current || null), deleted: !current } } } }
    projectTestStore.records.delete(id); projectTestStore.tombstones.add(id)
  })
  projectTestStore.api.migrateProjects.mockReset().mockImplementation(async (projects: Project[]) => {
    const created_ids: string[] = [], existing_ids: string[] = [], deleted_ids: string[] = []
    for (const project of projects) {
      if (projectTestStore.tombstones.has(project.id)) deleted_ids.push(project.id)
      else if (projectTestStore.records.has(project.id)) existing_ids.push(project.id)
      else { projectTestStore.records.set(project.id, { ...copy(project), revision: 1 }); created_ids.push(project.id) }
    }
    return { projects: copy([...projectTestStore.records.values()]), created_ids, existing_ids, deleted_ids }
  })
})
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
Object.defineProperty(globalThis, 'ResizeObserver', { value: ResizeObserverStub })
Object.defineProperty(HTMLElement.prototype, 'offsetWidth', { configurable: true, get: () => 1000 })
Object.defineProperty(HTMLElement.prototype, 'offsetHeight', { configurable: true, get: () => 700 })
window.matchMedia = () => ({ matches: false, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {}, dispatchEvent: () => false, media: '', onchange: null })
window.scrollTo = () => {}
afterEach(() => cleanup())
