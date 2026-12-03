import React, { createContext, useContext, useState, useCallback, useEffect, useRef } from 'react'
import { v4 as uuidv4 } from 'uuid'
import type { Project, ProjectType, TrainingConfig } from '../types'
import { defaultTransformerConfig, defaultTrainingConfig, defaultSFTConfig, defaultRLHFConfig } from '../types'
import * as api from '../services/projects'
import type { ProjectChanges } from '../services/projects'

const STORAGE_KEY = 'llmlab_v2_projects'
const ARCHIVE_KEY = `${STORAGE_KEY}_migrated`
const PATCH_DELAY = 250
interface ProjectContextValue {
  projects: Project[]
  loading: boolean
  loaded: boolean
  saving: boolean
  error: string | null
  canRetry: boolean
  hasUnsavedChanges: boolean
  createProject: (name: string, type: ProjectType) => Project
  updateProject: (id: string, updates: Partial<Project>) => void
  deleteProject: (id: string) => void
  getProject: (id: string) => Project | undefined
  reloadProjects: () => Promise<void>
  retrySaving: () => void
  discardAndReload: () => void
}
const ProjectContext = createContext<ProjectContextValue | null>(null)
function defaultTraining(type: ProjectType): TrainingConfig { return type === 'sft' ? defaultSFTConfig() : type === 'rlhf' ? defaultRLHFConfig() : defaultTrainingConfig() }
function normalize(project: Project): Project {
  return { ...project, lastRunId: project.lastRunId || undefined, modelConfig: { ...defaultTransformerConfig(), ...project.modelConfig }, trainingConfig: { ...defaultTraining(project.type), ...project.trainingConfig } }
}
function message(error: unknown) {
  const response = (error as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail
  return typeof response === 'string' ? response : error instanceof Error ? error.message : 'The project server could not be reached.'
}
function conflict(error: unknown): { current: Project | null; deleted: boolean } | null {
  const response = (error as { response?: { status?: number; data?: { detail?: { current?: Project | null; deleted?: boolean } } } })?.response
  if (response?.status !== 409) return null
  return { current: response.data?.detail?.current ? normalize(response.data.detail.current) : null, deleted: response.data?.detail?.deleted === true }
}
function changesOnly(updates: Partial<Project>): ProjectChanges {
  const changes: ProjectChanges = {}
  for (const field of ['name', 'type', 'modelConfig', 'trainingConfig', 'currentStep', 'lastRunId'] as const) if (Object.prototype.hasOwnProperty.call(updates, field)) Object.assign(changes, { [field]: updates[field] })
  if (Object.prototype.hasOwnProperty.call(changes, 'lastRunId') && !changes.lastRunId) changes.lastRunId = null
  return changes
}
function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical)
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => [key, canonical(item)]))
  return value
}
function sameCreation(a: Project, b: Project) {
  const fields = ['id', 'name', 'type', 'createdAt', 'modelConfig', 'trainingConfig', 'currentStep', 'lastRunId'] as const
  return fields.every(field => JSON.stringify(canonical(a[field] ?? null)) === JSON.stringify(canonical(b[field] ?? null)))
}
type Operation = { id: number; kind: 'create'; project: Project } | { id: number; kind: 'patch'; changes: ProjectChanges; at: number; updatedAt: string } | { id: number; kind: 'delete' }
type Issue = { message: string; retry: boolean; conflict: boolean }

export function ProjectProvider({ children }: { children: React.ReactNode }) {
  const server = useRef(new Map<string, Project>())
  const pending = useRef(new Map<string, Operation[]>())
  const drafts = useRef(new Map<string, Project | null>())
  const issues = useRef(new Map<string, Issue>())
  const workers = useRef(new Set<string>())
  const inFlight = useRef(new Map<string, number>())
  const alive = useRef(true)
  const loading = useRef(true)
  const loaded = useRef(false)
  const loadError = useRef<string | null>(null)
  const loadTicket = useRef(0)
  const operationId = useRef(0)
  const epoch = useRef(0)
  const changedAt = useRef(new Map<string, number>())
  const lastFocus = useRef(0)
  const [state, setState] = useState({ projects: [] as Project[], loading: true, loaded: false, saving: false, error: null as string | null, canRetry: false, hasUnsavedChanges: false })

  const currentProject = useCallback((id: string): Project | undefined => {
    if (drafts.current.has(id)) return drafts.current.get(id) || undefined
    let project = server.current.get(id)
    for (const operation of pending.current.get(id) || []) {
      if (operation.kind === 'create') project = operation.project
      else if (operation.kind === 'delete') project = undefined
      else if (project) project = { ...project, ...operation.changes, updatedAt: operation.updatedAt }
    }
    return project
  }, [])
  const publish = useCallback(() => {
    if (!alive.current) return
    const ids = new Set([...server.current.keys(), ...pending.current.keys(), ...drafts.current.keys()])
    const projects = [...ids].map(currentProject).filter((project): project is Project => Boolean(project)).sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
    setState({ projects, loading: loading.current, loaded: loaded.current, saving: workers.current.size > 0,
      error: loadError.current || [...issues.current.values()].map(issue => issue.message).join(' ') || null,
      canRetry: Boolean(loadError.current) || [...issues.current.values()].some(issue => issue.retry),
      hasUnsavedChanges: [...pending.current.values()].some(queue => queue.length > 0) })
  }, [currentProject])

  const save = useCallback(async (id: string) => {
    if (!alive.current || !loaded.current || workers.current.has(id) || issues.current.has(id)) return
    workers.current.add(id); publish()
    try {
      while (alive.current && !issues.current.has(id)) {
        const operation = pending.current.get(id)?.[0]
        if (!operation) break
        if (operation.kind === 'patch' && operation.at > Date.now()) { await new Promise(resolve => setTimeout(resolve, Math.min(PATCH_DELAY, operation.at - Date.now()))); continue }
        inFlight.current.set(id, operation.id)
        try {
          if (operation.kind === 'create') server.current.set(id, normalize(await api.createProject(operation.project)))
          else {
            const revision = server.current.get(id)?.revision
            if (revision == null) throw { response: { status: 409, data: { detail: { current: null, deleted: true } } } }
            if (operation.kind === 'delete') { await api.deleteProject(id, revision); server.current.delete(id) }
            else server.current.set(id, normalize(await api.patchProject(id, operation.changes, revision)))
          }
          changedAt.current.set(id, ++epoch.current)
          const queue = pending.current.get(id)
          if (queue?.[0]?.id === operation.id) queue.shift()
          if (!queue?.length) pending.current.delete(id)
        } catch (error) {
          const remote = conflict(error)
          if (operation.kind === 'delete' && remote?.deleted) {
            server.current.delete(id); changedAt.current.set(id, ++epoch.current)
            const queue = pending.current.get(id)
            if (queue?.[0]?.id === operation.id) queue.shift()
            if (!queue?.length) pending.current.delete(id)
            publish(); continue
          }
          if (operation.kind === 'create' && remote?.current && sameCreation(normalize(operation.project), remote.current)) {
            // A previous POST may have committed before its response was lost.
            server.current.set(id, remote.current); changedAt.current.set(id, ++epoch.current)
            const queue = pending.current.get(id)
            if (queue?.[0]?.id === operation.id) queue.shift()
            if (!queue?.length) pending.current.delete(id)
            publish(); continue
          }
          const title = currentProject(id)?.name || 'Project'
          if (remote) {
            // Keep the complete visible draft while retaining the latest CAS base.
            drafts.current.set(id, currentProject(id) || null)
            if (remote.current) server.current.set(id, remote.current); else server.current.delete(id)
            changedAt.current.set(id, ++epoch.current)
            issues.current.set(id, { conflict: true, retry: !remote.deleted && operation.kind !== 'create', message: `${title}: another browser changed or deleted this project. Your unsaved changes are still shown. ${remote.deleted ? 'The server project was deleted; discard the draft to reload.' : 'Retry save to apply your changes to the current server version, or discard them and reload.'}` })
          } else issues.current.set(id, { conflict: false, retry: true, message: `${title}: changes could not be saved. ${message(error)}` })
          break
        } finally { inFlight.current.delete(id) }
        publish()
      }
    } finally { workers.current.delete(id); publish() }
  }, [currentProject, publish])

  const reloadProjects = useCallback(async () => {
    const ticket = ++loadTicket.current, startedAt = epoch.current
    loading.current = true; loadError.current = null; publish()
    try {
      let projects = await api.listProjects()
      if (!alive.current || ticket !== loadTicket.current) return
      try {
        const legacy = localStorage.getItem(STORAGE_KEY)
        if (legacy) {
          const parsed: unknown = JSON.parse(legacy)
          if (!Array.isArray(parsed)) throw new Error('The older browser project list is not valid.')
          if (parsed.length > 0) projects = (await api.migrateProjects(parsed.map(project => normalize(project as Project)))).projects
          if (!alive.current || ticket !== loadTicket.current) return
          // Do not remove a newer legacy edit made while migration was in progress.
          if (localStorage.getItem(STORAGE_KEY) === legacy) { localStorage.setItem(ARCHIVE_KEY, legacy); localStorage.removeItem(STORAGE_KEY) }
        }
      } catch (error) { loadError.current = `Older browser projects could not be migrated or archived. ${message(error)}` }
      if (!alive.current || ticket !== loadTicket.current) return
      const incoming = new Map(projects.map(project => { const normalized = normalize(project); return [normalized.id, normalized] }))
      for (const id of new Set([...pending.current.keys(), ...changedAt.current.keys()])) {
        if (pending.current.has(id) || (changedAt.current.get(id) || 0) > startedAt) {
          const existing = server.current.get(id)
          if (existing) incoming.set(id, existing); else incoming.delete(id)
        }
      }
      server.current = incoming; loaded.current = true
    } catch (error) { if (alive.current && ticket === loadTicket.current) loadError.current = `Projects could not be loaded or migrated. ${message(error)}` }
    finally {
      if (alive.current && ticket === loadTicket.current) {
        loading.current = false; publish()
        if (loaded.current) for (const id of pending.current.keys()) void save(id)
      }
    }
  }, [publish, save])

  useEffect(() => {
    alive.current = true
    void reloadProjects()
    const focus = () => { if (Date.now() - lastFocus.current >= 5000 && !loading.current) { lastFocus.current = Date.now(); void reloadProjects() } }
    const beforeUnload = (event: BeforeUnloadEvent) => { if ([...pending.current.values()].some(queue => queue.length > 0)) { event.preventDefault(); event.returnValue = '' } }
    window.addEventListener('focus', focus)
    window.addEventListener('beforeunload', beforeUnload)
    return () => { alive.current = false; loadTicket.current++; window.removeEventListener('focus', focus); window.removeEventListener('beforeunload', beforeUnload) }
  }, [reloadProjects])

  const createProject = useCallback((name: string, type: ProjectType): Project => {
    const now = new Date().toISOString()
    const project: Project = { id: uuidv4(), name, type, createdAt: now, updatedAt: now, modelConfig: defaultTransformerConfig(), trainingConfig: defaultTraining(type), currentStep: 0 }
    pending.current.set(project.id, [{ id: ++operationId.current, kind: 'create', project }]); publish(); void save(project.id)
    return project
  }, [publish, save])
  const updateProject = useCallback((id: string, updates: Partial<Project>) => {
    const current = currentProject(id)
    if (!current) return
    const changes = changesOnly(updates)
    if (!Object.keys(changes).length) return
    const updatedAt = new Date().toISOString(), queue = pending.current.get(id) || []
    const tail = queue[queue.length - 1]
    if (tail?.kind === 'patch' && tail.id !== inFlight.current.get(id)) queue[queue.length - 1] = { ...tail, changes: { ...tail.changes, ...changes }, at: Date.now() + PATCH_DELAY, updatedAt }
    else queue.push({ id: ++operationId.current, kind: 'patch', changes, at: Date.now() + PATCH_DELAY, updatedAt })
    pending.current.set(id, queue)
    if (drafts.current.has(id)) drafts.current.set(id, { ...current, ...changes, updatedAt })
    publish(); void save(id)
  }, [currentProject, publish, save])
  const deleteProject = useCallback((id: string) => {
    const queue = pending.current.get(id) || [], active = queue.find(operation => operation.id === inFlight.current.get(id))
    if (!server.current.has(id) && !active) { pending.current.delete(id); drafts.current.delete(id); issues.current.delete(id); publish(); return }
    pending.current.set(id, [...(active ? [active] : []), { id: ++operationId.current, kind: 'delete' }])
    if (drafts.current.has(id)) drafts.current.set(id, null)
    publish(); void save(id)
  }, [publish, save])
  const retrySaving = useCallback(() => {
    if (loadError.current) void reloadProjects()
    for (const [id, issue] of issues.current) if (issue.retry) { issues.current.delete(id); drafts.current.delete(id); void save(id) }
    publish()
  }, [publish, reloadProjects, save])
  const discardAndReload = useCallback(() => {
    if (workers.current.size > 0) return
    pending.current.clear(); drafts.current.clear(); issues.current.clear(); publish(); void reloadProjects()
  }, [publish, reloadProjects])
  const getProject = useCallback((id: string) => state.projects.find(project => project.id === id), [state.projects])
  return <ProjectContext.Provider value={{ ...state, createProject, updateProject, deleteProject, getProject, reloadProjects, retrySaving, discardAndReload }}>{children}</ProjectContext.Provider>
}
export function useProjects(): ProjectContextValue {
  const context = useContext(ProjectContext)
  if (!context) throw new Error('useProjects must be used inside ProjectProvider')
  return context
}
