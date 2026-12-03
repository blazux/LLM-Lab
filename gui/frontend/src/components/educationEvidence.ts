import { useEffect, useRef } from 'react'
import { getEducationProject, getEducationRun, type EducationProject, type EducationRun } from '../services/education'

let evidenceRequest = 0
export async function openEducationEvidence(runId: string): Promise<void> {
  const request = ++evidenceRequest
  const source = window.location.href
  const run = await getEducationRun(runId)
  if (request !== evidenceRequest || window.location.href !== source) return
  if (!run.chapter_id) throw new Error('The saved attempt has no chapter reference.')
  const target = `#view=curriculum&chapter=${encodeURIComponent(run.chapter_id)}&attempt=${encodeURIComponent(runId)}`
  if (window.location.hash === target) window.dispatchEvent(new Event('hashchange'))
  else window.location.hash = target
}

/** Opening a proof restores saved state only. It never requests model execution. */
export function useEducationEvidence(chapterId: string | undefined, onLoad: (project: EducationProject, run: EducationRun) => void, onError: (error: unknown) => void): void {
  const callbacks = useRef({onLoad,onError})
  callbacks.current = {onLoad,onError}
  useEffect(() => {
    let active = true, request = 0
    const load = async () => {
      const current = ++request
      const query = new URLSearchParams(window.location.hash.slice(1))
      const id = query.get('attempt')
      if (!id || query.get('chapter') !== chapterId) return
      try {
        const run = await getEducationRun(id)
        if (run.chapter_id !== chapterId || !run.project_id) throw new Error('The saved attempt does not belong to this chapter project.')
        const project = await getEducationProject(run.project_id)
        if (active && request === current) callbacks.current.onLoad(project,run)
      } catch (error) {
        if (active && request === current) callbacks.current.onError(error)
      }
    }
    void load()
    window.addEventListener('hashchange',load)
    return () => {active=false; window.removeEventListener('hashchange',load)}
  },[chapterId])
}

/** Restore an explicitly linked project without creating an attempt or running the model. */
export function useEducationProject(chapterId: string | undefined, onLoad: (project: EducationProject) => void, onError: (error: unknown) => void): void {
  const callbacks = useRef({ onLoad, onError })
  callbacks.current = { onLoad, onError }
  useEffect(() => {
    let active = true, request = 0
    const load = async () => {
      const current = ++request
      const query = new URLSearchParams(window.location.hash.slice(1))
      const id = query.get('project')
      if (!id || !chapterId || query.get('chapter') !== chapterId || query.has('attempt')) return
      try {
        const project = await getEducationProject(id)
        if (project.chapter_id !== chapterId) throw new Error('The saved project does not belong to this chapter.')
        if (active && request === current) callbacks.current.onLoad(project)
      } catch (error) { if (active && request === current) callbacks.current.onError(error) }
    }
    void load()
    window.addEventListener('hashchange', load)
    return () => { active = false; window.removeEventListener('hashchange', load) }
  }, [chapterId])
}
