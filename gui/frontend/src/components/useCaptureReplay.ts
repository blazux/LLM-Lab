import { useEffect, useRef, useState } from 'react'
import * as api from '../services/education'
import type { EducationEvent, EducationRun } from '../services/education'

type Capture = Record<string, any>
const identity = (event: EducationEvent | undefined) => event ? JSON.stringify(event) : ''

/** Reads immutable capture artifacts. The displayed values always belong to the selected run and event. */
export default function useCaptureReplay(run: EducationRun | undefined, index: string, compare = false) {
  const events = (run?.events || []).filter(event => event.type === 'observation')
  const selected = events[Number(index) - 1]
  const eventKey = identity(selected)
  const key = run && selected ? `${run.id}:${eventKey}` : ''
  const [revision, setRevision] = useState(0)
  const [current, setCurrent] = useState<{ key: string; observation?: Capture; error?: string; loading?: boolean }>({ key: '' })
  const [comparison, setComparison] = useState<{ key: string; reference?: Capture; previous?: Capture; error?: string }>({ key: '' })
  const cache = useRef({ runId: '', values: new Map<string, Capture>(), pending: new Map<string, Promise<Capture>>() })
  if (cache.current.runId !== run?.id) cache.current = { runId: run?.id || '', values: new Map(), pending: new Map() }

  const load = (event: EducationEvent): Promise<Capture> => {
    const bucket = cache.current
    const id = identity(event)
    const saved = bucket.values.get(id)
    if (saved) return Promise.resolve(saved)
    const pending = bucket.pending.get(id)
    if (pending) return pending
    const request = (event.artifact ? api.getEducationArtifact(run!.id, event.artifact) : Promise.resolve(event.observation || event))
      .then(value => {
        const capture = { ...value, _runId: bucket.runId, _captureKey: id }
        bucket.values.set(id, capture)
        // Keep the first capture as the fixed color reference; retain a small navigation cache.
        while (bucket.values.size > 8) {
          const oldest = [...bucket.values.keys()].find(candidate => candidate !== identity(events[0]) && candidate !== id)
          if (!oldest) break
          bucket.values.delete(oldest)
        }
        return capture
      }).finally(() => bucket.pending.delete(id))
    bucket.pending.set(id, request)
    return request
  }

  useEffect(() => {
    let active = true
    if (!selected || !run) { setCurrent({ key: '' }); return }
    setCurrent({ key, loading: true })
    void load(selected).then(observation => {
      if (active) setCurrent({ key, observation })
    }).catch(problem => {
      if (active) setCurrent({ key, error: api.educationError(problem) })
    })
    return () => { active = false }
  }, [key, revision])

  const referenceKey = compare ? identity(events[0]) : ''
  const previousKey = compare ? identity(events[Number(index) - 2]) : ''
  useEffect(() => {
    let active = true
    setComparison({ key })
    if (!compare || !run || !selected) return
    const requests = [['reference', events[0]], ['previous', events[Number(index) - 2]]] as const
    for (const [field, event] of requests) {
      if (!event) continue
      void load(event).then(value => {
        if (active) setComparison(previous => ({ ...previous, key, [field]: value }))
      }).catch(problem => {
        if (active) setComparison(previous => ({ ...previous, key, error: api.educationError(problem) }))
      })
    }
    return () => { active = false }
  }, [key, compare, referenceKey, previousKey, revision])

  return {
    observation: current.key === key && key ? current.observation : undefined,
    loading: !!key && (current.key !== key || !!current.loading),
    error: current.key === key ? current.error : undefined,
    referenceObservation: comparison.key === key ? comparison.reference : undefined,
    previousObservation: comparison.key === key ? comparison.previous : undefined,
    comparisonError: comparison.key === key ? comparison.error : undefined,
    retry: () => setRevision(value => value + 1),
  }
}
