import { vi } from 'vitest'
import type { CurriculumState } from './services/curriculumProgress'

const copy = <T,>(value: T): T => structuredClone(value)
const store = {
  state: { schema_version: 1, revision: 0, data: {} } as CurriculumState,
  requests: [] as { method: string; body?: any }[],
}

export function getCurriculumTestStore() { return store }

/** Start a fresh browser session while retaining the real persistence hooks. */
export async function resetCurriculumTestStore(data: Record<string, unknown> = {}) {
  vi.resetModules()
  store.state = { schema_version: 1, revision: 0, data: copy(data) }
  store.requests = []
  const { default: axios } = await import('axios')
  axios.defaults.adapter = async config => {
    if (config.url !== '/api/education/state') throw new Error(`Unexpected HTTP request in curriculum test: ${config.url}`)
    const body = typeof config.data === 'string' ? JSON.parse(config.data) : config.data
    store.requests.push({ method: config.method || 'get', body: copy(body) })
    const response = (value: unknown) => ({ data: copy(value), status: 200, statusText: 'OK', headers: {}, config })
    if (config.method === 'get') return response(store.state)
    if (config.method === 'patch') {
      if (body.expected_revision !== store.state.revision) {
        throw Object.assign(new Error('Progress changed in another client'), {
          response: { status: 409, data: { detail: { current: copy(store.state) } } },
        })
      }
      const next = { ...store.state.data }
      for (const [key, value] of Object.entries(body.changes)) {
        if (value === null) delete next[key]
        else next[key] = copy(value)
      }
      store.state = { ...store.state, revision: store.state.revision + 1, data: next }
      return response(store.state)
    }
    throw new Error(`Unexpected curriculum state operation: ${config.method}`)
  }
  return store
}
