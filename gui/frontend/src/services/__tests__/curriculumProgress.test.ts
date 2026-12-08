import { beforeEach, describe, expect, it } from 'vitest'
import { getCurriculumTestStore, resetCurriculumTestStore } from '../../test-curriculum-store'

let progress: typeof import('../curriculumProgress')
beforeEach(async () => {
  localStorage.clear()
  await resetCurriculumTestStore()
  progress = await import('../curriculumProgress')
})

describe('Saved curriculum progress', () => {
  it('saves chapter work and reopens it in a fresh browser session', async () => {
    await progress.updateChapterProgress('04', { drawings: [{ id: 'zero', label: 0 }], visited: true })
    const saved = getCurriculumTestStore().state
    await resetCurriculumTestStore(saved.data)
    progress = await import('../curriculumProgress')
    expect(await progress.getChapterProgress('04')).toEqual({ drawings: [{ id: 'zero', label: 0 }], visited: true })
  })

  it('keeps unsent edits across a page reload', async () => {
    await progress.getCurriculumState()
    progress.stageChapterProgress('05', { prompt: 'bonjour' })
    expect(getCurriculumTestStore().state.data['chapter:05']).toBeUndefined()
    await resetCurriculumTestStore()
    progress = await import('../curriculumProgress')
    await progress.flushCurriculumState()
    expect(getCurriculumTestStore().state.data['chapter:05']).toEqual({ prompt: 'bonjour' })
  })

  it('merges visits from another browser without replacing its chapter work', async () => {
    await progress.getCurriculumState()
    const store = getCurriculumTestStore()
    store.state = { schema_version: 1, revision: 1, data: {
      'chapter:02': { visited: true, visited_at: '2026-12-08T15:00:00Z', view: { selected: 'weights' } },
      'chapter:03': { visited: true },
    } }
    await progress.markChapterVisited('02')
    expect(store.state.data['chapter:02']).toMatchObject({ visited: true, view: { selected: 'weights' } })
    expect(store.state.data['chapter:03']).toEqual({ visited: true })
    expect(store.state.data.last_chapter).toBe('02')
    expect(store.requests.filter(request => request.method === 'patch')).toHaveLength(2)
  })

  it('retains conflicting drawings until an explicit retry', async () => {
    await progress.getCurriculumState()
    progress.stageChapterProgress('04', { drawings: ['local'] })
    const store = getCurriculumTestStore()
    store.state = { schema_version: 1, revision: 1, data: { 'chapter:04': { drawings: ['remote'] } } }
    await expect(progress.flushCurriculumState()).rejects.toMatchObject({ response: { status: 409 } })
    expect(store.state.data['chapter:04']).toEqual({ drawings: ['remote'] })
    expect(progress.peekCurriculumState()?.data['chapter:04']).toEqual({ drawings: ['local'] })
    expect(progress.hasPendingCurriculumState('chapter:04')).toBe(true)
    await progress.retryCurriculumState()
    expect(store.state.data['chapter:04']).toEqual({ drawings: ['local'] })
    expect(progress.hasPendingCurriculumState()).toBe(false)
  })

  it('imports legacy visits without inventing training results', async () => {
    localStorage.setItem('llmlab-education-progress', JSON.stringify({ '01': { visited: true }, '05': { visited: true }, '99': { visited: true } }))
    await progress.getCurriculumState()
    await progress.flushCurriculumState()
    expect(getCurriculumTestStore().state.data).toEqual({ 'chapter:01': { visited: true }, 'chapter:05': { visited: true } })
  })
})
