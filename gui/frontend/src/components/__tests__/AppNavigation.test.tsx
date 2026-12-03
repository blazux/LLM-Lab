import { useState } from 'react'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../../App'

vi.mock('../ProjectView', () => ({ default: ({ projectId }: { projectId: string }) => {
  const [initialProject] = useState(projectId)
  return <h1>Project {projectId} · initial {initialProject}</h1>
} }))
vi.mock('../../services/education', async importOriginal => ({ ...await importOriginal<typeof import('../../services/education')>(), listEducationProjects: vi.fn(async () => []) }))
vi.mock('../ProfileView', () => ({ default: () => <h1>Local profile</h1> }))
vi.mock('../ToolsView', () => ({ default: () => <h1>Model Tools workspace</h1> }))
vi.mock('../CurriculumLab', () => ({ default: ({ chapterId, onChapter }: { chapterId?: string; onChapter: (id: string) => void }) => <><h1>Curriculum {chapterId || 'overview'}</h1><button onClick={() => onChapter('01')}>Open chapter one</button></> }))

beforeEach(() => {
  window.history.replaceState(null, '', '/#view=projects')
  localStorage.clear()
  localStorage.setItem('llmlab-education-locale', 'en')
})
const navigation = () => within(screen.getByRole('navigation'))

describe('Curriculum, Projects and Model Tools navigation', () => {
  it('offers three work sections and a profile and sends the project introduction to the curriculum', async () => {
    render(<App />)
    expect(screen.getByRole('heading', { name: 'Projects' })).toBeTruthy()
    expect(await screen.findByRole('heading', { name: 'No projects yet' })).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Open curriculum' }).getAttribute('href')).toBe('#view=curriculum')
    expect(navigation().getAllByRole('button').map(button => button.textContent)).toEqual(['Curriculum', 'Projects', 'Model Tools', 'Profile'])
    expect(navigation().getByRole('button', { name: 'Projects' }).getAttribute('aria-current')).toBe('page')
    expect(screen.queryByRole('button', { name: 'Learn' })).toBeNull()
    fireEvent.click(navigation().getByRole('button', { name: 'Curriculum' }))
    expect(window.location.hash).toBe('#view=curriculum')
    expect(screen.getByRole('heading', { name: 'Curriculum overview' })).toBeTruthy()
    expect(localStorage.getItem('llmlab_v2_projects')).toBeNull()
  })
  it('shows the work sections and profile in French too', () => {
    localStorage.setItem('llmlab-education-locale', 'fr')
    render(<App />)
    expect(navigation().getAllByRole('button').map(button => button.textContent)).toEqual(['Cursus', 'Projets LLM', 'Outils LLM', 'Profil'])
    expect(screen.queryByRole('button', { name: 'Explorations LLM' })).toBeNull()
  })
  it('opens the curriculum by default and restores chapter links without changing projects', async () => {
    window.history.replaceState(null, '', '/')
    const view = render(<App />)
    expect(screen.getByRole('heading', { name: 'Curriculum overview' })).toBeTruthy()
    expect(navigation().getByRole('button', { name: 'Curriculum' }).getAttribute('aria-current')).toBe('page')
    fireEvent.click(screen.getByRole('button', { name: 'Open chapter one' }))
    expect(window.location.hash).toBe('#view=curriculum&chapter=01')
    expect(screen.getByRole('heading', { name: 'Curriculum 01' })).toBeTruthy()
    view.unmount(); render(<App />)
    expect(screen.getByRole('heading', { name: 'Curriculum 01' })).toBeTruthy()
    fireEvent.click(navigation().getByRole('button', { name: 'Projects' }))
    expect(screen.getByRole('heading', { name: 'Projects' })).toBeTruthy()
  })
  it('redirects the former exploration overview to the curriculum', () => {
    window.history.replaceState(null, '', '/#view=learn')
    render(<App />)
    expect(window.location.hash).toBe('#view=curriculum')
    expect(screen.getByRole('heading', { name: 'Curriculum overview' })).toBeTruthy()
    expect(navigation().getByRole('button', { name: 'Curriculum' }).getAttribute('aria-current')).toBe('page')
  })
  it.each([
    ['sampling', '05'], ['context-attention', '08'], ['small-model-learning', '13'], ['residual-connections', '11'],
  ])('redirects the former %s workspace to chapter %s without importing legacy run IDs', (experiment, chapter) => {
    window.history.replaceState(null, '', `/#experiment=${experiment}&run=legacy-run&observation=legacy-observation&session=legacy-session&compare=other`)
    const view = render(<App />)
    expect(screen.getByRole('heading', { name: `Curriculum ${chapter}` })).toBeTruthy()
    expect(window.location.hash).toBe(`#view=curriculum&chapter=${chapter}`)
    expect(screen.queryByText('legacy-run')).toBeNull()
    view.unmount(); render(<App />)
    expect(screen.getByRole('heading', { name: `Curriculum ${chapter}` })).toBeTruthy()
  })
  it('handles a former exploration link reached during navigation', async () => {
    render(<App />)
    await act(async () => {
      window.history.pushState(null, '', '/#experiment=context-attention&observation=saved')
      window.dispatchEvent(new PopStateEvent('popstate'))
    })
    expect(screen.getByRole('heading', { name: 'Curriculum 08' })).toBeTruthy()
    expect(window.location.hash).toBe('#view=curriculum&chapter=08')
    fireEvent.click(navigation().getByRole('button', { name: 'Projects' }))
    expect(screen.getByRole('heading', { name: 'Projects' })).toBeTruthy()
    await act(async () => { window.history.back() })
    await screen.findByRole('heading', { name: 'Curriculum 08' })
    await act(async () => { window.history.forward() })
    await screen.findByRole('heading', { name: 'Projects' })
  })
  it('uses explicit Tools and Project routes and resets project-local state when the linked project changes', async () => {
    window.history.replaceState(null, '', '/#view=project&project=first')
    render(<App />)
    expect(screen.getByRole('heading', { name: 'Project first · initial first' })).toBeTruthy()
    await act(async () => {
      window.history.pushState(null, '', '/#view=project&project=second')
      window.dispatchEvent(new PopStateEvent('popstate'))
    })
    expect(screen.getByRole('heading', { name: 'Project second · initial second' })).toBeTruthy()
    fireEvent.click(navigation().getByRole('button', { name: 'Model Tools' }))
    expect(window.location.hash).toBe('#view=tools')
    expect(screen.getByRole('heading', { name: 'Model Tools workspace' })).toBeTruthy()
    fireEvent.click(navigation().getByRole('button', { name: 'Projects' }))
    expect(window.location.hash).toBe('#view=projects')
    expect(screen.getByRole('heading', { name: 'Projects' })).toBeTruthy()
    await act(async () => { window.history.back() })
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Model Tools workspace' })).toBeTruthy())
  })
})
