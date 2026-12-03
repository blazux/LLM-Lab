import { useState } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'
import Dashboard from '../Dashboard'
import DatasetStep from '../steps/DatasetStep'
import TrainingStep from '../steps/TrainingStep'
import { LanguageSelect, LocaleProvider } from '../../context/LocaleContext'
import { defaultTrainingConfig, defaultTransformerConfig, type TrainingConfig } from '../../types'
import * as education from '../../services/education'

const projects = vi.hoisted(() => ({ createProject: vi.fn(), deleteProject: vi.fn() }))
vi.mock('../../context/ProjectContext', () => ({ useProjects: () => ({ projects: [], loaded: true, loading: false, ...projects }) }))
vi.mock('../../services/education', async original => ({ ...await original<typeof education>(), listEducationProjects: vi.fn() }))

beforeEach(() => {
  localStorage.clear()
  vi.clearAllMocks()
  vi.mocked(education.listEducationProjects).mockResolvedValue([{ id: 'chapter project', chapter_id: '13', name: 'Expérience conservée', graph: { nodes: [], edges: [] }, task: {}, training: {} }])
})

let saved: TrainingConfig
function DataHarness() {
  const [config, setConfig] = useState(defaultTrainingConfig)
  saved = config
  return <DatasetStep projectType="pretrain" config={config} onChange={setConfig} sequenceLength={512} />
}

describe('Project continuity and shared language', () => {
  it('reopens the original curriculum project and keeps independent LLM creation available', async () => {
    render(<LocaleProvider><Dashboard onOpenProject={vi.fn()} /></LocaleProvider>)
    const saved = await screen.findByRole('link', { name: /Expérience conservée/ })
    expect(saved.getAttribute('href')).toBe('#view=curriculum&chapter=13&project=chapter%20project')
    expect(screen.getByRole('region', { name: 'Projets du cursus' })).toBeTruthy()
    expect(screen.getByRole('region', { name: 'Projets LLM' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Nouveau projet' }))
    expect(screen.getByLabelText('Nom du projet')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Préentraînement/ })).toBeTruthy()
  })

  it('translates source selection while preserving language filters, dataset identifiers and pinned ranges', () => {
    render(<LocaleProvider><LanguageSelect /><DataHarness /></LocaleProvider>)
    const original = saved.datasets
    fireEvent.change(screen.getByLabelText('Langue du corpus'), { target: { value: 'French' } })
    expect(within(screen.getByLabelText('Objectif de l’expérience')).getAllByRole('option')).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: '2 000 · vérification du fonctionnement' }))
    expect(saved.datasets).toBe(original)
    fireEvent.click(screen.getByRole('button', { name: 'Utiliser FineWeb2 · Français — remplacer les sources' }))
    expect(saved.datasets[0]).toMatchObject({ name: 'HuggingFaceFW/fineweb-2', subset: 'fra_Latn', take: 2000, skip: 0 })
    expect(saved.datasets[0].revision).toMatch(/^[a-f0-9]{40}$/)
    expect(saved.validation_datasets![0]).toMatchObject({ split: 'test', take: 512 })
    fireEvent.change(screen.getByLabelText('Language / Langue'), { target: { value: 'en' } })
    expect((screen.getByLabelText('Corpus language') as HTMLSelectElement).value).toBe('French')
    expect(screen.getByRole('button', { name: 'Use FineWeb2 · French — replace data sources' })).toBeTruthy()
    expect(saved.datasets[0].name).toBe('HuggingFaceFW/fineweb-2')
  })

  it('uses the curriculum training vocabulary without changing optimizer values', () => {
    const changed = vi.fn()
    render(<LocaleProvider><TrainingStep projectType="pretrain" modelConfig={defaultTransformerConfig()} config={defaultTrainingConfig()} onChange={changed} /></LocaleProvider>)
    expect(screen.getByLabelText('Taux d’apprentissage')).toBeTruthy()
    expect(screen.getByLabelText('Taille de batch')).toBeTruthy()
    expect(screen.getByRole('link', { name: 'Revoir la méthode d’entraînement' }).getAttribute('href')).toBe('#view=curriculum&chapter=13')
    fireEvent.change(screen.getByLabelText('Optimiseur'), { target: { value: 'muon' } })
    expect(changed.mock.calls[0][0].optimizer).toBe('muon')
  })

  it('recovers the curriculum listing independently of the LLM project list', async () => {
    vi.mocked(education.listEducationProjects).mockRejectedValueOnce(new Error('offline'))
    render(<LocaleProvider><Dashboard onOpenProject={vi.fn()} /></LocaleProvider>)
    expect((await screen.findByRole('alert')).textContent).toContain('Les projets du cursus ne peuvent pas être chargés.')
    expect(screen.getByRole('button', { name: 'Créer un projet' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Réessayer' }))
    expect(await screen.findByRole('link', { name: /Expérience conservée/ })).toBeTruthy()
  })
})
