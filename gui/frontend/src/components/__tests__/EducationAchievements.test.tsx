import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import EducationAchievements from '../EducationAchievements'
import * as api from '../../services/achievements'
import type { EducationAchievement, EducationAchievementCatalog } from '../../services/achievements'

vi.mock('../../services/achievements', () => ({ getEducationAchievements: vi.fn(), acknowledgeEducationAchievements: vi.fn() }))

const visible = (): EducationAchievement => ({
  id: 'replicated', secret: false, unlocked: false, category: 'mastery', rule_version: '1',
  title: { fr: 'Pas un coup de chance', en: 'Not a lucky run' },
  description: { fr: 'Conserver plusieurs répétitions.', en: 'Keep several repeats.' },
  condition: { fr: 'Terminer trois seeds sur les mêmes données réservées.', en: 'Complete three seeds on the same held-out data.' },
  progress: { current: 1, target: 3, unit: 'seeds' },
})
const secret = (): EducationAchievement => ({ id: 'opaque-unknown', secret: true, unlocked: false })
const catalog = (achievements: EducationAchievement[] = [visible(), secret()]): EducationAchievementCatalog => ({
  catalog_version: '1', achievements, totals: { unlocked: achievements.filter(row => row.unlocked).length, total: achievements.length, secret: achievements.filter(row => row.secret).length },
})
const unlocked = (awardId: string, pending = false): EducationAchievement => ({
  ...secret(), unlocked: true, category: 'laboratory',
  title: { fr: 'CUDA OOM streak', en: 'CUDA OOM streak' },
  description: { fr: 'Trois rencontres avec les limites de la VRAM.', en: 'Three encounters with the limits of VRAM.' },
  condition: { fr: 'Trois erreurs CUDA de mémoire consécutives sur le même projet.', en: 'Three consecutive CUDA out-of-memory errors in the same project.' },
  award: { id: awardId, achievement_id: 'opaque-unknown', rule_version: '1', awarded_at: '2026-12-02T18:00:00Z', run_ids: ['run-a', 'run-b', 'run-c'], evidence: { run_ids: ['run-a'], parameter_count: 1000000, device: 'cuda' }, artifact_refs: [{ run_id: 'run-a', artifact: 'events.jsonl' }], notification_pending: pending },
})

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(api.getEducationAchievements).mockResolvedValue(catalog())
  vi.mocked(api.acknowledgeEducationAchievements).mockResolvedValue()
  localStorage.clear()
})

describe('Evidence-backed achievement catalogue', () => {
  it('shows visible conditions and measured progress while fully concealing locked secrets', async () => {
    const concealed = { ...secret(), title: { fr: 'FUITE CUDA', en: 'LEAK CUDA' }, condition: { fr: 'Trois OOM', en: 'Three OOMs' }, progress: { current: 2, target: 3, unit: 'runs' }, category: 'laboratory' as const }
    vi.mocked(api.getEducationAchievements).mockResolvedValue(catalog([visible(), concealed]))
    const { container } = render(<EducationAchievements locale="fr" initiallyOpen/>)
    await screen.findByText('Pas un coup de chance')
    expect(screen.getByText('Terminer trois seeds sur les mêmes données réservées.')).toBeTruthy()
    expect(screen.getByRole('progressbar', { name: 'Progression: Pas un coup de chance' }).getAttribute('value')).toBe('1')
    expect(screen.getByText('0 / 2 débloqués')).toBeTruthy()
    expect(screen.getByText('Succès caché')).toBeTruthy()
    expect(screen.queryByText('Laboratoire')).toBeNull()
    expect(container.innerHTML).not.toContain('FUITE CUDA')
    expect(container.innerHTML).not.toContain('Trois OOM')
    expect(container.innerHTML).not.toContain('2 / 3')
    expect(api.acknowledgeEducationAchievements).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('Rechercher un succès'), { target: { value: 'CUDA' } })
    expect(screen.queryByText('Succès caché')).toBeNull()
    expect(screen.getByText('Aucun succès ne correspond à cette recherche.')).toBeTruthy()
  })

  it('reveals earned secrets with saved evidence and opens each unique contributing attempt', async () => {
    const onOpen = vi.fn()
    vi.mocked(api.getEducationAchievements).mockResolvedValue(catalog([unlocked('proof-once')]))
    const { rerender } = render(<EducationAchievements locale="en" initiallyOpen onOpenEvidence={onOpen}/>)
    await screen.findByText('CUDA OOM streak')
    expect(screen.queryByText('Hidden achievement')).toBeNull()
    expect(screen.getByText('Laboratory · Secret discovered')).toBeTruthy()
    expect(screen.getByText('Three consecutive CUDA out-of-memory errors in the same project.')).toBeTruthy()
    expect(screen.getAllByRole('button', { name: /^Open attempt/ })).toHaveLength(3)
    fireEvent.click(screen.getByRole('button', { name: 'Open attempt run-b' }))
    expect(onOpen).toHaveBeenCalledWith('run-b')
    expect(screen.getByText('Parameters').nextElementSibling?.textContent).toBe('1,000,000')
    expect(screen.getByText(/events.jsonl/)).toBeTruthy()
    rerender(<EducationAchievements locale="fr" initiallyOpen onOpenEvidence={onOpen}/>)
    expect(screen.getByText('Laboratoire · Secret découvert')).toBeTruthy()
    expect(screen.getByText('Trois erreurs CUDA de mémoire consécutives sur le même projet.')).toBeTruthy()
    expect(api.getEducationAchievements).toHaveBeenCalledTimes(1)
  })

  it('acknowledges a notification once and keeps the award visible after dismissal and reload', async () => {
    const fresh = unlocked('notification-one', true)
    vi.mocked(api.getEducationAchievements).mockResolvedValue(catalog([fresh]))
    const first = render(<EducationAchievements locale="fr" revision="before" initiallyOpen/>)
    await screen.findByText('Succès déverrouillé')
    await waitFor(() => expect(api.acknowledgeEducationAchievements).toHaveBeenCalledWith(['notification-one']))
    fireEvent.click(screen.getByRole('button', { name: 'Voir les preuves' }))
    expect(screen.getByText('Preuves et tentatives').closest('details')?.open).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Fermer la notification: CUDA OOM streak' }))
    expect(screen.queryByText('Succès déverrouillé')).toBeNull()
    expect(screen.getByText('CUDA OOM streak')).toBeTruthy()
    // Even stale pending data during navigation cannot produce a duplicate toast.
    first.unmount()
    render(<EducationAchievements locale="fr" revision="after" initiallyOpen/>)
    await screen.findByText('CUDA OOM streak')
    expect(screen.queryByText('Succès déverrouillé')).toBeNull()
    expect(api.acknowledgeEducationAchievements).toHaveBeenCalledTimes(1)
    expect(localStorage.length).toBe(0)
  })

  it('filters unlocked, locked and secret entries without turning existing local flags into awards', async () => {
    localStorage.setItem('llmlab-education-achievements', JSON.stringify(['used-model', 'compared-runs']))
    vi.mocked(api.getEducationAchievements).mockResolvedValue(catalog([visible(), secret(), { ...visible(), id: 'another', title: { fr: 'Entraînement repris', en: 'Training resumed' }, unlocked: true }]))
    render(<EducationAchievements locale="en" initiallyOpen/>)
    await screen.findByText('Not a lucky run')
    expect(screen.getByText('1 / 3 unlocked')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Filter achievements'), { target: { value: 'unlocked' } })
    expect(screen.getByText('Training resumed')).toBeTruthy()
    expect(screen.queryByText('Not a lucky run')).toBeNull()
    fireEvent.change(screen.getByLabelText('Filter achievements'), { target: { value: 'locked' } })
    expect(screen.getByText('Not a lucky run')).toBeTruthy()
    expect(screen.getByText('Hidden achievement')).toBeTruthy()
    expect(screen.queryByText('Training resumed')).toBeNull()
    fireEvent.change(screen.getByLabelText('Filter achievements'), { target: { value: 'secret' } })
    expect(screen.getByText('Hidden achievement')).toBeTruthy()
    expect(screen.queryByText('Not a lucky run')).toBeNull()
  })

  it('acknowledges only displayed notifications and presents the next queued award after dismissal', async () => {
    const awards = Array.from({length:4},(_,index) => ({...unlocked(`queued-${index+1}`,true),id:`secret-${index+1}`,title:{fr:`Secret ${index+1}`,en:`Secret ${index+1}`}}))
    vi.mocked(api.getEducationAchievements).mockResolvedValue(catalog(awards))
    render(<EducationAchievements locale="en" initiallyOpen/>)
    await waitFor(()=>expect(screen.getAllByText('Achievement unlocked')).toHaveLength(3))
    expect(api.acknowledgeEducationAchievements).toHaveBeenCalledTimes(1)
    expect(api.acknowledgeEducationAchievements).toHaveBeenCalledWith(['queued-1','queued-2','queued-3'])
    expect(screen.queryByRole('button',{name:'Dismiss notification: Secret 4'})).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Dismiss notification: Secret 1'}))
    await waitFor(()=>expect(api.acknowledgeEducationAchievements).toHaveBeenCalledWith(['queued-4']))
    expect(screen.getByRole('button',{name:'Dismiss notification: Secret 4'})).toBeTruthy()
    expect(screen.getAllByText('Achievement unlocked')).toHaveLength(3)
  })

  it('refreshes only on a changed revision and ignores stale responses after navigation', async () => {
    let resolveOld!: (value: EducationAchievementCatalog) => void
    vi.mocked(api.getEducationAchievements).mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve })).mockResolvedValueOnce(catalog([visible()]))
    const { rerender } = render(<EducationAchievements locale="en" revision="old" initiallyOpen/>)
    rerender(<EducationAchievements locale="en" revision="new" initiallyOpen/>)
    await screen.findByText('Not a lucky run')
    await act(async () => resolveOld(catalog([unlocked('stale-never-notify', true)])))
    expect(screen.queryByText('CUDA OOM streak')).toBeNull()
    expect(api.acknowledgeEducationAchievements).not.toHaveBeenCalled()
    rerender(<EducationAchievements locale="fr" revision="new" initiallyOpen/>)
    expect(api.getEducationAchievements).toHaveBeenCalledTimes(2)
  })

  it('preserves the catalogue during a failed refresh and offers an explicit retry', async () => {
    vi.mocked(api.getEducationAchievements).mockResolvedValueOnce(catalog()).mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(catalog([visible()]))
    const { rerender } = render(<EducationAchievements locale="en" revision="one" initiallyOpen/>)
    await screen.findByText('Not a lucky run')
    rerender(<EducationAchievements locale="en" revision="two" initiallyOpen/>)
    await screen.findByText('Achievements are unavailable right now.')
    expect(screen.getByText('Not a lucky run')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(api.getEducationAchievements).toHaveBeenCalledTimes(3))
    await waitFor(() => expect(screen.queryByText('Achievements are unavailable right now.')).toBeNull())
  })
})
