import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import ProfileView from '../ProfileView'
import { LocaleProvider } from '../../context/LocaleContext'
import * as api from '../../services/profile'
import { listLanguageRuns } from '../../services/education'

vi.mock('../../services/profile', () => ({ getHuggingFaceConnection: vi.fn(), connectHuggingFace: vi.fn(), checkHuggingFaceConnection: vi.fn(), disconnectHuggingFace: vi.fn() }))
vi.mock('../../services/education', () => ({ listLanguageRuns: vi.fn() }))
vi.mock('../EducationAchievements', () => ({ default: ({ locale }: { locale: string }) => <h2>{locale === 'fr' ? 'Succès' : 'Achievements'}</h2> }))
beforeEach(() => {
  vi.resetAllMocks(); localStorage.clear()
  vi.mocked(api.getHuggingFaceConnection).mockResolvedValue({ connected: false, verified: false, source: null })
  vi.mocked(listLanguageRuns).mockResolvedValue([{ id: 'one', chapter_id: '05', status: 'completed', events: [] }, { id: 'two', chapter_id: '05', status: 'completed', events: [] }, { id: 'bad', chapter_id: '08', status: 'failed', events: [] }])
})
describe('local profile', () => {
  it('does not contact the Hub on opening and separates progress from completion claims', async () => {
    render(<LocaleProvider><ProfileView/></LocaleProvider>)
    expect(await screen.findByText('Aucune connexion')).toBeTruthy()
    expect(screen.getByText('Succès')).toBeTruthy()
    expect(screen.getByText('Chapitres avec une tentative terminée').nextElementSibling?.textContent).toBe('1')
    expect(screen.getByText('Tentatives terminées dans cette installation').nextElementSibling?.textContent).toBe('2')
    expect(api.checkHuggingFaceConnection).not.toHaveBeenCalled()
    expect(api.connectHuggingFace).not.toHaveBeenCalled()
  })
  it('connects only on submission, clears the input and never persists the token in browser storage', async () => {
    vi.mocked(api.connectHuggingFace).mockResolvedValue({ connected: true, source: 'profile', verified: true, username: 'test-lab' })
    render(<LocaleProvider><ProfileView/></LocaleProvider>)
    await screen.findByText('Aucune connexion')
    fireEvent.change(screen.getByLabelText('Jeton d’accès Hugging Face'), { target: { value: 'hf_synthetic_token' } })
    expect(api.connectHuggingFace).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Connecter le compte' }))
    expect(await screen.findByText('test-lab')).toBeTruthy()
    expect(api.connectHuggingFace).toHaveBeenCalledWith('hf_synthetic_token')
    expect((screen.getByLabelText('Jeton d’accès Hugging Face') as HTMLInputElement).value).toBe('')
    expect(JSON.stringify(localStorage)).not.toContain('hf_synthetic_token')
  })
  it('keeps failures French without displaying a secret echoed by an upstream failure', async () => {
    vi.mocked(api.connectHuggingFace).mockRejectedValue(new Error('hf_synthetic_token leaked upstream'))
    render(<LocaleProvider><ProfileView/></LocaleProvider>); await screen.findByText('Aucune connexion')
    fireEvent.change(screen.getByLabelText('Jeton d’accès Hugging Face'), { target: { value: 'hf_synthetic_token' } })
    fireEvent.click(screen.getByRole('button', { name: 'Connecter le compte' }))
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Connexion refusée'))
    expect(screen.queryByText(/leaked upstream/)).toBeNull()
  })
  it('removes only the profile connection and shows the remaining server source', async () => {
    vi.mocked(api.getHuggingFaceConnection).mockResolvedValue({ connected: true, source: 'profile', verified: true, username: 'test-lab' })
    vi.mocked(api.disconnectHuggingFace).mockResolvedValue({ connected: true, source: 'environment', verified: false })
    render(<LocaleProvider><ProfileView/></LocaleProvider>)
    fireEvent.click(await screen.findByRole('button', { name: 'Retirer la connexion du profil' }))
    expect(await screen.findByText('Identifiants fournis par la configuration du serveur.')).toBeTruthy()
    expect(api.disconnectHuggingFace).toHaveBeenCalledOnce()
    expect(screen.queryByRole('button', { name: 'Retirer la connexion du profil' })).toBeNull()
  })
})
