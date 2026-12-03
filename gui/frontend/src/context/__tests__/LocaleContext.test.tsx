import { fireEvent, render, screen, act } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { LanguageSelect, LocaleProvider, useLocale } from '../LocaleContext'

function Consumer() { const { t } = useLocale(); return <p>{t('Réseau enregistré', 'Saved network')}</p> }
beforeEach(() => localStorage.clear())
describe('application language', () => {
  it('defaults the application to French and shares changes with every surface', () => {
    const view = render(<LocaleProvider><LanguageSelect/><Consumer/></LocaleProvider>)
    expect(screen.getByText('Réseau enregistré')).toBeTruthy()
    expect(document.documentElement.lang).toBe('fr')
    fireEvent.change(screen.getByLabelText('Language / Langue'), { target: { value: 'en' } })
    expect(screen.getByText('Saved network')).toBeTruthy()
    expect(localStorage.getItem('llmlab-education-locale')).toBe('en')
    expect(document.documentElement.lang).toBe('en')
    view.unmount(); render(<LocaleProvider><Consumer/></LocaleProvider>)
    expect(screen.getByText('Saved network')).toBeTruthy()
  })
  it('updates when another tab changes language', () => {
    render(<LocaleProvider><Consumer/></LocaleProvider>)
    act(() => { localStorage.setItem('llmlab-education-locale', 'en'); window.dispatchEvent(new StorageEvent('storage', { key: 'llmlab-education-locale', newValue: 'en' })) })
    expect(screen.getByText('Saved network')).toBeTruthy()
  })
  it('keeps a session language when browser storage is unavailable', () => {
    render(<LocaleProvider><LanguageSelect/><Consumer/></LocaleProvider>)
    const blocked = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('Storage blocked') })
    try {
      fireEvent.change(screen.getByLabelText('Language / Langue'), { target: { value: 'en' } })
      expect(screen.getByText('Saved network')).toBeTruthy()
      expect(document.documentElement.lang).toBe('en')
    } finally { blocked.mockRestore(); fireEvent.change(screen.getByLabelText('Language / Langue'), { target: { value: 'fr' } }) }
  })
})
