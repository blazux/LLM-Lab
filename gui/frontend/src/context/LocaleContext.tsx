import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import type { Locale } from '../content/curriculum'

export const LOCALE_KEY = 'llmlab-education-locale'
const EVENT = 'education-locale'
let sessionOverride: Locale | undefined
export function readLocale(fallback: Locale = 'fr'): Locale {
  if (sessionOverride) return sessionOverride
  try { const saved = localStorage.getItem(LOCALE_KEY); return saved === 'fr' || saved === 'en' ? saved : fallback } catch { return fallback }
}
function saveLocale(value: Locale) {
  try { localStorage.setItem(LOCALE_KEY, value); sessionOverride = undefined } catch { sessionOverride = value }
  window.dispatchEvent(new CustomEvent(EVENT, { detail: value }))
}
type LocaleValue = { locale: Locale; setLocale: (value: Locale) => void; t: (fr: string, en: string) => string }
const LocaleContext = createContext<LocaleValue | null>(null)

function useLocalLocale(fallback: Locale): LocaleValue {
  const [locale, update] = useState<Locale>(() => readLocale(fallback))
  useEffect(() => {
    const sync = (event: Event) => {
      if (event instanceof CustomEvent && (event.detail === 'fr' || event.detail === 'en')) update(event.detail)
      else { if (event.type === 'storage') sessionOverride = undefined; update(readLocale(fallback)) }
    }
    window.addEventListener(EVENT, sync)
    window.addEventListener('storage', sync)
    return () => { window.removeEventListener(EVENT, sync); window.removeEventListener('storage', sync) }
  }, [fallback])
  const setLocale = useCallback((value: Locale) => { update(value); saveLocale(value) }, [])
  const t = useCallback((fr: string, en: string) => locale === 'fr' ? fr : en, [locale])
  return useMemo(() => ({ locale, setLocale, t }), [locale, setLocale, t])
}

export function LocaleProvider({ children }: { children: ReactNode }) {
  const value = useLocalLocale('fr')
  useEffect(() => { document.documentElement.lang = value.locale }, [value.locale])
  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>
}

/** Standalone legacy components keep their English default; the application defaults to French. */
export function useLocale(fallback: Locale = 'en'): LocaleValue {
  const inherited = useContext(LocaleContext)
  const local = useLocalLocale(fallback)
  return inherited || local
}

export function LanguageSelect({ standaloneOnly = false }: { standaloneOnly?: boolean }) {
  const inherited = useContext(LocaleContext)
  const { locale, setLocale, t } = useLocale('fr')
  if (standaloneOnly && inherited) return null
  return <label className="text-xs text-slate-400">{t('Langue', 'Language')}<select aria-label="Language / Langue" value={locale} onChange={event => setLocale(event.target.value as Locale)} className="ml-2 rounded-lg border border-slate-700 bg-slate-950 px-2 py-2 text-sm text-slate-100"><option value="fr">Français</option><option value="en">English</option></select></label>
}
