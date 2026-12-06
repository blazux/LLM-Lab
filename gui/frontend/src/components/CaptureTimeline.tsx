import type { Locale } from '../content/curriculum'
import type { EducationEvent } from '../services/education'

interface Props {
  observations: EducationEvent[]
  index: string
  locale: Locale
  onChange: (value: string) => void
  loading: boolean
  error?: string
  comparisonError?: string
  onRetry: () => void
  minimal?: boolean
}

export default function CaptureTimeline({ observations, index, locale, onChange, loading, error, comparisonError, onRetry, minimal = false }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const position = Math.max(1, Math.min(Number(index) || 1, observations.length))
  const event = observations[position - 1]
  const label = event ? `${t('Capture', 'Capture')} ${position}/${observations.length} · ${t('époque', 'epoch')} ${event.epoch ?? '—'} · ${t('mise à jour', 'update')} ${event.step ?? '—'}` : t('Aucune capture disponible', 'No capture available')
  const button = 'rounded border border-slate-700 px-2 py-1 text-xs text-slate-200 hover:border-cyan-400 disabled:opacity-30'

  return <section aria-label={t('Parcourir l’entraînement', 'Browse training')} className="mt-3 rounded-xl border border-cyan-900 bg-slate-950/80 px-3 py-2">
    <div className="flex items-center justify-between gap-3 text-xs">
      <label htmlFor="training-capture-range" className="font-medium text-cyan-100">{label}</label>
      {!minimal && <div className="flex items-center gap-2">
        <button className={button} disabled={!event || position <= 1} onClick={() => onChange(String(position - 1))}>{t('Capture précédente', 'Previous capture')}</button>
        <button className={button} disabled={!event || position >= observations.length} onClick={() => onChange(String(position + 1))}>{t('Capture suivante', 'Next capture')}</button>
        <button className={button} disabled={!event || position >= observations.length} onClick={() => onChange(String(observations.length))}>{t('Dernière capture', 'Latest capture')}</button>
      </div>}
    </div>
    <input id="training-capture-range" aria-label={t('Capture d’entraînement', 'Training capture')} aria-valuetext={label} type="range" min="1" max={Math.max(1, observations.length)} step="1" value={position} disabled={!event} onChange={event => onChange(event.target.value)} className="mt-2 block h-4 w-full cursor-pointer accent-cyan-400 disabled:cursor-default"/>
    <p className="mt-1 text-[11px] text-slate-400">{minimal ? t('Une capture correspond au premier batch de chaque époque.', 'Each capture records the first batch of an epoch.') : t('Captures espacées : un batch par époque, ou le premier batch après une reprise. La lecture ne modifie aucun poids.', 'Spaced captures: one batch per epoch, or the first batch after resuming. Replay does not update weights.')}</p>
    {loading && <p role="status" className="mt-1 text-xs text-cyan-200">{t('Chargement de la capture…', 'Loading capture…')}</p>}
    {(error || comparisonError) && <div role="alert" className="mt-2 flex items-center gap-3 text-xs text-rose-200"><p>{error ? t('Impossible de charger la capture.', 'Unable to load the capture.') : t('Comparaison des captures indisponible.', 'Capture comparison unavailable.')} {error || comparisonError}</p><button className={button} onClick={onRetry}>{t('Réessayer le chargement', 'Retry loading')}</button></div>}
  </section>
}
