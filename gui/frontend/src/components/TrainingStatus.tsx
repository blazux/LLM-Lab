import type { Locale } from '../content/curriculum'
import type { EducationRun } from '../services/education'

export interface TrainingStatusProps {
  run?: EducationRun
  pending?: boolean
  locale: Locale
}

/** Reports the selected backend run, including the request before a run is created. */
export default function TrainingStatus({ run, pending = false, locale }: TrainingStatusProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const events = Array.isArray(run?.events) ? run.events : []
  const hasCheckpoint = typeof run?.result?.checkpoint === 'string' && run.result.checkpoint.trim().length > 0
    || events.some(event => event.type === 'checkpoint' && typeof event.artifact === 'string' && event.artifact.trim().length > 0)
  const states: Record<string, { label: string; tone: 'active' | 'ready' | 'waiting' | 'error' | 'idle'; pulse?: boolean }> = {
    queued: { label: t('Entraînement en attente', 'Training queued'), tone: 'waiting', pulse: true },
    starting: { label: t('Démarrage de l’entraînement…', 'Starting training…'), tone: 'active', pulse: true },
    running: { label: t('Entraînement en cours…', 'Training in progress…'), tone: 'active', pulse: true },
    stopping: { label: t('Arrêt de l’entraînement en cours…', 'Stopping training…'), tone: 'waiting', pulse: true },
    completed: hasCheckpoint
      ? { label: t('Modèle prêt !', 'Model ready!'), tone: 'ready' }
      : { label: t('Entraînement terminé · modèle indisponible', 'Training finished · model unavailable'), tone: 'waiting' },
    failed: { label: t('Échec de l’entraînement', 'Training failed'), tone: 'error' },
    error: { label: t('Échec de l’entraînement', 'Training failed'), tone: 'error' },
    interrupted: { label: t('Entraînement interrompu', 'Training interrupted'), tone: 'error' },
    stopped: { label: t('Entraînement arrêté', 'Training stopped'), tone: 'waiting' },
  }
  const state = pending
    ? states.starting
    : run ? states[run.status] || { label: t('État de l’entraînement inconnu', 'Training status unknown'), tone: 'waiting' as const }
      : { label: t('Prêt à entraîner', 'Ready to train'), tone: 'idle' as const }
  const colors = {
    active: 'border-rose-700/70 bg-rose-950/25 text-rose-100',
    ready: 'border-emerald-700/70 bg-emerald-950/30 text-emerald-100',
    waiting: 'border-amber-700/60 bg-amber-950/20 text-amber-100',
    error: 'border-rose-600 bg-rose-950/40 text-rose-100',
    idle: 'border-slate-700 bg-slate-950/60 text-slate-300',
  }
  const dots = { active: 'bg-rose-400', ready: 'bg-emerald-400', waiting: 'bg-amber-400', error: 'bg-rose-500', idle: 'bg-slate-500' }
  return <div role="status" aria-label={t('État de l’entraînement', 'Training status')} aria-live="polite" aria-atomic="true" className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-sm ${colors[state.tone]}`}>
    <span aria-hidden="true" className={`h-2.5 w-2.5 shrink-0 rounded-full ${dots[state.tone]} ${state.pulse ? 'animate-pulse motion-reduce:animate-none' : ''}`}/>
    <span className="font-medium">{state.label}</span>
  </div>
}
