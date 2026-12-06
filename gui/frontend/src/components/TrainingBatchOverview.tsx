import type { Locale } from '../content/curriculum'
import type { EducationRun } from '../services/education'

export interface TrainingBatchOverviewProps {
  run: EducationRun
  locale: Locale
}

function count(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined
}

function positiveCount(value: unknown): number | undefined {
  const parsed = count(value)
  return parsed !== undefined && parsed > 0 ? parsed : undefined
}

/** Summarizes recorded training metadata; it never runs or updates a model. */
export default function TrainingBatchOverview({ run, locale }: TrainingBatchOverviewProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const events = Array.isArray(run.events) ? run.events : []
  const datasetCount = events.find(event => event.type === 'dataset' && count(event.splits?.train) !== undefined)?.splits?.train
  const metricCount = events.find(event => event.type === 'metric' && count(event.train_count) !== undefined)?.train_count
  const trainCount = count(datasetCount) ?? count(metricCount)
  const batchSize = positiveCount(run.request?.training.batch_size)
  const epochs = positiveCount(run.request?.training.epochs)
  const batchesPerEpoch = trainCount !== undefined && batchSize !== undefined ? Math.ceil(trainCount / batchSize) : undefined
  const planned = batchesPerEpoch !== undefined && epochs !== undefined ? count(batchesPerEpoch * epochs) : undefined
  const steps = events.flatMap(event => {
    const step = count(event.step)
    return (event.type === 'metric' || event.type === 'observation') && step !== undefined ? [step] : []
  })
  const recordedUpdates = steps.length ? Math.max(...steps) : undefined
  const format = (value: number | undefined) => value === undefined ? '—' : new Intl.NumberFormat(locale).format(value)
  const stats: [string, number | undefined][] = [
    [t('Exemples d’entraînement', 'Training examples'), trainCount],
    [t('Taille de batch enregistrée', 'Recorded batch size'), batchSize],
    [t('Batchs par époque', 'Batches per epoch'), batchesPerEpoch],
    [t('Dernière mise à jour suivie', 'Latest recorded update'), recordedUpdates],
  ]

  return <section aria-label={t('Des batchs aux mises à jour', 'From batches to updates')} className="mb-4 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
    <h3 className="font-semibold text-slate-100">{t('Des batchs aux mises à jour', 'From batches to updates')}</h3>
    <div className="mt-3 grid grid-cols-4 gap-3">
      {stats.map(([label, value]) => <div key={label} className="min-w-0 rounded-lg bg-slate-900 p-3">
        <p className="text-xs text-slate-400">{label}</p>
        <output aria-label={label} className="mt-1 block font-mono text-lg text-cyan-100">{format(value)}</output>
      </div>)}
    </div>
    {planned !== undefined && <p className="mt-2 text-xs text-slate-400">{t('Objectif de l’entraînement', 'Training target')} : <output aria-label={t('Mises à jour prévues', 'Planned updates')}>{format(planned)}</output> {t('mises à jour sur', 'updates over')} {format(epochs)} {t('époques', 'epochs')}.</p>}
    <p className="mt-2 text-xs text-slate-400">{t('Une époque correspond à un passage sur tous les exemples d’entraînement. Le dernier batch peut être plus petit.', 'One epoch is one pass through all training examples. The last batch can be smaller.')}</p>
    <p className="mt-3 rounded-lg border border-cyan-900/60 bg-cyan-950/20 px-3 py-2 text-sm leading-relaxed text-cyan-100">{t('Prédictions du batch → perte moyenne → gradients → mise à jour des poids → batch suivant', 'Batch predictions → mean loss → gradients → weight update → next batch')}</p>
    <p className="mt-2 text-xs text-slate-400">{t('Le compteur avance aux captures et aux bilans d’époque enregistrés. Une capture détaille le premier batch de chaque époque, ou le premier batch après une reprise.', 'The counter advances with recorded captures and epoch summaries. A capture details the first batch of each epoch, or the first batch after resuming.')}</p>
  </section>
}
