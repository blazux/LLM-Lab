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

  return <section aria-label={t('Des batchs aux mises à jour', 'From batches to updates')} className="mb-3 rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-2">
    <dl className="grid grid-cols-4 gap-x-4 gap-y-1">
      {stats.map(([label, value]) => <div key={label} className="min-w-0">
        <dt className="text-[11px] text-slate-400">{label}</dt>
        <dd><output aria-label={label} className="font-mono text-base text-cyan-100">{format(value)}</output></dd>
      </div>)}
    </dl>
    {planned !== undefined && <p className="mt-1 text-[11px] text-slate-400">{t('Objectif de l’entraînement', 'Training target')} : <output aria-label={t('Mises à jour prévues', 'Planned updates')}>{format(planned)}</output> {t('mises à jour sur', 'updates over')} {format(epochs)} {t('époques', 'epochs')}.</p>}
    <p className="mt-2 border-t border-slate-800 pt-2 text-xs text-cyan-100">{t('Prédictions du batch → perte moyenne → gradients → mise à jour des poids → batch suivant', 'Batch predictions → mean loss → gradients → weight update → next batch')}</p>
    <details className="mt-1 text-[11px] text-slate-400">
      <summary className="cursor-pointer text-cyan-200">{t('Époques et captures', 'Epochs and captures')}</summary>
      <p className="mt-1">{t('Une époque correspond à un passage sur tous les exemples d’entraînement. Le dernier batch peut être plus petit.', 'One epoch is one pass through all training examples. The last batch can be smaller.')}</p>
      <p className="mt-1">{t('Le compteur avance aux captures et aux bilans d’époque enregistrés. Une capture détaille le premier batch de chaque époque, ou le premier batch après une reprise.', 'The counter advances with recorded captures and epoch summaries. A capture details the first batch of each epoch, or the first batch after resuming.')}</p>
    </details>
  </section>
}
