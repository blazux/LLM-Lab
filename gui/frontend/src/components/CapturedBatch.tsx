import type { Locale } from '../content/curriculum'

export default function CapturedBatch({ observation, locale }: { observation: Record<string, any>; locale: Locale }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const labels: number[] = Array.isArray(observation.batch_labels) ? observation.batch_labels.filter((value: unknown) => typeof value === 'number' && Number.isSafeInteger(value)) : []
  const counts = [...new Set(labels)].sort((a, b) => a - b).map(label => [label, labels.filter(value => value === label).length])
  if (!labels.length) return null
  return <details className="my-3 rounded-lg border border-slate-800 p-3">
    <summary className="cursor-pointer text-sm text-cyan-200">{t('Composition du batch enregistré', 'Recorded batch composition')} · {labels.length} {t('exemples', 'examples')}</summary>
    <p className="mt-2 text-xs text-slate-400">{t('Tous ces exemples contribuent à la perte moyenne et au gradient de cette mise à jour. L’image affichée ci-dessous représente un seul exemple du batch.', 'All these examples contribute to the mean loss and gradient of this update. The image below represents a single example from the batch.')}</p>
    <dl className="mt-3 flex flex-wrap gap-3 text-xs">{counts.map(([label, count]) => <div key={label} className="rounded bg-slate-950 px-3 py-2"><dt className="text-slate-400">{t('Étiquette', 'Label')} {label}</dt><dd className="mt-1 font-mono text-cyan-100">{count}</dd></div>)}</dl>
  </details>
}
