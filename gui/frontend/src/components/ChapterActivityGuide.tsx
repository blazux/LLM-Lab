import type { Locale } from '../content/curriculum'
import { chapterActivity } from '../content/chapter-activities'

export function GuidedExperiment({ chapterId, locale }: { chapterId: string; locale: Locale }) {
  const activity = chapterActivity(chapterId)
  if (!activity) return null
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  return <section id="chapter-experiment" aria-labelledby="chapter-experiment-title" className="mb-4 scroll-mt-4 rounded-xl border border-cyan-900/60 bg-slate-900/40 p-3">
    <h2 id="chapter-experiment-title" className="text-sm font-semibold text-cyan-100">{t('Expérience guidée', 'Guided experiment')}</h2>
    <p className="mt-1 text-sm text-slate-200">{activity.question[locale]}</p>
    <dl className="mt-3 grid grid-cols-2 gap-5 text-xs leading-relaxed">
      <div><dt className="font-medium text-slate-200">{t('Point de départ', 'Starting point')}</dt><dd className="mt-1 text-slate-400">{activity.setup[locale]}</dd></div>
      <div><dt className="font-medium text-slate-200">{t('Manipulation', 'Procedure')}</dt><dd className="mt-1 text-slate-400">{activity.action[locale]}</dd></div>
    </dl>
  </section>
}

export function ExperimentReadout({ chapterId, locale }: { chapterId: string; locale: Locale }) {
  const activity = chapterActivity(chapterId)
  if (!activity) return null
  return <p className="mb-3 border-l-2 border-amber-700 pl-3 text-sm leading-relaxed text-slate-300"><strong className="font-medium text-amber-100">{locale === 'fr' ? 'Observation de l’expérience : ' : 'Experiment observation: '}</strong>{activity.readout[locale]}</p>
}

export function ChapterExplorations({ chapterId, locale }: { chapterId: string; locale: Locale }) {
  const activity = chapterActivity(chapterId)
  if (!activity?.explorations.length) return null
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  return <section id="chapter-exploration" aria-labelledby="chapter-exploration-title" className="mt-5 scroll-mt-4 border-t border-slate-800 pt-4">
    <h2 id="chapter-exploration-title" className="text-base font-semibold text-cyan-100">{t('Exploration — facultatif', 'Exploration — optional')}</h2>
    <p className="mt-1 text-xs text-slate-400">{t('Pour chaque variante, repartir des réglages de l’expérience guidée et modifier seulement le facteur indiqué.', 'For each variation, start from the guided experiment settings and change only the specified factor.')}</p>
    <div className={`mt-3 grid gap-4 ${activity.explorations.length===3?'grid-cols-3':'grid-cols-2'}`}>{activity.explorations.map((exploration, index) => <article key={index} className="min-w-0 text-xs leading-relaxed">
      <h3 className="font-medium text-slate-200">{exploration.title[locale]}</h3>
      <p className="mt-1 text-slate-400">{exploration.change[locale]}</p>
      <p className="mt-2 text-cyan-100">{exploration.observe[locale]}</p>
    </article>)}</div>
  </section>
}
