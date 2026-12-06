import type { ReactNode } from 'react'
import { CHAPTERS, type Chapter, type Locale } from '../content/curriculum'
import { CHAPTER_ONE_CONCLUSION } from '../content/numeric-tutorial'
import { CHAPTER_CONCLUSIONS } from '../content/chapter-conclusions'

export interface JourneyStep {
  id: string
  title: string
  shortTitle: string
}

export function chapterJourneySteps(chapter: Chapter, locale: Locale): JourneyStep[] {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const model = t('Préparation du modèle', 'Model preparation')
  const data = t('Préparation des données d’entraînement', 'Training data preparation')
  const training = t('Entraînement', 'Training')
  const tests = t('Tests', 'Tests')
  const labels = chapter.id === '43'
    ? [
        [t('Choisir le modèle à livrer', 'Choose the model to deliver'), t('Modèle', 'Model')],
        [t('Examiner le modèle', 'Inspect the model'), t('Architecture', 'Architecture')],
        [t('Historique et vérifications', 'History and verification'), t('Vérifications', 'Verification')],
        [t('Tester le modèle', 'Test the model'), tests],
      ]
    : chapter.id === '02'
      ? [
          [t('Configuration', 'Configuration'), t('Configuration', 'Configuration')],
          [training, training],
          [t('Lire les courbes', 'Read the curves'), t('Courbes', 'Curves')],
          [t('Analyser les mises à jour', 'Inspect weight updates'), t('Mises à jour', 'Updates')],
        ]
    : chapter.number < 5
      ? [[model, t('Modèle', 'Model')], [data, t('Données', 'Data')], [training, training], [tests, tests]]
      : [
          [t('Préparation des données et du tokenizer', 'Data and tokenizer preparation'), t('Données', 'Data')],
          [model, t('Modèle', 'Model')], [training, training], [tests, tests],
        ]
  return labels.map(([label, shortTitle], index) => ({
    id: `chapter-step-${index + 1}`,
    title: `${t('Étape', 'Step')} ${index + 1} — ${label}`,
    shortTitle: `${index + 1}. ${shortTitle}`,
  }))
}

export function ChapterStep({ number, title, children }: { number: number; title: string; children: ReactNode }) {
  return <section id={`chapter-step-${number}`} aria-labelledby={`chapter-step-${number}-title`} className="mt-6 scroll-mt-4">
    <h2 id={`chapter-step-${number}-title`} className="mb-3 text-lg font-semibold text-slate-100">{title}</h2>
    {children}
  </section>
}

export function ChapterJourneyNav({ locale, steps }: { locale: Locale; steps: JourneyStep[] }) {
  const links = [{ id: 'chapter-introduction', shortTitle: 'Introduction' }, ...steps, { id: 'chapter-conclusion', shortTitle: 'Conclusion' }]
  return <nav aria-label={locale === 'fr' ? 'Parcours du chapitre' : 'Chapter journey'} className="mb-5 flex flex-wrap gap-x-4 gap-y-2 text-xs text-cyan-200">
    {links.map(({ id, shortTitle }) => <a key={id} href={`#${id}`} onClick={event => {
      event.preventDefault()
      document.getElementById(id)?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
    }} className="rounded hover:text-cyan-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300">{shortTitle}</a>)}
  </nav>
}

export function ChapterConclusion({ chapter, locale, onNext }: { chapter: Chapter; locale: Locale; onNext?: (id: string) => void }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const conclusion = chapter.id === '01' ? CHAPTER_ONE_CONCLUSION : CHAPTER_CONCLUSIONS[chapter.id]
  const next = CHAPTERS.find(item => item.number === chapter.number + 1 && item.availability === 'available')
  return <section id="chapter-conclusion" aria-labelledby="chapter-conclusion-title" className="mt-6 min-w-0 scroll-mt-4 rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
    <h2 id="chapter-conclusion-title" className="text-lg font-semibold">Conclusion</h2>
    <div className="mt-3 space-y-2 text-sm leading-relaxed text-slate-300">{(conclusion?.paragraphs || []).map((paragraph, index) => <p key={index}>{paragraph[locale]}</p>)}</div>
    {chapter.id === '01' && <details className="mt-4 rounded-lg border border-slate-700 p-3">
      <summary className="cursor-pointer text-sm text-cyan-200">{CHAPTER_ONE_CONCLUSION.extension.title[locale]}</summary>
      <p className="mt-2 text-sm leading-relaxed text-slate-400">{CHAPTER_ONE_CONCLUSION.extension.body[locale]}</p>
    </details>}
    {chapter.usage[locale].length > 0 && <details className="mt-4 rounded-lg border border-slate-700 p-3">
      <summary className="cursor-pointer text-sm text-cyan-200">{chapter.id==='02'?t('Relire et comparer les entraînements','Review and compare training runs'):t('Utiliser le modèle', 'Use the model')}</summary>
      <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-400">{chapter.usage[locale].map((line, index) => <li key={index}>{line}</li>)}</ul>
    </details>}
    {chapter.experiments[locale].length > 0 && <details className="mt-4 rounded-lg border border-slate-700 p-3">
      <summary className="cursor-pointer text-sm text-cyan-200">{t('Pistes à essayer', 'Things to try')}</summary>
      <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-400">{chapter.experiments[locale].map((line, index) => <li key={index}>{line}</li>)}</ul>
    </details>}
    {next && onNext && <button className="mt-4 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400" onClick={() => onNext(next.id)}>{t('Chapitre', 'Chapter')} {next.number} — {next.title[locale]} →</button>}
  </section>
}
