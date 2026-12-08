import type { ReactNode } from 'react'
import { CHAPTERS, type Chapter, type Locale } from '../content/curriculum'
import { CHAPTER_ONE_CONCLUSION } from '../content/numeric-tutorial'
import { CHAPTER_CONCLUSIONS } from '../content/chapter-conclusions'
import { ChapterExplorations } from './ChapterActivityGuide'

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
  const special: Record<string, [string,string][]> = {
    '03': [[t('Reprendre le réseau','Reuse the network'),t('Réseau','Network')],[t('Constituer les données','Build the dataset'),t('Données','Data')],[training,training],[t('Examiner les résultats','Inspect results'),t('Résultats','Results')]],
    '04': [[t('Reprendre le réseau','Reuse the network'),t('Réseau','Network')],[t('Préparer les trois versions','Prepare the three versions'),t('Versions','Versions')],[t('Entraîner et comparer','Train and compare'),t('Comparaison','Comparison')],[t('Comparer les mêmes dessins','Compare the same drawings'),t('Dessins','Drawings')]],
    '07': [[t('Choisir un texte','Choose a text'),t('Texte','Text')],[t('Choisir le tokenizer','Choose the tokenizer'),t('Tokenizer','Tokenizer')],[t('Observer le découpage','Observe tokenization'),t('Tokens','Tokens')],[t('Reconstruire le texte','Reconstruct the text'),t('Reconstruction','Reconstruction')]],
    '19': [[t('Choisir un modèle entraîné','Choose a trained model'),t('Modèle','Model')],[t('Préparer le texte et le cache','Prepare text and cache'),t('Expérience','Experiment')],[t('Exécuter la génération','Run generation'),t('Exécution','Execution')],[t('Observer les calculs réutilisés','Observe reused computation'),t('Calculs','Computation')]],
    '20': [[t('Choisir un modèle entraîné','Choose a trained model'),t('Modèle','Model')],[t('Choisir les conditions de mesure','Choose measurement conditions'),t('Conditions','Conditions')],[t('Mesurer l’exécution','Measure execution'),t('Mesures','Measurements')],[t('Comparer coût et résultats','Compare cost and outputs'),t('Comparaison','Comparison')]],
    '33': [[t('Choisir les deux modèles','Choose both models'),t('Modèles','Models')],[t('Préparer une génération','Prepare generation'),t('Texte','Text')],[t('Proposer et vérifier','Propose and verify'),t('Génération','Generation')],[t('Suivre les tokens acceptés','Follow accepted tokens'),t('Tokens','Tokens')]],
    '43': [[t('Choisir le modèle à livrer','Choose the model to deliver'),t('Modèle','Model')],[t('Préparer la livraison','Prepare delivery'),t('Livraison','Delivery')],[t('Exporter le modèle','Export the model'),t('Export','Export')],[t('Recharger et vérifier','Reload and verify'),t('Vérification','Verification')]],
    '44': [[t('Définir le projet','Define the project'),t('Objectif','Objective')],[t('Choisir le modèle','Choose the model'),t('Modèle','Model')],[t('Construire le démonstrateur','Build the demonstrator'),t('Démonstrateur','Demonstrator')],[t('Évaluer le résultat','Evaluate the result'),t('Évaluation','Evaluation')]],
  }
  const labels: [string,string][] = special[chapter.id] || (chapter.id === '02'
    ? [
        [t('Reprendre le réseau', 'Reuse the network'), t('Réseau', 'Network')],
        [training, training],
        [t('Lire les courbes', 'Read the curves'), t('Courbes', 'Curves')],
        [t('Analyser les mises à jour', 'Inspect weight updates'), t('Mises à jour', 'Updates')],
      ]
    : chapter.number < 5
      ? [[model, t('Modèle', 'Model')], [data, t('Données', 'Data')], [training, training], [tests, tests]]
      : [
          [t('Préparer les données', 'Prepare data'), t('Données', 'Data')],
          [t('Construire le mécanisme', 'Build the mechanism'), t('Mécanisme', 'Mechanism')],
          [training, training],
          [t('Observer le résultat', 'Observe the result'), t('Observation', 'Observation')],
        ])
  return labels.map(([label, shortTitle], index) => ({
    id: `chapter-step-${index + 1}`,
    title: `${t('Étape', 'Step')} ${index + 1} — ${label}`,
    shortTitle: `${index + 1}. ${shortTitle}`,
  }))
}

export function ChapterStep({ number, title, children }: { number: number; title: string; children: ReactNode }) {
  return <section id={`chapter-step-${number}`} aria-labelledby={`chapter-step-${number}-title`} className="mt-4 scroll-mt-4">
    <h2 id={`chapter-step-${number}-title`} className="mb-3 text-lg font-semibold text-slate-100">{title}</h2>
    {children}
  </section>
}

export function ChapterJourneyNav({ locale, steps }: { locale: Locale; steps: JourneyStep[] }) {
  const links = [{ id: 'chapter-introduction', shortTitle: 'Introduction' }, { id: 'chapter-experiment', shortTitle: locale === 'fr' ? 'Expérience guidée' : 'Guided experiment' }, ...steps, { id: 'chapter-conclusion', shortTitle: 'Conclusion' }, { id: 'chapter-exploration', shortTitle: locale === 'fr' ? 'Exploration facultative' : 'Optional exploration' }]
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
    {next && onNext && <button className="mt-4 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400" onClick={() => onNext(next.id)}>{t('Chapitre', 'Chapter')} {next.number} — {next.title[locale]} →</button>}
    <ChapterExplorations chapterId={chapter.id} locale={locale}/>
  </section>
}
