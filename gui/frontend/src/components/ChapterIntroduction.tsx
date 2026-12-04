import { useId, useState } from 'react'
import type { Chapter, Locale } from '../content/curriculum'
import { LEARNING_CONCEPTS } from '../content/learning-concepts'
import ChapterImageExamples from './ChapterImageExamples'

/** An explanatory diagram only: no project state and no model execution. */
function MLPExplanation({ locale }: { locale: Locale }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const [view, setView] = useState<'neuron' | 'network'>('neuron')
  const unique = useId().replace(/:/g, '')
  const arrow = `mlp-explanation-${unique}`
  const layers = [784, 256, 128, 64, 10]
  const names = [t('Entrées', 'Inputs'), t('Cachée 1', 'Hidden 1'), t('Cachée 2', 'Hidden 2'), t('Cachée 3', 'Hidden 3'), t('Sorties', 'Outputs')]
  return <figure className="mt-4 rounded-xl border border-cyan-800/60 bg-slate-950 p-3 sm:p-4">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <figcaption className="text-xs font-medium text-cyan-200">{t('Schéma explicatif', 'Explanatory diagram')}</figcaption>
      <div className="flex gap-2" role="group" aria-label={t('Explorer le MLP', 'Explore the MLP')}>
        {(['neuron', 'network'] as const).map(mode => <button key={mode} type="button" aria-pressed={view === mode} onClick={() => setView(mode)} className={`rounded-lg border px-3 py-1.5 text-xs ${view === mode ? 'border-cyan-400 bg-cyan-950 text-cyan-100' : 'border-slate-700 text-slate-300'}`}>{mode === 'neuron' ? t('Un neurone', 'One neuron') : t('Un réseau', 'A network')}</button>)}
      </div>
    </div>
    <div className="mt-3 overflow-x-auto">
      {view === 'neuron' ? <svg viewBox="0 0 640 215" className="min-w-[530px] w-full" role="img" aria-label={t('Trois entrées sont pondérées, additionnées avec un biais puis transformées par ReLU', 'Three inputs are weighted, summed with a bias and transformed by ReLU')}>
        <defs><marker id={arrow} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10Z" fill="#22d3ee"/></marker></defs>
        <g fill="#94a3b8" fontSize="12" textAnchor="middle"><text x="60" y="18">{t('Entrées', 'Inputs')}</text><text x="250" y="18">{t('Somme + biais', 'Sum + bias')}</text><text x="390" y="18">{t('Activation', 'Activation')}</text><text x="560" y="18">{t('Sortie', 'Output')}</text></g>
        {[50, 105, 160].map((y, index) => <g key={y}>
          <line x1="82" y1={y} x2="218" y2="105" stroke="#22d3ee" strokeWidth="1.7" markerEnd={`url(#${arrow})`}/>
          <circle cx="60" cy={y} r="22" fill="#172554" stroke="#67e8f9" strokeWidth="1.5"/>
          <text x="60" y={y + 4} textAnchor="middle" fill="#e2e8f0" fontSize="13">x{['₁', '₂', '₃'][index]}</text>
          <text x="140" y={[65, 98, 148][index]} textAnchor="middle" fill="#fcd34d" fontSize="13">× w{['₁', '₂', '₃'][index]}</text>
        </g>)}
        <circle cx="250" cy="105" r="29" fill="#0e7490" stroke="#67e8f9" strokeWidth="1.5"/>
        <text x="250" y="110" fill="#ecfeff" textAnchor="middle" fontSize="17">Σ + b</text>
        <line x1="280" y1="105" x2="342" y2="105" stroke="#22d3ee" strokeWidth="1.7" markerEnd={`url(#${arrow})`}/>
        <text x="310" y="92" fill="#cbd5e1" fontSize="13" textAnchor="middle">z</text>
        <rect x="350" y="75" width="80" height="60" rx="13" fill="#164e63" stroke="#67e8f9" strokeWidth="1.5"/>
        <text x="390" y="100" fill="#ecfeff" fontSize="14" textAnchor="middle">ReLU</text><text x="390" y="120" fill="#a5f3fc" fontSize="11" textAnchor="middle">max(0, z)</text>
        <line x1="431" y1="105" x2="531" y2="105" stroke="#22d3ee" strokeWidth="1.7" markerEnd={`url(#${arrow})`}/>
        <circle cx="560" cy="105" r="25" fill="#422006" stroke="#fcd34d" strokeWidth="1.5"/>
        <text x="560" y="110" fill="#fef3c7" fontSize="17" textAnchor="middle">h</text>
        <text x="320" y="202" fill="#cbd5e1" fontSize="13" textAnchor="middle">z = w₁x₁ + w₂x₂ + w₃x₃ + b</text>
      </svg> : <svg viewBox="0 0 720 245" className="min-w-[590px] w-full" role="img" aria-label={t('Exemple de MLP : 784 entrées, couches cachées de 256, 128 et 64 neurones, puis 10 sorties', 'Example MLP: 784 inputs, hidden layers of 256, 128 and 64 neurons, then 10 outputs')}>
        {[0, 1, 2, 3].flatMap(layer => [75, 120, 165].flatMap((from, i) => [75, 120, 165].map((to, j) => <line key={`${layer}-${i}-${j}`} x1={80 + layer * 140 + 15} y1={from} x2={80 + (layer + 1) * 140 - 15} y2={to} stroke={i === 1 && j === 1 ? '#22d3ee' : '#475569'} strokeWidth={i === 1 && j === 1 ? '2' : '1'} opacity={i === 1 && j === 1 ? '1' : '.55'}/>)))}
        {layers.map((count, layer) => <g key={layer}>
          <text x={80 + layer * 140} y="20" textAnchor="middle" fill="#cbd5e1" fontSize="12">{names[layer]}</text>
          <text x={80 + layer * 140} y="40" textAnchor="middle" fill="#a5f3fc" fontSize="14">{count}</text>
          {[75, 120, 165].map((y, index) => <g key={y}><circle cx={80 + layer * 140} cy={y} r="15" fill={layer === 4 ? '#422006' : '#0c4a6e'} stroke={layer === 4 ? '#fcd34d' : '#67e8f9'} strokeWidth="1.5"/>{layer === 4 && <text x={80 + layer * 140} y={y + 4} textAnchor="middle" fill="#fef3c7" fontSize="11">{[0, 1, 9][index]}</text>}</g>)}
          <text x={80 + layer * 140} y="197" textAnchor="middle" fill="#94a3b8" fontSize="11">{t('3 représentés', '3 shown')} / {count}</text>
        </g>)}
        <text x="360" y="232" textAnchor="middle" fill="#cbd5e1" fontSize="12">{t('Les valeurs avancent de couche en couche, de gauche à droite.', 'Values move from layer to layer, from left to right.')}</text>
      </svg>}
    </div>
    <p className="mt-2 text-sm leading-relaxed text-slate-300">{view === 'neuron'
      ? t('Les x sont les valeurs reçues. Les w et le biais b sont appris. La somme z passe ici par ReLU pour donner h. Trois entrées sont représentées pour suivre le calcul ; un neurone peut en recevoir davantage.', 'The x values are received inputs. The w weights and bias b are learned. Here sum z passes through ReLU to produce h. Three inputs are shown to trace the calculation; a neuron can receive more.')
      : t('Dans cet exemple, chaque neurone d’une couche linéaire reçoit toutes les valeurs de la couche précédente. Les activations ReLU s’appliquent après les couches cachées. Les dix sorties correspondent aux chiffres 0 à 9.', 'In this example, each neuron of a linear layer receives every value from the preceding layer. ReLU activations follow hidden layers. The ten outputs correspond to digits 0 through 9.')}</p>
    <p className="mt-2 text-xs text-slate-500">{t('Illustration du mécanisme, sans poids ni prédictions calculés. Le modèle et ses valeurs se construisent dans l’atelier.', 'Mechanism illustration without computed weights or predictions. The model and its values are built in the workshop.')}</p>
  </figure>
}

export type ChapterIntroductionSection = 'overview' | 'concepts' | 'all'

export default function ChapterIntroduction({ chapter, locale, section = 'all' }: { chapter: Chapter; locale: Locale; section?: ChapterIntroductionSection }) {
  const learning = chapter.learning
  if (!learning) return null
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const concepts = new Map(LEARNING_CONCEPTS.map(concept => [concept.id, concept]))
  const mechanismTitle = chapter.number === 1 ? t('Comprendre le MLP', 'Understand the MLP') : t('Comprendre le mécanisme', 'Understand the mechanism')
  const mechanisms = <>
    <div className="mt-3 space-y-3">{learning.discovers.map((id, index) => {
      const concept = concepts.get(id)
      return concept && <details key={id} open={index === 0} className="rounded-xl border border-slate-700 bg-slate-950/60 p-3">
        <summary className="cursor-pointer text-sm font-semibold text-slate-100">{concept.title[locale]}</summary>
        <p className="mt-3 text-sm text-cyan-100">{concept.summary[locale]}</p>
        {concept.details[locale].map((paragraph, index) => <p key={index} className="mt-2 text-sm leading-relaxed text-slate-300">{paragraph}</p>)}
      </details>
    })}</div>
    {chapter.number === 1 && <MLPExplanation locale={locale}/>}
    {learning.reuses.length > 0 && <div className="mt-5"><h3 className="text-sm font-semibold text-slate-300">{t('Mécanismes déjà rencontrés', 'Previously explored mechanisms')}</h3><div className="mt-2 grid gap-2 sm:grid-cols-2">{learning.reuses.map(id => {
      const concept = concepts.get(id)
      return concept && <details key={id} className="rounded-xl border border-slate-800 p-3"><summary className="cursor-pointer text-sm text-slate-200">{concept.title[locale]}</summary><p className="mt-2 text-sm text-slate-300">{concept.summary[locale]}</p>{concept.details[locale].map((paragraph,index) => <p key={index} className="mt-2 text-sm text-slate-400">{paragraph}</p>)}<a className="mt-3 inline-block text-xs text-cyan-200 underline underline-offset-2" href={`#view=curriculum&chapter=${String(concept.firstChapter).padStart(2, '0')}`}>{t('Revoir au chapitre', 'Review in chapter')} {concept.firstChapter}</a></details>
    })}</div></div>}
  </>
  return <section className="mb-5 rounded-2xl border border-slate-800 bg-slate-900/50 p-4 sm:p-5" aria-label={section === 'concepts' ? mechanismTitle : t('Comprendre le chapitre', 'Understand this chapter')}>
    {section !== 'concepts' && <>
      <h2 className={`${section === 'overview' ? 'text-lg' : 'text-xl'} font-semibold text-slate-100`}>{t('Le problème', 'The problem')}</h2>
      <p className={`${section === 'overview' ? 'mt-2 text-sm' : 'mt-3 text-base'} max-w-4xl leading-relaxed text-slate-300`}>{learning.problem[locale]}</p>
      <div className={`${section === 'overview' ? 'mt-3' : 'mt-4'} border-l-2 border-amber-400 pl-4`}><h3 className="text-sm font-semibold text-amber-200">{t('Objectif du chapitre', 'Chapter objective')}</h3><p className="mt-1 text-sm leading-relaxed text-slate-200">{chapter.objective[locale]}</p></div>
      {chapter.number === 1 && <ChapterImageExamples locale={locale}/>}
    </>}
    {section === 'concepts' && <details open={learning.discovers.length > 0}>
      <summary className="cursor-pointer font-semibold text-cyan-200">{mechanismTitle}</summary>
      {mechanisms}
    </details>}
    {section === 'all' && <>
      <h3 className="mt-6 font-semibold text-cyan-200">{t('Comprendre le mécanisme', 'Understand the mechanism')}</h3>
      {mechanisms}
    </>}
  </section>
}
