import type { Chapter, Locale } from '../content/curriculum'
import { LEARNING_CONCEPTS } from '../content/learning-concepts'
import ChapterImageExamples from './ChapterImageExamples'

/** An explanatory diagram only: no project state and no model execution. */
function MLPExplanation({ locale }: { locale: Locale }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const layers = [784, 256, 128, 64, 10]
  const names = [t('Pixels', 'Pixels'), t('Couche 1', 'Layer 1'), t('Couche 2', 'Layer 2'), t('Couche 3', 'Layer 3'), t('Scores', 'Scores')]
  return <figure className="mt-3 max-w-xl rounded-lg border border-cyan-800/60 bg-slate-950 p-3">
    <figcaption className="text-xs font-medium text-cyan-200">{t('Exemple de MLP : des pixels aux dix scores', 'Example MLP: from pixels to ten scores')}</figcaption>
    <svg viewBox="0 0 480 148" width="480" height="148" className="mx-auto mt-2 block h-auto w-full max-w-[480px]" role="img" aria-label={t('784 entrées, trois couches cachées de 256, 128 et 64 neurones, puis 10 scores', '784 inputs, three hidden layers with 256, 128 and 64 neurons, then 10 scores')}>
      {[0,1,2,3].flatMap(layer => [62,86,110].flatMap((from,i) => [62,86,110].map((to,j) => <line key={`${layer}-${i}-${j}`} x1={50+layer*95} y1={from} x2={125+layer*95} y2={to} stroke={i===1&&j===1?'#22d3ee':'#475569'} strokeWidth={i===1&&j===1?1.5:1} opacity={i===1&&j===1?1:.4}/>)))}
      {layers.map((count,layer) => <g key={layer}>
        <text x={40+layer*95} y="14" textAnchor="middle" fill="#cbd5e1" fontSize="11">{names[layer]}</text>
        <text x={40+layer*95} y="34" textAnchor="middle" fill="#a5f3fc" fontSize="14">{count}</text>
        {[62,86,110].map((y,index) => <g key={y}><circle cx={40+layer*95} cy={y} r="9" fill={layer===4?'#422006':'#0c4a6e'} stroke={layer===4?'#fcd34d':'#67e8f9'}/>{layer===4&&<text x={40+layer*95} y={y+3} textAnchor="middle" fill="#fef3c7" fontSize="9">{[0,1,9][index]}</text>}</g>)}
        {layer>0&&layer<4&&<text x={40+layer*95} y="138" textAnchor="middle" fill="#94a3b8" fontSize="11">ReLU</text>}
      </g>)}
    </svg>
    <p className="mt-2 text-xs leading-relaxed text-slate-400">{t('Chaque couche reçoit les valeurs de la précédente. Trois éléments par couche sont représentés ; les nombres indiquent leurs dimensions complètes.', 'Each layer receives values from the previous one. Three elements per layer are shown; the numbers give their full dimensions.')}</p>
  </figure>
}

export type ChapterIntroductionSection = 'overview' | 'concepts' | 'all'

export default function ChapterIntroduction({ chapter, locale, section = 'all' }: { chapter: Chapter; locale: Locale; section?: ChapterIntroductionSection }) {
  const learning = chapter.learning
  if (!learning) return null
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const concepts = new Map(LEARNING_CONCEPTS.map(concept => [concept.id, concept]))
  const showImageExamples = chapter.number >= 1 && chapter.number <= 4
  const mechanismTitle = chapter.number === 1 ? t('Comprendre le MLP', 'Understand the MLP') : t('Comprendre le mécanisme', 'Understand the mechanism')
  const discovered = learning.discovers.flatMap(id => { const concept = concepts.get(id); return concept ? [concept] : [] })
  const reused = learning.reuses.flatMap(id => { const concept = concepts.get(id); return concept ? [concept] : [] })
  if (chapter.id==='01'||chapter.id==='02') return <section className="mb-4 rounded-xl border border-slate-800 bg-slate-900/50 p-3" aria-label={t('Comprendre le chapitre','Understand this chapter')}>
    <div className={section==='all'?"grid grid-cols-2 items-start gap-5":""}>
      {section!=='concepts'&&<div className="min-w-0">
        <h3 className="text-lg font-semibold text-slate-100">{t('Le problème','The problem')}</h3>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">{learning.problem[locale]}</p>
        <p className="mt-3 border-l-2 border-amber-400 pl-3 text-sm leading-relaxed text-slate-200">{chapter.objective[locale]}</p>
        {chapter.id==='01'&&<ChapterImageExamples locale={locale} compact/>}
      </div>}
      {section!=='overview'&&<div className="min-w-0">
        <h3 className="text-lg font-semibold text-cyan-200">{chapter.id==='01'?t('Comprendre le MLP','Understand the MLP'):t('Comment les poids apprennent','How weights learn')}</h3>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">{chapter.id==='01'
          ? t('Un MLP est un perceptron multicouche : un réseau de neurones organisé en couches successives. Chaque neurone combine les valeurs reçues avec des poids. Une activation transforme le résultat avant la couche suivante. Le réseau produit finalement un score par chiffre.','An MLP is a multilayer perceptron: a neural network organized into successive layers. Each neuron combines its inputs using weights. An activation transforms the result before the next layer. The network ultimately produces one score per digit.')
          : t('La perte mesure l’erreur des réponses du modèle. La rétropropagation calcule les gradients : ils indiquent comment chaque poids influence cette erreur. L’optimiseur utilise ces gradients pour corriger les poids, puis le calcul recommence sur le batch suivant.','Loss measures error in the model’s answers. Backpropagation calculates gradients: they indicate how each weight affects that error. The optimizer uses these gradients to update weights, then the calculation starts again on the next batch.')}</p>
        {chapter.id==='01'?<MLPExplanation locale={locale}/>:<p className="mt-3 rounded-lg border border-cyan-900 bg-slate-950 px-3 py-2 text-sm text-cyan-100">{t('Prédictions → perte → gradients → correction des poids','Predictions → loss → gradients → weight update')}</p>}
      </div>}
    </div>
  </section>
  if (section === 'all') return <section className={chapter.id==='02'?"mb-3 rounded-xl border border-slate-800 bg-slate-900/50 p-3":"mb-5 rounded-2xl border border-slate-800 bg-slate-900/50 p-4 sm:p-5"} aria-label={t('Comprendre le chapitre', 'Understand this chapter')}>
    <div className={`grid items-start gap-5 ${discovered.length ? 'lg:grid-cols-2' : ''}`}>
      <div className="min-w-0">
        <h3 className="text-lg font-semibold text-slate-100">{t('Le problème', 'The problem')}</h3>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">{learning.problem[locale]}</p>
        <div className="mt-3 border-l-2 border-amber-400 pl-3"><h4 className="text-sm font-semibold text-amber-200">{t('Objectif du chapitre', 'Chapter objective')}</h4><p className="mt-1 text-sm leading-relaxed text-slate-200">{chapter.objective[locale]}</p></div>
        {showImageExamples && (chapter.id==='02'?<details className="mt-2"><summary className="cursor-pointer text-xs text-cyan-200">{t('Exemples MNIST','MNIST examples')}</summary><ChapterImageExamples locale={locale} compact/></details>:<ChapterImageExamples locale={locale} compact/>)}
      </div>
      {discovered.length > 0 && <div className="min-w-0">
        <h3 className="text-lg font-semibold text-cyan-200">{mechanismTitle}</h3>
        <div className="mt-2 space-y-3">{discovered.map((concept,index) => <article key={concept.id}>
          {!(chapter.number === 1 && concept.id === 'mlp') && <h4 className="text-sm font-semibold text-slate-100">{concept.title[locale]}</h4>}
          <p className={`${index ? 'mt-1' : ''} text-sm leading-relaxed text-slate-300`}>{concept.summary[locale]}</p>
          {chapter.number === 1 && concept.id === 'mlp' && <MLPExplanation locale={locale}/>}
        </article>)}</div>
      </div>}
    </div>
    <div className={chapter.id==='02'?"mt-3 grid grid-cols-3 items-start gap-2":"mt-4 grid items-start gap-3 md:grid-cols-2"}>
      {discovered.some(concept => concept.details[locale].length > 0) && <details className="min-w-0 rounded-lg border border-slate-800 p-3">
        <summary className="cursor-pointer text-sm text-cyan-200">{chapter.number === 1 ? t('Approfondir : couches, poids et ReLU', 'Explore further: layers, weights and ReLU') : t('Approfondir les calculs', 'Explore the computations')}</summary>
        <div className="mt-3 space-y-4">{discovered.map(concept => <article key={concept.id}><h4 className="text-sm font-semibold text-slate-100">{concept.title[locale]}</h4>{concept.details[locale].map((paragraph,index) => <p key={index} className="mt-2 text-sm leading-relaxed text-slate-300">{paragraph}</p>)}</article>)}</div>
      </details>}
      {reused.length > 0 && <details className="min-w-0 rounded-lg border border-slate-800 p-3">
        <summary className="cursor-pointer text-sm text-cyan-200">{t('Rappels : mécanismes déjà rencontrés', 'Review: previously explored mechanisms')}</summary>
        <div className="mt-3 space-y-2">{reused.map(concept => <details key={concept.id} className="rounded-lg border border-slate-800 p-3">
          <summary className="cursor-pointer text-sm text-slate-200">{concept.title[locale]}</summary>
          <p className="mt-2 text-sm text-slate-300">{concept.summary[locale]}</p>
          {concept.details[locale].map((paragraph,index) => <p key={index} className="mt-2 text-sm text-slate-400">{paragraph}</p>)}
          <a className="mt-3 inline-block text-xs text-cyan-200 underline underline-offset-2" href={`#view=curriculum&chapter=${String(concept.firstChapter).padStart(2,'0')}`}>{t('Revoir au chapitre', 'Review in chapter')} {concept.firstChapter}</a>
        </details>)}</div>
      </details>}
      {!!chapter.formula?.length && <details className="min-w-0 rounded-lg border border-slate-800 p-3">
        <summary className="cursor-pointer text-sm text-cyan-200">{t('Formules et code du chapitre', 'Chapter formulas and code')}</summary>
        <div className="mt-3 space-y-4">{chapter.formula.map((formula,index) => <article key={index}>
          <h4 className="text-sm font-semibold text-slate-100">{formula.title[locale]}</h4>
          <p className="mt-2 overflow-auto font-mono text-xs text-cyan-100">{formula.expression}</p>
          <p className="mt-2 text-sm text-slate-300">{formula.explanation[locale]}</p>
          <pre className="mt-2 overflow-auto rounded bg-slate-950 p-2 text-xs text-slate-400">{formula.code}</pre>
        </article>)}</div>
      </details>}
    </div>
  </section>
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
      {showImageExamples && <ChapterImageExamples locale={locale} compact={chapter.number !== 1}/>}
    </>}
    {section === 'concepts' && <details open={learning.discovers.length > 0}>
      <summary className="cursor-pointer font-semibold text-cyan-200">{mechanismTitle}</summary>
      {mechanisms}
    </details>}
  </section>
}
