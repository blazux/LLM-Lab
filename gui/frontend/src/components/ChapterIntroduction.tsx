import { useId, useState } from 'react'
import type { Chapter, Locale } from '../content/curriculum'
import { LEARNING_CONCEPTS } from '../content/learning-concepts'
import ChapterImageExamples from './ChapterImageExamples'

/** An explanatory diagram only: no project state and no model execution. */
function MLPExplanation({ locale }: { locale: Locale }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const [view, setView] = useState<'neuron' | 'network'>('network')
  const unique = useId().replace(/:/g, '')
  const arrow = `mlp-explanation-${unique}`
  const layers = [784, 256, 128, 64, 10]
  const names = [t('Entrées', 'Inputs'), t('Cachée 1', 'Hidden 1'), t('Cachée 2', 'Hidden 2'), t('Cachée 3', 'Hidden 3'), t('Scores', 'Scores')]
  const imageLabel = view === 'network'
    ? t('Exemple de MLP : 784 entrées, couches cachées de 256, 128 et 64 neurones, puis 10 sorties', 'Example MLP: 784 inputs, hidden layers of 256, 128 and 64 neurons, then 10 outputs')
    : t('Trois entrées sont pondérées, additionnées avec un biais puis transformées par ReLU', 'Three inputs are weighted, summed with a bias and transformed by ReLU')
  return <figure className="mt-3 max-w-xl rounded-xl border border-cyan-800/60 bg-slate-950 p-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <figcaption className="text-xs font-medium text-cyan-200">{t('Des pixels aux dix scores', 'From pixels to ten scores')}</figcaption>
      <div className="flex gap-1" role="group" aria-label={t('Explorer le MLP', 'Explore the MLP')}>
        {(['network', 'neuron'] as const).map(mode => <button key={mode} type="button" aria-pressed={view === mode} onClick={() => setView(mode)} className={`rounded-md border px-2 py-1 text-xs ${view === mode ? 'border-cyan-400 bg-cyan-950 text-cyan-100' : 'border-slate-700 text-slate-300'}`}>{mode === 'neuron' ? t('Un neurone', 'One neuron') : t('Un réseau', 'A network')}</button>)}
      </div>
    </div>
    <svg viewBox="0 0 480 160" width="480" height="160" style={{maxWidth:480,maxHeight:160}} className="mx-auto mt-3 block h-auto w-full" role="img" aria-label={imageLabel}>
      <defs><marker id={arrow} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10Z" fill="#22d3ee"/></marker></defs>
      {view === 'network' ? <>
        {[0,1,2,3].flatMap(layer => [65,90,115].flatMap((from,i) => [65,90,115].map((to,j) => <line key={`${layer}-${i}-${j}`} x1={40+layer*100+10} y1={from} x2={40+(layer+1)*100-10} y2={to} stroke={i===1&&j===1?'#22d3ee':'#475569'} strokeWidth={i===1&&j===1?1.5:1} opacity={i===1&&j===1?1:.4}/>)))}
        {layers.map((count,layer) => <g key={layer}>
          <text x={40+layer*100} y="15" textAnchor="middle" fill="#cbd5e1" fontSize="11">{names[layer]}</text>
          <text x={40+layer*100} y="35" textAnchor="middle" fill="#a5f3fc" fontSize="14">{count}</text>
          {[65,90,115].map((y,index) => <g key={y}><circle cx={40+layer*100} cy={y} r="9" fill={layer===4?'#422006':'#0c4a6e'} stroke={layer===4?'#fcd34d':'#67e8f9'}/>{layer===4&&<text x={40+layer*100} y={y+3} textAnchor="middle" fill="#fef3c7" fontSize="9">{[0,1,9][index]}</text>}</g>)}
          {layer>0&&layer<4&&<text x={40+layer*100} y="146" textAnchor="middle" fill="#94a3b8" fontSize="11">ReLU</text>}
        </g>)}
      </> : <>
        {[42,78,114].map((y,index) => <g key={y}>
          <line x1="43" y1={y} x2="151" y2="78" stroke="#22d3ee" markerEnd={`url(#${arrow})`}/>
          <circle cx="29" cy={y} r="13" fill="#172554" stroke="#67e8f9"/>
          <text x="29" y={y+4} textAnchor="middle" fill="#e2e8f0" fontSize="11">x{['₁','₂','₃'][index]}</text>
          <text x="92" y={[42,71,115][index]} textAnchor="middle" fill="#fcd34d" fontSize="11">× w{['₁','₂','₃'][index]}</text>
        </g>)}
        <circle cx="175" cy="78" r="22" fill="#0e7490" stroke="#67e8f9"/>
        <text x="175" y="83" textAnchor="middle" fill="#ecfeff" fontSize="15">Σ + b</text>
        <line x1="198" y1="78" x2="260" y2="78" stroke="#22d3ee" markerEnd={`url(#${arrow})`}/>
        <text x="230" y="66" textAnchor="middle" fill="#cbd5e1" fontSize="12">z</text>
        <rect x="268" y="55" width="68" height="46" rx="10" fill="#164e63" stroke="#67e8f9"/>
        <text x="302" y="75" textAnchor="middle" fill="#ecfeff" fontSize="12">ReLU</text>
        <text x="302" y="91" textAnchor="middle" fill="#a5f3fc" fontSize="10">max(0, z)</text>
        <line x1="337" y1="78" x2="402" y2="78" stroke="#22d3ee" markerEnd={`url(#${arrow})`}/>
        <circle cx="425" cy="78" r="20" fill="#422006" stroke="#fcd34d"/>
        <text x="425" y="83" textAnchor="middle" fill="#fef3c7" fontSize="15">h</text>
        <text x="240" y="146" textAnchor="middle" fill="#cbd5e1" fontSize="12">z = w₁x₁ + w₂x₂ + w₃x₃ + b</text>
      </>}
    </svg>
    <p className="mt-2 text-xs leading-relaxed text-slate-300">{view === 'network'
      ? t('Chaque couche reçoit les valeurs de la précédente. Les trois couches cachées sont suivies d’une ReLU ; la sortie donne un score par chiffre. Trois éléments par couche sont représentés.', 'Each layer receives values from the previous one. ReLU follows the three hidden layers; the output gives one score per digit. Three elements per layer are shown.')
      : t('Chaque entrée x est multipliée par un poids w. Le neurone additionne ces produits et le biais b. ReLU garde les valeurs positives et remplace les négatives par zéro. L’entraînement ajuste les poids et les biais.', 'Each input x is multiplied by a weight w. The neuron adds these products and bias b. ReLU keeps positive values and replaces negative values with zero. Training adjusts weights and biases.')}</p>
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
