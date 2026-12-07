import ChapterConceptVisual from './ChapterConceptVisual'
import type { Chapter, Locale } from '../content/curriculum'
import { chapterTeaching } from '../content/chapter-teaching'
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
  const teaching = chapterTeaching(chapter.id)
  if (!learning) return null
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const concepts = new Map(LEARNING_CONCEPTS.map(concept => [concept.id, concept]))
  const mechanismTitle = chapter.number === 1 ? t('Comprendre le MLP', 'Understand the MLP') : t('Comprendre le mécanisme', 'Understand the mechanism')
  const discovered = learning.discovers.flatMap(id => { const concept = concepts.get(id); return concept ? [concept] : [] })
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
  const notes: Record<string, {fr:string;en:string}> = {
    '07': {fr:'Le vocabulaire BPE est appris sur les documents d’entraînement. Les documents réservés ne participent pas à cet apprentissage.',en:'BPE vocabulary is learned from training documents. Held-out documents do not participate in this fitting.'},
    '08': {fr:'La carte montre les coefficients utilisés par le calcul d’attention. Elle ne suffit pas à expliquer la cause d’une réponse.',en:'The map shows coefficients used by the attention computation. It is not sufficient to explain the cause of an answer.'},
    '14': {fr:'Une comparaison de pertes ou de perplexités demande les mêmes données, le même tokenizer et les mêmes cibles.',en:'Comparing losses or perplexities requires the same data, tokenizer and targets.'},
    '19': {fr:'Comparer les résultats avec le même modèle, le même texte et les mêmes positions. Le cache conserve des calculs déjà réalisés.',en:'Compare outputs using the same model, text and positions. The cache retains computations already performed.'},
    '20': {fr:'Les mesures dépendent du matériel et du protocole. Temps, mémoire et écart de prédiction décrivent des effets différents.',en:'Measurements depend on hardware and protocol. Time, memory and prediction differences describe different effects.'},
    '23': {fr:'L’état mémoire commence à zéro pour chaque exemple. Il ne passe pas d’un document à un autre.',en:'Memory state starts at zero for each example. It does not carry over between documents.'},
    '25': {fr:'Le stockage partagé et les calculs d’expansion se mesurent séparément. Réduire les octets du cache ne garantit pas une génération plus rapide.',en:'Shared storage and expansion computation are measured separately. Reducing cache bytes does not guarantee faster generation.'},
    '30': {fr:'La cible dense utilisée pour entraîner l’indexeur participe elle aussi au coût de l’apprentissage.',en:'The dense target used to train the indexer also contributes to training cost.'},
    '33': {fr:'Les tokens proposés sont vérifiés par le modèle cible. Un gain de vitesse se mesure sur l’exécution réelle.',en:'Proposed tokens are verified by the target model. Speed gains are measured on actual execution.'},
    '41': {fr:'Si toutes les réponses du groupe obtiennent la même récompense, leurs avantages sont nuls.',en:'If every response in a group receives the same reward, their advantages are zero.'},
  }
  const note = notes[chapter.id] || (chapter.number>=34&&chapter.number<=37 ? {fr:'Cette reconstruction utilise des dimensions réduites pour étudier les mécanismes de cette famille de modèles.',en:'This reconstruction uses reduced dimensions to study the mechanisms of this model family.'} : undefined)
  return <section className="mb-4 rounded-xl border border-slate-800 bg-slate-900/50 p-3" aria-label={section==='concepts'?mechanismTitle:t('Comprendre le chapitre','Understand this chapter')}>
    <div className={section==='all'&&discovered.length?"grid grid-cols-2 items-start gap-5":""}>
      {section!=='concepts'&&<div className="min-w-0">
        <h3 className="text-lg font-semibold text-slate-100">{t('Le problème','The problem')}</h3>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">{learning.problem[locale]}</p>
        <p className="mt-3 border-l-2 border-amber-400 pl-3 text-sm leading-relaxed text-slate-200">{chapter.objective[locale]}</p>
      </div>}
      {section!=='overview'&&(teaching||discovered.length>0)&&<div className="min-w-0 space-y-3">
        {teaching?<article>
          <h3 className="text-base font-semibold text-cyan-200">{teaching.concept.title[locale]}</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-300">{teaching.concept.body[locale]}</p>
          <p className="mt-2 text-sm leading-relaxed text-slate-400"><span className="font-medium text-slate-200">{t('Technique étudiée : ','Technique being studied: ')}</span>{teaching.technique[locale]}</p><ChapterConceptVisual chapterId={chapter.id} locale={locale}/>
        </article>:discovered.map(concept=><article key={concept.id}>
          <h3 className="text-base font-semibold text-cyan-200">{concept.title[locale]}</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-300">{concept.summary[locale]}</p>
        </article>)}
      </div>}
    </div>
    {note&&<p className="mt-3 text-xs leading-relaxed text-slate-400">{note[locale]}</p>}
  </section>
}
