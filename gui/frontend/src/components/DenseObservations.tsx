import { useEffect, useId, useState } from 'react'
import * as api from '../services/education'
import type { LanguageGraph, LanguageRun, LanguageRuntimeOptions } from '../services/education'
import type { Translate } from './LanguageObservations'

const field = 'mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400 disabled:opacity-40'
const valueText = (value: any): string => value === undefined || value === null ? '—' : typeof value === 'number' ? (Number.isInteger(value) ? value.toLocaleString() : value.toPrecision(5)) : typeof value === 'object' ? JSON.stringify(value) : String(value)
const entries = (value: any): [string, any][] => value && typeof value === 'object' ? Object.entries(value) : []

const RUNTIME_TEXT: Record<string,[string,string]> = {
  "Logical parameter tensor storage, including int8 weights and float biases; excludes allocator and packed-kernel metadata.": [
    "Mémoire des valeurs des poids et des biais, y compris les poids int8. La mémoire réservée par le système et les informations internes des calculs optimisés ne sont pas incluses.",
    "Memory used by weight and bias values, including int8 weights. System-reserved memory and internal optimized-computation information are excluded."
  ],
  "Actual checkpoint loading, CPU model construction, dtype/device conversion and quantization; excluded from generation timing. Device conversion combines casting and any transfer.": [
    "Chargement de la sauvegarde, construction du modèle sur le processeur, changement de précision ou de périphérique et quantification. Ces opérations sont exclues du temps de génération ; les éventuels transferts de données sont inclus dans le changement de périphérique.",
    "Loading the saved model, constructing it on the processor, changing precision or device, and quantizing it. These operations are excluded from generation timing; device changes include any data transfers."
  ],
  "CUDA tensor allocator since this inference-loop reset, including process tensors already alive at reset": [
    "Mémoire gérée par PyTorch sur la carte graphique depuis la remise à zéro des mesures pour cette génération, y compris les valeurs déjà présentes à cet instant.",
    "Memory managed by PyTorch on the graphics card since measurement reset for this generation, including values already present at that point."
  ],
  "CUDA tensor allocator since scenario reset": [
    "Mémoire gérée par PyTorch sur la carte graphique depuis la remise à zéro des mesures pour cette configuration.",
    "Memory managed by PyTorch on the graphics card since measurement reset for this configuration."
  ],
  "Worker process lifetime peak RSS; includes model loading and all preceding scenarios": [
    "Mémoire vive maximale utilisée par le processus de calcul depuis son lancement. Le chargement du modèle et les configurations précédentes sont inclus.",
    "Maximum RAM used by the computation process since startup, including model loading and earlier configurations."
  ],
  "Inference loop including token sampling, result construction and optional capture; excludes loading and observation formatting.": [
    "Production de la suite, avec choix des tokens, création du résultat et captures éventuelles. Le chargement du modèle et la présentation des observations sont exclus.",
    "Producing the continuation, including token selection, result construction and any captures. Model loading and observation presentation are excluded."
  ],
  "Construct token tensor from Python IDs on the selected device, including allocation and any host-to-device copy; no standalone transfer estimate.": [
    "Création des tableaux de numéros de tokens sur le processeur ou la carte graphique choisis. La réservation de mémoire et le transfert éventuel sont inclus ; le transfert seul n’est pas mesuré.",
    "Creating token-ID arrays on the selected processor or graphics card. Memory reservation and any transfer are included; transfer alone is not measured."
  ],
  "Unreplicated K/V projection tensors; rotary transforms and repeat_kv are applied when reading.": [
    "Les valeurs K/V sont conservées avant copie des têtes. Les rotations et la copie des têtes sont effectuées au moment de la lecture.",
    "K/V values are stored before head copying. Rotations and head copying happen when reading them."
  ],
  "Rebuild on the last context_length tokens, with positions reset to zero.": [
    "Reconstruction sur les derniers tokens du contexte, avec des positions numérotées à nouveau à partir de zéro.",
    "Rebuilding from the last context tokens, with positions numbered again from zero."
  ],
  "Separate instrumented pass; node timings are excluded from timed repetitions.": [
    "Calcul distinct pour mesurer chaque opération du réseau. Ces durées sont exclues des répétitions chronométrées.",
    "Separate computation to measure each network operation. These durations are excluded from timed repetitions."
  ],
  "Separate untimed generation pass. Operator memory is net attributed allocation, not peak resident memory; nested operator times overlap and must not be summed.": [
    "Génération distincte pour les mesures détaillées. La mémoire indiquée est la variation attribuée à chaque opération. Les durées des opérations imbriquées se chevauchent et ne doivent pas être additionnées.",
    "Separate generation for detailed measurements. Reported memory is the change attributed to each operation. Nested-operation durations overlap and must not be added together."
  ],
  "Timed repetitions exclude node instrumentation, operator profiling and model loading; separate passes provide those measurements.": [
    "Les chronométrages excluent le chargement du modèle et les mesures détaillées des opérations. Ces mesures sont réalisées lors de calculs distincts.",
    "Timings exclude model loading and detailed operation measurements. These measurements are collected in separate computations."
  ],
  "CPU peak RSS is a process lifetime measurement and cannot be isolated per scenario.": [
    "La mémoire vive maximale sur CPU couvre toute la vie du processus ; elle ne permet pas de mesurer isolément une configuration.",
    "Maximum RAM on CPU covers the process lifetime; it cannot measure one configuration in isolation."
  ],
  "Float16 and bfloat16 are floating-point precision choices. Dynamic int8 quantizes Linear weights and uses float32 activations.": [
    "Float16 et bfloat16 utilisent des nombres sur 16 bits. La quantification int8 réduit la précision des poids des couches linéaires sur CPU. Comparer les scores produits au calcul de référence.",
    "Float16 and bfloat16 use 16-bit numbers. Int8 quantization reduces CPU linear-weight precision. Compare output scores with the reference computation."
  ],
  "The first timed repetition includes kernel startup overhead; compare all repetitions on the same device.": [
    "Le premier chronométrage inclut le démarrage des opérations de calcul. Comparer toutes les répétitions sur le même matériel.",
    "The first timing includes computation startup. Compare all repetitions on the same hardware."
  ]
}
const runtimeText = (value: any, t: Translate): any => typeof value === 'string' && RUNTIME_TEXT[value] ? t(...RUNTIME_TEXT[value]) : value

function Values({ values, t }: { values: [string, any][]; t?: Translate }) {
  return <dl className="my-3 flex flex-wrap gap-x-6 gap-y-3 text-xs">{values.filter(([,value]) => value !== undefined && value !== null).map(([label,value]) => <div key={label}><dt className="text-slate-400">{label}</dt><dd className="mt-1 font-mono text-cyan-100">{valueText(value)}</dd></div>)}</dl>
}

function RecordTable({ rows, t }: { rows: Record<string, any>[]; t: Translate }) {
  if (!rows.length) return null
  const keys = Array.from(new Set(rows.flatMap(row => Object.keys(row))))
  const labels: Record<string,string> = {
    id:t('Identifiant','ID'), document_id:t('N° du texte','Text ID'), document_ids:t('Textes concernés','Affected texts'),
    source:t('Source','Source'), language:t('Langue','Language'), license:t('Licence','License'), split:t('Groupe','Split'),
    count:t('Nombre','Count'), documents:t('Textes','Texts'), tokens:t('Tokens','Tokens'), characters:t('Caractères','Characters'),
    reason:t('Motif du retrait','Removal reason'), weight:t('Poids de sélection','Selection weight'), requested_weight:t('Poids demandé','Requested weight'),
    observed_documents:t('Textes utilisés','Texts used'), observed_tokens:t('Tokens utilisés','Tokens used'),
    window_size:t('Positions dans la fenêtre','Positions in window'), block_size:t('Positions par bloc','Positions per block'), operation:t('Brique','Operation'),
    repetition:t('Répétition','Repetition'), prefill_seconds:t('Lecture du texte (s)','Reading text (s)'), decode_seconds:t('Production de la suite (s)','Producing continuation (s)'),
    total_seconds:t('Durée totale (s)','Total duration (s)'), tokens_per_second:t('Tokens par seconde','Tokens per second'),
    peak_bytes:t('Mémoire maximale (octets)','Peak memory (bytes)'), cache_bytes:t('Mémoire du cache (octets)','Cache memory (bytes)'),
    name:t('Nom','Name'), value:t('Valeur','Value'), field:t('Réglage','Setting'), left:t('Référence','Reference'), right:t('Variante','Variant'),
  }
  const displayValue = (key:string,value:any) => key==='split' && typeof value==='string'
    ? ({train:t('Entraînement','Training'),validation:'Validation',test:'Test'} as Record<string,string>)[value] || value
    : key==='reason' && value==='duplicate' ? t('Doublon','Duplicate') : value

  return <div className="mt-2 overflow-auto"><table className="w-full text-left text-xs"><thead><tr>{keys.map(key => <th className="p-2 font-normal text-slate-400" key={key}>{labels[key] || key}</th>)}</tr></thead><tbody>{rows.map((row,index) => <tr key={index} className="border-t border-slate-800">{keys.map(key => <td className="p-2 font-mono text-slate-200" key={key}>{valueText(displayValue(key,row[key]))}</td>)}</tr>)}</tbody></table></div>
}

export function CorpusReport({ data, t }: { data: Record<string,any>; t: Translate }) {
  const analysis = data.corpus_analysis
  const report = data.preparation_report
  const mixture = data.mixture
  if (!analysis && !report && !mixture) return null
  return <section className="mt-4 space-y-3 rounded-xl border border-slate-800 p-3">
    <h4 className="text-sm text-cyan-200">{t('Provenance et préparation observées', 'Observed provenance and preparation')}</h4>
    {analysis && <><Values values={[
      [t('Documents reçus', 'Input documents'),analysis.documents ?? analysis.document_count ?? analysis.input_documents],
      [t('Caractères reçus', 'Input characters'),analysis.characters ?? analysis.total_characters],
      [t('Mode d’exemples', 'Example mode'),data.example_mode],
      [t('Longueur minimale reçue','Minimum input length'),analysis.lengths?.minimum],
      [t('Longueur moyenne reçue','Mean input length'),analysis.lengths?.mean],
      [t('Longueur maximale reçue','Maximum input length'),analysis.lengths?.maximum],
    ]}/>{['sources','languages','licenses','source_distribution','language_distribution','license_distribution'].filter(key => analysis[key]).map(key => <div key={key}><h5 className="text-xs text-slate-300">{({sources:t('Sources déclarées','Declared sources'),languages:t('Langues déclarées','Declared languages'),licenses:t('Licences déclarées','Declared licenses')} as Record<string,string>)[key] || key}</h5><RecordTable rows={Array.isArray(analysis[key]) ? analysis[key] : entries(analysis[key]).map(([name,value]) => ({name,...(typeof value === 'object' && value !== null ? value : {documents:value})}))} t={t}/></div>)}</>}
    {analysis?.length_histogram?.length > 0 && <div><h5 className="text-xs text-slate-300">{t('Distribution des longueurs reçues (caractères)','Input length distribution (characters)')}</h5><div className="mt-2 space-y-1">{analysis.length_histogram.map((bin:any,index:number)=><div key={index} className="flex items-center gap-2 text-xs"><span className="w-24 font-mono text-slate-400">{bin.minimum}–{bin.maximum??'∞'}</span><div className="h-2 flex-1 rounded bg-slate-800"><div className="h-full rounded bg-cyan-500" style={{width:`${bin.count/Math.max(1,analysis.document_count)*100}%`}}/></div><span className="w-8 text-slate-300">{bin.count}</span></div>)}</div></div>}
    {analysis && ['exact_duplicates','normalized_duplicates'].map(key=><div key={key}><h5 className="text-xs text-slate-300">{key==='exact_duplicates'?t('Doublons exacts reçus','Exact input duplicates'):t('Doublons normalisés reçus','Normalized input duplicates')}</h5>{analysis[key]?.length>0?<RecordTable rows={analysis[key]} t={t}/>:<p className="mt-1 text-xs text-slate-500">{t('Aucun groupe détecté.','No group detected.')}</p>}</div>)}
    {analysis?.cross_split_duplicates&&<div><h5 className="text-xs text-amber-200">{t("Mêmes textes retrouvés dans plusieurs groupes", "Same texts found in several groups")}</h5>{['exact','normalized'].map(key=><div className="mt-2" key={key}><p className="text-xs text-slate-400">{key==='exact'?t('Texte exact','Exact text'):t('Texte normalisé','Normalized text')}: {analysis.cross_split_duplicates[key]?.length??'—'}</p><RecordTable rows={analysis.cross_split_duplicates[key]||[]} t={t}/></div>)}<p className="mt-2 text-xs text-slate-500">{t('Les documents sans groupe explicite sont ensuite affectés par la graine aléatoire. Consulter aussi la liste des sources retenues pour les découpages finaux.','Documents without an explicit split are subsequently assigned using the seed. Also inspect the list of retained sources for final splits.')}</p></div>}
    {report && <><Values values={[
      [t('Documents avant préparation','Documents before preparation'),report.input_count ?? report.before_count],
      [t('Documents retenus','Retained documents'),report.output_count ?? report.retained_count],
      [t('Documents retirés','Removed documents'),report.removed_count ?? report.removed?.length],
    ]}/>{['length_histogram','duplicates','cross_split_duplicates','removed','source_distribution','before','after'].filter(key => report[key] !== undefined).map(key => <details key={key} className="text-xs"><summary className="cursor-pointer text-cyan-200">{({length_histogram:t('Distribution des longueurs','Length distribution'),duplicates:t('Paires de doublons mesurées','Measured duplicate pairs'),cross_split_duplicates:t('Doublons entre découpages','Duplicates across splits'),removed:t('Retraits appliqués','Applied removals'),before:t('Distribution avant préparation','Distribution before preparation'),after:t('Distribution après préparation','Distribution after preparation')} as Record<string,string>)[key] || key}</summary>{Array.isArray(report[key]) && report[key].every((item:any) => item && typeof item === 'object') ? <RecordTable rows={report[key]} t={t}/> : <pre className="mt-2 max-h-52 overflow-auto whitespace-pre-wrap text-slate-300">{JSON.stringify(report[key],null,2)}</pre>}</details>)}</>}
    {mixture && <div><h5 className="text-xs text-cyan-200">{t('Mélange demandé et distribution observée','Requested mixture and observed distribution')}</h5><RecordTable rows={Array.from(new Set([...Object.keys(mixture.desired_weights || {}),...Object.keys(mixture.observed_train_documents || {}),...Object.keys(mixture.observed_train_examples || {})])).map(source => ({source,weight:mixture.desired_weights?.[source],probability:mixture.desired_probabilities?.[source],train_documents:mixture.observed_train_documents?.[source],train_examples:mixture.observed_train_examples?.[source]}))} t={t}/><p className="mt-2 text-xs text-slate-400">{mixture.enabled?t('Tirage pondéré avec remise des exemples d’entraînement. Les poids de source fixent la masse de probabilité ; les poids documentaires modifient les probabilités à l’intérieur de chaque source.','Weighted sampling with replacement of training examples. Source weights set probability mass; document weights modify probabilities within each source.'):t('Permutation déterministe des exemples d’entraînement sans remise.','Deterministic permutation of training examples without replacement.')}</p></div>}
    {report?.after_preparation&&<div className="rounded-lg border border-slate-800 p-3"><h5 className="text-sm text-cyan-200">{t('Textes utilisés après préparation et répartition','Texts used after preparation and splitting')}</h5><Values values={[[t('Documents finaux','Final documents'),report.after_preparation.document_count],[t('Caractères finaux','Final characters'),report.after_preparation.characters]]}/><RecordTable rows={Object.entries(report.after_preparation.sources||{}).map(([source,documents])=>({source,documents}))} t={t}/><h6 className="mt-3 text-xs text-amber-200">{t('Doublons entre les groupes finaux','Duplicates across final splits')}</h6><RecordTable rows={Object.entries(report.after_preparation.cross_split_duplicates||{}).flatMap(([criterion,groups]:[string,any])=>groups.map((group:any)=>({criterion,...group})))} t={t}/><Values values={[[t('Groupes de doublons exacts entre découpages','Exact duplicate groups across splits'),report.after_preparation.cross_split_duplicates?.exact?.length],[t('Groupes de doublons normalisés entre découpages','Normalized duplicate groups across splits'),report.after_preparation.cross_split_duplicates?.normalized?.length]]}/></div>}
    {data.token_statistics&&<div><h5 className="text-xs text-cyan-200">{t('Tokens et cibles réellement préparés','Actually prepared tokens and targets')}</h5><Values values={[[t('Tokens documentaires avec bornes','Document tokens including boundaries'),data.token_statistics.document_tokens_including_boundaries],[t('Tokens minimaux par document','Minimum document tokens'),data.token_statistics.minimum_document_tokens],[t('Tokens moyens par document','Mean document tokens'),data.token_statistics.mean_document_tokens],[t('Tokens maximaux par document','Maximum document tokens'),data.token_statistics.maximum_document_tokens]]}/><RecordTable rows={Object.entries(data.token_statistics.active_sequence_targets||{}).map(([split,active_targets])=>({split,active_targets,last_target_examples:data.token_statistics.last_target_count?.[split]}))} t={t}/><p className="mt-2 text-xs text-slate-500">{t("Un MLP prédit une réponse par exemple ; un réseau qui produit une réponse à chaque position en prédit plusieurs. Les débuts de texte réutilisent certaines réponses ; les blocs successifs font prédire chaque token une fois par passage.", "An MLP predicts one answer per example; a network producing an answer at each position predicts several. Text prefixes reuse some answers; successive blocks predict each token once per pass.")}</p></div>}
    {data.source_manifest?.length>0&&<details className="text-xs"><summary className="cursor-pointer text-cyan-200">{t('Provenance des documents retenus','Retained document provenance')}</summary><RecordTable rows={data.source_manifest} t={t}/></details>}
    {data.warnings?.length > 0 && <ul className="space-y-1 text-xs text-amber-200">{data.warnings.map((warning:any,index:number) => <li key={index}>{typeof warning === 'string' ? warning : warning.message || JSON.stringify(warning)}</li>)}</ul>}
    <p className="text-xs text-slate-500">{t('Ces observations portent sur les documents préparés ici. Une métadonnée absente reste inconnue ; une licence déclarée n’est pas une vérification des droits.', 'These observations concern the documents prepared here. Missing metadata remains unknown; a declared license is not a rights verification.')}</p>
  </section>
}

export function DenseLayerObservations({ layers, graph, t }: { layers: Record<string,any>[]; graph?: LanguageGraph; t: Translate }) {
  const masks = graph?.nodes.filter(node => node.kind === 'causal_mask') || []
  const dense = layers.filter(layer => ['rms_norm','multiply','rope','repeat_kv','add','attention_scores'].includes(layer.kind))
  if (!dense.length && !masks.length) return null
  return <section className="space-y-3 rounded-xl border border-slate-800 p-3">
    <h4 className="text-sm text-cyan-200">{t('Normalisation, portes et attention de ce graphe','Normalization, gates and attention in this graph')}</h4>
    {masks.length > 0 && <div><h5 className="text-xs text-slate-300">{t('Masques par opération','Masks by operation')}</h5><RecordTable rows={masks.map(node => ({operation:node.id,window_size:node.params.window_size ?? t('causal global','global causal'),block_size:node.params.block_size ?? '—',rope_ancestors:findAncestors(node.id,graph!).filter(id => graph!.nodes.find(item => item.id === id)?.kind === 'rope').join(', ') || '—'}))} t={t}/><p className="mt-2 text-xs text-slate-500">{t('La fenêtre inclut la requête ; les blocs sont contigus et causaux. Si les deux limites sont saisies, leur intersection est appliquée. Les lignes suivent les opérations de la tentative enregistrée.', 'The window includes the query; blocks are contiguous and causal. When both limits are entered, their intersection is applied. Rows follow operations in the recorded attempt.')}</p></div>}
    {dense.map(layer => <div key={layer.node_id} className="rounded-lg bg-slate-950 p-3"><h5 className="font-mono text-xs text-cyan-200">{layer.node_id} · {layer.kind}</h5><Values values={[
      [t('Moyenne avant','Mean before'),layer.input_mean], [t('Écart-type avant','Standard deviation before'),layer.input_std],
      [t('Moyenne après','Mean after'),layer.activation_mean], [t('Écart-type après','Standard deviation after'),layer.activation_std],
      ['RMS',layer.input_rms ?? layer.rms], [t('Norme de la branche','Branch norm'),layer.branch_norm],
      [t('Têtes requêtes Q','Q query heads'),layer.query_heads ?? layer.q_heads], [t('Têtes K/V','K/V heads'),layer.kv_heads],
      [t("Mémoire des valeurs K ou V (octets)", "K or V value memory (bytes)"),layer.kv_bytes], [t('Répétitions K/V','K/V repetitions'),layer.repeats],
      [t('Octets avant répétition','Bytes before repetition'),layer.unreplicated_bytes], [t('Octets après répétition','Bytes after repetition'),layer.repeated_bytes],
      [t('RMS de branche a','Branch a RMS'),layer.input_a_rms], [t('RMS de branche b','Branch b RMS'),layer.input_b_rms],
    ]}/>{layer.kind === 'rope' && <RotaryVectors layer={layer} t={t}/>}
    {['input_rms','normalized_rms','gate','gate_values','input_a','input_b','rms_values','angles','cos','sin','kv_memory'].filter(key => layer[key] !== undefined).map(key => <details key={key} className="mt-2 text-xs"><summary className="cursor-pointer text-slate-400">{key}</summary><pre className="mt-1 max-h-36 overflow-auto text-slate-300">{JSON.stringify(layer[key],null,2)}</pre></details>)}
    </div>)}
    {layers.some(layer=>layer.kind==='repeat_kv')&&<p className="text-xs text-slate-500">{t("La mémoire indiquée comprend toutes les valeurs K ou V du batch, avant et après copie des têtes. La mémoire totale du cache est mesurée séparément pendant la génération.", "The reported memory includes all K or V values in the batch, before and after head copying. Total cache memory is measured separately during generation.")}</p>}
  </section>
}

function findAncestors(id: string, graph: LanguageGraph, seen = new Set<string>()): string[] {
  graph.edges.filter(edge => edge.target === id).forEach(edge => {if(!seen.has(edge.source)){seen.add(edge.source);findAncestors(edge.source,graph,seen)}})
  return Array.from(seen)
}

function RotaryVectors({ layer, t }: { layer: Record<string,any>; t: Translate }) {
  const [position,setPosition] = useState(0)
  const [pair,setPair] = useState(0)
  const [head,setHead] = useState(0)
  const before = layer.input_values ?? layer.inputs_before ?? layer.input_activations ?? layer.rope_input
  const after = layer.activations
  const rank = (value:any):number=>Array.isArray(value)&&value.length?1+rank(value[0]):0
  const heads=rank(before)===3?before.length:1
  const h=Math.min(head,heads-1)
  const matrix = (value:any): any[][] => {let current=value;while(rank(current)>3)current=current[0];if(rank(current)===3)current=current[h];return Array.isArray(current?.[0])?current:[]}
  const a=matrix(before), b=matrix(after)
  const count=Math.min(a.length,b.length), p=Math.min(position,Math.max(0,count-1))
  const pairs=Math.floor(Math.min(a[p]?.length||0,b[p]?.length||0,layer.params?.rotary_dim ?? (layer.frequencies?.length ? layer.frequencies.length*2 : Infinity))/2), j=Math.min(pair,Math.max(0,pairs-1))*2
  if (!count || !pairs) return null
  const vectorA=[a[p][j],a[p][j+1]],vectorB=[b[p][j],b[p][j+1]]
  const radius=Math.max(1e-12,...vectorA.map(Math.abs),...vectorB.map(Math.abs))*1.15
  const end=(v:number[])=>`${100+v[0]/radius*75},${100-v[1]/radius*75}`
  return <div><div className="flex flex-wrap gap-3 text-xs">{heads>1&&<label>{t('Tête RoPE','RoPE head')}<select aria-label={t('Tête RoPE','RoPE head')} className={field} value={h} onChange={event=>setHead(Number(event.target.value))}>{Array.from({length:heads},(_,i)=><option key={i}>{i}</option>)}</select></label>}<label>{t('Position RoPE','RoPE position')}<select aria-label={t('Position RoPE','RoPE position')} className={field} value={p} onChange={event=>setPosition(Number(event.target.value))}>{Array.from({length:count},(_,i)=><option key={i}>{i}</option>)}</select></label><label>{t('Paire de dimensions','Dimension pair')}<select aria-label={t('Paire de dimensions','Dimension pair')} className={field} value={j/2} onChange={event=>setPair(Number(event.target.value))}>{Array.from({length:pairs},(_,i)=><option key={i} value={i}>{i*2}, {i*2+1}</option>)}</select></label></div><svg aria-label={t('Vecteurs avant et après RoPE','Vectors before and after RoPE')} role="img" viewBox="0 0 200 200" className="mt-2 h-48 rounded bg-slate-900"><path d="M15 100H185M100 15V185" stroke="#475569"/><line x1="100" y1="100" x2={end(vectorA).split(',')[0]} y2={end(vectorA).split(',')[1]} stroke="#fbbf24" strokeWidth="3"/><line x1="100" y1="100" x2={end(vectorB).split(',')[0]} y2={end(vectorB).split(',')[1]} stroke="#22d3ee" strokeWidth="3"/></svg><p className="mt-1 text-xs text-slate-400">{t('Jaune : entrée ; cyan : sortie capturée.','Yellow: input; cyan: captured output.')} [{vectorA.map(valueText).join(', ')}] → [{vectorB.map(valueText).join(', ')}]</p><Values values={[[t('Angle capturé (radians)','Captured angle (radians)'),layer.angles?.[p]?.[j/2]],[t('Fréquence de cette paire','Frequency of this pair'),layer.frequencies?.[j/2]]]}/></div>
}

export function TrainingProgress({ run, checkpoint, onCheckpoint, t }: { run: LanguageRun; checkpoint: string; onCheckpoint: (checkpoint: string) => void; t: Translate }) {
  const metrics=(run.events || []).filter(event => event.type === 'metric')
  const latest=metrics[metrics.length-1]
  const sourceMetric=[...metrics].reverse().find(event=>event.source_counts||event.source_target_counts)
  const sourceCounts=sourceMetric?.source_counts||run.result?.source_counts||{}
  const sourceTargets=sourceMetric?.source_target_counts||run.result?.source_target_counts||{}
  const checkpoints=(run.events || []).filter(event => event.type === 'checkpoint' && event.artifact)
  const snapshots=Array.from(new Map(checkpoints.filter(event=>/^checkpoints\/step-\d+\.pt$/.test(event.artifact!)).map(event=>[event.artifact!,event] as const)).values())
  if (!latest && !checkpoints.length) return null
  return <section className="mt-4 rounded-xl border border-slate-800 p-3">
    <h4 className="text-sm text-cyan-200">{t('Budget réellement consommé','Actual consumed budget')}</h4>
    {latest&&<Values values={[
      [t('Mises à jour','Optimizer updates'),latest.step], [t('Batchs traités','Processed batches'),latest.microbatches], [t('Tokens actifs','Active tokens'),latest.tokens],
      [t('Taux d’apprentissage','Learning rate'),latest.learning_rate], [t('Temps écoulé (s)','Elapsed time (s)'),latest.elapsed_seconds], [t('Périphérique mesuré','Measured device'),latest.hardware],
      [t('Tokens actifs / seconde','Active tokens / second'),latest.tokens_per_second], [t('Mémoire CUDA maximale (octets)','Peak CUDA memory (bytes)'),latest.peak_memory_bytes ?? latest.cuda_peak_memory_bytes],
    ]}/>}
    <p className="text-xs text-slate-500">{t('Les métriques absentes restent non mesurées. Validation et test sont évalués séparément de l’entraînement.','Absent metrics remain unmeasured. Validation and test are evaluated separately from training.')}</p>
    {(Object.keys(sourceCounts).length>0||Object.keys(sourceTargets).length>0)&&<div className="mt-3"><h5 className="text-xs text-cyan-200">{t('Consommation du mélange par source','Consumed mixture by source')}</h5><RecordTable rows={Array.from(new Set([...Object.keys(sourceCounts),...Object.keys(sourceTargets)])).map(source=>({source,[t('Exemples tirés','Sampled examples')]:sourceCounts[source],[t('Cibles actives consommées','Consumed active targets')]:sourceTargets[source]}))} t={t}/><p className="mt-2 text-xs text-slate-500">{t('Les poids de mélange règlent les probabilités de tirage des exemples d’entraînement. Leur nombre de cibles actives peut différer ; ces deux compteurs mesurent des quantités distinctes.','Mixture weights set the sampling probabilities of training examples. Examples can contain different numbers of active targets; these counters measure distinct quantities.')}</p></div>}
    {checkpoints.length>0&&<div className="mt-3">
      <label className="text-xs text-slate-400">{t('Sauvegarde à reprendre','Saved training state to resume')}<select aria-label={t('Sauvegarde à reprendre','Saved training state to resume')} value={snapshots.some(event=>event.artifact===checkpoint)?checkpoint:''} onChange={event=>onCheckpoint(event.target.value)} className={field}>
        <option value="">{t('Dernière sauvegarde disponible','Latest saved training state')}</option>
        {snapshots.map(event=><option value={event.artifact} key={event.artifact}>{t('Mise à jour','Update')} {event.step??'—'} · {event.tokens??'—'} tokens · {event.artifact}</option>)}
      </select></label>
      <p className="mt-2 text-xs text-slate-500">{t("checkpoint.pt contient la dernière sauvegarde, remplacée à chaque enregistrement. Les fichiers checkpoints/step-N.pt conservent séparément les sauvegardes des mises à jour indiquées.", "checkpoint.pt contains the latest saved state, replaced each time. Files checkpoints/step-N.pt separately retain saved states from the indicated updates.")}</p>
      <h5 className="mt-3 text-xs text-slate-300">{t('Historique des sauvegardes','Save history')}</h5>
      <ol className="mt-2 flex flex-wrap gap-2 text-xs text-slate-400">{checkpoints.map((event,index)=><li className="rounded border border-slate-800 p-2" key={index}><span className="block">{event.artifact==='checkpoint.pt'?t('Écriture du fichier courant','Current file written'):t('Sauvegarde conservée','Retained checkpoint')}</span>{t('Mise à jour','Update')} {event.step??'—'} → {event.tokens??'—'} tokens</li>)}</ol>
    </div>}
  </section>
}

export function ComparisonReport({ report, t }: { report: Record<string,any>; t: Translate }) {
  const checks=report.comparability_checks || report.checks || []
  const diffs=report.configuration_differences || report.config_differences || report.config_diffs || []
  const deltas=report.metric_deltas || report.deltas || Object.entries(report.metrics||{}).flatMap(([split,item]:[string,any])=>Object.entries(item.values||{}).map(([metric,values]:[string,any])=>({split,metric,comparable:item.comparable,count_a:item.count_a,count_b:item.count_b,...values})))
  const rows=(value:any):Record<string,any>[] => Array.isArray(value)?value:entries(value).map(([field,item])=>({field,...(item&&typeof item==='object'?item:{value:item})}))
  const compatible=report.metrics_comparable===true||report.perplexity_comparable===true
  const labels:Record<string,string>={dataset_fingerprint:t('Données et découpage','Data and split'),tokenizer_fingerprint:t('Tokenizer appris','Fitted tokenizer'),source_fingerprint:t('Sources des textes','Text sources'),protocol:t('Construction des exemples','Example construction'),output_mode:t('Cibles prédites','Predicted targets'),seed:t("Graine aléatoire", "Random seed"),precision:t('Précision','Precision'),requested_budget:t('Budget demandé','Requested budget'),consumed_budget:t('Budget consommé','Consumed budget')}
  const essential=rows(checks).filter(row=>labels[row.field])
  const state=(value:any)=>value==='equal'?t('Identique','Equal'):value==='different'?t('Différent','Different'):t('Inconnu','Unknown')
  const finite=(value:any)=>typeof value==='number'&&Number.isFinite(value)
  const splitName=(value:any)=>value==='train'?t('Entraînement','Training'):value==='validation'?'Validation':value==='test'?'Test':valueText(value)
  const metricName=(value:any)=>value==='loss'||value==='cross_entropy'?t('Perte','Loss'):value==='perplexity'?t('Perplexité','Perplexity'):value==='accuracy'?t('Exactitude','Accuracy'):valueText(value)
  return <div className="mt-3 space-y-3 rounded-xl border border-slate-800 p-3"><h4 className="text-sm text-cyan-200">{t('Comparaison enregistrée des deux tentatives','Recorded comparison of both attempts')}</h4>
    <p role="status" className={`text-xs ${compatible?'text-cyan-200':'text-amber-200'}`}>{compatible?t('Les données et le protocole enregistrés permettent de comparer les métriques. Les autres réglages restent à examiner.','Recorded data and protocol allow metric comparison. The other settings still need inspection.'):t('Les données, le tokenizer ou le protocole diffèrent ou restent inconnus. Les écarts de métriques ne sont pas affichés.','Data, tokenizer or protocol differ or remain unknown. Metric differences are not displayed.')}</p>
    <p className="text-xs text-slate-500">{t('A est la première tentative de la comparaison ; B est la seconde. Un écart affiché vaut B − A. Les écarts ne démontrent pas à eux seuls une cause.','A is the comparison’s first attempt; B is its second. A displayed difference is B minus A. Differences alone do not establish a cause.')}</p>
    <h5 className="text-xs text-slate-300">{t('Conditions de comparaison','Comparison conditions')}</h5><dl className="grid gap-2 text-xs sm:grid-cols-2">{essential.map((row,index)=><div className="rounded bg-slate-950 p-2" key={index}><dt className="text-slate-400">{labels[row.field]}</dt><dd className="mt-1 text-slate-200">{state(row.status)}</dd></div>)}</dl>
    <h5 className="text-xs text-slate-300">{t('Écarts des métriques','Metric deltas')}</h5><div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr className="text-slate-400"><th className="p-2">{t('Groupe','Split')}</th><th className="p-2">{t('Mesure','Metric')}</th><th className="p-2">A</th><th className="p-2">B</th><th className="p-2">B − A</th></tr></thead><tbody>{rows(deltas).map((row,index)=><tr className="border-t border-slate-800 text-slate-200" key={index}><td className="p-2">{splitName(row.split)}</td><td className="p-2">{metricName(row.metric)}</td><td className="p-2 font-mono">{finite(row.a)?valueText(row.a):'—'}</td><td className="p-2 font-mono">{finite(row.b)?valueText(row.b):'—'}</td><td className="p-2 font-mono text-cyan-200">{compatible&&row.comparable===true&&finite(row.delta)?valueText(row.delta):'—'}</td></tr>)}</tbody></table></div>
    <p className="text-xs text-slate-500">{t('— signifie absent ou non comparable. La perplexité dépend du tokenizer et des cibles évaluées. Pour étudier un mécanisme, conserver les autres réglages et répéter sur plusieurs seeds avec des splits fixes.','— means missing or not comparable. Perplexity depends on tokenizer and evaluated targets. To study a mechanism, retain other settings and repeat across several seeds with fixed splits.')}</p>
    <details className="text-xs"><summary className="cursor-pointer text-cyan-200">{t('Différences de configuration et contrôles détaillés','Configuration differences and detailed checks')}</summary><h5 className="mt-3 text-slate-300">{t('Différences de configuration','Configuration differences')}</h5><RecordTable rows={rows(diffs)} t={t}/><RecordTable rows={rows(checks)} t={t}/><details className="mt-2 text-slate-500"><summary className="cursor-pointer">{t('Rapport technique enregistré','Saved technical report')}</summary><pre className="mt-2 max-h-64 overflow-auto">{JSON.stringify(report,null,2)}</pre></details></details>
  </div>
}

export function runtimeOptions(values: Record<string,string>): LanguageRuntimeOptions {
  const result:Record<string,any>={}
  for(const key of ['prompt_mode','use_cache','precision','quantization','attention_backend','padding_protocol','device'])if(values[key]!==undefined&&values[key]!=='')result[key]=key==='use_cache'?values[key]==='true':values[key]
  return result
}

export function RuntimeControls({ values, onChange, t, prefix = '' }: { values: Record<string,string>; onChange: (values: Record<string,string>) => void; t: Translate; prefix?: string }) {
  const id=useId()
  const help:Record<string,string>={
    device:t('Choix séparé du périphérique d’entraînement. CUDA nécessite un GPU et un PyTorch compatibles ; choisir le même périphérique pour comparer des temps.','A choice separate from the training device. CUDA requires a compatible GPU and PyTorch; choose the same device when comparing times.'),
    use_cache:t('Conserver K/V pour calculer seulement les nouveaux tokens. Le graphe doit être causal et compatible ; commencer par une référence sans cache.','Retain K/V to compute only new tokens. The graph must be causal and compatible; start with an uncached reference.'),
    padding_protocol:t('Compact utilise les tokens présents. Le mode historique ajoute PAD à gauche jusqu’au contexte fixe ; ces entrées différentes peuvent changer la prédiction.','Compact uses the tokens present. Historical mode left-pads to the fixed context; these different inputs can change predictions.'),
    precision:t('Float32 sert de référence. Bfloat16 et float16 changent la précision des calculs et peuvent modifier les scores de sortie et la génération.','Float32 provides a reference. Bfloat16 and float16 change calculation precision and may alter output scores and generation.'),
    quantization:t("La quantification int8 réduit la précision des poids des couches linéaires sur CPU. Comparer les scores produits avec ceux du calcul de référence. Ce réglage ne s’applique pas au GPU.", "Int8 quantization reduces linear-weight precision on CPU. Compare output scores with the reference computation. This setting does not apply to the GPU."),
    attention_backend:t("Le calcul détaillé effectue séparément les scores, le masque et softmax. SDPA choisit un calcul optimisé par PyTorch ; son gain dépend du matériel.", "Detailed computation separately calculates scores, masking and softmax. SDPA chooses a computation optimized by PyTorch; its benefit depends on the hardware."),
  }
  const controls:[string,string,[string,string][]][]=[
    ['device',t("Processeur ou carte graphique", "Processor or graphics card"),[['cpu','CPU'],['cuda','CUDA GPU']]],
    ['use_cache',t('Cache K/V','K/V cache'),[['false',t('Désactivé','Disabled')],['true',t('Activé','Enabled')]]],
    ['padding_protocol',t('Protocole des positions','Position protocol'),[['fixed_left_padding',t("Contexte fixe, complété à gauche", "Fixed context, padded on the left")],['compact_causal',t("Contexte sans remplissage", "Context without padding")]]],
    ['precision',t("Précision des calculs", "Computation precision"),['float32','bfloat16','float16'].map(value=>[value,value])],
    ['quantization',t('Quantification','Quantization'),[['none',t('Aucune','None')],['dynamic_int8','Linear dynamic int8']]],
    ['attention_backend',t('Calcul de l’attention','Attention computation'),[['manual',t("Calcul détaillé", "Detailed computation")],['sdpa',t('Attention optimisée (PyTorch SDPA)','Optimized attention (PyTorch SDPA)')]]],
  ]
  return <div className="mt-3"><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">{controls.map(([key,label,options])=><label key={key} className="text-xs text-slate-400">{label}<select aria-label={`${prefix}${label}`} aria-describedby={`${id}-${key}`} className={field} value={values[key]??''} onChange={event=>{const next={...values};if(event.target.value==='')delete next[key];else next[key]=event.target.value;onChange(next)}}><option value="">{t('Non renseigné','Not specified')}</option>{options.map(([value,text])=><option key={value} value={value}>{text}</option>)}</select><span id={`${id}-${key}`} className="mt-1 block text-xs leading-relaxed text-slate-500">{help[key]}</span></label>)}</div><p className="mt-2 text-xs text-slate-500">{t("Le cache demande un contexte sans remplissage et un réseau compatible. Garder les mêmes réglages pour comparer avec et sans cache. Une option indisponible produit une erreur.", "Caching requires a context without padding and a compatible network. Keep the same settings when comparing cached and uncached runs. An unavailable option produces an error.")}</p></div>
}

export function RuntimeSummary({ runtime, t }: { runtime: Record<string,any>; t: Translate }) {
  const timings=runtime.timings||{},cache=runtime.cache||{}
  return <div className="mt-4 rounded-xl border border-slate-800 p-3"><h4 className="text-sm text-cyan-200">{t('Mesures de cette exécution','Measurements from this execution')}</h4><Values values={[
    [t('Périphérique mesuré','Measured device'),runtime.device], ['precision',runtime.precision], ['quantization',runtime.quantization], ['attention_backend',runtime.attention_backend], ['padding_protocol',runtime.padding_protocol],
    ['Prefill (s)',timings.prefill_seconds], ['Decode (s)',timings.decode_seconds], [t('Total (s)','Total (s)'),timings.total_seconds], [t('Tokens générés / s','Generated tokens / s'),timings.tokens_per_second],
    [t('Préparation des entrées (s)','Input preparation (s)'),timings.input_prepare_seconds], [t('Reconstruction de fenêtre (s)','Window rebuild (s)'),timings.rebuild_seconds],
    [t('Cache réellement utilisé','Cache actually used'),cache.enabled], [t('Cache K/V (octets)','K/V cache (bytes)'),cache.actual_bytes], [t('Positions conservées','Retained positions'),cache.positions],
    [t('Appels prefill','Prefill calls'),cache.prefill_calls], [t('Appels decode','Decode calls'),cache.decode_calls], [t('Reconstructions de fenêtre','Window rebuilds'),cache.rebuilds],
    [t('Poids du modèle (octets)','Model parameter bytes'),runtime.parameter_bytes], [t('Poids des Linear quantifiés (octets)','Quantized Linear weight bytes'),runtime.quantized_weight_bytes], [t('Linear quantifiés','Quantized Linear count'),runtime.quantized_linear_count],
    [t('Mémoire maximale mesurée (octets)','Measured peak memory (bytes)'),runtime.memory?.peak_bytes], [t('Périmètre de mesure mémoire','Memory measurement scope'),runtimeText(runtime.memory?.scope,t)],
    [t("Chargement du modèle (s)", "Model loading (s)"),runtime.preparation?.checkpoint_read_seconds], [t('Construction et chargement des poids (s)','Construction and weight loading (s)'),runtime.preparation?.model_construct_and_state_load_seconds], [t('Conversion et transfert du modèle (s)','Model cast and transfer (s)'),runtime.preparation?.model_cast_and_device_transfer_seconds], [t('Quantification et validation (s)','Quantization and validation (s)'),runtime.preparation?.quantization_and_validation_seconds],
  ]}/>{cache.reason&&<p className="text-xs text-amber-200">{cache.reason}</p>}{runtime.parameter_bytes_scope&&<p className="mb-2 text-xs text-slate-400">{runtimeText(runtime.parameter_bytes_scope,t)}</p>}{runtime.preparation?.scope&&<p className="mb-2 text-xs text-slate-400">{runtimeText(runtime.preparation.scope,t)}</p>}<p className="text-xs text-slate-500">{t('Temps observés sur cette machine. Les octets des Linear quantifiés ne représentent pas toute la mémoire du modèle ou du processus. Les temps prefill et decode décrivent des phases distinctes.','Times observed on this machine. Quantized Linear bytes do not represent total model or process memory. Prefill and decode times describe distinct phases.')}</p>{(runtime.measurement_scope||timings.timing_scope)&&<p className="mt-2 text-xs text-slate-400">{valueText(runtimeText(runtime.measurement_scope||timings.timing_scope,t))}</p>}{cache.tensors?.length>0&&<details className="mt-3 text-xs"><summary className="cursor-pointer text-cyan-200">{t('Tenseurs réellement stockés en cache','Tensors actually stored in cache')}</summary><RecordTable rows={cache.tensors} t={t}/></details>}{runtime.operations?.length>0&&<details className="mt-3 text-xs"><summary className="cursor-pointer text-cyan-200">{t('Temps et octets par opération','Time and bytes by operation')}</summary><RecordTable rows={runtime.operations} t={t}/><p className="mt-2 text-slate-500">{t('Les octets de sortie sont des tailles de tenseurs observés, pas une mesure de bande passante ou de trafic mémoire.','Output bytes are observed tensor sizes, not a bandwidth or memory traffic measurement.')}</p></details>}{runtime.operator_profiler&&<details className="mt-3 text-xs"><summary className="cursor-pointer text-cyan-200">{t('Opérateurs PyTorch, copies et transferts','PyTorch operators, copies and transfers')}</summary><p className="mt-2 text-slate-400">{t('Passage instrumenté distinct des répétitions chronométrées. Les allocations nettes par opérateur ne sont pas un pic de mémoire résidente. Les durées imbriquées se chevauchent et ne doivent pas être additionnées.','Instrumented pass separate from timed repetitions. Net allocations by operator are not peak resident memory. Nested durations overlap and must not be summed.')}</p><p className="mt-2 text-slate-400">{valueText(runtime.operator_profiler.activities)}</p><h5 className="mt-3 text-cyan-200">{t('Copies, conversions et transferts observés','Observed copies, casts and transfers')}</h5><RecordTable rows={runtime.operator_profiler.copies_and_transfers||[]} t={t}/><h5 className="mt-3 text-cyan-200">{t('Tous les opérateurs mesurés','All measured operators')}</h5><RecordTable rows={runtime.operator_profiler.events||[]} t={t}/></details>}<details className="mt-2 text-xs text-slate-500"><summary className="cursor-pointer">{t('Mesures détaillées','Detailed measurements')}</summary><pre className="mt-2 max-h-64 overflow-auto">{JSON.stringify(runtime,null,2)}</pre></details></div>
}

function TimedRuns({ runs, t }: { runs?: Record<string,any>[]; t: Translate }) {
  if(!runs?.length)return null
  return <details className="mt-3 text-xs"><summary className="cursor-pointer text-cyan-200">{t("Chronométrages sans mesures détaillées", "Timings without detailed measurements")}</summary><RecordTable rows={runs.map((runtime,index)=>({repetition:index+1,prefill_seconds:runtime.timings?.prefill_seconds,decode_seconds:runtime.timings?.decode_seconds,rebuild_seconds:runtime.timings?.rebuild_seconds,total_seconds:runtime.timings?.total_seconds,tokens_per_second:runtime.timings?.tokens_per_second,memory_peak_bytes:runtime.memory?.peak_bytes,memory_scope:runtimeText(runtime.memory?.scope,t)}))} t={t}/></details>
}

export function LanguageProfiler({ run, prompt, generationOptions, disabled, refresh, onError, t }: { run: LanguageRun; prompt: string; generationOptions: Record<string,string>; disabled: boolean; refresh: () => Promise<void>; onError: (message:string) => void; t: Translate }) {
  const [scenarios,setScenarios]=useState<{name:string;values:Record<string,string>}[]>([])
  const [repetitions,setRepetitions]=useState('')
  const [profile,setProfile]=useState<Record<string,any>>()
  const [artifact,setArtifact]=useState('')
  const [busy,setBusy]=useState(false),[replay,setReplay]=useState(false)
  const profiles=(run.events||[]).filter(event=>event.type==='profile'&&event.artifact)
  useEffect(()=>{setProfile(undefined);setArtifact('');setReplay(false)},[run.id])
  const execute=async()=>{
    setBusy(true);onError('')
    try{
      if(!generationOptions.max_new_tokens||generationOptions.seed===undefined||generationOptions.seed==='')throw new Error(t('Saisir un budget de génération et une seed avant le profilage.','Enter a generation budget and seed before profiling.'))
      if(!scenarios.length)throw new Error(t('Ajouter au moins un scénario à mesurer.','Add at least one scenario to measure.'))
      const result=await api.profileEducationLanguage(run.id,{prompt,...(generationOptions.prompt_mode?{prompt_mode:generationOptions.prompt_mode as LanguageRuntimeOptions['prompt_mode']}:{}),max_new_tokens:Number(generationOptions.max_new_tokens),seed:Number(generationOptions.seed),...(generationOptions.temperature!==undefined&&generationOptions.temperature!==''?{temperature:Number(generationOptions.temperature)}:{}),...(repetitions!==''?{repetitions:Number(repetitions)}:{}),...(generationOptions.padding_protocol?{padding_protocol:generationOptions.padding_protocol as LanguageRuntimeOptions['padding_protocol']}:{}),...(generationOptions.device?{device:generationOptions.device as LanguageRuntimeOptions['device']}:{}),scenarios:scenarios.map(scenario=>({name:scenario.name,options:{...runtimeOptions(scenario.values),...(generationOptions.prompt_mode?{prompt_mode:generationOptions.prompt_mode as LanguageRuntimeOptions['prompt_mode']}:{} )}}))})
      setProfile(result);setArtifact(result.saved_artifact||'');setReplay(false);await refresh()
    }catch(error){onError(api.educationError(error))}finally{setBusy(false)}
  }
  const restore=async(name:string)=>{if(!name)return;setBusy(true);onError('');try{setProfile(await api.getEducationArtifact(run.id,name));setArtifact(name);setReplay(true)}catch(error){onError(api.educationError(error))}finally{setBusy(false)}}
  return <details className="mt-4 rounded-xl border border-slate-800 p-3"><summary className="cursor-pointer text-sm text-cyan-200">{t("Mesurer les coûts de calcul", "Measure computation costs")}</summary><p className="mt-3 text-xs text-slate-400">{t('Le profilage exécute une référence float32 sans cache puis les scénarios choisis, avec le prompt, le budget, la graine aléatoire et le protocole de positions saisis ci-dessus. Il compare les scores de sortie sur le même flux de tokens de référence.','Profiling executes a float32 uncached reference and the selected scenarios, using the prompt, budget, seed and position protocol entered above. It compares output scores on the same reference token stream.')}</p><label className="mt-3 block text-xs text-slate-400">{t('Profilage enregistré','Saved profile')}<select aria-label={t('Profilage enregistré','Saved profile')} value={artifact} disabled={busy||disabled} onChange={event=>restore(event.target.value)} className={field}><option value="">{t('Choisir un profilage…','Choose a profile…')}</option>{profiles.map((event,index)=><option key={event.artifact||index} value={event.artifact}>{index+1}. {String(event.prompt||'').slice(0,40)} · {event.artifact}</option>)}</select></label><div className="mt-3 space-y-3">{scenarios.map((scenario,index)=><div key={index} className="rounded-lg bg-slate-950 p-3"><label className="text-xs text-slate-400">{t('Nom du scénario','Scenario name')}<input aria-label={`${t('Nom du scénario','Scenario name')} ${index+1}`} className={field} value={scenario.name} onChange={event=>setScenarios(previous=>previous.map((item,i)=>i===index?{...item,name:event.target.value}:item))}/></label><RuntimeControls prefix={`${index+1}. `} values={scenario.values} onChange={values=>setScenarios(previous=>previous.map((item,i)=>i===index?{...item,values}:item))} t={t}/><button className={`${button} mt-2`} onClick={()=>setScenarios(previous=>previous.filter((_,i)=>i!==index))}>{t('Retirer le scénario','Remove scenario')}</button></div>)}</div><div className="mt-3 flex flex-wrap items-end gap-3"><button className={button} onClick={()=>setScenarios(previous=>[...previous,{name:'',values:{}}])}>{t('Ajouter un scénario','Add a scenario')}</button><label className="text-xs text-slate-400">{t('Répétitions (facultatives)','Repetitions (optional)')}<input type="number" aria-label={t('Répétitions du profilage','Profile repetitions')} value={repetitions} onChange={event=>setRepetitions(event.target.value)} className={field}/></label><button className={`${button} border-cyan-700`} disabled={disabled||busy} onClick={execute}>{busy?t('Calcul du profilage…','Computing profile…'):t('Mesurer les scénarios','Measure scenarios')}</button></div>{profile&&<div className="mt-4">{replay&&<p className="mb-3 text-xs text-cyan-200">{t('Relecture du profilage enregistré, sans nouveau calcul.','Replay of saved profiling, without new computation.')}</p>}<h4 className="text-sm text-cyan-200">{t('Référence et écarts mesurés','Reference and measured differences')}</h4><Values values={[[t('Budget demandé','Requested budget'),profile.requested_new_tokens],[t('Seed mesurée','Recorded seed'),profile.seed],[t('Température mesurée','Recorded temperature'),profile.temperature],['padding_protocol',profile.padding_protocol]]}/>{profile.environment&&<Values values={entries(profile.environment)}/>} {profile.baseline&&<><RuntimeSummary runtime={profile.baseline.runtime||profile.baseline} t={t}/><TimedRuns runs={profile.baseline.runs} t={t}/></>} {(profile.scenarios||[]).map((scenario:any,index:number)=><div className="mt-3" key={index}><h5 className="text-sm text-slate-200">{scenario.name||`${t('Scénario','Scenario')} ${index+1}`}</h5>{scenario.error?<p role="alert" className="mt-2 text-xs text-rose-200">{valueText(scenario.error)}</p>:<><RuntimeSummary runtime={scenario.runtime||scenario} t={t}/><TimedRuns runs={scenario.runs} t={t}/><Values values={[[t('Écart absolu maximal des scores de sortie','Maximum absolute output-score difference'),scenario.logit_max_abs_difference],[t('Écart absolu moyen des scores de sortie','Mean absolute output-score difference'),scenario.logit_mean_abs_difference],[t('Étapes de scores de sortie comparées','Compared logit steps'),scenario.compared_logit_steps],[t('Tokens identiques','Matching tokens'),scenario.token_matches],[t('Tokens comparés','Compared tokens'),scenario.compared_tokens],[t('Séquence de tokens identique','Identical token sequence'),scenario.decoded_token_match],[t('Texte décodé identique','Identical decoded text'),scenario.decoded_text_match],[t('Part de tokens identiques','Token agreement'),scenario.token_agreement],[t('Accélération mesurée ici','Speedup measured here'),scenario.speedup]]}/></>}</div>)}{profile.notes?.length>0&&<ul className="mt-3 space-y-2 text-xs text-slate-400">{profile.notes.map((note:string,index:number)=><li key={index}>{runtimeText(note,t)}</li>)}</ul>}<details className="mt-3 text-xs text-slate-500"><summary className="cursor-pointer">{t('Artefact complet du profilage','Full profile artifact')}</summary><pre className="mt-2 max-h-64 overflow-auto">{JSON.stringify(profile,null,2)}</pre></details></div>}</details>
}
