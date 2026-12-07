import { useRef, useState } from 'react'
import type { Locale } from '../content/curriculum'
import { getLanguageLesson } from '../content/language-lessons'
import type { LanguageGraph } from '../services/education'
import { languageOperationLabels } from '../utils/language-operations'
import { ObservationGuide } from './ChapterTeaching'
import { TokenStrip } from './LanguageObservations'
import { tensorColor } from '../utils/training-tensors'

interface Props {
  chapterId: string
  observation?: Record<string, any>
  result?: Record<string, any>
  graph: LanguageGraph
  locale: Locale
  vocabulary?: string[]
}
type Matrix = (number | null | undefined)[][]
type Pair = [string, unknown]
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const flat = (value: unknown): number[] => Array.isArray(value) ? value.slice(0, 64).flatMap(flat) : finite(value) ? [value] : []
const format = (value: unknown, locale: Locale): string => finite(value) ? new Intl.NumberFormat(locale, { maximumSignificantDigits: 7 }).format(value) : typeof value === 'boolean' ? locale === 'fr' ? value ? 'Oui' : 'Non' : value ? 'Yes' : 'No' : typeof value === 'string' ? value : Array.isArray(value) && value.every(item => finite(item) || typeof item === 'string') ? value.slice(0, 16).map(item => format(item, locale)).join(' · ') : '—'
const control = 'rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200'

function matrix(value: unknown): Matrix | undefined {
  if (!Array.isArray(value) || !value.length) return undefined
  const rows = Array.isArray(value[0]) ? value : [value]
  return rows.slice(0, 32).map(row => Array.isArray(row) ? row.slice(0, 32).map(cell => finite(cell) ? cell : cell === null ? null : undefined) : [])
}
function difference(after: unknown, before: unknown): Matrix | undefined {
  const a = matrix(after), b = matrix(before)
  if (!a || !b || a.length !== b.length || a.some((row, index) => row.length !== b[index].length)) return undefined
  return a.map((row, r) => row.map((value, c) => finite(value) && finite(b[r][c]) ? value - b[r][c]! : undefined))
}

function Measures({ values, locale }: { values: Pair[]; locale: Locale }) {
  const visible = values.filter(([, value]) => value !== undefined && value !== null)
  if (!visible.length) return null
  return <dl className="my-2 flex flex-wrap gap-3">{visible.map(([label, value]) => <div key={label} className="rounded-lg bg-slate-950 px-3 py-2"><dt className="text-[11px] text-slate-400">{label}</dt><dd className="mt-1 font-mono text-sm text-cyan-100">{format(value, locale)}</dd></div>)}</dl>
}

function MapView({ title, values, probability, allowed, selectedRow, onSelectRow, locale }: { title: string; values?: Matrix; probability?: boolean; allowed?: unknown; selectedRow?: number; onSelectRow?: (row: number) => void; locale: Locale }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const [cell, setCell] = useState({ row: 0, column: 0 })
  const anchor = useRef<number>()
  const rows = values?.length || 0, columns = Math.max(0, ...(values || []).map(row => row.length))
  const numbers = flat(values)
  if (anchor.current === undefined && numbers.length) anchor.current = probability ? 1 : Math.max(...numbers.map(Math.abs), 1e-12)
  const row = rows ? Math.min(selectedRow ?? cell.row, rows - 1) : 0
  const column = columns ? Math.min(cell.column, columns - 1) : 0
  const value = values?.[row]?.[column]
  if (!rows || !columns) return null
  const pick = (r: number, c: number) => { setCell({ row: r, column: c }); onSelectRow?.(r) }
  return <figure className="min-w-0 rounded-lg border border-slate-800 bg-slate-950 p-2">
    <figcaption className="mb-1 text-xs font-medium text-slate-200">{title}</figcaption>
    <svg role="img" tabIndex={0} aria-label={`${title} · ${row}, ${column}`} viewBox={`0 0 ${columns * 10} ${rows * 10}`} className="h-40 w-full cursor-crosshair focus-visible:outline focus-visible:outline-cyan-300" preserveAspectRatio="none" onClick={event => {
      const bounds = event.currentTarget.getBoundingClientRect()
      pick(Math.min(rows - 1, Math.max(0, Math.floor((event.clientY - bounds.top) / bounds.height * rows))), Math.min(columns - 1, Math.max(0, Math.floor((event.clientX - bounds.left) / bounds.width * columns))))
    }} onKeyDown={event => {
      const shift = ({ ArrowLeft: [0,-1], ArrowRight: [0,1], ArrowUp: [-1,0], ArrowDown: [1,0] } as Record<string, number[]>)[event.key]
      if (!shift) return
      event.preventDefault(); pick(Math.max(0, Math.min(rows - 1, row + shift[0])), Math.max(0, Math.min(columns - 1, column + shift[1])))
    }}>
      {values!.flatMap((line, r) => line.map((value, c) => <rect key={`${r}:${c}`} x={c * 10} y={r * 10} width="10" height="10" fill={Array.isArray(allowed) && allowed[r]?.[c] === false ? '#020617' : tensorColor(value, anchor.current)}/>))}
      <rect x={column * 10 + .5} y={row * 10 + .5} width="9" height="9" fill="none" stroke="#ffffff" strokeWidth="1"/>
    </svg>
    <p className="mt-1 text-[11px] text-slate-400">[{row}, {column}] : <output className="font-mono text-slate-100">{format(value, locale)}</output> · {probability ? t('Probabilités de 0 à 1', 'Probabilities from 0 to 1') : t('Orange − · cyan + · référence fixe', 'Orange − · cyan + · fixed reference')} · {t('petites valeurs rendues plus visibles', 'logarithmic contrast')}</p>
  </figure>
}

function Bars({ title, rows, locale, probability=false }: { title: string; rows: { label: string; value: number }[]; locale: Locale; probability?:boolean }) {
  if (!rows.length) return null
  const peak = probability?1:Math.max(...rows.map(row => Math.abs(row.value)), 1e-12)
  return <figure className="my-3"><figcaption className="mb-2 text-sm text-slate-200">{title}</figcaption>{rows.slice(0, 32).map((row, index) => <div key={index} className="mb-1 flex items-center gap-2 text-xs"><span className="w-40 truncate text-slate-400" title={row.label}>{row.label}</span><div className="h-2 flex-1 rounded bg-slate-800"><div className="h-full rounded bg-cyan-400" style={{ width: `${Math.min(100, Math.abs(row.value) / peak * 100)}%` }}/></div><output className="w-24 text-right font-mono text-slate-200">{probability?`${format(row.value*100,locale)}%`:format(row.value, locale)}</output></div>)}</figure>
}

/** Focused views of persisted values. Missing captures never become synthetic measurements. */
export default function LessonMechanismObservation({ chapterId, observation, result, graph, locale, vocabulary = [] }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const chapter = Number(chapterId)
  const operationLabels: Record<string, string> = languageOperationLabels(t)
  const layers: Record<string, any>[] = Array.isArray(observation?.layers) ? observation!.layers : []
  const kinds: Record<number, string[]> = { 6:['embedding'], 8:['attention_scores','causal_mask','softmax','attention_mix'], 9:['softmax','positions','split_heads','merge_heads'], 10:['layer_norm','add'], 15:['layer_norm','rms_norm','multiply'], 16:['rope'], 17:['repeat_kv'], 18:['causal_mask'], 21:['top_k','expert_bank'], 22:['top_k','expert_bank'], 23:['delta_rule','causal_conv'], 24:['delta_rule','softmax'], 25:['latent_expand'], 27:['embedding','multiply','add'], 28:['add','multiply'], 29:['ngram_lookup'], 30:['selected_attention','block_indexer'], 31:['linear'], 32:['mtp'] }
  const focus = kinds[chapter] || getLanguageLesson(chapterId).observationKinds
  const candidates = layers.filter(layer => focus.includes(layer.kind))
  const [selectedId, setSelectedId] = useState('')
  const [head, setHead] = useState(0)
  const [position, setPosition] = useState(0)
  const layer = candidates.find(item => (item.node_id || item.id) === selectedId) || candidates[0]
  const id = String(layer?.node_id || layer?.id || '')
  const values = layer?.activations
  const headed = layer?.kind !== 'expert_bank' && Array.isArray(values?.[0]?.[0])
  const heads = headed ? values.length : 1
  const actualHead = Math.max(0, Math.min(head, heads - 1))
  const display = matrix(headed ? values[actualHead] : values)
  const byId = new Map(layers.map(item => [item.node_id || item.id, item]))
  const inputMask = layer?.kind === 'causal_mask' ? layer : byId.get(layer?.inputs?.input)
  const inputIds: number[] = observation?.sample?.input_ids || observation?.sample?.inputs || []
  const pieces: string[] = observation?.sample?.input_tokens || observation?.sample?.pieces || []
  const tokenCount = Math.min(inputIds.length, display?.length || inputIds.length, 32)
  const actualPosition = Math.max(0, Math.min(position, tokenCount - 1))
  const name = (item: Record<string, any>) => `${graph.nodes.findIndex(node => node.id === (item.node_id || item.id)) + 1}. ${operationLabels[item.kind] || item.kind}`
  const metrics = (fields: [string, string, string][], source = layer || {}) => <Measures locale={locale} values={fields.map(([key, fr, en]) => [t(fr,en), source[key]])}/>
  const metadata = { ...layer, ...layer?.metadata, ...layer?.advanced }
  const binary = layer?.kind === 'add' || layer?.kind === 'multiply'
  const post = { ...observation, ...observation?.post_training }

  if (chapter >= 38 && chapter <= 42) return <section className="rounded-xl border border-slate-800 p-3">
    <Measures locale={locale} values={chapter === 39 ? [[t('Paramètres appris','Learned parameters'), result?.trainable_parameters], [t('Nombre total de paramètres','Total parameter count'), result?.total_parameter_count], [t('Mémoire du modèle (octets)','Model memory (bytes)'), result?.model_state_bytes], [t('Poids 4 bits, octets','Four-bit weight bytes'), result?.packed_four_bit_weight_bytes], [t('Poids de la base inchangés','Base weights unchanged'), result?.frozen_state_unchanged]] : chapter === 40 ? [[t('Marge de préférence','Preference margin'), post.preference_margin], [t('Poids de la référence inchangés','Reference weights unchanged'), result?.reference_state_unchanged]] : chapter === 41 ? [[t('Récompense moyenne','Mean reward'), post.reward_mean], [t('Groupes à avantage nul','Zero-advantage groups'), post.zero_advantage_groups], [t('Divergence estimée','Estimated divergence'), post.kl_estimate], [t('Poids de la référence inchangés','Reference weights unchanged'), result?.reference_state_unchanged]] : chapter === 42 ? [[t('Entropie croisée','Cross-entropy'), post.hard_ce], [t('Écart au professeur','Teacher divergence'), post.teacher_kl], [t('Poids du professeur inchangés','Teacher weights unchanged'), result?.teacher_state_unchanged]] : [[t('Perte sur les réponses','Response loss'), post.hard_ce], [t('Paramètres appris','Learned parameters'), result?.trainable_parameters]]}/>
    {chapter === 40 && Array.isArray(post.pairs) && <table className="mt-3 w-full text-left text-xs"><thead className="text-slate-400"><tr><th>{t('Paire','Pair')}</th><th>{t('Réponse préférée, log-probabilité','Preferred answer, log probability')}</th><th>{t('Réponse rejetée, log-probabilité','Rejected answer, log probability')}</th></tr></thead><tbody>{post.pairs.slice(0,8).map((pair: any,index: number) => <tr key={index}><td className="py-2">{index + 1}</td><td>{format(pair.chosen_log_probability,locale)}</td><td>{format(pair.rejected_log_probability,locale)}</td></tr>)}</tbody></table>}
    {chapter === 41 && Array.isArray(post.groups) && post.groups.length > 0 && <><p className="mt-3 text-xs text-slate-400">{post.groups[0].prompt} · {t('Réponse attendue','Expected answer')} : {post.groups[0].expected_answer}</p><table className="mt-2 w-full text-left text-xs"><thead className="text-slate-400"><tr><th>{t('Réponse calculée','Computed answer')}</th><th>{t('Récompense','Reward')}</th><th>{t('Avantage','Advantage')}</th></tr></thead><tbody>{post.groups[0].samples?.slice(0,8).map((sample:any,index:number) => <tr key={index}><td className="py-2">{sample.response}</td><td>{format(sample.reward,locale)}</td><td>{format(sample.advantage,locale)}</td></tr>)}</tbody></table></>}
    {result?.evaluation && <div className="mt-3 grid grid-cols-3 gap-2">{Object.entries(result.evaluation).map(([split, value]) => { const row = value as Record<string, unknown>; return <div key={split} className="rounded bg-slate-950 p-2 text-xs"><p className="text-slate-400">{split === 'train' ? t('Entraînement','Training') : split === 'validation' ? 'Validation' : 'Test'}</p><p className="mt-1">{t('Perte','Loss')} : {format(row.loss,locale)}</p>{row.verified_reward_mean !== undefined && <p>{t('Récompense','Reward')} : {format(row.verified_reward_mean,locale)}</p>}{row.preference_accuracy !== undefined && <p>{t('Préférences correctes','Correct preferences')} : {format(row.preference_accuracy,locale)}</p>}</div> })}</div>}
    {!observation && !result && <p className="text-sm text-slate-400">{t('Les mesures apparaîtront pendant l’adaptation.','Measurements will appear during adaptation.')}</p>}
    <ObservationGuide chapterId={chapterId} place="mechanism" locale={locale}/>
  </section>

  if (chapter === 11) return <section className="rounded-xl border border-slate-800 p-3"><Bars title={t('Taille globale des gradients par couche','Overall gradient size by layer')} rows={layers.flatMap(item => finite(item.gradient_norm) ? [{ label:name(item), value:item.gradient_norm }] : [])} locale={locale}/>{!layers.some(item => finite(item.gradient_norm)) && <p className="text-sm text-slate-400">{t('Choisir une capture d’entraînement pour lire les gradients.','Choose a training capture to read gradients.')}</p>}<ObservationGuide chapterId={chapterId} place="mechanism" locale={locale}/></section>

  if (chapter === 26) {
    const nodes = new Map(graph.nodes.map(node => [node.id,node]))
    const producer = (id: string) => { const seen = new Set<string>(); let current = id; while (['rope','split_heads','repeat_kv'].includes(nodes.get(current)?.kind || '') && !seen.has(current)) { seen.add(current); const edge = graph.edges.find(edge => edge.target === current && (!edge.targetHandle || edge.targetHandle === 'input')); if (!edge) break; current = edge.source } return current }
    const consumers = new Map<string,string[]>()
    graph.edges.filter(edge => nodes.get(edge.target)?.kind === 'attention_scores' && edge.targetHandle === 'k' || nodes.get(edge.target)?.kind === 'attention_mix' && edge.targetHandle === 'v').forEach(edge => { const source = producer(edge.source); consumers.set(source,[...(consumers.get(source)||[]), edge.target]) })
    return <section className="rounded-xl border border-slate-800 p-3"><h3 className="text-sm font-semibold">{t('Producteurs K/V et couches qui les lisent','K/V producers and their readers')}</h3><ul className="mt-3 space-y-2 text-xs text-slate-300">{[...consumers].map(([source,targets]) => <li key={source} className="rounded bg-slate-950 px-3 py-2">{t('Projection','Projection')} {graph.nodes.findIndex(node=>node.id===source)+1} → {targets.map(target=>`${t('opération','operation')} ${graph.nodes.findIndex(node=>node.id===target)+1}`).join(' · ')}</li>)}</ul>{!consumers.size && <p className="mt-2 text-xs text-slate-400">{t('Relier les producteurs K/V aux opérations d’attention pour afficher le partage.','Connect K/V producers to attention operations to display sharing.')}</p>}<ObservationGuide chapterId={chapterId} place="mechanism" locale={locale}/></section>
  }

  if (!layer) {
    const sample=observation?.sample||{}
    const all=sample.probabilities||[]
    const rows=Array.isArray(all[0])?all:[all]
    const active=Array.isArray(sample.loss_mask)?sample.loss_mask.reduce((last:number,value:boolean,index:number)=>value?index:last,-1):-1
    const probabilities=rows[Math.min(rows.length-1,active>=0?active:Math.max(0,inputIds.reduce((last,id,index)=>id>0?index:last,-1)))]||[]
    const ranked=probabilities.flatMap((probability:unknown,id:number)=>finite(probability)?[{id,probability}]:[]).sort((a:{probability:number},b:{probability:number})=>b.probability-a.probability).slice(0,8)
    const size=sample.probability_shape?.slice(-1)[0]||probabilities.length
    if(!ranked.length)return <p className="text-sm text-slate-400">{t('Les observations apparaissent après un calcul.','Observations appear after a computation.')}</p>
    return <section className="space-y-3"><TokenStrip ids={inputIds} pieces={pieces} label={t('Contexte du calcul','Computation context')}/><Bars probability title={t('Probabilités du prochain token','Next-token probabilities')} rows={ranked.map((item:{id:number;probability:number})=>({label:vocabulary[item.id]??`#${item.id}`,value:item.probability}))} locale={locale}/>{size>probabilities.length&&<p className="text-xs text-slate-400">{t('Classement dans l’extrait capturé','Ranking within the captured excerpt')} : {probabilities.length} / {size} {t('tokens du vocabulaire.','vocabulary tokens.')}</p>}<ObservationGuide chapterId={chapterId} place="mechanism" locale={locale}/></section>
  }
  return <section className="rounded-xl border border-slate-800 p-3">
    <div className="mb-3 flex items-center gap-3">{candidates.length > 1 ? <label className="flex-1 text-xs text-slate-300">{t('Opération observée','Observed operation')}<select aria-label={t('Opération observée','Observed operation')} className={`${control} ml-2 max-w-full`} value={id} onChange={event => setSelectedId(event.target.value)}>{candidates.map(item => <option key={item.node_id || item.id} value={item.node_id || item.id}>{name(item)}</option>)}</select></label> : <h3 className="text-sm font-semibold">{operationLabels[layer.kind] || layer.kind}</h3>}{heads > 1 && <label className="text-xs text-slate-300">{t('Tête','Head')}<select aria-label={t('Tête observée','Observed head')} value={actualHead} onChange={event => setHead(Number(event.target.value))} className={`${control} ml-2`}>{Array.from({length:heads},(_,index)=><option key={index} value={index}>{index+1}</option>)}</select></label>}</div>
    {[6,8,9,18,23,24].includes(chapter) && tokenCount > 0 && <div className="mb-2 flex flex-wrap gap-1" aria-label={t('Tokens du contexte','Context tokens')}>{inputIds.slice(0,tokenCount).map((token,index)=><button key={index} className={`${control} ${actualPosition===index?'border-cyan-400 text-cyan-100':''}`} aria-pressed={actualPosition===index} onClick={()=>setPosition(index)}>{pieces[index] ?? vocabulary[token] ?? `#${token}`}</button>)}</div>}
    {chapter === 6 ? <MapView key={`${id}:embedding`} title={`${t('Vecteurs des tokens','Token vectors')} · ${pieces[actualPosition] ?? vocabulary[inputIds[actualPosition]] ?? ''}`} values={display} selectedRow={actualPosition} onSelectRow={setPosition} locale={locale}/> : [8,9,18].includes(chapter) ? <MapView key={`${id}:attention:${actualHead}`} title={layer.kind==='softmax'?t('Poids d’attention','Attention weights'):layer.kind==='causal_mask'?t('Scores après masque causal','Scores after causal mask'):t('Valeurs de l’attention','Attention values')} values={display} probability={layer.kind==='softmax'} allowed={inputMask?.allowed} selectedRow={actualPosition} onSelectRow={setPosition} locale={locale}/> : chapter === 31 ? <>
      <Measures locale={locale} values={[[t('Taille globale du gradient (norme)','Overall gradient size (norm)'),layer.gradient_norm], [t('Durée de l’entraînement (s)','Training duration (s)'),result?.elapsed_seconds], [t('Optimiseur','Optimizer'),result?.training?.optimizer]]}/>
      <div className="grid grid-cols-2 gap-3"><MapView key={`${id}:grad`} title={t('Gradient de la matrice','Matrix gradient')} values={matrix(layer.weight_gradients)} locale={locale}/><MapView key={`${id}:update`} title={t('Correction réellement appliquée','Actual applied update')} values={difference(layer.weights_after,layer.weights_before)} locale={locale}/></div>
    </> : chapter === 16 ? <div className="grid grid-cols-2 gap-3"><MapView key={`${id}:angles`} title={t('Angles par position','Angles by position')} values={matrix(layer.angles)} locale={locale}/><MapView key={`${id}:rotated`} title={t('Valeurs après rotation','Values after rotation')} values={display} locale={locale}/></div> : [15,27,28].includes(chapter) ? <div className={`grid ${binary ? 'grid-cols-3' : 'grid-cols-2'} gap-3`}><MapView key={`${id}:input-a`} title={binary ? t('Branche A','Branch A') : t('Entrée de la transformation','Transformation input')} values={matrix(layer.input_a || byId.get(layer.inputs?.input)?.activations)} locale={locale}/>{binary && <MapView key={`${id}:input-b`} title={t('Branche B','Branch B')} values={matrix(layer.input_b)} locale={locale}/>}<MapView key={`${id}:output`} title={t('Sortie de la transformation','Transformation output')} values={display} locale={locale}/></div> : layer.kind === 'expert_bank' ? null : <MapView key={`${id}:values:${actualHead}`} title={layer.kind === 'top_k' ? t('Poids de routage par token','Routing weights by token') : t('Valeurs calculées','Computed values')} probability={layer.kind === 'top_k'} values={display} selectedRow={[23,24].includes(chapter) ? actualPosition : undefined} onSelectRow={[23,24].includes(chapter) ? setPosition : undefined} locale={locale}/>}
    {[15,27,28].includes(chapter) && metrics([['input_rms','RMS avant normalisation','RMS before normalization'],['normalized_rms','RMS normalisé','Normalized RMS'],['input_a_rms','RMS branche A','Branch A RMS'],['input_b_rms','RMS branche B','Branch B RMS']])}
    {chapter === 17 && metrics([['kv_heads','Têtes K/V','K/V heads'],['query_heads','Têtes de requêtes','Query heads'],['repeats','Répétitions','Repetitions'],['unreplicated_bytes','Octets avant répétition','Bytes before repetition'],['repeated_bytes','Octets après répétition','Bytes after repetition']])}
    {[21,22].includes(chapter) && <><Bars title={t('Affectations par expert','Assignments per expert')} rows={(Array.isArray(metadata.selected_counts || metadata.executed_tokens_per_expert)?metadata.selected_counts || metadata.executed_tokens_per_expert:[]).flatMap((value:any,index:number)=>finite(value)?[{label:`${t('Expert','Expert')} ${index+1}`,value}]:[])} locale={locale}/>{metrics([['top_k','Experts retenus','Selected experts'],['executed_assignments','Affectations exécutées','Executed assignments'],['balance_loss','Perte d’équilibrage','Balance loss'],['z_loss','Perte z','Z loss']],metadata)}</>}
    {[23,24].includes(chapter) && metrics([['state_shape','Dimensions de l’état','State dimensions'],['state_norm','Norme de l’état','State norm'],['state_bytes','Octets de l’état','State bytes'],['mean_write_gate','Écriture moyenne','Mean write gate'],['mean_decay','Rétention moyenne','Mean retention']],metadata)}
    {chapter === 25 && <Measures locale={locale} values={[[t('Dimensions calculées','Computed dimensions'),layer.activation_shape], [t('Largeur latente','Latent width'),layer.params?.in_features], [t('Largeur développée','Expanded width'),layer.params?.out_features], [t('Octets K/V','K/V bytes'),metadata.kv_bytes]]}/>}
    {chapter === 29 && <><Measures locale={locale} values={[[t('Ordre du motif','Pattern order'),metadata.order], [t('Cases de la table','Table buckets'),metadata.buckets]]}/><div className="mt-2 flex flex-wrap gap-1">{flat(Array.isArray(metadata.bucket_ids?.[0]) ? metadata.bucket_ids[0] : metadata.bucket_ids).slice(0,32).map((bucket,index)=><span key={index} className="rounded bg-slate-950 px-2 py-1 text-xs text-cyan-100">{pieces[index] ?? index} → {bucket}</span>)}</div></>}
    {chapter === 30 && <>{metrics([['executed_query_key_pairs','Paires Q/K exécutées','Executed Q/K pairs'],['dense_causal_query_key_pairs','Paires causales denses','Dense causal pairs'],['index_cross_entropy','Perte de l’indexeur','Indexer loss'],['index_loss_weight','Coefficient de l’indexeur','Indexer coefficient']],metadata)}<div className="mt-2 flex flex-wrap gap-2">{(Array.isArray(metadata.selected_blocks)?metadata.selected_blocks[0]||[]:[]).slice(0,16).map((blocks:any,index:number)=><p key={index} className="rounded bg-slate-950 px-2 py-1 text-xs text-slate-300">{t('Position','Position')} {index} → {flat(blocks).join(', ')}</p>)}</div></>}
    {chapter === 32 && <Bars title={t('Perte par horizon auxiliaire','Loss by auxiliary horizon')} rows={(Array.isArray(metadata.losses)?metadata.losses:[]).flatMap((value:any,index:number)=>finite(value?.loss)?[{label:`t + ${value.horizon??index+2}`,value:value.loss}]:finite(value)?[{label:`t + ${metadata.horizons?.[index]??index+2}`,value}]:[])} locale={locale}/>}
    <p className="mt-2 text-[10px] text-slate-500">{t('Cartes : premier exemple. Métriques : calcul enregistré. Aperçu limité à 32 valeurs par axe.','Maps: first example. Metrics: recorded computation. Preview limited to 32 values per axis.')}{Array.isArray(layer.activation_shape)&&` · [${layer.activation_shape.join(' × ')}]`}</p>
    <ObservationGuide chapterId={chapterId} place="mechanism" locale={locale}/>
  </section>
}
