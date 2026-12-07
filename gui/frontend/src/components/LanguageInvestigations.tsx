import { useEffect, useRef, useState } from 'react'
import type { Locale } from '../content/curriculum'
import * as api from '../services/education'
import type { LanguageRun } from '../services/education'
import { LanguageComputation, TokenStrip } from './LanguageObservations'

type Result = Record<string, any>
type Mode = 'sampling' | 'context' | 'training'
type Pair = { a:Result; b:Result; replay:boolean }
const field='mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'
const button='rounded-lg border border-slate-700 px-3 py-2 text-sm text-slate-100 disabled:opacity-40'
const finite=(value:unknown):value is number=>typeof value==='number'&&Number.isFinite(value)
const encoding=(value:Result)=>value.tokenizer?JSON.stringify(['type','vocab','merges','token_bytes','special_tokens'].map(key=>value.tokenizer[key])):undefined
const settings=(value:Result)=>value.sampling?.settings

/** Metadata is required before attributing differences to the studied variable. */
export function inferenceComparisonWarnings(a:Result,b:Result,mode:Mode):string[] {
  const warnings:string[]=[]
  const equal=(name:string,x:unknown,y:unknown)=>{if(x===undefined||x===null||y===undefined||y===null||JSON.stringify(x)!==JSON.stringify(y))warnings.push(name)}
  equal('tokenizer',encoding(a),encoding(b))
  for(const key of ['device','precision','quantization','attention_backend','padding_protocol'])equal(key,a.runtime?.[key],b.runtime?.[key])
  if(!a.checkpoint_source?.weights_fingerprint||!b.checkpoint_source?.weights_fingerprint)warnings.push('weights_fingerprint')
  if(!finite(settings(a)?.temperature)||!finite(settings(b)?.temperature))warnings.push('sampling')
  if(mode==='training'){
    if(a.checkpoint_source?.selection!=='initial'||b.checkpoint_source?.selection!=='final')warnings.push('initial_final')
    equal('sampling',settings(a),settings(b))
  }else equal('weights_fingerprint',a.checkpoint_source?.weights_fingerprint,b.checkpoint_source?.weights_fingerprint)
  if(mode==='context')equal('sampling',settings(a),settings(b))
  else {equal('prompt',a.prompt,b.prompt);equal('seed',a.seed,b.seed);equal('budget',a.requested_new_tokens,b.requested_new_tokens)}
  return [...new Set(warnings)]
}

export function RecordedSampling({sampling,locale,chosenId}:{sampling:Result;locale:Locale;chosenId?:number}) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  const pct=(value:unknown)=>finite(value)?`${(value*100).toLocaleString(locale,{maximumFractionDigits:2})} %`:'—'
  const rows=(sampling.candidates||[]).slice().sort((a:Result,b:Result)=>b.base_probability-a.base_probability).slice(0,8)
  const chosen=(sampling.candidates||[]).find((row:Result)=>row.token_id===chosenId)
  if(chosen&&!rows.some((row:Result)=>row.token_id===chosenId))rows.push(chosen)
  const hidden=Math.max(0,1-rows.reduce((sum:number,row:Result)=>sum+(finite(row.probability)?row.probability:0),0))
  return <div className="mt-3 text-xs"><p className="mb-2 text-slate-400">{t('Candidats retenus','Retained candidates')}: {sampling.retained_count} / {sampling.vocabulary_size}. {t('Température','Temperature')}: {sampling.settings?.temperature} · top-k: {sampling.settings?.top_k??'—'} · top-p: {sampling.settings?.top_p??'—'}</p><div className="overflow-x-auto"><table className="w-full text-left"><caption className="sr-only">{t('Probabilités réellement calculées avant et après filtrage','Actual probabilities before and after filtering')}</caption><thead className="text-slate-400"><tr>{['Token',t('Modèle','Model'),t('Température','Temperature'),'Top-k',t('Finale','Final'),t('Sélection','Selection')].map(label=><th key={label} className="p-2">{label}</th>)}</tr></thead><tbody>{rows.map((row:Result)=><tr key={row.token_id} className="border-t border-slate-800"><th className="p-2 font-mono font-normal">{JSON.stringify(row.piece??row.text)} · {row.token_id}</th>{['base_probability','temperature_probability','top_k_probability','probability'].map(key=><td key={key} className="p-2 tabular-nums">{pct(row[key])}</td>)}<td className="p-2">{row.retained?t('Retenu','Retained'):row.removed_by==='temperature'?t('Écarté : un autre token est plus probable','Excluded by greedy selection'):`${t('Écarté par','Removed by')} ${row.removed_by||'—'}`}</td></tr>)}</tbody></table></div><p className="mt-2 text-slate-500">{t('Huit candidats au plus et le token tiré sont affichés. Masse de la distribution finale hors de ces lignes','Up to eight candidates and the sampled token are displayed. Final probability mass outside these rows')}: {pct(hidden)}. {t('Une ligne absente peut encore être sélectionnable.','An omitted candidate may still be eligible.')}</p></div>
}

function ResultCard({value,label,run,locale,context}:{value:Result;label:string;run:LanguageRun;locale:Locale;context:boolean}) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  const [node,setNode]=useState<string>()
  const sample=value.observation?.sample||{}
  return <article aria-label={label} className="min-w-0 rounded-xl border border-slate-700 bg-slate-950/60 p-3"><h4 className="font-semibold text-cyan-100">{label}</h4><p className="mt-2 text-xs text-slate-400">{t('Modèle sauvegardé','Saved model')}: {value.checkpoint_source?.selection||t('Non renseigné','Not recorded')} · {t('Mise à jour','Update')} {value.checkpoint_source?.step??'—'}</p><p className="mt-2 text-xs text-slate-400">{t('Texte envoyé','Submitted text')}: <code>{JSON.stringify(value.prompt)}</code></p>{sample.input_ids&&<div className="mt-3"><TokenStrip label={`${label} · ${t('Tokens effectifs','Effective tokens')}`} ids={sample.input_ids} pieces={sample.input_tokens||[]}/></div>}{typeof value.continuation==='string'&&value.generated_ids?.length>0&&<><h5 className="mt-3 text-xs text-slate-400">{t('Continuation calculée','Computed continuation')}</h5><p className="mt-1 whitespace-pre-wrap break-words rounded bg-slate-900 p-2 text-sm">{value.continuation||'∅'}</p></>}{value.sampling&&<RecordedSampling sampling={value.sampling} locale={locale} chosenId={value.generated_ids?.[0]}/>}<details open={context} className="mt-3 text-xs"><summary className="cursor-pointer text-cyan-200">{t('Activations, positions et attention','Activations, positions and attention')}</summary>{value.observation?<LanguageComputation observation={value.observation} replay={true} graph={run.request?.graph} vocabulary={value.tokenizer?.vocab||[]} selectedNode={node} onSelectNode={setNode} t={t}/>:<p className="mt-2 text-slate-500">{t('Ce calcul ne contient pas de capture d’activations.','This calculation has no activation capture.')}</p>}</details>{value.saved_artifact&&<p className="mt-2 break-all text-[10px] text-slate-500">{t('Calcul enregistré','Saved calculation')}: {value.saved_artifact}</p>}</article>
}

export default function LanguageInvestigations({run,chapterId,locale,disabled,onSaved}:{run:LanguageRun;chapterId:string;locale:Locale;disabled:boolean;onSaved:(id:string)=>Promise<void>}) {
  const mode:Mode|undefined=['05','07'].includes(chapterId)?'sampling':['08','09'].includes(chapterId)?'context':chapterId==='13'?'training':undefined
  if(!mode)return null
  return <Investigation key={`${run.id}:${mode}`} mode={mode} run={run} locale={locale} disabled={disabled} onSaved={onSaved}/>
}

function Investigation({mode,run,locale,disabled,onSaved}:{mode:Mode;run:LanguageRun;locale:Locale;disabled:boolean;onSaved:(id:string)=>Promise<void>}) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  const [form,setForm]=useState<Record<string,string>>({})
  const [pair,setPair]=useState<Pair>()
  const [working,setWorking]=useState(false),[error,setError]=useState('')
  const [savedA,setSavedA]=useState(''),[savedB,setSavedB]=useState('')
  const version=useRef(0)
  useEffect(()=>()=>{version.current++},[])
  const change=(key:string,value:string)=>{version.current++;setPair(undefined);setError('');setForm(old=>({...old,[key]:value}))}
  const initial=(run.events||[]).some(event=>event.type==='checkpoint'&&event.role==='initial'&&event.artifact)
  const history=(run.events||[]).filter(event=>event.type==='inference'&&['generate','inspect'].includes(String(event.mode))&&event.artifact)
  const title=mode==='sampling'?t('Comparer deux générations','Compare two generations'):mode==='context'?t('Comparer deux contextes','Compare two contexts'):t('Comparer avant et après l’entraînement','Compare before and after training')
  const help=mode==='sampling'?t('Conserver le modèle, le préfixe, la graine et le budget. Modifier la température, top-k ou top-p entre A et B pour observer le filtrage et les continuations.','Keep the model, prefix, seed and budget fixed. Change temperature, top-k or top-p between A and B to inspect filtering and continuations.'):mode==='context'?t('Comparer deux textes avec le même modèle sauvegardé. Les tokens effectifs, la distribution suivante et les cartes d’attention montrent les calculs de chaque contexte.','Compare two texts with the same saved model. Effective tokens, next-token distributions and attention maps show the calculations for each context.'):t('Le modèle initial sauvegardé contient les poids avant la première mise à jour. Le même préfixe et les mêmes options sont évalués avant et après l’entraînement.','The initial saved model contains weights before the first update. The same prefix and options are evaluated before and after training.')
  const numeric=(key:string,label:string,hint?:string)=><label className="block text-xs text-slate-300">{label}<input type="number" step="any" aria-label={label} className={field} value={form[key]??''} onChange={event=>change(key,event.target.value)}/>{hint&&<span className="mt-1 block text-slate-500">{hint}</span>}</label>
  const text=(key:string,label:string)=><label className="block text-xs text-slate-300">{label}<textarea aria-label={label} className={field} value={form[key]||''} onChange={event=>change(key,event.target.value)}/></label>
  const required=(keys:string[])=>keys.every(key=>form[key]!==undefined&&form[key]!==''&&Number.isFinite(Number(form[key])))
  const temperatures=mode==='sampling'?required(['temperature_a','temperature_b']):mode==='training'?required(['temperature']):true
  const ready=mode==='context'?!!(form.prompt_a||form.prompt_b):temperatures&&required(['max_new_tokens','seed'])
  const cannotRun=disabled||working||mode==='training'&&!initial
  function options(side:'a'|'b'):api.LanguageInspectionOptions {
    const result:api.LanguageInspectionOptions={checkpoint:mode==='training'&&side==='a'?'initial':'final'}
    if(form.device)result.device=form.device as 'cpu'|'cuda'
    const suffix=mode==='sampling'?`_${side}`:''
    for(const key of ['temperature','top_k','top_p'] as const){const value=form[key+suffix];if(value!==undefined&&value!=='')result[key]=Number(value)}
    return result
  }
  async function compute(preview=false){
    const request=++version.current;setWorking(true);setPair(undefined);setError('');let saved=false
    try{
      const calculate=async(side:'a'|'b')=>{const prompt=mode==='context'?form[`prompt_${side}`]||'':form.prompt||'';const selected=options(side)
        const result=mode==='context'||preview?await api.inspectEducationLanguage(run.id,prompt,selected):await api.generateEducationLanguage(run.id,{...selected,prompt,max_new_tokens:Number(form.max_new_tokens),temperature:Number(form[mode==='sampling'?`temperature_${side}`:'temperature']),seed:Number(form.seed)})
        saved=true;return result}
      const a=await calculate('a');if(request!==version.current)return
      const b=await calculate('b');if(request!==version.current)return
      setPair({a,b,replay:false})
    }catch(problem){if(request===version.current)setError(api.educationError(problem))}
    finally{try{if(saved)await onSaved(run.id)}catch(problem){if(request===version.current)setError(api.educationError(problem))}finally{setWorking(false)}}
  }
  async function replay(){const request=++version.current;setWorking(true);setPair(undefined);setError('')
    try{const [a,b]=await Promise.all([api.getEducationArtifact(run.id,savedA),api.getEducationArtifact(run.id,savedB)]);if(request===version.current)setPair({a,b,replay:true})}
    catch(problem){if(request===version.current)setError(api.educationError(problem))}finally{setWorking(false)}}
  const warnings=pair?inferenceComparisonWarnings(pair.a,pair.b,mode):[]
  const warningLabel=(key:string)=>({tokenizer:t('tokenizer','tokenizer'),weights_fingerprint:t('poids sauvegardés','saved weights'),initial_final:t('sélection initiale/finale','initial/final selection'),sampling:t('paramètres de sélection','selection settings'),prompt:t('préfixe','prefix'),seed:t('graine','seed'),budget:t('budget de tokens','token budget'),device:t('périphérique','device'),precision:t('précision','precision'),quantization:t('quantification','quantization'),attention_backend:t('chemin d’attention','attention backend'),padding_protocol:t('protocole de contexte','context protocol')}[key]||key)
  const rawDelta=pair&&!warnings.length&&Array.isArray(pair.a.next_token_probabilities)&&pair.a.next_token_probabilities.length===pair.b.next_token_probabilities?.length?pair.a.next_token_probabilities.map((a:number,id:number)=>({id,a,b:pair.b.next_token_probabilities[id],delta:pair.b.next_token_probabilities[id]-a})).filter((row:Result)=>finite(row.a)&&finite(row.b)).sort((a:Result,b:Result)=>Math.abs(b.delta)-Math.abs(a.delta)).slice(0,8):[]
  const generatedA=pair?.a.generated_ids||[],generatedB=pair?.b.generated_ids||[]
  const firstDifference=pair&&!warnings.length?Array.from({length:Math.max(generatedA.length,generatedB.length)},(_,i)=>i).find(i=>generatedA[i]!==generatedB[i]):undefined
  return <section className="mt-5 space-y-4 rounded-xl border border-cyan-900 p-4" aria-label={title}><h3 className="font-semibold text-cyan-100">{title}</h3><p className="text-sm leading-relaxed text-slate-400">{help}</p>{mode==='training'&&!initial&&<p className="rounded bg-slate-950 p-3 text-xs text-amber-200">{t('Cette tentative ne possède pas de modèle initial sauvegardé. Un nouvel entraînement en conservera un avant sa première mise à jour.','This attempt has no preserved initial checkpoint. A new training run will retain one before its first update.')}</p>}
    <div className="grid gap-3 sm:grid-cols-2">{mode==='context'?<>{text('prompt_a',t('Contexte A','Context A'))}{text('prompt_b',t('Contexte B','Context B'))}</>:<>{text('prompt',t('Début de texte à comparer (facultatif)','Starting text to compare (optional)'))}{numeric('max_new_tokens',t('Budget commun de tokens','Shared token budget'))}{numeric('seed',t('Graine commune de comparaison','Shared comparison seed'))}</>}<label className="block text-xs text-slate-300">{t('Périphérique de comparaison (facultatif)','Comparison device (optional)')}<select aria-label={t('Périphérique de comparaison (facultatif)','Comparison device (optional)')} className={field} value={form.device||''} onChange={event=>change('device',event.target.value)}><option value="">{t('CPU par défaut','CPU default')}</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option></select></label></div>
    {mode==='sampling'?<div className="grid gap-4 sm:grid-cols-2">{(['a','b'] as const).map(side=><fieldset key={side} className="space-y-3 rounded-lg border border-slate-800 p-3"><legend className="px-2 text-sm">{side.toUpperCase()}</legend>{numeric(`temperature_${side}`,`${t('Température','Temperature')} ${side.toUpperCase()}`,t('0 choisit le token le plus probable ; une valeur positive permet le tirage.','0 selects the most likely token; a positive value allows sampling.'))}{numeric(`top_k_${side}`,`Top-k ${side.toUpperCase()} (${t('facultatif','optional')})`,t('Un champ vide conserve tous les candidats à cette étape.','An empty field keeps all candidates at this stage.'))}{numeric(`top_p_${side}`,`Top-p ${side.toUpperCase()} (${t('facultatif','optional')})`,t('Seuil cumulatif entre 0 exclu et 1 inclus, appliqué après top-k.','Cumulative threshold greater than 0 and at most 1, applied after top-k.'))}</fieldset>)}</div>:mode==='training'?numeric('temperature',t('Température commune de comparaison','Shared comparison temperature')):null}
    <div className="flex flex-wrap gap-2">{mode==='sampling'&&<button className={button} disabled={cannotRun||!temperatures} onClick={()=>void compute(true)}>{t('Inspecter les distributions sans tirer','Inspect distributions without sampling')}</button>}<button className={button} disabled={cannotRun||!ready} onClick={()=>void compute()}>{working?t('Calcul en cours…','Computing…'):mode==='context'?t('Inspecter les deux contextes','Inspect both contexts'):mode==='training'?t('Calculer avant et après','Compute before and after'):t('Comparer les générations','Compare generations')}</button></div>
    <details className="text-xs"><summary className="cursor-pointer text-cyan-200">{t('Revoir deux calculs enregistrés','Review two saved calculations')}</summary><p className="my-2 text-slate-400">{t('Les prédictions sont enregistrées avec l’entraînement. Les relire ne lance aucun nouveau calcul.','Inferences are stored with the attempt. Reviewing them does not run the model again.')}</p><div className="grid gap-3 sm:grid-cols-2">{(['a','b'] as const).map(side=><label key={side}>{`${t('Calcul','Calculation')} ${side.toUpperCase()} ${t('enregistré','saved')}`}<select aria-label={`${t('Calcul','Calculation')} ${side.toUpperCase()} ${t('enregistré','saved')}`} className={field} value={side==='a'?savedA:savedB} onChange={event=>{version.current++;setPair(undefined);(side==='a'?setSavedA:setSavedB)(event.target.value)}}><option value="">{t('Choisir…','Choose…')}</option>{history.map((event,index)=><option key={event.artifact} value={event.artifact}>{index+1} · {event.mode} · {event.prompt||'∅'} · {event.artifact?.split('/').pop()?.slice(0,8)}</option>)}</select></label>)}</div><button className={`${button} mt-2`} disabled={working||!savedA||!savedB} onClick={()=>void replay()}>{t('Revoir ces deux calculs','Review these calculations')}</button></details>
    {error&&<p role="alert" className="text-sm text-rose-300">{error}</p>}{pair&&<div className="space-y-3"><p role="status" className="text-xs text-cyan-200">{pair.replay?t('Calculs enregistrés relus sans nouveau calcul de prédiction.','Saved calculations reviewed without new inference.'):t('Deux prédictions calculées et enregistrées.','Two inferences computed and saved.')}</p>{warnings.length>0?<p role="alert" className="rounded border border-amber-800 p-3 text-xs text-amber-200">{t('Comparaison directe indisponible : ces conditions diffèrent ou ne sont pas renseignées','Direct comparison unavailable: these conditions differ or are not recorded')}: {warnings.map(warningLabel).join(', ')}.</p>:<p className="text-xs text-slate-400">{mode==='context'?t("Même modèle sauvegardé et mêmes réglages ; seuls les textes changent.", "Same saved model and settings; only the texts change."):mode==='training'?t("Modèle avant puis après cet entraînement, avec les mêmes réglages.", "Model before and after this training run, using the same settings."):t("Même modèle, texte de départ, graine et budget ; seule la façon de choisir les tokens change.", "Same model, starting text, seed and budget; only token selection changes.")}</p>}{!warnings.length&&Math.max(generatedA.length,generatedB.length)>0&&<p className="text-sm text-slate-200">{firstDifference===undefined?t('Les identifiants générés sont identiques sur ce budget.','Generated IDs are identical over this budget.'):`${t('Premier token différent à la position','First differing token at position')} ${firstDifference+1} · A: ${generatedA[firstDifference]??'EOS/∅'} · B: ${generatedB[firstDifference]??'EOS/∅'}`}</p>}<div className="grid min-w-0 gap-4 xl:grid-cols-2"><ResultCard value={pair.a} label={mode==='training'?t('A · avant entraînement','A · before training'):'A'} run={run} locale={locale} context={mode==='context'}/><ResultCard value={pair.b} label={mode==='training'?t('B · après entraînement','B · after training'):'B'} run={run} locale={locale} context={mode==='context'}/></div>{rawDelta.length>0&&<details className="text-xs"><summary className="cursor-pointer text-cyan-200">{t('Écarts de probabilité brute au prochain token','Raw next-token probability differences')}</summary><p className="my-2 text-slate-400">{t('B moins A, avant température et filtrage.','B minus A, before temperature and filtering.')}</p><ul>{rawDelta.map((row:Result)=><li key={row.id} className="py-1 font-mono">{JSON.stringify(pair.a.tokenizer?.vocab?.[row.id]??row.id)} · {row.delta.toLocaleString(locale,{maximumFractionDigits:6,signDisplay:'always'})}</li>)}</ul></details>}</div>}
  </section>
}
