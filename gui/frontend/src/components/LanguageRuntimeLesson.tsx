import { ExperimentReadout } from './ChapterActivityGuide'
import { useEffect, useRef, useState, type SetStateAction } from 'react'
import { CHAPTERS, type Locale } from '../content/curriculum'
import * as api from '../services/education'
import type { LanguageRun, LanguageRuntimeOptions } from '../services/education'
import { ChapterStep, chapterJourneySteps } from './ChapterJourney'
import { ObservationGuide, TechniqueOptions } from './ChapterTeaching'
import { useChapterState } from './useChapterState'

type Props = { chapterId: string; run?: LanguageRun; runs: LanguageRun[]; locale: Locale; onError: (message: string) => void }
type Report = Record<string, any>
type Translate = (fr: string, en: string) => string
interface SavedRuntimeView {
  modelId: string
  prompt: string
  budget: string
  draftTokens: string
  draftId: string
  device: 'cpu' | 'cuda'
  precision: LanguageRuntimeOptions['precision']
  quantization: LanguageRuntimeOptions['quantization']
  attention: LanguageRuntimeOptions['attention_backend']
  artifact?: {runId:string;path:string} | null
  reports?: {runId:string;path:string}[]
}
const field = 'mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 disabled:opacity-50'
const button = 'rounded-lg border border-cyan-700 bg-cyan-950 px-4 py-2 text-sm text-cyan-100 hover:border-cyan-400 disabled:opacity-40'
const hasCheckpoint = (run?: LanguageRun) => !!run && (run.family === 'language' || !run.family && (run.result?.family === 'language' || run.request?.graph?.nodes.some(node => node.kind === 'tokens'))) && !['queued', 'starting', 'running', 'stopping'].includes(run.status) && !!(run.result?.checkpoint || run.events?.some(event => event.type === 'checkpoint' && event.artifact))
const number = (value: unknown, locale: Locale, digits = 2) => typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString(locale, { maximumFractionDigits: digits }) : '—'
const milliseconds = (value: unknown, locale: Locale) => typeof value === 'number' && Number.isFinite(value) ? `${number(value * 1000, locale)} ms` : '—'
const bytes = (value: unknown, locale: Locale) => typeof value === 'number' && Number.isFinite(value) ? `${number(value / 1024, locale, 1)} KiB` : '—'

function MetricTable({ rows, columns }: { rows: { label: string; values: (string | number)[] }[]; columns: string[] }) {
  return <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr className="border-b border-slate-700 text-cyan-100"><th scope="col" className="py-2 pr-4 font-normal"/>{columns.map((column, index) => <th scope="col" key={index} className="px-3 py-2 font-medium">{column}</th>)}</tr></thead><tbody>{rows.map(row => <tr key={row.label} className="border-b border-slate-800/80"><th scope="row" className="py-2 pr-4 font-normal text-slate-400">{row.label}</th>{row.values.map((value, index) => <td key={index} className="px-3 py-2 font-mono text-slate-100">{value}</td>)}</tr>)}</tbody></table></div>
}

function ProfileResult({ report, cacheLesson, locale }: { report: Report; cacheLesson: boolean; locale: Locale }) {
  const t: Translate = (fr, en) => locale === 'fr' ? fr : en
  const scenarios: Report[] = Array.isArray(report.scenarios) ? report.scenarios : []
  const reference = scenarios.find(scenario => scenario.name === (cacheLesson ? 'without_cache' : 'float32_reference')) || report.baseline
  const variant = scenarios.find(scenario => scenario.name === (cacheLesson ? 'with_cache' : 'selected_runtime'))
  const columns = cacheLesson ? [t('Sans cache', 'Without cache'), t('Avec cache', 'With cache')] : [t('Référence float32', 'Float32 reference'), t('Configuration choisie', 'Selected configuration')]
  const entries: (Report | undefined)[] = [reference, variant]
  const cell = (get: (scenario: Report, runtime: Report) => string | number) => entries.map(scenario => !scenario || scenario.error ? '—' : get(scenario, scenario.runtime || {}))
  const rows = [
    { label: t('Périphérique utilisé', 'Device used'), values: cell((_, runtime) => String(runtime.device || '—').toUpperCase()) },
    { label: t('Durée de génération', 'Generation duration'), values: cell((_, runtime) => milliseconds(runtime.timings?.total_seconds, locale)) },
    { label: t('Tokens générés', 'Generated tokens'), values: cell(scenario => Array.isArray(scenario.generated_ids) ? scenario.generated_ids.length : '—') },
    { label: t('Tokens par seconde', 'Tokens per second'), values: cell((_, runtime) => number(runtime.timings?.tokens_per_second, locale)) },
    { label: t('Lecture du texte de départ', 'Reading the starting text'), values: cell((_, runtime) => milliseconds(runtime.timings?.prefill_seconds, locale)) },
    { label: t('Production de la suite', 'Producing the continuation'), values: cell((_, runtime) => milliseconds(runtime.timings?.decode_seconds, locale)) },
  ]
  if (cacheLesson) rows.push(
    { label: t('Cache réellement utilisé', 'Cache actually used'), values: cell((_, runtime) => runtime.cache?.enabled === true ? t('Oui', 'Yes') : runtime.cache?.enabled === false ? t('Non', 'No') : '—') },
    { label: t('Mémoire du cache', 'Cache memory'), values: cell((_, runtime) => bytes(runtime.cache?.actual_bytes, locale)) },
    { label: t('Positions conservées', 'Retained positions'), values: cell((_, runtime) => number(runtime.cache?.positions, locale, 0)) },
    { label: t('Calculs du texte de départ / de la suite', 'Starting-text / continuation computations'), values: cell((_, runtime) => `${number(runtime.cache?.prefill_calls, locale, 0)} / ${number(runtime.cache?.decode_calls, locale, 0)}`) },
    { label: t('Reconstructions de la fenêtre', 'Window rebuilds'), values: cell((_, runtime) => number(runtime.cache?.rebuilds, locale, 0)) },
  )
  else rows.push(
    { label: t('Précision', 'Precision'), values: cell((_, runtime) => runtime.precision || '—') },
    { label: t('Quantification', 'Quantization'), values: cell((_, runtime) => runtime.quantization === 'none' ? t('Aucune', 'None') : runtime.quantization || '—') },
    { label: t('Calcul de l’attention', 'Attention computation'), values: cell((_, runtime) => runtime.attention_backend === 'manual' ? t('Calcul détaillé', 'Detailed computation') : runtime.attention_backend || '—') },
    { label: t('Mémoire des paramètres', 'Parameter memory'), values: cell((_, runtime) => bytes(runtime.parameter_bytes, locale)) },
    { label: t('Couches linéaires quantifiées', 'Quantized linear layers'), values: cell((_, runtime) => number(runtime.quantized_linear_count, locale, 0)) },
  )
  rows.push({ label: t('Pic de mémoire observé', 'Observed memory peak'), values: cell((_, runtime) => bytes(runtime.memory?.peak_bytes, locale)) })
  return <div className="mt-5 space-y-4" aria-live="polite">
    <h3 className="font-semibold text-cyan-100">{t('Comparaison mesurée', 'Measured comparison')}</h3>
    <MetricTable rows={rows} columns={columns}/>
    <ObservationGuide chapterId={cacheLesson?'19':'20'} place="runtime" locale={locale}/>
    {entries.map((scenario, index) => scenario?.error && <p key={index} role="alert" className="rounded-lg border border-rose-900 bg-rose-950/30 p-3 text-sm text-rose-200"><strong>{columns[index]} · </strong>{api.educationError({ message: scenario.error.message || String(scenario.error) })}</p>)}
    {variant && !variant.error && <div className="rounded-lg bg-slate-950 p-3 text-sm text-slate-300">
      <p>{variant.decoded_token_match === true ? t('Les deux configurations ont produit exactement les mêmes tokens.', 'Both configurations produced exactly the same tokens.') : t('Les tokens générés diffèrent entre les deux configurations.', 'The generated tokens differ between the two configurations.')}</p>
      <p className="mt-1 text-xs text-slate-400">{t('Écart maximal des scores de sortie sur les mêmes préfixes : ', 'Maximum output-score difference on the same prefixes: ')}<span className="font-mono text-slate-200">{number(variant.logit_max_abs_difference, locale, 7)}</span> · {number(variant.token_matches, locale, 0)} / {number(variant.compared_tokens, locale, 0)} {t('tokens identiques', 'matching tokens')}</p>
    </div>}
    <div className="grid grid-cols-2 gap-3">{entries.map((scenario, index) => scenario && !scenario.error && <div key={index} className="rounded-lg border border-slate-800 bg-slate-950 p-3"><h4 className="text-xs text-cyan-200">{columns[index]} · {t('texte généré', 'generated text')}</h4><p className="mt-2 whitespace-pre-wrap break-words text-sm text-slate-200">{scenario.continuation || t('(Aucun texte décodable.)', '(No decodable text.)')}</p></div>)}</div>
    <p className="text-xs leading-relaxed text-slate-400">{t('Même préfixe et même budget, choix du token le plus probable, graine 42. Les durées excluent le chargement et la collecte des mesures, mais incluent le démarrage des opérations de calcul ; un seul essai ne démontre pas une accélération reproductible.', 'Same prefix and budget, choosing the most likely token, seed 42. Durations exclude loading and measurement collection but include computation startup; a single trial does not demonstrate a reproducible speedup.')}{report.environment?.device === 'cpu' && <> {t('Le pic mémoire CPU couvre toute la vie du processus, pas chaque scénario isolé.', 'CPU peak memory covers the process lifetime, not each isolated scenario.')}</>}{cacheLesson && <> {t('Quand le contexte est plein, la fenêtre est reconstruite.', 'When the context is full, the window is rebuilt.')}</>}</p>
    {entries.some(scenario => scenario?.runtime?.cache?.reason) && <p className="text-xs text-amber-200">{entries.filter(scenario => scenario?.runtime?.cache?.reason).map(scenario => api.educationError({ message: scenario!.runtime.cache.reason })).join(' · ')}</p>}
    {report.saved_artifact && <p className="text-xs text-slate-500">{t('Résultat enregistré avec le modèle.', 'Result saved with the model.')}</p>}
  </div>
}

function SpeculationResult({ report, run, locale }: { report: Report; run: LanguageRun; locale: Locale }) {
  const t: Translate = (fr, en) => locale === 'fr' ? fr : en
  const rounds: Report[] = Array.isArray(report.rounds) ? report.rounds : []
  const vocabulary: unknown[] = Array.isArray(run.result?.tokenizer?.vocab) ? run.result!.tokenizer.vocab : []
  const piece = (id: number) => typeof vocabulary[id] === 'string' ? String(vocabulary[id]).replace(/\n/g, '↵').replace(/ /g, '␣') : `#${id}`
  return <div className="mt-5 space-y-4" aria-live="polite">
    <h3 className="font-semibold text-cyan-100">{t('Propositions et vérification', 'Proposals and verification')}</h3>
    <p className={`rounded-lg border p-3 text-sm ${report.exactness?.passed === true ? 'border-emerald-900 bg-emerald-950/30 text-emerald-200' : 'border-rose-900 bg-rose-950/30 text-rose-200'}`} role={report.exactness?.passed === true ? 'status' : 'alert'}>{report.exactness?.passed === true ? t('Résultat vérifié : les tokens sont identiques à une génération indépendante du modèle cible.', 'Verified result: the tokens match an independent generation by the target model.') : t('La vérification indépendante n’a pas confirmé une séquence identique au modèle cible.', 'The independent check did not confirm a sequence identical to the target model.')}</p>
    <p className="whitespace-pre-wrap break-words rounded-lg bg-slate-950 p-3 text-sm text-slate-100">{report.continuation || t('(Aucun texte décodable.)', '(No decodable text.)')}</p>
    <dl className="grid grid-cols-4 gap-3">{[
      [t('Propositions', 'Proposals'), number(report.proposed, locale, 0)],
      [t('Acceptées', 'Accepted'), number(report.accepted, locale, 0)],
      [t('Rejetées', 'Rejected'), number(report.rejected, locale, 0)],
      [t('Non vérifiées', 'Unverified'), number(report.discarded, locale, 0)],
    ].map(([label, value]) => <div key={label} className="rounded-lg border border-slate-800 p-3"><dt className="text-xs text-slate-400">{label}</dt><dd className="mt-1 font-mono text-lg text-cyan-100">{value}</dd></div>)}</dl>
    <p className="text-xs text-slate-400">{t('Après le premier rejet, la cible émet son propre token. Les propositions restantes du tour ne sont pas vérifiées.', 'After the first rejection, the target emits its own token. The remaining proposals in the round are not verified.')}</p>
    <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead><tr className="border-b border-slate-700 text-cyan-100"><th className="py-2 pr-3">{t('Tour', 'Round')}</th><th className="px-3 py-2">{t('Brouillon', 'Draft')}</th><th className="px-3 py-2">{t('Tokens émis par la cible', 'Tokens emitted by the target')}</th><th className="px-3 py-2">{t('Vérification', 'Verification')}</th></tr></thead><tbody>{rounds.map((round, index) => <tr key={index} className="border-b border-slate-800"><th scope="row" className="py-3 pr-3 font-normal text-slate-400">{index + 1}</th><td className="px-3 py-3"><div className="flex flex-wrap gap-1">{(round.proposed_ids || []).map((id: number, position: number) => <span key={position} title={`#${id} · ${position < round.accepted ? t('accepté', 'accepted') : round.rejected && position === round.accepted ? t('rejeté', 'rejected') : t('non vérifié', 'unverified')}`} className={`rounded border px-2 py-1 font-mono text-xs ${position < round.accepted ? 'border-emerald-800 bg-emerald-950 text-emerald-200' : round.rejected && position === round.accepted ? 'border-rose-800 bg-rose-950 text-rose-200' : 'border-slate-700 text-slate-500'}`}>{piece(id)}</span>)}</div></td><td className="px-3 py-3"><div className="flex flex-wrap gap-1">{(round.emitted_ids || []).map((id: number, position: number) => <span key={position} title={`#${id}`} className="rounded border border-cyan-900 bg-cyan-950/40 px-2 py-1 font-mono text-xs text-cyan-100">{piece(id)}</span>)}</div></td><td className="px-3 py-3 text-xs text-slate-400">{round.verification === 'batched_causal_prefix' ? t('Propositions vérifiées en un passage', 'Proposals verified in one pass') : t('Vérification séquentielle', 'Sequential verification')}</td></tr>)}</tbody></table></div>
    <p className="text-xs text-slate-400">{t('Vert : accepté · rouge : rejeté · gris : non vérifié. Survoler un token affiche son identifiant.', 'Green: accepted · red: rejected · gray: unverified. Hover over a token to see its ID.')}</p>
    <MetricTable columns={[t('Avec brouillon', 'With draft'), t('Cible seule', 'Target alone')]} rows={[
      { label: t('Durée de la boucle', 'Loop duration'), values: [milliseconds(report.seconds, locale), milliseconds(report.reference?.seconds, locale)] },
      { label: t('Appels au modèle cible', 'Target model calls'), values: [number(report.target_forward_calls, locale, 0), number(report.reference?.reference_forward_calls, locale, 0)] },
      { label: t('Tokens lus par la cible', 'Tokens read by the target'), values: [number(report.target_input_tokens, locale, 0), number(report.reference?.reference_input_tokens, locale, 0)] },
      { label: t('Appels au brouillon', 'Draft model calls'), values: [number(report.draft_forward_calls, locale, 0), '0'] },
      { label: t('Périphérique utilisé', 'Device used'), values: [String(report.device || '—').toUpperCase(), String(report.device || '—').toUpperCase()] },
    ]}/>
    <ObservationGuide chapterId="33" place="runtime" locale={locale}/>
    <p className="text-xs leading-relaxed text-slate-400">{t('Durées mesurées séparément, hors chargement des modèles. Le brouillon inclut le coût des propositions et de leur vérification. Choix du token le plus probable, graine 42, sans cache ; un seul essai ne démontre pas une accélération reproductible.', 'Durations measured separately, excluding model loading. The draft includes proposal and verification costs. Choosing the most likely token, seed 42, without caching; a single trial does not demonstrate a reproducible speedup.')}</p>
    {report.saved_artifact && <p className="text-xs text-slate-500">{t('Résultat enregistré avec le modèle cible.', 'Result saved with the target model.')}</p>}
  </div>
}

export default function LanguageRuntimeLesson({ chapterId, run, runs, locale, onError }: Props) {
  const t: Translate = (fr, en) => locale === 'fr' ? fr : en
  const savedView=useChapterState<SavedRuntimeView>(chapterId,'runtime',{modelId:run?.id||'',prompt:'',budget:'16',draftTokens:'4',draftId:'',device:run?.request?.training?.device==='cuda'?'cuda':'cpu',precision:'float32',quantization:'none',attention:'manual'},{localStorageKey:`llmlab-runtime-view:${chapterId}`})
  const {prompt,budget,draftTokens,draftId,device,precision,quantization,attention}=savedView.value
  const setField=<K extends keyof SavedRuntimeView>(key:K,value:SetStateAction<SavedRuntimeView[K]>)=>savedView.setValue(previous=>({...previous,[key]:typeof value==='function'?(value as (current:SavedRuntimeView[K])=>SavedRuntimeView[K])(previous[key]):value}))
  const setPrompt=(value:string)=>setField('prompt',value)
  const setBudget=(value:string)=>setField('budget',value)
  const setDraftTokens=(value:string)=>setField('draftTokens',value)
  const setDraftId=(value:string)=>setField('draftId',value)
  const setDevice=(value:'cpu'|'cuda')=>setField('device',value)
  const setPrecision=(value:LanguageRuntimeOptions['precision'])=>setField('precision',value)
  const setQuantization=(value:LanguageRuntimeOptions['quantization'])=>setField('quantization',value)
  const setAttention=(value:LanguageRuntimeOptions['attention_backend'])=>setField('attention',value)
  const [report, setReport] = useState<Report>()
  const [busy, setBusy] = useState(false)
  const request = useRef(0)
  const loadedArtifact=useRef('')
  const cacheLesson = chapterId === '19'
  const speculation = chapterId === '33'
  const chapter = CHAPTERS.find(item => item.id === chapterId)
  const steps = chapter ? chapterJourneySteps(chapter, locale) : []
  const ready = hasCheckpoint(run)
  const drafts = runs.filter(candidate => candidate.id !== run?.id && hasCheckpoint(candidate))

  useEffect(() => {
    request.current += 1
    setReport(undefined)
    setBusy(false)
    loadedArtifact.current=''
    return () => { request.current += 1 }
  }, [run?.id, chapterId])
  useEffect(()=>{
    if(!savedView.ready||!run||savedView.value.modelId===run.id)return
    savedView.setValue(previous=>({...previous,modelId:run.id,draftId:'',device:run.request?.training?.device==='cuda'?'cuda':'cpu',artifact:undefined}))
  },[run?.id,savedView.ready,savedView.value.modelId])
  useEffect(()=>{
    if(!savedView.ready||!run||savedView.value.modelId!==run.id)return
    const selected=savedView.value.artifact
    if(selected===null)return
    const paths=selected?.runId===run.id?[selected.path]:[...(run.events||[])].reverse().filter(event=>speculation?event.type==='inference'&&event.mode==='speculate':event.type==='profile').flatMap(event=>event.artifact?[event.artifact]:[])
    const version=request.current,owner=run.id
    let active=true
    const restore=async()=>{
      for(const path of paths){
        if(loadedArtifact.current===`${owner}:${path}`)return
        const value=await api.getEducationArtifact(owner,path)
        if(!active||request.current!==version)return
        const scenarios=value.options?.scenarios
        const matches=speculation?value.inference_mode==='speculate':value.inference_mode==='profile'&&Array.isArray(scenarios)&&scenarios.some(item=>item?.name===(cacheLesson?'with_cache':'selected_runtime'))
        if(!matches)continue
        loadedArtifact.current=`${owner}:${path}`
        setReport(value)
        const options=value.options||{}
        const runtime=(options.scenarios||[]).find((item:Report)=>item.name==='selected_runtime')?.options||{}
        savedView.setValue(previous=>({...previous,modelId:owner,prompt:typeof options.prompt==='string'?options.prompt:previous.prompt,budget:options.max_new_tokens===undefined?previous.budget:String(options.max_new_tokens),draftTokens:options.draft_tokens===undefined?previous.draftTokens:String(options.draft_tokens),draftId:options.draft_run_id||previous.draftId,device:options.device==='cuda'?'cuda':'cpu',precision:runtime.precision||previous.precision,quantization:runtime.quantization||previous.quantization,attention:runtime.attention_backend||previous.attention,artifact:{runId:owner,path},reports:(previous.reports||[]).some(item=>item.runId===owner&&item.path===path)?previous.reports:[{runId:owner,path},...(previous.reports||[])]}))
        return
      }
    }
    if(paths.length)void restore().catch(error=>{if(active&&request.current===version)onError(api.educationError(error))})
    return()=>{active=false}
  },[run?.id,savedView.ready,savedView.value.modelId,savedView.value.artifact?.path])

  const edit = (change: () => void) => { request.current += 1;loadedArtifact.current='';setField('artifact',null);setReport(undefined); change() }
  const execute = async () => {
    if (!run || !ready || busy) return
    const maxNewTokens = Number(budget), count = Number(draftTokens)
    if (!Number.isInteger(maxNewTokens) || maxNewTokens < 1 || speculation && (!Number.isInteger(count) || count < 1)) {
      onError(t('Les nombres de tokens doivent être des entiers supérieurs à zéro.', 'Token counts must be integers greater than zero.'))
      return
    }
    if (speculation && !drafts.some(candidate => candidate.id === draftId)) {
      onError(t('Choisir un modèle brouillon sauvegardé.', 'Choose a saved draft model.'))
      return
    }
    const version = ++request.current
    setBusy(true); setReport(undefined); onError('')
    try {
      const common = { prompt, max_new_tokens: maxNewTokens, seed: 42, device }
      const result = speculation
        ? await api.speculateEducationLanguage(run.id, { ...common, draft_run_id: draftId, draft_tokens: count })
        : await api.profileEducationLanguage(run.id, {
          ...common, temperature: 0, repetitions: 1, prompt_mode: 'raw', padding_protocol: 'compact_causal',
          scenarios: cacheLesson ? [
            { name: 'without_cache', options: { use_cache: false, precision: 'float32', quantization: 'none', attention_backend: 'manual', device } },
            { name: 'with_cache', options: { use_cache: true, precision: 'float32', quantization: 'none', attention_backend: 'manual', device } },
          ] : [
            { name: 'float32_reference', options: { use_cache: false, precision: 'float32', quantization: 'none', attention_backend: 'manual', device } },
            { name: 'selected_runtime', options: { use_cache: false, precision, quantization, attention_backend: attention, device } },
          ],
        })
      if (request.current === version) {
        setReport(result)
        if(typeof result.saved_artifact==='string'){
          const path=result.saved_artifact
          loadedArtifact.current=`${run.id}:${path}`
          savedView.setValue(previous=>({...previous,modelId:run.id,artifact:{runId:run.id,path},reports:[{runId:run.id,path},...(previous.reports||[]).filter(item=>item.runId!==run.id||item.path!==path)]}))
        }
      }
    } catch (error) {
      if (request.current === version) onError(api.educationError(error))
    } finally {
      if (request.current === version) setBusy(false)
    }
  }

  const history=(savedView.value.reports||[]).filter(item=>item.runId===run?.id)
  const reportSelector=history.length>0&&<label className="mb-3 block max-w-lg text-xs text-slate-400">{t('Calcul enregistré','Saved calculation')}<select className={field} aria-label={t('Calcul enregistré','Saved calculation')} value={savedView.value.artifact?.runId===run?.id?savedView.value.artifact?.path||'':''} disabled={busy} onChange={event=>{request.current+=1;loadedArtifact.current='';setReport(undefined);setField('artifact',event.target.value&&run?{runId:run.id,path:event.target.value}:null)}}><option value="">{t('Choisir un calcul…','Choose a calculation…')}</option>{history.map((item,index)=><option key={item.path} value={item.path}>{t('Calcul','Calculation')} {history.length-index}</option>)}</select></label>

  return <>
    {savedView.error&&<div role="alert" className="rounded-lg border border-amber-700 p-3 text-xs text-amber-200"><p>{t('La progression de cette expérience ne peut pas être enregistrée pour le moment.','Progress for this experiment cannot be saved right now.')}</p><button className={`${button} mt-2`} onClick={()=>void savedView.retry()}>{t('Réessayer','Retry')}</button></div>}
    <ChapterStep number={2} title={steps[1]?.title || t('Étape 2 — Préparer l’expérience', 'Step 2 — Prepare the experiment')}><div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4">
    {!ready && <p className="mt-3 text-sm text-amber-200">{t('Sélectionner un modèle entraîné et sauvegardé pour réaliser cette expérience.', 'Select a trained, saved model to run this experiment.')}</p>}
    {cacheLesson&&<TechniqueOptions chapterId={chapterId} optionKeys={['cache:off','cache:on']} locale={locale}/>}
    <fieldset disabled={busy || !ready || !savedView.ready} className="mt-4 space-y-3">
      {speculation && <label className="block text-xs text-slate-300">{t('Modèle brouillon', 'Draft model')}<select className={field} value={draftId} onChange={event => edit(() => setDraftId(event.target.value))}><option value="">{t('Choisir un modèle…', 'Choose a model…')}</option>{drafts.map(candidate => <option key={candidate.id} value={candidate.id}>{candidate.id.slice(0, 8)} · {t('chapitre', 'chapter')} {candidate.chapter_id || '—'}</option>)}</select><span className="mt-1 block text-slate-500">{t('Le brouillon et la cible doivent partager exactement le même tokenizer.', 'The draft and target must share exactly the same tokenizer.')}</span></label>}
      <label className="block text-xs text-slate-300">{t('Début du texte', 'Text prefix')}<textarea rows={2} className={field} value={prompt} placeholder={t('Un début de phrase des textes d’apprentissage…', 'The start of a sentence from the corpus…')} onChange={event => edit(() => setPrompt(event.target.value))}/></label>
      <div className={`grid gap-3 ${speculation ? 'grid-cols-3' : 'grid-cols-2'}`}>
        <label className="text-xs text-slate-300">{t('Tokens à générer au maximum', 'Maximum generated tokens')}<input type="number" min="1" step="1" className={field} value={budget} onChange={event => edit(() => setBudget(event.target.value))}/></label>
        {speculation && <label className="text-xs text-slate-300">{t('Propositions par tour', 'Proposals per round')}<input type="number" min="1" step="1" className={field} value={draftTokens} onChange={event => edit(() => setDraftTokens(event.target.value))}/></label>}
        <label className="text-xs text-slate-300">{t('Périphérique de calcul', 'Compute device')}<select className={field} value={device} onChange={event => edit(() => setDevice(event.target.value as 'cpu' | 'cuda'))}><option value="cpu">CPU</option><option value="cuda">GPU · CUDA</option></select></label>
      </div>
      {!cacheLesson && !speculation && <><div className="grid grid-cols-3 gap-3">
        <label className="text-xs text-slate-300">{t('Précision', 'Precision')}<select className={field} value={precision} onChange={event => edit(() => setPrecision(event.target.value as LanguageRuntimeOptions['precision']))}><option value="float32">float32</option><option value="bfloat16">bfloat16</option><option value="float16">float16</option></select></label>
        <label className="text-xs text-slate-300">{t('Quantification', 'Quantization')}<select className={field} value={quantization} onChange={event => edit(() => setQuantization(event.target.value as LanguageRuntimeOptions['quantization']))}><option value="none">{t('Aucune', 'None')}</option><option value="dynamic_int8">Linear int8</option></select></label>
        <label className="text-xs text-slate-300">{t('Calcul de l’attention', 'Attention computation')}<select className={field} value={attention} onChange={event => edit(() => setAttention(event.target.value as LanguageRuntimeOptions['attention_backend']))}><option value="manual">{t('Calcul détaillé', 'Detailed computation')}</option><option value="sdpa">{t('Attention optimisée (PyTorch SDPA)', 'Optimized attention (PyTorch SDPA)')}</option></select></label>
      </div><TechniqueOptions chapterId={chapterId} optionKeys={[`precision:${precision}`,`quantization:${quantization}`,`attention:${attention}`]} locale={locale}/></>}
    </fieldset>
    </div></ChapterStep>
    <ChapterStep number={3} title={steps[2]?.title || t('Étape 3 — Exécuter', 'Step 3 — Execute')}><div className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/40 p-4"><button className={button} disabled={busy || !ready || !savedView.ready || !prompt.trim() || speculation && !draftId} onClick={execute}>{busy ? t('Expérience en cours…', 'Experiment in progress…') : t('Lancer l’expérience', 'Run experiment')}</button><span className="text-xs text-slate-400" role="status">{busy ? t('Calcul sur le serveur', 'Computing on the backend') : report ? t('Expérience terminée', 'Experiment complete') : t('Token le plus probable · graine 42', 'Choosing the most likely token · seed 42')}</span></div></ChapterStep>
    <ChapterStep number={4} title={steps[3]?.title || t('Étape 4 — Observer', 'Step 4 — Observe')}><ExperimentReadout chapterId={chapterId} locale={locale}/><div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4">{reportSelector}{report && run ? speculation ? <SpeculationResult report={report} run={run} locale={locale}/> : <ProfileResult report={report} cacheLesson={cacheLesson} locale={locale}/> : <p className="text-sm text-slate-400">{busy ? t('Les résultats apparaîtront à la fin du calcul.', 'Results will appear when computation finishes.') : t('Lancer l’expérience pour observer les résultats.', 'Run the experiment to observe the results.')}</p>}</div></ChapterStep>
  </>
}
