import { LanguageFieldHelp } from './LanguageLearningGuide'
import { ExperimentReadout } from './ChapterActivityGuide'
import { useEffect, useRef, useState, type ReactNode, type SetStateAction } from 'react'
import type { Connection } from 'reactflow'
import { languageOperationLabels } from '../utils/language-operations'
import { CHAPTERS, CURRICULUM_VERSION, type Locale } from '../content/curriculum'
import * as api from '../services/education'
import type { LanguageGraph, LanguageKind, LanguageProject, LanguageRun } from '../services/education'
import { LanguageCurves, TokenStrip, type Translate } from './LanguageObservations'
import { AdvancedOperationHelp, hasLanguageCheckpoint, isPostTrainingChapter } from './AdvancedControls'
import { ChapterStep, chapterJourneySteps } from './ChapterJourney'
import { useEducationEvidence, useEducationProject } from './educationEvidence'
import { runtimeOptions } from './DenseObservations'
import { duplicateTransformerBlock } from '../utils/language-blocks'
import { languageConstruction } from '../content/language-construction'
import { getLanguageLesson, lessonProjectDefaults } from '../content/language-lessons'
import { LanguageLessonData, LanguageLessonTraining, LanguageLessonGeneration } from './LanguageLessonControls'
import LessonLanguageGraph from './LessonLanguageGraph'
import LessonMechanismObservation from './LessonMechanismObservation'
import LanguagePreparedData from './LanguagePreparedData'
import LanguageRuntimeLesson from './LanguageRuntimeLesson'
import LanguageAdaptationData from './LanguageAdaptationData'
import TrainingStatus from './TrainingStatus'
import { ObservationGuide, TechniqueOptions } from './ChapterTeaching'
import CaptureTimeline from './CaptureTimeline'
import useCaptureReplay from './useCaptureReplay'
import { useCurriculumPersistence } from './useCurriculumPersistence'
import { useChapterState } from './useChapterState'
import { getChapterProgress, selectChapterRun } from '../services/curriculumProgress'

const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400 disabled:opacity-40'
const field = 'w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'
const panel = 'min-w-0 rounded-2xl border border-slate-800 bg-slate-900/50 p-4 sm:p-5'
const DRAFT_KEY = 'llmlab-language-draft:'
const copy = <T,>(value: T): T => JSON.parse(JSON.stringify(value))
const uid = () => globalThis.crypto?.randomUUID?.() || `l${Date.now()}${Math.random().toString(16).slice(2)}`
const empty = (chapter: string): LanguageProject => ({ chapter_id: chapter, curriculum_version: CURRICULUM_VERSION, name: '', graph: { nodes: [], edges: [] }, task: {}, training: {} })
const read = <T,>(key: string, fallback: T): T => { try { return JSON.parse(localStorage.getItem(key) || 'null') || fallback } catch { return fallback } }
const PARAMETERS: Partial<Record<LanguageKind,string[]>> = { tokens:['context_length'], one_hot:['vocab_size'], embedding:['vocab_size','embedding_dim'], linear:['in_features','out_features'], dropout:['p'], layer_norm:['features','eps'], rms_norm:['features','eps'], rope:['rotary_dim','base'], repeat_kv:['repeats'], causal_mask:['window_size','block_size'], split_heads:['heads'],router:['in_features','experts'],top_k:['top_k','aux_weight','z_weight'],expert_bank:['in_features','hidden_features','out_features','experts'],causal_conv:['features','kernel_size','groups'],latent_expand:['in_features','out_features','heads'],ngram_lookup:['vocab_size','embedding_dim','order','buckets'],block_indexer:['features','index_dim','block_size'],selected_attention:['block_size','top_k','index_loss_weight'],mtp:['features','vocab_size','horizons','loss_weight'] }

function numericValue(text: string): string | number { return text === '' ? '' : Number(text) }
interface SavedLanguageView {
  prompt: string
  generationOptions: Record<string,string>
  objective: string
  evaluationText: string
  externalResult: string
  selectedRunId: string
  captureIndex: string
  lastInference?: {runId:string;artifact:string;mode:'generate'|'inspect'} | null
}
export default function LanguageWorkshop({ chapterId, locale, conclusion }: { chapterId: string; locale: Locale; conclusion?: ReactNode }) {
  const t: Translate = (fr,en) => locale === 'fr' ? fr : en
  const lesson = getLanguageLesson(chapterId)
  const [project,setProject] = useState<LanguageProject>(() => lessonProjectDefaults(read(DRAFT_KEY+chapterId,empty(chapterId))))
  const projectRef = useRef(project)
  projectRef.current = project
  const editVersion = useRef(0)
  const [busy,setBusy] = useState(false), [error,setError] = useState('')
  const [conflict,setConflict] = useState<LanguageProject>()
  const [selectedNode,setSelectedNode] = useState<string>()
  const [preview,setPreview] = useState<Record<string,any>>(), [runData,setRunData] = useState<Record<string,any>>()
  const [previewIdentity,setPreviewIdentity] = useState('')
  const [savedRuns,setSavedRuns] = useState<LanguageRun[]>([])
  const [runs,setRuns] = useState<LanguageRun[]>([]), [run,setRun] = useState<LanguageRun>()
  const savedView = useChapterState<SavedLanguageView>(chapterId,'language',{
    prompt:'',generationOptions:{max_new_tokens:'20',temperature:chapterId==='43'?'0':'.8',seed:'42',use_cache:'false',padding_protocol:'compact_causal',precision:'float32',quantization:'none',attention_backend:'manual',prompt_mode:project.training.stage?'assistant':'raw',device:String(project.training.device||'cpu')},
    objective:read<string>('llmlab-final-objective',''),evaluationText:read<string>('llmlab-final-evaluation',''),externalResult:'',selectedRunId:'',captureIndex:'',
  },{localStorageKey:`llmlab-language-view:${chapterId}`})
  const viewRef=useRef(savedView.value);viewRef.current=savedView.value
  const {prompt,generationOptions,objective,evaluationText,externalResult,captureIndex}=savedView.value
  const setViewField=<K extends keyof SavedLanguageView>(key:K,value:SetStateAction<SavedLanguageView[K]>)=>savedView.setValue(previous=>({...previous,[key]:typeof value==='function'?(value as (current:SavedLanguageView[K])=>SavedLanguageView[K])(previous[key]):value}))
  const setPrompt=(value:SetStateAction<string>)=>setViewField('prompt',value)
  const setGenerationOptions=(value:SetStateAction<Record<string,string>>)=>setViewField('generationOptions',value)
  const setObjective=(value:SetStateAction<string>)=>setViewField('objective',value)
  const setEvaluationText=(value:SetStateAction<string>)=>setViewField('evaluationText',value)
  const setExternalResult=(value:SetStateAction<string>)=>setViewField('externalResult',value)
  const setCaptureIndex=(value:SetStateAction<string>)=>setViewField('captureIndex',value)
  const replay = useCaptureReplay(['runtime','delivery','project','tokenizer'].includes(lesson.mode)?undefined:run as unknown as api.EducationRun, captureIndex || '1')
  const capture = replay.observation
  const [compareId,setCompareId] = useState(''), [comparison,setComparison] = useState<LanguageRun>(), [comparisonReport,setComparisonReport] = useState<Record<string,any>>()
  const [resumeCheckpoint,setResumeCheckpoint] = useState('')
  const [reuseId,setReuseId] = useState('')
  const [previewError,setPreviewError] = useState('')
  const [preparing,setPreparing] = useState(false)
  const [starting,setStarting] = useState(false)
  const [reloadComparison,setReloadComparison] = useState<string>()
  const [generation,setGeneration] = useState<Record<string,any>>(), [traceIndex,setTraceIndex] = useState(0)
  const [inspection,setInspection] = useState<Record<string,any>>()
  const [viewingCaptures,setViewingCaptures] = useState(false)
  const runRef = useRef(run)
  runRef.current = run
  const viewVersion = useRef(0), inferenceVersion = useRef(0), comparisonVersion = useRef(0), runSelectionVersion = useRef(0)
  const loadedInferenceArtifact=useRef('')
  const comparisonIdRef = useRef(compareId)
  comparisonIdRef.current = compareId
  const [achievementRevision,setAchievementRevision] = useState(0)
  const running = !!run && ['starting','running','stopping','queued'].includes(run.status)
  const canUseCheckpoint = !!run && !running && (!!run.result?.checkpoint || run.events.some(event => event.type === 'checkpoint' && !!event.artifact))
  const chapter = CHAPTERS.find(item => item.id === chapterId)
  const steps = chapter ? chapterJourneySteps(chapter, locale) : []
  const postTraining = isPostTrainingChapter(chapterId) || chapterId==='44' && !!project.training.stage
  const requiresPromptFormat = Number(chapterId)>=38
  useEducationEvidence(chapterId,(savedProject,savedRun)=>{
    const selection=++runSelectionVersion.current,version=editVersion.current
    void (async()=>{
      if(persistence.ready)await persistence.flush()
      if(selection!==runSelectionVersion.current||version!==editVersion.current)return
      const request=savedRun.request
      const restored={...savedProject,...(request?{graph:copy(request.graph),task:copy(request.task),training:copy(request.training)}:{})} as unknown as LanguageProject
      editVersion.current+=1;persistence.restore(restored,{dirty:true});projectRef.current=restored;adoptRun(savedRun as unknown as LanguageRun);setRuns(previous=>[savedRun as unknown as LanguageRun,...previous.filter(item=>item.id!==savedRun.id)]);setCaptureIndex(savedRun.events.some(event=>event.type==='observation')?'1':'');setError('')
    })().catch(problem=>{if(selection===runSelectionVersion.current)setError(api.educationError(problem))})
  },problem=>setError(api.educationError(problem)))
  useEducationProject(chapterId, savedProject => {
    const selection=++runSelectionVersion.current,version=editVersion.current
    void (async()=>{if(persistence.ready)await persistence.flush();if(selection===runSelectionVersion.current&&version===editVersion.current)selectProject(savedProject as unknown as LanguageProject)})().catch(problem=>{if(selection===runSelectionVersion.current)setError(api.educationError(problem))})
  }, problem => setError(api.educationError(problem)))
  const selected = project.graph.nodes.find(node => node.id === selectedNode)
  const flattenInput = selected?.kind === 'flatten' ? project.graph.nodes.find(node => node.id === project.graph.edges.find(edge => edge.target === selected.id)?.source) : undefined
  const flattenTokens = flattenInput && ['one_hot','embedding'].includes(flattenInput.kind) ? project.graph.nodes.find(node => node.id === project.graph.edges.find(edge => edge.target === flattenInput.id)?.source && node.kind === 'tokens') : undefined
  const flattenContext = Number(flattenTokens?.params.context_length)
  const flattenWidth = Number(flattenInput ? flattenInput.params[flattenInput.kind === 'embedding' ? 'embedding_dim' : 'vocab_size'] : undefined)
  const flattenShape = [flattenContext,flattenWidth].every(value => Number.isSafeInteger(value) && value > 0) ? t(`${flattenContext} positions × ${flattenWidth} valeurs → ${flattenContext * flattenWidth} valeurs`,`${flattenContext} positions × ${flattenWidth} values → ${flattenContext * flattenWidth} values`) : undefined
  const flattenHelp = selected?.kind === 'flatten' && ['05','06'].includes(chapterId) ? <div className="space-y-2 text-xs leading-relaxed text-slate-300">
    <p>{t('Chaque position du contexte possède son vecteur. Aplatir les met bout à bout pour que la première couche linéaire puisse combiner toutes les positions et prédire le caractère suivant.','Each context position has its own vector. Flatten places them end to end so the first linear layer can combine all positions and predict the next character.')}</p>
    <p className="font-mono text-cyan-100">{flattenShape || (chapterId === '05' ? t('C positions × V valeurs → C × V valeurs','C positions × V values → C × V values') : t('C positions × D valeurs → C × D valeurs','C positions × D values → C × D values'))}</p>
    <p>{t('L’ordre et les valeurs sont conservés ; cette opération n’apprend aucun poids.','Order and values are preserved; this operation learns no weights.')}{!flattenShape && <> {t('Les dimensions apparaissent une fois les briques Tokens et One-hot ou Embedding reliées et renseignées.','Dimensions appear once the Tokens and One-hot or Embedding bricks are connected and configured.')}</>}</p>
  </div> : null
  const operationOptions = !selected?[]:selected.kind==='activation'
    ? chapterId==='14'?['activation:relu','activation:gelu']:[`activation:${String(selected.params.name||'relu')}`]
    : ['layer_norm','rms_norm'].includes(selected.kind)?chapterId==='15'?['normalization:layer_norm','normalization:rms_norm']:[`normalization:${selected.kind==='layer_norm'?'layer_norm':'rms_norm'}`]
    : selected.kind==='causal_mask'?chapterId==='36'?['local','global']:['attention:global','attention:local','attention:block']
    : selected.kind==='split_heads'&&chapterId==='09'?['heads:single','heads:multi']
    : ['split_heads','repeat_kv'].includes(selected.kind)&&chapterId==='17'?['heads:mha','heads:mqa','heads:gqa']
    : selected.kind==='top_k'?chapterId==='22'?['balance:none','balance:auxiliary']:['routing:top_k']
    : selected.kind==='mtp'?['horizons:one','horizons:multiple']:[]
  const captures = (run?.events || []).filter(event => event.type === 'observation')
  const shapeEvent = (run?.events || []).find(event => event.type === 'graph')
  const labels: Record<string,string> = languageOperationLabels(t)
  const hasFeatureWidth = selected && ['causal_conv','block_indexer','mtp'].includes(selected.kind)
  const paramLabel = (key: string) => key==='features'&&hasFeatureWidth?t('Largeur de la représentation','Representation width'):({experts:t('Nombre d’experts','Number of experts'),hidden_features:t('Largeur cachée','Hidden width'),top_k:t('Nombre retenu (top-k)','Selected count (top-k)'),aux_weight:t('Coefficient d’équilibrage','Balance coefficient'),z_weight:t('Coefficient de perte z','Z-loss coefficient'),kernel_size:t('Taille du noyau','Kernel size'),groups:t('Groupes de convolution','Convolution groups'),order:t('Ordre n-gramme','N-gram order'),buckets:t('Cases de table','Table buckets'),index_dim:t('Dimension d’index','Index dimension'),index_loss_weight:t('Coefficient de perte d’index','Index-loss coefficient'),horizons:t('Horizon maximal','Maximum horizon'),loss_weight:t('Coefficient auxiliaire','Auxiliary coefficient'), context_length:t('Longueur du contexte','Context length'),vocab_size:t('Taille du vocabulaire','Vocabulary size'),embedding_dim:t('Dimension des embeddings','Embedding dimension'),in_features:t('Dimension d’entrée','Input dimension'),out_features:t('Dimension de sortie','Output dimension'),p:t('Probabilité de dropout','Dropout probability'),features:t('Dimension normalisée','Normalized dimension'),eps:t('Epsilon','Epsilon'),heads:t('Nombre de têtes','Number of heads'),rotary_dim:t('Dimension rotative','Rotary dimension'),base:t('Base des fréquences RoPE','RoPE frequency base'),repeats:t('Répétitions des têtes K/V','K/V head repetitions'),window_size:t('Fenêtre locale (facultative)','Local window (optional)'),block_size:t('Taille de bloc (facultative)','Block size (optional)') } as Record<string,string>)[key] || key
  const update = (changes: Partial<LanguageProject>|((current:LanguageProject)=>Partial<LanguageProject>)) => { editVersion.current += 1;  if (typeof changes!=='function'&&(changes.task || changes.training && (changes.training.seed !== project.training.seed || changes.training.base_run_id !== project.training.base_run_id || changes.training.stage !== project.training.stage))) setPreview(undefined); setProject(previous => ({...previous,...(typeof changes==='function'?changes(previous):changes)})) }
  const updateTraining = (key: string,value: unknown) => { const training = {...project.training,[key]:value}; if (value === '' && ['initialization','gradient_clip'].includes(key)) delete training[key]; update({training}) }
  const updateParam = (key: string,value: string|number|boolean) => update({graph:{...project.graph,nodes:project.graph.nodes.map(node => {if(node.id!==selectedNode)return node;const params={...node.params};if(value===''&&['window_size','block_size'].includes(key))delete params[key];else params[key]=value;return {...node,params}})}})
  const act = async (action: () => Promise<void>) => { setBusy(true);setError('');try { await action() } catch (problem) { setError(api.educationError(problem)); const current = (problem as any)?.response?.data?.detail?.current; if (current) setConflict(current) } finally { setBusy(false) } }
  const persistence=useCurriculumPersistence<LanguageProject>({chapterId,project,setProject,storageKey:DRAFT_KEY+chapterId,saveProject:value=>api.saveLanguageProject({...value,name:value.name||chapter?.title[locale]||chapterId}),onRestore:value=>{
    projectRef.current=value;editVersion.current+=1;runSelectionVersion.current+=1
    adoptRun(undefined,true);setRuns([]);setError('');setConflict(undefined);setPreview(undefined)
  }})

  function clearInference(preserveSaved=false) { inferenceVersion.current+=1;loadedInferenceArtifact.current='';setGeneration(undefined);setInspection(undefined);setReloadComparison(undefined);setTraceIndex(0);if(!preserveSaved)setViewField('lastInference',null);return inferenceVersion.current }
  function changePrompt(value:string) { clearInference();setPrompt(value) }
  function changeGenerationOptions(values:Record<string,string>) { clearInference();setGenerationOptions(values) }
  function clearComparison() { comparisonVersion.current+=1;setCompareId('');comparisonIdRef.current='';setComparison(undefined);setComparisonReport(undefined) }
  function adoptRun(value:LanguageRun|undefined,preserveView=false) {
    viewVersion.current+=1;clearInference(true);clearComparison();setViewingCaptures(false);if(!preserveView)setCaptureIndex('');setRunData(undefined);setResumeCheckpoint('');runRef.current=value;setRun(value)
    if(value){
      const last=[...(value.events||[])].reverse().find(event=>event.type==='inference'&&['generate','inspect'].includes(event.mode)&&event.artifact)
      const previous=viewRef.current
      savedView.setValue(current=>({...current,selectedRunId:value.id,lastInference:preserveView&&previous.selectedRunId===value.id?previous.lastInference:last?{runId:value.id,artifact:last.artifact!,mode:last.mode}:null}))
    }
    if(value?.request&&!preserveView)setGenerationOptions(previous=>({...previous,device:String(value.request!.training.device||'cpu'),prompt_mode:lesson.mode==='adaptation'||value.request!.training.stage?'assistant':'raw',checkpoint:'final'}))
  }
  async function selectRun(id:string) {
    const request=++runSelectionVersion.current
    const version=editVersion.current
    await persistence.flush()
    if(request!==runSelectionVersion.current||version!==editVersion.current)return
    adoptRun(undefined,true)
    if(!id)return
    try{const value=await api.getLanguageRun(id);const owner=value.project_id?await api.getEducationProject(value.project_id) as unknown as LanguageProject:projectRef.current;if(request===runSelectionVersion.current&&version===editVersion.current){
      if(value.request){const restored={...owner,graph:copy(value.request.graph),task:copy(value.request.task),training:copy(value.request.training)};editVersion.current+=1;persistence.restore(restored,{dirty:true});projectRef.current=restored;setSelectedNode(undefined);setPreview(undefined)}
      adoptRun(value)
    }}catch(problem){if(request===runSelectionVersion.current)throw problem}
  }
  async function prepareData() {
    const task=copy(projectRef.current.task), seed=projectRef.current.training.seed, base=postTraining?String(projectRef.current.training.base_run_id||''):undefined
    if(seed===undefined||seed==='')throw new Error(t('Saisir une graine avant de préparer les documents.','Enter a seed before preparing documents.'))
    if(postTraining&&!base)throw new Error(t('Choisir un modèle de base avant de préparer les données.','Choose a base model before preparing data.'))
    const identity=JSON.stringify([task,seed,base])
    try {const value=await (base?api.previewLanguageDataset(task,Number(seed),base):api.previewLanguageDataset(task,Number(seed)));if(identity===JSON.stringify([projectRef.current.task,projectRef.current.training.seed,postTraining?String(projectRef.current.training.base_run_id||''):undefined])){setPreview(value);setPreviewIdentity(identity)}}
    catch(problem){if(identity===JSON.stringify([projectRef.current.task,projectRef.current.training.seed,postTraining?String(projectRef.current.training.base_run_id||''):undefined]))throw problem}
  }
  function inferenceOptions(){
    if(requiresPromptFormat&&!['raw','assistant'].includes(generationOptions.prompt_mode||''))throw new Error(t('Choisir le format du texte à envoyer au modèle.','Choose the format of text sent to the model.'))
    return {...runtimeOptions(generationOptions),...(generationOptions.checkpoint?{checkpoint:generationOptions.checkpoint as 'initial'|'final'}:{}),...(generationOptions.prompt_mode?{prompt_mode:generationOptions.prompt_mode as 'raw'|'assistant'}:{})}
  }
  async function compareAttempts() {
    if(!run||!compareId)return
    const id=run.id,otherId=compareId,request=++comparisonVersion.current
    setComparison(undefined);setComparisonReport(undefined)
    try {
      const [other,report]=await Promise.all([api.getLanguageRun(otherId),api.compareEducationLanguage(id,otherId)])
      if(runRef.current?.id!==id||comparisonIdRef.current!==otherId||request!==comparisonVersion.current)return
      setComparison(other);setComparisonReport(report);setAchievementRevision(value=>value+1)
    }catch(problem){if(runRef.current?.id===id&&comparisonIdRef.current===otherId&&request===comparisonVersion.current)throw problem}
  }

  useEffect(()=>{
    if(!persistence.ready||!savedView.ready)return
    if(!['runtime','delivery','project'].includes(lesson.mode)||!project.training.base_run_id)return
    let active=true
    const version=editVersion.current,selection=runSelectionVersion.current
    api.getLanguageRun(String(project.training.base_run_id)).then(value=>{if(active&&version===editVersion.current&&selection===runSelectionVersion.current&&hasLanguageCheckpoint(value)){adoptRun(value,true)}}).catch(problem=>{if(active)setError(api.educationError(problem))})
    return()=>{active=false}
  },[project.training.base_run_id,lesson.mode,persistence.ready,savedView.ready])
  useEffect(() => { let active=true;api.listLanguageRuns().then(values=>{if(active)setSavedRuns(values)}).catch(()=>{});return()=>{active=false} },[run?.id,run?.status])
  useEffect(() => {
    if(!persistence.ready||!savedView.ready)return
    let active=true
    const version=editVersion.current,selection=runSelectionVersion.current,id=project.id
    setRuns([])
    void Promise.all([api.listLanguageRuns(undefined,chapterId),getChapterProgress(chapterId)]).then(async([values,state])=>{
      if(!active)return
      setRuns(values)
      if(runRef.current||!values.length||version!==editVersion.current||selection!==runSelectionVersion.current)return
      const remembered=values.find(value=>value.id===(state.run_id||viewRef.current.selectedRunId)&&value.project_id===id)||values.find(value=>value.project_id===id)
      if(!remembered)return
      const full=await api.getLanguageRun(remembered.id)
      if(active&&!runRef.current&&version===editVersion.current&&selection===runSelectionVersion.current)adoptRun(full,true)
    }).catch(problem=>{if(active)setError(api.educationError(problem))})
    return()=>{active=false}
  },[project.id,persistence.ready,savedView.ready])
  useEffect(() => {
    if(!running || !run)return
    let active=true
    const poll=async()=>{try{const current=await api.getLanguageRun(run.id);if(active){setRun(current);setRuns(previous=>[current,...previous.filter(item=>item.id!==current.id)])}}catch(problem){if(active)setError(api.educationError(problem))}}
    const timer=window.setInterval(poll,750);poll();return()=>{active=false;window.clearInterval(timer)}
  },[run?.id,running])
  useEffect(() => {
    setRunData(undefined);if(['runtime','delivery','project','tokenizer'].includes(lesson.mode))return;const event=(run?.events||[]).find(item=>item.type==='dataset');if(!run||!event)return
    let active=true;if(event.artifact)api.getEducationArtifact(run.id,event.artifact).then(value=>{if(active)setRunData(value)}).catch(problem=>{if(active)setError(api.educationError(problem))});else setRunData(event)
    return()=>{active=false}
  },[run?.id,(run?.events||[]).find(item=>item.type==='dataset')?.artifact])
  useEffect(() => { if(captures.length)setCaptureIndex(value=>value||'1') },[run?.id,captures.length])
  useEffect(() => {
    if(['runtime','delivery','project'].includes(lesson.mode))return
    if(postTraining&&!project.training.base_run_id)return
    let active=true
    setPreparing(true);setPreviewError('')
    const timer=window.setTimeout(()=>{
      prepareData().catch(problem=>{if(active)setPreviewError(api.educationError(problem))}).finally(()=>{if(active)setPreparing(false)})
    },450)
    return()=>{active=false;window.clearTimeout(timer)}
  },[JSON.stringify(project.task),project.training.seed,project.training.base_run_id,lesson.mode])
  useEffect(()=>{
    if(!run?.id||!savedView.ready)return
    if(viewRef.current.selectedRunId!==run.id)setViewField('selectedRunId',run.id)
    if(run.chapter_id===chapterId)void selectChapterRun(chapterId,run.id,run.project_id).catch(problem=>setError(api.educationError(problem)))
  },[run?.id,chapterId,savedView.ready])
  useEffect(()=>{
    const reference=savedView.value.lastInference
    if(!savedView.ready||!run||!reference||reference.runId!==run.id||loadedInferenceArtifact.current===`${reference.runId}:${reference.artifact}`)return
    let active=true
    const version=inferenceVersion.current
    void api.getEducationArtifact(reference.runId,reference.artifact).then(value=>{
      if(!active||version!==inferenceVersion.current||runRef.current?.id!==reference.runId)return
      loadedInferenceArtifact.current=`${reference.runId}:${reference.artifact}`
      if(reference.mode==='generate')setGeneration(value);else setInspection(value)
      const options=value.options
      if(options&&typeof options==='object')savedView.setValue(previous=>({...previous,prompt:typeof options.prompt==='string'?options.prompt:previous.prompt,generationOptions:{...previous.generationOptions,...Object.fromEntries(Object.entries(options).filter(([key])=>key!=='prompt').map(([key,item])=>[key,String(item)]))}}))
    }).catch(problem=>{if(active&&version===inferenceVersion.current)setError(api.educationError(problem))})
    return()=>{active=false}
  },[run?.id,savedView.ready,savedView.value.lastInference?.artifact])

  async function save(): Promise<LanguageProject> {
    const submitted=lessonProjectDefaults(copy(projectRef.current))
    if(!submitted.name)submitted.name=chapter?.title[locale]||chapterId
    const result=await persistence.flush(submitted,{snapshot:true})
    setConflict(undefined);return result
  }
  const addNode = (kind: LanguageKind) => {const id=uid();update({graph:{...project.graph,nodes:[...project.graph.nodes,{id,kind,params:kind==='rms_norm'||kind==='layer_norm'?{eps:1e-5}:kind==='rope'?{base:10000}:kind==='top_k'?{aux_weight:.01,z_weight:0}:kind==='selected_attention'?{index_loss_weight:1}:{},position:{x:30+project.graph.nodes.length%4*210,y:30+Math.floor(project.graph.nodes.length/4)*125}}]}});setSelectedNode(id)}
  const connect = (connection: Connection) => {if(!connection.source||!connection.target)return;const port=connection.targetHandle||'input';update(current=>({graph:{...current.graph,edges:[...current.graph.edges.filter(edge=>!(edge.target===connection.target&&(edge.targetHandle||'input')===port)),{source:connection.source!,target:connection.target!,targetHandle:port}]}}))}
  const selectProject = (value: LanguageProject) => {editVersion.current+=1;const next=lessonProjectDefaults(copy(value));persistence.restore(next);projectRef.current=next;runSelectionVersion.current+=1;adoptRun(undefined,true);savedView.setValue(previous=>({...previous,selectedRunId:'',lastInference:null,captureIndex:''}));setError('');setPreview(undefined)}
  async function start(resume?:string) {
    if(resume&&run){
      if(!canUseCheckpoint)throw new Error(t('Sélectionner un modèle sauvegardé inactif pour continuer l’entraînement.','Select an inactive saved model to continue training.'))
      const checkpoints=run.events.filter(event=>event.type==='checkpoint'&&event.artifact)
      const checkpoint:Record<string,any>=(resumeCheckpoint?checkpoints.find(event=>event.artifact===resumeCheckpoint):checkpoints[checkpoints.length-1])||{}
      const metrics=run.events.filter(event=>event.type==='metric'), latest=metrics[metrics.length-1]||{}
      const consumed:Record<string,unknown>={epochs:checkpoint.epoch??latest.epoch??(run.status==='completed'?run.request?.training.epochs:undefined),max_steps:checkpoint.step??latest.step,max_tokens:checkpoint.tokens??latest.tokens}
      if(!resumeCheckpoint&&run.result?.budget_reason==='max_tokens')consumed.max_tokens=run.request?.training.max_tokens
      for(const key of ['epochs','max_steps','max_tokens']){
        const value=projectRef.current.training[key],used=consumed[key]
        if(typeof value==='number'&&typeof used==='number'&&value<=used)throw new Error(t('Pour continuer, augmenter le budget total au-delà du travail déjà sauvegardé : ','To continue, increase the total budget beyond the saved work: ')+({epochs:t('époques','epochs'),max_steps:t('mises à jour','updates'),max_tokens:t('tokens actifs','active tokens')}[key as 'epochs'|'max_steps'|'max_tokens']))
      }
    }
    const version=viewVersion.current,savedProject=await save()
    if(version!==viewVersion.current)return
    const current=savedProject
    const next=await api.startLanguageRun(current,resume,resume&&resumeCheckpoint?resumeCheckpoint:undefined)
    if(version!==viewVersion.current)return
    adoptRun(next);setRuns(previous=>[next,...previous.filter(item=>item.id!==next.id)])
  }
  async function generate(){
    if(!run||!canUseCheckpoint)throw new Error(t('Choisir une tentative inactive contenant un modèle sauvegardé.','Choose an inactive attempt containing a saved model.'))
    for(const key of ['max_new_tokens','temperature','seed'])if(generationOptions[key]===undefined||generationOptions[key]==='')throw new Error(t('Saisir le budget de tokens, la température et la graine de génération.','Enter the token budget, temperature and generation seed.'))
    const id=run.id,version=clearInference(),options={...inferenceOptions(),prompt,max_new_tokens:Number(generationOptions.max_new_tokens),temperature:Number(generationOptions.temperature),seed:Number(generationOptions.seed),...(generationOptions.top_k?{top_k:Number(generationOptions.top_k)}:{}),...(generationOptions.top_p?{top_p:Number(generationOptions.top_p)}:{})}
    try{
      const result=await api.generateEducationLanguage(id,options)
      if(runRef.current?.id!==id||inferenceVersion.current!==version)return
      setViewingCaptures(false);setGeneration(result);if(typeof result.saved_artifact==='string'){loadedInferenceArtifact.current=`${id}:${result.saved_artifact}`;setViewField('lastInference',{runId:id,artifact:result.saved_artifact,mode:'generate'})};setAchievementRevision(value=>value+1);await refreshInferenceHistory(id)
    }catch(problem){if(runRef.current?.id===id&&inferenceVersion.current===version)throw problem}
  }
  async function refreshInferenceHistory(id:string){const current=await api.getLanguageRun(id);if(runRef.current?.id!==id)return;setRun(current);setRuns(previous=>[current,...previous.filter(item=>item.id!==id)])}
  async function inspect(){
    if(!run||!canUseCheckpoint)throw new Error(t('Choisir une tentative inactive contenant un modèle sauvegardé.','Choose an inactive attempt containing a saved model.'))
    const id=run.id,version=clearInference()
    try{const result=await api.inspectEducationLanguage(id,prompt,{...inferenceOptions(),...(generationOptions.temperature!==undefined&&generationOptions.temperature!==''?{temperature:Number(generationOptions.temperature)}:{}),...(generationOptions.top_k?{top_k:Number(generationOptions.top_k)}:{}),...(generationOptions.top_p?{top_p:Number(generationOptions.top_p)}:{})});if(runRef.current?.id!==id||inferenceVersion.current!==version)return;setViewingCaptures(false);setInspection(result);if(typeof result.saved_artifact==='string'){loadedInferenceArtifact.current=`${id}:${result.saved_artifact}`;setViewField('lastInference',{runId:id,artifact:result.saved_artifact,mode:'inspect'})};await refreshInferenceHistory(id)}
    catch(problem){if(runRef.current?.id===id&&inferenceVersion.current===version)throw problem}
  }
  const errorMessage=typeof run?.error==='string'?run.error:run?.error?.message
  const status=(value:string)=>({starting:t('démarrage','starting'),running:t('en cours','running'),stopping:t('arrêt demandé','stopping'),completed:t('terminé','completed'),error:t('échec','error'),stopped:t('arrêté','stopped'),interrupted:t('interrompu','interrupted')} as Record<string,string>)[value]||value
  const runWarnings = [...(run?.result?.warnings || shapeEvent?.warnings || []),...(run?.events||[]).filter(event=>event.type==='warning').map(event=>event.message||event.warning||event)]
  const trace=generation?.steps||[]
  const step=trace[Math.min(traceIndex,Math.max(0,trace.length-1))]
  const generationCandidates = (step?.candidates || []).slice(0,8)
  const analysis=inspection?.observation || inspection || generation?.observation


  const modelRuns = savedRuns.filter(hasLanguageCheckpoint)
  const inherited = ['runtime','delivery','project'].includes(lesson.mode)
  const suggested = modelRuns.filter(item=>item.chapter_id===lesson.baseChapterId)
  const reuseOptions = [...suggested,...modelRuns.filter(item=>!suggested.some(other=>other.id===item.id))]
  const selectedReuse = reuseId || suggested[0]?.id || ''
  const data = previewIdentity === JSON.stringify([project.task,project.training.seed,postTraining?String(project.training.base_run_id||''):undefined]) ? preview : undefined
  const preparedVocabulary = typeof data?.vocab_size === 'number' && Number.isSafeInteger(data.vocab_size) && data.vocab_size > 0 ? data.vocab_size : undefined
  const preparedContext = typeof data?.context_length === 'number' && Number.isSafeInteger(data.context_length) && data.context_length > 0 ? data.context_length : undefined
  const vocab = runData?.vocabulary || runData?.tokenizer?.vocab || data?.vocabulary || []
  const latestMetric = (run?.events || []).filter(event=>event.type==='metric').slice(-1)[0]
  const activeObservation = viewingCaptures ? capture : analysis || capture
  const metricValue = (value:unknown) => typeof value==='number' ? value.toLocaleString(locale,{maximumSignificantDigits:5}) : '—'
  const modelLabel = (item:LanguageRun) => `${t('Chapitre','Chapter')} ${Number(item.chapter_id)} · ${item.id.slice(0,8)} · ${item.status==='completed'?t('terminé','completed'):status(item.status)}`

  async function reuseModel(id:string, keepWeights=false) {
    if(!id)return
    const selection=++runSelectionVersion.current,version=editVersion.current
    await persistence.flush()
    if(selection!==runSelectionVersion.current||version!==editVersion.current)return
    const value=await api.getLanguageRun(id)
    if(selection!==runSelectionVersion.current||version!==editVersion.current)return
    if(!hasLanguageCheckpoint(value)||!value.request?.graph)throw new Error(t('Ce modèle sauvegardé est indisponible.','This saved model is unavailable.'))
    const source=copy(value.request)
    setPreview(undefined)
    if(keepWeights) {
      update(current=>({graph:source.graph,task:{...current.task,...(source.task.context_length!==undefined?{context_length:source.task.context_length}:{}),...(source.task.tokenizer?{tokenizer:source.task.tokenizer}:{})},training:{...current.training,base_run_id:id}}))
      if(inherited){adoptRun(value);setRuns(previous=>[value,...previous.filter(item=>item.id!==id)])}
      setGenerationOptions(previous=>({...previous,device:String(source.training.device||'cpu'),prompt_mode:lesson.mode==='adaptation'||source.training.stage?'assistant':'raw'}))
    }else{
      const training={...source.training}
      for(const key of ['stage','base_run_id','reference_run_id','teacher_run_id','student_run_id'])delete training[key]
      selectProject(lessonProjectDefaults({...empty(chapterId),name:chapter?.title[locale]||'',graph:source.graph,task:source.task,training}))
    }
  }
  async function beginTraining(){setStarting(true);try{await start()}finally{setStarting(false)}}
  async function addTransformerStage(){
    try{const graph=duplicateTransformerBlock(projectRef.current.graph,chapterId==='26');update({graph});setSelectedNode(undefined)}
    catch(problem){throw new Error(t((problem as Error).message,'A complete pre-normalized transformer block is required: attention, residual path, FFN and residual path. Its connections must be unambiguous.'))}
  }
  const stop = ()=>act(async()=>{if(!run)return;const value=await api.stopEducationRun(run.id);setRun(previous=>previous?{...previous,...value}:previous)})
  const runSelector = runs.length>1&&<label className="block max-w-lg text-xs text-slate-400">{t('Entraînement affiché','Displayed training')}<select className={`${field} mt-1`} value={run?.id||''} disabled={busy||running} onChange={event=>act(()=>selectRun(event.target.value))}>{runs.map(item=><option key={item.id} value={item.id}>{modelLabel(item)}</option>)}</select></label>
  const chooseModel = <div className={panel}>
    <label className="block text-xs text-slate-300">{lesson.mode==='adaptation'?t('Modèle de base','Base model'):t('Modèle entraîné','Trained model')}<select className={`${field} mt-1 max-w-2xl`} disabled={busy||running} value={String(project.training.base_run_id||'')} onChange={event=>act(()=>reuseModel(event.target.value,true))}><option value="">{t('Choisir un modèle sauvegardé…','Choose a saved model…')}</option>{reuseOptions.map(item=><option key={item.id} value={item.id}>{modelLabel(item)}</option>)}</select></label>
    {!modelRuns.length&&<p className="mt-2 text-sm text-slate-400">{t('Un modèle entraîné dans un chapitre précédent est nécessaire.','A model trained in an earlier chapter is required.')}</p>}
    {!!project.training.base_run_id&&<p className="mt-2 text-xs text-slate-400">{project.graph.nodes.length} {t('opérations · construction et tokenizer conservés','operations · construction and tokenizer retained')}</p>}
    {chapterId==='42'&&<label className="mt-3 block max-w-2xl text-xs text-slate-300">{t('Modèle professeur','Teacher model')}<select className={`${field} mt-1`} value={String(project.training.teacher_run_id||'')} disabled={busy||running} onChange={event=>updateTraining('teacher_run_id',event.target.value)}><option value="">{t('Choisir le professeur…','Choose the teacher…')}</option>{modelRuns.map(item=><option key={item.id} value={item.id}>{modelLabel(item)}</option>)}</select></label>}
  </div>
  const reuseConstruction = lesson.baseChapterId&&<div className="mb-3 flex items-end gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3"><label className="min-w-0 flex-1 text-xs text-slate-400">{t('Construction à reprendre','Construction to reuse')}<select className={`${field} mt-1`} value={selectedReuse} disabled={busy||running} onChange={event=>setReuseId(event.target.value)}><option value="">{t('Choisir un entraînement précédent…','Choose previous training…')}</option>{reuseOptions.map(item=><option key={item.id} value={item.id}>{modelLabel(item)}</option>)}</select></label><button className={button} disabled={busy||running||!selectedReuse} onClick={()=>act(()=>reuseModel(selectedReuse))}>{t('Reprendre','Reuse')}</button></div>
  const errorContent = <>
    {(persistence.error||savedView.error)&&<div role="alert" className="rounded-lg border border-amber-700 p-3 text-xs text-amber-200"><p>{t('Impossible de charger ou d’enregistrer automatiquement cette expérience. Réessayer avant de fermer l’outil.','This experiment could not be loaded or saved automatically. Retry before closing the tool.')}</p><button className={`${button} mt-2`} onClick={()=>{void persistence.retry();void savedView.retry()}}>{t('Réessayer','Retry')}</button></div>}
    {error&&<div role="alert" className="whitespace-pre-wrap rounded-xl border border-rose-500/50 bg-rose-950/30 p-3 text-sm text-rose-100">{error}</div>}
    {conflict&&<div className="rounded-lg border border-amber-700 p-3 text-sm text-amber-200"><p>{t('Une autre version de ce projet a été enregistrée.','Another version of this project was saved.')}</p><button className={`${button} mt-2`} onClick={()=>{selectProject(conflict);setConflict(undefined)}}>{t('Charger cette version','Load that version')}</button></div>}
  </>
  const trainingResult = <div className={`${panel} space-y-3`}>
    {runSelector}
    <TrainingStatus run={run as unknown as api.EducationRun} pending={starting} locale={locale}/>
    {latestMetric&&<p className="text-xs text-slate-300">{t('Époque','Epoch')} {latestMetric.epoch??'—'} / {run?.request?.training.epochs??'—'} · {t('mise à jour','update')} {latestMetric.step??'—'}{latestMetric.learning_rate!==undefined&&<> · {t('taux','rate')} {metricValue(latestMetric.learning_rate)}</>}{latestMetric.tokens!==undefined&&<> · {latestMetric.tokens.toLocaleString(locale)} tokens</>}</p>}
    {errorMessage&&<div role="alert" className="whitespace-pre-wrap rounded-lg border border-rose-700 bg-rose-950/20 p-3 text-sm text-rose-200">{errorMessage}{run&&<a href={api.educationLogUrl(run.id)} target="_blank" rel="noreferrer" className="mt-2 block text-xs underline">{t('Journal de cet entraînement','Training log')}</a>}</div>}
    {runWarnings.map((warning:any,index:number)=><p key={index} className="text-xs text-amber-200">{api.educationError({message:typeof warning==='string'?warning:warning.message||''})}</p>)}
    {run&&<LanguageCurves runs={comparisonReport?.metrics_comparable&&comparison?[run,comparison]:[run]} t={t}/>}
    {run?.result?.evaluation&&<div className="flex gap-6 text-xs">{Object.entries(run.result.evaluation).map(([split,values]:[string,any])=><p key={split}><span className="text-slate-400">{split==='train'?t('Entraînement','Training'):split==='validation'?'Validation':'Test'} : </span>{t('perte','loss')} {metricValue(values.loss??values.cross_entropy)}{values.perplexity!==undefined&&<> · {t('perplexité','perplexity')} {metricValue(values.perplexity)}</>}</p>)}</div>}
    {Object.values(run?.result?.evaluation||{}).some((value:any)=>value?.perplexity!==undefined)&&<p className="mt-2 text-xs text-slate-400">{t('La perplexité exprime l’erreur de prédiction : elle baisse quand le modèle donne plus de chances aux tokens attendus. La comparer sur les mêmes textes avec le même découpage en tokens.','Perplexity expresses prediction error: it falls when the model gives expected tokens higher probabilities. Compare it on the same texts with the same tokenization.')}</p>}{run&&<ObservationGuide chapterId={chapterId} place="training" locale={locale}/>}
  </div>
  const compareControls = ['11','14','22','31'].includes(chapterId)&&run&&<div className={`${panel} space-y-3`}>
    <label className="block text-xs text-slate-300">{t('Référence à comparer','Baseline to compare')}<select className={`${field} mt-1 max-w-2xl`} value={compareId} onChange={event=>{const id=event.target.value;clearComparison();setCompareId(id);comparisonIdRef.current=id}}><option value="">{t('Choisir la référence…','Choose the baseline…')}</option>{modelRuns.filter(item=>item.id!==run.id).map(item=><option key={item.id} value={item.id}>{modelLabel(item)}</option>)}</select></label>
    <button className={button} disabled={busy||running||!compareId} onClick={()=>act(compareAttempts)}>{t('Comparer','Compare')}</button>
    {comparisonReport&&<><p className={`text-xs ${comparisonReport.metrics_comparable?'text-emerald-200':'text-amber-200'}`}>{comparisonReport.metrics_comparable?t('Données, tokenizer et cibles comparables. Cyan : entraînement affiché ; jaune : référence.','Comparable data, tokenizer and targets. Cyan: displayed training; yellow: baseline.'):t('Les données, le tokenizer ou les cibles diffèrent ou restent inconnus : les pertes ne sont pas directement comparables.','Data, tokenizer or targets differ or remain unknown: losses are not directly comparable.')}</p><table className="w-full text-left text-xs"><thead className="text-slate-400"><tr><th>{t('Mesure','Metric')}</th><th>{t('Entraînement affiché','Displayed training')}</th><th>{t('Référence','Baseline')}</th><th>{t('Écart référence − affiché','Difference baseline − displayed')}</th></tr></thead><tbody>{Object.entries(comparisonReport.metrics||{}).flatMap(([split,item]:[string,any])=>Object.entries(item.values||{}).filter(([metric,values]:[string,any])=>['loss','perplexity','accuracy','preference_accuracy','verified_reward_mean','teacher_kl'].includes(metric)&&(values.a!==null||values.b!==null)).map(([metric,values]:[string,any])=><tr key={`${split}-${metric}`} className="border-t border-slate-800"><td className="py-2">{split==='train'?t('Entraînement','Training'):split==='validation'?'Validation':'Test'} · {({loss:t('perte','loss'),perplexity:t('perplexité','perplexity'),accuracy:t('exactitude','accuracy'),preference_accuracy:t('préférence','preference'),verified_reward_mean:t('récompense','reward'),teacher_kl:'KL'} as Record<string,string>)[metric]}</td><td>{metricValue(values.a)}</td><td>{metricValue(values.b)}</td><td>{comparisonReport.metrics_comparable&&item.comparable?metricValue(values.delta):'—'}</td></tr>))}</tbody></table><ul className="space-y-1 text-xs text-slate-300">{(comparisonReport.config_differences||[]).filter((difference:any)=>typeof difference.a!=='object'&&typeof difference.b!=='object').slice(0,12).map((difference:any,index:number)=><li key={index}>{difference.path||difference.field} : {String(difference.a??'—')} → {String(difference.b??'—')}</li>)}</ul></>}
    {comparisonReport&&<ObservationGuide chapterId={chapterId} place="comparison" locale={locale}/>}
  </div>
  const incompatibleAdaptation = lesson.mode==='adaptation' && (project.training.optimizer==='muon'||Number(project.training.accumulation_steps||1)!==1||!!project.training.precision&&project.training.precision!=='float32')
  const trainingControls = <div className="space-y-3">{incompatibleAdaptation&&<div className={panel}><p className="text-xs text-amber-200">{t('L’adaptation utilise AdamW, une précision float32 et une mise à jour par batch. Les réglages repris demandent une autre configuration.','Adaptation uses AdamW, float32 precision and one update per batch. Reused settings request another configuration.')}</p><button className={`${button} mt-2`} onClick={()=>update({training:{...project.training,optimizer:'adamw',precision:'float32',accumulation_steps:1}})}>{t('Appliquer ces réglages','Apply these settings')}</button></div>}<LanguageLessonTraining chapterId={chapterId} training={project.training} graph={project.graph} locale={locale} busy={busy||!persistence.ready} running={running} onChange={training=>update({training:lessonProjectDefaults({...project,training}).training})} onStart={()=>act(beginTraining)} onStop={()=>void stop()}/></div>
  const generator = <div className="space-y-3">
    <LanguageLessonGeneration chapterId={chapterId} prompt={prompt} options={generationOptions} locale={locale} busy={busy||running} ready={canUseCheckpoint} onPrompt={changePrompt} onOptions={changeGenerationOptions} onGenerate={()=>act(generate)} onInspect={()=>act(inspect)}/>
    {generation&&<div className={`${panel} space-y-3`}><p className="whitespace-pre-wrap text-base text-cyan-100">{generation.text??generation.generated_text??generation.continuation}</p>{trace.length>0&&<><label className="block text-xs text-slate-400">{t('Token généré','Generated token')} {Math.min(traceIndex+1,trace.length)} / {trace.length}<input aria-label={t('Étape de génération','Generation step')} type="range" min="0" max={trace.length-1} step="1" value={Math.min(traceIndex,trace.length-1)} onChange={event=>setTraceIndex(Number(event.target.value))} className="mt-2 block w-full accent-cyan-400"/></label><TokenStrip ids={step?.context_ids} pieces={step?.context_tokens||step?.context_pieces} label={t('Contexte utilisé','Context used')}/><div className="space-y-1">{generationCandidates.slice(0,8).map((item:any)=><div key={item.id} className="flex items-center gap-2 text-xs"><span className="w-28 truncate font-mono">{item.token??vocab[item.id]??item.id}</span><div className="h-2 flex-1 rounded bg-slate-800"><div className="h-full rounded bg-cyan-500" style={{width:`${Math.max(0,Math.min(1,item.probability))*100}%`}}/></div><span className="w-16 text-right">{(item.probability*100).toFixed(2)}%</span></div>)}</div><p className="text-xs text-slate-400">{t('Le modèle propose une distribution pour le prochain token, puis la génération recommence avec le token retenu.','The model proposes a distribution for the next token, then generation restarts with the selected token.')}</p></>}</div>}
    {(generation||inspection)&&<ObservationGuide chapterId={chapterId} place="generation" locale={locale}/>}
  </div>
  const mechanisms = <div className={panel}>
    {analysis&&captures.length>0&&<button className={`${button} mb-3`} onClick={()=>setViewingCaptures(previous=>!previous)}>{viewingCaptures?t('Voir le calcul pour le texte saisi','View computation for the entered text'):t('Revoir les captures d’entraînement','Review training captures')}</button>}
    {activeObservation&&<LessonMechanismObservation key={run?.id} chapterId={chapterId} observation={activeObservation} result={run?.result} graph={run?.request?.graph||project.graph} locale={locale} vocabulary={vocab}/>}
    {(!analysis||viewingCaptures)&&captures.length>0&&<CaptureTimeline observations={captures} index={captureIndex} locale={locale} onChange={setCaptureIndex} loading={replay.loading} error={replay.error} onRetry={replay.retry} minimal/>}
    {!activeObservation&&<p className="text-sm text-slate-400">{t('Les calculs enregistrés apparaissent pendant l’entraînement.','Recorded computations appear during training.')}</p>}
  </div>
  const renderStep = (index:number,children:ReactNode) => <ChapterStep number={index+1} title={steps[index]?.title||''}>{index===3&&<ExperimentReadout chapterId={chapterId} locale={locale}/>}{children}</ChapterStep>

  if(lesson.mode==='tokenizer')return <div className="space-y-3" data-testid="language-workshop">{errorContent}
    {renderStep(0,<LanguageLessonData part="corpus" chapterId={chapterId} task={project.task} locale={locale} onChange={task=>update({task:lessonProjectDefaults({...project,task}).task})}/>)}
    {renderStep(1,<LanguageLessonData part="tokenizer" chapterId={chapterId} task={project.task} locale={locale} onChange={task=>update({task:lessonProjectDefaults({...project,task}).task})}/>)}
    {renderStep(2,<div className={panel}>{preparing&&<p role="status" className="text-xs text-cyan-200">{t('Découpage du texte…','Tokenizing text…')}</p>}{previewError&&<p role="alert" className="text-sm text-rose-200">{previewError}</p>}<LanguagePreparedData data={data} chapterId={chapterId} locale={locale}/></div>)}
    {renderStep(3,<div className={panel}>{data?.tokenizer&&<><p className="whitespace-pre-wrap rounded bg-slate-950 p-3 text-sm text-cyan-100">{data.tokenizer.decoded}</p><p className="mt-2 text-xs text-slate-400">{data.tokenizer.decoded===data.tokenizer.text?t('Le texte reconstruit est identique au texte de départ.','Reconstructed text matches the input.'):t('La reconstruction diffère : examiner les tokens inconnus.','Reconstruction differs: inspect unknown tokens.')}</p><ObservationGuide chapterId={chapterId} place="mechanism" locale={locale}/></>}</div>)}{conclusion}
  </div>
  if(lesson.mode==='runtime')return <div className="space-y-3" data-testid="language-workshop">{errorContent}{renderStep(0,chooseModel)}<LanguageRuntimeLesson key={run?.id||'empty'} chapterId={chapterId} run={run} runs={savedRuns} locale={locale} onError={setError}/>{conclusion}</div>
  if(lesson.mode==='delivery')return <div className="space-y-3" data-testid="language-workshop">{errorContent}
    {renderStep(0,chooseModel)}
    {renderStep(1,<div className={panel}><p className="mb-3 text-sm text-slate-300">{t('Générer une réponse de référence avec le modèle choisi. La vérification réutilise exactement les mêmes options, avec une sélection déterministe.','Generate a reference response using the selected model. Verification reuses identical options with deterministic selection.')}</p>{generator}</div>)}
    {renderStep(2,<div className={panel}>{canUseCheckpoint&&run?<><a className={`${button} inline-block`} href={api.educationExportUrl(run.id)}>{t('Télécharger le modèle','Download model')}</a><button className={`${button} ml-3`} disabled={!generation} onClick={()=>{const options={...inferenceOptions(),prompt,max_new_tokens:Number(generationOptions.max_new_tokens),temperature:Number(generationOptions.temperature),seed:Number(generationOptions.seed)};const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(options,null,2)],{type:'application/json'}));link.download='options.json';link.click();URL.revokeObjectURL(link.href)}}>{t('Télécharger les options de référence','Download reference options')}</button><p className="mt-3 text-xs text-slate-400">{t('L’archive contient les poids, le graphe, le tokenizer et le script de génération. Le vocabulaire peut contenir des fragments des textes utilisés.','The archive contains weights, graph, tokenizer and generation script. Vocabulary can contain fragments of training texts.')}</p></>:<p className="text-sm text-slate-400">{t('Choisir un modèle sauvegardé.','Choose a saved model.')}</p>}</div>)}
    {renderStep(3,<div className={`${panel} space-y-3`}><p className="text-sm text-slate-300">{t('Extraire l’archive, remplacer options.json par les options de référence, puis exécuter dans un environnement Python avec PyTorch :','Extract the archive, replace options.json with the reference options, then run in a Python environment with PyTorch:')}</p><pre className="rounded bg-slate-950 p-3 text-xs">python generate.py options.json</pre><label className="block text-xs text-slate-300">{t('Résultat JSON obtenu après rechargement','JSON result obtained after reloading')}<textarea className={`${field} mt-1`} rows={3} value={externalResult} onChange={event=>{setExternalResult(event.target.value);setReloadComparison(undefined)}}/></label><button className={button} disabled={!generation||!externalResult} onClick={()=>{try{const result=JSON.parse(externalResult);if(!Array.isArray(result.generated_ids)||!Array.isArray(generation?.generated_ids))throw new Error(t('Le résultat doit contenir generated_ids.','Result must contain generated_ids.'));setReloadComparison(JSON.stringify(result.generated_ids)===JSON.stringify(generation.generated_ids)?t('Les tokens générés sont identiques à la référence.','Generated tokens match the reference.'):t('Les tokens diffèrent. Comparer les options et le modèle rechargé.','Tokens differ. Compare options and the reloaded model.'))}catch(problem){setError(api.educationError(problem))}}}>{t('Comparer avec la référence','Compare with reference')}</button>{reloadComparison&&<p role="status" className="text-sm text-cyan-100">{reloadComparison}</p>}<ObservationGuide chapterId={chapterId} place="delivery" locale={locale}/></div>)}{conclusion}
  </div>
  if(lesson.mode==='project')return <div className="space-y-3" data-testid="language-workshop">{errorContent}
    {renderStep(0,<label className={`${panel} block text-sm text-slate-300`}>{t('Quel problème le démonstrateur doit-il résoudre ?','What problem should the demonstrator solve?')}<textarea rows={2} className={`${field} mt-2`} value={objective} onChange={event=>setObjective(event.target.value)}/></label>)}
    {renderStep(1,chooseModel)}
    {renderStep(2,generator)}
    {renderStep(3,<div className={`${panel} space-y-3`}><label className="block text-sm text-slate-300">{t('Exemples d’évaluation : entrée, réponse attendue et résultat observé','Evaluation examples: input, expected answer and observed result')}<textarea rows={4} value={evaluationText} onChange={event=>setEvaluationText(event.target.value)} className={`${field} mt-2`}/></label><p className="text-xs text-slate-400">{t('Inclure des cas réussis et des échecs. Le problème et les observations sont enregistrés automatiquement dans cette installation.','Include successes and failures. The objective and observations are saved automatically in this installation.')}</p><ObservationGuide chapterId={chapterId} place="project" locale={locale}/><div className="flex gap-3"><a className={button} href="?view=projects">{t('Projets LLM','LLM Projects')} →</a><a className={button} href="?view=tools">{t('Outils LLM','LLM Tools')} →</a></div></div>)}{conclusion}
  </div>
  return <div className="space-y-3" data-testid="language-workshop">{errorContent}
    {renderStep(0,<div className="space-y-3">{lesson.mode==='adaptation'?chooseModel:reuseConstruction}{lesson.mode==='adaptation'?<LanguageAdaptationData chapterId={chapterId} task={project.task} locale={locale} onChange={task=>update({task})}/>:<LanguageLessonData chapterId={chapterId} task={project.task} locale={locale} onChange={task=>update({task:lessonProjectDefaults({...project,task}).task})}/>}{preparing&&<p role="status" className="text-xs text-cyan-200">{t('Préparation des exemples…','Preparing examples…')}</p>}{previewError&&<p role="alert" className="text-sm text-rose-200">{previewError}</p>}{lesson.mode==='adaptation'&&Number(data?.unknown_assistant_targets)>0&&<p role="alert" className="rounded-lg border border-amber-700 p-3 text-xs text-amber-200">{t('Le tokenizer de base ne connaît pas certains tokens des réponses','The base tokenizer does not cover some answer tokens')} : {data?.unknown_assistant_targets} / {data?.assistant_targets}. {t('Choisir une base dont le vocabulaire couvre ces réponses.','Choose a base whose vocabulary covers these answers.')}</p>}<LanguagePreparedData data={data} chapterId={chapterId} locale={locale}/></div>)}
    {renderStep(1,<div className="space-y-3">{lesson.mode==='adaptation'?<p className={`${panel} text-sm text-slate-300`}>{lesson.instruction[locale]}</p>:<>{chapterId==='37'&&<TechniqueOptions chapterId={chapterId} optionKeys={['dense','hybrid']} locale={locale}/>}<ol className="list-decimal space-y-2 pl-5 text-sm leading-relaxed text-slate-300">{languageConstruction(chapterId,locale,{vocabSize:preparedVocabulary,contextLength:preparedContext}).map((line,index)=><li key={index}>{line}</li>)}</ol>{['11','18','26','34'].includes(chapterId)&&<button className={`${button} border-cyan-800`} disabled={busy||running||!project.graph.nodes.length} onClick={()=>act(addTransformerStage)}>{chapterId==='18'?t('Ajouter un étage identique · facultatif','Add an identical stage · optional'):t('Ajouter un étage identique','Add an identical stage')}</button>}{(lesson.focusKinds.length>0||['12','14'].includes(chapterId))?<div className="grid items-start gap-3 grid-cols-[minmax(0,1fr)_250px]"><LessonLanguageGraph graph={project.graph} locale={locale} chapterId={chapterId} focusKinds={lesson.focusKinds} selectedNode={selectedNode} onSelectNode={setSelectedNode} onAddNode={addNode} onConnect={(sourceId,targetId,port)=>connect({source:sourceId,target:targetId,targetHandle:port,sourceHandle:null})} onGraphChange={graph=>update({graph})} errorNodeId={typeof run?.error==='object'?run.error.node_id:undefined}/><aside className={`${panel} space-y-3`}>{selected?<><h3 className="text-sm font-semibold text-cyan-100">{labels[selected.kind]}</h3><div className="space-y-2">{(PARAMETERS[selected.kind]||[]).map(key=><label key={key} className="block text-xs text-slate-300">{paramLabel(key)}<input aria-label={paramLabel(key)} type="number" step="any" className={`${field} mt-1`} value={String(selected.params[key]??'')} onChange={event=>updateParam(key,numericValue(event.target.value))}/>{['embedding_dim','eps','heads','rotary_dim','base','repeats','window_size','block_size'].includes(key)&&<LanguageFieldHelp name={key} locale={locale} parameter/>}{['05','06'].includes(chapterId)&&key==='vocab_size'&&<span className="mt-1 block text-slate-400">{preparedVocabulary?t(`Textes préparés : ${preparedVocabulary} tokens. Saisir ${preparedVocabulary}.`,`Prepared texts: ${preparedVocabulary} tokens. Enter ${preparedVocabulary}.`):t('La taille du vocabulaire apparaît après la préparation des textes à l’étape 1.','Vocabulary size appears after text preparation in step 1.')}</span>}</label>)}{['activation','expert_bank'].includes(selected.kind)&&<label className="block text-xs text-slate-300">Activation<select className={`${field} mt-1`} value={String(selected.params[selected.kind==='expert_bank'?'activation':'name']||'')} onChange={event=>updateParam(selected.kind==='expert_bank'?'activation':'name',event.target.value)}><option value="">{t('Choisir…','Choose…')}</option><option value="relu">ReLU</option><option value="gelu">GELU</option><option value="silu">SiLU</option><option value="sigmoid">Sigmoid</option><option value="tanh">Tanh</option></select></label>}{['linear','router','latent_expand','causal_conv'].includes(selected.kind)&&<label className="flex gap-2 text-xs text-slate-300"><input type="checkbox" checked={selected.params.bias!==false} onChange={event=>updateParam('bias',event.target.checked)}/>{t('Biais','Bias')}</label>}</div>{flattenHelp}<AdvancedOperationHelp kind={selected.kind} locale={locale}/><TechniqueOptions chapterId={['layer_norm','rms_norm'].includes(selected.kind)?'15':chapterId} optionKeys={operationOptions} locale={locale} compact/><button className={`${button} w-full`} onClick={()=>{const id=uid();update(current=>({graph:{...current.graph,nodes:[...current.graph.nodes,{...copy(selected),id,position:{x:(selected.position?.x||0)+60,y:(selected.position?.y||0)+180}}]}}));setSelectedNode(id)}}>{t('Dupliquer la brique','Duplicate brick')}</button><button className={`${button} w-full text-rose-200`} onClick={()=>{update(current=>({graph:{nodes:current.graph.nodes.filter(node=>node.id!==selected.id),edges:current.graph.edges.filter(edge=>edge.source!==selected.id&&edge.target!==selected.id)}}));setSelectedNode(undefined)}}>{t('Retirer la brique','Remove brick')}</button></>:<p className="text-xs text-slate-400">{t('Sélectionner une brique pour régler ses dimensions.','Select a brick to set its dimensions.')}</p>}</aside></div>:<p className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs text-slate-300">{project.graph.nodes.length?`${project.graph.nodes.length} ${t('opérations reprises. La construction reste celle de la référence.','reused operations. Construction stays the same as the baseline.')}`:t('Choisir une construction à reprendre ci-dessus.','Choose a construction to reuse above.')}</p>}</>}</div>)}
    {renderStep(2,<div className="grid grid-cols-[minmax(280px,360px)_minmax(0,1fr)] items-start gap-3">{trainingControls}<div className="space-y-3">{trainingResult}{chapterId==='13'&&canUseCheckpoint&&<div className={panel}><p className="mb-2 text-xs text-slate-400">{t('Pour reprendre les poids et l’optimiseur, augmenter le budget total puis continuer.','To resume weights and optimizer, increase the total budget, then continue.')}</p><button className={button} disabled={busy||running} onClick={()=>act(()=>start(run!.id))}>{t('Continuer l’entraînement','Continue training')}</button></div>}{compareControls}</div></div>)}
    {renderStep(3,<div className="space-y-3">{generator}{mechanisms}</div>)}
    {conclusion}
  </div>
}
