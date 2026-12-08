import { GuidedExperiment, ExperimentReadout } from './ChapterActivityGuide'
import { useEffect, useMemo, useRef, useState } from 'react'
import ReactFlow, { Background, Handle, Position, applyNodeChanges, applyEdgeChanges, type NodeProps, type Connection } from 'reactflow'
import 'reactflow/dist/style.css'
import FlowControls from './FlowControls'
import { CHAPTERS, CURRICULUM_VERSION } from '../content/curriculum'
import * as api from '../services/education'
import { useLocale, LanguageSelect } from '../context/LocaleContext'
import { DatasetInspector, DecisionMap, FailureHint } from './EducationObservations'
import LanguageWorkshop from './LanguageWorkshop'
import EducationAchievements from './EducationAchievements'
import ResumeVerification from './ResumeVerification'
import NeuronNetwork, { neuronStructure, type NeuronSelection } from './NeuronNetwork'
import WeightUpdateInspector from './WeightUpdateInspector'
import ChapterTwoConfiguration from './ChapterTwoConfiguration'
import TrainingBatchOverview from './TrainingBatchOverview'
import TrainingStatus from './TrainingStatus'
import TrainingTensorExplorer from './TrainingTensorExplorer'
import CaptureTimeline from './CaptureTimeline'
import useCaptureReplay from './useCaptureReplay'
import useCurriculumPersistence from './useCurriculumPersistence'
import { useChapterState } from './useChapterState'
import { getCurriculumState, peekCurriculumState, subscribeCurriculumState, getChapterProgress, markChapterVisited, selectChapterRun, retryCurriculumState, stageChapterProgress, flushCurriculumState } from '../services/curriculumProgress'
import LearningData from './LearningData'
import PredictionCalculation from './PredictionCalculation'
import LearningTrainingControls from './LearningTrainingControls'
import LearningUpdateExplorer, { LearningUpdateGuide } from './LearningUpdateExplorer'
import CapturedBatch from './CapturedBatch'
import NumericRunComparison from './NumericRunComparison'
import ChapterFourDrawings from './ChapterFourDrawings'
import Curves from './NumericMetrics'
import { localizeError } from '../utils/error-messages'
import PersonalExamples from './PersonalExamples'
import DigitDrawing from './DigitDrawing'
import ImageAugmentation from './ImageAugmentation'
import GrayscaleImage from './GrayscaleImage'
import { imageMetadata, isMnistDataset, imageClassLabel } from '../utils/image-datasets'
import ChapterIntroduction from './ChapterIntroduction'
import { ChapterStep, ChapterJourneyNav, ChapterConclusion, chapterJourneySteps } from './ChapterJourney'
import CurriculumContinuation from './CurriculumContinuation'
import CurriculumIndex from './CurriculumIndex'
import { ObservationGuide, TechniqueOptions } from './ChapterTeaching'
import { CURRICULUM_THEMES } from '../content/curriculum-themes'
import { NumericComponentGuide, NumericTutorialSteps } from './NumericLearningGuide'
import { NUMERIC_NORMALIZATION_LABELS, type NumericTutorialField } from '../content/numeric-tutorial'
import { numericSettingsIssues, type NumericSettingField } from '../utils/numeric-settings'
import { RECOMMENDED_IMAGE_AUGMENTATION } from '../utils/image-augmentation'
import { GENERALIZATION_VARIANTS, generalizationBaseline, generalizationVariant, generalizationConfiguration, latestGeneralizationRun, type GeneralizationVariant } from '../utils/generalization-study'
import { openEducationEvidence, useEducationEvidence, useEducationProject } from './educationEvidence'
import type { EducationGraph, EducationNode, EducationProject, EducationRun } from '../services/education'

const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-slate-100 hover:border-cyan-400 disabled:opacity-40'
const field = 'w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm text-slate-100'
const panel = 'min-w-0 rounded-2xl border border-slate-800 bg-slate-900/50 p-3'
const DRAFT_KEY = 'llmlab-education-draft:'
const STUDY_BASELINE_KEY = 'llmlab-education-study-baseline:04:'
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v))
const uid = () => globalThis.crypto?.randomUUID?.() || `n${Date.now()}${Math.random().toString(16).slice(2)}`
const runningStatus = (status:string) => ['queued','running','starting','stopping'].includes(status)
const emptyProject = (chapter: string): EducationProject => ({ chapter_id: chapter, curriculum_version: CURRICULUM_VERSION, name: '', graph: { nodes: [], edges: [] }, task: chapter==='01'?{dataset:'mnist'}:{}, training: {} })
function readDraft(id: string): EducationProject {
  try { const draft = JSON.parse(localStorage.getItem(DRAFT_KEY + id) || 'null'); if (draft?.chapter_id === id && Array.isArray(draft.graph?.nodes)) return draft } catch { /* Corrupt local storage does not prevent a new draft. */ }
  return emptyProject(id)
}
function revealElement(id: string) {
  const element = document.getElementById(id)
  for (let parent = element?.parentElement; parent; parent = parent.parentElement) {
    if (parent instanceof HTMLDetailsElement) parent.open = true
  }
  return element
}
function studyTask(task: EducationProject['task']): EducationProject['task'] {
  const defaults = isMnistDataset(task.dataset)
    ? { normalization: 'unit', noise: 0, train_fraction: .9, validation_fraction: .1, augmentation: { ...RECOMMENDED_IMAGE_AUGMENTATION } }
    : { normalization: 'unit', noise: 0, train_fraction: .7, validation_fraction: .15 }
  return { ...defaults, ...task }
}
function numericGraphIdentity(graph:EducationGraph):string { return JSON.stringify({nodes:graph.nodes.map(({position,...node})=>node).sort((a,b)=>a.id.localeCompare(b.id)),edges:[...graph.edges].sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)))}) }
function studyBaselineKey(project:EducationProject):string { return STUDY_BASELINE_KEY+(project.id?`project:${project.id}`:`graph:${numericGraphIdentity(project.graph)}`) }
function readStudyBaseline(project:EducationProject):EducationProject|undefined {
  if(project.chapter_id!=='04')return
  try {const baseline=JSON.parse(localStorage.getItem(studyBaselineKey(project))||'null');if(baseline?.chapter_id==='04'&&Array.isArray(baseline.graph?.nodes)&&Array.isArray(baseline.graph?.edges)&&baseline.task&&baseline.training)return baseline} catch { /* An unavailable reference does not prevent opening the draft. */ }
}
function writeStudyBaseline(project:EducationProject,baseline?:EducationProject) {
  if(project.chapter_id!=='04'||!baseline)return
  try {localStorage.setItem(studyBaselineKey(project),JSON.stringify(baseline))} catch { /* Keep the current reference usable if browser storage is unavailable. */ }
}
function graphEstimate(graph: EducationGraph): number { return graph.nodes.reduce((sum, node) => sum + (node.kind === 'linear' ? Number(node.params.in_features || 0) * Number(node.params.out_features || 0) + (node.params.bias === false ? 0 : Number(node.params.out_features || 0)) : 0), 0) }
function learningTask(task: EducationProject['task']): EducationProject['task'] {
  if (isMnistDataset(task.dataset)) return { dataset: task.dataset, normalization: 'unit', noise: 0, train_fraction: .9, validation_fraction: .1, augmentation: { ...RECOMMENDED_IMAGE_AUGMENTATION } }
  return { ...task, normalization: task.normalization || 'unit', noise: task.noise ?? 0, train_fraction: task.train_fraction ?? .7, validation_fraction: task.validation_fraction ?? .15 }
}
type Block = { id: string; name: string; version: number; graph: EducationGraph }
function readBlocks(): Block[] { try { return JSON.parse(localStorage.getItem('llmlab-education-blocks') || '[]') } catch { return [] } }
function EducationalNode({ data, selected }: NodeProps) {
  return <div className={`min-w-[155px] rounded-xl border-2 px-4 py-3 text-slate-100 ${data.error ? 'border-rose-400 bg-rose-950' : selected ? 'border-cyan-300 bg-slate-800' : 'border-slate-600 bg-slate-900'}`}>
    {data.kind !== 'input' && <Handle type="target" position={Position.Left} />}
    <strong className="text-sm">{data.title}</strong><div className="mt-1 font-mono text-xs text-cyan-200">{data.summary}</div>
    <div className="mt-1 max-w-[130px] truncate text-[10px] text-slate-500">{data.id}</div><Handle type="source" position={Position.Right} />
  </div>
}
const nodeTypes = { educational: EducationalNode }

function NumericArray({ values, label, t }: { values: unknown; label: string; t: (fr:string,en:string) => string }) {
  const [selected, setSelected] = useState(0)
  const numbers = useMemo(() => {
    const flatten = (value:any):(number|null)[] => Array.isArray(value)?value.flatMap(flatten):value===null?[null]:typeof value==='number'?[Number.isFinite(value)?value:null]:value&&typeof value==='object'&&'values' in value?flatten(value.values):[]
    return values===null||values===undefined?[]:flatten(values)
  }, [values])
  if (!numbers.length) return null
  const max = Math.max(...numbers.slice(0,512).map(value=>typeof value==='number'?Math.abs(value):0), 1e-12)
  return <div className="min-w-0"><p className="mb-1 text-xs text-slate-300">{label} <span className="text-slate-500">({numbers.length})</span></p><div aria-label={label} className="flex max-h-24 flex-wrap gap-px overflow-auto">{numbers.slice(0, 512).map((value, i) => <button type="button" onClick={() => setSelected(i)} aria-label={`${label} ${i}: ${value===null?t('non fini','nonfinite'):value}`} key={i} title={`${i}: ${value===null?t('non fini','nonfinite'):value}`} style={{ background: value===null?'#475569':value >= 0 ? `rgba(34,211,238,${.12 + Math.abs(value) / max * .88})` : `rgba(251,113,133,${.12 + Math.abs(value) / max * .88})` }} className="h-3 w-3 focus:ring-2 focus:ring-white" />)}</div><p className="mt-1 font-mono text-[10px] text-slate-400">{t('Index dans l’extrait', 'Index in excerpt')}: {Math.min(selected,numbers.length-1)} · {t('Valeur', 'Value')}: {numbers[Math.min(selected,numbers.length-1)]===null?t('non fini','nonfinite'):numbers[Math.min(selected,numbers.length-1)]?.toPrecision(6)}{numbers.length > 512 && <> · {t('Aperçu des 512 premières valeurs', 'Preview of the first 512 values')}</>}</p></div>
}

export default function CurriculumLab({ chapterId, onChapter }: { chapterId?: string; onChapter?: (id: string) => void }) {
  const { locale, t } = useLocale('fr')
  const [activeId, setActiveId] = useState(chapterId)
  const [project, setProject] = useState<EducationProject>(() => readDraft(chapterId || '01'))
  const [projects, setProjects] = useState<EducationProject[]>([])
  const [selectedNode, setSelectedNode] = useState<string>()
  const [error, setError] = useState(''), [saved, setSaved] = useState(false), [busy, setBusy] = useState(false)
  const [conflict, setConflict] = useState<EducationProject>()
  const [blocks, setBlocks] = useState<Block[]>(readBlocks), [blockName, setBlockName] = useState('')
  const [blockNodeIds, setBlockNodeIds] = useState<string[]>([])
  const [runs, setRuns] = useState<EducationRun[]>([]), [run, setRun] = useState<EducationRun>(), [compareId, setCompareId] = useState(''), [comparison, setComparison] = useState<EducationRun>()
  const [comparisonReport,setComparisonReport] = useState<Record<string,any>>()
  const comparisonEpoch=useRef(0)
  useEffect(()=>{comparisonEpoch.current++;setComparison(undefined);setComparisonReport(undefined);setCompareId('')},[run?.id])
  const [startError,setStartError]=useState('')
  useEffect(()=>setStartError(''),[run?.id,activeId])
  const [preview, setPreview] = useState<Record<string, any>>()
  const [runDataset, setRunDataset] = useState<Record<string, any>>()
  const [observationIndex, setObservationIndex] = useState(''), [layerIndex, setLayerIndex] = useState('0')
  const [startingTraining,setStartingTraining]=useState(false)
  const [loadingTestImage,setLoadingTestImage]=useState(false)
  const baselineMemory=useChapterState<EducationProject|null>('04',`baseline:${project.id||'draft'}`,readStudyBaseline(project)||null,{enabled:activeId==='04',localStorageKey:studyBaselineKey(project)})
  const studyBaseline=baselineMemory.value||undefined
  const setStudyBaseline=(value:EducationProject|undefined)=>baselineMemory.setValue(value||null)
  const [studyChange,setStudyChange]=useState<GeneralizationVariant|'capacity'|'weight_decay'>('none')
  const [studyDetails,setStudyDetails]=useState<Record<string,EducationRun>>({})
  const [studyChecks,setStudyChecks]=useState<Record<string,Record<string,any>>>({})
  const [studyLoadError,setStudyLoadError]=useState(''),[studyReload,setStudyReload]=useState(0)
  const [studyWidth,setStudyWidth]=useState('32'),[studyNextWidth,setStudyNextWidth]=useState('32')
  const studyDropout=.2
  const [studyDecay,setStudyDecay]=useState('0.01')
  const [collectionIndex,setCollectionIndex]=useState(0)
  const [studyProblem,setStudyProblem]=useState('')
  useEffect(()=>{setStudyChange('none');setCollectionIndex(0);setStudyProblem('')},[activeId])
  const testImageOffset=useRef(0)
  const [editingSample, setEditingSample] = useState<number>()
  const [pixels, setPixelsState] = useState<number[]>(Array(784).fill(0)), [sampleLabel, setSampleLabel] = useState(''), [sampleSplit, setSampleSplit] = useState<'train'|'validation'|'test'>('train')
  const [pointX, setPointXState] = useState(''), [pointY, setPointYState] = useState(''), [prediction, setPrediction] = useState<Record<string, any>>()
  const [predictedInput, setPredictedInput] = useState<number[]>()
  const [selectedImageLabel,setSelectedImageLabel] = useState<number>()
  const [expectedDigit,setExpectedDigit] = useState('')
  const [personalPixels,setPersonalPixels] = useState<number[]>(Array(784).fill(0))
  const [personalX,setPersonalX] = useState(''), [personalY,setPersonalY] = useState('')
  const [sampleNotice,setSampleNotice] = useState(''), [sampleError,setSampleError] = useState('')
  const [predicting,setPredicting] = useState(false), [predictionError,setPredictionError] = useState('')
  const predictionEpoch = useRef(0), pendingPrediction = useRef(0), runSelection = useRef(0), projectSession = useRef(0)
  const invalidatePrediction = () => {predictionEpoch.current++;setPrediction(undefined);setPredictedInput(undefined);setPredictionError('');setNumericSource(source=>source==='prediction'?'architecture':source)}
  const setPixels = (value:number[]) => {invalidatePrediction();setSelectedImageLabel(undefined);setExpectedDigit('');setPixelsState(value)}
  const setPointX = (value:string) => {invalidatePrediction();setPointXState(value)}
  const setPointY = (value:string) => {invalidatePrediction();setPointYState(value)}
  const currentPrediction=prediction?._runId===run?.id&&prediction?._inputVersion===predictionEpoch.current?prediction:undefined
  const [preparing,setPreparing] = useState(false)
  const [datasetError,setDatasetError] = useState<{version:number;message:string}>()
  const datasetContext = useRef({key:'',version:0})
  const datasetKey=JSON.stringify([project.chapter_id,project.id,project.task,project.training.seed])
  if(datasetContext.current.key!==datasetKey)datasetContext.current={key:datasetKey,version:datasetContext.current.version+1}
  const visiblePreview=preview?._contextVersion===datasetContext.current.version?preview:undefined
  const projectImage=imageMetadata(project.task.dataset||'mnist',visiblePreview?.image)
  const predictionDataset=activeId&&['01','02','03','04'].includes(activeId)?'mnist':run?.request?.task?.dataset||project.task.dataset||'mnist'
  const predictionImage=imageMetadata(predictionDataset,runDataset?.image)
  const classLabel=(value:number,dataset:unknown=predictionDataset)=>imageClassLabel(dataset,value,locale)
  useEffect(()=>{invalidatePrediction();setSelectedImageLabel(undefined);setExpectedDigit('');setPixelsState(Array(predictionImage.width*predictionImage.height).fill(0))},[predictionDataset,run?.id,activeId])


  const [numericSource,setNumericSource] = useState<'architecture'|'capture'|'prediction'>('architecture')
  const [neuronInspection,setNeuronInspection] = useState<Record<string,any>>()
  const [inspectionArtifact,setInspectionArtifact] = useState('')
  const [showCapturedNeurons,setShowCapturedNeurons] = useState(false)
  useEffect(()=>setShowCapturedNeurons(false),[run?.id])
  const currentRunRef=useRef(run);currentRunRef.current=run
  const currentGraphMatches=!!run?.request?.graph&&numericGraphIdentity(project.graph)===numericGraphIdentity(run.request.graph)
  const neuronRecords=(run?.events||[]).filter(event=>event.type==='inference'&&event.mode==='inspect-neuron'&&event.artifact)
  useEffect(()=>{predictionEpoch.current++;pendingPrediction.current++;setPredicting(false);setLoadingTestImage(false);testImageOffset.current=0;setPredictionError('');setNeuronInspection(undefined);setInspectionArtifact('');setNumericSource('architecture');setPrediction(undefined);setPredictedInput(undefined)},[run?.id])
  const [progress, setProgress] = useState<Record<string,{visited?:boolean;attempts?:string[]}>>(() => { try { return JSON.parse(localStorage.getItem('llmlab-education-progress') || '{}') } catch { return {} } })
  const [achievementRevision,setAchievementRevision] = useState(0)
  const editGeneration = useRef(0)
  const [progressError,setProgressError]=useState(false),[resumeChapter,setResumeChapter]=useState<string>()
  const chapter = CHAPTERS.find(item => item.id === activeId)
  const studyReference=activeId==='04'?generalizationBaseline(studyBaseline||readStudyBaseline(project)||{...project,task:studyTask(project.task)}):undefined
  const studyReferenceRef=useRef(studyReference);studyReferenceRef.current=studyReference
  const studyLabels={none:t('Référence','Baseline'),dropout:t('Dropout seul','Dropout only'),augmentation:t('Variations d’images seules','Image variations only')}
  const studyRecords=runs.map(item=>run&&item.id===run.id?run:item)
  if(run&&!studyRecords.some(item=>item.id===run.id))studyRecords.unshift(run)
  const studyCases=studyReference?GENERALIZATION_VARIANTS.map(kind=>{
    let configuration:EducationProject|undefined
    try {configuration=generalizationVariant(studyReference,kind,Number(studyDropout))} catch { /* An incomplete graph is explained when the version is selected. */ }
    const completed=configuration?latestGeneralizationRun(studyRecords,configuration):undefined
    const active=configuration&&run&&runningStatus(run.status)&&run.request&&generalizationConfiguration(run.request)===generalizationConfiguration(configuration)?run:undefined
    return {kind,label:studyLabels[kind],configuration,completed,active,record:active||(completed&&(studyDetails[completed.id]||completed))}
  }):[]
  const studyCompletedIds=studyCases.map(item=>item.completed?.id||'').join(':')
  const [validationScope,setValidationScope] = useState<'data'|'training'>()
  useEffect(()=>setValidationScope(undefined),[activeId])
  const journeySteps = chapter ? chapterJourneySteps(chapter,locale) : []
  const tutorial = chapter?.numericTutorial
  const settingIssues = validationScope ? numericSettingsIssues(project,validationScope) : []
  const settingIssue = (key:NumericSettingField) => settingIssues.find(issue=>issue.field===key)
  const settingProps = (key:NumericSettingField) => ({id:`education-setting-${key}`,'aria-invalid':!!settingIssue(key),'aria-describedby':`education-hint-${key}${settingIssue(key)?` education-error-${key}`:''}`})
  const settingHelp = (key:NumericTutorialField) => {
    const hint = <span id={`education-hint-${key}`} className="mt-1 block text-xs leading-relaxed text-slate-400">{project.task.dataset==='digits'&&key==='normalization'?t('Pixels de 0 à 16. Échelle unité les divise par 16 pour obtenir des valeurs de 0 à 1.','Pixels range from 0 to 16. Unit scale divides by 16 to obtain values from 0 to 1.'):isMnistDataset(project.task.dataset)&&key==='normalization'?t('Pixels de 0 à 255. Échelle unité les divise par 255 pour obtenir des valeurs de 0 à 1.','Pixels range from 0 to 255. Unit scale divides by 255 to obtain values from 0 to 1.'):isMnistDataset(project.task.dataset)&&!project.task.only_personal&&(key==='train_fraction'||key==='validation_fraction')?t('Répartition des 60 000 images officielles d’apprentissage. Exemple : 0,9 pour entraîner et 0,1 pour valider ; les 10 000 images de test restent séparées.','Split of the official 60,000 learning images. Example: 0.9 training and 0.1 validation; the 10,000 test images remain separate.'):tutorial?.fields[key][locale]}</span>
    const folded = chapter?.id==='02'&&['epochs','batch_size','learning_rate','weight_decay','device'].includes(key)
    return <>{folded?<details className="mt-1"><summary className="cursor-pointer text-[11px] text-slate-400">{t('Repère','Hint')}</summary>{hint}</details>:hint}{key!=='test_fraction'&&settingIssue(key)&&<span id={`education-error-${key}`} className="mt-1 block text-xs text-rose-300">{settingIssue(key)!.message[locale]}</span>}</>
  }
  const focusSetting = (key:NumericSettingField) => {const element=revealElement(`education-setting-${key}`);const control=(element?.matches('input,select')?element:element?.querySelector('input,select')) as HTMLElement|null;control?.focus();element?.scrollIntoView?.({block:'center',behavior:'smooth'})}
  const requireSettings = (scope:'data'|'training') => {const issues=numericSettingsIssues(project,scope);setValidationScope(scope);if(!issues.length)return true;window.setTimeout(()=>focusSetting(issues[0].field),0);return false}
  const settingsNotice = (scope:'data'|'training') => validationScope===scope&&settingIssues.length>0?<div role="alert" className="mt-3 rounded-xl border border-rose-700 bg-rose-950/30 p-3 text-sm text-rose-200"><p>{t('Compléter les réglages signalés avant de continuer.','Complete the marked settings before continuing.')}</p><button className={`${button} mt-2`} onClick={()=>focusSetting(settingIssues[0].field)}>{t('Aller au premier réglage à compléter','Go to the first setting to complete')}</button></div>:null
  const numberSetting = (key:Exclude<NumericSettingField,'augmentation'>,label:string,scope:'task'|'training') => <label key={key} className="block text-xs text-slate-300" htmlFor={`education-setting-${key}`}>{label}<input {...settingProps(key)} aria-label={label} type="number" step={['seed','epochs','batch_size'].includes(key)?'1':'any'} value={String(project[scope][key]??'')} onChange={event=>updateProject({[scope]:{...project[scope],[key]:event.target.value===''?'':Number(event.target.value)}})} className={`${field} mt-1 ${settingIssue(key)?'border-rose-500':''}`}/>{settingHelp(key)}</label>
  const currentNode = project.graph.nodes.find(node => node.id === selectedNode)
  const observations = (run?.events || []).filter(event => event.type === 'observation')
  const captureReplay=useCaptureReplay(run,chapter?.id==='02'?observationIndex:'',chapter?.id==='02')
  const observation=captureReplay.observation
  useEffect(()=>{if(chapter?.id==='02'&&observations.length&&(!observationIndex||Number(observationIndex)>observations.length))setObservationIndex('1')},[chapter?.id,run?.id,observations.length])
  const metric = [...(run?.events || [])].reverse().find(event => event.type === 'metric')
  const dataset = (run?.events || []).find(event => event.type === 'dataset')
  const running = !!run && ['queued', 'running', 'starting', 'stopping'].includes(run.status)
  const canUseCheckpoint = !!run&&!running&&(!!run.result?.checkpoint||run.events.some(event=>event.type==='checkpoint'&&!!event.artifact))
  const parameters = graphEstimate(project.graph)
  const inspectionContext=useRef({key:'',version:0})
  const contextKey=JSON.stringify([run?.id,numericGraphIdentity(project.graph),editGeneration.current,numericSource,
    numericSource==='capture'?[observationIndex,observation?._runId,observation?.sample?.inputs]:numericSource==='prediction'?[prediction?._runId,prediction?.predictions?.[0]?.inputs]:[pixels,pointX,pointY]])
  if(inspectionContext.current.key!==contextKey)inspectionContext.current={key:contextKey,version:inspectionContext.current.version+1}
  const visibleNeuronInspection=neuronInspection?._contextVersion===inspectionContext.current.version?neuronInspection:undefined
  const captureReady=!!observation&&observation._runId===run?.id
  const predictionReady=!!currentPrediction
  const numericViewDataset = currentGraphMatches && (numericSource==='capture'&&captureReady || numericSource==='prediction'&&predictionReady) ? run?.request?.task.dataset : project.task.dataset||'mnist'
  const neuronSourceReady=numericSource==='architecture'||numericSource==='capture'&&captureReady||numericSource==='prediction'&&predictionReady
  const persistence=useCurriculumPersistence<EducationProject>({
    chapterId:activeId||project.chapter_id,project,setProject,storageKey:DRAFT_KEY+(activeId||project.chapter_id),
    enabled:!!activeId&&Number(activeId)<5,
    saveProject:async value=>{
      const baseline=value.chapter_id==='04'?clone(studyReferenceRef.current||generalizationBaseline(value)):undefined
      const result=await api.saveEducationProject({...value,name:value.name||CHAPTERS.find(item=>item.id===value.chapter_id)?.title[locale]||value.chapter_id})
      if(baseline&&result.id){
        writeStudyBaseline(result,baseline)
        stageChapterProgress('04',{[`baseline:${result.id}`]:baseline})
        void flushCurriculumState().catch(()=>setProgressError(true))
      }
      setProjects(previous=>[result,...previous.filter(item=>item.id!==result.id)])
      return result
    },
    onRestore:()=>{
      projectSession.current++;runSelection.current++;setBusy(false);setStartingTraining(false);invalidatePrediction();setRun(undefined);setRuns([])
      setObservationIndex('');setRunDataset(undefined);setSelectedNode(undefined);setSaved(true);setError('');setConflict(undefined)
    },
  })

  const achievementRefresh = `${run?.id}:${run?.status}:${running?'active':run?.events?.length}:${achievementRevision}`
  const openEvidence = (id:string) => { void openEducationEvidence(id).catch(problem=>setError(api.educationError(problem))) }
  useEducationEvidence(activeId && Number(activeId)<5 ? activeId : undefined,(savedProject,savedRun)=>{projectSession.current++;setBusy(false);setStartingTraining(false);runSelection.current++;persistence.restore({...savedProject,...(savedRun.request?{graph:clone(savedRun.request.graph),task:clone(savedRun.request.task),training:clone(savedRun.request.training)}:{})},{dirty:true});setRun(savedRun);setRuns(previous=>[savedRun,...previous.filter(item=>item.id!==savedRun.id)]);setObservationIndex(savedRun.events.some(event=>event.type==='observation')?'1':'');setPrediction(undefined);setError('');void selectChapterRun(savedProject.chapter_id,savedRun.id,savedProject.id).catch(()=>setProgressError(true))},problem=>setError(api.educationError(problem)))
  useEducationProject(activeId && Number(activeId)<5 ? activeId : undefined, savedProject => {projectSession.current++;setBusy(false);setStartingTraining(false);runSelection.current++;persistence.restore(savedProject);setRun(undefined);setRuns([]);setObservationIndex('');setPrediction(undefined);setSelectedNode(undefined);setSaved(true);setError('')}, problem => setError(api.educationError(problem)))
  const updateProject = (update: Partial<EducationProject> | ((current:EducationProject)=>Partial<EducationProject>)) => { if (typeof update!=='function'&&(update.task || update.training && update.training.seed !== project.training.seed)) setPreview(undefined); editGeneration.current += 1; setSaved(false); setProject(previous => ({ ...previous, ...(typeof update==='function'?update(previous):update) })) }
  useEffect(() => { if (chapterId !== undefined && chapterId !== activeId) {projectSession.current++;setBusy(false);setStartingTraining(false); setActiveId(chapterId); setProject(readDraft(chapterId)); setRun(undefined); setRuns([]); setSelectedNode(undefined); setError('') } }, [chapterId])
  useEffect(()=>{
    const sync=()=>{
      const state=peekCurriculumState();if(!state)return
      setProgress(previous=>({...previous,...Object.fromEntries(CHAPTERS.map(item=>[item.id,(state.data[`chapter:${item.id}`]||previous[item.id]||{}) as {visited?:boolean;attempts?:string[]}]))}))
      setResumeChapter(typeof state.data.last_chapter==='string'?state.data.last_chapter:undefined);setProgressError(false)
    }
    let active=true
    const unsubscribe=subscribeCurriculumState(sync)
    void getCurriculumState().then(()=>{if(active)sync()}).catch(()=>{if(active)setProgressError(true)})
    return()=>{active=false;unsubscribe()}
  },[])
  useEffect(()=>{if(activeId)void markChapterVisited(activeId).catch(()=>setProgressError(true))},[activeId])
  useEffect(()=>{if(run?.id&&activeId&&run.project_id)void selectChapterRun(activeId,run.id,run.project_id).catch(()=>setProgressError(true))},[run?.id,activeId])
  useEffect(() => { api.listEducationProjects().then(setProjects).catch(problem => setError(api.educationError(problem))) }, [])
  useEffect(() => {
    if(!activeId||Number(activeId)>=5||!persistence.ready)return
    let active=true
    const selection=runSelection.current,session=projectSession.current,owner=project.id
    void api.listEducationRuns(undefined,activeId).then(async value=>{
      if(!active)return
      const retained=value.filter(item=>item.request?.task.dataset==='mnist')
      setRuns(retained)
      const previous=await getChapterProgress(activeId)
      const candidate=retained.find(item=>item.id===previous.run_id&&item.project_id===owner)||retained.find(item=>item.project_id===owner)
      if(candidate&&!currentRunRef.current&&runSelection.current===selection){
        const latest=await api.getEducationRun(candidate.id)
        if(active&&projectSession.current===session&&runSelection.current===selection&&!currentRunRef.current){setRun(latest);setObservationIndex(latest.events.some(event=>event.type==='observation')?'1':'')}
      }
    }).catch(problem=>{if(active)setError(api.educationError(problem))})
    return()=>{active=false}
  },[activeId,project.id,persistence.ready])
  useEffect(() => {
    if (!running || !run) return
    let active = true
    const poll = async () => { try { const current = await api.getEducationRun(run.id); if (active) { setRun(current); setRuns(previous => [current, ...previous.filter(item => item.id !== current.id)]) } } catch (problem) { if (active) setError(api.educationError(problem)) } }
    const timer = window.setInterval(poll, 750); poll()
    return () => { active = false; window.clearInterval(timer) }
  }, [run?.id, running])
  useEffect(()=>{
    if(activeId!=='04')return
    let active=true
    const records=studyCases.flatMap(item=>item.completed?[item.completed]:[])
    setStudyLoadError('');setStudyChecks({})
    const load=async()=>{
      try {
        const details=await Promise.all(records.map(item=>api.getEducationRun(item.id)))
        if(!active)return
        setStudyDetails(Object.fromEntries(details.map(item=>[item.id,item])))
        const baseline=records.find(item=>item.id===studyCases[0]?.completed?.id)
        if(!baseline)return
        const reports=await Promise.all(records.filter(item=>item.id!==baseline.id).map(async item=>[item.id,await api.getEducationComparison(baseline.id,item.id)] as const))
        if(active)setStudyChecks(Object.fromEntries(reports))
      }catch(problem){if(active)setStudyLoadError(api.educationError(problem))}
    }
    if(records.length)void load()
    return()=>{active=false}
  },[activeId,studyCompletedIds,studyReload])
  useEffect(() => {
    setRunDataset(undefined)
    if (!run || !dataset || ['01','02','03','04'].includes(activeId||'')) return
    let active = true
    if (dataset.artifact) api.getEducationArtifact(run.id,dataset.artifact).then(value => { if (active) setRunDataset(value) }).catch(problem => { if (active) setError(api.educationError(problem)) })
    else setRunDataset(dataset)
    return () => { active = false }
  }, [run?.id,dataset?.artifact])
  const openChapter = (id: string) => {projectSession.current++;setBusy(false);setStartingTraining(false);runSelection.current++; setActiveId(id); setProject(readDraft(id)); setRun(undefined); setRuns([]); setSelectedNode(undefined); setError(''); setConflict(undefined); setPreview(undefined); setComparison(undefined); setCompareId(''); onChapter?.(id) }
  const reuseChapterOne = (source:EducationProject) => {
    projectSession.current++;runSelection.current++;editGeneration.current++
    invalidatePrediction();setBusy(false);setStartingTraining(false);setSelectedNode(undefined);setRun(undefined);setRuns([])
    setObservationIndex('');setPreview(undefined);setRunDataset(undefined)
    setSaved(false);setConflict(undefined);setError('');setValidationScope(undefined)
    persistence.restore({...emptyProject('02'),graph:clone(source.graph),task:clone(source.task),training:clone(source.training)})
  }
  const reuseStudy = (source:EducationProject) => {
    projectSession.current++;runSelection.current++;editGeneration.current++
    const copied={...emptyProject(activeId!),graph:clone(source.graph),task:studyTask(clone(source.task)),training:{...clone(source.training),weight_decay:0}}
    const next=activeId==='04'?generalizationBaseline({...copied,training:{...copied.training,optimizer:'adam',seed:42,epochs:3,batch_size:64,learning_rate:.001}}):copied
    invalidatePrediction();setRun(undefined);setRuns([]);setRunDataset(undefined);setObservationIndex('');setPreview(undefined);setSelectedNode(undefined);setError('');setStartError('');setSaved(false);setStudyChange('none')
    if(activeId==='04')writeStudyBaseline(next,next)
    if(activeId==='04'){studyReferenceRef.current=clone(next);setStudyBaseline(clone(next))}
    persistence.restore(next)
  }
  const applyStudyChange = (change:typeof studyChange=studyChange) => {
    const baseline=studyReference||readStudyBaseline(project)||studyBaseline||clone(project)
    const graph=clone(baseline.graph),training={...clone(baseline.training)}
    const ordered=neuronStructure(graph).nodes
    if(GENERALIZATION_VARIANTS.includes(change as GeneralizationVariant)){
      try{
        const next=generalizationVariant(baseline,change as GeneralizationVariant,Number(studyDropout))
        writeStudyBaseline(project,baseline);writeStudyBaseline(next,baseline)
        setStudyBaseline(baseline);setStudyChange(change);setStudyProblem('');setStartError('')
        updateProject({graph:next.graph,task:next.task,training:next.training});invalidatePrediction()
      }catch(problem){setStudyProblem(problem instanceof Error&&problem.message==='dropout_probability'?t('Le dropout doit être supérieur à 0 et inférieur à 1.','Dropout must be above 0 and below 1.'):t('Une connexion après une couche cachée est nécessaire. Reprendre le réseau de l’étape 1.','A connection after a hidden layer is needed. Reuse the network in step 1.'))}
      return
    }
    if(change==='capacity'){
      const linear=ordered.filter(node=>node.kind==='linear'),width=Number(studyWidth),nextWidth=Number(studyNextWidth)
      if(linear.length<2){setStudyProblem(t('La capacité se règle sur un réseau avec une couche cachée. Reprendre le réseau du chapitre 3.','Capacity is adjusted on a network with a hidden layer. Reuse the chapter 3 network.'));return}
      if(!Number.isSafeInteger(width)||width<1||!Number.isSafeInteger(nextWidth)||nextWidth<1){setStudyProblem(t('Saisir deux dimensions entières positives.','Enter two positive integer dimensions.'));return}
      if(width!==nextWidth){setStudyProblem(t('La couche suivante doit recevoir le même nombre de valeurs que la couche cachée en produit.','The next layer must receive the same number of values produced by the hidden layer.'));return}
      linear[0].params.out_features=width;linear[1].params.in_features=nextWidth
    }else if(change==='weight_decay'){
      const value=Number(studyDecay)
      if(studyDecay===''||!Number.isFinite(value)||value<0){setStudyProblem(t('La régularisation doit être positive ou nulle.','Weight decay must be nonnegative.'));return}
      training.weight_decay=value
    }
    const next={...project,graph,task:clone(baseline.task),training}
    writeStudyBaseline(project,baseline);writeStudyBaseline(next,baseline)
    setStudyBaseline(baseline);setStudyProblem('');setStartError('');updateProject({graph,task:next.task,training});invalidatePrediction()
  }
  const updateStudyTraining = (key:string,value:string|number) => {
    const training={...project.training,[key]:value}
    if(studyReference){
      const baseline={...studyReference,training:{...studyReference.training,[key]:value}}
      writeStudyBaseline(project,baseline);setStudyBaseline(baseline)
    }
    updateProject({training})
  }
  const changeNode = (key: string, value: string | number | boolean) => updateProject({ graph: { ...project.graph, nodes: project.graph.nodes.map(node => node.id === selectedNode ? { ...node, params: { ...node.params, [key]: value } } : node) } })
  const addNode = (kind: EducationNode['kind']) => { const id = uid(); updateProject({ graph: { ...project.graph, nodes: [...project.graph.nodes, { id, kind, params: {}, position: { x: 25 + project.graph.nodes.length % 4 * 205, y: 30 + Math.floor(project.graph.nodes.length / 4) * 110 } }] } }); setSelectedNode(id) }
  const addConnection = ({ source: from, target: to }: Connection) => { if (from && to && !project.graph.edges.some(edge => edge.source === from && edge.target === to)) updateProject({ graph: { ...project.graph, edges: [...project.graph.edges, { source: from, target: to }] } }) }
  const paramLabel = (key: string) => ({ features:t('Nombre d’entrées', 'Input features'),in_features:t('Dimension d’entrée', 'Input dimension'),out_features:t('Nombre de neurones', 'Number of neurons'),p:t('Probabilité de dropout', 'Dropout probability') } as Record<string,string>)[key] || key
  const nodeTitle = (node: EducationNode) => ({ input: t('Entrée', 'Input'), linear: t('Linéaire', 'Linear'), activation: t('Activation', 'Activation'), dropout: 'Dropout' })[node.kind]
  const nodeSummary = (node: EducationNode) => node.kind === 'linear' ? `${node.params.in_features || '?'} → ${node.params.out_features || '?'}` : node.kind === 'input' ? `${node.params.features || '?'} ${t('valeurs', 'values')}` : String(node.params.name ?? node.params.p ?? '?')
  const observationLayerLabel = (item: any, index: number) => {
    const nodes = run?.request?.graph.nodes || project.graph.nodes
    const position = nodes.findIndex(node => node.id === (item.node_id || item.id))
    const node = nodes[position]
    return node ? `${position+1}. ${nodeTitle(node)} ${nodeSummary(node)}` : `${index+1}. ${t('Couche', 'Layer')}`
  }
  const statusLabel = (status:string) => ({queued:t('en attente','queued'),starting:t('démarrage','starting'),stopping:t('arrêt en cours','stopping'),running:t('en cours','running'),completed:t('terminé','completed'),failed:t('échec','failed'),error:t('échec','error'),stopped:t('arrêté','stopped'),interrupted:t('interrompu','interrupted')} as Record<string,string>)[status]||status
  const runChoiceLabel = (item:EducationRun) => {const training=item.request?.training;const optimizer=typeof training?.optimizer==='string'?training.optimizer.toUpperCase():undefined;const rate=typeof training?.learning_rate==='number'&&Number.isFinite(training.learning_rate)?`${t('taux','rate')} ${new Intl.NumberFormat(locale,{maximumSignificantDigits:5}).format(training.learning_rate)}`:undefined;return [item.id.slice(0,8),statusLabel(item.status),optimizer,rate].filter(Boolean).join(' · ')}
  const chooseComparison = (id:string) => {comparisonEpoch.current++;setCompareId(id);setComparison(undefined);setComparisonReport(undefined)}
  const compareAttempts = () => {if(!run||!compareId)return;const id=run.id,otherId=compareId,selection=runSelection.current,epoch=++comparisonEpoch.current;setComparison(undefined);setComparisonReport(undefined);void act(async()=>{const [other,report]=await Promise.all([api.getEducationRun(otherId),api.compareEducationRuns(id,otherId)]);if(currentRunRef.current?.id!==id||runSelection.current!==selection||comparisonEpoch.current!==epoch)return;setComparison(other);setComparisonReport(report);setAchievementRevision(value=>value+1)},()=>currentRunRef.current?.id===id&&runSelection.current===selection&&comparisonEpoch.current===epoch)}
  const metricLabels: Record<string,string> = { step:t('Mise à jour','Update'), epoch:t('Époque','Epoch'), train_loss:t('Perte entraînement','Training loss'), validation_loss:t('Perte validation','Validation loss'), train_accuracy:t('Exactitude entraînement','Training accuracy'), validation_accuracy:t('Exactitude validation','Validation accuracy') }
  const graphNodes = project.graph.nodes.map((node, i) => ({ id: node.id, type: 'educational', position: node.position || { x: 25 + i % 4 * 205, y: 30 + Math.floor(i / 4) * 110 }, selected: node.id === selectedNode, data: { ...node, title: nodeTitle(node), summary: nodeSummary(node), error: !!run?.error && typeof run.error === 'object' && run.error.node_id === node.id } }))
  const graphEdges = project.graph.edges.map(edge => ({ ...edge, id: `e-${edge.source}-${edge.target}` }))
  const save = async (): Promise<EducationProject> => {
    const result=await persistence.flush()
    setSaved(true);setConflict(undefined);setProjects(previous=>[result,...previous.filter(item=>item.id!==result.id)])
    return result
  }
  const act = async (action: () => Promise<unknown>,isCurrent:()=>boolean=()=>true) => {const session=projectSession.current;setBusy(true);setError('');try{await action()}catch(problem:any){if(projectSession.current!==session||!isCurrent())return;setError(api.educationError(problem));if(problem?.response?.status===409)setConflict(problem.response.data.detail?.current)}finally{if(projectSession.current===session)setBusy(false)}}
  const start = (resumeRunId?: string) => {if(!requireSettings('training'))return;const session=projectSession.current;setStartError('');setStartingTraining(true);return act(async () => {try{const persisted = await save(); const result = await api.startEducationRun(persisted, resumeRunId);if(projectSession.current!==session)return;setRun(result); setRuns(previous => [result, ...previous]); setObservationIndex(''); setPrediction(undefined)}catch(problem){if(projectSession.current===session)setStartError(api.educationError(problem));throw problem} }).finally(()=>{if(projectSession.current===session)setStartingTraining(false)})}
  const startLearning = () => {
    if(activeId!=='01'&&project.task.dataset!=='mnist'){setError(t('Reprendre une configuration MNIST avant de lancer cet entraînement.','Reuse a MNIST configuration before starting this training run.'));return}
    const effective:EducationProject={...project,task:activeId==='03'||activeId==='04'?studyTask(project.task):learningTask(activeId==='01'?{...project.task,dataset:'mnist'}:project.task),training:{...project.training,optimizer:activeId==='01'?'adam':activeId==='03'||activeId==='04'?project.training.optimizer||'adam':project.training.optimizer,weight_decay:activeId==='04'?project.training.weight_decay??0:0,seed:typeof project.training.seed==='number'&&Number.isSafeInteger(project.training.seed)?project.training.seed:42}}
    const issues=numericSettingsIssues(effective,'training')
    if(issues.length){setError(issues[0].message[locale]);window.setTimeout(()=>focusSetting(issues[0].field),0);return}
    const session=projectSession.current,generation=editGeneration.current,selection=++runSelection.current,reference=activeId==='04'?studyReference:readStudyBaseline(project)||studyBaseline
    setStartError('');setStartingTraining(true)
    void act(async()=>{
      try{
        const persisted=await persistence.flush(effective)
        writeStudyBaseline(persisted,reference)
        if(projectSession.current!==session)return
        setProject(current=>editGeneration.current===generation?persisted:{...current,id:persisted.id,revision:persisted.revision})
        setProjects(previous=>[persisted,...previous.filter(item=>item.id!==persisted.id)])
        const result=await api.startEducationRun(persisted)
        if(projectSession.current!==session||runSelection.current!==selection)return
        setRun(result);setRuns(previous=>[result,...previous.filter(item=>item.id!==result.id)]);setObservationIndex('');invalidatePrediction()
      }catch(problem){if(projectSession.current===session)setStartError(api.educationError(problem));throw problem}
    }).finally(()=>{if(projectSession.current===session)setStartingTraining(false)})
  }
  const chooseLearningData = (dataset:string) => {
    runSelection.current++;setRun(undefined);setRuns([]);setRunDataset(undefined);setObservationIndex('');invalidatePrediction()
    updateProject({task:learningTask({dataset})})
  }
  const prepareData = async () => {
    if(!requireSettings('data'))return
    const version=datasetContext.current.version
    setPreparing(true);setDatasetError(undefined)
    try {const value=await api.previewEducationDataset(project.task,Number(project.training.seed));if(datasetContext.current.version===version)setPreview({...value,_contextVersion:version})}
    catch(problem){if(datasetContext.current.version===version)setDatasetError({version,message:api.educationError(problem)})}
    finally {setPreparing(false)}
  }
  useEffect(()=>{
    if(activeId!=='03'||project.task.dataset!=='mnist')return
    const task=studyTask(project.task),seed=typeof project.training.seed==='number'&&Number.isSafeInteger(project.training.seed)?project.training.seed:42
    const issues=numericSettingsIssues({...project,task,training:{...project.training,seed}},'data')
    if(issues.length)return
    let active=true
    const version=datasetContext.current.version
    setPreparing(true);setDatasetError(undefined)
    void api.previewEducationDataset(task,seed).then(value=>{if(active&&datasetContext.current.version===version)setPreview({...value,_contextVersion:version})}).catch(problem=>{if(active&&datasetContext.current.version===version)setDatasetError({version,message:api.educationError(problem)})}).finally(()=>{if(active)setPreparing(false)})
    return()=>{active=false}
  },[activeId,datasetKey])
  const selectRun = (id:string) => {
    const selection=++runSelection.current
    setObservationIndex('');setPrediction(undefined);setComparison(undefined);setCompareId('')
    if(!id){setRun(undefined);return}
    void act(async()=>{
      await persistence.flush()
      const value=await api.getEducationRun(id)
      const owner=value.project_id&&value.project_id!==project.id?await api.getEducationProject(value.project_id):project
      if(runSelection.current!==selection)return
      if(value.request)persistence.restore({...owner,graph:clone(value.request.graph),task:clone(value.request.task),training:clone(value.request.training)},{dirty:true})
      setRun(value);setRuns(previous=>[value,...previous.filter(item=>item.id!==value.id)])
      setObservationIndex(value.events.some(event=>event.type==='observation')?'1':'')
      if(activeId&&value.project_id)await selectChapterRun(activeId,value.id,value.project_id)
    })
  }
  const openSavedProject = (id:string) => {
    if(!id)return
    const selection=++runSelection.current
    void act(async()=>{
      await persistence.flush()
      const next=await api.getEducationProject(id)
      if(runSelection.current!==selection)return
      if(next.chapter_id!==activeId){
        localStorage.setItem((Number(next.chapter_id)>=5?'llmlab-language-draft:':DRAFT_KEY)+next.chapter_id,JSON.stringify(next))
        void selectChapterRun(next.chapter_id,null,next.id).catch(()=>setProgressError(true))
        openChapter(next.chapter_id)
        return
      }
      const changed=next.id!==project.id
      persistence.restore(clone(next));clearSampleEditor();setSaved(true)
      if(changed){setRun(undefined);setRuns([]);setObservationIndex('');invalidatePrediction()}
    })
  }
  const saveBlock = () => {
    if (!blockName.trim() || !project.graph.nodes.length) return
    const selectedIds = blockNodeIds.filter(id => project.graph.nodes.some(node => node.id === id)); const selection = selectedIds.length ? new Set(selectedIds) : new Set(project.graph.nodes.map(node => node.id)); const graph = { nodes:project.graph.nodes.filter(node => selection.has(node.id)), edges:project.graph.edges.filter(edge => selection.has(edge.source) && selection.has(edge.target)) }; const sameName = blocks.filter(block => block.name === blockName.trim()); const block = { id: uid(), name: blockName.trim(), version: Math.max(0, ...sameName.map(item => item.version)) + 1, graph: clone(graph) }
    const next = [...blocks, block]; setBlocks(next); localStorage.setItem('llmlab-education-blocks', JSON.stringify(next)); setBlockName('')
  }
  const insertBlock = (block: Block) => { const ids = Object.fromEntries(block.graph.nodes.map(node => [node.id, uid()])); const nodes = block.graph.nodes.map((node, i) => ({ ...clone(node), id: ids[node.id], position: { x: 25 + i % 4 * 205, y: 160 + Math.floor(i / 4) * 110 } })); updateProject({ graph: { nodes: [...project.graph.nodes, ...nodes], edges: [...project.graph.edges, ...block.graph.edges.map(edge => ({ source: ids[edge.source], target: ids[edge.target] }))] } }) }
  const clearSampleEditor = () => {
    setEditingSample(undefined);setPersonalPixels(Array(projectImage.width*projectImage.height).fill(0));setPersonalX('');setPersonalY('');setSampleLabel('');setSampleError('');setSampleNotice('')
  }
  useEffect(()=>{clearSampleEditor()},[project.task.dataset,activeId])
  const editSample = (index:number) => {
    const sample=project.task.personal_samples?.[index]
    if(!sample)return
    setEditingSample(index);setSampleLabel(String(sample.label));setSampleSplit(sample.split==='validation'||sample.split==='test'?sample.split:'train')
    if(sample.inputs.length===64||sample.inputs.length===784)setPersonalPixels([...sample.inputs])
    else{setPersonalX(String(sample.inputs[0]));setPersonalY(String(sample.inputs[1]))}
    setSampleError('');setSampleNotice('')
  }
  const removeSample = (index:number) => {
    updateProject({task:{...project.task,personal_samples:project.task.personal_samples!.filter((_,i)=>i!==index)}})
    if(editingSample===index)clearSampleEditor()
    else if(editingSample!==undefined&&editingSample>index)setEditingSample(editingSample-1)
  }
  const addSample = () => {
    setSampleError('');setSampleNotice('')
    if(project.task.dataset!=='mnist'){setSampleError(t('Choisir d’abord le jeu de données.','Choose the dataset first.'));return}
    const label=Number(sampleLabel),classes=10
    if(sampleLabel===''||!Number.isInteger(label)||label<0||label>=classes){setSampleError(t(`Indiquer le chiffre attendu, de 0 à ${classes-1}.`,`Enter the expected class, from 0 to ${classes-1}.`));return}
    const inputs=[...personalPixels]
    const samples=[...(project.task.personal_samples||[])],sample={inputs,label,split:sampleSplit}
    if(editingSample!==undefined&&samples[editingSample])samples[editingSample]=sample
    else samples.push(sample)
    updateProject({task:{...project.task,personal_samples:samples}})
    const corrected=editingSample!==undefined
    clearSampleEditor()
    setSampleNotice(corrected?t('Correction enregistrée.','Correction saved.'):t('Exemple ajouté. Un nouveau dessin peut être saisi.','Example added. Another drawing can be entered.'))
  }
  const predict = async () => {
    if(!run||!canUseCheckpoint||predicting)return
    const id=run.id,version=++predictionEpoch.current,request=++pendingPrediction.current
    setPrediction(undefined);setPredictedInput(undefined);setPredictionError('');setPredicting(true)
    try {
      if(run.request?.task?.dataset==='circles'&&(pointX===''||pointY===''||!Number.isFinite(Number(pointX))||!Number.isFinite(Number(pointY))))throw new Error(t('Saisir les deux coordonnées.','Enter both coordinates.'))
      const inputs=run.request?.task?.dataset==='circles'?[[Number(pointX),Number(pointY)]]:[[...pixels]]
      const result=await api.predictEducationRun(id,inputs)
      if(currentRunRef.current?.id!==id||predictionEpoch.current!==version)return
      setPrediction({...result,_runId:id,_inputVersion:version});setPredictedInput(inputs[0]);setNumericSource('prediction');setAchievementRevision(value=>value+1)
    } catch(problem) {if(currentRunRef.current?.id===id&&predictionEpoch.current===version)setPredictionError(api.educationError(problem))}
    finally {if(pendingPrediction.current===request)setPredicting(false)}
  }
  const loadLearningImage = async () => {
    if(!run?.request||!canUseCheckpoint)return
    const id=run.id,version=++pendingPrediction.current
    setLoadingTestImage(true);setPredictionError('')
    try{
      const page=await api.educationDatasetExamples(run.request.task,Number(run.request.training.seed),{offset:testImageOffset.current,limit:1,split:'test'})
      if(currentRunRef.current?.id!==id||pendingPrediction.current!==version)return
      const sample=page.examples[0]
      if(sample){setPixels([...sample.inputs]);setSelectedImageLabel(sample.label);testImageOffset.current=(testImageOffset.current+1)%Math.max(1,page.total)}
    }catch(problem){if(currentRunRef.current?.id===id)setPredictionError(api.educationError(problem))}
    finally{if(pendingPrediction.current===version)setLoadingTestImage(false)}
  }
  const inspectNeuron=(selection:NeuronSelection)=>{const owner=run?.id,version=inspectionContext.current.version;void act(async()=>{
    if(!run||!canUseCheckpoint||!currentGraphMatches)throw new Error(t('Sélectionner une tentative terminée avec le même réseau pour examiner le modèle sauvegardé.','Choose a finished attempt with the same network to inspect its checkpoint.'))
    const id=run.id,contextVersion=inspectionContext.current.version
    if(!neuronSourceReady)throw new Error(t('Attendre le chargement de l’exemple sélectionné.','Wait for the selected example to load.'))
    let inputs:number[]
    if(numericSource==='capture'&&captureReady&&observation?.sample?.inputs)inputs=observation.sample.inputs
    else if(numericSource==='prediction'&&predictionReady&&prediction?.predictions?.[0]?.inputs)inputs=prediction.predictions[0].inputs
    else if(run.request?.task?.dataset==='circles'){
      if(pointX===''||pointY==='')throw new Error(t('Saisir les deux coordonnées dans le test du modèle, ou sélectionner une capture.','Enter both coordinates in the demonstrator, or select a capture.'))
      inputs=[Number(pointX),Number(pointY)]
    }else inputs=[...pixels]
    const result=await api.inspectEducationNeuron(id,{inputs,node_id:selection.nodeId,neuron_index:selection.neuronIndex,input_start:selection.inputStart,input_count:16})
    if(currentRunRef.current?.id!==id||inspectionContext.current.version!==contextVersion)return
    setNeuronInspection({...result,replay:false,_contextVersion:contextVersion});setInspectionArtifact(result.saved_artifact||'')
    const refreshed=await api.getEducationRun(id)
    if(currentRunRef.current?.id===id)setRun(refreshed)
  },()=>currentRunRef.current?.id===owner&&inspectionContext.current.version===version)}
  const replayNeuron=(artifact:string)=>void act(async()=>{
    if(!run||!artifact){setNeuronInspection(undefined);setInspectionArtifact('');return}
    const id=run.id,contextVersion=inspectionContext.current.version,result=await api.getEducationArtifact(id,artifact)
    if(currentRunRef.current?.id!==id||inspectionContext.current.version!==contextVersion)return
    setSelectedNode(result.node_id);setNeuronInspection({...result,replay:true,_contextVersion:contextVersion});setInspectionArtifact(artifact)
  })
  const terminalFailure=run&&['error','failed','interrupted'].includes(run.status)
  const runError=startError?undefined:run?.error||(terminalFailure?[...(run.events||[])].reverse().find(event=>event.type==='error'):undefined)
  const errorMessage = startError||(typeof runError === 'string' ? runError : runError?.message)||(terminalFailure?t('Le processus de calcul s’est interrompu sans fournir de message. Consulter le journal.','The calculation process stopped without a message. Check the process log.'):undefined)
  const failureRef=useRef<HTMLDivElement>(null)
  useEffect(()=>{if(errorMessage){failureRef.current?.focus({preventScroll:true});failureRef.current?.scrollIntoView?.({block:'center',behavior:'smooth'})}},[run?.id,errorMessage])
  const failedSettingKey=errorMessage?.match(/Choose ([a-z_]+) before starting/)?.[1]
  const failedSettingIssue=failedSettingKey&&run?.request?numericSettingsIssues({...project,...run.request},'training').find(issue=>issue.field===failedSettingKey):undefined
  const selectedLayers = observation?.layers || observation?.nodes || []
  const layer = Array.isArray(selectedLayers) ? selectedLayers[Number(layerIndex)] : Object.values(selectedLayers)[Number(layerIndex)] as any
  useEffect(() => { if (!selectedNode || !observation) return; const values = Array.isArray(selectedLayers) ? selectedLayers : Object.values(selectedLayers); const index = values.findIndex((item:any) => (item.node_id || item.id || item.name) === selectedNode); if (index >= 0) setLayerIndex(String(index)) }, [selectedNode, observation])
  const predictionLayers: any[] = currentPrediction?.predictions?.[0]?.layers || []
  const predictionLayer = predictionLayers.find(item => item.node_id === selectedNode) || predictionLayers[0]
  const probabilities = currentPrediction?.probabilities?.[0] || currentPrediction?.predictions?.[0]?.probabilities || []
  const captureLogits = observation?.sample?.logits || (Array.isArray(selectedLayers) ? selectedLayers[selectedLayers.length-1]?.activations : undefined)
  const captureProbabilities: number[] = observation?.sample?.probabilities || observation?.probabilities || (Array.isArray(captureLogits) && captureLogits.length > 0 && captureLogits.every(value => typeof value === 'number' && Number.isFinite(value)) ? (() => { const max = Math.max(...captureLogits); const exponentials = captureLogits.map(value => Math.exp(value-max)); const sum = exponentials.reduce((a,b) => a+b,0); return exponentials.map(value => value/sum) })() : [])
  const selectExample = (sample: Record<string,any>) => {if(sample.inputs?.length===64||sample.inputs?.length===784){setPixels([...sample.inputs]);setSelectedImageLabel(sample.label)}else if(sample.inputs?.length===2){setPointX(String(sample.inputs[0]));setPointY(String(sample.inputs[1]))}window.setTimeout(()=>document.getElementById('numeric-try')?.scrollIntoView?.({block:'start',behavior:'smooth'}),0)}



  const learningRunLabel = (item:EducationRun,index:number) => [t('Entraînement','Training')+' '+(runs.length-index),item.request?.training.optimizer?.toString().toUpperCase(),item.request?.training.learning_rate!==undefined?t('taux','rate')+' '+String(item.request.training.learning_rate):'',statusLabel(item.status)].filter(Boolean).join(' · ')
  const capturedResponse = observation ? <div aria-label={t('Probabilités de la capture', 'Capture probabilities')} className="mt-3">{captureProbabilities.length>0&&<h4 className="mb-2 text-sm text-slate-200">{observation.phase==='training'?t('Prédiction avant la mise à jour','Prediction before the update'):t('Prédiction de l’exemple capturé','Captured example prediction')}</h4>}{captureProbabilities.map((value,index) => <div key={index} className="mt-1 flex items-center gap-2 text-xs"><span className="w-28 truncate" title={classLabel(index)}>{classLabel(index)}</span><div className="h-2 flex-1 rounded bg-slate-800"><div className="h-full rounded bg-cyan-400" style={{width:`${value*100}%`}}/></div><span className="w-14 text-right">{(value*100).toFixed(1)}%</span></div>)}</div> : null
  const recordedComputation = chapter && run ? <>
<div className="mt-5 space-y-6"><div><h3 className="mb-2 font-semibold">{t('Revoir un calcul enregistré', 'Replay a recorded computation')}</h3><select aria-label={t('Observation enregistrée', 'Recorded observation')} value={observationIndex} onChange={event => { setObservationIndex(event.target.value); setLayerIndex('0') }} className={field}><option value="">{t('Choisir une capture…', 'Choose a capture…')}</option>{observations.map((event,i) => <option key={i} value={String(i+1)}>{t('Capture','Capture')} {i+1} · {t('mise à jour','update')} {event.step??'—'}{event.epoch!==undefined?` · ${t('époque','epoch')} ${event.epoch}`:''}</option>)}</select><p className="mt-2 text-xs text-slate-500">{t('Relecture des valeurs sauvegardées ; aucune nouvelle mise à jour des poids.', 'Replay of saved values; no new weight update.')}</p>{observation && <><p className="mt-3 text-xs text-slate-400">{t('Les activations concernent l’exemple affiché avant la mise à jour. Les gradients proviennent de la perte moyenne du batch.', 'Activations describe the displayed example before the update. Gradients come from the mean batch loss.')} {t('Taille du batch', 'Batch size')}: {observation.batch_size ?? '—'} · {t('Mise à jour appliquée', 'Update applied')}: {observation.update_applied === false ? t('non','no') : observation.update_applied === true ? t('oui','yes') : '—'}</p>{chapter?.id==='02'&&captureReady&&run.request&&<WeightUpdateInspector observation={observation} graph={run.request.graph} training={run.request.training} locale={locale} selectedNode={selectedNode} onSelectNode={setSelectedNode}/>}{chapter?.id==='02'&&<CapturedBatch observation={observation} locale={locale}/>}{observation.sample && <DatasetInspector data={{dataset:run?.request?.task.dataset,image:runDataset?.image,examples:[{...observation.sample,split:'train'}]}} t={t} locale={locale} onSelectExample={chapter?.id!=='02'&&canUseCheckpoint?selectExample:undefined}/>}{observation.sample?.original_inputs&&<details className="mt-3"><summary className="cursor-pointer text-xs text-cyan-200">{t('Image d’origine et variante utilisée','Original image and training variation')}</summary><div className="mt-3 flex flex-wrap gap-4"><figure><GrayscaleImage values={observation.sample.original_inputs} image={predictionImage} label={t('Image d’origine','Original image')}/><figcaption className="mt-1 text-xs text-slate-400">{t('Image d’origine','Original image')}</figcaption></figure><figure><GrayscaleImage values={observation.sample.inputs} image={predictionImage} label={t('Image utilisée par les couches','Image used by the layers')}/><figcaption className="mt-1 text-xs text-slate-400">{t('Image utilisée par les couches','Image used by the layers')}</figcaption></figure></div></details>} <div className="my-3"><button className={button} aria-expanded={showCapturedNeurons} onClick={()=>setShowCapturedNeurons(value=>!value)}>{t('Déplier la vue neuronale de cette capture','Expand the neuron view of this capture')}</button>{showCapturedNeurons&&run.request&&<div className="mt-3"><NeuronNetwork graph={run.request.graph} locale={locale} selectedNode={selectedNode} onSelectNode={setSelectedNode} dataset={String(run.request.task.dataset||'')} observation={observation}/></div>}</div>{chapter?.id==='02'?<details className="mt-3"><summary className="cursor-pointer text-xs text-cyan-200">{t('Réponse de l’exemple avant la mise à jour','Example response before the update')}</summary>{capturedResponse}</details>:capturedResponse}<details className="mt-3"><summary className="cursor-pointer text-sm text-cyan-200">{t('Explorer les valeurs et les gradients','Explore values and gradients')}</summary><select aria-label={t('Couche observée', 'Observed layer')} value={layerIndex} onChange={event => { setLayerIndex(event.target.value); const values = Array.isArray(selectedLayers) ? selectedLayers : Object.values(selectedLayers); const item = values[Number(event.target.value)]; if (item?.node_id || item?.id) setSelectedNode(item.node_id || item.id) }} className={`${field} mt-3`}>{(Array.isArray(selectedLayers) ? selectedLayers : Object.values(selectedLayers)).map((item:any,i:number) => <option key={i} value={i}>{observationLayerLabel(item,i)}</option>)}</select><p className="mt-2 text-xs text-slate-500">{t('Dimensions complètes', 'Full shapes')}: {t('activations', 'activations')} [{layer?.activation_shape?.join(' × ') || '—'}] · {t('poids', 'weights')} [{layer?.weight_shape?.join(' × ') || '—'}]. {t('Capture limitée à 64 valeurs par axe ; les poids complets sont dans le modèle sauvegardé.', 'Captures are limited to 64 values per axis; complete weights are in the checkpoint.')}</p><div className="mt-3 grid gap-3 sm:grid-cols-2"><NumericArray t={t} values={layer?.activation ?? layer?.activations ?? layer?.output} label={t('Activations', 'Activations')}/><NumericArray t={t} values={layer?.gradient ?? layer?.gradients ?? layer?.weight_grad} label={t('Gradient des activations de cet exemple', 'Activation gradient for this example')}/><NumericArray t={t} values={layer?.weight_gradients} label={t('Gradients des poids du batch', 'Batch weight gradients')}/><NumericArray t={t} values={layer?.bias_gradients} label={t('Gradients des biais du batch', 'Batch bias gradients')}/><NumericArray t={t} values={layer?.weight_before ?? layer?.weights_before ?? layer?.weights} label={t('Poids avant la mise à jour', 'Weights before update')}/><NumericArray t={t} values={layer?.weight_after ?? layer?.weights_after} label={t('Poids après la mise à jour', 'Weights after update')}/><NumericArray t={t} values={layer?.bias_before} label={t('Biais avant la mise à jour', 'Bias before update')}/><NumericArray t={t} values={layer?.bias_after} label={t('Biais après la mise à jour', 'Bias after update')}/></div><details className="mt-3"><summary className="cursor-pointer text-xs text-cyan-200">{t('Valeurs, exemple et prédiction de la capture', 'Capture values, sample and prediction')}</summary><pre className="mt-2 max-h-72 overflow-auto rounded bg-slate-950 p-3 text-xs">{JSON.stringify(observation,null,2)}</pre></details></details></>}</div></div>
  </> : <p className="text-sm text-slate-400">{t('Les mises à jour enregistrées seront disponibles pendant l’entraînement.', 'Recorded updates will be available during training.')}</p>
  const chapterTwoReplay = <>
    <div className="mb-2 flex items-center justify-between gap-3">
      <h3 className="font-semibold">{t('Évolution des poids et des gradients','Weights and gradients over training')}</h3>
      <p className="text-xs text-slate-400">{t('Entraînement','Training')} {run?.id.slice(0,8)||'—'}</p>
    </div>
    {observations.length>0?<TrainingTensorExplorer key={run?.id||'empty'} observation={observation||{}} previousObservation={captureReplay.previousObservation} referenceObservation={captureReplay.referenceObservation} graph={run?.request?.graph||project.graph} locale={locale} selectedNode={selectedNode} onSelectNode={setSelectedNode} loading={captureReplay.loading}/>:<p className="rounded-lg border border-slate-800 px-3 py-4 text-sm text-slate-400">{t('Les poids et les gradients apparaîtront avec la première capture d’entraînement.','Weights and gradients will appear with the first training capture.')}</p>}
    <CaptureTimeline observations={observations} index={observationIndex} onChange={setObservationIndex} locale={locale} loading={captureReplay.loading} error={captureReplay.error} comparisonError={captureReplay.comparisonError} onRetry={captureReplay.retry}/>
    <div className="mt-3 grid grid-cols-2 items-start gap-3">
      <details className="rounded-lg border border-slate-800 px-3 py-2">
        <summary className="cursor-pointer text-xs text-cyan-200">{t('Vérifier le calcul de mise à jour','Check the weight update calculation')}</summary>
        <WeightUpdateInspector key={run?.id||'empty'} observation={observation||{}} graph={run?.request?.graph||project.graph} training={run?.request?.training||{}} locale={locale} selectedNode={selectedNode} onSelectNode={setSelectedNode} preserveSelection/>
      </details>
      <details className="rounded-lg border border-slate-800 px-3 py-2">
        <summary className="cursor-pointer text-xs text-cyan-200">{t('Examiner le batch et son exemple','Inspect the batch and its sample')}</summary>
        {observation?<><CapturedBatch observation={observation} locale={locale}/>{observation.sample&&<DatasetInspector data={{dataset:run?.request?.task.dataset,image:runDataset?.image,examples:[{...observation.sample,split:'train'}]}} t={t} locale={locale}/>}<details className="mt-2"><summary className="cursor-pointer text-xs text-slate-400">{t('Valeurs de la capture','Capture values')}</summary><pre className="mt-2 max-h-60 overflow-auto text-xs">{JSON.stringify(observation,null,2)}</pre></details></>:<p className="mt-2 text-xs text-slate-500">{t('Choisir un entraînement contenant des captures.','Choose a training run containing captures.')}</p>}
      </details>
    </div>
    <details className="mt-2 rounded-lg border border-slate-800 px-3 py-2">
      <summary className="cursor-pointer text-xs text-cyan-200">{t('Vue neuronale et réponse avant la mise à jour','Neuron view and response before the update')}</summary>
      {captureReady&&run?.request&&<><NeuronNetwork graph={run.request.graph} locale={locale} selectedNode={selectedNode} onSelectNode={setSelectedNode} dataset={String(run.request.task.dataset||'')} observation={observation}/>{capturedResponse}</>}
    </details>
  </>
  const chapterOneModelPreparation = <section id="numeric-network" className={panel}>
    <h3 className="mb-3 text-lg font-semibold">{t('Réseau','Network')}</h3>
    <NumericTutorialSteps section={tutorial?.sections.network} locale={locale} compact/>
    <div className="grid items-start gap-3 grid-cols-[minmax(0,1fr)_260px]">
      <div className="min-w-0">
        <NeuronNetwork constructionOnly
          constructionToolbar={<div role="toolbar" aria-label={t('Ajouter une brique','Add a brick')} className="flex items-center gap-2 py-2">{(['input','linear','activation'] as const).map(kind=><button key={kind} className={button} onClick={()=>addNode(kind)}>+ {nodeTitle({id:'',kind,params:{}})}</button>)}</div>}
          graph={project.graph} locale={locale} selectedNode={selectedNode} onSelectNode={setSelectedNode} dataset="mnist"
          onConnect={(sourceId,targetId)=>addConnection({source:sourceId,target:targetId,sourceHandle:null,targetHandle:null})}
          onDisconnect={(sourceId,targetId)=>updateProject(current=>({graph:{...current.graph,edges:current.graph.edges.filter(edge=>edge.source!==sourceId||edge.target!==targetId)}}))}/>
        {parameters>0&&<p className="mt-2 text-xs text-slate-500">{parameters.toLocaleString(locale)} {t('paramètres','parameters')}</p>}
      </div>
      <aside id="numeric-editor" className="sticky top-14 min-w-0"><div className={panel}><h3 className="mb-3 font-semibold">{t('Éditer une brique', 'Edit a brick')}</h3>{!currentNode ? <p className="text-sm text-slate-400">{t('Sélectionner une brique du graphe.', 'Click a brick in the graph.')}</p> : <><p className="mb-3 text-sm text-cyan-200">{nodeTitle(currentNode)}</p><NumericComponentGuide node={currentNode} locale={locale} dataset="mnist"/>{(currentNode.kind === 'input' ? ['features'] : currentNode.kind === 'linear' ? ['in_features','out_features'] : currentNode.kind === 'dropout' ? ['p'] : []).map(key => <label key={key} className="mb-3 block text-xs text-slate-400">{paramLabel(key)}<input aria-label={paramLabel(key)} type="number" step={key === 'p' ? 'any' : '1'} value={String(currentNode.params[key] ?? '')} onChange={event => changeNode(key, event.target.value === '' ? '' : Number(event.target.value))} className={`${field} mt-1`} /></label>)}{currentNode.kind === 'linear' && <label className="mb-3 flex gap-2 text-sm"><input type="checkbox" checked={currentNode.params.bias !== false} onChange={event => changeNode('bias',event.target.checked)} />{t('Biais', 'Bias')}</label>}{currentNode.kind === 'activation' && <select aria-label={t('Fonction d’activation', 'Activation function')} value={String(currentNode.params.name || '')} onChange={event => changeNode('name',event.target.value)} className={field}><option value="">{t('Choisir…', 'Choose…')}</option>{['relu','tanh','sigmoid','gelu'].map(name => <option key={name}>{name}</option>)}</select>}<button className={`${button} text-rose-300`} onClick={() => { updateProject({ graph: { nodes: project.graph.nodes.filter(node => node.id !== currentNode.id), edges: project.graph.edges.filter(edge => edge.source !== currentNode.id && edge.target !== currentNode.id) } }); setSelectedNode(undefined) }}>{t('Supprimer cette brique', 'Delete this brick')}</button></>}</div></aside>
    </div>
  </section>
  const modelPreparation = chapter && chapter.number<5 ? <>
<details className="mb-3 rounded-xl border border-slate-800 p-3"><summary className="cursor-pointer text-sm text-slate-300">{t('Projet','Project')}</summary><div className="mt-3 flex flex-wrap items-end gap-3"><label className="min-w-44 flex-1 text-xs text-slate-400">{t('Nom du projet', 'Project name')}<input aria-label={t('Nom du projet', 'Project name')} value={project.name} onChange={event => updateProject({ name: event.target.value })} className={`${field} mt-1`} /></label><button className={button} disabled={busy} onClick={() => { projectSession.current++;setBusy(false);setStartingTraining(false);runSelection.current++;invalidatePrediction();setPixelsState(Array(784).fill(0));setPointXState('');setPointYState('');editGeneration.current += 1; setPersonalPixels(Array(784).fill(0));setPersonalX('');setPersonalY('');setSampleLabel('');setSampleError('');setSampleNotice('');setEditingSample(undefined);persistence.restore(emptyProject(activeId!)); setSelectedNode(undefined); setRun(undefined); setRuns([]); setSaved(false); setError('') }}>{t('Nouvel atelier vide', 'New empty workshop')}</button><select disabled={busy} aria-label={t('Ouvrir un projet enregistré', 'Open a saved project')} className={`${field} w-auto max-w-xs`} value="" onChange={event=>openSavedProject(event.target.value)}><option value="">{t('Projets enregistrés…', 'Saved projects…')}</option>{projects.map(item => <option key={item.id} value={item.id}>{item.name || item.id} · {item.chapter_id}</option>)}</select><span className="text-xs text-slate-500">{t('Les modifications sont enregistrées automatiquement dans cette installation.','Changes are saved automatically in this installation.')}</span></div></details>
      <section className={panel} id="numeric-network"><h3 className="mr-auto text-lg font-semibold">{t('Réseau', 'Network')}</h3><NumericTutorialSteps section={chapter.id==='02'&&tutorial?.sections.network?{...tutorial.sections.network,steps:tutorial.sections.network.steps.filter(step=>step.id!=='reuse')}:tutorial?.sections.network} locale={locale} compact/><div className="mb-3 flex flex-wrap items-center gap-2">{(['input','linear','activation','dropout'] as const).map(kind => <button key={kind} className={button} onClick={() => addNode(kind)}>+ {nodeTitle({ id:'',kind,params:{} })}</button>)}</div><p className="mb-3 text-sm text-slate-400">{t('Ajouter une entrée, des couches de neurones et des activations. Sélectionner une couche pour régler ses dimensions, puis relier les opérations.','Add an input, neuron layers and activations. Select a layer to set its dimensions, then connect its operations.')}</p>
<div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_270px]"><div className="min-w-0">
<div className="mb-3"><label className="text-xs text-slate-400">{t('Valeurs affichées dans le réseau','Values shown in the network')} <select aria-label={t('Source des valeurs neuronales','Neuron value source')} value={numericSource} onChange={event=>setNumericSource(event.target.value as typeof numericSource)} className={`${field} w-auto`}><option value="architecture">{t('Architecture','Architecture')}</option><option value="capture" disabled={!captureReady||!currentGraphMatches}>{t('Capture sélectionnée','Selected capture')}</option>{chapter.id!=='02'&&<option value="prediction" disabled={!predictionReady||!currentGraphMatches}>{t('Dernière prédiction','Last prediction')}</option>}</select></label></div>
<NeuronNetwork onConnect={(sourceId,targetId)=>addConnection({source:sourceId,target:targetId,sourceHandle:null,targetHandle:null})} graph={project.graph} locale={locale} selectedNode={selectedNode} onSelectNode={setSelectedNode} dataset={String(numericViewDataset||'')} observation={currentGraphMatches&&captureReady&&numericSource==='capture'?observation:undefined} prediction={currentGraphMatches&&predictionReady&&numericSource==='prediction'?currentPrediction:undefined} neuronInspection={currentGraphMatches?visibleNeuronInspection:undefined} inspectionBusy={busy} onInspectNeuron={chapter.id!=='02'&&canUseCheckpoint&&currentGraphMatches&&neuronSourceReady?inspectNeuron:undefined}/>
{chapter.id!=='02'&&canUseCheckpoint&&currentGraphMatches&&<p className="mt-2 text-xs text-slate-400">{numericSource==='architecture'?t('Le calcul utilise l’exemple saisi dans « Test du modèle ».','The computation uses the example entered in “Test the model”.'):numericSource==='capture'?t('Le calcul utilise l’exemple de la capture affichée.','The computation uses the example in the displayed capture.'):t('Le calcul utilise l’exemple de la dernière prédiction.','The computation uses the example from the last prediction.')}</p>}
{neuronRecords.length>0&&<label className="mt-3 block text-xs text-slate-400">{t('Relire une inspection de neurone','Replay a neuron inspection')}<select aria-label={t('Inspection neuronale enregistrée','Saved neuron inspection')} className={`${field} mt-1`} value={visibleNeuronInspection?inspectionArtifact:''} disabled={busy} onChange={event=>replayNeuron(event.target.value)}><option value="">{t('Choisir une inspection…','Choose an inspection…')}</option>{neuronRecords.map((event,index)=><option key={event.artifact} value={event.artifact}>{index+1} · {event.artifact}</option>)}</select></label>}
<details className="mt-3 rounded-xl border border-slate-800 p-3"><summary className="cursor-pointer text-xs text-cyan-200">{t('Relier en glissant et placer les briques','Drag to connect and arrange bricks')}</summary><div className="relative h-[380px] overflow-hidden rounded-xl border border-slate-800" data-testid="education-graph"><ReactFlow nodes={graphNodes} edges={graphEdges} nodeTypes={nodeTypes} onNodeClick={(_, node) => setSelectedNode(node.id)} onPaneClick={() => setSelectedNode(undefined)} onConnect={addConnection} onNodesChange={changes => { if (!changes.some(change => change.type === 'remove' || change.type === 'position')) return; updateProject(current=>{const next=applyNodeChanges(changes,current.graph.nodes.map(node=>({id:node.id,position:node.position||{x:0,y:0},data:{}})));return {graph:{nodes:current.graph.nodes.filter(node=>next.some(item=>item.id===node.id)).map(node=>({...node,position:next.find(item=>item.id===node.id)?.position||node.position})),edges:current.graph.edges.filter(edge=>next.some(item=>item.id===edge.source)&&next.some(item=>item.id===edge.target))}}}) }} onEdgesChange={changes => { if (!changes.some(change => change.type === 'remove')) return; updateProject(current=>({graph:{...current.graph,edges:applyEdgeChanges(changes,current.graph.edges.map(edge=>({...edge,id:`e-${edge.source}-${edge.target}`}))).map(({source,target})=>({source,target}))}})) }}><Background color="#334155" gap={20}/><FlowControls /></ReactFlow>{!project.graph.nodes.length && <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-8 text-center text-sm text-slate-400">{t('L’atelier est vide. Ajouter une entrée, puis construire et relier les couches.', 'The workshop is empty. Add an input, then build and connect the layers.')}</div>}</div></details><ul className="mt-2 space-y-1">{project.graph.edges.map((edge,i) => <li key={i} className="flex items-center justify-between text-xs text-slate-400"><span>{project.graph.nodes.findIndex(node => node.id === edge.source)+1} → {project.graph.nodes.findIndex(node => node.id === edge.target)+1}</span><button aria-label={`${t('Supprimer connexion', 'Delete connection')} ${i+1}`} onClick={() => updateProject(current=>({ graph: { ...current.graph, edges: current.graph.edges.filter(item => item.source!==edge.source||item.target!==edge.target) } }))}>×</button></li>)}</ul><p className="mt-3 text-xs text-slate-400"><span>{project.graph.nodes.length} {t('briques', 'bricks')} · {project.graph.edges.length} {t('connexions', 'connections')}</span> · {parameters.toLocaleString(locale)} {t('paramètres estimés', 'estimated parameters')} · ~{(parameters * 16 / 1024**2).toFixed(2)} MiB {t('pour poids, gradients et états Adam en float32, hors activations et données.', 'for float32 weights, gradients and Adam states, excluding activations and data.')}</p>{parameters > 1e6 && <p className="mt-2 text-xs text-amber-300">{t('Ce modèle peut demander beaucoup de mémoire et de temps. Ces dimensions restent utilisables pour lancer l’expérience.', 'This model may need substantial memory and time. The experiment can run with these dimensions.')}</p>}</div>
      <aside id="numeric-editor" className="order-first min-w-0 space-y-3 lg:sticky lg:top-4 lg:order-last"><div className={panel}><h3 className="mb-3 font-semibold">{t('Éditer une brique', 'Edit a brick')}</h3>{!currentNode ? <p className="text-sm text-slate-400">{t('Sélectionner une brique du graphe.', 'Click a brick in the graph.')}</p> : <><p className="mb-3 text-sm text-cyan-200">{nodeTitle(currentNode)}</p><NumericComponentGuide node={currentNode} locale={locale} dataset={String(project.task.dataset||'mnist')}/>{(currentNode.kind === 'input' ? ['features'] : currentNode.kind === 'linear' ? ['in_features','out_features'] : currentNode.kind === 'dropout' ? ['p'] : []).map(key => <label key={key} className="mb-3 block text-xs text-slate-400">{paramLabel(key)}<input aria-label={paramLabel(key)} type="number" step={key === 'p' ? 'any' : '1'} value={String(currentNode.params[key] ?? '')} onChange={event => changeNode(key, event.target.value === '' ? '' : Number(event.target.value))} className={`${field} mt-1`} /></label>)}{currentNode.kind === 'linear' && <label className="mb-3 flex gap-2 text-sm"><input type="checkbox" checked={currentNode.params.bias !== false} onChange={event => changeNode('bias',event.target.checked)} />{t('Biais', 'Bias')}</label>}{currentNode.kind === 'activation' && <select aria-label={t('Fonction d’activation', 'Activation function')} value={String(currentNode.params.name || '')} onChange={event => changeNode('name',event.target.value)} className={field}><option value="">{t('Choisir…', 'Choose…')}</option>{['relu','tanh','sigmoid','gelu'].map(name => <option key={name}>{name}</option>)}</select>}<p className="my-3 font-mono text-xs text-slate-400">{currentNode.kind === 'linear' ? 'y = xWᵀ + b' : currentNode.kind === 'activation' ? ({ relu: 'ReLU(x) = max(0, x)', tanh: 'tanh(x)', sigmoid: 'σ(x) = 1 / (1 + exp(−x))', gelu: 'GELU(x) = x · Φ(x)' } as Record<string,string>)[String(currentNode.params.name)] || 'f(x)'  : currentNode.kind === 'dropout' ? 'y = mask · x / (1 − p)' : 'x ∈ ℝᵈ'}</p><button className={`${button} text-rose-300`} onClick={() => { updateProject({ graph: { nodes: project.graph.nodes.filter(node => node.id !== currentNode.id), edges: project.graph.edges.filter(edge => edge.source !== currentNode.id && edge.target !== currentNode.id) } }); setSelectedNode(undefined) }}>{t('Supprimer cette brique', 'Delete this brick')}</button></>}</div><details className={panel}><summary className="cursor-pointer text-sm text-cyan-200">{t('Blocs réutilisables (facultatif)','Reusable blocks (optional)')}</summary><details className="mt-2 text-xs text-slate-400"><summary className="cursor-pointer">{t('Choisir les briques du bloc', 'Choose bricks for the block')}</summary><p className="my-2">{t('Sans sélection, toute la construction est sauvegardée.', 'With no selection, the entire construction is saved.')}</p>{project.graph.nodes.map((node,i) => <label key={node.id} className="mb-1 flex gap-2"><input type="checkbox" checked={blockNodeIds.includes(node.id)} onChange={event => setBlockNodeIds(previous => event.target.checked ? [...previous,node.id] : previous.filter(id => id !== node.id))}/>{i+1}. {nodeTitle(node)} {nodeSummary(node)}</label>)}</details><input aria-label={t('Nom du bloc', 'Block name')} value={blockName} onChange={event => setBlockName(event.target.value)} className={`${field} my-2`} placeholder={t('Nom de cette construction', 'Name this construction')} /><button className={button} onClick={saveBlock}>{t('Enregistrer une version', 'Save a version')}</button><ul className="mt-3 space-y-2">{blocks.map(block => <li key={block.id} className="flex items-center justify-between gap-2 text-xs"><span>{block.name} · v{block.version}</span><button className={button} onClick={() => insertBlock(block)}>{t('Insérer', 'Insert')}</button></li>)}</ul><p className="mt-2 text-xs text-slate-500">{t('Un bloc conserve un groupe de briques à réutiliser. Chaque insertion en crée une copie modifiable.','A block saves a group of bricks for reuse. Each insertion creates an editable copy.')}</p></details></aside></div></section>
  </> : null
  const dataPreparation = chapter && chapter.number<5 ? <>
<div className={panel} id="numeric-data">
    <h3 className="mb-3 text-lg font-semibold">{t('Données','Data')}</h3>
    <NumericTutorialSteps section={tutorial?.sections.data} locale={locale}/>
    <div className="grid items-start gap-4 sm:grid-cols-2">
      <label className="block text-xs text-slate-300" htmlFor="education-setting-dataset">{t('Jeu de données','Dataset')}
        <select {...settingProps('dataset')} aria-label={t('Jeu de données','Dataset')} value={String(project.task.dataset||'')} onChange={event=>{invalidatePrediction();setRun(undefined);setRunDataset(undefined);setObservationIndex('');updateProject({task:{...project.task,dataset:event.target.value,personal_samples:undefined,only_personal:undefined}})}} className={`${field} mt-1 ${settingIssue('dataset')?'border-rose-500':''}`}>
          <option value="">{t('Choisir…','Choose…')}</option><option value="mnist">{t('MNIST · chiffres 28 × 28','MNIST · digits 28 × 28')}</option>
        </select>{settingHelp('dataset')}{isMnistDataset(project.task.dataset)&&<span className="mt-2 block text-xs text-slate-400">{t('Le premier chargement récupère les archives officielles et les conserve dans l’installation. Les entraînements suivants réutilisent ces fichiers.','The first load retrieves the official archives and caches them in the installation. Later training runs reuse these files.')}</span>}
      </label>
      <fieldset {...settingProps('normalization')} className={`min-w-0 rounded-xl border p-3 sm:row-span-2 ${settingIssue('normalization')?'border-rose-500':'border-cyan-800/70'}`}>
        <legend className="px-1 text-sm font-semibold text-cyan-100">{t('Normalisation','Normalization')}</legend>
        <div className="space-y-2">{(['unit','none'] as const).map(value=><label key={value} className={`flex cursor-pointer items-start gap-2 rounded-lg border p-3 text-sm ${project.task.normalization===value?'border-cyan-400 bg-cyan-950/50 text-cyan-100':'border-slate-700 text-slate-200'}`}><input type="radio" name="numeric-normalization" value={value} checked={project.task.normalization===value} onChange={()=>updateProject({task:{...project.task,normalization:value}})} className="mt-1"/><span>{NUMERIC_NORMALIZATION_LABELS[value][locale]}</span></label>)}</div>
        {settingHelp('normalization')}
      </fieldset>
      {numberSetting('noise',t('Bruit ajouté','Added noise'),'task')}
      {numberSetting('train_fraction',t('Fraction entraînement','Training fraction'),'task')}
      {numberSetting('validation_fraction',t('Fraction validation','Validation fraction'),'task')}
      <div className="rounded-lg bg-slate-950 p-3 text-sm">{isMnistDataset(project.task.dataset)&&!project.task.only_personal?<><p className="text-cyan-100">{t('Test officiel séparé : 10 000 images','Separate official test set: 10,000 images')}</p><p className="mt-1 text-xs text-slate-400">{t('Ces images servent à l’évaluation finale. Elles ne participent ni à l’entraînement ni à la validation.','These images are used for final evaluation and do not participate in training or validation.')}</p></>:<><p className="text-cyan-100">{project.task.personal_samples?.length||project.task.only_personal?t('Part du test dans le jeu fourni','Test share in supplied data'):t('Part réservée au test','Test share')}: <strong>{typeof project.task.train_fraction==='number'&&typeof project.task.validation_fraction==='number'&&project.task.train_fraction>0&&project.task.validation_fraction>=0&&project.task.train_fraction+project.task.validation_fraction<1?new Intl.NumberFormat(locale,{style:'percent',maximumFractionDigits:2}).format(1-project.task.train_fraction-project.task.validation_fraction):'—'}</strong></p>{isMnistDataset(project.task.dataset)&&project.task.only_personal?<p className="mt-1 text-xs text-slate-400">{t('Les groupes entraînement, validation et test sont ceux choisis pour les exemples ajoutés.','Training, validation and test groups are the ones assigned to the added examples.')}</p>:settingHelp('test_fraction')}</>}</div>
      {numberSetting('seed',t('Graine aléatoire','Random seed'),'training')}
    </div>
    {(isMnistDataset(project.task.dataset)||project.task.augmentation!=null)&&<ImageAugmentation value={project.task.augmentation} locale={locale} supported={isMnistDataset(project.task.dataset)} error={settingIssue('augmentation')?.message[locale]} onChange={augmentation=>{const task={...project.task};if(augmentation)task.augmentation=augmentation;else delete task.augmentation;updateProject({task})}}/>}
    {chapter.id!=='02'&&<details className="mt-4 rounded-xl border border-slate-800 p-3" open={chapter.id==='03'}><summary className="cursor-pointer text-sm text-cyan-200">{t('Ajouter des exemples (facultatif)','Add examples (optional)')}</summary>
      <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-400">{chapter.data[locale].map((line,i)=><li key={i}>{line}</li>)}</ul>
      <label className="mt-3 flex gap-2 text-sm text-slate-300"><input type="checkbox" checked={!!project.task.only_personal} onChange={event=>updateProject({task:{...project.task,only_personal:event.target.checked}})}/>{t('Utiliser uniquement les exemples ajoutés','Use only added examples')}</label>{(project.task.personal_samples?.length||project.task.only_personal)?<p className="mt-2 text-xs text-slate-400">{t('Chaque exemple ajouté conserve le groupe choisi. Les fractions ci-dessus répartissent les données fournies ; les effectifs préparés indiquent la répartition finale.','Each added example keeps its chosen split. The fractions above split the supplied data; prepared counts show the final distribution.')}</p>:null}
      <div className="mt-4 flex flex-wrap gap-4">{project.task.dataset !== 'circles' ? <DigitDrawing width={projectImage.width} height={projectImage.height} pixelMax={projectImage.pixel_max} pixels={personalPixels} onChange={setPersonalPixels} label={t('Dessiner un chiffre', 'Draw a digit')} locale={locale}/> : <div className="space-y-2"><input aria-label="x" type="number" step="any" value={personalX} onChange={event => setPersonalX(event.target.value)} placeholder="x" className={field}/><input aria-label="y" type="number" step="any" value={personalY} onChange={event => setPersonalY(event.target.value)} placeholder="y" className={field}/></div>}<div className="flex min-w-32 flex-1 flex-col items-start gap-2"><label className="w-full text-xs text-slate-400">{t('Étiquette réelle', 'True label')}<input aria-label={t('Étiquette réelle', 'True label')} type="number" value={sampleLabel} onChange={event => setSampleLabel(event.target.value)} className={`${field} mt-1`} /></label><label className="w-full text-xs text-slate-400">{t('Groupe de l’exemple','Example split')}<select aria-label={t('Groupe de l’exemple', 'Example split')} value={sampleSplit} onChange={event => setSampleSplit(event.target.value as typeof sampleSplit)} className={field}><option value="train">{t('Entraînement', 'Training')}</option><option value="validation">Validation</option><option value="test">Test</option></select></label><p className="text-xs text-slate-400">{t('Entraînement : ajuster les poids. Validation : comparer les essais. Test : mesurer le résultat final.','Training: adjust weights. Validation: compare attempts. Test: measure the final result.')}</p>{editingSample!==undefined&&<p role="status" className="text-xs text-cyan-200">{t('Modification de l’exemple','Editing example')} {editingSample+1}</p>}<button className={button} onClick={addSample}>{editingSample!==undefined?t('Enregistrer la correction','Save correction'):t('Ajouter aux données', 'Add to data')}</button>{editingSample!==undefined&&<button className={button} onClick={clearSampleEditor}>{t('Annuler la correction','Cancel correction')}</button>}{sampleError&&<p role="alert" className="text-xs text-rose-300">{sampleError}</p>}{sampleNotice&&<p role="status" className="text-xs text-cyan-200">{sampleNotice}</p>}</div></div><p className="mt-3 text-sm text-cyan-200">{project.task.personal_samples?.length || 0} {t('exemples personnels', 'personal examples')}</p><PersonalExamples dataset={String(project.task.dataset||'')} samples={project.task.personal_samples||[]} locale={locale} editing={editingSample} onEdit={editSample} onRemove={removeSample}/>
    </details>}
    <button className={`${button} mt-4 border-cyan-700`} disabled={busy||preparing} onClick={prepareData}>{preparing?t('Préparation des données…','Preparing data…'):t('Préparer et inspecter les données','Prepare and inspect data')}</button>
    {settingsNotice('data')}
    {datasetError?.version===datasetContext.current.version&&<p role="alert" className="mt-2 text-sm text-rose-300">{datasetError.message}</p>}{visiblePreview&&<DatasetInspector data={visiblePreview} t={t} locale={locale} loadExamples={query=>api.educationDatasetExamples(project.task,Number(project.training.seed),query)}/>}
  </div>
  </> : null
  const trainingSettings = chapter && chapter.number<5 ? <>
<div className={panel} id="numeric-training">
    <h3 className="mb-3 text-lg font-semibold">{t('Réglages d’entraînement','Training settings')}</h3>
    <NumericTutorialSteps section={tutorial?.sections.training} locale={locale} compact={chapter.id==='02'}/>
    <div className={chapter.id==='02'?"grid grid-cols-2 items-start gap-x-3 gap-y-2":"grid items-start gap-4 sm:grid-cols-2"}>
      {([['epochs',t('Époques','Epochs')],['batch_size',t('Taille de batch','Batch size')],['learning_rate',t('Taux d’apprentissage','Learning rate')],['weight_decay',t('Régularisation des poids','Weight decay')]] as [Exclude<NumericSettingField,'augmentation'>,string][]).map(([key,label])=>numberSetting(key,label,'training'))}
      <label className="block text-xs text-slate-300" htmlFor="education-setting-optimizer">{t('Optimiseur','Optimizer')}<select {...settingProps('optimizer')} aria-label={t('Optimiseur','Optimizer')} value={String(project.training.optimizer||'')} onChange={event=>updateProject({training:{...project.training,optimizer:event.target.value}})} className={`${field} mt-1 ${settingIssue('optimizer')?'border-rose-500':''}`}><option value="">{t('Choisir…','Choose…')}</option><option value="sgd">SGD</option><option value="adam">Adam</option></select>{chapter.id!=='02'&&settingHelp('optimizer')}</label>
      <label className="block text-xs text-slate-300" htmlFor="education-setting-device">{t('Périphérique','Device')}<select {...settingProps('device')} aria-label={t('Périphérique','Device')} value={String(project.training.device||'')} onChange={event=>updateProject({training:{...project.training,device:event.target.value}})} className={`${field} mt-1 ${settingIssue('device')?'border-rose-500':''}`}><option value="">{t('Choisir…','Choose…')}</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option></select>{settingHelp('device')}</label>
    </div>
    {chapter.id==='02'&&<div className="mt-2">{settingHelp('optimizer')}</div>}
    <div className="mt-3 flex flex-wrap gap-2"><button className={`${button} border-cyan-700 bg-cyan-950`} disabled={busy||running} onClick={()=>start()}>{chapter.id==='02'?t('Lancer l’entraînement','Start training'):t('Lancer l’expérience','Run the experiment')}</button>{running&&<button className={button} onClick={()=>act(async()=>{const stopped=await api.stopEducationRun(run!.id);setRun(previous=>previous?{...previous,...stopped}:previous)})}>{t('Arrêter','Stop')}</button>}{canUseCheckpoint&&<button className={button} disabled={busy} onClick={()=>start(run.id)}>{t('Continuer l’entraînement','Continue training')}</button>}</div>{canUseCheckpoint&&<p className="mt-2 text-xs text-slate-400">{chapter.id==='02'?t('Pour poursuivre cet entraînement, augmenter le nombre total d’époques, puis cliquer sur « Continuer l’entraînement ». Pour repartir de poids initialisés, cliquer sur « Lancer l’entraînement ».','To continue this training run, increase the total number of epochs, then click “Continue training”. To start again with initialized weights, click “Start training”.'):t('Pour continuer cette tentative, augmenter le nombre total d’époques, puis cliquer sur « Continuer l’entraînement ». Pour comparer des réglages depuis le début, cliquer sur « Lancer l’expérience ».','To continue this attempt, increase the total number of epochs, then click “Continue training”. To compare settings from the beginning, click “Run the experiment”.')}</p>}
    {errorMessage&&<div ref={failureRef} tabIndex={-1} role="alert" aria-label={chapter.id==='02'?t('Erreur d’entraînement','Training error'):t('Erreur de cette tentative','Attempt error')} className="mt-4 whitespace-pre-wrap rounded-lg border border-rose-600 bg-rose-950/50 p-4 text-sm text-rose-100">
      <strong>{startError?t('Impossible de lancer l’entraînement','Unable to start training'):t('Échec de l’entraînement','Training failed')}{!startError&&<> · {run?.id.slice(0,8)}</>}</strong>
      <p className="mt-2">{failedSettingIssue?failedSettingIssue.message[locale]:typeof runError==='object'&&runError?.code==='out_of_memory'?/cuda/i.test(errorMessage)?t('Mémoire GPU CUDA insuffisante.','Insufficient CUDA GPU memory.'):t('Mémoire insuffisante pour cet entraînement.','Insufficient memory for this training run.'):startError||(!runError?errorMessage:localizeError(errorMessage,locale))}</p>
      {failedSettingIssue?<button className={`${button} mt-2`} onClick={()=>{setValidationScope('training');window.setTimeout(()=>focusSetting(failedSettingIssue.field),0)}}>{t('Compléter ce réglage','Complete this setting')}</button>:<FailureHint code={typeof runError==='object'?runError?.code:undefined} t={t}/>}
      {typeof runError==='object'&&runError?.node_id&&<button className={`${button} mt-2`} onClick={()=>{setSelectedNode(runError.node_id);window.setTimeout(()=>revealElement('numeric-editor')?.scrollIntoView?.({block:'center',behavior:'smooth'}),0)}}>{t('Sélectionner la brique','Select brick')}</button>}
      {run&&!startError&&<a className={`${button} ml-2 mt-2 inline-block`} href={api.educationLogUrl(run.id)} target="_blank" rel="noreferrer">{t('Journal du processus','Process log')}</a>}
      <details className="mt-2"><summary className="cursor-pointer text-xs">{t('Détail de l’erreur','Error details')}</summary><p className="mt-2">{errorMessage}</p></details>
    </div>}
    {settingsNotice('training')}
    <details className="mt-4"><summary className="cursor-pointer text-xs text-cyan-200">{t('Formules et code du calcul', 'Computation formulas and code')}</summary><pre className="mt-2 overflow-auto rounded-lg bg-slate-950 p-3 text-xs text-slate-300">{'logits = model(inputs)\nprobabilities = softmax(logits, dim=-1)\nloss = cross_entropy(logits, labels)\noptimizer.zero_grad()\nloss.backward()\noptimizer.step()\n\np(y=k | x) = exp(zₖ) / Σⱼ exp(zⱼ)\nL = −mean(log p(y_true | x))\nSGD: θ ← θ − learning_rate × ∇θL'}</pre><p className="mt-2 text-xs text-slate-400">{t('La perte mesure l’erreur des scores par rapport aux réponses attendues. La rétropropagation calcule les gradients, puis l’optimiseur corrige les poids. Adam maintient aussi des moyennes des gradients et de leurs carrés.', 'Loss measures score error against expected answers. Backpropagation computes gradients, then the optimizer updates weights. Adam also maintains averages of gradients and their squares.')}</p></details>
  </div>
  </> : null
  const trainingResults = chapter && chapter.number<5 ? <>
<section className={`${panel} mt-3`}><div className="mb-4 flex flex-wrap items-center gap-3"><h3 className="mr-auto text-lg font-semibold">{t('Entraînement', 'Training')}</h3><select aria-label={chapter.id==='02'?t('Entraînement enregistré','Saved training run'):t('Tentative','Attempt')} value={run?.id || ''} onChange={event=>selectRun(event.target.value)} className={`${field} w-auto max-w-sm`}><option value="">{t('Choisir un entraînement…', 'Choose a training run…')}</option>{runs.map(item => <option key={item.id} value={item.id}>{runChoiceLabel(item)}</option>)}</select>{run && <a className={button} href={api.educationLogUrl(run.id)} target="_blank" rel="noreferrer">{t('Journal du processus', 'Process log')}</a>}{canUseCheckpoint && run && <a className={button} href={api.educationExportUrl(run.id)}>{t('Exporter modèle et code', 'Export model and code')}</a>}</div><NumericTutorialSteps section={chapter.id==='02'&&tutorial?.sections.observation?{...tutorial.sections.observation,steps:tutorial.sections.observation.steps.filter(step=>step.id==='curves')}:tutorial?.sections.observation} locale={locale}/>{chapter.id==='02'&&run&&<TrainingBatchOverview run={run} locale={locale}/>}{!run ? <p className="text-sm text-slate-400">{t('Les courbes et les mesures apparaîtront au lancement de l’entraînement.', 'Curves and measurements will appear when training starts.')}</p> : <><p className="mb-3 text-sm text-cyan-200">{t('État', 'Status')}: {({queued:t('en attente','queued'),starting:t('démarrage','starting'),stopping:t('arrêt en cours','stopping'),running:t('en cours','running'),completed:t('terminé','completed'),failed:t('échec','failed'),error:t('échec','error'),stopped:t('arrêté','stopped'),interrupted:t('interrompu','interrupted')} as Record<string,string>)[run.status] || run.status} · {run.id}</p>{run.request && <details className="mb-3"><summary className="cursor-pointer text-xs text-cyan-200">{t('Configuration de cet entraînement', 'Configuration for this training run')}</summary><button className={`${button} mt-2`} onClick={() => updateProject({graph:clone(run.request!.graph),task:clone(run.request!.task),training:clone(run.request!.training)})}>{t('Charger cette configuration dans l’atelier', 'Load this configuration into the workshop')}</button><pre className="mt-2 max-h-60 overflow-auto rounded bg-slate-950 p-3 text-xs">{JSON.stringify(run.request,null,2)}</pre></details>}
        {chapter.id!=='02' && runDataset && <DatasetInspector data={runDataset} t={t} locale={locale} loadExamples={run?.request?query=>api.educationDatasetExamples(run.request!.task,Number(run.request!.training.seed),query):undefined} onSelectExample={canUseCheckpoint?selectExample:undefined}/>}
        <div className="mx-auto max-w-3xl [&_svg]:max-h-52"><Curves runs={comparison ? [run,comparison] : [run]} t={t}/></div>{chapter.id==='02'&&<p className="mt-2 text-xs text-slate-400">{t('Les pertes sont calculées sur les groupes d’entraînement et de validation en mode évaluation. Les captures ci-dessous conservent une mise à jour du premier batch de chaque époque.','Losses are computed over the training and validation splits in evaluation mode. The captures below retain one update from the first batch of each epoch.')}</p>}<details className="mt-4 rounded-lg border border-slate-800 p-3"><summary className="cursor-pointer text-sm text-cyan-200">{t('Comparer des entraînements (facultatif)',chapter.id==='02'?'Compare training runs (optional)':'Compare training attempts (optional)')}</summary><div className="mt-3"><h3 className="mb-2 text-sm">{t('Comparer deux expériences', 'Compare two experiments')}</h3><p className="mb-3 text-xs text-slate-400">{t('Choisir un autre entraînement terminé pour superposer les courbes et comparer les réglages.','Choose another completed training run to overlay the curves and compare the settings.')}</p><select aria-label={chapter.id==='02'?t('Entraînement de comparaison','Comparison training run'):t('Tentative de comparaison','Comparison attempt')} value={compareId} onChange={event=>chooseComparison(event.target.value)} className={field}><option value="">{t('Choisir…', 'Choose…')}</option>{runs.filter(item=>item.id!==run.id&&item.status==='completed').map(item => <option key={item.id} value={item.id}>{runChoiceLabel(item)}</option>)}</select><button className={`${button} mt-2`} disabled={!compareId||busy||run.status!=='completed'} onClick={compareAttempts}>{t('Superposer et comparer', 'Overlay and compare')}</button>{comparison && <><NumericRunComparison a={run} b={comparison} report={comparisonReport} locale={locale}/><details className="mt-2 text-xs"><summary className="cursor-pointer">{t('Configurations enregistrées', 'Saved configurations')}</summary><pre className="mt-2 max-h-48 overflow-auto">{JSON.stringify({a:run.request,b:comparison.request},null,2)}</pre></details></>}</div><details className="mt-4"><summary className="cursor-pointer text-xs text-cyan-200">{t('Vérifier une reprise (avancé)','Verify a resume (advanced)')}</summary><ResumeVerification key={`${run.id}:${comparison?.id}`} run={run} comparison={comparison} locale={locale} onVerified={()=>setAchievementRevision(value=>value+1)}/></details></details>
        {metric && <p className="mt-3 text-xs text-slate-400">{t('Dernière mesure', 'Latest measurement')}: {Object.entries(metric).filter(([key,value]) => metricLabels[key] && typeof value === 'number').map(([key,value]) => `${metricLabels[key]}: ${new Intl.NumberFormat(locale,key.endsWith('_accuracy')?{style:'percent',maximumFractionDigits:2}:key==='step'||key==='epoch'?{maximumFractionDigits:0}:{maximumSignificantDigits:4}).format(Number(value))}`).join(' · ')}</p>}
        {chapter.id!=='02'&&recordedComputation}
        {run.result?.decision_boundary && <DecisionMap data={run.result.decision_boundary} t={t} samples={runDataset?.examples || []}/>}{chapter.id!=='02'&&run.result && <div className="mt-5"><h3 className="font-semibold">{t('Évaluation finale', 'Final evaluation')}</h3><p className="my-2 text-xs text-slate-400">{t('La perte mesure l’erreur du modèle. Chaque tableau compte les réponses : le chiffre attendu est à gauche, celui proposé par le modèle en haut.', 'Loss measures model error. Each table counts answers: the expected class is on the left and the model’s answer at the top.')}</p><div className="grid gap-3 md:grid-cols-3">{['train','validation','test'].map(split => { const result = run.result?.[split] || run.result?.evaluation?.[split] || run.result?.metrics?.[split]; const confusion = result?.confusion_matrix || result?.confusion; return result && <div key={split} className="rounded-xl bg-slate-950 p-3 text-xs"><p className="mb-2 text-cyan-200">{split === 'train' ? t('Entraînement','Training') : split === 'test' ? 'Test' : 'Validation'}</p><p>{t('Bonnes réponses','Correct answers')}: {typeof result.accuracy === 'number' ? new Intl.NumberFormat(locale,{style:'percent',maximumFractionDigits:1}).format(result.accuracy) : '—'} · {t('Perte','Loss')}: {typeof result.loss === 'number' ? result.loss.toFixed(4) : '—'}</p>{confusion && <table aria-label={`${t('Réponses','Answers')} · ${split}`} className="mt-2 w-full table-fixed text-[10px]"><thead><tr><th scope="col" title={t('Attendu / proposé','Expected / predicted')}>↓ / →</th>{confusion.map((_:unknown,index:number)=><th key={index} scope="col">{index}</th>)}</tr></thead><tbody>{confusion.map((row:number[],i:number)=><tr key={i}><th scope="row">{i}</th>{row.map((count,j)=><td key={j} className={`border border-slate-800 p-0.5 text-center ${i===j?'bg-cyan-950 text-cyan-100':'text-slate-400'}`}>{count}</td>)}</tr>)}</tbody></table>}</div> })}</div><details className="mt-3"><summary className="cursor-pointer text-xs text-cyan-200">{t("Résultats et liste des fichiers", "Results and file list")}</summary><pre className="mt-2 max-h-72 overflow-auto rounded bg-slate-950 p-3 text-xs">{JSON.stringify(run.result,null,2)}</pre></details></div>}
      </>}</section>
  </> : null
  const modelTest = chapter && chapter.number<5 ? <>
<section id="numeric-try" className={panel} aria-labelledby="numeric-try-title">
  <h3 id="numeric-try-title" className="mb-3 text-lg font-semibold">{t('Test du modèle','Test the model')}</h3>
  <NumericTutorialSteps section={tutorial?.sections.try} locale={locale}/>
  {!canUseCheckpoint&&<p className="mb-3 rounded-lg bg-slate-950 p-3 text-sm text-slate-300">{running?t('L’entraînement est en cours. Le modèle pourra être testé une fois terminé.','Training is in progress. The model can be tested when it finishes.'):t('Entraîner le réseau ou sélectionner une tentative contenant un modèle sauvegardé.','Train the network or select an attempt with a saved model.')}</p>}
  {canUseCheckpoint&&<p className="mb-3 text-xs text-slate-400">{t('Modèle utilisé : tentative','Model used: attempt')} {run?.id.slice(0,8)}{!currentGraphMatches&&<> · {t('Le réseau de l’atelier a changé ; cet essai utilise le modèle déjà entraîné.','The workshop network has changed; this trial uses the model already trained.')}</>}</p>}
  {predictionDataset==='mnist'&&<details className="mb-4 rounded-lg border border-slate-700 p-3"><summary className="cursor-pointer text-sm text-cyan-200">{t('Choisir une image du test MNIST','Choose an MNIST test image')}</summary><p className="mt-2 text-xs text-slate-400">{t('Choisir un chiffre du groupe test, charger son image, puis demander la prédiction. Comparer ensuite avec un dessin dans la grille.','Choose a digit from the test split, load its image, then request a prediction. Compare it with a drawing in the grid.')}</p>{runDataset&&run?.request?<DatasetInspector key={run.id} data={runDataset} t={t} locale={locale} fixedSplit="test" loadExamples={query=>api.educationDatasetExamples(run.request!.task,Number(run.request!.training.seed),query)} onSelectExample={selectExample}/>:<p className="mt-2 text-xs text-slate-400">{canUseCheckpoint?t('Chargement des informations du modèle…','Loading model information…'):t('La galerie sera disponible avec un modèle entraîné.','The gallery is available with a trained model.')}</p>}</details>}
  {predictionDataset!=='circles'?<DigitDrawing width={predictionImage.width} height={predictionImage.height} pixelMax={predictionImage.pixel_max} pixels={pixels} onChange={setPixels} label={t('Exemple à prédire','Example to predict')} locale={locale}/>:<div className="mb-3 flex gap-2"><input aria-label={t('Coordonnée x à prédire','Prediction x coordinate')} type="number" step="any" value={pointX} onChange={event=>setPointX(event.target.value)} placeholder="x" className={field}/><input aria-label={t('Coordonnée y à prédire','Prediction y coordinate')} type="number" step="any" value={pointY} onChange={event=>setPointY(event.target.value)} placeholder="y" className={field}/></div>}
  {predictionDataset==='mnist'&&<div className="mt-4 flex flex-wrap items-start gap-4 rounded-lg border border-slate-800 p-3"><figure><GrayscaleImage values={pixels} image={predictionImage} label={t('Pixels envoyés au modèle','Pixels sent to the model')}/><figcaption className="mt-1 text-xs text-slate-400">{t('Pixels envoyés au modèle','Pixels sent to the model')}</figcaption></figure><div className="max-w-md space-y-3 text-sm text-slate-300"><p>{t('Le dessin est transmis tel qu’il apparaît, sans recadrage ni recentrage. Le modèle applique la normalisation enregistrée lors de son entraînement.','The drawing is sent as shown, without cropping or recentering. The model applies the normalization saved during training.')}</p>{selectedImageLabel!==undefined?<p>{t('Étiquette attendue','Expected label')}: {selectedImageLabel}</p>:<label className="block text-xs text-slate-400">{t('Chiffre dessiné (facultatif)','Drawn digit (optional)')}<select aria-label={t('Chiffre dessiné (facultatif)','Drawn digit (optional)')} value={expectedDigit} onChange={event=>setExpectedDigit(event.target.value)} className={`${field} mt-1 max-w-48`}><option value="">{t('Non renseigné','Not specified')}</option>{Array.from({length:10},(_,i)=><option key={i} value={i}>{i}</option>)}</select><span className="mt-1 block">{t('Cette indication sert uniquement à comparer la réponse. Elle n’est pas transmise au modèle.','This label is only used to compare the answer. It is not sent to the model.')}</span></label>}</div></div>}
  {canUseCheckpoint&&<button className={`${button} mt-4 border-cyan-700`} disabled={busy||predicting} onClick={predict}>{predicting?t('Prédiction en cours…','Predicting…'):t('Prédire l’exemple','Predict the example')}</button>}
  {predictionError&&<p role="alert" className="mt-3 text-sm text-rose-300">{predictionError}</p>}
  {currentPrediction&&<div className="mt-4 rounded-xl border border-cyan-800 bg-slate-950 p-4" aria-label={t('Résultat du dessin','Drawing result')}>
    <p className="text-xs text-slate-400">{t('Dernière prédiction calculée','Last computed prediction')}</p>
    {predictionDataset==='mnist'&&predictedInput&&<figure className="my-3"><GrayscaleImage values={currentPrediction.predictions?.[0]?.inputs||predictedInput} image={predictionImage} label={t('Image utilisée pour cette prédiction','Image used for this prediction')}/><figcaption className="mt-1 text-xs text-slate-400">{t('Image utilisée pour cette prédiction','Image used for this prediction')}</figcaption></figure>}
    <p className="mt-2 text-xl font-semibold text-cyan-100">{predictionDataset==='circles'?t('Classe prédite','Predicted class'):t('Chiffre reconnu','Recognized digit')}: {classLabel(Number(currentPrediction.predictions?.[0]?.label??currentPrediction.predictions?.[0]??currentPrediction.classes?.[0]))}</p>
    {predictionDataset==='mnist'&&(selectedImageLabel!==undefined||expectedDigit!=='')&&<p className="mt-2 text-sm font-semibold text-slate-200">{Number(currentPrediction.predictions?.[0]?.label??currentPrediction.predictions?.[0]??currentPrediction.classes?.[0])===Number(selectedImageLabel??expectedDigit)?t('Réponse correcte','Correct answer'):t('Réponse incorrecte','Incorrect answer')} · {t('attendu','expected')} {selectedImageLabel??expectedDigit}</p>}
    <p className="mt-2 text-sm text-slate-400">{t('Les probabilités indiquent les réponses que le modèle juge les plus plausibles. Il peut se tromper.','Probabilities show which answers the model considers most plausible. It can be wrong.')}</p>
    {probabilities.map((value:number,i:number)=><div key={i} className="mt-2 flex items-center gap-2 text-xs"><span className="w-28 truncate" title={classLabel(i)}>{classLabel(i)}</span><div className="h-3 flex-1 rounded bg-slate-800"><div className="h-full rounded bg-cyan-400" style={{width:`${value*100}%`}}/></div><span className="w-14 text-right">{(value*100).toFixed(1)}%</span></div>)}
    {predictionLayers.length>0&&<details className="mt-4"><summary className="cursor-pointer text-sm text-cyan-200">{t('Voir les activations de ce dessin','See this drawing’s activations')}</summary><label className="mt-3 block text-xs text-slate-400">{t('Couche de cette prédiction','Layer for this prediction')}<select aria-label={t('Couche de cette prédiction','Layer for this prediction')} value={predictionLayer?.node_id||''} onChange={event=>setSelectedNode(event.target.value)} className={`${field} mt-1`}>{predictionLayers.map((item,index)=><option key={item.node_id} value={item.node_id}>{observationLayerLabel(item,index)}</option>)}</select></label><NumericArray t={t} values={predictionLayer?.activations} label={t('Activations de l’exemple prédit','Activations of the predicted example')}/></details>}
  </div>}
</section>
  </> : null

  const isFoundation=chapter?.id==='01'||chapter?.id==='02'
  const needsMnist=!!chapter&&['02','03','04'].includes(chapter.id)&&!!project.task.dataset&&project.task.dataset!=='mnist'
  const chapterOneDraft=readDraft('01')
  const chapterOneSource=chapterOneDraft.task.dataset==='mnist'&&chapterOneDraft.graph.nodes.length?chapterOneDraft:projects.find(item=>item.chapter_id==='01'&&item.task.dataset==='mnist'&&item.graph.nodes.length)
  const foundationReady=(project.task.dataset==='mnist'&&run?.request?.task.dataset==='mnist')&&canUseCheckpoint&&run?.status==='completed'&&currentGraphMatches&&run?.request?.task.dataset===project.task.dataset&&(!['03','04'].includes(chapter?.id||'')||JSON.stringify([run?.request?.task.normalization,run?.request?.task.noise,run?.request?.task.train_fraction,run?.request?.task.validation_fraction,!!run?.request?.task.only_personal,run?.request?.task.personal_samples||[]])===JSON.stringify([studyTask(project.task).normalization,studyTask(project.task).noise,studyTask(project.task).train_fraction,studyTask(project.task).validation_fraction,!!project.task.only_personal,project.task.personal_samples||[]])&&JSON.stringify(['translate_pixels','rotation_degrees','scale_min','scale_max'].map(key=>(run?.request?.task.augmentation as Record<string,unknown>|undefined)?.[key]??null))===JSON.stringify(['translate_pixels','rotation_degrees','scale_min','scale_max'].map(key=>(studyTask(project.task).augmentation as Record<string,unknown>|undefined)?.[key]??null)))
  const learningFailure=startError||errorMessage||error
  const learningError=learningFailure?<div ref={failureRef} tabIndex={-1} role="alert" className="mt-3 rounded-lg border border-rose-700 bg-rose-950/30 p-3 text-sm text-rose-100">
    <p>{localizeError(learningFailure,locale)}</p>
    {typeof runError==='object'&&runError?.node_id&&<button className={`${button} mt-2`} onClick={()=>{if(chapter?.id!=='01'){openChapter('01');return}setSelectedNode(runError.node_id);revealElement('numeric-editor')?.scrollIntoView?.({block:'center',behavior:'smooth'})}}>{chapter?.id!=='01'?t('Corriger le réseau au chapitre 1','Correct the network in chapter 1'):t('Corriger la couche','Correct the layer')}</button>}
    {conflict&&<button className={`${button} mt-2`} onClick={()=>{setProject(conflict);setConflict(undefined);setError('')}}>{t('Recharger les réglages enregistrés','Reload saved settings')}</button>}
    {run&&terminalFailure&&<a href={api.educationLogUrl(run.id)} target="_blank" rel="noreferrer" className="mt-2 inline-block text-xs underline">{t('Détails de l’erreur','Error details')}</a>}
  </div>:null
  const learningControls=isFoundation?<>
    <LearningTrainingControls chapterId={chapter!.id as '01'|'02'} training={project.training} locale={locale} running={running} pending={startingTraining} disabled={busy&&!startingTraining||!persistence.ready} onChange={patch=>{setError('');updateProject({training:{...project.training,...patch}})}} onStart={startLearning} onStop={()=>void act(async()=>{if(run){const stopped=await api.stopEducationRun(run.id);setRun(previous=>previous?{...previous,...stopped}:previous)}})}/>
    {learningError}
  </>:null
  const learningCurves=<section className={panel}>
    {(runs.length>1||runs.length===1&&run?.id!==runs[0].id)&&<label className="mb-3 block text-xs text-slate-400">{t('Entraînement à observer','Training to inspect')}<select aria-label={t('Entraînement enregistré','Saved training run')} disabled={running||startingTraining||busy} value={run?.id||''} onChange={event=>selectRun(event.target.value)} className={`${field} mt-1`}><option value="">{t('Choisir un entraînement','Choose training')}</option>{runs.map((item,index)=><option key={item.id} value={item.id}>{learningRunLabel(item,index)}</option>)}</select></label>}
    {run?<>
      <div className="mx-auto max-w-3xl [&_svg]:max-h-48"><Curves runs={[run]} t={t} learning/></div>
      {metric&&<p className="mt-2 text-xs text-slate-400">{t('Époque','Epoch')} {metric.epoch??'—'} · {t('Perte entraînement','Training loss')} {typeof metric.train_loss==='number'?metric.train_loss.toFixed(4):'—'} · {t('Perte validation','Validation loss')} {typeof metric.validation_loss==='number'?metric.validation_loss.toFixed(4):'—'}</p>}
      {chapter?.id==='01'&&typeof run.result?.evaluation?.test?.accuracy==='number'&&<p className="mt-2 text-sm text-cyan-100">{t('Images correctement classées sur le test','Correctly classified test images')} : {new Intl.NumberFormat(locale,{style:'percent',maximumFractionDigits:1}).format(run.result.evaluation.test.accuracy)}</p>}
    </>:<p className="text-sm text-slate-400">{t('Les courbes apparaîtront pendant l’entraînement.','Curves will appear during training.')}</p>}
  </section>
  const learningNetwork=<section className={panel}>
    <p className="text-sm text-slate-300">{t('Le réseau et les images du chapitre 1 servent à observer comment les poids changent pendant l’entraînement.','The chapter 1 network and images are used to observe how weights change during training.')}</p>
    {project.graph.nodes.length>0&&<p className="mt-2 text-xs text-cyan-100">{project.graph.nodes.map(node=>node.kind==='input'?`${t('Entrée','Input')} ${node.params.features??'?'}`:node.kind==='linear'?String(node.params.out_features??'?'):node.kind==='activation'?String(node.params.name||'?').toUpperCase():'Dropout').join(' → ')}</p>}
    {chapterOneSource?<button className={`${button} mt-3`} disabled={busy||running} onClick={()=>reuseChapterOne(chapterOneSource)}>{t('Reprendre le réseau du chapitre 1','Reuse the chapter 1 network')}</button>:<button className={`${button} mt-3`} onClick={()=>openChapter('01')}>{t('Construire le réseau au chapitre 1','Build the network in chapter 1')}</button>}
    <p className="mt-2 text-xs text-slate-400">{t('Chaque nouvel entraînement repart des poids initiaux, avec la même graine.','Each new training run starts from initial weights, using the same seed.')}</p>
  </section>
  const learningReplay=<section className={panel}>
    {observations.length>0?<LearningUpdateExplorer key={run?.id} observation={observation||{}} previousObservation={captureReplay.previousObservation} referenceObservation={captureReplay.referenceObservation} graph={run?.request?.graph||project.graph} training={run?.request?.training||{}} locale={locale} loading={captureReplay.loading}/>:<p className="text-sm text-slate-400">{t('La première mise à jour sera visible après le début de l’entraînement.','The first update will appear after training starts.')}</p>}
    <CaptureTimeline minimal observations={observations} index={observationIndex} onChange={setObservationIndex} locale={locale} loading={captureReplay.loading} error={captureReplay.error} comparisonError={captureReplay.comparisonError} onRetry={captureReplay.retry}/>
    <LearningUpdateGuide locale={locale} onOpenChapter={openChapter}/>
  </section>
  const learningTest=<section id="numeric-try" className={panel}>
    <p className="mb-3 text-sm text-slate-300">{t('Dessiner un chiffre, puis demander la réponse du modèle. Effacer le dessin pour essayer une autre écriture.','Draw a digit, then request the model’s answer. Clear the drawing to try another handwriting style.')}</p>
    {!foundationReady&&<p className="mb-3 text-xs text-amber-200">{running?t('Entraînement en cours…','Training in progress…'):canUseCheckpoint?t('Les réglages ont changé. Entraîner le modèle pour essayer cette version.','Settings have changed. Train the model to try this version.'):t('Entraîner le réseau avant de demander une prédiction.','Train the network before requesting a prediction.')}</p>}
    <div className="grid grid-cols-[280px_minmax(0,1fr)] items-start gap-5">
      <div>
        {predictionDataset==='circles'?<div className="flex gap-2"><input aria-label="x" type="number" value={pointX} onChange={event=>setPointX(event.target.value)} className={field}/><input aria-label="y" type="number" value={pointY} onChange={event=>setPointY(event.target.value)} className={field}/></div>:<DigitDrawing width={predictionImage.width} height={predictionImage.height} pixelMax={predictionImage.pixel_max} pixels={pixels} onChange={setPixels} label={t('Chiffre à reconnaître','Digit to recognize')} locale={locale}/>}
        <button className={`${button} mt-3 border-cyan-700 bg-cyan-950`} disabled={!foundationReady||predicting||loadingTestImage} onClick={()=>void predict()}>{predicting?t('Prédiction…','Predicting…'):t('Prédire','Predict')}</button>
      </div>
      <div aria-live="polite">
        {predictionError&&<p role="alert" className="mb-2 text-sm text-rose-200">{predictionError}</p>}
        {currentPrediction?<><p className="mb-3 text-xl font-semibold text-cyan-100">{t('Réponse du modèle','Model answer')} : {classLabel(Number(currentPrediction.predictions?.[0]?.label??currentPrediction.predictions?.[0]??currentPrediction.classes?.[0]))}</p><div aria-label={t('Probabilités','Probabilities')}>{probabilities.map((value:number,index:number)=><div key={index} className="mb-2 flex items-center gap-2 text-xs"><span className="w-28 truncate">{classLabel(index)}</span><div className="h-2 flex-1 rounded bg-slate-800"><div className="h-full rounded bg-cyan-400" style={{width:`${value*100}%`}}/></div><span className="w-14 text-right">{(value*100).toFixed(1)}%</span></div>)}</div><p className="mt-3 text-xs text-slate-400">{t('Une probabilité élevée peut accompagner une erreur. Essayer plusieurs dessins.','A high probability can accompany an error. Try several drawings.')}</p></>:<p className="text-sm text-slate-500">{t('La réponse et les dix probabilités apparaîtront ici.','The answer and ten probabilities will appear here.')}</p>}
      </div>
    </div>
    {currentPrediction&&chapter?.id==='01'&&<ObservationGuide chapterId="01" place="generation" locale={locale}/>}
    {chapter?.id==='01'&&foundationReady&&currentPrediction&&run?.request&&<PredictionCalculation key={`${run.id}:${currentPrediction._inputVersion}`} runId={run.id} graph={run.request.graph} prediction={currentPrediction} dataset="mnist" locale={locale}/>}
  </section>
  const isDataStudy=chapter?.id==='03'||chapter?.id==='04'
  const studySourceIds=chapter?.id==='04'?['03','02','01']:['02','01']
  const studySource=studySourceIds.map(id=>readDraft(id)).find(item=>item.task.dataset==='mnist'&&item.graph.nodes.length)||studySourceIds.flatMap(id=>projects.filter(item=>item.chapter_id===id&&item.task.dataset==='mnist'&&item.graph.nodes.length))[0]
  const studyTaskValues=studyTask(project.task)
  const collection=project.task.personal_samples||[]
  const selectedExampleIndex=Math.max(0,Math.min(collectionIndex,collection.length-1))
  const selectedExample=collection[selectedExampleIndex]
  const studyClassCount=project.task.dataset==='circles'?2:10
  const prepared=visiblePreview
  const countFor=(split:string)=>{const value=prepared?.splits?.[split];return typeof value==='number'?value:typeof value?.count==='number'?value.count:'—'}
  const studyReuse=<section className={panel}>
    <p className="text-sm text-slate-300">{chapter?.id==='03'?t('Reprendre le reconnaisseur pour étudier les exemples qui lui permettent d’apprendre.','Reuse the recognizer to study the examples it learns from.'):t('Reprendre le réseau et les données pour comparer trois façons de l’entraîner. La référence du chapitre 4 retire le dropout et les variations d’images.','Reuse the network and data to compare three ways of training it. The chapter 4 baseline removes dropout and image variations.')}</p>
    {project.graph.nodes.length>0&&<p className="mt-2 text-xs text-cyan-100">{String(project.task.dataset||'MNIST')} · {parameters.toLocaleString(locale)} {t('paramètres','parameters')} · {neuronStructure(project.graph).nodes.filter(node=>node.kind==='linear').map(node=>String(node.params.out_features??'?')).join(' → ')}</p>}
    {studySource?<button className={`${button} mt-3`} disabled={busy||running} onClick={()=>reuseStudy(studySource)}>{t('Reprendre le réseau du chapitre','Reuse the network from chapter')} {Number(studySource.chapter_id)}</button>:<button className={`${button} mt-3`} onClick={()=>openChapter('01')}>{t('Construire le réseau au chapitre 1','Build the network in chapter 1')}</button>}
    {isMnistDataset(project.task.dataset)&&<p className="mt-2 text-xs text-slate-400">{chapter?.id==='04'?t('La normalisation et les groupes de données sont conservés pour les trois versions.','Normalization and data splits are retained for all three versions.'):t('La préparation des images est conservée. Les dessins de validation et de test restent séparés.','Image preparation is retained. Validation and test drawings remain separate.')}</p>}
  </section>
  const collectionView=<section className={panel}>
    <p className="mb-3 text-sm text-slate-300">{t('Dessiner, indiquer la réponse attendue et choisir le groupe de l’exemple. Des dessins différents en validation et en test permettent d’évaluer de nouvelles écritures.','Draw, enter the expected answer and choose the example’s split. Different validation and test drawings measure new handwriting styles.')}</p>
    {!project.task.dataset&&<p className="mb-3 text-sm text-amber-200">{t('Reprendre d’abord le réseau et les données de l’étape précédente.','First reuse the network and data from the previous step.')}</p>}
    <div className="grid grid-cols-[270px_minmax(0,1fr)] items-start gap-5">
      <div>{project.task.dataset==='circles'?<div className="flex gap-2"><input aria-label="x" type="number" value={personalX} onChange={event=>setPersonalX(event.target.value)} className={field}/><input aria-label="y" type="number" value={personalY} onChange={event=>setPersonalY(event.target.value)} className={field}/></div>:<DigitDrawing width={projectImage.width} height={projectImage.height} pixelMax={projectImage.pixel_max} pixels={personalPixels} onChange={setPersonalPixels} label={t('Exemple à ajouter','Example to add')} locale={locale} disabled={running||busy}/>}
        <div className="mt-3 grid grid-cols-2 gap-2"><label className="text-xs text-slate-400">{t('Étiquette attendue','Expected label')}<select aria-label={t('Étiquette attendue','Expected label')} value={sampleLabel} disabled={busy||running} onChange={event=>setSampleLabel(event.target.value)} className={`${field} mt-1`}><option value="">{t('Choisir…','Choose…')}</option>{Array.from({length:studyClassCount},(_,label)=><option key={label} value={label}>{classLabel(label,project.task.dataset)}</option>)}</select></label><label className="text-xs text-slate-400">{t('Groupe','Split')}<select aria-label={t('Groupe de l’exemple','Example split')} value={sampleSplit} disabled={busy||running} onChange={event=>setSampleSplit(event.target.value as 'train'|'validation'|'test')} className={`${field} mt-1`}><option value="train">{t('Entraînement','Training')}</option><option value="validation">Validation</option><option value="test">Test</option></select></label></div>
        <button className={`${button} mt-3 border-cyan-700`} disabled={busy||running||!project.task.dataset} onClick={()=>{const next=editingSample??collection.length;addSample();setCollectionIndex(next)}}>{editingSample===undefined?t('Ajouter l’exemple','Add example'):t('Enregistrer la correction','Save correction')}</button>{editingSample!==undefined&&<button className={`${button} mt-3 ml-2`} onClick={clearSampleEditor}>{t('Annuler','Cancel')}</button>}
        {sampleError&&<p role="alert" className="mt-2 text-xs text-rose-200">{sampleError}</p>}{sampleNotice&&<p role="status" className="mt-2 text-xs text-cyan-200">{sampleNotice}</p>}
      </div>
      <div><h3 className="mb-2 text-sm font-semibold">{t('Exemples ajoutés','Added examples')} · {collection.length}</h3>{selectedExample?<>
        <select aria-label={t('Exemple ajouté à examiner','Added example to inspect')} value={selectedExampleIndex} onChange={event=>setCollectionIndex(Number(event.target.value))} className={field}>{collection.map((sample,index)=><option key={index} value={index}>{index+1} · {classLabel(sample.label,project.task.dataset)} · {sample.split==='train'?t('Entraînement','Training'):sample.split==='test'?'Test':'Validation'}</option>)}</select>
        {selectedExample.inputs.length===64||selectedExample.inputs.length===784?<figure className="mt-3"><GrayscaleImage values={selectedExample.inputs} image={projectImage} label={t('Dessin ajouté','Added drawing')} className="w-28"/><figcaption className="mt-2 text-xs text-slate-400">{t('Étiquette','Label')} {classLabel(selectedExample.label,project.task.dataset)}</figcaption></figure>:<p className="mt-2 text-xs">{selectedExample.inputs.join(' · ')}</p>}
        <div className="mt-2 flex gap-2"><button className={button} disabled={busy||running} onClick={()=>editSample(selectedExampleIndex)}>{t('Modifier','Edit')}</button><button className={button} disabled={busy||running} onClick={()=>removeSample(selectedExampleIndex)}>{t('Retirer','Remove')}</button></div>
      </>:<p className="text-sm text-slate-500">{t('Les dessins ajoutés apparaîtront ici.','Added drawings will appear here.')}</p>}
      <label className="mt-4 flex items-center gap-2 text-xs text-slate-300"><input type="checkbox" disabled={busy||running} checked={!!project.task.only_personal} onChange={event=>updateProject({task:{...project.task,only_personal:event.target.checked}})}/>{t('Entraîner uniquement sur les exemples ajoutés','Train only on added examples')}</label>
      <p className="mt-1 text-xs text-slate-500">{t('Prévoir alors des dessins dans les trois groupes.','Include drawings in all three splits for this experiment.')}</p>
      <fieldset className="mt-3 text-xs text-slate-400"><legend className="mb-1">{t('Normalisation','Normalization')}</legend>{(['unit','none'] as const).map(value=><label key={value} className="mr-4 inline-flex items-center gap-1"><input type="radio" name="study-normalization" checked={studyTaskValues.normalization===value} disabled={busy||running} onChange={()=>updateProject({task:{...project.task,normalization:value}})}/>{value==='unit'?t('Pixels entre 0 et 1','Pixels between 0 and 1'):t('Pixels bruts','Raw pixels')}</label>)}</fieldset><TechniqueOptions chapterId="03" optionKeys={['normalization:unit','normalization:none']} locale={locale}/>
      {isMnistDataset(project.task.dataset)&&<label className="mt-3 flex items-center gap-2 text-xs text-slate-300"><input type="checkbox" disabled={busy||running} checked={!!studyTaskValues.augmentation&&typeof studyTaskValues.augmentation==='object'&&Object.keys(studyTaskValues.augmentation).length>0} onChange={event=>updateProject({task:{...project.task,augmentation:event.target.checked?{...RECOMMENDED_IMAGE_AUGMENTATION}:{}}})}/>{t('Varier les images pendant l’entraînement','Vary images during training')}</label>}{isMnistDataset(project.task.dataset)&&<TechniqueOptions chapterId="03" optionKeys={['data:augmentation']} locale={locale}/>}
      </div>
    </div>
    <div className="mt-4 border-t border-slate-800 pt-3"><h3 className="text-sm font-semibold">{t('Répartition des données','Data distribution')}</h3>{preparing&&<p role="status" className="mt-1 text-xs text-cyan-200">{t('Préparation des images…','Preparing images…')}</p>}{datasetError?.version===datasetContext.current.version&&<p role="alert" className="mt-2 text-xs text-rose-200">{datasetError.message}</p>}
      <table className="mt-2 w-full table-fixed text-center text-xs"><caption className="mb-2 text-left text-xs text-slate-400">{t('Effectifs réels par groupe et par classe.','Actual counts by split and class.')}</caption><thead><tr><th className="w-28 text-left">{t('Groupe','Split')}</th><th>{t('Total','Total')}</th>{Array.from({length:studyClassCount},(_,label)=><th key={label} title={classLabel(label,project.task.dataset)}>{label}</th>)}</tr></thead><tbody>{['train','validation','test'].map(split=><tr key={split} className="border-t border-slate-800"><th className="py-2 text-left font-normal text-slate-300">{split==='train'?t('Entraînement','Training'):split==='test'?'Test':'Validation'}</th><td>{countFor(split)}</td>{Array.from({length:studyClassCount},(_,label)=><td key={label}>{prepared?.class_counts?.[split]?.[label]??'—'}</td>)}</tr>)}</tbody></table>
    </div>
    <ObservationGuide chapterId="03" place="data" locale={locale}/>
  </section>
  const selectedStudyCase=studyCases.find(item=>item.configuration&&generalizationConfiguration(item.configuration)===generalizationConfiguration(project))
  const variantView=<section className={panel}>
    <p className="text-sm text-slate-300">{t('Entraîner les trois versions, une par une. Chaque choix repart de la même référence : réseau, données, graine et réglages d’entraînement.','Train the three versions one at a time. Each choice starts from the same baseline: network, data, seed and training settings.')}</p>
    <div className="mt-3 grid grid-cols-3 gap-2" role="group" aria-label={t('Version à entraîner','Version to train')}>
      {studyCases.map(item=><button key={item.kind} className={`${button} text-left ${selectedStudyCase?.kind===item.kind?'border-cyan-400 bg-cyan-950':''}`} aria-pressed={selectedStudyCase?.kind===item.kind} disabled={busy||running||!project.graph.nodes.length||!persistence.ready||!baselineMemory.ready} onClick={()=>applyStudyChange(item.kind)}>
        <span className="block font-medium">{item.label}</span>
        <span className="mt-1 block text-xs text-slate-400">{item.kind==='none'?t('Sans dropout ni variations','No dropout or image variations'):item.kind==='dropout'?t('Dropout 0,2 · sans variations','Dropout 0.2 · no image variations'):t('Variations · sans dropout','Image variations · no dropout')}</span>
      </button>)}
    </div>
    <TechniqueOptions chapterId="04" optionKeys={['dropout','augmentation']} locale={locale}/>
    {studyProblem&&<p role="alert" className="mt-2 text-xs text-rose-200">{studyProblem}</p>}
    <details className="mt-4 border-t border-slate-800 pt-3">
      <summary className="cursor-pointer text-xs text-cyan-200">{t('Autres expériences (facultatif) : capacité et pénalité des poids','Other experiments (optional): capacity and weight penalty')}</summary>
      <TechniqueOptions chapterId="04" optionKeys={['capacity','weight_decay']} locale={locale}/>
      <label className="mt-3 block text-xs text-slate-400">{t('Facteur étudié','Factor to study')}<select aria-label={t('Facteur étudié','Factor to study')} value={studyChange==='capacity'||studyChange==='weight_decay'?studyChange:''} disabled={busy||running} onChange={event=>{setStudyChange(event.target.value as typeof studyChange);setStudyProblem('')}} className={`${field} mt-1`}><option value="">{t('Choisir…','Choose…')}</option><option value="capacity">{t('Capacité du réseau','Network capacity')}</option><option value="weight_decay">{t('Pénalité des poids','Weight penalty')}</option></select></label>
      {studyChange==='capacity'&&<div className="mt-3 grid grid-cols-2 gap-3"><label className="text-xs text-slate-400">{t('Neurones de la première couche cachée','First hidden layer neurons')}<input aria-label={t('Neurones de la première couche cachée','First hidden layer neurons')} type="number" min="1" value={studyWidth} onChange={event=>setStudyWidth(event.target.value)} className={`${field} mt-1`}/></label><label className="text-xs text-slate-400">{t('Entrées de la couche linéaire suivante','Inputs of the next linear layer')}<input aria-label={t('Entrées de la couche linéaire suivante','Inputs of the next linear layer')} type="number" min="1" value={studyNextWidth} onChange={event=>setStudyNextWidth(event.target.value)} className={`${field} mt-1`}/></label><p className="col-span-2 text-xs text-slate-500">{t('Les deux dimensions doivent être compatibles.','The two dimensions must match.')}</p></div>}
      {studyChange==='weight_decay'&&<label className="mt-3 block text-xs text-slate-400">{t('Pénalité des poids','Weight penalty')}<input aria-label={t('Pénalité des poids','Weight penalty')} type="number" min="0" step="any" value={studyDecay} onChange={event=>setStudyDecay(event.target.value)} className={`${field} mt-1`}/></label>}
      {(studyChange==='capacity'||studyChange==='weight_decay')&&<button className={`${button} mt-3`} disabled={busy||running||!project.graph.nodes.length} onClick={()=>applyStudyChange()}>{t('Appliquer la modification','Apply the change')}</button>}
    </details>
  </section>
  const studyControls=isDataStudy?<div><section className={panel}>
    {chapter?.id==='04'&&<p className="mb-3 text-sm text-cyan-100">{t('Version à entraîner','Version to train')} : {selectedStudyCase?.label||t('Expérience facultative','Optional experiment')}</p>}
    {chapter?.id==='04'&&<p className="mb-3 text-xs text-slate-400">{t('Ces réglages sont communs aux trois versions. Les changer démarre une nouvelle comparaison.','These settings are shared by all three versions. Changing them starts a new comparison.')}</p>}
    <p className="mb-3 text-xs text-slate-400">{t('Optimiseur conservé','Retained optimizer')} : {String(project.training.optimizer||'adam').toUpperCase()} · {t('Graine','Seed')} {String(project.training.seed??42)}</p>
    <div className="grid grid-cols-2 gap-3">{([['epochs',t('Époques','Epochs')],['batch_size',t('Taille de batch','Batch size')],['learning_rate',t('Taux d’apprentissage','Learning rate')]] as const).map(([key,label])=><label key={key} className="text-xs text-slate-400">{label}<input id={`education-setting-${key}`} aria-label={label} type="number" step={key==='learning_rate'?'any':'1'} disabled={running||busy} value={String(project.training[key]??'')} onChange={event=>updateStudyTraining(key,event.target.value===''?'':Number(event.target.value))} className={`${field} mt-1`}/></label>)}<label className="text-xs text-slate-400">{t('Périphérique','Device')}<select id="education-setting-device" aria-label={t('Périphérique','Device')} value={String(project.training.device||'')} disabled={running||busy} onChange={event=>updateStudyTraining('device',event.target.value)} className={`${field} mt-1`}><option value="">{t('Choisir…','Choose…')}</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option></select></label></div>
    <button className={`${button} mt-3 ${running?'border-rose-700':'border-cyan-700 bg-cyan-950'}`} disabled={busy||startingTraining||!persistence.ready} onClick={running?()=>void act(async()=>{if(run){const stopped=await api.stopEducationRun(run.id);setRun(previous=>previous?{...previous,...stopped}:previous)}}):startLearning}>{startingTraining?t('Démarrage…','Starting…'):running?t('Arrêter','Stop'):t('Entraîner','Train')}</button>
  </section>{learningError}</div>:null
  const guidedCurves=studyCases.flatMap(item=>item.record?[{record:item.record,label:item.label}]:[])
  const optionalCurve=chapter?.id==='04'&&(studyChange==='capacity'||studyChange==='weight_decay')&&run&&run.request&&generalizationConfiguration(run.request)===generalizationConfiguration(project)&&!studyCases.some(item=>item.configuration&&generalizationConfiguration(item.configuration)===generalizationConfiguration(run.request!))?run:undefined
  const comparedCurves=optionalCurve?[...guidedCurves,{record:optionalCurve,label:t('Expérience facultative','Optional experiment')}]:guidedCurves
  const studyCurves=<section className={panel}>
    {(runs.length>1||runs.length===1&&run?.id!==runs[0].id)&&<label className="mb-3 block text-xs text-slate-400">{t('Expérience enregistrée','Saved experiment')}<select aria-label={t('Entraînement enregistré','Saved training run')} disabled={running||startingTraining||busy||!persistence.ready} value={run?.id||''} onChange={event=>selectRun(event.target.value)} className={`${field} mt-1`}><option value="">{t('Choisir un entraînement','Choose training')}</option>{runs.map((item,index)=><option key={item.id} value={item.id}>{learningRunLabel(item,index)}</option>)}</select></label>}
    {chapter?.id==='04'?<>
      <h3 className="text-sm font-semibold">{t('Résultats des trois versions','Results of the three versions')}</h3>
      {comparedCurves.length?<div className="mx-auto mt-3 max-w-3xl [&_svg]:max-h-52"><Curves runs={comparedCurves.map(item=>item.record)} labels={comparedCurves.map(item=>item.label)} t={t} learning/></div>:<p className="mt-2 text-xs text-slate-400">{t('Les courbes apparaîtront pendant l’entraînement.','Curves will appear during training.')}</p>}
      <table className="mt-3 w-full text-left text-xs" aria-label={t('Résultats MNIST des trois versions','MNIST results of the three versions')}><thead><tr><th className="py-2">{t('Version','Version')}</th><th>{t('État','Status')}</th><th>Validation MNIST</th><th>Test MNIST</th></tr></thead><tbody>{studyCases.map(item=>{
        const accuracy=(split:string)=>{const value=item.record?.result?.evaluation?.[split]?.accuracy;return typeof value==='number'&&Number.isFinite(value)?new Intl.NumberFormat(locale,{style:'percent',maximumFractionDigits:1}).format(value):'—'}
        return <tr key={item.kind} className="border-t border-slate-800"><th className="py-2 font-normal text-slate-300">{item.label}</th><td className={item.active?'text-amber-200':item.completed?'text-cyan-200':'text-slate-500'}>{item.active?t('En cours','Training'):item.completed?t('Terminé','Completed'):t('À entraîner','Not trained')}</td><td>{accuracy('validation')}</td><td>{accuracy('test')}</td></tr>
      })}</tbody></table>
      <p className="mt-2 text-xs text-slate-400">{t('Les pourcentages comptent les bonnes réponses sur de nouvelles images MNIST. Les dessins personnels seront comparés à l’étape 4.','Percentages count correct answers on new MNIST images. Personal drawings are compared in step 4.')}</p>
      {Object.values(studyChecks).some(report=>report.metrics_comparable===false)&&<p role="alert" className="mt-2 text-xs text-amber-200">{t('Les images ou les conditions d’évaluation ne sont pas confirmées identiques. Réentraîner les trois versions avec les mêmes réglages avant d’attribuer un écart à la méthode.','Identical images or evaluation conditions could not be confirmed. Train all three versions with the same settings before attributing a difference to the method.')}</p>}
      {studyLoadError&&<div role="alert" className="mt-2 text-xs text-rose-200">{studyLoadError}<button className={`${button} ml-2`} onClick={()=>setStudyReload(value=>value+1)}>{t('Recharger les résultats','Reload results')}</button></div>}
    </>:run?<><div className="mx-auto max-w-3xl [&_svg]:max-h-52"><Curves runs={[run]} t={t} learning/></div>{metric&&<p className="mt-2 text-xs text-slate-400">{t('Époque','Epoch')} {metric.epoch??'—'} · {t('Perte entraînement','Training loss')} {typeof metric.train_loss==='number'?metric.train_loss.toFixed(4):'—'} · {t('Perte validation','Validation loss')} {typeof metric.validation_loss==='number'?metric.validation_loss.toFixed(4):'—'}</p>}</>:<p className="text-sm text-slate-400">{t('Les courbes d’entraînement et de validation apparaîtront ici.','Training and validation curves will appear here.')}</p>}
    <ObservationGuide chapterId={chapter?.id||'03'} place={chapter?.id==='04'?'comparison':'training'} locale={locale}/>
  </section>
  const classResults=<section className={panel}><h3 className="text-sm font-semibold">{t('Chiffres confondus par le modèle','Digits confused by the model')}</h3><p className="mt-1 text-xs text-slate-400">{t('Une ligne correspond au chiffre attendu, une colonne à la réponse du modèle. La diagonale regroupe les bonnes réponses.','Rows are expected digits and columns are model answers. The diagonal contains correct answers.')}</p>{run?.result?<div className="mt-3 grid grid-cols-2 gap-4">{['validation','test'].map(split=>{const evaluation=run.result?.evaluation?.[split]||run.result?.[split];const confusion=evaluation?.confusion_matrix||evaluation?.confusion;return <div key={split}><h4 className="mb-2 text-xs text-cyan-100">{split==='test'?'Test':'Validation'} · {typeof evaluation?.accuracy==='number'?new Intl.NumberFormat(locale,{style:'percent',maximumFractionDigits:1}).format(evaluation.accuracy):'—'}</h4>{Array.isArray(confusion)?<table aria-label={`${t('Confusions','Confusions')} · ${split}`} className="w-full table-fixed text-center text-[10px]"><thead><tr><th>↓ / →</th>{confusion.map((_:unknown,label:number)=><th key={label}>{label}</th>)}</tr></thead><tbody>{confusion.map((row:number[],label:number)=><tr key={label}><th>{label}</th>{row.map((count,index)=><td key={index} className={`border border-slate-800 py-1 ${label===index?'bg-cyan-950 text-cyan-100':'text-slate-300'}`}>{count}</td>)}</tr>)}</tbody></table>:<p className="text-xs text-slate-500">{t('Aucune mesure disponible.','No measurement available.')}</p>}</div>})}</div>:<p className="mt-3 text-sm text-slate-500">{t('Les confusions apparaîtront après l’entraînement.','Confusions will appear after training.')}</p>}<ObservationGuide chapterId="03" place="mechanism" locale={locale}/></section>
  return <main className="min-h-screen bg-slate-950 px-4 py-4 text-slate-100 sm:px-6"><div className="mx-auto max-w-[1500px]">
    <header className="mb-4 flex flex-wrap items-start justify-between gap-4"><div><p className="text-xs font-semibold uppercase tracking-[.22em] text-cyan-300">LLM-Lab · {t('Construire pour comprendre', 'Build to understand')}</p><h1 className="mt-1 text-2xl font-semibold">{chapter ? `${chapter.number}. ${chapter.title[locale]}` : t('Du premier réseau aux LLM', 'From the first network to LLMs')}</h1></div><LanguageSelect standaloneOnly/></header>
    {activeId&&Number(activeId)<5&&!persistence.ready&&!persistence.error&&<p role="status" className="mb-3 text-xs text-slate-400">{t('Chargement de l’expérience sauvegardée…','Loading the saved experiment…')}</p>}
    {activeId&&Number(activeId)<5&&persistence.saving&&<p role="status" className="mb-3 text-xs text-slate-400">{t('Enregistrement automatique…','Saving automatically…')}</p>}
    {(progressError||baselineMemory.error||activeId&&Number(activeId)<5&&persistence.error)&&<div role="alert" className="mb-3 rounded-lg border border-amber-700 p-3 text-xs text-amber-200"><p>{activeId&&Number(activeId)<5&&persistence.error||baselineMemory.error||t('La progression n’a pas pu être enregistrée. Les changements restent en attente.','Progress could not be saved. Changes remain pending.')}</p><button className={`${button} mt-2`} onClick={()=>{void persistence.retry().catch(()=>{});void baselineMemory.retry();void retryCurriculumState().then(()=>setProgressError(false)).catch(()=>setProgressError(true))}}>{t('Réessayer la sauvegarde','Retry saving')}</button></div>}
    {error && !isFoundation && !isDataStudy && <div role="alert" className="mb-4 whitespace-pre-wrap rounded-xl border border-rose-500/50 bg-rose-950/40 p-4 text-sm text-rose-200">{error}{conflict && <button className={`${button} ml-3`} onClick={() => { setProject(conflict); setConflict(undefined); setError('') }}>{t('Recharger la version enregistrée', 'Reload saved version')}</button>}</div>}
    {!chapter ? <><CurriculumIndex locale={locale} progress={progress} resumeChapterId={resumeChapter} onOpen={openChapter}/><CurriculumContinuation/></> : <>
      <div className="mb-4 flex flex-wrap items-center gap-2"><button className={button} onClick={() => { setActiveId(undefined); onChapter?.('') }}>{t('← Tous les chapitres', '← All chapters')}</button><label className="text-sm text-slate-400">{t('Chapitre', 'Chapter')} <select aria-label={t('Choisir un chapitre', 'Choose a chapter')} value={activeId} onChange={event => openChapter(event.target.value)} className={`${field} ml-2 inline w-auto`}>{CURRICULUM_THEMES.map(theme=><optgroup key={theme.id} label={theme.title[locale]}>{theme.chapterIds.map(id=>CHAPTERS.find(item=>item.id===id)!).map(item=><option key={item.id} value={item.id}>{item.number}. {item.title[locale]}</option>)}</optgroup>)}</select></label></div>
      {chapter.availability === 'planned' ? <section className={panel}><h2 className="text-xl">{t('Chapitre à venir', 'Chapter coming later')}</h2><p className="mt-3 text-slate-300">{chapter.objective[locale]}</p></section> : <>
      <div id="chapter-introduction" className="scroll-mt-4"><h2 className="mb-3 text-lg font-semibold">Introduction</h2><ChapterIntroduction key={chapter.id} chapter={chapter} locale={locale} section="all"/></div>
      <ChapterJourneyNav locale={locale} steps={journeySteps}/>
      <GuidedExperiment chapterId={chapter.id} locale={locale}/>
      {!tutorial&&chapter.number<5&&<section className="mb-5 grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]"><div className={panel}><h2 className="text-lg font-semibold">{chapter.learning?t('Construire pas à pas','Build step by step'):t('À construire', 'What to build')}</h2>{!chapter.learning&&<p className="mt-2 text-sm text-slate-300">{chapter.objective[locale]}</p>}<p className="mt-2 text-xs text-slate-400">{t('Prérequis conseillés', 'Suggested prerequisites')}: {chapter.prerequisites.length ? chapter.prerequisites.map(id => CHAPTERS.find(item => item.id === id)?.title[locale]).join(' · ') : t('aucun', 'none')}</p><ol className="mt-3 list-decimal space-y-2 pl-5 text-sm text-slate-300">{chapter.instructions[locale].map((instruction, i) => <li key={i}>{instruction}</li>)}</ol></div><div className={panel}>{(['data','observations','experiments','usage'] as const).map((key, i) => <details key={key} className="border-b border-slate-800 py-2 last:border-0"><summary className="cursor-pointer text-sm text-cyan-200">{[t('Choisir et préparer les données', 'Choose and prepare data'),t('Ce que les observations montrent', 'What observations show'),t('Pistes à essayer', 'Things to try'),t('Utiliser le modèle', 'Use the model')][i]}</summary><ul className="mt-2 list-disc space-y-2 pl-5 text-sm text-slate-400">{chapter[key][locale].map((line, j) => <li key={j}>{line}</li>)}</ul></details>)}</div></section>}
      {chapter.number >= 5 ? <LanguageWorkshop key={chapter.id} chapterId={chapter.id} locale={locale} conclusion={<ChapterConclusion chapter={chapter} locale={locale} onNext={openChapter}/>}/> : <>
      {needsMnist?<section className={panel}>
        <p className="text-sm text-slate-300">{t('Ce chapitre utilise les chiffres de MNIST. Le réseau enregistré peut servir de construction pour un nouvel entraînement.','This chapter uses MNIST digits. The saved network can provide the construction for a new training run.')}</p>
        <button className={`${button} mt-3 border-cyan-700`} disabled={busy||running} onClick={()=>{
          localStorage.setItem(`llmlab-education-previous-draft:${chapter.id}`,JSON.stringify(project))
          const source={...project,task:learningTask({dataset:'mnist'})}
          if(chapter.id==='02')reuseChapterOne(source);else reuseStudy(source)
        }}>{t('Reprendre ce réseau avec MNIST','Reuse this network with MNIST')}</button>
        {running&&run&&<button className={`${button} ml-3`} disabled={busy} onClick={()=>void act(async()=>{const stopped=await api.stopEducationRun(run.id);setRun(previous=>previous?{...previous,...stopped}:previous)})}>{t('Arrêter l’entraînement','Stop training')}</button>}
      </section>:<>
      {(run||startingTraining)&&<div className="sticky top-0 z-20 mb-3 bg-slate-950/95 py-1 backdrop-blur"><TrainingStatus run={startError?{...(run||{id:'',events:[]}),status:'failed'}:(isFoundation||isDataStudy)&&canUseCheckpoint&&!foundationReady&&run?.status==='completed'?undefined:run} pending={startingTraining} locale={locale}/></div>}
      {isFoundation?<>
        {chapter.id==='01'?<>
          <ChapterStep number={1} title={journeySteps[0].title}>{chapterOneModelPreparation}</ChapterStep>
          <ChapterStep number={2} title={journeySteps[1].title}><LearningData dataset={project.task.dataset} locale={locale} onSelect={chooseLearningData} disabled={running||startingTraining||busy}/></ChapterStep>
          <ChapterStep number={3} title={journeySteps[2].title}><div className="grid grid-cols-[minmax(330px,.9fr)_minmax(0,1.3fr)] items-start gap-3">{learningControls}{learningCurves}</div></ChapterStep>
          <ChapterStep number={4} title={journeySteps[3].title}><ExperimentReadout chapterId={chapter.id} locale={locale}/>{learningTest}</ChapterStep>
        </>:<>
          <ChapterStep number={1} title={journeySteps[0].title}>{learningNetwork}</ChapterStep>
          <div className="grid grid-cols-[minmax(330px,.9fr)_minmax(0,1.3fr)] items-start gap-3">
            <ChapterStep number={2} title={journeySteps[1].title}>{learningControls}</ChapterStep>
            <ChapterStep number={3} title={journeySteps[2].title}>{learningCurves}</ChapterStep>
          </div>
          <ChapterStep number={4} title={journeySteps[3].title}><ExperimentReadout chapterId={chapter.id} locale={locale}/>{learningReplay}</ChapterStep>
        </>}
      </>:chapter.id==='03'?<>
        <ChapterStep number={1} title={journeySteps[0].title}>{studyReuse}</ChapterStep>
        <ChapterStep number={2} title={journeySteps[1].title}>{collectionView}</ChapterStep>
        <ChapterStep number={3} title={journeySteps[2].title}><div className="grid grid-cols-[minmax(330px,.9fr)_minmax(0,1.3fr)] items-start gap-3">{studyControls}{studyCurves}</div></ChapterStep>
        <ChapterStep number={4} title={journeySteps[3].title}><ExperimentReadout chapterId={chapter.id} locale={locale}/><div className="space-y-3">{classResults}{learningTest}</div></ChapterStep>
      </>:<>
        <ChapterStep number={1} title={journeySteps[0].title}>{studyReuse}</ChapterStep>
        <ChapterStep number={2} title={journeySteps[1].title}>{variantView}</ChapterStep>
        <ChapterStep number={3} title={journeySteps[2].title}><ExperimentReadout chapterId={chapter.id} locale={locale}/><div className="grid grid-cols-[minmax(330px,.9fr)_minmax(0,1.3fr)] items-start gap-3">{studyControls}{studyCurves}</div></ChapterStep>
        <ChapterStep number={4} title={journeySteps[3].title}><ChapterFourDrawings locale={locale} storageKey="llmlab-education-generalization-drawings:04" runs={studyCases.map(item=>({label:item.label,id:!item.active&&persistence.ready&&baselineMemory.ready?item.completed?.id:undefined}))}/><ObservationGuide chapterId="04" place="generation" locale={locale}/></ChapterStep>
      </>}
      <ChapterConclusion chapter={chapter} locale={locale} onNext={openChapter}/>
      </>}
      
      </>}
      </>}
    </>}
  </div></main>
}
