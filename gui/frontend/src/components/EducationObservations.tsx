import { useEffect, useRef, useState } from 'react'
import { educationError } from '../services/education'
import { imageMetadata, imageClassLabel, isMnistDataset, type ImageMetadata } from '../utils/image-datasets'
import GrayscaleImage from './GrayscaleImage'

type Translate = (fr: string, en: string) => string
export interface ExamplePage { examples: Record<string,any>[]; offset: number; limit: number; total: number; next_offset?: number|null; fingerprint?: string; image?: ImageMetadata; class_labels?: string[] }
export interface ExamplePageQuery { offset: number; limit: number; split?: string; label?: number }
export function DatasetInspector({ data, t, onSelectExample, loadExamples, locale='fr', defaultSplit='', fixedSplit }: {
  data: Record<string, any>; t: Translate; onSelectExample?: (sample: Record<string, any>) => void;
  loadExamples?: (query:ExamplePageQuery)=>Promise<ExamplePage>; locale?:'fr'|'en'; defaultSplit?:string; fixedSplit?:string
}) {
  const [index,setIndex]=useState(0),[page,setPage]=useState<ExamplePage>(),[split,setSplit]=useState(defaultSplit),[label,setLabel]=useState('')
  const [loading,setLoading]=useState(false),[error,setError]=useState('')
  const request=useRef(0)
  const effectiveSplit=fixedSplit??split
  const key=JSON.stringify([data.fingerprint,data.dataset,defaultSplit,fixedSplit])
  useEffect(()=>{request.current++;setPage(undefined);setIndex(0);setSplit(fixedSplit??defaultSplit);setLabel('');setError('');setLoading(false);return()=>{request.current++}},[key])
  const examples=(page?.examples||data.examples||data.samples||[]).filter((example:Record<string,any>)=>(!effectiveSplit||example.split===effectiveSplit)&&(label===''||Number(example.label)===Number(label)))
  const selectedIndex=Math.max(0,Math.min(index,examples.length-1)),sample=examples[selectedIndex]
  useEffect(()=>setIndex(current=>Math.max(0,Math.min(current,examples.length-1))),[examples.length])
  const inputs=sample?.inputs||sample?.raw_inputs||sample?.raw||[]
  const image=imageMetadata(data.dataset,page?.image||data.image,inputs.length)
  const dataset=data.dataset||(inputs.length===64?'digits':inputs.length===784?'mnist':'')
  const className=(value:number)=>imageClassLabel(dataset,value,locale,page?.class_labels||data.class_labels)
  const splits=data.splits||data.split_counts||{},counts=data.class_counts||{}
  const total=page?.total??examples.length,offset=page?.offset??0
  const officialCount=Number(data.official_splits?.train||0)+Number(data.official_splits?.test||0)
  const hasAddedExamples=isMnistDataset(data.dataset)&&Number.isSafeInteger(officialCount)&&officialCount>0&&Number(data.total_examples)>officialCount
  async function load(nextOffset=0,nextIndex=0,filters={split:effectiveSplit,label}) {
    if(!loadExamples)return
    const version=++request.current;setLoading(true);setError('')
    try{const value=await loadExamples({offset:nextOffset,limit:12,...(filters.split?{split:filters.split}:{}),...(filters.label!==''?{label:Number(filters.label)}:{})});if(request.current===version){setPage(value);setIndex(nextIndex)}}
    catch(problem){if(request.current===version)setError(educationError(problem))}
    finally{if(request.current===version)setLoading(false)}
  }
  function filter(nextSplit:string,nextLabel:string){request.current++;setSplit(fixedSplit??nextSplit);setLabel(nextLabel);setPage(undefined);setIndex(0);setLoading(false);setError('')}
  return <div className="mt-3 rounded-xl border border-slate-800 bg-slate-950 p-3">
    <h3 className="text-sm font-semibold text-cyan-200">{t('Inspecter les données','Inspect the data')}</h3>
    <div className="mt-2 flex flex-wrap gap-3 text-xs text-slate-300">{Object.entries(splits).map(([name,value])=><span key={name}>{name==='train'?t('Entraînement','Training'):name==='test'?'Test':name==='validation'?'Validation':name}: {typeof value==='number'?value:String((value as any)?.count??(value as any)?.size??'')}</span>)}</div>
    {loadExamples&&<div className="mt-3 space-y-3"><p className="text-xs text-slate-400">{t('Les images sont chargées par groupes de 12 lors de leur consultation.','Images load in groups of 12 when requested.')}</p><div className="flex flex-wrap items-end gap-3"><label className="text-xs">{t('Groupe à examiner','Split to inspect')}<select aria-label={t('Groupe à examiner','Split to inspect')} className="ml-2 rounded border border-slate-700 bg-slate-900 p-1" value={effectiveSplit} disabled={fixedSplit!==undefined} onChange={event=>filter(event.target.value,label)}>{fixedSplit===undefined&&<option value="">{t('Tous','All')}</option>}{(fixedSplit===undefined?['train','validation','test']:[fixedSplit]).map(value=><option key={value} value={value}>{value==='train'?t('Entraînement','Training'):value==='validation'?'Validation':value==='test'?'Test':t('Tous','All')}</option>)}</select></label><label className="text-xs">{t('Classe à examiner','Class to inspect')}<select aria-label={t('Classe à examiner','Class to inspect')} className="ml-2 rounded border border-slate-700 bg-slate-900 p-1" value={label} onChange={event=>filter(effectiveSplit,event.target.value)}><option value="">{t('Toutes','All')}</option>{Array.from({length:Number(data.classes)||2},(_,i)=><option key={i} value={i}>{i} · {className(i)}</option>)}</select></label><button type="button" disabled={loading} className="rounded border border-cyan-800 px-3 py-2 text-xs text-cyan-200 disabled:opacity-40" onClick={()=>void load()}>{loading?t('Chargement des images…','Loading images…'):t('Charger des exemples','Load examples')}</button>{hasAddedExamples&&fixedSplit===undefined&&<button type="button" disabled={loading} className="rounded border border-cyan-800 px-3 py-2 text-xs text-cyan-200 disabled:opacity-40" onClick={()=>{filter('','');void load(officialCount,0,{split:'',label:''})}}>{t('Voir les exemples ajoutés','View added examples')}</button>}</div>{error&&<p role="alert" className="text-xs text-rose-300">{error}</p>}</div>}
    {examples.length>0&&<div className="mt-3 flex flex-wrap gap-4"><div>
      <label className="text-xs text-slate-400">{t('Exemple à examiner','Example to inspect')}<select aria-label={t('Exemple à examiner','Example to inspect')} value={selectedIndex} onChange={event=>setIndex(Number(event.target.value))} className="ml-2 rounded border border-slate-700 bg-slate-900 p-1">{examples.map((item:any,i:number)=><option key={i} value={i}>{offset+i+1} · {t('classe','class')} {item.label}{className(item.label)!==String(item.label)&&<> · {className(item.label)}</>} · {item.split||''}</option>)}</select></label>
      <div className="mt-2 flex flex-wrap items-center gap-2 text-xs"><button type="button" className="rounded border border-slate-700 px-2 py-1 text-cyan-200 disabled:opacity-40" disabled={loading||offset===0&&selectedIndex===0} onClick={()=>selectedIndex>0?setIndex(selectedIndex-1):void load(Math.max(0,offset-12),11)}>{t('Exemple précédent','Previous example')}</button><span className="text-slate-400" aria-live="polite">{t('Exemple','Example')} {offset+selectedIndex+1} {t('sur','of')} {total}</span><button type="button" className="rounded border border-slate-700 px-2 py-1 text-cyan-200 disabled:opacity-40" disabled={loading||offset+selectedIndex+1>=total} onClick={()=>selectedIndex<examples.length-1?setIndex(selectedIndex+1):void load(offset+examples.length)}>{t('Exemple suivant','Next example')}</button></div>
      {inputs.length===64||inputs.length===784?<div className="mt-3"><GrayscaleImage values={inputs} image={image} label={`${dataset==='fashion_mnist'?t('Vêtement réel','Real garment'):t('Chiffre réel','Real digit')} ${className(sample.label)}`}/></div>:<p className="mt-2 font-mono text-xs">x = [{inputs.map((value:number)=>value.toPrecision(4)).join(', ')}]</p>}
      <p className="mt-2 text-xs text-slate-400">{t('Étiquette (réponse attendue)','Label (expected answer)')}: {sample?.label}{className(sample?.label)!==String(sample?.label)&&<> · {className(sample?.label)}</>} · {sample?.split==='train'?t('entraînement','training'):sample?.split}</p>
      {onSelectExample&&<button type="button" className="mt-2 rounded border border-slate-700 px-2 py-1 text-xs text-cyan-200" onClick={()=>onSelectExample(sample)}>{t('Charger cet exemple à prédire','Load this example for prediction')}</button>}
    </div>{loadExamples&&examples.length>1&&<div className="grid max-w-md grid-cols-4 gap-2 self-start sm:grid-cols-6" aria-label={t('Images de cette page','Images on this page')}>{examples.map((item:any,i:number)=><button type="button" key={item.index??i} onClick={()=>setIndex(i)} aria-pressed={i===selectedIndex} aria-label={`${t('Examiner','Inspect')} ${offset+i+1} · ${className(item.label)}`} className={`rounded border p-1 ${i===selectedIndex?'border-cyan-400':'border-slate-700'}`}><GrayscaleImage values={item.inputs||[]} image={image} label={className(item.label)} className="w-12"/><span className="mt-1 block max-w-16 truncate text-[10px]">{className(item.label)}</span></button>)}</div>}</div>}
    {page&&page.examples.length===0&&<p className="mt-3 text-xs text-slate-400">{t('Aucun exemple ne correspond à ces filtres.','No examples match these filters.')}</p>}
    {Object.keys(counts).length>0&&<details className="mt-3"><summary className="cursor-pointer text-xs text-cyan-200">{t('Nombre d’exemples par classe','Examples per class')}</summary>{Object.entries(counts).map(([part,values])=><div key={part} className="mb-2 mt-2"><p className="text-xs text-cyan-200">{part==='train'?t('Entraînement','Training'):part}</p><div className="flex flex-wrap gap-1">{Object.entries(values as Record<string,number>).map(([value,count])=><span key={value} className="rounded bg-slate-800 px-2 py-1 text-xs">{className(Number(value))}: {count}</span>)}</div></div>)}</details>}
    <details className="mt-3"><summary className="cursor-pointer text-xs text-slate-400">{t('Valeurs et provenance','Values and provenance')}</summary><pre className="mt-2 max-h-52 overflow-auto whitespace-pre-wrap text-xs text-slate-400">{JSON.stringify({...data,examples:undefined},null,2)}</pre></details>
  </div>
}

export function DecisionMap({ data, t, samples = [] }: { data: Record<string, any> | undefined; t: Translate; samples?: Record<string,any>[] }) {
  if (!data) return null
  const points = data.points || data.inputs || data.grid || []
  const predictions = data.predictions || data.classes || []
  const xs = data.x || data.xs
  const ys = data.y || data.ys
  const size = data.resolution || data.size || Math.sqrt(points.length)
  const cells: {x:number;y:number;label:number}[] = points.map((point:any,i:number) => ({x:point[0] ?? point.x,y:point[1] ?? point.y,label:predictions[i] ?? point.label ?? 0}))
  if (!cells.length && xs && ys) ys.forEach((y:number,yi:number) => xs.forEach((x:number,xi:number) => cells.push({x,y,label:Array.isArray(predictions[yi]) ? predictions[yi][xi] : predictions[yi*xs.length+xi]})))
  if (!cells.length) return null
  const minX = Math.min(...cells.map(point => point.x)), maxX = Math.max(...cells.map(point => point.x))
  const minY = Math.min(...cells.map(point => point.y)), maxY = Math.max(...cells.map(point => point.y))
  return <div className="mt-4"><h3 className="mb-2 text-sm font-semibold">{t('Frontière de décision calculée', 'Computed decision boundary')}</h3><svg role="img" aria-label={t('Frontière de décision 2D', '2D decision boundary')} viewBox="0 0 320 320" className="max-h-80 w-full rounded-lg bg-slate-950">{cells.map((point,i) => <rect key={i} x={(point.x-minX)/(maxX-minX||1)*304} y={304-(point.y-minY)/(maxY-minY||1)*304} width={320/(size||32)+1} height={320/(size||32)+1} fill={point.label ? '#fbbf24' : '#22d3ee'} opacity=".55"/>)}{samples.filter(sample => sample.inputs?.length === 2).map((sample,index) => <circle key={index} cx={(sample.inputs[0]-minX)/(maxX-minX||1)*304} cy={304-(sample.inputs[1]-minY)/(maxY-minY||1)*304} r="2.5" fill={sample.label ? '#fde68a' : '#67e8f9'} stroke="#020617" strokeWidth="1"><title>{`x=${sample.inputs[0]}, y=${sample.inputs[1]} · ${sample.label} · ${sample.split}`}</title></circle>)}</svg><p className="mt-1 font-mono text-xs text-slate-500">x ∈ [{minX.toFixed(2)}, {maxX.toFixed(2)}] · y ∈ [{minY.toFixed(2)}, {maxY.toFixed(2)}]</p><p className="mt-1 text-xs text-slate-400">{t('Chaque cellule montre la classe prédite pour ses coordonnées. Cyan : classe 0 ; jaune : classe 1. Les points portent les étiquettes réelles des données.', 'Each cell shows the predicted class at its coordinates. Cyan: class 0; yellow: class 1. Points carry the actual data labels.')}</p></div>
}

export function FailureHint({ code, t }: { code?: string; t: Translate }) {
  const message: Record<string,[string,string]> = {
    compile_error: ['Le réseau est incomplet ou incompatible. Relier les briques dans une seule chaîne et vérifier les dimensions.', 'The network is incomplete or incompatible. Connect the bricks in one chain and check their dimensions.'],
    dimension_error: ['Les dimensions de deux opérations ne correspondent pas. Comparer la sortie de la brique précédente avec l’entrée de la brique signalée.', 'Two operations have incompatible dimensions. Compare the preceding brick’s output with the indicated brick’s input.'],
    nonfinite: ['Une valeur est devenue infinie ou indéfinie. Examiner la perte, les gradients et le taux d’apprentissage de cette tentative.', 'A value became infinite or undefined. Inspect this attempt’s loss, gradients and learning rate.'],
    out_of_memory: ['L’exécution a rapporté un manque de mémoire. Comparer le nombre de paramètres, les activations et le batch avec les ressources de la machine.', 'Execution reported insufficient memory. Compare parameters, activations and batch size with the machine’s resources.'],
    worker_died: ['Le processus de calcul s’est arrêté sans résultat final. Le journal et les captures disponibles peuvent aider à comprendre cet arrêt ; la cause reste à établir.', 'The computation process exited without a final result. Available logs and captures may help explain the exit; its cause has not been established.'],
    interrupted: ['Cette tentative a été interrompue. Ses captures et son dernier checkpoint restent disponibles s’ils ont été écrits.', 'This attempt was interrupted. Its captures and latest checkpoint remain available if they were written.'],
  }
  message.configuration_error = ['Compléter les réglages nécessaires avec les valeurs à expérimenter.', 'Complete the required settings with the values to explore.']
  message.dataset_error = ['Vérifier le format des exemples, les étiquettes, la normalisation et les fractions des groupes de données.', 'Check sample format, labels, normalization and data split fractions.']
  message.resume_mismatch = ['Pour reprendre ce checkpoint, conserver le même graphe, les mêmes données et réglages. Le nombre total d’époques peut être augmenté. Une autre configuration peut être lancée comme une nouvelle expérience.', 'To resume this checkpoint, keep the same graph, data and settings. The total epoch count can be increased. A different configuration can be run as a new experiment.']
  message.device_error = ['Le périphérique demandé est indisponible. Examiner la configuration CUDA de cette machine ou choisir le CPU pour un autre essai.', 'The requested device is unavailable. Inspect this machine’s CUDA setup or choose CPU for another attempt.']
  const aliases: Record<string,string> = {worker_exit:'worker_died',api_restart:'interrupted',non_finite:'nonfinite',oom:'out_of_memory',graph_error:'compile_error',empty_graph:'compile_error',dimension_mismatch:'dimension_error'}
  const value = message[aliases[code || ''] || code || '']
  return value ? <p className="mt-2 text-xs">{t(value[0],value[1])}</p> : null
}
