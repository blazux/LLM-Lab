import { useEffect, useMemo, useRef, useState } from 'react'
import type { Locale } from '../content/curriculum'
import { educationError, predictEducationRun } from '../services/education'
import DigitDrawing from './DigitDrawing'
import GrayscaleImage from './GrayscaleImage'
import { useChapterState } from './useChapterState'

export interface ChapterFourDrawingRun { id?: string; label: string }
interface Drawing { id: string; inputs: number[]; label: number }
interface Answer { label: number; probability?: number }
interface ModelResult { answers?: Answer[]; error?: string }
interface SavedComparison { version:1; runs:(string|null)[]; drawings:string[]; results:ModelResult[] }
interface Props { locale: Locale; storageKey: string; runs: ChapterFourDrawingRun[] }

const MAX_DRAWINGS = 20
const image = { width: 28, height: 28, pixel_max: 255 }
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400 disabled:opacity-40'
const field = 'rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'
const emptyPixels = () => Array(784).fill(0) as number[]

function parseDrawings(saved:any):Drawing[] {
  if(saved?.version!==1||!Array.isArray(saved.drawings))return []
  return saved.drawings.filter((drawing:any)=>typeof drawing?.id==='string'
    &&Number.isInteger(drawing.label)&&drawing.label>=0&&drawing.label<=9
    &&Array.isArray(drawing.inputs)&&drawing.inputs.length===784
    &&drawing.inputs.every((value:unknown)=>typeof value==='number'&&Number.isFinite(value)&&value>=0&&value<=255)).slice(0,MAX_DRAWINGS)
}
function readDrawings(storageKey: string): Drawing[] {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) || 'null')
    return parseDrawings(saved)
  } catch { return [] }
}

/** A new project gets its own drawing collection and invalidates pending answers. */
export default function ChapterFourDrawings(props: Props) {
  return <DrawingComparison key={props.storageKey} {...props}/>
}

function DrawingComparison({ locale, storageKey, runs }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const drawingMemory=useChapterState('04','drawings',{version:1,drawings:readDrawings(storageKey)},{localStorageKey:storageKey})
  const resultMemory=useChapterState<SavedComparison|null>('04','drawing_comparison',null)
  const drawings=useMemo(()=>parseDrawings(drawingMemory.value),[drawingMemory.value])
  const [pixels, setPixels] = useState<number[]>(emptyPixels)
  const [label, setLabel] = useState('')
  const [problem, setProblem] = useState('')
  const [comparison, setComparison] = useState<{ context: string; results: ModelResult[] }>()
  const [evaluation, setEvaluation] = useState<{ context: string; index: number }>()
  const generation = useRef(0)
  const mounted = useRef(true)
  const runsKey = JSON.stringify(runs.map(run => run.id || null))
  const drawingsKey = useMemo(()=>JSON.stringify(drawings),[drawings])
  const context = `${runsKey}:${drawingsKey}`
  const currentContext = useRef(context)
  currentContext.current = context
  const restored=resultMemory.value
  const savedMatches=restored?.version===1&&JSON.stringify(restored.runs)===runsKey
    &&JSON.stringify(restored.drawings)===JSON.stringify(drawings.map(drawing=>drawing.id))&&Array.isArray(restored.results)
  const results = comparison?.context === context ? comparison.results : savedMatches?restored.results:undefined
  const evaluating = evaluation?.context === context ? evaluation.index : undefined
  const ready = runs.length === 3 && runs.every(run => !!run.id) && new Set(runs.map(run => run.id)).size === 3

  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false; generation.current++ }
  }, [])
  useEffect(() => {
    generation.current++
    setComparison(undefined)
    setEvaluation(undefined)
  }, [runsKey, drawingsKey])

  const updateDrawings = (next: Drawing[]) => {
    generation.current++
    setComparison(undefined)
    setEvaluation(undefined)
    drawingMemory.setValue({version:1,drawings:next})
    setProblem('')
  }
  const addDrawing = () => {
    if (drawings.length >= MAX_DRAWINGS) return
    if (label === '') { setProblem(t('Choisir le chiffre attendu.', 'Choose the expected digit.')); return }
    if (!pixels.some(value => value > 0)) { setProblem(t('Dessiner un chiffre avant de l’ajouter.', 'Draw a digit before adding it.')); return }
    const id = globalThis.crypto?.randomUUID?.() || `drawing-${Date.now()}-${Math.random().toString(16).slice(2)}`
    updateDrawings([...drawings, { id, inputs: [...pixels], label: Number(label) }])
    setPixels(emptyPixels())
    setLabel('')
  }
  const compare = async () => {
    if (!ready || !drawings.length || evaluating !== undefined) return
    const request = ++generation.current
    const capturedContext = currentContext.current
    const active = () => mounted.current && request === generation.current && capturedContext === currentContext.current
    const answers: ModelResult[] = []
    setComparison({context:capturedContext,results:[]})
    for (let index = 0; index < runs.length; index++) {
      if (!active()) return
      setEvaluation({ context: capturedContext, index })
      try {
        // The saved models apply their own normalization to these raw pixels.
        const result = await predictEducationRun(runs[index].id!, drawings.map(drawing => [...drawing.inputs]))
        if (!active()) return
        const predictions = result.predictions
        if (!Array.isArray(predictions) || predictions.length !== drawings.length
          || predictions.some(prediction => !Number.isInteger(prediction?.label) || prediction.label < 0 || prediction.label > 9)) {
          throw new Error(t('Les réponses reçues ne correspondent pas aux dessins envoyés.', 'The returned answers do not match the submitted drawings.'))
        }
        answers[index] = { answers: predictions.map(prediction => {
          const probability = prediction.probabilities?.[prediction.label]
          return { label: prediction.label, probability: typeof probability === 'number' && Number.isFinite(probability) && probability >= 0 && probability <= 1 ? probability : undefined }
        }) }
      } catch (error) {
        if (!active()) return
        answers[index] = { error: educationError(error) }
      }
      if (active()) {
        setComparison({ context: capturedContext, results: [...answers] })
        resultMemory.setValue({version:1,runs:runs.map(run=>run.id||null),drawings:drawings.map(drawing=>drawing.id),results:[...answers]})
      }
    }
    if (active()) setEvaluation(undefined)
  }
  const probabilityText = (value: number) => new Intl.NumberFormat(locale, { style: 'percent', maximumFractionDigits: 1 }).format(value)

  return <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-4" aria-label={t('Comparer les mêmes dessins', 'Compare the same drawings')}>
    <h3 className="text-sm font-semibold">{t('Dessins de comparaison', 'Comparison drawings')}</h3>
    <p className="mt-1 text-xs text-slate-400">{t('Enregistrer plusieurs chiffres, puis comparer les trois versions sur ces mêmes dessins. Ils ne servent pas à l’entraînement.', 'Save several digits, then compare the three versions on these same drawings. They are not used for training.')}</p>
    <div className="mt-4 grid grid-cols-[260px_minmax(0,1fr)] items-start gap-5">
      <div>
        <DigitDrawing pixels={pixels} onChange={value => { setPixels(value); setProblem('') }} label={t('Dessin à enregistrer', 'Drawing to save')} locale={locale} width={28} height={28} pixelMax={255}/>
        <div className="mt-3 flex items-end gap-2">
          <label className="min-w-0 flex-1 text-xs text-slate-400">{t('Chiffre attendu', 'Expected digit')}
            <select className={`${field} mt-1 w-full`} aria-label={t('Chiffre attendu du dessin', 'Expected digit for drawing')} value={label} onChange={event => { setLabel(event.target.value); setProblem('') }}>
              <option value="">{t('Choisir…', 'Choose…')}</option>
              {Array.from({ length: 10 }, (_, digit) => <option key={digit} value={digit}>{digit}</option>)}
            </select>
          </label>
          <button type="button" className={button} disabled={drawings.length >= MAX_DRAWINGS} onClick={addDrawing}>{t('Ajouter le dessin', 'Add drawing')}</button>
        </div>
        {problem && <p role="alert" className="mt-2 text-xs text-rose-200">{problem}</p>}
        {drawings.length >= MAX_DRAWINGS && <p className="mt-2 text-xs text-slate-400">{t('La collection contient 20 dessins. Retirer un dessin pour en ajouter un autre.', 'The collection contains 20 drawings. Remove a drawing to add another.')}</p>}
      </div>
      <div className="min-w-0">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-slate-300">{t('Dessins enregistrés', 'Saved drawings')} · {drawings.length}</p>
          <button type="button" className={`${button} border-cyan-700`} disabled={!ready || !drawings.length || evaluating !== undefined} onClick={() => void compare()}>{t('Comparer les trois modèles', 'Compare the three models')}</button>
        </div>
        {!ready && <p className="mb-3 text-xs text-slate-400">{t('Entraîner les trois versions pour les comparer sur les dessins.', 'Train all three versions to compare them on the drawings.')}</p>}
        {evaluating !== undefined && <p role="status" className="mb-3 text-xs text-cyan-200">{t('Évaluation', 'Evaluating')} · {runs[evaluating]?.label}…</p>}
        {drawings.length ? <div className="max-h-[34rem] overflow-auto rounded-lg border border-slate-800">
          <table className="w-full text-left text-xs" aria-label={t('Réponses aux mêmes dessins', 'Answers for the same drawings')}>
            <thead className="sticky top-0 bg-slate-950"><tr>
              <th className="px-3 py-2 font-normal text-slate-400">{t('Dessin · chiffre attendu', 'Drawing · expected digit')}</th>
              {runs.map((run, index) => <th key={index} className="px-3 py-2 align-top font-normal text-slate-300">{run.label}
                <span className="mt-1 block text-slate-400">{results?.[index]?.answers ? `${results[index].answers!.filter((answer, sample) => answer.label === drawings[sample].label).length} / ${drawings.length} ${t('corrects', 'correct')}` : results?.[index]?.error ? t('Erreur', 'Error') : !run.id ? t('À entraîner', 'Not trained') : '—'}</span>
                {results?.[index]?.error && <span role="alert" className="mt-1 block max-w-48 whitespace-pre-wrap text-rose-200">{results[index].error}</span>}
              </th>)}
              <th className="px-2 py-2"><span className="sr-only">{t('Retirer', 'Remove')}</span></th>
            </tr></thead>
            <tbody>{drawings.map((drawing, sample) => <tr key={drawing.id} className="border-t border-slate-800">
              <th className="px-3 py-2 font-normal"><div className="flex items-center gap-3"><GrayscaleImage values={drawing.inputs} image={image} label={`${t('Dessin', 'Drawing')} ${sample + 1} · ${t('chiffre attendu', 'expected digit')} ${drawing.label}`} className="w-12"/><span>{drawing.label}</span></div></th>
              {runs.map((_, index) => {
                const answer = results?.[index]?.answers?.[sample]
                return <td key={index} className={`px-3 py-2 ${answer ? answer.label === drawing.label ? 'text-cyan-200' : 'text-orange-200' : 'text-slate-500'}`}>
                  {answer ? <><span className="text-base font-semibold">{answer.label}</span>{answer.probability !== undefined && <span className="ml-2 text-slate-400">{probabilityText(answer.probability)}</span>}</> : '—'}
                </td>
              })}
              <td className="px-2 py-2"><button type="button" className="rounded border border-slate-700 px-2 py-1 text-slate-300" aria-label={`${t('Retirer le dessin', 'Remove drawing')} ${sample + 1}`} onClick={() => updateDrawings(drawings.filter(item => item.id !== drawing.id))}>×</button></td>
            </tr>)}</tbody>
          </table>
        </div> : <p className="rounded-lg border border-dashed border-slate-700 p-4 text-xs text-slate-400">{t('Ajouter des dessins de plusieurs chiffres, avec des tailles et des écritures différentes.', 'Add drawings of several digits, with different sizes and handwriting.')}</p>}
        {results?.some(result => result.answers) && <p className="mt-2 text-xs text-slate-400">{t('Chaque case indique la réponse et la probabilité que le modèle lui attribue. Une erreur peut être accompagnée d’une probabilité élevée. Ce petit groupe de dessins complète le test MNIST.', 'Each cell shows the answer and the probability assigned to it by the model. A wrong answer can have a high probability. This small drawing collection complements the MNIST test.')}</p>}
        {drawingMemory.saving&&<p role="status" className="mt-2 text-xs text-slate-400">{t('Enregistrement des dessins…','Saving drawings…')}</p>}
        {(drawingMemory.error||resultMemory.error)&&<p role="alert" className="mt-2 text-xs text-amber-200">{drawingMemory.error||resultMemory.error} <button type="button" className="underline" onClick={()=>{void drawingMemory.retry();void resultMemory.retry()}}>{t('Réessayer','Retry')}</button></p>}
      </div>
    </div>
  </section>
}
