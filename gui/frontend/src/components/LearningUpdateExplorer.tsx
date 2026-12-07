import { useEffect, useRef, useState } from 'react'
import { CHAPTER_TWO_OBSERVATIONS } from '../content/chapter-two-observations'
import type { Locale } from '../content/curriculum'
import type { EducationGraph } from '../services/education'
import { capturedTensor, tensorColor, tensorDifference, tensorPeak, tensorStats, type TensorCell, type TensorMatrix } from '../utils/training-tensors'

export interface LearningUpdateExplorerProps {
  observation: Record<string, any>
  previousObservation?: Record<string, any>
  referenceObservation?: Record<string, any>
  graph: EducationGraph
  training: Record<string, unknown>
  locale: Locale
  loading?: boolean
}

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

function layerOf(capture: Record<string, any> | undefined, id: string) {
  const layers = capture?.layers || capture?.nodes
  return (Array.isArray(layers) ? layers : layers && typeof layers === 'object' ? Object.values(layers) : [])
    .find((layer: any) => (layer.node_id || layer.id) === id) as Record<string, any> | undefined
}

function matrixOf(layer: Record<string, any> | undefined, keys: string[]) {
  for (const key of keys) if (layer?.[key] !== undefined) return capturedTensor(layer[key])
  return undefined
}

function sameRun(capture: Record<string, any>, other?: Record<string, any>) {
  return !!other && !(capture._runId && other._runId && capture._runId !== other._runId)
}

function WeightMap({ title, description, matrix, scale, row, column, onSelect, locale, loading }: {
  title: string; description: string; matrix?: TensorMatrix; scale?: number; row: number; column: number
  onSelect: (row: number, column: number) => void; locale: Locale; loading?: boolean
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const rows = matrix?.length || 0
  const columns = Math.max(0, ...(matrix || []).map(values => values.length))
  const stats = tensorStats(matrix, scale)
  const format = (value: number) => new Intl.NumberFormat(locale, { maximumSignificantDigits: 3 }).format(value)

  useEffect(() => {
    const canvas = ref.current
    const context = canvas?.getContext('2d')
    if (!canvas || !context) return
    context.clearRect(0, 0, canvas.width, canvas.height)
    context.fillStyle = '#0f172a'
    context.fillRect(0, 0, canvas.width, canvas.height)
    if (!rows || !columns || loading || scale === undefined) return
    const width = canvas.width / columns, height = canvas.height / rows
    for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) {
      context.fillStyle = tensorColor(matrix?.[r]?.[c], scale)
      context.fillRect(c * width, r * height, Math.ceil(width), Math.ceil(height))
    }
    if (row < rows && column < columns) {
      context.strokeStyle = '#ffffff'
      context.lineWidth = 2
      context.strokeRect(column * width + 1, row * height + 1, Math.max(1, width - 2), Math.max(1, height - 2))
    }
  }, [matrix, scale, row, column, loading])

  return <figure className="min-w-0 rounded-lg border border-slate-800 bg-slate-950 p-2">
    <figcaption className="mb-1 text-xs font-medium text-slate-200">{title}</figcaption>
    <p className="mb-2 text-xs leading-relaxed text-slate-400">{description}</p>
    <div className="relative h-36 overflow-hidden rounded">
      <canvas ref={ref} width={512} height={144} role="img" tabIndex={0} aria-label={`${title} · ${t('ligne', 'row')} ${row}, ${t('colonne', 'column')} ${column}`}
        className="h-full w-full cursor-crosshair focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300" style={{ imageRendering: 'pixelated' }}
        onClick={event => {
          if (!rows || !columns || loading) return
          const bounds = event.currentTarget.getBoundingClientRect()
          if (bounds.width && bounds.height) onSelect(
            Math.min(rows - 1, Math.max(0, Math.floor((event.clientY - bounds.top) / bounds.height * rows))),
            Math.min(columns - 1, Math.max(0, Math.floor((event.clientX - bounds.left) / bounds.width * columns))),
          )
        }} onKeyDown={event => {
          if (!rows || !columns || loading) return
          const direction = ({ ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] } as Record<string, number[]>)[event.key]
          if (!direction) return
          event.preventDefault()
          onSelect(Math.max(0, Math.min(rows - 1, row + direction[0])), Math.max(0, Math.min(columns - 1, column + direction[1])))
        }}>{t('Cliquer sur une cellule ou utiliser les flèches du clavier pour lire un poids et son gradient.', 'Click a cell or use the arrow keys to read a weight and its gradient.')}</canvas>
      {(loading || !rows || !columns || scale === undefined) && <p className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-950/90 px-3 text-center text-xs text-slate-400">{loading ? t('Chargement…', 'Loading…') : !rows || !columns ? t('Valeurs indisponibles pour cette capture.', 'Values unavailable for this capture.') : t('Chargement de la référence de couleur…', 'Loading the color reference…')}</p>}
    </div>
    <div className="mt-1 flex justify-between text-[10px] text-slate-400"><span className="text-orange-300">{scale === undefined ? '—' : `−${format(scale)}`}</span><span>0</span><span className="text-cyan-300">{scale === undefined ? '—' : `+${format(scale)}`}</span></div>
    {(stats.clipped || stats.nonfinite || stats.missing) > 0 && <p className="mt-1 text-[10px] text-amber-200">{[
      stats.clipped ? `${stats.clipped} ${t('hors échelle de couleur', 'outside color scale')}` : '',
      stats.nonfinite ? `${stats.nonfinite} ${t('non finies', 'nonfinite')}` : '',
      stats.missing ? `${stats.missing} ${t('absentes', 'missing')}` : '',
    ].filter(Boolean).join(' · ')}</p>}
  </figure>
}

/** Reads recorded weights and gradients; the controls never execute a model. */
export default function LearningUpdateExplorer({ observation, previousObservation, referenceObservation, graph, training, locale, loading }: LearningUpdateExplorerProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const reading = CHAPTER_TWO_OBSERVATIONS.reading
  const nodes = graph.nodes.filter(node => node.kind === 'linear')
  const [chosenLayer, setChosenLayer] = useState(nodes[nodes.length - 1]?.id || '')
  const [selection, setSelection] = useState({ row: 0, column: 0 })
  const [changes, setChanges] = useState(false)
  const id = nodes.some(node => node.id === chosenLayer) ? chosenLayer : nodes[nodes.length - 1]?.id || ''
  const layer = layerOf(observation, id)
  const previous = sameRun(observation, previousObservation) ? layerOf(previousObservation, id) : undefined
  const reference = sameRun(observation, referenceObservation) ? layerOf(referenceObservation, id) : undefined
  const values = loading ? undefined : matrixOf(layer, ['weights_after', 'weight_after'])
  const before = loading ? undefined : matrixOf(layer, ['weights_before', 'weight_before'])
  const gradients = loading ? undefined : matrixOf(layer, ['weight_gradients', 'weight_grad'])
  const matchingShape = JSON.stringify(layer?.weight_shape) === JSON.stringify(previous?.weight_shape)
  const difference = matchingShape ? [tensorDifference(values, matrixOf(previous, ['weights_after', 'weight_after'])), tensorDifference(gradients, matrixOf(previous, ['weight_gradients', 'weight_grad']))] : []
  const matrices = changes ? difference : [values, gradients]
  const scales = [tensorPeak(matrixOf(reference, ['weights_after', 'weight_after'])), tensorPeak(matrixOf(reference, ['weight_gradients', 'weight_grad']))]
  const rows = Math.max(values?.length || 0, gradients?.length || 0)
  const columns = Math.max(0, ...(values || []).map(row => row.length), ...(gradients || []).map(row => row.length))
  const row = rows ? Math.min(selection.row, rows - 1) : selection.row
  const column = columns ? Math.min(selection.column, columns - 1) : selection.column
  const chooseCell = (nextRow: number, nextColumn: number) => setSelection({ row: nextRow, column: nextColumn })
  const format = (value: TensorCell) => value === undefined ? '—' : value === null || !Number.isFinite(value) ? t('Valeur indéfinie ou infinie', 'Nonfinite') : new Intl.NumberFormat(locale, { maximumSignificantDigits: 9 }).format(value)
  const weightBefore = before?.[row]?.[column], gradient = gradients?.[row]?.[column], weightAfter = values?.[row]?.[column]
  const applied = observation.update_applied === true
  const plainSGD = training.optimizer === 'sgd' && (training.momentum === undefined || training.momentum === 0) && training.weight_decay === 0
  const rate = training.learning_rate
  const correction = applied && finite(weightBefore) && finite(weightAfter) ? weightAfter - weightBefore : undefined
  const calculated = applied && plainSGD && finite(weightBefore) && finite(gradient) && finite(rate) && rate >= 0 ? weightBefore - rate * gradient : undefined
  const shape = Array.isArray(layer?.weight_shape) ? layer.weight_shape.join(' × ') : undefined
  const batchLoss = finite(observation.batch_loss) ? observation.batch_loss : undefined

  return <section aria-label={t('Du gradient au poids', 'From gradient to weight')}>
    <div className="mb-2 flex items-center justify-between gap-3">
      <label className="flex items-center gap-2 text-xs text-slate-300">{t('Couche', 'Layer')}<select aria-label={t('Couche observée', 'Observed layer')} value={id} disabled={!nodes.length} onChange={event => setChosenLayer(event.target.value)} className="min-w-48 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-sm text-slate-100">{nodes.map((node, index) => <option key={node.id} value={node.id}>{index + 1}. {String(node.params.in_features ?? '?')} → {String(node.params.out_features ?? '?')}</option>)}</select></label>
      <label className="flex items-center gap-2 text-xs text-slate-300"><input type="checkbox" checked={changes} disabled={!previous && !changes} onChange={event => setChanges(event.target.checked)} className="accent-cyan-400"/>{t('Variations entre captures', 'Changes between captures')}</label>
    </div>
    <p className="mb-2 text-xs text-slate-400">{loading ? t('Chargement de la capture…', 'Loading capture…') : `${t('Batch', 'Batch')} ${finite(observation.batch_size) ? observation.batch_size : '—'} ${t('exemples', 'examples')} · ${observation.loss_reduction === 'mean' ? t('perte moyenne', 'mean loss') : t('perte du batch', 'batch loss')} ${format(batchLoss)}`}</p>
    <div className="grid grid-cols-2 gap-3">
      <WeightMap title={changes ? t('Variation des poids', 'Weight changes') : t('Poids après la mise à jour', 'Weights after update')} description={changes?t('Écart entre les poids de cette capture et ceux de la précédente.','Difference between weights in this capture and the previous one.'):reading.weights[locale]} matrix={matrices[0]} scale={scales[0]} row={row} column={column} onSelect={chooseCell} locale={locale} loading={loading}/>
      <WeightMap title={changes ? t('Variation des gradients', 'Gradient changes') : t('Gradients du batch', 'Batch gradients')} description={changes?t('Écart entre les gradients de deux batchs différents, dans ces captures.','Difference between gradients from two different batches in these captures.'):reading.gradients[locale]} matrix={matrices[1]} scale={scales[1]} row={row} column={column} onSelect={chooseCell} locale={locale} loading={loading}/>
    </div>
    <p className="mt-2 text-xs text-slate-300">{reading.orientation[locale]} {t('Cliquer sur une case pour suivre cette connexion.','Click a cell to follow that connection.')}</p>
    <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{reading.colors[locale]}{shape && <> {t('Poids complets', 'Full weights')} : {shape} · {t('extrait de 64 valeurs maximum par axe', 'excerpt of at most 64 values per axis')}.</>}</p>
    <p className="mt-2 text-xs leading-relaxed text-slate-400">{reading.zeroBands[locale]}</p>
    {changes && <p className="mt-1 text-[11px] text-slate-400">{previous && matchingShape ? `${t('Variation = capture affichée − capture précédente', 'Change = displayed capture − previous capture')} (${t('mise à jour', 'update')} ${previousObservation?.step ?? '—'}). ${t('Les batchs sont différents.', 'The batches differ.')}` : t('Choisir une capture avec une capture précédente de mêmes dimensions pour lire les variations.', 'Choose a capture with a previous capture of matching dimensions to read changes.')}</p>}
    <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950 p-3">
      <p className="text-xs text-slate-400">{t('Poids du neurone', 'Weight for neuron')} {row} · {t('entrée', 'input')} {column}</p>
      <p className="mt-1 text-xs text-slate-400">{t('Avant, gradient et après décrivent la même mise à jour.','Before, gradient and after describe the same update.')}</p>
      <dl className="mt-2 grid grid-cols-3 gap-3 text-xs">{[[t('Avant', 'Before'), weightBefore], [t('Gradient', 'Gradient'), gradient], [t('Après', 'After'), weightAfter]].map(([label, value]) => <div key={String(label)}><dt className="text-slate-400">{label}</dt><dd className="mt-1 font-mono text-sm text-slate-100"><output aria-label={label as string}>{loading ? '—' : format(value as TensorCell)}</output></dd></div>)}</dl>
      {plainSGD&&<p className="mt-2 text-xs text-slate-400">{t('Avec SGD sans momentum ni régularisation : gradient positif → poids diminué ; gradient négatif → poids augmenté. Le taux règle la taille de la correction.','With SGD and no momentum or weight decay: positive gradient → weight decreases; negative gradient → weight increases. The learning rate sets the update size.')}</p>}
      {finite(calculated) && <p className="mt-2 break-words font-mono text-xs text-cyan-100">{format(weightBefore)} − {format(finite(rate) ? rate : undefined)} × ({format(gradient)}) = {format(calculated)} <span className="font-sans text-slate-400">{t('(SGD, avant arrondi)', '(SGD, before rounding)')}</span></p>}
      {applied && !plainSGD && finite(correction) && <p className="mt-2 text-xs text-slate-400">{t('Changement enregistré', 'Recorded change')} : <span className="font-mono text-cyan-100">{format(correction)}</span>. {training.optimizer === 'adam' && t('Adam utilise aussi les gradients des étapes précédentes.', 'Adam also uses gradients from previous steps.')}</p>}
      {!loading && observation.update_applied === false && <p className="mt-2 text-xs text-amber-200">{t('Cette capture ne contient pas de mise à jour appliquée.', 'This capture contains no applied update.')}</p>}
    </div>
  </section>
}


/** Reading cues, not automatic diagnoses of the selected training run. */
export function LearningUpdateGuide({ locale, onOpenChapter }: { locale: Locale; onOpenChapter?: (id: string) => void }) {
  const copy = CHAPTER_TWO_OBSERVATIONS
  return <section className="mt-4 border-t border-slate-800 pt-3" aria-label={copy.signals.title[locale]}>
    <h3 className="text-sm font-semibold text-cyan-100">{copy.evolution.title[locale]}</h3>
    <p className="mt-1 text-sm leading-relaxed text-slate-300">{copy.evolution.body[locale]}</p>
    <h3 className="mt-3 text-sm font-semibold text-slate-200">{copy.signals.title[locale]}</h3>
    <dl className="mt-2 grid grid-cols-3 gap-3">{copy.signals.items.map(signal => <div key={signal.id}>
      <dt className="text-xs font-medium text-slate-200">{signal.title[locale]}</dt>
      <dd className="mt-1 text-xs leading-relaxed text-slate-400">{signal.body[locale]}</dd>
    </div>)}</dl>
    <p className="mt-3 text-xs leading-relaxed text-slate-400">{onOpenChapter
      ? <button className="text-left text-cyan-200 underline decoration-cyan-900 underline-offset-2 hover:text-cyan-100" onClick={() => onOpenChapter(copy.further.chapterId)}>{copy.further.body[locale]}</button>
      : copy.further.body[locale]}</p>
  </section>
}
