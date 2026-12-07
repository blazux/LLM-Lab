import { useEffect, useRef, useState } from 'react'
import type { Locale } from '../content/curriculum'
import type { EducationGraph } from '../services/education'
import { capturedTensor, tensorColor, tensorDifference, tensorPeak, tensorStats, type TensorCell, type TensorMatrix } from '../utils/training-tensors'

export interface TrainingTensorExplorerProps {
  observation: Record<string, any>
  previousObservation?: Record<string, any>
  referenceObservation?: Record<string, any>
  graph: EducationGraph
  locale: Locale
  selectedNode?: string
  onSelectNode: (id: string) => void
  loading?: boolean
}

type Group = 'weights' | 'activations' | 'biases'
const fields = {
  weights: [['weights_after', 'weight_after'], ['weight_gradients', 'weight_grad']],
  activations: [['activations', 'activation', 'output'], ['gradients', 'gradient']],
  biases: [['bias_after'], ['bias_gradients']],
} as const
const control = 'rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200'

function layerOf(observation: Record<string, any> | undefined, id: string) {
  const layers = observation?.layers || observation?.nodes
  return (Array.isArray(layers) ? layers : layers && typeof layers === 'object' ? Object.values(layers) : []).find((layer: any) => (layer.node_id || layer.id) === id) as Record<string, any> | undefined
}
function tensorOf(layer: Record<string, any> | undefined, keys: readonly string[]) {
  for (const key of keys) if (layer?.[key] !== undefined) return capturedTensor(layer[key])
  return undefined
}
function sameRun(a: Record<string, any>, b?: Record<string, any>) {
  return !!b && !(a._runId && b._runId && a._runId !== b._runId)
}

function TensorMap({ title, matrix, scale, row, column, onSelect, locale, loading }: {
  title: string; matrix?: TensorMatrix; scale?: number; row: number; column: number
  onSelect: (row: number, column: number) => void; locale: Locale; loading?: boolean
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const stats = tensorStats(matrix, scale)
  const rows = matrix?.length || 0, columns = Math.max(0, ...(matrix || []).map(values => values.length))
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const width = 480, height = 152
    context.clearRect(0, 0, width, height)
    context.fillStyle = '#0f172a'; context.fillRect(0, 0, width, height)
    if (!rows || !columns || loading) return
    const cellWidth = width / columns, cellHeight = height / rows
    for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) {
      context.fillStyle = tensorColor(matrix?.[r]?.[c], scale)
      context.fillRect(c * cellWidth, r * cellHeight, Math.ceil(cellWidth), Math.ceil(cellHeight))
    }
    if (row < rows && column < columns) {
      context.strokeStyle = '#ffffff'; context.lineWidth = 2
      context.strokeRect(column * cellWidth + 1, row * cellHeight + 1, Math.max(1, cellWidth - 2), Math.max(1, cellHeight - 2))
    }
  }, [matrix, scale, row, column, loading])
  return <figure className="min-w-0 rounded-lg border border-slate-800 bg-slate-950/60 p-2">
    <figcaption className="mb-1 flex justify-between gap-2 text-xs text-slate-200"><strong>{title}</strong><span className="text-slate-500">{rows && columns ? `${rows} × ${columns}` : '—'}</span></figcaption>
    <div className="relative h-[152px] overflow-hidden rounded">
      <canvas ref={canvas} width={480} height={152} role="img" aria-label={`${title} · ${rows} × ${columns}`} className="h-full w-full cursor-crosshair" onClick={event => {
        if (!rows || !columns || loading) return
        const bounds = event.currentTarget.getBoundingClientRect()
        if (bounds.width && bounds.height) onSelect(Math.min(rows - 1, Math.max(0, Math.floor((event.clientY - bounds.top) / bounds.height * rows))), Math.min(columns - 1, Math.max(0, Math.floor((event.clientX - bounds.left) / bounds.width * columns))))
      }}>{t('Inspecter une cellule avec les indices de ligne et de colonne.', 'Inspect a cell using the row and column indices.')}</canvas>
      {(loading || !rows || !columns || scale === undefined) && <p className="pointer-events-none absolute inset-0 flex items-center justify-center px-4 text-center text-xs text-slate-400">{loading ? t('Chargement de la capture…', 'Loading capture…') : !rows || !columns ? t('Valeurs non disponibles pour cette capture.', 'Values unavailable for this capture.') : t('Référence de couleur indisponible.', 'Color reference unavailable.')}</p>}
    </div>
    <p className="mt-1 flex justify-between text-[10px] text-slate-400"><span className="text-orange-300">{scale === undefined ? '—' : `−${new Intl.NumberFormat(locale, { maximumSignificantDigits: 3 }).format(scale)}`}</span><span>0</span><span className="text-cyan-300">{scale === undefined ? '—' : `+${new Intl.NumberFormat(locale, { maximumSignificantDigits: 3 }).format(scale)}`}</span></p>
    {(stats.clipped > 0 || stats.nonfinite > 0 || stats.missing > 0) && <p className="mt-1 text-[10px] text-amber-200">{[
      stats.clipped ? `${stats.clipped} ${t('hors échelle', 'outside scale')}` : '',
      stats.nonfinite ? `${stats.nonfinite} ${t('indéfinies ou infinies (ambre)', 'nonfinite (amber)')}` : '',
      stats.missing ? `${stats.missing} ${t('absentes (gris)', 'missing (gray)')}` : '',
    ].filter(Boolean).join(' · ')}</p>}
  </figure>
}

/** Displays saved tensor cells only; changing a capture never runs the model. */
export default function TrainingTensorExplorer({ observation, previousObservation, referenceObservation, graph, locale, selectedNode, onSelectNode, loading }: TrainingTensorExplorerProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const linearNodes = graph.nodes.filter(node => node.kind === 'linear')
  const [chosenLayer, setChosenLayer] = useState(selectedNode || linearNodes[0]?.id || '')
  const [group, setGroup] = useState<Group>('weights')
  const [mode, setMode] = useState<'values' | 'difference'>('values')
  const [selection, setSelection] = useState({ row: 0, column: 0 })
  const layerId = linearNodes.some(node => node.id === selectedNode) ? selectedNode! : linearNodes.some(node => node.id === chosenLayer) ? chosenLayer : linearNodes[0]?.id || ''
  useEffect(() => { if (linearNodes.some(node => node.id === selectedNode)) setChosenLayer(selectedNode!) }, [selectedNode])
  const layer = layerOf(observation, layerId)
  const previous = sameRun(observation, previousObservation) ? layerOf(previousObservation, layerId) : undefined
  const reference = sameRun(observation, referenceObservation) ? layerOf(referenceObservation, layerId) : undefined
  const keys = fields[group]
  const current = keys.map(key => loading ? undefined : tensorOf(layer, key))
  const prior = keys.map(key => tensorOf(previous, key))
  const origin = keys.map(key => tensorOf(reference, key))
  const comparableShape = group !== 'weights' || JSON.stringify(layer?.weight_shape) === JSON.stringify(previous?.weight_shape)
  const matrices = mode === 'difference' ? current.map((matrix, index) => comparableShape ? tensorDifference(matrix, prior[index]) : undefined) : current
  const scales = origin.map(tensorPeak)
  const rows = Math.max(0, ...current.map(matrix => matrix?.length || 0))
  const columns = Math.max(0, ...current.flatMap(matrix => (matrix || []).map(values => values.length)))
  const row = rows ? Math.min(selection.row, rows - 1) : selection.row
  const column = columns ? Math.min(selection.column, columns - 1) : selection.column
  const format = (value: TensorCell) => value === undefined ? t('Non capturé', 'Not captured') : value === null || !Number.isFinite(value) ? t('Valeur indéfinie ou infinie', 'Nonfinite') : new Intl.NumberFormat(locale, { maximumSignificantDigits: 9 }).format(value)
  const names = group === 'weights' ? [t('Poids après la mise à jour', 'Weights after update'), t('Gradients des poids du batch', 'Batch weight gradients')]
    : group === 'activations' ? [t('Activations de l’exemple', 'Example activations'), t('Gradients des activations de l’exemple', 'Example activation gradients')]
      : [t('Biais après la mise à jour', 'Biases after update'), t('Gradients des biais du batch', 'Batch bias gradients')]
  const cell = (matrix?: TensorMatrix) => matrix?.[row]?.[column]
  const noPrevious = mode === 'difference' && (!previous || !comparableShape || !matrices.some(Boolean))
  return <section aria-label={t('Explorer les valeurs et les gradients', 'Explore values and gradients')} className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
    <div className="flex items-center justify-between gap-3"><h3 className="text-sm font-semibold text-slate-100">{t('Explorer les valeurs et les gradients', 'Explore values and gradients')}</h3><span className="text-[10px] text-slate-500">{t('Extrait : 64 valeurs maximum par axe', 'Excerpt: at most 64 values per axis')}</span></div>
    <div className="my-2 flex flex-wrap items-end gap-2">
      <label className="min-w-40 flex-1 text-[10px] text-slate-400">{t('Couche observée', 'Observed layer')}<select aria-label={t('Couche observée', 'Observed layer')} className={`${control} mt-1 w-full`} value={layerId} disabled={!linearNodes.length} onChange={event => { setChosenLayer(event.target.value); onSelectNode(event.target.value) }}>{linearNodes.map(node => <option key={node.id} value={node.id}>{graph.nodes.indexOf(node) + 1}. {t('Linéaire', 'Linear')} {String(node.params.in_features ?? '?')} → {String(node.params.out_features ?? '?')}</option>)}</select></label>
      <label className="text-[10px] text-slate-400">{t('Tableaux de valeurs', 'Value arrays')}<select aria-label={t('Tableaux de valeurs', 'Value arrays')} value={group} onChange={event => setGroup(event.target.value as Group)} className={`${control} mt-1 block`}><option value="weights">{t('Poids et gradients', 'Weights and gradients')}</option><option value="activations">{t('Activations et gradients', 'Activations and gradients')}</option><option value="biases">{t('Biais et gradients', 'Biases and gradients')}</option></select></label>
      <div className="flex gap-1" role="group" aria-label={t('Affichage des valeurs', 'Value display')}><button className={`${control} ${mode === 'values' ? 'border-cyan-600 text-cyan-100' : ''}`} aria-pressed={mode === 'values'} onClick={() => setMode('values')}>{t('Valeurs', 'Values')}</button><button className={`${control} ${mode === 'difference' ? 'border-cyan-600 text-cyan-100' : ''}`} aria-pressed={mode === 'difference'} disabled={!previousObservation && mode !== 'difference'} onClick={() => setMode('difference')}>{t('Variations', 'Changes')}</button></div>
      {(['row', 'column'] as const).map(axis => <label key={axis} className="text-[10px] text-slate-400">{axis === 'row' ? t('Ligne capturée', 'Captured row') : t('Colonne capturée', 'Captured column')}<input aria-label={axis === 'row' ? t('Ligne capturée', 'Captured row') : t('Colonne capturée', 'Captured column')} type="number" min="0" max={Math.max(0, (axis === 'row' ? rows : columns) - 1)} step="1" value={axis === 'row' ? row : column} disabled={loading || !(axis === 'row' ? rows : columns)} className={`${control} mt-1 block w-16`} onChange={event => { const value = Number(event.target.value); if (Number.isSafeInteger(value) && value >= 0 && value < (axis === 'row' ? rows : columns)) setSelection(current => ({ ...current, [axis]: value })) }}/></label>)}
    </div>
    <div className="grid grid-cols-2 gap-2">{names.map((name, index) => <TensorMap key={index} title={mode === 'difference' ? `Δ ${name}` : name} matrix={matrices[index]} scale={scales[index]} row={row} column={column} onSelect={(nextRow, nextColumn) => setSelection({ row: nextRow, column: nextColumn })} locale={locale} loading={loading}/>)}</div>
    <div className="mt-2 grid grid-cols-2 gap-2 text-xs text-slate-300">{names.map((name, index) => <p key={index}>{name} [{row}, {column}] : <output aria-label={index === 0 ? group === 'weights' ? t('Valeur du poids', 'Weight value') : group === 'activations' ? t('Valeur de l’activation', 'Activation value') : t('Valeur du biais', 'Bias value') : t('Valeur du gradient', 'Gradient value')} className="font-mono text-slate-100">{loading ? '—' : format(cell(current[index]))}</output>{mode === 'difference' && <> · Δ <output aria-label={index === 0 ? group === 'weights' ? t('Variation du poids', 'Weight change') : group === 'activations' ? t('Variation de l’activation', 'Activation change') : t('Variation du biais', 'Bias change') : t('Variation du gradient', 'Gradient change')} className="font-mono text-cyan-200">{loading ? '—' : format(cell(matrices[index]))}</output></>}</p>)}</div>
    <p className="mt-2 text-[10px] leading-relaxed text-slate-400">{reference ? `${t('Échelle fixe sur la capture de référence', 'Fixed scale from the reference capture')} · ${t('mise à jour', 'update')} ${referenceObservation?.step ?? '—'}. ` : `${t('Capture de référence en attente.', 'Reference capture pending.')} `}{t('Orange : valeurs négatives ; cyan : positives. Les couleurs renforcent les petites valeurs. Cliquer sur une cellule pour lire sa valeur.', 'Signed logarithmic contrast: negative orange, positive cyan. Click a cell to read its value.')}</p>
    {mode === 'difference' && <p className={`mt-1 text-[10px] ${noPrevious ? 'text-amber-200' : 'text-slate-400'}`}>{noPrevious ? t('La variation demande une capture précédente du même entraînement, avec les mêmes dimensions.', 'Changes require a previous capture from the same training run with matching dimensions.') : `${t('Variation = capture affichée − capture précédente', 'Change = displayed capture − previous capture')} (${t('mise à jour', 'update')} ${previousObservation?.step ?? '—'}). ${t('Les batchs contiennent des exemples différents ; la variation d’un gradient ne mesure pas à elle seule une amélioration.', 'Batches contain different examples; a gradient change alone does not measure improvement.')}`}</p>}
  </section>
}
