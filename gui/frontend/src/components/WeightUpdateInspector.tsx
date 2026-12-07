import { useEffect, useRef, useState } from 'react'
import type { Locale } from '../content/curriculum'
import type { EducationGraph } from '../services/education'

const CAPTURE_LIMIT = 64
const matrixKeys = ['weights_before', 'weight_gradients', 'weights_after'] as const
const field = 'mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'

export interface WeightUpdateInspectorProps {
  observation: Record<string, any>
  graph: EducationGraph
  training: Record<string, unknown>
  locale: Locale
  selectedNode?: string
  preserveSelection?: boolean
  onSelectNode: (id: string) => void
}

interface CapturedLayer { id: string; snapshot: Record<string, any>; graphIndex: number }
interface Selection { capture: string; layerId: string; neuron: number; input: number }

function finite(value: unknown): value is number { return typeof value === 'number' && Number.isFinite(value) }
function rows(layer: CapturedLayer): number {
  return Math.min(CAPTURE_LIMIT, Math.max(0, ...matrixKeys.map(key => Array.isArray(layer.snapshot[key]) ? layer.snapshot[key].length : 0)))
}
function columns(layer: CapturedLayer, neuron: number): number {
  return Math.min(CAPTURE_LIMIT, Math.max(0, ...matrixKeys.map(key => Array.isArray(layer.snapshot[key]?.[neuron]) ? layer.snapshot[key][neuron].length : 0)))
}
function cell(layer: CapturedLayer | undefined, key: typeof matrixKeys[number], neuron: number, input: number): unknown {
  const row = layer?.snapshot[key]?.[neuron]
  return Array.isArray(row) ? row[input] : undefined
}
function boundedMatrix(value: unknown): unknown {
  return Array.isArray(value) ? value.slice(0, CAPTURE_LIMIT).map(row => Array.isArray(row) ? row.slice(0, CAPTURE_LIMIT) : row) : undefined
}
function firstWeight(layers: CapturedLayer[], selectedNode?: string): Omit<Selection, 'capture'> {
  const preferred = layers.find(layer => layer.id === selectedNode)
  const strongest = (candidates: CapturedLayer[]) => {
    let best: Omit<Selection, 'capture'> | undefined
    let magnitude = 0
    for (const layer of candidates) {
      for (let neuron = 0; neuron < rows(layer); neuron++) {
        for (let input = 0; input < columns(layer, neuron); input++) {
          const before = cell(layer, 'weights_before', neuron, input)
          const gradient = cell(layer, 'weight_gradients', neuron, input)
          const after = cell(layer, 'weights_after', neuron, input)
          if (finite(before) && finite(gradient) && finite(after) && Math.abs(gradient) > magnitude) {
            best = { layerId: layer.id, neuron, input }
            magnitude = Math.abs(gradient)
          }
        }
      }
    }
    return best
  }
  return (preferred && strongest([preferred])) || strongest(layers) || { layerId: preferred?.id || layers[0]?.id || '', neuron: 0, input: 0 }
}

/** Reads saved scalar values only. It never evaluates or updates a model. */
export default function WeightUpdateInspector({ observation, graph, training, locale, selectedNode, preserveSelection = false, onSelectNode }: WeightUpdateInspectorProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const snapshots: Record<string, any>[] = Array.isArray(observation.layers) ? observation.layers : []
  const layers: CapturedLayer[] = snapshots.flatMap(snapshot => {
    const id = snapshot.node_id || snapshot.id
    const graphIndex = graph.nodes.findIndex(node => node.id === id)
    const node = graph.nodes[graphIndex]
    return typeof id === 'string' && (snapshot.kind === 'linear' || node?.kind === 'linear') ? [{ id, snapshot, graphIndex }] : []
  })
  // Equal payloads keep the selection even when the parent recreates the object.
  // Every inspected axis stays bounded, independently of the model dimensions.
  const capture = JSON.stringify([observation._runId, observation.saved_artifact, observation.artifact, observation.phase, observation.step, observation.epoch, observation.update_applied,
    layers.map(layer => [layer.id, ...matrixKeys.map(key => boundedMatrix(layer.snapshot[key]))])])
  const initial = { capture, ...firstWeight(layers, selectedNode) }
  const [selection, setSelection] = useState<Selection>(initial)
  const callbacks = useRef(onSelectNode)
  callbacks.current = onSelectNode
  const requestedNode = useRef(selectedNode)
  const keepSelection = preserveSelection && !!selection.layerId || selection.capture === capture && layers.some(layer => layer.id === selection.layerId)
  const effective = keepSelection ? selection : initial
  const layer = layers.find(candidate => candidate.id === effective.layerId)
  const neuronCount = layer ? rows(layer) : 0
  const neuron = neuronCount > 0 ? Math.max(0, Math.min(effective.neuron, neuronCount - 1)) : preserveSelection ? effective.neuron : 0
  const inputCount = layer ? columns(layer, neuron) : 0
  const input = inputCount > 0 ? Math.max(0, Math.min(effective.input, inputCount - 1)) : preserveSelection ? effective.input : 0
  useEffect(() => {
    if (preserveSelection && selection.layerId) {
      // Loading an adjacent capture must not replace the coordinates being followed.
      const retained = layers.find(candidate => candidate.id === selection.layerId)
      if (!retained) return
      const retainedRows = rows(retained)
      const nextNeuron = retainedRows > 0 ? Math.max(0, Math.min(selection.neuron, retainedRows - 1)) : selection.neuron
      const retainedColumns = columns(retained, nextNeuron)
      const nextInput = retainedColumns > 0 ? Math.max(0, Math.min(selection.input, retainedColumns - 1)) : selection.input
      setSelection({ ...selection, capture, neuron: nextNeuron, input: nextInput })
      return
    }
    if (preserveSelection && !layers.length) return
    setSelection(initial)
    if (initial.layerId) callbacks.current(initial.layerId)
  }, [capture, preserveSelection])
  useEffect(() => {
    if (requestedNode.current === selectedNode) return
    if (preserveSelection && selectedNode && !layers.some(candidate => candidate.id === selectedNode)) return
    requestedNode.current = selectedNode
    if (layers.some(candidate => candidate.id === selectedNode)) {
      setSelection(current => ({ ...current, capture, layerId: selectedNode! }))
    }
  }, [selectedNode, capture, preserveSelection])

  const format = (value: unknown) => finite(value)
    ? new Intl.NumberFormat(locale, { maximumSignificantDigits: 9 }).format(value === 0 ? 0 : value)
    : value === null || typeof value === 'number' ? t('Valeur indéfinie ou infinie', 'Nonfinite') : t('Non capturé', 'Not captured')
  const before = cell(layer, 'weights_before', neuron, input)
  const gradient = cell(layer, 'weight_gradients', neuron, input)
  const after = cell(layer, 'weights_after', neuron, input)
  const rate = training.learning_rate
  const decay = training.weight_decay
  const optimizer = typeof training.optimizer === 'string' ? training.optimizer.toLowerCase() : ''
  const applied = observation.update_applied === true
  const sgd = optimizer === 'sgd'
  const adam = optimizer === 'adam'
  const noMomentum = training.momentum === undefined || training.momentum === 0
  const canCalculate = applied && sgd && noMomentum && finite(before) && finite(gradient) && finite(rate) && rate >= 0 && finite(decay) && decay >= 0
  const penalty = canCalculate ? decay * before : undefined
  const change = canCalculate ? -rate * (gradient + penalty!) : undefined
  const calculatedAfter = canCalculate ? before + change! : undefined
  const savedChange = applied && finite(before) && finite(after) ? after - before : undefined
  const difference = finite(after) && finite(calculatedAfter) ? after - calculatedAfter : undefined
  const complete = finite(before) && finite(gradient) && (!applied || finite(after))
  const scalar = (label: string, value: unknown, accent = false) => <div className={`min-w-0 rounded-lg border p-3 ${accent ? 'border-cyan-800 bg-cyan-950/30' : 'border-slate-800 bg-slate-950'}`}>
    <p className="text-xs text-slate-400">{label}</p><output aria-label={label} className="mt-1 block break-all font-mono text-base text-slate-100">{format(value)}</output>
  </div>
  const layerLabel = (candidate: CapturedLayer, index: number) => {
    const shape = candidate.snapshot.weight_shape
    return `${candidate.graphIndex >= 0 ? candidate.graphIndex + 1 : index + 1}. ${t('Couche linéaire', 'Linear layer')}${Array.isArray(shape) && shape.length === 2 ? ` · ${shape[1]} → ${shape[0]}` : ''}`
  }
  const chooseLayer = (id: string) => {
    setSelection({ capture, layerId: id, neuron, input })
    onSelectNode(id)
  }

  return <section aria-label={t('Suivre une mise à jour', 'Follow one update')} className="mt-4 rounded-xl border border-cyan-800/60 bg-slate-900/60 p-4">
    <h3 className="font-semibold text-cyan-100">{t('Suivre une mise à jour', 'Follow one update')}</h3>
    <p className="mt-2 text-xs text-slate-400">{t('Capture enregistrée : aucune nouvelle exécution du modèle.', 'Saved capture: no new model execution.')} {t('Phase', 'Phase')} : {observation.phase === 'training' ? t('entraînement', 'training') : observation.phase === 'evaluation' ? t('évaluation', 'evaluation') : typeof observation.phase === 'string' ? observation.phase : t('Non renseignée', 'Not specified')} · {t('Étape', 'Step')} : {format(observation.step)} · {t('Taille du batch', 'Batch size')} : {format(observation.batch_size)}</p>
    <p className="mt-1 text-xs text-slate-400">{observation.gradient_scope === 'batch'
      ? observation.loss_reduction === 'mean'
        ? t('Le gradient provient de la perte moyenne des exemples du batch.', 'The gradient comes from the mean loss of the batch examples.')
        : observation.loss_reduction === 'sum' ? t('Le gradient provient de la somme des pertes des exemples du batch.', 'The gradient comes from the sum of losses of the batch examples.')
          : t('Le gradient porte sur le batch. La réduction de la perte n’est pas renseignée.', 'The gradient covers the batch. The loss reduction is not specified.')
      : observation.gradient_scope ? `${t('Portée du gradient', 'Gradient scope')} : ${observation.gradient_scope}` : t('La portée du gradient n’est pas renseignée dans cette capture.', 'The gradient scope is not specified in this capture.')}</p>
    <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-slate-300">
      <p>{t('Perte de l’exemple affiché', 'Displayed example loss')} : <output aria-label={t('Perte de l’exemple affiché', 'Displayed example loss')} className="font-mono">{format(observation.sample?.loss)}</output></p>
      <p>{observation.loss_reduction === 'mean' ? t('Perte moyenne du batch', 'Mean batch loss') : t('Perte du batch enregistrée', 'Recorded batch loss')} : <output aria-label={observation.loss_reduction === 'mean' ? t('Perte moyenne du batch', 'Mean batch loss') : t('Perte du batch enregistrée', 'Recorded batch loss')} className="font-mono">{format(observation.batch_loss)}</output></p>
    </div>
    {!layer ? <p role="status" className="mt-3 text-sm text-amber-200">{t('Capture insuffisante : aucun poids de couche linéaire identifiable. Choisir une autre capture.', 'Insufficient capture: no identifiable linear-layer weights. Choose another capture.')}</p> : <>
      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        <label className="text-xs text-slate-300">{t('Couche linéaire capturée', 'Captured linear layer')}<select aria-label={t('Couche linéaire capturée', 'Captured linear layer')} value={layer.id} onChange={event => chooseLayer(event.target.value)} className={field}>{layers.map((candidate, index) => <option key={candidate.id} value={candidate.id}>{layerLabel(candidate, index)}</option>)}</select></label>
        <label className="text-xs text-slate-300">{t('Indice du neurone de sortie', 'Output neuron index')} {neuronCount > 0 ? `(0–${neuronCount - 1})` : ''}<input aria-label={t('Indice du neurone de sortie', 'Output neuron index')} type="number" min="0" max={Math.max(0, neuronCount - 1)} step="1" disabled={!neuronCount} value={neuron} className={field} onChange={event => {
          const value = Number(event.target.value)
          if (Number.isSafeInteger(value) && value >= 0 && value < neuronCount) setSelection({ capture, layerId: layer.id, neuron: value, input })
        }}/></label>
        <label className="text-xs text-slate-300">{t('Indice d’entrée', 'Input index')} {inputCount > 0 ? `(0–${inputCount - 1})` : ''}<input aria-label={t('Indice d’entrée', 'Input index')} type="number" min="0" max={Math.max(0, inputCount - 1)} step="1" disabled={!inputCount} value={input} className={field} onChange={event => {
          const value = Number(event.target.value)
          if (Number.isSafeInteger(value) && value >= 0 && value < inputCount) setSelection({ capture, layerId: layer.id, neuron, input: value })
        }}/></label>
      </div>
      <p className="mt-2 text-xs text-slate-400">{t('Indices disponibles dans la capture uniquement, au plus 64 par axe.', 'Only indices available in the capture, at most 64 per axis.')} {Array.isArray(layer.snapshot.weight_shape) && <>{t('Dimensions complètes des poids', 'Full weight dimensions')} : {layer.snapshot.weight_shape.join(' × ')}.</>}</p>
      {neuronCount > 0 && inputCount > 0
        ? <p className="mt-3 text-sm text-slate-200">{t('Ce poids relie l’entrée', 'This weight connects input')} <strong>{input}</strong> {t('au neurone de sortie', 'to output neuron')} <strong>{neuron}</strong> : <span className="font-mono">w[{neuron}, {input}]</span>.</p>
        : <p className="mt-3 text-sm text-amber-200">{t('Aucune paire neurone/entrée n’est disponible dans les matrices capturées de cette couche.', 'No neuron/input pair is available in this layer’s captured matrices.')}</p>}
      <p className="mt-2 text-xs text-slate-400">{t('Optimiseur', 'Optimizer')} : {optimizer ? optimizer.toUpperCase() : t('Non renseigné', 'Not specified')} · {t('Taux d’apprentissage', 'Learning rate')} : <output aria-label={t('Taux d’apprentissage', 'Learning rate')} className="font-mono text-slate-200">{format(rate)}</output></p>
      <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {scalar(t('Poids avant enregistré', 'Recorded weight before'), before)}
        {scalar(t('Gradient capturé', 'Captured gradient'), gradient)}
        {canCalculate ? scalar(t('Correction SGD calculée', 'Calculated SGD change'), change, true) : applied && scalar(t('Changement enregistré', 'Recorded change'), savedChange, true)}
        {applied && scalar(t('Poids après enregistré', 'Recorded weight after'), after)}
      </div>
      {observation.update_applied === false ? <p role="status" className="mt-3 rounded-lg bg-amber-950/30 p-3 text-sm text-amber-200">{t('Mise à jour non appliquée. Aucun nouveau poids n’est calculé pour cette capture.', 'Update not applied. No new weight is calculated for this capture.')}</p>
        : !applied && <p role="status" className="mt-3 text-sm text-amber-200">{t('Capture insuffisante : le statut de la mise à jour est absent. Impossible de confirmer une modification du poids.', 'Insufficient capture: the update status is absent. A weight change cannot be confirmed.')}</p>}
      {!complete && <p role="status" className="mt-3 text-sm text-amber-200">{t('Capture insuffisante pour suivre entièrement ce poids : certaines valeurs sont absentes ou non finies.', 'Insufficient capture to fully trace this weight: some values are missing or nonfinite.')}</p>}
      {canCalculate && <div className="mt-4 rounded-lg border border-cyan-800 p-3">
        <p className="text-sm text-cyan-100">{t('SGD sans momentum', 'SGD without momentum')}</p>
        {decay > 0 && <p className="mt-2 text-xs text-slate-300">{t('Régularisation active : ajouter au gradient la pénalité', 'Active weight decay: add this penalty to the gradient')} <span className="font-mono">{format(decay)} × {format(before)} = {format(penalty)}</span>.</p>}
        <p className="mt-2 break-words font-mono text-sm text-slate-200">{decay === 0 ? t('w_après = w_avant − taux × gradient', 'w_after = w_before − rate × gradient') : t('w_après = w_avant − taux × (gradient + régularisation × w_avant)', 'w_after = w_before − rate × (gradient + weight_decay × w_before)')}</p>
        <p className="mt-2 break-words font-mono text-sm text-slate-300">{format(before)} − {format(rate)} × ({format(gradient)}{decay !== 0 ? ` + ${format(penalty)}` : ''}) = {format(calculatedAfter)}</p>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">{scalar(t('Poids après calculé', 'Calculated weight after'), calculatedAfter, true)}{scalar(t('Écart enregistré − calculé', 'Recorded − calculated difference'), difference)}</div>
        <p className="mt-2 text-xs text-slate-400">{t('Le poids après enregistré vient du calcul d’entraînement. Un faible écart avec la formule peut provenir des arrondis numériques.', 'The recorded weight after comes from training. A small difference from the formula can come from numerical rounding.')}</p>
      </div>}
      {applied && sgd && !canCalculate && <p className="mt-3 text-xs text-amber-200">{t('La formule SGD ne peut pas être reconstituée : elle demande le poids avant, le gradient, le taux et la régularisation, ainsi qu’un SGD sans momentum.', 'The SGD formula cannot be reconstructed: it requires the previous weight, gradient, learning rate, weight decay and SGD without momentum.')}</p>}
      {adam && <p className="mt-3 text-sm leading-relaxed text-slate-300">{t('Adam utilise aussi des moyennes historiques des gradients et de leurs carrés. Le gradient et le taux seuls ne suffisent pas à reconstituer la mise à jour.', 'Adam also uses historical averages of gradients and their squares. The gradient and learning rate alone cannot reconstruct the update.')}{finite(savedChange) && <> {t('Le changement affiché est la différence entre les poids enregistrés après et avant.', 'The displayed change is the difference between the recorded weights after and before.')}</>}</p>}
      {applied && !sgd && !adam && <p className="mt-3 text-xs text-slate-400">{t('La règle de l’optimiseur n’est pas reconstituée.', 'The optimizer rule is not reconstructed.')}{finite(savedChange) && <> {t('Le changement affiché provient des deux poids enregistrés.', 'The displayed change comes from the two recorded weights.')}</>}</p>}
      {applied && finite(before) && finite(after) && <p className="mt-3 text-xs text-slate-400">{t('Les valeurs avant/après proviennent de la même mise à jour.', 'The before/after values come from the same update.')}</p>}
    </>}
  </section>
}
