import { useEffect, useRef, useState } from 'react'
import type { Locale } from '../content/curriculum'
import { educationError, inspectEducationNeuron, type EducationGraph } from '../services/education'
import NeuronNetwork, { neuronStructure } from './NeuronNetwork'

/** Inspects the saved model on the exact input of the displayed prediction. */
export default function PredictionCalculation({ runId, graph, prediction, dataset, locale }: {
  runId: string; graph: EducationGraph; prediction: Record<string, any>; dataset: string; locale: Locale
}) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const first = neuronStructure(graph).nodes.find(node => node.kind === 'linear')?.id || graph.nodes[0]?.id || ''
  const [selectedNode, setSelectedNode] = useState(first)
  const [selection, setSelection] = useState({ nodeId: first, neuronIndex: 0 })
  const [inspection, setInspection] = useState<Record<string, any>>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const version = useRef(0)
  const inputs = prediction.predictions?.[0]?.inputs as number[] | undefined
  const inputKey = JSON.stringify(inputs)
  useEffect(() => {
    const request = ++version.current
    let active = true
    setInspection(undefined); setError(''); setLoading(false)
    const node = graph.nodes.find(item => item.id === selection.nodeId)
    if (!inputs || !node || node.kind === 'input') return
    setLoading(true)
    void inspectEducationNeuron(runId, { inputs, node_id: selection.nodeId, neuron_index: selection.neuronIndex, input_start: 0, input_count: 16 })
      .then(result => { if (active && request === version.current) setInspection(result) })
      .catch(problem => { if (active && request === version.current) setError(educationError(problem)) })
      .finally(() => { if (active && request === version.current) setLoading(false) })
    return () => { active = false; version.current++ }
  }, [runId, inputKey, selection.nodeId, selection.neuronIndex, retry])
  const current = selectedNode === selection.nodeId && inspection?.node_id === selection.nodeId && inspection?.neuron_index === selection.neuronIndex ? inspection : undefined
  return <section className="mt-4 border-t border-slate-800 pt-3" aria-label={t('Calcul du MLP', 'MLP computation')}>
    <NeuronNetwork graph={graph} locale={locale} dataset={dataset} selectedNode={selectedNode} onSelectNode={setSelectedNode}
      prediction={prediction} neuronInspection={current} inspectionBusy={loading} inferenceOnly
      onNeuronSelect={(nodeId, neuronIndex) => setSelection(previous => previous.nodeId === nodeId && previous.neuronIndex === neuronIndex ? previous : { nodeId, neuronIndex })}/>
    {error && <div role="alert" className="mt-2 flex items-center gap-3 text-xs text-rose-200"><p>{error}</p><button className="rounded border border-slate-700 px-2 py-1 text-slate-200" onClick={() => setRetry(value => value + 1)}>{t('Réessayer', 'Retry')}</button></div>}
  </section>
}
