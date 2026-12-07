import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import PredictionWeightMaps from './PredictionWeightMaps'
import { isImageDataset, imageMetadata, imageClassLabel, grayscaleImageUrl } from '../utils/image-datasets'
import type { Locale } from '../content/curriculum'
import type { EducationGraph, EducationNode } from '../services/education'

const PREVIEW = 8
const INPUT_PAGE = 16
const COLUMN = 184
const HEIGHT = 370
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 hover:border-cyan-400 disabled:opacity-40'
const field = 'rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'

export interface NeuronSelection { nodeId: string; neuronIndex: number; inputStart: number }
export interface NeuronNetworkProps {
  graph: EducationGraph
  locale: Locale
  selectedNode?: string
  onSelectNode: (id: string) => void
  onConnect?: (sourceId: string, targetId: string) => void
  onDisconnect?: (sourceId: string, targetId: string) => void
  constructionOnly?: boolean
  inferenceOnly?: boolean
  constructionToolbar?: ReactNode
  dataset?: string
  observation?: Record<string, any>
  prediction?: Record<string, any>
  neuronInspection?: Record<string, any>
  inspectionBusy?: boolean
  onInspectNeuron?: (selection: NeuronSelection) => void
  onNeuronSelect?: (nodeId: string, index: number) => void
  defaultView?: 'neurons' | 'compact'
}

function dimension(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : undefined
}
function finite(value: unknown): value is number { return typeof value === 'number' && Number.isFinite(value) }
function vector(value: unknown): any[] | undefined { return Array.isArray(value) ? value : undefined }
function at(value: unknown, index: number): number | null | undefined {
  const item = vector(value)?.[index]
  return finite(item) ? item : item === null ? null : undefined
}
function format(value: unknown, locale: Locale): string {
  return finite(value) ? new Intl.NumberFormat(locale, { maximumSignificantDigits: 5 }).format(value) : value === null ? (locale === 'fr' ? 'non fini' : 'nonfinite') : '—'
}
function valueColor(value: unknown): string { return finite(value) ? value < 0 ? '#fbbf24' : '#22d3ee' : '#64748b' }

/** Structure only: no tensors, model allocation or implicit edge creation. */
export function neuronStructure(graph: EducationGraph) {
  const nodes = graph.nodes || []
  const byId = new Map(nodes.map(node => [node.id, node]))
  const incoming = new Map(nodes.map(node => [node.id, [] as string[]]))
  const outgoing = new Map(nodes.map(node => [node.id, [] as string[]]))
  const edges = (graph.edges || []).filter(edge => byId.has(edge.source) && byId.has(edge.target))
  edges.forEach(edge => { incoming.get(edge.target)!.push(edge.source); outgoing.get(edge.source)!.push(edge.target) })
  const degrees = new Map(nodes.map(node => [node.id, incoming.get(node.id)!.length]))
  const order = new Map(nodes.map((node,index) => [node.id,index]))
  const ready = nodes.filter(node => degrees.get(node.id) === 0).map(node => node.id)
  const ordered: EducationNode[] = []
  while (ready.length) {
    // Keep unfinished layers in their construction order while links are added.
    ready.sort((left,right) => order.get(left)! - order.get(right)!)
    const id = ready.shift()!
    const node = byId.get(id)!
    if (ordered.includes(node)) continue
    ordered.push(node)
    for (const target of outgoing.get(id) || []) {
      degrees.set(target, degrees.get(target)! - 1)
      if (degrees.get(target) === 0) ready.push(target)
    }
  }
  // Cycles and disconnected draft fragments remain visible and editable.
  nodes.forEach(node => { if (!ordered.includes(node)) ordered.push(node) })
  const widths: Record<string, number | undefined> = {}
  for (const node of ordered) {
    if (node.kind === 'input') widths[node.id] = dimension(node.params.features)
    else if (node.kind === 'linear') widths[node.id] = dimension(node.params.out_features)
    else {
      const predecessors = incoming.get(node.id) || []
      widths[node.id] = predecessors.length === 1 ? widths[predecessors[0]] : undefined
    }
  }
  const mismatches = edges.filter(edge => {
    const target = byId.get(edge.target)!
    const expected = target.kind === 'linear' ? dimension(target.params.in_features) : undefined
    return expected !== undefined && widths[edge.source] !== undefined && expected !== widths[edge.source]
  })
  const chain = ordered.length > 0 && edges.length === ordered.length - 1 &&
    ordered.every((node, index) => incoming.get(node.id)!.length === (index === 0 ? 0 : 1) && outgoing.get(node.id)!.length === (index === ordered.length - 1 ? 0 : 1))
  return { nodes: ordered, byId, incoming, outgoing, edges, widths, mismatches, chain }
}

export default function NeuronNetwork({ graph, locale, selectedNode, onSelectNode, onConnect, onDisconnect, constructionOnly = false, inferenceOnly = false, constructionToolbar, dataset, observation, prediction, neuronInspection, inspectionBusy, onInspectNeuron, onNeuronSelect, defaultView = 'neurons' }: NeuronNetworkProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const image = imageMetadata(dataset)
  const imageFeatures = image.width * image.height
  const [view, setView] = useState(defaultView)
  const [indices, setIndices] = useState<Record<string, number>>({})
  const [windows, setWindows] = useState<Record<string, number>>({})
  const [inputStart, setInputStart] = useState(0)
  const [connectionSource, setConnectionSource] = useState<string>()
  const connectionSourceRef = useRef<string>()
  const structure = useMemo(() => neuronStructure(graph), [graph])
  useEffect(() => {
    if (!onConnect || connectionSource && !structure.byId.has(connectionSource)) {
      connectionSourceRef.current = undefined
      setConnectionSource(undefined)
    }
  }, [onConnect, connectionSource, structure])
  const selected = structure.byId.get(selectedNode || '') || structure.nodes[0]
  const count = selected ? structure.widths[selected.id] : undefined
  const storedIndex = selected ? indices[selected.id] || 0 : 0
  const neuronIndex = count ? Math.min(Math.max(0, storedIndex), count - 1) : 0
  const callbacks = useRef({ onNeuronSelect, onSelectNode })
  callbacks.current = { onNeuronSelect, onSelectNode }
  useEffect(() => {
    if (!selected || constructionOnly) return
    if (storedIndex !== neuronIndex) setIndices(previous => ({ ...previous, [selected.id]: neuronIndex }))
    callbacks.current.onNeuronSelect?.(selected.id, neuronIndex)
  }, [selected?.id, neuronIndex, storedIndex, constructionOnly])
  const replayKey = !constructionOnly && neuronInspection?.replay === true ? `${neuronInspection.saved_artifact || ''}:${neuronInspection.node_id}:${neuronInspection.neuron_index}:${neuronInspection.input_start}` : ''
  useEffect(() => {
    if (!replayKey) return
    const nodeId = neuronInspection?.node_id, index = neuronInspection?.neuron_index
    const width = structure.widths[nodeId]
    if (typeof nodeId !== 'string' || !width || !Number.isSafeInteger(index) || index < 0 || index >= width) return
    setIndices(previous => ({...previous,[nodeId]:index}))
    setWindows(previous => ({...previous,[nodeId]:Math.floor(index/PREVIEW)*PREVIEW}))
    callbacks.current.onSelectNode(nodeId)
    setView('neurons')
    if (Number.isSafeInteger(neuronInspection?.input_start) && neuronInspection!.input_start >= 0) setInputStart(neuronInspection!.input_start)
  },[replayKey])
  useEffect(() => {
    const restored = neuronInspection?.replay === true && neuronInspection.node_id === selected?.id && neuronInspection.neuron_index === neuronIndex
    setInputStart(restored && Number.isSafeInteger(neuronInspection.input_start) ? Math.max(0,neuronInspection.input_start) : 0)
  }, [selected?.id, neuronIndex])

  const predicted = constructionOnly ? undefined : prediction?.predictions?.[0]
  const current = constructionOnly ? undefined : predicted || observation
  const sample = constructionOnly ? {} : predicted || observation?.sample || {}
  const layers: Record<string, any>[] = Array.isArray(current?.layers) ? current.layers : []
  const layerById = new Map(layers.map(layer => [layer.node_id || layer.id, layer]))
  const recorded = !constructionOnly && !predicted && !!observation
  const sourceTitle = predicted ? t('Prédiction calculée pour l’exemple', 'Computed prediction for the example') : recorded ? t('Capture d’entraînement enregistrée', 'Saved training capture') : t('Architecture · aucune valeur calculée', 'Architecture · no computed values')
  const liveInspection = selected && neuronInspection?.node_id === selected.id && neuronInspection?.neuron_index === neuronIndex ? neuronInspection : undefined
  const activation = (id: string, index: number) => {
    if(liveInspection?.node_id===id&&liveInspection.neuron_index===index)return liveInspection.output
    if(liveInspection?.input_source_id===id&&liveInspection.connection_view)return at(liveInspection.connection_view.inputs,index)
    return structure.byId.get(id)?.kind === 'input' ? at(sample.normalized_inputs, index) : at(layerById.get(id)?.activations, index)
  }
  const label = (node: EducationNode) => node.kind === 'input' ? t('Entrée', 'Input') : node.kind === 'linear' ? t('Couche linéaire', 'Linear layer') : node.kind === 'activation' ? String(node.params.name || t('Activation à choisir', 'Choose an activation')).toUpperCase() : 'Dropout'
  const layerTitle = (node: EducationNode, index: number) => `${index + 1}. ${label(node)}`
  const cancelConnection = () => {
    connectionSourceRef.current = undefined
    setConnectionSource(undefined)
  }
  const connectTo = (target: EducationNode) => {
    const source = connectionSourceRef.current
    if (!onConnect || !source || !structure.byId.has(source) || source === target.id || target.kind === 'input' || !structure.byId.has(target.id) || structure.edges.some(edge => edge.source === source && edge.target === target.id)) return
    // The parent owns graph edits. Choosing ports never fabricates local edges.
    cancelConnection()
    onConnect(source,target.id)
  }
  const connectionPorts = (node: EducationNode, index: number) => {
    if (!onConnect) return null
    const same = connectionSource === node.id
    const duplicate = !!connectionSource && structure.edges.some(edge => edge.source === connectionSource && edge.target === node.id)
    const reason = same ? t('Choisir l’entrée d’une autre couche.', 'Choose the input of another layer.') : duplicate ? t('Cette connexion existe déjà.', 'This connection already exists.') : !connectionSource ? t('Choisir d’abord une sortie.', 'Choose an output first.') : undefined
    return <div className="flex max-w-full flex-wrap justify-center gap-2">
      {node.kind !== 'input' && <button type="button" className={`${button} px-2 py-1.5`} disabled={!connectionSource || same || duplicate} title={reason} aria-label={`${t('Relier à l’entrée de', 'Connect to input of')} ${layerTitle(node,index)}`} onClick={() => connectTo(node)}>{t('← Entrée', '← Input')}</button>}
      {constructionOnly && onDisconnect && selected?.id === node.id && structure.edges.filter(edge => edge.target === node.id).map(edge => <button key={edge.source} type="button" className={`${button} px-2 py-1.5 text-slate-400`} aria-label={`${t('Déconnecter', 'Disconnect')} ${layerTitle(structure.byId.get(edge.source)!,structure.nodes.findIndex(source => source.id === edge.source))} → ${layerTitle(node,index)}`} title={t('Déconnecter cette entrée', 'Disconnect this input')} onClick={() => { cancelConnection(); onDisconnect?.(edge.source,edge.target) }}>×</button>)}
      <button type="button" className={`${button} px-2 py-1.5 ${same ? 'border-cyan-400 bg-cyan-950 text-cyan-100' : ''}`} aria-pressed={same} aria-label={`${t('Choisir la sortie de', 'Choose output of')} ${layerTitle(node,index)}`} onClick={() => {connectionSourceRef.current=node.id;setConnectionSource(node.id)}}>{t('Sortie →', 'Output →')}</button>
    </div>
  }
  const chooseNeuron = (nodeId: string, index: number) => {
    if (constructionOnly) { onSelectNode(nodeId); return }
    setIndices(previous => ({ ...previous, [nodeId]: index }))
    setWindows(previous => ({ ...previous, [nodeId]: Math.floor(index / PREVIEW) * PREVIEW }))
    onSelectNode(nodeId)
  }
  const displayed = structure.nodes.map((node, index) => {
    const width = structure.widths[node.id]
    const imageInput = isImageDataset(dataset) && node.kind === 'input'
    const digitInput = imageInput && width === imageFeatures
    const largeImage = digitInput && width > 64
    const digitOutput = isImageDataset(dataset) && width === 10 && structure.outgoing.get(node.id)!.length === 0
    const window = !constructionOnly && width ? Math.min(Math.max(0, windows[node.id] || 0), Math.floor((width - 1)/PREVIEW)*PREVIEW) : 0
    const start = digitInput && !largeImage || digitOutput ? 0 : window
    const length = width ? Math.min(digitInput && !largeImage ? width : digitOutput ? 10 : PREVIEW, width - start) : 0
    const entries = Array.from({ length }, (_, offset) => {
      const neuron = start + offset
      return { index: neuron, x: index * COLUMN + (largeImage ? COLUMN - 30 : COLUMN / 2 + (digitInput ? (neuron % image.width - (image.width-1)/2) * 17 : 0)),
        y: largeImage || imageInput && !digitInput ? 123 + offset * 24 : digitInput ? 123 + Math.floor(neuron / image.width) * 17 : 106 + offset * (digitOutput ? 22 : 27), value: activation(node.id, neuron) }
    })
    return { node, index, width, imageInput, digitInput, largeImage, digitOutput, start, entries }
  })
  const imageMismatches = displayed.filter(column => column.imageInput && column.width !== undefined && column.width !== imageFeatures)
  const displayById = new Map(displayed.map(column => [column.node.id, column]))
  const totalInputs = selected?.kind === 'linear' ? dimension(selected.params.in_features) : selected ? 1 : undefined
  const offset = totalInputs ? Math.min(inputStart, Math.max(0, totalInputs - 1)) : 0
  const pageLength = totalInputs ? Math.min(INPUT_PAGE, totalInputs - offset) : 0
  const savedLayer = selected ? layerById.get(selected.id) : undefined
  const predecessors = selected ? structure.incoming.get(selected.id)! : []
  const predecessorId = predecessors.length === 1 ? predecessors[0] : undefined
  const targeted = liveInspection
  const targetValue = (key: string, index: number) => {
    if (!targeted) return undefined
    const from = finite(targeted.input_start) ? targeted.input_start : 0
    return at(targeted[key], index - from)
  }
  const savedWeights = selected?.kind === 'linear' ? vector(predicted?savedLayer?.weights:savedLayer?.weights_before)?.[neuronIndex] : undefined
  const bias = targeted ? targeted.bias : selected?.kind === 'linear' ? at(predicted?savedLayer?.bias:savedLayer?.bias_before, neuronIndex) : undefined
  const output = targeted ? targeted.output : selected ? activation(selected.id, neuronIndex) : undefined
  const inspectedRows = Array.from({ length: pageLength }, (_, index) => {
    const position = offset + index
    const input = targeted ? targetValue('inputs', position) : predecessorId ? activation(predecessorId, selected?.kind === 'linear' ? position : neuronIndex) : selected?.kind === 'input' ? at(sample.normalized_inputs, neuronIndex) : selected?.kind === 'linear' && sample.boundary_for_node_id === selected.id ? at(sample.normalized_inputs, position) : undefined
    const weight = targeted ? targetValue('weights', position) : at(savedWeights, position)
    const product = targeted ? targetValue('products', position) : finite(input) && finite(weight) ? input * weight : undefined
    const sourceIndex = targeted ? at(targeted.input_indices,position-(targeted.input_start || 0)) : undefined
    return { position, sourceIndex:finite(sourceIndex)?sourceIndex:selected?.kind==='linear'?position:neuronIndex, input, weight, product }
  })
  const hasSavedValues = output !== undefined || inspectedRows.some(row => row.weight !== undefined)
  const selectedLayerIndex = selected ? structure.nodes.findIndex(node => node.id === selected.id) : -1

  return <section className="min-w-0 max-w-full rounded-2xl border border-slate-700 bg-slate-950/70 p-3 sm:p-4" aria-label={t('Vue neuronale du réseau', 'Neuron view of the network')}>
    {!constructionOnly && <div className="flex flex-wrap items-start gap-3"><div className="mr-auto"><h3 className="font-semibold text-cyan-100">{inferenceOnly?t('Le MLP pendant la prédiction','The MLP during prediction'):t('Voir les neurones et leurs connexions', 'See neurons and their connections')}</h3><p className="mt-1 text-xs text-slate-400">{sourceTitle}{recorded && observation?.step !== undefined ? ` · ${t('mise à jour', 'update')} ${observation.step}` : ''}</p></div>{!inferenceOnly&&<div className="flex gap-2"><button className={button} aria-pressed={view === 'neurons'} onClick={() => setView('neurons')}>{t('Neurones', 'Neurons')}</button><button className={button} aria-pressed={view === 'compact'} onClick={() => setView('compact')}>{t('Vue résumée', 'Compact view')}</button></div>}</div>}
    {onConnect && structure.nodes.length > 0 && <div className={constructionOnly ? 'mb-2 flex min-w-0 flex-wrap items-center gap-2 text-xs text-slate-400' : `mt-3 flex min-w-0 flex-wrap items-center gap-3 rounded-lg border p-3 text-xs ${connectionSource?'border-cyan-700 bg-cyan-950/40 text-cyan-100':'border-slate-800 text-slate-400'}`}>
      <p role="status" aria-live="polite" className="min-w-0 flex-1">{connectionSource && structure.byId.has(connectionSource) ? <>{t('Sortie choisie', 'Selected output')}: <strong>{layerTitle(structure.byId.get(connectionSource)!,structure.nodes.findIndex(node=>node.id===connectionSource))}</strong>. {t('Cliquer sur « ← Entrée » de la couche à relier.', 'Click “← Input” on the layer to connect.')}</> : constructionOnly ? t('Relier les couches : « Sortie → » puis « ← Entrée ».', 'Connect layers: “Output →” then “← Input”.') : t('Pour relier deux couches : cliquer sur « Sortie → » de la première, puis sur « ← Entrée » de la suivante.', 'To connect two layers: click “Output →” on the first, then “← Input” on the next.')}</p>
      {connectionSource && <button type="button" className={button} onClick={cancelConnection}>{t('Annuler la connexion', 'Cancel connection')}</button>}
    </div>}
    {imageMismatches.map(({node,index,width}) => <div key={node.id} role="status" className="mt-3 rounded-lg border border-amber-700 bg-amber-950/30 p-3 text-sm text-amber-200"><p>{dataset === 'fashion_mnist' ? 'Fashion-MNIST' : dataset === 'mnist' ? 'MNIST' : t('Chiffres 8 × 8', '8 × 8 digits')} : {image.width} × {image.height} pixels → {imageFeatures} {t('valeurs', 'values')}. {t('L’entrée du réseau est configurée pour', 'The network input is configured for')} {width} {t('valeurs', 'values')}.</p><p className="mt-1 text-xs">{t('Vérifier « Nombre d’entrées » et la dimension d’entrée de la couche reliée.', 'Check “Input features” and the input dimension of the connected layer.')}</p><button className={`${button} mt-2`} onClick={() => onSelectNode(node.id)}>{t('Sélectionner l’entrée à corriger', 'Select the input to correct')} · {index+1}</button></div>)}
    {constructionOnly && constructionToolbar && <div className="mb-2 flex flex-wrap items-center gap-2">{constructionToolbar}</div>}
    {!structure.nodes.length ? <div className={constructionOnly ? "mt-3 rounded-xl border border-dashed border-slate-700 p-4" : "mt-4 rounded-xl border border-dashed border-slate-700 p-5"}><p className="text-sm text-slate-300">{constructionOnly ? t('Ajouter une entrée, puis les couches du réseau.', 'Add an input, then the network layers.') : t('Le réseau est vide. Ajouter une entrée, puis une couche pour afficher ses neurones.', 'The network is empty. Add an input, then a layer to display its neurons.')}</p>{!constructionOnly && <p className="mt-2 text-xs text-slate-500">{t('L’entrée fournit des valeurs. Une couche linéaire combine ces valeurs avec ses poids ; une activation transforme ensuite le résultat.', 'The input supplies values. A linear layer combines them using its weights; an activation then transforms the result.')}</p>}</div> : !constructionOnly && !inferenceOnly && view === 'compact' ? <div className="mt-4 rounded-xl border border-cyan-800/60 bg-slate-900 p-4"><p className="font-semibold text-cyan-100">{structure.chain ? structure.nodes.filter(node=>node.kind==='linear').length>=2&&structure.nodes.some(node=>node.kind==='activation')?t('MLP · perceptron multicouche', 'MLP · multilayer perceptron'):t('Neurones et connexions', 'Neurons and connections') : t('Réseau à assembler', 'Network under construction')}</p><p className="mt-2 text-sm text-slate-300">{structure.nodes.length} {t('opérations', 'operations')} · {structure.edges.length} {t('connexions entre opérations', 'connections between operations')}</p><div className="mt-3 flex flex-wrap gap-3">{displayed.map(({node,index,width}) => <div key={`${node.id}-${index}`} className="min-w-0 max-w-full space-y-2"><button className={button} onClick={() => { onSelectNode(node.id); setView('neurons') }}>{layerTitle(node,index)}{width ? ` · ${width.toLocaleString(locale)}` : ''}</button>{connectionPorts(node,index)}</div>)}</div><button className={`${button} mt-4 border-cyan-700 text-cyan-100`} onClick={() => setView('neurons')}>{t('Déplier le réseau', 'Expand the network')}</button></div> : <>
      {!constructionOnly && <p className="mt-3 text-xs text-slate-400">{inferenceOnly?t('Les pixels traversent les couches de gauche à droite. Cliquer sur un neurone pour voir ses poids et les valeurs qu’il combine.','Pixels pass through the layers from left to right. Click a neuron to see its weights and the values it combines.'):t('Un rond représente une valeur à une position de la couche. Cliquer sur un neurone pour suivre ses entrées. Les traits suivent les connexions du graphe ; une couche linéaire relie chaque entrée à chaque neurone de sortie.', 'A circle represents a value at one position in a layer. Select a neuron to inspect its inputs. Lines follow the graph connections; a linear layer connects each input to each output neuron.')}</p>}
      <div className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950" tabIndex={0} aria-label={t('Schéma du réseau construit', 'Diagram of the constructed network')}>
        {onConnect&&<div className="flex pt-3" style={{minWidth:structure.nodes.length*COLUMN}}>{displayed.map(({node,index})=><div key={`${node.id}-${index}`} className="shrink-0 px-2" style={{width:COLUMN}}>{connectionPorts(node,index)}</div>)}</div>}
        <svg role="group" aria-label={t('Neurones du graphe construit', 'Neurons of the constructed graph')} viewBox={`0 0 ${Math.max(COLUMN, structure.nodes.length * COLUMN)} ${HEIGHT}`} style={{ width: Math.max(COLUMN, structure.nodes.length * COLUMN), height: HEIGHT, maxWidth: 'none' }}>
          {structure.edges.flatMap((edge, edgeIndex) => {
            const from = displayById.get(edge.source)!, to = displayById.get(edge.target)!
            const mismatch = structure.mismatches.includes(edge)
            const weights = vector(predicted?layerById.get(edge.target)?.weights:recorded?layerById.get(edge.target)?.weights_before:undefined)
            const paths = to.node.kind === 'linear' ? from.entries.flatMap(source => to.entries.map(target => ({source,target}))) : from.entries.flatMap(source => { const target = to.entries.find(target => target.index === source.index); return target ? [{source,target}] : [] })
            if (!paths.length) return <path key={`empty-${edgeIndex}`} data-network-edge={`${edge.source}:${edge.target}`} d={`M${from.index*COLUMN+COLUMN/2} 94L${to.index*COLUMN+COLUMN/2} 94`} stroke="#64748b" strokeDasharray="4 5" fill="none"><title>{t('Connexion enregistrée ; dimensions à compléter', 'Recorded connection; enter dimensions')}</title></path>
            return paths.map(({source,target},index) => {
              const weight = liveInspection?.node_id===edge.target&&liveInspection.neuron_index===target.index&&liveInspection.connection_view?at(liveInspection.connection_view.weights,source.index):at(weights?.[target.index],source.index)
              const active = !constructionOnly && (to.node.id === selected?.id && target.index === neuronIndex || from.node.id === selected?.id && source.index === neuronIndex)
              return <path key={`${edgeIndex}-${index}`} data-network-edge={`${edge.source}:${edge.target}`} d={`M${source.x+10} ${source.y}C${source.x+70} ${source.y},${target.x-70} ${target.y},${target.x-10} ${target.y}`} stroke={mismatch ? '#fb923c' : valueColor(weight)} strokeWidth={active ? 1.7 : .7} strokeOpacity={constructionOnly ? .35 : active ? .8 : .17} strokeDasharray={mismatch ? '4 3' : undefined} fill="none"><title>{`${source.index} → ${target.index}${finite(weight) ? ` · ${t('poids', 'weight')} ${format(weight,locale)}` : ''}${mismatch ? ` · ${t('dimensions incompatibles', 'incompatible dimensions')}` : ''}`}</title></path>
            })
          })}
          {displayed.map(({node,index,width,imageInput,digitInput,largeImage,digitOutput,start,entries}) => <g key={`${node.id}-${index}`}>
            <g role="button" tabIndex={0} aria-label={`${t('Sélectionner la couche', 'Select layer')} ${layerTitle(node,index)}`} onClick={() => onSelectNode(node.id)} onKeyDown={event => { if (['Enter',' '].includes(event.key)) {event.preventDefault();onSelectNode(node.id)} }} className="cursor-pointer"><rect x={index*COLUMN+13} y={12} width={COLUMN-26} height={45} rx={10} fill={selected?.id===node.id?'#164e63':'#0f172a'} stroke={selected?.id===node.id?'#22d3ee':'#475569'}/><text x={index*COLUMN+COLUMN/2} y={31} textAnchor="middle" fill="#e2e8f0" fontSize="11">{layerTitle(node,index)}</text><text x={index*COLUMN+COLUMN/2} y={47} textAnchor="middle" fill="#94a3b8" fontSize="10">{width ? `${width.toLocaleString(locale)} ${t('valeurs', 'values')}` : t('Dimensions à renseigner', 'Enter dimensions')}</text></g>
            {node.kind==='linear' && <text x={index*COLUMN+COLUMN/2} y={76} textAnchor="middle" fill="#94a3b8" fontSize="10">{t('Entrée attendue', 'Expected input')}: {dimension(node.params.in_features)?.toLocaleString(locale) || '?'}</text>}
            {imageInput && <text x={index*COLUMN+COLUMN/2} y={100} textAnchor="middle" fill="#cbd5e1" fontSize="10">{image.width} × {image.height} pixels → {imageFeatures} {t('valeurs', 'values')}</text>}
            {!width && <><circle cx={index*COLUMN+COLUMN/2} cy={180} r={22} fill="#0f172a" stroke="#64748b" strokeDasharray="3 4"/><text x={index*COLUMN+COLUMN/2} y={185} fill="#94a3b8" textAnchor="middle">?</text></>}
            {largeImage && <g role="button" tabIndex={0} aria-label={constructionOnly ? `${t('Sélectionner la couche', 'Select layer')} ${layerTitle(node,index)}` : t('Sélectionner un pixel dans l’image', 'Select a pixel in the image')} className="cursor-crosshair" onClick={event => {
              if (constructionOnly) { onSelectNode(node.id); return }
              const bounds = event.currentTarget.getBoundingClientRect()
              if (!bounds.width || !bounds.height) return
              const column = Math.max(0, Math.min(image.width-1, Math.floor((event.clientX-bounds.left)/bounds.width*image.width)))
              const row = Math.max(0, Math.min(image.height-1, Math.floor((event.clientY-bounds.top)/bounds.height*image.height)))
              chooseNeuron(node.id, row*image.width+column)
            }} onKeyDown={event => {
              if (constructionOnly) {
                if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelectNode(node.id) }
                return
              }
              const current = Math.min(indices[node.id] || 0, imageFeatures-1)
              const delta = ({ArrowLeft:-1, ArrowRight:1, ArrowUp:-image.width, ArrowDown:image.width} as Record<string,number>)[event.key]
              if (delta !== undefined || event.key === 'Enter' || event.key === ' ') {event.preventDefault();chooseNeuron(node.id,Math.max(0,Math.min(imageFeatures-1,current+(delta||0))))}
            }}>
              {!constructionOnly && <title>{t('Cliquer sur un pixel ou utiliser les flèches du clavier pour le sélectionner.', 'Click a pixel or use the keyboard arrows to select it.')}</title>}
              <rect data-input-image-grid={node.id} x={index*COLUMN+14} y={123} width={112} height={112} fill="#0f172a" stroke="#64748b"/>
              {sample.inputs?.length===imageFeatures ? <image href={grayscaleImageUrl(sample.inputs,image)} x={index*COLUMN+14} y={123} width={112} height={112} style={{imageRendering:'pixelated'}}/> : <path d={Array.from({length:image.width-1},(_,i)=>`M${index*COLUMN+14+(i+1)*112/image.width} 123v112`).concat(Array.from({length:image.height-1},(_,i)=>`M${index*COLUMN+14} ${123+(i+1)*112/image.height}h112`)).join('')} stroke="#334155" strokeWidth={.4}/>}
              {!constructionOnly && selected?.id===node.id && <rect data-selected-image-pixel={neuronIndex} x={index*COLUMN+14+(neuronIndex%image.width)*112/image.width} y={123+Math.floor(neuronIndex/image.width)*112/image.height} width={112/image.width} height={112/image.height} fill="none" stroke="#f8fafc" strokeWidth={1.5}/>}
            </g>}
            {largeImage && <text x={index*COLUMN+70} y={252} textAnchor="middle" fill="#94a3b8" fontSize="9">{sample.inputs?.length===imageFeatures ? t('Image de l’exemple', 'Example image') : t('Grille des pixels', 'Pixel grid')}</text>}
            {entries.map(entry => {
              const chosen = !constructionOnly && node.id===selected?.id && entry.index===neuronIndex
              const raw = digitInput ? at(sample.inputs,entry.index) : undefined
              const shade = finite(raw) ? Math.round(Math.max(0,Math.min(image.pixel_max,raw))/image.pixel_max*255) : undefined
              const name = digitInput ? `${t('Pixel', 'Pixel')} ${entry.index}` : digitOutput ? `${dataset==='fashion_mnist'?t('Sortie vêtement','Garment output'):t('Sortie chiffre', 'Digit output')} ${imageClassLabel(dataset,entry.index,locale)}` : `${t('Neurone', 'Neuron')} ${entry.index}`
              return <g role={constructionOnly ? undefined : 'button'} tabIndex={constructionOnly ? undefined : 0} aria-label={constructionOnly ? undefined : `${name} · ${layerTitle(node,index)}`} data-neuron-node={node.id} data-neuron-index={entry.index} key={entry.index} className="cursor-pointer" onClick={() => chooseNeuron(node.id,entry.index)} onKeyDown={event => {if(['Enter',' '].includes(event.key)){event.preventDefault();chooseNeuron(node.id,entry.index)}}}>
                {!constructionOnly && <title>{`${name} · ${entry.value === undefined ? t('valeur non capturée', 'value not captured') : format(entry.value,locale)}`}</title>}
                {digitInput ? <rect x={entry.x-7} y={entry.y-7} width={14} height={14} rx={2} fill={shade!==undefined?`rgb(${shade},${shade},${shade})`:'#1e293b'} stroke={chosen?'#f8fafc':'#475569'} strokeWidth={chosen?2:1}/> : node.kind==='activation'||node.kind==='dropout' ? <rect x={entry.x-13} y={entry.y-10} width={26} height={20} rx={5} fill="#0f172a" stroke={chosen?'#f8fafc':valueColor(entry.value)} strokeWidth={chosen?2:1.2}/> : <circle cx={entry.x} cy={entry.y} r={digitOutput?9:12} fill={finite(entry.value)?`${valueColor(entry.value)}22`:'#0f172a'} stroke={chosen?'#f8fafc':valueColor(entry.value)} strokeWidth={chosen?2.5:1.2}/>}
                {!constructionOnly && largeImage && <text x={entry.x-12} y={entry.y+3} textAnchor="end" fontSize="8" fill="#cbd5e1">{entry.index}</text>}
                {!digitInput && (!constructionOnly || digitOutput) && <><text x={entry.x} y={entry.y+3} textAnchor="middle" fontSize="9" fill="#e2e8f0">{entry.index}</text>{!constructionOnly && <text x={entry.x+18} y={entry.y+3} fontSize="9" fill={valueColor(entry.value)}>{format(entry.value,locale)}</text>}</>}
              </g>
            })}
            {width && <text x={index*COLUMN+COLUMN/2} y={338} textAnchor="middle" fill="#94a3b8" fontSize="10">{constructionOnly ? entries.length < width ? `${entries.length} ${t('représentés sur', 'shown of')} ${width.toLocaleString(locale)}` : '' : entries.length === width ? `${width.toLocaleString(locale)} ${t('affichés', 'shown')}` : `${start}–${start+entries.length-1} · ${entries.length} ${t('sur', 'of')} ${width.toLocaleString(locale)}`}</text>}
          </g>)}
        </svg>
        {!constructionOnly && <div className="mt-2 flex pb-3" style={{minWidth:structure.nodes.length*COLUMN}}>{displayed.map(({node,index,width,digitInput,largeImage,digitOutput,start,entries})=><div key={`${node.id}-${index}`} className="flex shrink-0 justify-center gap-2" style={{width:COLUMN}}>{width && (!digitInput||largeImage) && !digitOutput && width>PREVIEW && <><button className={button} disabled={start===0} aria-label={`${t('Neurones précédents', 'Previous neurons')} · ${layerTitle(node,index)}`} onClick={()=>chooseNeuron(node.id,Math.max(0,start-PREVIEW))}>←</button><button className={button} disabled={start+entries.length>=width} aria-label={`${t('Neurones suivants', 'Next neurons')} · ${layerTitle(node,index)}`} onClick={()=>chooseNeuron(node.id,Math.min(width-1,start+PREVIEW))}>→</button></>}</div>)}</div>}
      </div>
      {!constructionOnly && <p className="mt-3 text-xs text-slate-500">{t('Aperçu des connexions entre les valeurs affichées. Cyan : valeur ou poids positif ; ambre : négatif ; gris : pas de valeur capturée. Les dimensions complètes restent celles du réseau.', 'Preview of connections between displayed values. Cyan: positive value or weight; amber: negative; gray: no captured value. Full dimensions remain those of the network.')}</p>}
      {structure.mismatches.length>0&&<p role="status" className="mt-2 text-xs text-amber-300">{t('Les connexions orange signalent des dimensions à vérifier. Les valeurs des briques restent inchangées.', 'Orange connections mark dimensions to check. Brick values remain unchanged.')}</p>}
    </>}
    {!constructionOnly && selected && view==='neurons' && <div className="mt-4 rounded-xl border border-slate-700 bg-slate-900/60 p-3 sm:p-4">
      <div className="flex flex-wrap items-center gap-3"><h4 className="mr-auto text-sm font-semibold text-cyan-100">{inferenceOnly?t('Calcul d’un neurone','One neuron’s computation'):t('Disséquer un neurone', 'Inspect a neuron')} · {layerTitle(selected,selectedLayerIndex)}</h4><label className="text-xs text-slate-400">{t('Indice du neurone (à partir de 0)', 'Neuron index (starting at 0)')}<input aria-label={t('Indice du neurone', 'Neuron index')} type="number" min="0" max={count?count-1:undefined} disabled={!count} value={neuronIndex} onChange={event=>{const index=Number(event.target.value);if(count&&Number.isSafeInteger(index)&&index>=0&&index<count)chooseNeuron(selected.id,index)}} className={`${field} ml-2 w-24`}/></label></div>
      <p className="mt-2 text-xs text-slate-400">{selected.kind==='linear'?t('Ce neurone reçoit les valeurs de la couche reliée, multiplie chacune par son poids et additionne les produits. Il ajoute un biais si celui-ci est activé. La brique d’activation suivante, si elle est reliée, transforme ce résultat.', 'This neuron receives values from the connected layer, multiplies each by its weight and adds the products. It adds a bias when enabled. A following activation brick, if connected, transforms this result.'):selected.kind==='input'?t('Cette position fournit une valeur d’entrée normalisée. Elle ne contient pas de poids appris.', 'This position supplies one normalized input value. It has no learned weights.'):selected.kind==='activation'?t('L’activation transforme chaque valeur séparément. Elle ne mélange pas les neurones et n’ajoute pas de poids appris.', 'An activation transforms each value separately. It does not mix neurons or add learned weights.'):t('Le dropout masque aléatoirement des valeurs pendant l’entraînement. En évaluation, les valeurs sont conservées.', 'Dropout randomly masks values during training. In evaluation, values are retained.')}</p>
      <p className="mt-3 text-xs text-cyan-200">{targeted?targeted.replay===true?t('Inspection enregistrée · relecture, aucun nouveau calcul', 'Saved inspection · replay, no new computation'):t('Calcul avec le modèle sauvegardé', 'Computation with the saved model'):sourceTitle}{targeted?.step!==undefined?` · ${t('étape', 'step')} ${targeted.step}`:''}</p>
      {recorded&&!targeted&&<p className="mt-1 text-xs text-slate-500">{t('Entrées, poids et biais avant la mise à jour de cette capture. Les gradients des poids portent sur le batch.', 'Inputs, weights and bias before this capture’s update. Weight gradients cover the batch.')}</p>}
      {!current&&!targeted?<p className="mt-3 text-sm text-slate-400">{t('Les valeurs apparaîtront après un calcul. Le schéma décrit pour le moment les connexions du graphe.', 'Values will appear after a computation. The diagram currently describes the graph connections.')}</p>:<>
        <div className="mt-3 flex flex-wrap gap-4 text-sm"><p>{selected.kind==='linear'?t('Sortie linéaire z', 'Linear output z'):t('Sortie', 'Output')}: <strong className="font-mono text-cyan-100">{format(output,locale)}</strong></p>{selected.kind==='linear'&&<p>{t('Biais', 'Bias')}: <strong className="font-mono">{selected.params.bias===false?t('sans biais', 'no bias'):format(bias,locale)}</strong></p>}{targeted&&finite(targeted.weighted_sum)&&<p>Σ xᵢwᵢ : <strong className="font-mono">{format(targeted.weighted_sum,locale)}</strong></p>}</div>
        {!hasSavedValues&&<p className="mt-2 text-xs text-amber-200">{t('Ce neurone n’est pas inclus dans les valeurs conservées ici.', 'This neuron is not included in the values retained here.')}{onInspectNeuron&&` ${t('Le bouton de calcul permet d’obtenir ses valeurs avec le modèle sauvegardé.', 'The compute button can obtain its values from the saved model.')}`}</p>}
        {!!pageLength&&!inferenceOnly&&<><div className="mt-3 overflow-x-auto"><table className="w-full text-left text-xs"><caption className="mb-2 text-left text-slate-400">{t('Entrées du neurone', 'Neuron inputs')} · {offset}–{offset+pageLength-1} {t('sur', 'of')} {totalInputs?.toLocaleString(locale)}{targeted?'':` · ${t('aperçu conservé', 'retained preview')}`}</caption><thead><tr className="border-b border-slate-700 text-slate-400"><th className="p-2">{t('Indice', 'Index')}</th><th className="p-2">xᵢ</th>{selected.kind==='linear'&&<><th className="p-2">wᵢ</th><th className="p-2">xᵢ × wᵢ</th></>}</tr></thead><tbody>{inspectedRows.map(row=><tr key={row.position} className="border-b border-slate-800 font-mono"><td className="p-2 text-slate-400">{row.sourceIndex}</td><td className="p-2">{format(row.input,locale)}</td>{selected.kind==='linear'&&<><td className="p-2">{format(row.weight,locale)}</td><td className="p-2 text-cyan-200">{format(row.product,locale)}</td></>}</tr>)}</tbody></table></div>{totalInputs!>INPUT_PAGE&&<div className="mt-2 flex flex-wrap items-center gap-2"><button className={button} disabled={offset===0} onClick={()=>setInputStart(Math.max(0,offset-INPUT_PAGE))}>{t('Entrées précédentes', 'Previous inputs')}</button><button className={button} disabled={offset+pageLength>=totalInputs!} onClick={()=>setInputStart(Math.min(totalInputs!-1,offset+INPUT_PAGE))}>{t('Entrées suivantes', 'Next inputs')}</button><label className="text-xs text-slate-400">{t('Première entrée affichée', 'First displayed input')}<input aria-label={t('Première entrée affichée', 'First displayed input')} type="number" min="0" max={totalInputs!-1} value={offset} className={`${field} ml-2 w-24`} onChange={event=>{const value=Number(event.target.value);if(Number.isSafeInteger(value)&&value>=0&&value<totalInputs!)setInputStart(value)}}/></label></div>}</>}
        {predicted&&!targeted&&!savedLayer?.weights&&!inferenceOnly&&selected.kind==='linear'&&<p className="mt-2 text-xs text-slate-500">{t('Cette prédiction conserve les activations, pas les poids.', 'This prediction retains activations, not weights.')}{onInspectNeuron&&` ${t('Le bouton ci-dessous peut les lire avec un nouveau calcul.', 'The button below can read them with a new computation.')}`}</p>}
      </>}
      {inferenceOnly&&selected.kind==='linear'&&<>
        {inspectionBusy&&<p role="status" className="mt-3 text-xs text-cyan-200">{t('Lecture des poids du neurone…','Reading neuron weights…')}</p>}
        {targeted&&!inspectionBusy&&<PredictionWeightMaps key={`${targeted.node_id}:${targeted.neuron_index}`} inspection={targeted} locale={locale}/>}
      </>}
      {onInspectNeuron&&<div className="mt-3 border-t border-slate-700 pt-3"><button className={`${button} border-cyan-700 text-cyan-100`} disabled={inspectionBusy||!count} onClick={()=>onInspectNeuron({nodeId:selected.id,neuronIndex,inputStart:offset})}>{inspectionBusy?t('Calcul du neurone…', 'Computing neuron…'):t('Calculer ce neurone', 'Compute this neuron')}</button><p className="mt-2 text-xs text-slate-500">{t('Ce bouton effectue un nouveau calcul en évaluation avec le modèle sauvegardé de cette tentative. Les poids ne sont pas modifiés ; ce résultat est distinct de la capture d’entraînement.', 'This button performs a new evaluation computation with this attempt’s saved model. Weights are not updated; this result is separate from the training capture.')}</p></div>}
    </div>}
  </section>
}
