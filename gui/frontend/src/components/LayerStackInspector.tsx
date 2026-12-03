import { useWorkshopText } from "../content/workshop-locale"
import { useMemo, useState } from 'react'
import type { AssemblyGraph, AssemblyNode, ModelConfig } from '../types'
import { describeBrick } from '../content/workshop-bricks'
import { describeLayerMembers } from '../utils/layer-stacks'
import { control, nodeLabel, numberParam, smallButton } from './mechanisms/shared'

export interface LayerStackInspectorProps {
  members: AssemblyNode[]
  graph: AssemblyGraph
  config: ModelConfig
  onOpenLayer: (id: string) => void
  onSelectLayer: (id: string) => void
  onExpand: () => void
}

const PAGE_SIZE = 12
type Mixer = 'QSA' | 'GDN' | 'Local attention' | 'Global attention' | 'Mixed' | 'Other'
const COLORS: Record<Mixer, string> = { QSA: '#e879f9', GDN: '#2dd4bf', 'Local attention': '#fbbf24', 'Global attention': '#38bdf8', Mixed: '#a78bfa', Other: '#475569' }

interface BodyNode { node: AssemblyNode; path: string[]; width: number }
function bodyNodes(graph: AssemblyGraph | undefined, width: number, path: string[] = []): BodyNode[] {
  if (!graph || path.length > 4) return []
  return graph.nodes.flatMap(node => node.kind === 'repeat' && node.body
    ? bodyNodes(node.body, numberParam(node, 'width', width), [...path, nodeLabel(node)]) : [{ node, path, width }])
}
function mixerKind(node: AssemblyNode): Mixer | undefined {
  if (node.kind === 'gated_deltanet') return 'GDN'
  if (node.kind === 'modern_attention' && node.params?.family === 'qwen4') return 'QSA'
  if (node.kind === 'attention' || node.kind === 'modern_attention') return numberParam(node, 'window', 0) > 0 ? 'Local attention' : 'Global attention'
  return undefined
}
function layerName(node: AssemblyNode, ordinal: number): string {
  return node.label?.trim() || `Layer ${ordinal}`
}
function sourcePort(edge: AssemblyGraph['edges'][number]) { return edge.sourceHandle ?? 'out' }
function targetPort(edge: AssemblyGraph['edges'][number]) { return edge.targetHandle ?? 'in' }
function matchesLayer(record: { ordinal: number; search: string }, value: string): boolean {
  const search = value.trim().toLocaleLowerCase('en-US')
  const ordinal = /^(?:layer|couche)\s*#?\s*(\d+)$/i.exec(search)
  return ordinal ? record.ordinal === Number(ordinal[1]) : !search || record.search.includes(search)
}

export default function LayerStackInspector({ members, graph, config, onOpenLayer, onSelectLayer, onExpand }: LayerStackInspectorProps) {
  const wt = useWorkshopText()
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)
  const [selectedId, setSelectedId] = useState(members[0]?.id ?? '')
  const records = useMemo(() => members.map((node, index) => {
    const contents = bodyNodes(node.body, numberParam(node, 'width', config.d_model))
    const mixers = Array.from(new Set(contents.map(item => mixerKind(item.node)).filter((kind): kind is Mixer => !!kind)))
    const primary: Mixer = mixers.length > 1 ? 'Mixed' : mixers[0] ?? 'Other'
    const descriptions = contents.filter(item => ['attention', 'modern_attention', 'gated_deltanet', 'swiglu', 'moe', 'ple_apply'].includes(item.node.kind))
      .map(item => { const description = describeBrick(item.node, { ...config, d_model: item.width }); return { ...item, description: { ...description, title: wt(description.title), subtitle: wt(description.subtitle) } } })
    const ple = graph.edges.filter(edge => edge.target === node.id && targetPort(edge) === 'ple')
    const kv = graph.edges.filter(edge => edge.target === node.id && targetPort(edge) === 'kv')
    const tags = [...mixers, ...(contents.some(item => item.node.kind === 'swiglu') ? ['FFN'] : []), ...(contents.some(item => item.node.kind === 'moe') ? ['MoE'] : []), ...(ple.length ? ['PLE'] : []), ...(kv.length ? ['KV reuse'] : [])]
    const label = wt(layerName(node, index + 1))
    return { node, ordinal: index + 1, label, primary, contents, descriptions, tags,
      search: `${label} ${node.id} Layer ${index + 1} layer${index + 1} ${tags.join(' ')} ${descriptions.map(item => `${wt(item.description.title)} ${wt(item.description.subtitle)}`).join(' ')}`.toLocaleLowerCase('en-US') }
  }), [members, graph, config, wt])
  const search = query.trim().toLocaleLowerCase('en-US')
  const filtered = records.filter(record => matchesLayer(record, search))
  const selected = filtered.find(record => record.node.id === selectedId) ?? filtered[0]
  const maxPage = Math.max(0, Math.ceil(filtered.length / PAGE_SIZE) - 1)
  const currentPage = Math.min(page, maxPage)
  const start = currentPage * PAGE_SIZE
  const pageRecords = filtered.slice(start, start + PAGE_SIZE)
  const memberIds = new Set(members.map(node => node.id))
  const mechanisms = describeLayerMembers(members)
  const internal = graph.edges.filter(edge => memberIds.has(edge.source) && memberIds.has(edge.target))
  const incoming = graph.edges.filter(edge => !memberIds.has(edge.source) && memberIds.has(edge.target))
  const outgoing = graph.edges.filter(edge => memberIds.has(edge.source) && !memberIds.has(edge.target))
  const pleLayers = new Set(graph.edges.filter(edge => memberIds.has(edge.target) && targetPort(edge) === 'ple').map(edge => edge.target)).size
  const kvLayers = new Set(graph.edges.filter(edge => memberIds.has(edge.target) && targetPort(edge) === 'kv').map(edge => edge.target)).size
  const kvInternal = internal.filter(edge => sourcePort(edge) === 'kv' && targetPort(edge) === 'kv').length
  const totals = records.reduce((counts, record) => {
    counts[record.primary] = (counts[record.primary] ?? 0) + 1
    return counts
  }, {} as Partial<Record<Mixer, number>>)
  const linkedName = (id: string) => {
    const node = graph.nodes.find(node => node.id === id)
    const record = records.find(record => record.node.id === id)
    return record?.label ?? (node ? nodeLabel(node) : id)
  }
  function focus(id: string) {
    setSelectedId(id)
  }
  function choose(id: string) {
    setQuery('')
    setPage(Math.floor(records.findIndex(record => record.node.id === id) / PAGE_SIZE))
    focus(id)
  }
  function changeSearch(value: string) {
    setQuery(value); setPage(0)
    const first = records.find(record => matchesLayer(record, value))
    if (first) focus(first.node.id)
  }
  function changePage(next: number) {
    setPage(next)
    const first = filtered[next * PAGE_SIZE]
    if (first) focus(first.node.id)
  }
  function boundaryGroups(edges: AssemblyGraph['edges'], direction: 'in' | 'out') {
    const groups = new Map<string, { label: string; layers: Set<string> }>()
    for (const edge of edges) {
      const externalId = direction === 'in' ? edge.source : edge.target
      const label = direction === 'in' ? `${linkedName(externalId)}.${sourcePort(edge)} → ${targetPort(edge)}` : `${sourcePort(edge)} → ${linkedName(externalId)}.${targetPort(edge)}`
      const key = JSON.stringify([externalId, sourcePort(edge), targetPort(edge)])
      if (!groups.has(key)) groups.set(key, { label, layers: new Set() })
      groups.get(key)!.layers.add(direction === 'in' ? edge.target : edge.source)
    }
    return Array.from(groups.values())
  }
  const selectedEdges = selected ? graph.edges.filter(edge => edge.source === selected.node.id || edge.target === selected.node.id) : []

  return <section aria-label={wt("Layer stack inspector")} className="min-w-0 space-y-4 text-xs leading-5 text-slate-300">
    <header><p className="text-[10px] font-medium uppercase tracking-wider text-violet-300">{wt("Grouped canvas view")}</p><h2 className="mt-1 text-base font-semibold text-slate-100">{members.length}{wt(" layer ")}{wt(members.length === 1 ? 'block' : 'blocks')}</h2><p className="mt-2 text-[11px] text-slate-400">{wt("Open any layer to inspect its own graph and settings.")}</p></header>
    <div><h3 className="text-[11px] font-medium text-slate-200">{wt("Actual layer order")}</h3><svg viewBox="0 0 320 43" role="img" aria-label={wt("Actual sequence of layer mechanisms")} className="mt-2 w-full"><rect width="320" height="26" rx="4" fill="#0f172a" />{records.map((record, index) => <rect key={record.node.id} data-layer-id={record.node.id} x={index * 320 / Math.max(1, records.length)} y="1" width={Math.max(.5, 320 / Math.max(1, records.length) - .7)} height="24" fill={COLORS[record.primary]} stroke={selected?.node.id === record.node.id ? '#f8fafc' : 'none'} strokeWidth="1.5"><title>{record.ordinal}. {wt(record.label)}: {record.tags.join(', ') || 'Other operations'}</title></rect>)}<text x="1" y="40" fill="#94a3b8" fontSize="9">1</text><text x="319" y="40" textAnchor="end" fill="#94a3b8" fontSize="9">{members.length}</text></svg><ul className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-slate-400">{Object.entries(totals).map(([kind, count]) => <li key={wt(kind)} className="flex items-center gap-1"><span className="h-2 w-2 rounded-sm" style={{ backgroundColor: COLORS[kind as Mixer] }} />{wt(kind)}: {count}</li>)}</ul><p className="mt-2 text-[10px] text-slate-500">{wt("Each coloured position is an existing layer block in flow order. Mixed means its body contains more than one mixer type.")}</p></div>
    <details className="rounded-lg border border-slate-800 p-3"><summary className="cursor-pointer text-[11px] text-sky-200">{wt("Operations in these layers")}</summary><ul className="mt-2 space-y-1 text-[11px] text-slate-400">{mechanisms.variants.map(variant => <li key={wt(variant.label)}>{variant.count} × {wt(variant.label)}</li>)}</ul>{mechanisms.layerCount !== members.length && <p className="mt-2 text-[10px] text-slate-500">{mechanisms.layerCount}{wt(" execution copies across ")}{members.length}{wt(" blocks. Repeated bodies remain one entry in the layer list.")}</p>}</details>
    <div className="rounded-lg border border-slate-800 p-3"><h3 className="font-medium text-slate-200">{wt("Stack connections")}</h3><dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]"><dt className="text-slate-500">{wt("PLE input connected")}</dt><dd>{pleLayers} / {members.length}{wt(" blocks")}</dd><dt className="text-slate-500">{wt("KV reuse input connected")}</dt><dd>{kvLayers} / {members.length}{wt(" blocks")}</dd><dt className="text-slate-500">{wt("KV wires inside stack")}</dt><dd>{kvInternal}</dd><dt className="text-slate-500">{wt("All internal wires")}</dt><dd>{internal.length}</dd></dl><details className="mt-3"><summary className="cursor-pointer text-sky-200">{wt("Boundary connections · ")}{incoming.length}{wt(" in / ")}{outgoing.length}{wt(" out")}</summary><div className="mt-2 space-y-2 text-[10px] text-slate-400">{boundaryGroups(incoming, 'in').map((group, index) => <p key={`in-${index}`} className="break-words">{group.label} · {group.layers.size} {wt(group.layers.size === 1 ? 'block' : 'blocks')}</p>)}{boundaryGroups(outgoing, 'out').map((group, index) => <p key={`out-${index}`} className="break-words">{group.label} · {group.layers.size} {wt(group.layers.size === 1 ? 'block' : 'blocks')}</p>)}{!incoming.length && !outgoing.length && <p>{wt("No boundary wires are connected.")}</p>}</div></details></div>
    <label className="block text-slate-400">{wt("Find a layer")}<input aria-label={wt("Search stack layers")} type="search" value={query} onChange={event => changeSearch(event.target.value)} placeholder={wt("Layer 64, QSA, PLE, a name…")} className={control} /></label>
    <label className="block text-slate-400">{wt("Go to a layer")}<select aria-label={wt("Choose stack layer")} className={control} value={selected?.node.id ?? ''} onChange={event => choose(event.target.value)}>{!selected && <option value="">{wt("No matching layer")}</option>}{records.map(record => <option key={record.node.id} value={record.node.id}>{record.ordinal}. {wt(record.label)}</option>)}</select></label>
    {selected && <section aria-label={wt("Selected stack layer")} className="space-y-3 rounded-xl border border-violet-400/30 bg-violet-500/5 p-3"><div><h3 className="break-words font-semibold text-violet-200">{wt(selected.label)}</h3><p className="mt-1 break-all font-mono text-[10px] text-slate-500">{wt("Block ")}{selected.ordinal} · {selected.node.id}</p>{numberParam(selected.node, 'count', 1) !== 1 && <p className="mt-1 text-[11px] text-amber-200">{wt("This block executes ")}{numberParam(selected.node, 'count', 1)}{wt(" independent repetitions of its body.")}</p>}</div><div className="flex flex-wrap gap-2"><button className={smallButton + ' border-sky-600 text-sky-200'} disabled={!selected.node.body} onClick={() => onOpenLayer(selected.node.id)}>{wt("Open layer")}</button><button className={smallButton} onClick={() => onSelectLayer(selected.node.id)}>{wt("Layer settings")}</button></div>
      {selected.descriptions.length > 0 && <ul className="space-y-2">{selected.descriptions.map(item => <li key={JSON.stringify([item.path, item.node.id])} className="text-[11px]"><p style={{ color: item.description.color }}>{item.node.label || item.description.title}</p><p className="text-[10px] text-slate-400">{wt(item.description.subtitle)}</p>{item.path.length > 0 && <p className="text-[10px] text-slate-500">{wt("Inside ")}{item.path.join(' / ')}</p>}</li>)}</ul>}
      <details><summary className="cursor-pointer text-[11px] text-sky-200">{wt("This layer’s wires · ")}{selectedEdges.length}</summary><ul className="mt-2 space-y-1 text-[10px] text-slate-400">{selectedEdges.map(edge => <li key={edge.id} className="break-words">{linkedName(edge.source)}.{sourcePort(edge)} → {linkedName(edge.target)}.{targetPort(edge)}</li>)}</ul></details>
    </section>}
    <section aria-label={wt("Stack layer list")}><p role="status" className="mb-2 text-[10px] text-slate-400">{filtered.length ? wt(`Showing ${start + 1}–${Math.min(start + PAGE_SIZE, filtered.length)} of ${filtered.length}${search ? ' matching' : ''} layers`) : wt('No matching layers. Try a layer number, name or mechanism.')}</p><ol className="space-y-1">{pageRecords.map(record => <li key={record.node.id}><button aria-label={`${wt('Inspect layer')} ${record.ordinal}: ${wt(record.label)}`} aria-pressed={selected?.node.id === record.node.id} onClick={() => focus(record.node.id)} className={`w-full rounded-lg border px-2.5 py-2 text-left ${selected?.node.id === record.node.id ? 'border-violet-400/50 bg-violet-500/10' : 'border-slate-800 hover:border-slate-600'}`}><span className="block truncate text-[11px] text-slate-200">{record.ordinal}. {wt(record.label)}</span><span className="mt-0.5 block text-[10px] text-slate-500">{wt(record.tags.join(' · ') || 'Open to inspect its operations')}</span></button></li>)}</ol><div className="mt-3 flex items-center justify-between gap-2"><button className={smallButton} aria-label={wt("Previous layers page")} disabled={currentPage === 0} onClick={() => changePage(currentPage - 1)}>{wt("← Previous")}</button><span className="text-[10px] text-slate-500">{wt("Page ")}{currentPage + 1} / {maxPage + 1}</span><button className={smallButton} aria-label={wt("Next layers page")} disabled={currentPage === maxPage} onClick={() => changePage(currentPage + 1)}>{wt("Next →")}</button></div></section>
    <button className={smallButton + ' w-full'} onClick={onExpand}>{wt("Expand stack")}</button><p className="text-[10px] text-slate-500">{wt("Expand stack reveals these same blocks and their wires on the canvas.")}</p>
  </section>
}
