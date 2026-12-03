import type { AssemblyGraph, AssemblyNode } from '../types'

type AssemblyEdge = AssemblyGraph['edges'][number]
export type StackChannel = 'hidden' | 'tokens' | 'ple' | 'kv' | 'state' | 'addition'
export interface LayerVariant { label: string; count: number }
export interface LayerStack {
  id: string
  memberIds: string[]
  memberLabels: string[]
  memberCount: number
  layerCount: number
  variants: LayerVariant[]
  position: { x: number; y: number }
  internalEdgeIds: string[]
  internalChannels: Record<StackChannel, number>
}
export type ProjectedLayerNode =
  | { type: 'node'; id: string; node: AssemblyNode; position: { x: number; y: number } }
  | { type: 'stack'; id: string; stack: LayerStack; position: { x: number; y: number } }
export interface ProjectedLayerEdge {
  id: string
  source: string
  target: string
  sourceHandle?: string
  targetHandle?: string
  originalEdges: AssemblyEdge[]
  channel: StackChannel
  count: number
}
export interface LayerStackProjection {
  nodes: ProjectedLayerNode[]
  edges: ProjectedLayerEdge[]
  stacks: LayerStack[]
  stackByMember: Record<string, string>
}
export interface LayerStackOptions { minSize?: number; expandedStackIds?: readonly string[] }

const count = (node: AssemblyNode) => Number(node.params?.count ?? 1)
const channelCounts = (): Record<StackChannel, number> => ({ hidden: 0, tokens: 0, ple: 0, kv: 0, state: 0, addition: 0 })
const position = (node: AssemblyNode, index: number, total = 1) => node.position ? { ...node.position } : { x: 160, y: (total - 1 - index) * 190 }
const mainEdge = (edge: AssemblyEdge) => (!edge.sourceHandle || edge.sourceHandle === 'out') && (!edge.targetHandle || edge.targetHandle === 'in')

/** Count operations in the real layer bodies, including repeated copies. */
export function describeLayerMembers(members: readonly AssemblyNode[]): { layerCount: number; variants: LayerVariant[] } {
  const variants = new Map<string, number>()
  const add = (label: string, copies: number) => variants.set(label, (variants.get(label) ?? 0) + copies)
  const visit = (node: AssemblyNode, copies: number) => {
    const p = node.params ?? {}
    if (node.kind === 'repeat') {
      node.body?.nodes.forEach(child => visit(child, copies * count(node)))
    } else if (node.kind === 'gated_deltanet') add('Gated DeltaNet', copies)
    else if (node.kind === 'modern_attention') {
      add(p.family === 'qwen4' ? 'QSA sparse attention' : p.window ? p.family === 'llama4' ? 'Chunked attention' : 'Local attention'
        : p.family === 'qwen35' || !p.family ? 'Gated attention' : p.position === 'none' ? 'NoPE attention' : 'Global attention', copies)
    } else if (node.kind === 'attention') add(`${String(p.mechanism ?? 'gqa').toUpperCase()}${p.window ? ' local' : ''} attention`, copies)
    else if (node.kind === 'swiglu') {
      const activation = String(p.activation ?? 'swiglu')
      const title = ({ swiglu: 'SwiGLU', geglu: 'GeGLU', geglu_tanh: 'GeGLU (tanh)', reglu: 'ReGLU', gelu: 'GELU', relu: 'ReLU', relu2: 'ReLU²', silu: 'SiLU', leaky_relu: 'Leaky ReLU' } as Record<string, string>)[activation] || activation
      add(`${title} FFN`, copies)
    } else if (node.kind === 'moe') add('Mixture of experts', copies)
    else if (node.kind === 'ple_apply') add('PLE injection', copies)
    else if (node.kind === 'ngram') add('N-gram embeddings', copies)
  }
  members.forEach(member => visit(member, 1))
  return { layerCount: members.reduce((total, member) => total + (member.kind === 'repeat' ? count(member) : 1), 0),
    variants: Array.from(variants, ([label, total]) => ({ label, count: total })) }
}

interface StructuralPlan { order: string[]; outgoing: Map<string, AssemblyEdge[]>; incoming: Map<string, AssemblyEdge[]> }

// This is only a structural guard for the view, not model validation. Numeric
// settings and tensor/port types remain the compute server's responsibility.
function structuralPlan(graph: AssemblyGraph, depth = 0): StructuralPlan | null {
  if (depth > 4 || !Array.isArray(graph.nodes) || !Array.isArray(graph.edges) || !graph.nodes.length) return null
  const ids = new Set(graph.nodes.map(node => node.id))
  if (ids.size !== graph.nodes.length) return null
  const sources = graph.nodes.filter(node => node.kind === 'tokens' || node.kind === 'input_hidden')
  const destinations = graph.nodes.filter(node => node.kind === 'head' || node.kind === 'output_hidden')
  if (sources.length !== 1 || destinations.length !== 1) return null
  const outgoing = new Map<string, AssemblyEdge[]>(), incoming = new Map<string, AssemblyEdge[]>()
  ids.forEach(id => { outgoing.set(id, []); incoming.set(id, []) })
  const occupied = new Set<string>(), edgeIds = new Set<string>()
  for (const edge of graph.edges) {
    if (!ids.has(edge.source) || !ids.has(edge.target) || edgeIds.has(edge.id)) return null
    const port = JSON.stringify([edge.target, edge.targetHandle || 'in'])
    if (occupied.has(port)) return null
    occupied.add(port); edgeIds.add(edge.id)
    outgoing.get(edge.source)!.push(edge); incoming.get(edge.target)!.push(edge)
  }
  const remaining = new Map(Array.from(incoming, ([id, edges]) => [id, edges.length]))
  const queue = graph.nodes.filter(node => !remaining.get(node.id)).map(node => node.id), order: string[] = []
  for (let index = 0; index < queue.length; index++) {
    const id = queue[index]; order.push(id)
    for (const edge of outgoing.get(id)!) {
      const degree = remaining.get(edge.target)! - 1; remaining.set(edge.target, degree)
      if (!degree) queue.push(edge.target)
    }
  }
  if (order.length !== ids.size) return null
  const used = new Set<string>(), pending = [...destinations.map(node => node.id), ...graph.nodes.filter(node => node.kind === 'output_kv').map(node => node.id)]
  while (pending.length) {
    const id = pending.pop()!
    if (used.has(id)) continue
    used.add(id); incoming.get(id)!.forEach(edge => pending.push(edge.source))
  }
  if (used.size !== ids.size) return null
  for (const node of graph.nodes) {
    if (node.kind !== 'repeat') continue
    if (!Number.isInteger(count(node)) || count(node) < 1 || count(node) > 64 || !node.body || !structuralPlan(node.body, depth + 1)) return null
  }
  return { order, outgoing, incoming }
}

function edgeChannel(edge: AssemblyEdge, nodes: Map<string, AssemblyNode>): StackChannel {
  const source = nodes.get(edge.source), target = nodes.get(edge.target)
  if (edge.targetHandle === 'ple' || source?.kind === 'ple_embedding' || source?.kind === 'input_ple') return 'ple'
  if (edge.targetHandle === 'kv' || edge.sourceHandle === 'kv' || source?.kind === 'input_kv' || target?.kind === 'output_kv') return 'kv'
  if (['state', 'gate'].includes(edge.targetHandle || '') || edge.sourceHandle === 'state') return 'state'
  if (edge.targetHandle === 'tokens' || source?.kind === 'tokens' || source?.kind === 'input_tokens') return 'tokens'
  if (target?.kind === 'add') return 'addition'
  return 'hidden'
}

function uniqueId(base: string, occupied: Set<string>): string {
  let id = base, suffix = 1
  while (occupied.has(id)) id = `${base}:${suffix++}`
  occupied.add(id)
  return id
}

function convex(members: Set<string>, plan: StructuralPlan): boolean {
  const pending: string[] = [], visited = new Set<string>()
  members.forEach(id => plan.outgoing.get(id)!.forEach(edge => { if (!members.has(edge.target)) pending.push(edge.target) }))
  while (pending.length) {
    const id = pending.pop()!
    if (members.has(id)) return false
    if (visited.has(id)) continue
    visited.add(id)
    plan.outgoing.get(id)!.forEach(edge => pending.push(edge.target))
  }
  return true
}

/** Pure UI projection. No projected node or position belongs in model config. */
export function buildLayerStackProjection(graph: AssemblyGraph, options: LayerStackOptions = {}): LayerStackProjection {
  const index = new Map(graph.nodes.map(node => [node.id, node]))
  const plan = structuralPlan(graph), stacks: LayerStack[] = []
  const minimum = Number.isFinite(options.minSize) ? Math.max(4, Math.floor(options.minSize!)) : 4
  if (plan) {
    const eligible = new Set(graph.nodes.filter(node => node.kind === 'repeat' &&
      plan.incoming.get(node.id)!.filter(mainEdge).length === 1 && plan.outgoing.get(node.id)!.filter(mainEdge).length === 1).map(node => node.id))
    const next = new Map<string, string>(), previous = new Map<string, string>()
    eligible.forEach(id => {
      const target = plan.outgoing.get(id)!.find(mainEdge)!.target
      if (eligible.has(target)) { next.set(id, target); previous.set(target, id) }
    })
    const occupied = new Set(index.keys())
    for (const first of plan.order) {
      if (!eligible.has(first) || previous.has(first)) continue
      const memberIds: string[] = []
      let current: string | undefined = first
      while (current) { memberIds.push(current); current = next.get(current) }
      if (memberIds.length < minimum || !convex(new Set(memberIds), plan)) continue
      const members = memberIds.map(id => index.get(id)!)
      const internal = graph.edges.filter(edge => memberIds.includes(edge.source) && memberIds.includes(edge.target))
      const internalChannels = channelCounts()
      internal.forEach(edge => { internalChannels[edgeChannel(edge, index)]++ })
      stacks.push({ id: uniqueId(`ui:layer-stack:${encodeURIComponent(first)}:${encodeURIComponent(memberIds[memberIds.length - 1])}`, occupied),
        memberIds, memberLabels: members.map((node, i) => node.label || `Layer ${i + 1}`), memberCount: members.length,
        ...describeLayerMembers(members), position: position(members[0], 0), internalEdgeIds: internal.map(edge => edge.id), internalChannels })
    }
  }
  const expanded = new Set(options.expandedStackIds ?? []), stackByMember: Record<string, string> = Object.create(null)
  const active = stacks.filter(stack => !expanded.has(stack.id))
  active.forEach(stack => stack.memberIds.forEach(id => { stackByMember[id] = stack.id }))
  const stackIndex = new Map(active.map(stack => [stack.id, stack]))
  const nodes: ProjectedLayerNode[] = [], emitted = new Set<string>()
  graph.nodes.forEach((node, i) => {
    const stackId = stackByMember[node.id]
    if (!stackId) nodes.push({ type: 'node', id: node.id, node: structuredClone(node), position: position(node, i, graph.nodes.length) })
    else if (!emitted.has(stackId)) { emitted.add(stackId); const stack = stackIndex.get(stackId)!; nodes.push({ type: 'stack', id: stackId, stack, position: { ...stack.position } }) }
  })
  const edges: ProjectedLayerEdge[] = [], edgeIndex = new Map<string, ProjectedLayerEdge>()
  const edgeIds = new Set(graph.edges.map(edge => edge.id))
  for (const edge of graph.edges) {
    const source = stackByMember[edge.source] || edge.source, target = stackByMember[edge.target] || edge.target
    if (source === target && stackIndex.has(source)) continue
    const channel = edgeChannel(edge, index), rewritten = source !== edge.source || target !== edge.target
    const key = JSON.stringify([source, target, edge.sourceHandle || 'out', edge.targetHandle || 'in', channel])
    const existing = active.length ? edgeIndex.get(key) : undefined
    if (existing) { existing.originalEdges.push({ ...edge }); existing.count++; continue }
    const projected: ProjectedLayerEdge = { id: rewritten ? uniqueId(`ui:stack-edge:${encodeURIComponent(key)}`, edgeIds) : edge.id,
      source, target, sourceHandle: edge.sourceHandle, targetHandle: edge.targetHandle,
      originalEdges: [{ ...edge }], channel, count: 1 }
    edges.push(projected); edgeIndex.set(key, projected)
  }
  // Re-layout every displayed node only when a stack is active. Keeping the
  // old 128-layer coordinates for other nodes would defeat compaction.
  if (active.length) {
    const incoming = new Map(nodes.map(node => [node.id, [] as string[]]))
    const outgoing = new Map(nodes.map(node => [node.id, [] as string[]]))
    edges.forEach(edge => { incoming.get(edge.target)!.push(edge.source); outgoing.get(edge.source)!.push(edge.target) })
    const degrees = new Map(Array.from(incoming, ([id, parents]) => [id, parents.length]))
    const pending = nodes.filter(node => !degrees.get(node.id)).map(node => node.id), levels = new Map<string, number>()
    for (let i = 0; i < pending.length; i++) {
      const id = pending[i]; levels.set(id, Math.max(-1, ...incoming.get(id)!.map(parent => levels.get(parent)!)) + 1)
      outgoing.get(id)!.forEach(target => { degrees.set(target, degrees.get(target)! - 1); if (!degrees.get(target)) pending.push(target) })
    }
    const maximum = Math.max(0, ...levels.values()), columns = new Map<number, number>()
    const heights = new Map<number, number>(), rows = new Map<number, number>()
    nodes.forEach(node => { const level = levels.get(node.id)!; heights.set(level, Math.max(heights.get(level) ?? 0, node.type === 'stack' ? 260 : 145)) })
    let y = 0
    for (let level = maximum; level >= 0; level--) { rows.set(level, y); y += (heights.get(level) ?? 145) + 45 }
    nodes.forEach(node => {
      const level = levels.get(node.id)!, column = columns.get(level) ?? 0; columns.set(level, column + 1)
      node.position = { x: 160 + column * 320, y: rows.get(level)! }
      if (node.type === 'stack') node.stack.position = { ...node.position }
    })
  }
  return { nodes, edges, stacks, stackByMember }
}
