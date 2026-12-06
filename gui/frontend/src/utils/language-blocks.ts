import type { LanguageGraph, LanguageNode } from '../services/education'
import { studyMechanisms } from '../components/MechanismOverview'

/** Adds an explicit, independently parameterized copy of the first recognized pre-norm block. */
export function duplicateTransformerBlock(graph: LanguageGraph, shareKV = false): LanguageGraph {
  const nodes = new Map(graph.nodes.map(node => [node.id, node]))
  const fail = () => new Error('Un bloc transformer complet est nécessaire : normalisation, attention, résidu, normalisation, FFN, résidu. Les connexions doivent être non ambiguës.')
  if (nodes.size !== graph.nodes.length) throw fail()
  const incoming = (id: string, port = 'input') => {
    const edges = graph.edges.filter(edge => edge.target === id && (edge.targetHandle || 'input') === port)
    return edges.length === 1 ? nodes.get(edges[0].source) : undefined
  }
  const norm = (node?: LanguageNode) => !!node && ['layer_norm', 'rms_norm'].includes(node.kind)
  const ancestors = (id: string, seen = new Set<string>()): Set<string> => {
    if (seen.has(id)) return seen
    seen.add(id)
    graph.edges.filter(edge => edge.target === id).forEach(edge => ancestors(edge.source, seen))
    return seen
  }
  const after = (node: LanguageNode): LanguageNode | undefined => {
    const seen = new Set<string>()
    while (!seen.has(node.id)) {
      seen.add(node.id)
      const edges = graph.edges.filter(edge => edge.source === node.id)
      if (edges.length !== 1) return undefined
      const next = nodes.get(edges[0].target)
      if (next?.kind !== 'dropout') return next
      if (incoming(next.id)?.id !== node.id) return undefined
      node = next
    }
  }
  for (const ffn of studyMechanisms(graph).filter(group => group.kind !== 'attention')) {
    const members = new Set(ffn.nodeIds)
    const roots = [...new Set(graph.edges.filter(edge => members.has(edge.target) && !members.has(edge.source)).map(edge => edge.source))]
    const ffnNorm = roots.length === 1 ? nodes.get(roots[0]) : undefined
    if (!norm(ffnNorm)) continue
    const y = incoming(ffnNorm!.id), down = nodes.get(ffn.nodeIds[ffn.nodeIds.length - 1])!
    const z = after(down)
    if (y?.kind !== 'add' || z?.kind !== 'add') continue
    if (!incoming(z.id, 'a') || !incoming(z.id, 'b') || graph.edges.filter(edge => edge.target === z.id).length !== 2) continue
    if (![incoming(z.id, 'a'), incoming(z.id, 'b')].some(node => node?.id === y.id)) continue
    for (const residualPort of ['a', 'b']) {
      const x = incoming(y.id, residualPort), attention = incoming(y.id, residualPort === 'a' ? 'b' : 'a')
      if (!x || !attention) continue
      const before = ancestors(x.id), attentionAncestors = ancestors(attention.id)
      const block = new Set([...ancestors(z.id)].filter(id => !before.has(id)))
      const mixes = graph.nodes.filter(node => block.has(node.id) && attentionAncestors.has(node.id) && node.kind === 'attention_mix')
      const attentionNorms = graph.nodes.filter(node => block.has(node.id) && attentionAncestors.has(node.id) && norm(node) && incoming(node.id)?.id === x.id)
      if (mixes.length !== 1 || attentionNorms.length !== 1 || !ffn.nodeIds.every(id => block.has(id))) continue
      const mix = mixes[0], attentionNorm = attentionNorms[0]
      let scores = incoming(mix.id, 'weights')
      const visited = new Set<string>()
      while (scores && ['softmax', 'causal_mask'].includes(scores.kind) && !visited.has(scores.id)) { visited.add(scores.id); scores = incoming(scores.id) }
      if (scores?.kind !== 'attention_scores' || ![...visited].some(id => nodes.get(id)?.kind === 'softmax')) continue
      const q = incoming(scores.id, 'q'), k = incoming(scores.id, 'k'), v = incoming(mix.id, 'v')
      if (!q || !k || !v || !ancestors(q.id).has(attentionNorm.id)) continue
      if (!shareKV && (!ancestors(k.id).has(attentionNorm.id) || !ancestors(v.id).has(attentionNorm.id))) continue
      const copied = new Set(block)
      if (shareKV) {
        const shared = new Set([...ancestors(k.id), ...ancestors(v.id)]), query = ancestors(q.id)
        for (const id of shared) if (!query.has(id) && id !== attentionNorm.id) copied.delete(id)
      }
      if (!copied.has(z.id) || !copied.has(y.id) || !copied.has(ffnNorm!.id)) continue
      if (graph.edges.some(edge => copied.has(edge.target) && !copied.has(edge.source) && edge.source !== x.id && !(shareKV && block.has(edge.source)))) continue
      const suffix = globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`
      const ids = new Map([...copied].map(id => [id, `${id}-copy-${suffix}`]))
      if ([...ids.values()].some(id => nodes.has(id))) throw fail()
      const clones = graph.nodes.filter(node => copied.has(node.id)).map(node => ({ ...node, id: ids.get(node.id)!, params: { ...node.params }, position: { x: (node.position?.x || 0) + 60, y: (node.position?.y || 0) + 400 } }))
      const clonedEdges = graph.edges.filter(edge => copied.has(edge.target)).map(edge => ({ ...edge, target: ids.get(edge.target)!, source: shareKV && (edge.target === scores!.id && edge.targetHandle === 'k' || edge.target === mix.id && edge.targetHandle === 'v') ? edge.source : edge.source === x.id ? z.id : ids.get(edge.source) || edge.source }))
      const edges = graph.edges.map(edge => edge.source === z.id && !block.has(edge.target) ? { ...edge, source: ids.get(z.id)! } : edge)
      return { nodes: [...graph.nodes, ...clones], edges: [...edges, ...clonedEdges] }
    }
  }
  throw fail()
}
