import { describe, expect, it } from 'vitest'
import { buildLayerStackProjection, describeLayerMembers } from '../layer-stacks'
import type { AssemblyGraph, AssemblyNode } from '../../types'

const link = (source: string, target: string, targetHandle = 'in', sourceHandle = 'out') => ({ id: `${source}:${sourceHandle}>${target}:${targetHandle}`, source, target, targetHandle, sourceHandle })
function body(mixer: 'gated_deltanet' | 'modern_attention', index: number): AssemblyGraph {
  return { version: 2, nodes: [
    { id: 'entry', kind: 'input_hidden' },
    { id: 'mixer', kind: mixer, params: mixer === 'modern_attention' ? { family: 'qwen4', budget: 32 + index } : { family: 'qwen35' } },
    { id: 'ffn', kind: 'swiglu', params: { activation: index % 2 ? 'swiglu' : 'gelu' } },
    { id: 'exit', kind: 'output_hidden' },
  ], edges: [link('entry', 'mixer'), link('mixer', 'ffn'), link('ffn', 'exit')] }
}
function chain(size: number): AssemblyGraph {
  const layers: AssemblyNode[] = Array.from({ length: size }, (_, i) => ({ id: `layer_${i}`, kind: 'repeat', label: `Layer ${i + 1}`,
    params: { count: 1 }, position: { x: 160, y: (size - i) * 190 }, body: body(i % 4 === 3 ? 'modern_attention' : 'gated_deltanet', i) }))
  return { version: 2, nodes: [
    { id: 'tokens', kind: 'tokens', position: { x: 160, y: (size + 2) * 190 } },
    { id: 'embedding', kind: 'embedding', position: { x: 160, y: (size + 1) * 190 } },
    ...layers, { id: 'head', kind: 'head', position: { x: 160, y: 0 } },
  ], edges: [link('tokens', 'embedding'), link('embedding', 'layer_0'), ...layers.slice(1).map((node, i) => link(`layer_${i}`, node.id)), link(`layer_${size - 1}`, 'head')] }
}
function gemmaChain(size = 8): AssemblyGraph {
  const graph = chain(size)
  graph.nodes.splice(2, 0, { id: 'ple_table', kind: 'ple_embedding', params: { layers: size, dim: 16 } })
  graph.edges.push(link('embedding', 'ple_table'), link('tokens', 'ple_table', 'tokens'))
  for (let i = 0; i < size; i++) {
    const node = graph.nodes.find(node => node.id === `layer_${i}`)!
    node.body = { version: 2, nodes: [
      { id: 'entry', kind: 'input_hidden' }, { id: 'ple', kind: 'input_ple' },
      { id: 'attention', kind: 'modern_attention', params: { family: 'gemma4', kv_shared: i >= 2, window: i % 2 ? 0 : 128 } },
      { id: 'inject', kind: 'ple_apply', params: { index: i } },
      { id: 'exit', kind: 'output_hidden' }, { id: 'kv_out', kind: 'output_kv' },
    ], edges: [link('entry', 'attention'), link('attention', 'inject'), link('ple', 'inject', 'ple'), link('inject', 'exit'), link('attention', 'kv_out', 'in', 'kv')] }
    graph.edges.push(link('ple_table', node.id, 'ple'))
    if (i >= 2) {
      node.body.nodes.push({ id: 'kv_in', kind: 'input_kv' })
      node.body.edges.push(link('kv_in', 'attention', 'kv'))
      graph.edges.push(link(`layer_${i % 2}`, node.id, 'kv', 'kv'))
    }
  }
  return graph
}
function freeze<T>(value: T): T {
  if (value && typeof value === 'object') { Object.values(value).forEach(freeze); Object.freeze(value) }
  return value
}

describe('Pure layer-stack projection', () => {
  it('compacts all 128 heterogeneous layers together by their real main-flow order', () => {
    const graph = chain(128), before = structuredClone(graph)
    graph.nodes.reverse(); graph.edges.reverse()
    const result = buildLayerStackProjection(graph), stack = result.stacks[0]
    expect(result.stacks).toHaveLength(1)
    expect(stack.memberIds).toEqual(Array.from({ length: 128 }, (_, i) => `layer_${i}`))
    expect(stack.memberCount).toBe(128); expect(stack.layerCount).toBe(128)
    expect(stack.variants).toContainEqual({ label: 'Gated DeltaNet', count: 96 })
    expect(stack.variants).toContainEqual({ label: 'QSA sparse attention', count: 32 })
    expect(stack.variants).toContainEqual({ label: 'GELU FFN', count: 64 })
    expect(stack.variants).toContainEqual({ label: 'SwiGLU FFN', count: 64 })
    expect(result.nodes).toHaveLength(4)
    expect(result.nodes.filter(node => node.type === 'stack')).toHaveLength(1)
    expect(Math.max(...result.nodes.map(node => node.position.y))).toBeLessThan(1000)
    expect(buildLayerStackProjection(before).stacks[0].id).toBe(stack.id)
  })

  it('preserves original edges behind compact PLE broadcasts and internal KV sharing', () => {
    const graph = gemmaChain(), result = buildLayerStackProjection(graph), stack = result.stacks[0]
    expect(result.nodes).toHaveLength(5)
    const ple = result.edges.find(edge => edge.source === 'ple_table' && edge.target === stack.id)!
    expect(ple.channel).toBe('ple'); expect(ple.count).toBe(8); expect(ple.targetHandle).toBe('ple')
    expect(ple.originalEdges.map(edge => edge.target)).toEqual(Array.from({ length: 8 }, (_, i) => `layer_${i}`))
    expect(stack.internalChannels).toMatchObject({ hidden: 7, kv: 6 })
    const retained = [...result.edges.flatMap(edge => edge.originalEdges.map(edge => edge.id)), ...stack.internalEdgeIds]
    expect(retained.sort()).toEqual(graph.edges.map(edge => edge.id).sort())
    expect(result.edges.find(edge => edge.target === 'head')?.source).toBe(stack.id)
    expect(graph.edges.some(edge => edge.source === stack.id || edge.target === stack.id)).toBe(false)
  })

  it('keeps external KV sources distinct and does not swallow their original ports', () => {
    const graph = gemmaChain()
    graph.nodes.push({ id: 'external_kv', kind: 'modern_attention', params: { family: 'gemma4' } })
    graph.edges.push(link('embedding', 'external_kv'))
    graph.edges = graph.edges.filter(edge => !(edge.source === 'layer_0' && edge.target === 'layer_4' && edge.targetHandle === 'kv'))
    graph.edges.push(link('external_kv', 'layer_4', 'kv', 'kv'))
    const result = buildLayerStackProjection(graph), stack = result.stacks[0]
    const wire = result.edges.find(edge => edge.source === 'external_kv')!
    expect(wire).toMatchObject({ target: stack.id, sourceHandle: 'kv', targetHandle: 'kv', channel: 'kv', count: 1 })
    expect(wire.originalEdges[0]).toMatchObject({ source: 'external_kv', target: 'layer_4', sourceHandle: 'kv', targetHandle: 'kv' })
  })

  it('counts actual repeated copies and preserves each member’s layer label', () => {
    const graph = chain(4), repetitions = [2, 3, 1, 4]
    graph.nodes.filter(node => node.kind === 'repeat').forEach((node, i) => { node.params!.count = repetitions[i] })
    const stack = buildLayerStackProjection(graph).stacks[0]
    expect(stack.memberCount).toBe(4); expect(stack.layerCount).toBe(10)
    expect(stack.memberLabels).toEqual(['Layer 1', 'Layer 2', 'Layer 3', 'Layer 4'])
    expect(describeLayerMembers(graph.nodes.filter(node => node.kind === 'repeat')).variants).toContainEqual({ label: 'QSA sparse attention', count: 4 })
  })

  it('never mutates model nodes, nested bodies, edges or original positions', () => {
    const graph = freeze(gemmaChain()), before = JSON.stringify(graph)
    const result = buildLayerStackProjection(graph)
    result.nodes[0].position.y = -99
    const native = result.nodes.find(node => node.type === 'node' && node.id === 'embedding')!
    if (native.type === 'node') native.node.params = { width: 123 }
    result.edges[0].originalEdges[0].target = 'presentation-only'
    expect(JSON.stringify(graph)).toBe(before)
  })

  it('explicitly expands a stack to the native nodes and coordinates', () => {
    const graph = chain(128), first = buildLayerStackProjection(graph)
    const expanded = buildLayerStackProjection(graph, { expandedStackIds: [first.stacks[0].id] })
    expect(expanded.nodes).toHaveLength(graph.nodes.length)
    expect(expanded.nodes.every(node => node.type === 'node')).toBe(true)
    expect(Object.keys(expanded.stackByMember)).toHaveLength(0)
    expect(expanded.edges.map(edge => edge.originalEdges[0])).toEqual(graph.edges)
    expanded.nodes.forEach(node => expect(node.position).toEqual(graph.nodes.find(original => original.id === node.id)!.position))
  })

  it('does not hide a fork in the main flow inside a stack', () => {
    const graph = chain(8)
    graph.nodes.push({ id: 'branch', kind: 'rmsnorm' }, { id: 'sum', kind: 'add' })
    graph.edges = graph.edges.filter(edge => edge.target !== 'head')
    graph.edges.push(link('layer_3', 'branch'), link('branch', 'sum', 'b'), link('layer_7', 'sum', 'a'), link('sum', 'head'))
    const result = buildLayerStackProjection(graph)
    expect(result.stackByMember.layer_3).toBeUndefined()
    expect(result.nodes.some(node => node.id === 'branch')).toBe(true)
    expect(result.edges.flatMap(edge => edge.originalEdges).some(edge => edge.source === 'layer_3' && edge.target === 'branch')).toBe(true)
  })

  it('refuses a contraction when an auxiliary path leaves and re-enters the same group', () => {
    const graph = gemmaChain()
    graph.nodes.push({ id: 'outside', kind: 'modern_attention', params: { family: 'gemma4', kv_shared: true } })
    graph.edges = graph.edges.filter(edge => !(edge.source === 'layer_0' && edge.target === 'layer_4' && edge.targetHandle === 'kv'))
    graph.edges.push(link('embedding', 'outside'), link('layer_1', 'outside', 'kv', 'kv'), link('outside', 'layer_4', 'kv', 'kv'))
    const result = buildLayerStackProjection(graph)
    expect(result.stacks).toHaveLength(0)
    expect(result.nodes).toHaveLength(graph.nodes.length)
  })

  it.each(['cycle', 'missing node', 'duplicate input', 'orphan', 'incomplete body', 'invalid count'] as const)('leaves a %s draft unfolded', defect => {
    const graph = chain(8)
    if (defect === 'cycle') graph.edges.push(link('layer_7', 'layer_0', 'kv', 'kv'))
    if (defect === 'missing node') graph.edges.push(link('missing', 'layer_0', 'kv'))
    if (defect === 'duplicate input') graph.edges.push({ ...link('embedding', 'layer_1'), id: 'ambiguous' })
    if (defect === 'orphan') graph.nodes.push({ id: 'unused', kind: 'rmsnorm' })
    if (defect === 'incomplete body') delete graph.nodes.find(node => node.id === 'layer_2')!.body
    if (defect === 'invalid count') graph.nodes.find(node => node.id === 'layer_2')!.params!.count = 0
    const result = buildLayerStackProjection(graph)
    expect(result.stacks).toHaveLength(0)
    expect(result.nodes).toHaveLength(graph.nodes.length)
    expect(result.edges.flatMap(edge => edge.originalEdges)).toEqual(graph.edges)
  })

  it('does not group short chains or depend on array order, labels or positions', () => {
    expect(buildLayerStackProjection(chain(3), { minSize: 1 }).stacks).toHaveLength(0)
    expect(buildLayerStackProjection(chain(4), { minSize: 5 }).stacks).toHaveLength(0)
    const graph = chain(4)
    graph.nodes.reverse(); graph.nodes.forEach(node => { node.label = 'Same label'; node.position = { x: 0, y: 0 } })
    expect(buildLayerStackProjection(graph).stacks[0].memberIds).toEqual(['layer_0', 'layer_1', 'layer_2', 'layer_3'])
  })

  it('avoids a synthetic ID collision even in a draft with an existing UI-looking ID', () => {
    const graph = chain(4), collision = 'ui:layer-stack:layer_0:layer_3'
    graph.nodes.find(node => node.id === 'embedding')!.id = collision
    graph.edges.forEach(edge => { if (edge.source === 'embedding') edge.source = collision; if (edge.target === 'embedding') edge.target = collision })
    const result = buildLayerStackProjection(graph)
    expect(result.stacks[0].id).toBe(`${collision}:1`)
    expect(new Set(result.nodes.map(node => node.id)).size).toBe(result.nodes.length)
  })

  it('leaves room above and below the taller projected stack card', () => {
    const result = buildLayerStackProjection(chain(128)), stack = result.nodes.find(node => node.type === 'stack')!
    const input = result.nodes.find(node => node.id === 'embedding')!, output = result.nodes.find(node => node.id === 'head')!
    expect(input.position.y - stack.position.y).toBeGreaterThanOrEqual(305)
    expect(stack.position.y - output.position.y).toBeGreaterThanOrEqual(190)
  })

  it('keeps the existing upward fallback for a short draft without saved coordinates', () => {
    const graph = chain(3)
    graph.nodes.forEach(node => { delete node.position })
    const result = buildLayerStackProjection(graph)
    expect(result.nodes.find(node => node.id === 'tokens')!.position.y).toBeGreaterThan(result.nodes.find(node => node.id === 'head')!.position.y)
    expect(graph.nodes.every(node => node.position === undefined)).toBe(true)
  })
})
