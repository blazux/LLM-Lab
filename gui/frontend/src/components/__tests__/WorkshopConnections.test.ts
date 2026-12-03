import { describe, expect, it } from 'vitest'
import { connectionChannel } from '../AssemblyWorkshop'
import type { AssemblyGraph } from '../../types'

describe('Architecture connection meanings', () => {
  it('recognizes the bypass from the graph, including when the addition ports are swapped', () => {
    const graph: AssemblyGraph = { version: 1, nodes: [
      { id: 'x', kind: 'input_hidden' }, { id: 'norm', kind: 'rmsnorm' },
      { id: 'attn', kind: 'attention' }, { id: 'sum', kind: 'add' },
    ], edges: [
      { id: 'normalize', source: 'x', target: 'norm', targetHandle: 'in' },
      { id: 'attend', source: 'norm', target: 'attn', targetHandle: 'in' },
      { id: 'sublayer', source: 'attn', target: 'sum', targetHandle: 'a' },
      { id: 'bypass', source: 'x', target: 'sum', targetHandle: 'b' },
    ] }
    expect(connectionChannel(graph.edges[3], graph)).toBe('residual')
    expect(connectionChannel(graph.edges[2], graph)).toBe('addition')
    graph.edges[2].targetHandle = 'b'; graph.edges[3].targetHandle = 'a'
    expect(connectionChannel(graph.edges[3], graph)).toBe('residual')
    expect(connectionChannel(graph.edges[2], graph)).toBe('addition')
  })

  it('does not describe a parallel expert branch as a residual bypass', () => {
    const graph: AssemblyGraph = { version: 2, nodes: [
      { id: 'x', kind: 'input_hidden' }, { id: 'dense', kind: 'swiglu' },
      { id: 'experts', kind: 'moe' }, { id: 'combine', kind: 'add' },
    ], edges: [
      { id: 'dense-input', source: 'x', target: 'dense' },
      { id: 'expert-input', source: 'x', target: 'experts' },
      { id: 'dense-output', source: 'dense', target: 'combine', targetHandle: 'a' },
      { id: 'expert-output', source: 'experts', target: 'combine', targetHandle: 'b' },
    ] }
    expect(connectionChannel(graph.edges[2], graph)).toBe('addition')
    expect(connectionChannel(graph.edges[3], graph)).toBe('addition')
  })

  it('keeps n-gram injection distinct from a bypass', () => {
    const graph: AssemblyGraph = { version: 2, nodes: [
      { id: 'x', kind: 'input_hidden' }, { id: 'tokens', kind: 'input_tokens' },
      { id: 'ngram', kind: 'ngram' }, { id: 'sum', kind: 'add' },
    ], edges: [
      { id: 'lookup', source: 'tokens', target: 'ngram', targetHandle: 'tokens' },
      { id: 'main', source: 'x', target: 'sum', targetHandle: 'a' },
      { id: 'inject', source: 'ngram', target: 'sum', targetHandle: 'b' },
    ] }
    expect(connectionChannel(graph.edges[2], graph)).toBe('addition')
  })

  it('follows typed PLE, token and K/V boundaries', () => {
    const graph: AssemblyGraph = { version: 2, nodes: [
      { id: 'tokens', kind: 'input_tokens' }, { id: 'embedding', kind: 'embedding' },
      { id: 'ple', kind: 'input_ple' }, { id: 'inject', kind: 'ple_apply' },
      { id: 'kv', kind: 'input_kv' }, { id: 'kv-out', kind: 'output_kv' },
    ], edges: [
      { id: 'token-flow', source: 'tokens', target: 'embedding' },
      { id: 'ple-flow', source: 'ple', target: 'inject', targetHandle: 'ple' },
      { id: 'kv-flow', source: 'kv', target: 'kv-out', targetHandle: 'in' },
    ] }
    expect(graph.edges.map(edge => connectionChannel(edge, graph))).toEqual(['tokens', 'ple', 'kv'])
  })

  it('keeps a cyclic draft editable without inventing a residual relationship', () => {
    const graph: AssemblyGraph = { version: 1, nodes: [
      { id: 'one', kind: 'rmsnorm' }, { id: 'two', kind: 'rmsnorm' },
      { id: 'other', kind: 'swiglu' }, { id: 'sum', kind: 'add' },
    ], edges: [
      { id: 'cycle-a', source: 'one', target: 'two' },
      { id: 'cycle-b', source: 'two', target: 'one' },
      { id: 'a', source: 'two', target: 'sum', targetHandle: 'a' },
      { id: 'b', source: 'other', target: 'sum', targetHandle: 'b' },
    ] }
    expect(connectionChannel(graph.edges[2], graph)).toBe('addition')
  })
})
