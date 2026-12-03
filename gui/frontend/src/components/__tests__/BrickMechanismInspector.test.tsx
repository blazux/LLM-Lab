import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import BrickMechanismInspector from '../BrickMechanismInspector'
import { attentionExampleRow, type AttentionExampleSettings } from '../mechanisms/AttentionMechanism'
import { connectedPLEInjections } from '../mechanisms/PLEMechanism'
import { defaultTransformerConfig, type AssemblyGraph, type AssemblyNode } from '../../types'

const dense: AttentionExampleSettings = { window: 0, chunked: false, sparse: false, budget: 4, compression: 2 }
const config = defaultTransformerConfig()
const wire = (source: string, target: string, targetHandle = 'in') => ({ id: `${source}-${target}-${targetHandle}`, source, target, targetHandle })
const graphOf = (node: AssemblyNode): AssemblyGraph => ({ version: 2, nodes: [node], edges: [] })

beforeEach(() => vi.stubGlobal('fetch', vi.fn(() => { throw new Error('Illustrations must stay offline') })))
afterEach(() => {
  expect(fetch).not.toHaveBeenCalled()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('Attention mechanism illustrations', () => {
  it.each([
    ['mha', 4, 4, 'MHA · independent KV heads'],
    ['mqa', 4, 1, 'MQA · one shared KV head'],
    ['gqa', 4, 2, 'GQA · grouped KV heads'],
  ])('reflects %s head sharing without changing the graph', (mechanism, heads, kvHeads, title) => {
    const node: AssemblyNode = { id: 'attention', kind: 'attention', params: { mechanism, heads, ...(mechanism === 'gqa' ? { kv_heads: 2 } : {}) } }
    const graph = graphOf(node)
    const saved = JSON.stringify(graph)
    render(<BrickMechanismInspector node={node} graph={graph} config={config} />)
    expect(screen.getByText(title)).toBeTruthy()
    expect(screen.getByRole('img', { name: `${heads} query heads share ${kvHeads} key/value heads` })).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Illustration query head'), { target: { value: '3' } })
    const expected = mechanism === 'mha' ? 3 : mechanism === 'mqa' ? 0 : 1
    expect(screen.getByText(new RegExp(`Query head 3 uses KV head ${expected}`))).toBeTruthy()
    expect(JSON.stringify(graph)).toBe(saved)
  })

  it('never permits future keys, including the first position and sparse tails', () => {
    for (const settings of [dense, { ...dense, window: 3 }, { ...dense, sparse: true }]) {
      for (let q = 0; q < 12; q++) {
        const row = attentionExampleRow(q, 12, settings)
        expect(row.slice(q + 1).every(state => state === 'future')).toBe(true)
      }
    }
    expect(attentionExampleRow(0, 3, dense)).toEqual(['available', 'future', 'future'])
  })

  it('distinguishes sliding windows from Llama fixed chunks', () => {
    expect(attentionExampleRow(4, 6, { ...dense, window: 4 })).toEqual(['window', 'available', 'available', 'available', 'available', 'future'])
    expect(attentionExampleRow(4, 6, { ...dense, window: 4, chunked: true })).toEqual(['window', 'window', 'window', 'window', 'available', 'future'])
    expect(attentionExampleRow(2, 4, { ...dense, window: 1 })).toEqual(['window', 'window', 'available', 'future'])
  })

  it('keeps QSA complete groups and the incomplete tail separately', () => {
    const settings = { ...dense, sparse: true, budget: 4, compression: 2 }
    expect(attentionExampleRow(6, 8, settings)).toEqual(['selected', 'selected', 'selected', 'selected', 'skipped', 'skipped', 'tail', 'future'])
    expect(attentionExampleRow(6, 8, settings, true)).toEqual(['skipped', 'skipped', 'selected', 'selected', 'selected', 'selected', 'tail', 'future'])
    // A tail can take the read count above budget; it cannot expose a future key.
    expect(attentionExampleRow(6, 8, settings).filter(state => state === 'selected' || state === 'tail')).toHaveLength(5)
    expect(attentionExampleRow(1, 4, { ...settings, compression: 4, budget: 4 })).toEqual(['tail', 'tail', 'future', 'future'])
  })

  it('labels QSA rankings as examples and reads actual brick parameters', () => {
    const node: AssemblyNode = { id: 'qsa', kind: 'modern_attention', params: { family: 'qwen4', heads: 8, kv_heads: 2, head_dim: 16, budget: 4, compression: 2 } }
    const { container } = render(<BrickMechanismInspector node={node} graph={graphOf(node)} config={{ ...config, max_seq_len: 16 }} />)
    expect(screen.getByText('Illustration · no model measurements')).toBeTruthy()
    expect(screen.getByText(/Configured: 8 query heads · 2 KV heads · 16 values per head/)).toBeTruthy()
    expect(screen.getByText(/Configured QSA budget: 4 tokens · groups of 2/)).toBeTruthy()
    expect(screen.getByText(/explicit example, not indexer scores/)).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Illustration query position'), { target: { value: '6' } })
    expect(screen.getByRole('status').textContent).toContain('5 keys kept in this example')
    expect(container.querySelector('[data-query="6"][data-key="7"]')?.getAttribute('data-state')).toBe('future')
    fireEvent.change(screen.getByLabelText('Example indexer ranking'), { target: { value: 'newest' } })
    expect(container.querySelector('[data-query="6"][data-key="0"]')?.getAttribute('data-state')).toBe('skipped')
  })

  it('bounds the example by the configured context and distinguishes dense attention', () => {
    const node: AssemblyNode = { id: 'dense', kind: 'modern_attention', params: { family: 'llama4', heads: 4, kv_heads: 2, window: 2 } }
    render(<BrickMechanismInspector node={node} graph={graphOf(node)} config={{ ...config, max_seq_len: 3 }} />)
    expect(screen.getByLabelText('Illustration token count').getAttribute('max')).toBe('3')
    expect(screen.getByLabelText('Illustration query position').querySelectorAll('option')).toHaveLength(3)
    expect(screen.getByText(/Chunked window: 2 positions/)).toBeTruthy()
    expect(screen.queryByLabelText('Example indexer ranking')).toBeNull()
  })
})

function pleGraph(): AssemblyGraph {
  const body = (index: number): AssemblyGraph => ({ version: 2, nodes: [
    { id: 'ple_boundary', kind: 'input_ple' },
    { id: 'ple_injection', kind: 'ple_apply', label: 'Actual injection', params: { index } },
    { id: 'unwired', kind: 'ple_apply', label: 'Unwired injection', params: { index } },
  ], edges: [wire('ple_boundary', 'ple_injection', 'ple')] })
  return { version: 2, nodes: [
    { id: 'tokens', kind: 'tokens', label: 'Real token source' },
    { id: 'embedding', kind: 'embedding', label: 'Actual embedding' },
    { id: 'ple', kind: 'ple_embedding', params: { layers: 2, dim: 8, width: 32 } },
    { id: 'first', kind: 'repeat', label: 'First decoder', body: body(0) },
    { id: 'second', kind: 'repeat', label: 'Second decoder', body: body(1) },
    { id: 'unconnected', kind: 'repeat', label: 'Unconnected decoder', body: body(0) },
  ], edges: [wire('tokens', 'ple', 'tokens'), wire('embedding', 'ple'), wire('ple', 'first', 'ple'), wire('ple', 'second', 'ple')] }
}

describe('Connected per-layer embedding illustrations', () => {
  it('follows actual PLE wires and preserves paths for repeated internal IDs', () => {
    const graph = pleGraph()
    expect(connectedPLEInjections(graph, 'ple').map(destination => [destination.node.id, destination.childPath])).toEqual([
      ['ple_injection', ['first']], ['ple_injection', ['second']],
    ])
    const before = JSON.stringify(graph)
    const select = vi.fn()
    render(<BrickMechanismInspector node={graph.nodes[2]} graph={graph} config={config} onSelectNode={select} />)
    expect(screen.getByRole('button', { name: 'Inspect Real token source' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Inspect Actual embedding' })).toBeTruthy()
    expect(screen.queryByText('Unconnected decoder')).toBeNull()
    expect(screen.queryByText('Unwired injection')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Illustration PLE layer 2' }))
    fireEvent.click(screen.getByRole('button', { name: 'Inspect Second decoder / Actual injection' }))
    expect(select).toHaveBeenCalledWith('ple_injection', ['second'])
    expect(JSON.stringify(graph)).toBe(before)
  })

  it('does not invent sources or destinations for an unconnected PLE producer', () => {
    const node: AssemblyNode = { id: 'ple', kind: 'ple_embedding' }
    render(<BrickMechanismInspector node={node} graph={graphOf(node)} config={config} />)
    expect(screen.getAllByText('Not connected')).toHaveLength(2)
    expect(screen.getByText('No PLE injection is connected to this output.')).toBeTruthy()
  })

  it('explains the configured injection index and GELU gate', () => {
    const node: AssemblyNode = { id: 'apply', kind: 'ple_apply', params: { index: 2, dim: 8, width: 32 } }
    render(<BrickMechanismInspector node={node} graph={graphOf(node)} config={config} />)
    expect(screen.getByText('Inject layer 3 · packed index 2')).toBeTruthy()
    expect(screen.getAllByText(/p\[2\]/)).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: 'Form gate' }))
    expect(screen.getByRole('status').textContent).toContain('not a sigmoid gate bounded between zero and one')
  })
})

describe('Gated DeltaNet illustrations', () => {
  it('uses manual, bounded token progression and the real convolution size', () => {
    vi.useFakeTimers()
    const node: AssemblyNode = { id: 'delta', kind: 'gated_deltanet', params: { key_heads: 2, value_heads: 4, key_dim: 8, value_dim: 16, conv_kernel: 2 } }
    const { container } = render(<BrickMechanismInspector node={node} graph={graphOf(node)} config={config} />)
    expect((screen.getByRole('button', { name: 'Previous illustration token' }) as HTMLButtonElement).disabled).toBe(true)
    act(() => vi.advanceTimersByTime(60_000))
    expect(screen.getByText('Example position 0')).toBeTruthy()
    expect(screen.getByText(/Each value head carries a memory matrix of 8 × 16 values/)).toBeTruthy()
    for (let i = 0; i < 3; i++) fireEvent.click(screen.getByRole('button', { name: 'Next illustration token' }))
    expect(screen.getByText('Example position 3')).toBeTruthy()
    expect(container.querySelector('[data-position="1"]')?.getAttribute('data-convolution-visible')).toBe('false')
    expect(container.querySelector('[data-position="2"]')?.getAttribute('data-convolution-visible')).toBe('true')
    expect(container.querySelector('[data-position="4"]')?.getAttribute('data-convolution-visible')).toBe('false')
    fireEvent.click(screen.getByRole('button', { name: '3. Correct memory' }))
    expect(screen.getByRole('status').textContent).toContain('write a gated correction')
    for (let i = 0; i < 8; i++) fireEvent.click(screen.getByRole('button', { name: 'Next illustration token' }))
    expect(screen.getByText('Example position 5')).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Next illustration token' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.getByText(/colours identify operations, not measured values/)).toBeTruthy()
  })

  it('leaves unrelated bricks to their existing inspector', () => {
    const node: AssemblyNode = { id: 'head', kind: 'head' }
    const { container } = render(<BrickMechanismInspector node={node} graph={graphOf(node)} config={config} />)
    expect(container.childElementCount).toBe(0)
  })
})
