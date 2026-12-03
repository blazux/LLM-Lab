import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import LayerStackInspector from '../LayerStackInspector'
import { defaultTransformerConfig, type AssemblyGraph, type AssemblyNode } from '../../types'

const config = { ...defaultTransformerConfig(), d_model: 64 }

function fixture(count = 128) {
  const members: AssemblyNode[] = Array.from({ length: count }, (_, index): AssemblyNode => ({ id: `decoder_${index}`, kind: 'repeat', label: index === 63 ? 'Memory bridge' : `Layer ${index + 1}`, params: { count: 1, width: 64 }, body: { version: 2, nodes: [
    index % 4 === 3 ? { id: 'mixer', kind: 'modern_attention', params: { family: 'qwen4', budget: 8 + index, compression: 4 } }
      : { id: 'mixer', kind: 'gated_deltanet', params: { conv_kernel: 2 + index % 5 } },
    { id: 'ffn', kind: 'swiglu', params: { hidden: 128 + index, activation: index % 2 ? 'gelu' : 'swiglu' } },
  ], edges: [] } }))
  const edges: AssemblyGraph['edges'] = members.slice(1).map((node, index) => ({ id: `flow_${index}`, source: members[index].id, target: node.id, targetHandle: 'in' }))
  edges.push({ id: 'entry', source: 'embedding', target: members[0].id, targetHandle: 'in' },
    { id: 'exit', source: members[members.length - 1].id, target: 'head', targetHandle: 'in' })
  const graph: AssemblyGraph = { version: 2, nodes: [{ id: 'embedding', kind: 'embedding', label: 'Real embedding' }, ...members,
    { id: 'ple', kind: 'ple_embedding', label: 'Actual PLE source' }, { id: 'external_kv', kind: 'repeat', label: 'Earlier KV layer' }, { id: 'head', kind: 'head' }], edges }
  return { members, graph }
}
function show(data = fixture()) {
  const callbacks = { onOpenLayer: vi.fn(), onSelectLayer: vi.fn(), onExpand: vi.fn() }
  const view = render(<LayerStackInspector {...data} config={config} {...callbacks} />)
  return { ...data, ...callbacks, ...view }
}
const layerList = () => within(screen.getByRole('region', { name: 'Stack layer list' }))

beforeEach(() => vi.stubGlobal('fetch', vi.fn(() => { throw new Error('Stack inspection must not call the API') })))
afterEach(() => { expect(fetch).not.toHaveBeenCalled(); vi.unstubAllGlobals() })

describe('Layer stack inspection', () => {
  it('paginates 128 existing layers in pages of twelve and chooses the last exact ID', () => {
    const { onOpenLayer } = show()
    expect(layerList().getAllByRole('button', { name: /^Inspect layer/ })).toHaveLength(12)
    expect(screen.getByRole('status').textContent).toBe('Showing 1–12 of 128 layers')
    fireEvent.click(screen.getByRole('button', { name: 'Next layers page' }))
    expect(screen.getByRole('status').textContent).toBe('Showing 13–24 of 128 layers')
    expect(layerList().getByRole('button', { name: 'Inspect layer 13: Layer 13' })).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Choose stack layer'), { target: { value: 'decoder_127' } })
    expect(screen.getByRole('status').textContent).toBe('Showing 121–128 of 128 layers')
    expect(layerList().getAllByRole('button', { name: /^Inspect layer/ })).toHaveLength(8)
    expect((screen.getByRole('button', { name: 'Next layers page' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Open layer' }))
    expect(onOpenLayer).toHaveBeenCalledWith('decoder_127')
  })

  it('finds ordinal layer64 under a custom label and keeps navigation actions distinct', () => {
    const { onOpenLayer, onSelectLayer, onExpand } = show()
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: 'layer64' } })
    expect(screen.getByRole('status').textContent).toBe('Showing 1–1 of 1 matching layers')
    expect(layerList().getByRole('button', { name: 'Inspect layer 64: Memory bridge' })).toBeTruthy()
    expect(onOpenLayer).not.toHaveBeenCalled()
    expect(onSelectLayer).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Layer settings' }))
    expect(onSelectLayer).toHaveBeenCalledWith('decoder_63')
    expect(onExpand).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Open layer' }))
    expect(onOpenLayer).toHaveBeenCalledWith('decoder_63')
    fireEvent.click(screen.getByRole('button', { name: 'Expand stack' }))
    expect(onExpand).toHaveBeenCalledOnce()
  })

  it.each(['Layer64', 'Layer 64', 'layer#64'])('treats %s as an exact ordinal rather than a PLE slice number', search => {
    const data = fixture()
    for (const index of [63, 127]) data.members[index].body!.nodes.push({ id: 'ple_injection', kind: 'ple_apply', params: { index: 63 } })
    const { onOpenLayer } = show(data)
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: search } })
    expect(layerList().getAllByRole('button', { name: /^Inspect layer/ })).toHaveLength(1)
    expect(layerList().getByRole('button', { name: 'Inspect layer 64: Memory bridge' })).toBeTruthy()
    expect(screen.getByRole('status').textContent).toBe('Showing 1–1 of 1 matching layers')
    fireEvent.click(screen.getByRole('button', { name: 'Open layer' }))
    expect(onOpenLayer).toHaveBeenCalledWith('decoder_63')
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: 'PLE Gated' } })
    expect(layerList().getAllByRole('button', { name: /^Inspect layer/ })).toHaveLength(2)
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: 'Layer129' } })
    expect(layerList().queryAllByRole('button', { name: /^Inspect layer/ })).toHaveLength(0)
  })

  it('derives the hybrid distribution and searches actual mechanisms', () => {
    show()
    expect(screen.getByText('GDN: 96')).toBeTruthy()
    expect(screen.getByText('QSA: 32')).toBeTruthy()
    expect(screen.getByText('96 × Gated DeltaNet')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: 'qsa' } })
    expect(screen.getByRole('status').textContent).toBe('Showing 1–12 of 32 matching layers')
    expect(layerList().getByRole('button', { name: 'Inspect layer 4: Layer 4' })).toBeTruthy()
    expect(layerList().queryByRole('button', { name: 'Inspect layer 1: Layer 1' })).toBeNull()
  })

  it('uses actual PLE/KV wires and retains boundary source labels', () => {
    const data = fixture()
    for (let index = 0; index < data.members.length; index += 2) data.graph.edges.push({ id: `ple_${index}`, source: 'ple', target: data.members[index].id, targetHandle: 'ple' })
    data.graph.edges.push({ id: 'kv_inside', source: 'decoder_0', sourceHandle: 'kv', target: 'decoder_1', targetHandle: 'kv' },
      { id: 'kv_boundary', source: 'external_kv', sourceHandle: 'kv', target: 'decoder_5', targetHandle: 'kv' })
    show(data)
    expect(screen.getByText('PLE input connected').nextElementSibling?.textContent).toBe('64 / 128 blocks')
    expect(screen.getByText('KV reuse input connected').nextElementSibling?.textContent).toBe('2 / 128 blocks')
    expect(screen.getByText('KV wires inside stack').nextElementSibling?.textContent).toBe('1')
    expect(screen.getByText('Actual PLE source.out → ple · 64 blocks')).toBeTruthy()
    expect(screen.getByText('Earlier KV layer.kv → kv · 1 block')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Choose stack layer'), { target: { value: 'decoder_1' } })
    expect(screen.getByText('Layer 1.kv → Layer 2.kv')).toBeTruthy()
  })

  it('does not infer a PLE connection from injection nodes or names', () => {
    const data = fixture(4)
    data.members[0].body!.nodes.push({ id: 'not_connected', kind: 'ple_apply', label: 'PLE everywhere' })
    show(data)
    expect(screen.getByText('PLE input connected').nextElementSibling?.textContent).toBe('0 / 4 blocks')
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: 'layer1' } })
    expect(layerList().getByRole('button', { name: 'Inspect layer 1: Layer 1' }).textContent).not.toContain(' · PLE')
  })

  it('preserves per-layer settings and graph data through every view control', () => {
    const data = fixture()
    const before = JSON.stringify(data)
    const { onOpenLayer } = show(data)
    fireEvent.change(screen.getByLabelText('Choose stack layer'), { target: { value: 'decoder_63' } })
    expect(screen.getByText(/budget 71 · compression ×4/)).toBeTruthy()
    expect(screen.getByText('64 → 191 → 64 · two projections')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Open layer' }))
    expect(onOpenLayer).toHaveBeenCalledWith('decoder_63')
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: 'no such layer' } })
    expect(screen.getByRole('status').textContent).toContain('No matching layers')
    expect(screen.queryByRole('button', { name: 'Open layer' })).toBeNull()
    fireEvent.change(screen.getByLabelText('Search stack layers'), { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Next layers page' }))
    fireEvent.click(screen.getByRole('button', { name: 'Previous layers page' }))
    fireEvent.click(layerList().getByRole('button', { name: 'Inspect layer 2: Layer 2' }))
    expect(screen.getByText('64 → 129 → 64 · two projections')).toBeTruthy()
    expect(JSON.stringify(data)).toBe(before)
  })

  it('keeps an existing repeat count in a single entry without inventing layer IDs', () => {
    const data = fixture(2)
    data.members[0].params!.count = 3
    const { onOpenLayer } = show(data)
    expect(screen.getByText('2 layer blocks')).toBeTruthy()
    expect(layerList().getAllByRole('button', { name: /^Inspect layer/ })).toHaveLength(2)
    expect(screen.getByLabelText('Choose stack layer').querySelectorAll('option')).toHaveLength(2)
    expect(screen.getByText('This block executes 3 independent repetitions of its body.')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Open layer' }))
    expect(onOpenLayer).toHaveBeenCalledWith('decoder_0')
  })

  it('keeps the supplied member order rather than sorting IDs or labels', () => {
    const data = fixture(4)
    data.members.reverse()
    show(data)
    const choices = screen.getByLabelText('Choose stack layer').querySelectorAll('option')
    expect(Array.from(choices, option => option.value)).toEqual(['decoder_3', 'decoder_2', 'decoder_1', 'decoder_0'])
  })

  it('uses a nested block’s own width when describing its operations', () => {
    const data = fixture(4)
    data.members[0].body!.nodes.push({ id: 'inner', kind: 'repeat', label: 'Narrow branch', params: { width: 32 }, body: {
      version: 2, nodes: [{ id: 'ffn', kind: 'swiglu', params: { hidden: 96, activation: 'gelu' } }], edges: [],
    } })
    show(data)
    expect(screen.getByText('32 → 96 → 32 · two projections')).toBeTruthy()
    expect(screen.getByText('Inside Narrow branch')).toBeTruthy()
  })
})
