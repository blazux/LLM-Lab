import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import AssemblyWorkshop from '../AssemblyWorkshop'
import { ProjectProvider, useProjects } from '../../context/ProjectContext'
import { getProjectTestStore } from '../../test-setup'
import { buildPretrainPayload } from '../../services/api'
import { defaultTrainingConfig, defaultTransformerConfig, type AssemblyGraph, type AssemblyNode, type ModelConfig, type Project } from '../../types'

const layerId = (number: number) => `layer_${String(number).padStart(3, '0')}`
const layerLabel = (number: number) => `Layer ${number} · ${['shared-KV', 'KV producer', 'recurrent', 'sparse'][number % 4]}`
function makeStackGraph(): AssemblyGraph {
  const nodes: AssemblyNode[] = [
    { id: 'tokens', kind: 'tokens', position: { x: 160, y: 25000 } },
    { id: 'embedding', kind: 'embedding', position: { x: 160, y: 24800 } },
    ...(['lower', 'upper'] as const).map((half, index): AssemblyNode => ({ id: `ple_${half}`, kind: 'ple_embedding',
      params: { width: 64, dim: 8, layers: 64 }, position: { x: 500 + index * 300, y: 24500 - index * 12000 } })),
  ]
  const edges: AssemblyGraph['edges'] = [
    { id: 'tokens_embedding', source: 'tokens', target: 'embedding', targetHandle: 'in' },
    ...['lower', 'upper'].flatMap(half => [
      { id: `embedding_${half}`, source: 'embedding', target: `ple_${half}`, targetHandle: 'in' },
      { id: `tokens_${half}`, source: 'tokens', target: `ple_${half}`, targetHandle: 'tokens' },
    ]),
  ]
  for (let number = 1; number <= 128; number++) {
    const shared = number % 4 === 0, producer = number % 4 === 1, recurrent = number % 4 === 2
    const kind = recurrent ? 'gated_deltanet' : 'modern_attention'
    const params: NonNullable<AssemblyNode['params']> = recurrent
      ? { family: 'qwen35', width: 64, key_heads: 2, value_heads: 4, key_dim: 16, value_dim: 16, conv_kernel: 4 }
      : { family: producer || shared ? 'gemma4' : 'qwen4', width: 64, heads: 4, kv_heads: 1, head_dim: 16,
        rotary_fraction: 1, kv_shared: shared, window: 0, budget: 4, compression: 2, index_dim: 16 }
    const body: AssemblyGraph = { version: 2, nodes: [
      { id: 'hidden_input', kind: 'input_hidden', position: { x: 100, y: 700 } },
      { id: 'ple_input', kind: 'input_ple', params: { width: 512 }, position: { x: 400, y: 700 } },
      ...(shared ? [{ id: 'kv_input', kind: 'input_kv' as const, params: { width: 16 }, position: { x: 650, y: 700 } }] : []),
      { id: 'injection', kind: 'ple_apply', params: { width: 64, dim: 8, index: (number - 1) % 64 }, position: { x: 100, y: 550 } },
      { id: 'norm', kind: 'rmsnorm', position: { x: 100, y: 400 } },
      { id: 'mixer', kind, label: `Mixer in layer ${number}`, params, position: { x: 100, y: 250 } },
      { id: 'residual', kind: 'add', position: { x: 100, y: 100 } },
      { id: 'hidden_output', kind: 'output_hidden', position: { x: 100, y: -50 } },
      ...(producer ? [{ id: 'kv_output', kind: 'output_kv' as const, position: { x: 400, y: 100 } }] : []),
    ], edges: [
      { id: 'input_injection', source: 'hidden_input', target: 'injection', targetHandle: 'in' },
      { id: 'ple_injection', source: 'ple_input', target: 'injection', targetHandle: 'ple' },
      { id: 'injection_norm', source: 'injection', target: 'norm', targetHandle: 'in' },
      { id: 'norm_mixer', source: 'norm', target: 'mixer', targetHandle: 'in' },
      { id: 'mixer_add', source: 'mixer', target: 'residual', targetHandle: 'a' },
      { id: 'bypass', source: 'injection', target: 'residual', targetHandle: 'b' },
      { id: 'add_output', source: 'residual', target: 'hidden_output', targetHandle: 'in' },
      ...(shared ? [{ id: 'shared_kv', source: 'kv_input', target: 'mixer', targetHandle: 'kv' }] : []),
      ...(producer ? [{ id: 'export_kv', source: 'mixer', sourceHandle: 'kv', target: 'kv_output', targetHandle: 'in' }] : []),
    ] }
    nodes.push({ id: layerId(number), kind: 'repeat', label: layerLabel(number), params: { count: 1 }, body,
      position: { x: 160, y: (129 - number) * 190 } })
    edges.push({ id: `main_${number}`, source: number === 1 ? 'embedding' : layerId(number - 1), target: layerId(number), targetHandle: 'in' },
      { id: `ple_${number}`, source: number <= 64 ? 'ple_lower' : 'ple_upper', target: layerId(number), targetHandle: 'ple' })
    if (shared) edges.push({ id: `kv_${number}`, source: layerId(number - 3), sourceHandle: 'kv', target: layerId(number), targetHandle: 'kv' })
  }
  nodes.push({ id: 'head', kind: 'head', position: { x: 160, y: 0 } })
  edges.push({ id: 'last_head', source: layerId(128), target: 'head', targetHandle: 'in' })
  return { version: 2, nodes, edges }
}

let current: ModelConfig
let graph: AssemblyGraph
let calls: { method: string; url: string }[]
function Host() {
  const { loaded, getProject, updateProject } = useProjects()
  const project = getProject('stack-project')
  if (!loaded || !project) return <p>Loading stack fixture</p>
  current = project.modelConfig
  return <div data-testid="stack-workshop"><AssemblyWorkshop config={current} onChange={modelConfig => updateProject(project.id, { modelConfig })} /></div>
}
async function openProject() {
  const view = render(<ProjectProvider><Host /></ProjectProvider>)
  await screen.findByTestId('stack-workshop')
  await waitFor(() => expect(document.querySelector('.react-flow__node[data-id^="ui:layer-stack:"]')).toBeTruthy())
  return view
}
async function stackInspector() {
  await waitFor(() => expect(document.querySelector('.react-flow__node[data-id^="ui:layer-stack:"]')).toBeTruthy())
  fireEvent.click(document.querySelector('.react-flow__node[data-id^="ui:layer-stack:"]')!)
  return screen.findByRole('region', { name: 'Layer stack inspector' })
}
async function openLayer(number: number) {
  const inspector = await stackInspector()
  fireEvent.change(within(inspector).getByLabelText('Search stack layers'), { target: { value: `Layer ${number}` } })
  const list = within(inspector).getByRole('region', { name: 'Stack layer list' })
  expect(within(list).getAllByRole('button', { name: /^Inspect layer / })).toHaveLength(1)
  expect(within(list).getByRole('button', { name: `Inspect layer ${number}: ${layerLabel(number)}` })).toBeTruthy()
  expect((within(inspector).getByLabelText('Choose stack layer') as HTMLSelectElement).value).toBe(layerId(number))
  fireEvent.click(within(inspector).getByRole('button', { name: 'Open layer' }))
  await waitFor(() => expect(document.querySelector('.react-flow__node[data-id="mixer"]')).toBeTruthy())
  expect(screen.getByRole('button', { name: layerLabel(number) })).toBeTruthy()
}
function noComputeCalls() {
  expect(calls.every(call => (call.method === 'GET' && call.url === '/api/assembly/template') ||
    (call.method === 'POST' && call.url === '/api/assembly/inspect'))).toBe(true)
}
beforeEach(() => {
  localStorage.clear(); graph = makeStackGraph(); calls = []
  const project: Project = { id: 'stack-project', name: 'Synthetic 128-layer stack', type: 'pretrain', revision: 1,
    createdAt: '2026-11-28T14:00:00Z', updatedAt: '2026-11-28T14:00:00Z', currentStep: 0,
    modelConfig: { ...defaultTransformerConfig(), d_model: 64, n_layers: 128, n_heads: 4, n_kv_heads: 1,
      vocab_size: 128, max_seq_len: 64, assembly: graph }, trainingConfig: defaultTrainingConfig() }
  getProjectTestStore().records.set(project.id, project)
  vi.stubGlobal('fetch', vi.fn(async (input: string | URL | Request, options?: RequestInit) => {
    const url = String(input), method = options?.method ?? 'GET'
    calls.push({ method, url })
    if (url === '/api/assembly/template' && method === 'GET') return { ok: true, json: async () => ({ assembly: structuredClone(graph) }) }
    if (url === '/api/assembly/inspect' && method === 'POST') return { ok: true, json: async () => ({ valid: true, parameters: 0, fingerprint: 'mock-only', expanded_bricks: 128 }) }
    throw new Error('Stack tests must not execute a model or call a real API')
  }))
})

describe('128-layer presentation over the native model graph', () => {
  it('starts compact and opens layers 64 and 128 without saving presentation state', async () => {
    await openProject()
    const saved = structuredClone(current)
    expect(document.querySelectorAll('.react-flow__node').length).toBeLessThan(20)
    await openLayer(64)
    fireEvent.click(screen.getByRole('button', { name: 'Model' }))
    await openLayer(128)
    expect(current).toEqual(saved)
    expect(getProjectTestStore().api.patchProject).not.toHaveBeenCalled()
    noComputeCalls()
  })

  it('filters, expands, collapses and shows all native layers without changing the project', async () => {
    await openProject()
    const before = structuredClone(current)
    let inspector = await stackInspector()
    fireEvent.change(within(inspector).getByLabelText('Search stack layers'), { target: { value: 'Layer 64' } })
    expect((within(inspector).getByLabelText('Choose stack layer') as HTMLSelectElement).value).toBe(layerId(64))
    fireEvent.click(within(inspector).getByRole('button', { name: 'Layer settings' }))
    await screen.findByRole('heading', { name: layerLabel(64) })
    expect(document.querySelector(`.react-flow__node[data-id="${layerId(64)}"]`)).toBeNull()
    expect((screen.getByRole('checkbox', { name: 'Compact layers' }) as HTMLInputElement).checked).toBe(true)
    inspector = await stackInspector()
    fireEvent.click(within(inspector).getByRole('button', { name: 'Expand stack' }))
    await waitFor(() => expect(document.querySelector(`.react-flow__node[data-id="${layerId(128)}"]`)).toBeTruthy())
    await waitFor(() => {
      const zoom = screen.getByRole('button', { name: 'Zoom to brick' }) as HTMLButtonElement
      const selectedNativeLayer = document.querySelector('.react-flow__node.selected[data-id^="layer_"]')
      expect(zoom.disabled || Boolean(selectedNativeLayer)).toBe(true)
    })
    fireEvent.click(screen.getByRole('button', { name: 'Collapse all stacks' }))
    await waitFor(() => expect(document.querySelector('.react-flow__node[data-id^="ui:layer-stack:"]')).toBeTruthy())
    fireEvent.click(screen.getByRole('button', { name: 'Show all layers' }))
    expect((screen.getByRole('checkbox', { name: 'Compact layers' }) as HTMLInputElement).checked).toBe(false)
    await waitFor(() => expect(document.querySelector(`.react-flow__node[data-id="${layerId(128)}"]`)).toBeTruthy())
    fireEvent.click(screen.getByRole('checkbox', { name: 'Compact layers' }))
    await waitFor(() => expect(document.querySelector('.react-flow__node[data-id^="ui:layer-stack:"]')).toBeTruthy())
    expect(current).toEqual(before)
    expect(getProjectTestStore().api.patchProject).not.toHaveBeenCalled()
    noComputeCalls()
  })

  it('edits only the real selected layer, persists the native graph and undoes the edit', async () => {
    const view = await openProject()
    const before = structuredClone(current)
    await openLayer(64)
    fireEvent.click(document.querySelector('.react-flow__node[data-id="mixer"]')!)
    const windowInput = await screen.findByLabelText('window')
    fireEvent.change(windowInput, { target: { value: '8' } })
    const expected = structuredClone(before)
    expected.assembly!.nodes.find(node => node.id === layerId(64))!.body!.nodes.find(node => node.id === 'mixer')!.params!.window = 8
    expect(current).toEqual(expected)
    await waitFor(() => expect(getProjectTestStore().records.get('stack-project')?.modelConfig).toEqual(expected))
    const payload = buildPretrainPayload(current as unknown as Record<string, unknown>, defaultTrainingConfig())
    expect((payload.model_cfg as ModelConfig).assembly).toEqual(expected.assembly)
    expect(JSON.stringify(payload)).not.toContain('ui:layer-stack:')
    fireEvent.click(screen.getByRole('button', { name: /Undo/ }))
    expect(current).toEqual(before)
    await waitFor(() => expect(getProjectTestStore().records.get('stack-project')?.modelConfig).toEqual(before))
    view.unmount(); await openProject()
    expect(current).toEqual(before)
    noComputeCalls()
  })
})
