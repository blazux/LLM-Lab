import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import AssemblyWorkshop from '../AssemblyWorkshop'
import { ProjectProvider, useProjects } from '../../context/ProjectContext'
import { getProjectTestStore } from '../../test-setup'
import { buildPretrainPayload } from '../../services/api'
import { defaultTrainingConfig, defaultTransformerConfig, type AssemblyGraph, type ModelConfig, type Project } from '../../types'

const graph: AssemblyGraph = {
  version: 2,
  nodes: [
    { id: 'tokens', kind: 'tokens', position: { x: 100, y: 700 } },
    { id: 'embedding', kind: 'embedding', position: { x: 100, y: 600 } },
    { id: 'attention', kind: 'attention', params: { mechanism: 'gqa', heads: 4, kv_heads: 2, window: 2 }, position: { x: 100, y: 500 } },
    { id: 'ple', kind: 'ple_embedding', label: 'Token side inputs', params: { width: 32, dim: 8, layers: 2 }, position: { x: 400, y: 500 } },
    { id: 'injection', kind: 'ple_apply', label: 'Layer zero injection', params: { width: 32, dim: 8, index: 0 }, position: { x: 100, y: 400 } },
    { id: 'memory', kind: 'gated_deltanet', params: { width: 32, key_heads: 2, value_heads: 4, key_dim: 8, value_dim: 8, conv_kernel: 4 }, position: { x: 100, y: 300 } },
    { id: 'head', kind: 'head', position: { x: 100, y: 100 } },
  ],
  edges: [
    { id: 'tokens-embedding', source: 'tokens', target: 'embedding', targetHandle: 'in' },
    { id: 'embedding-attention', source: 'embedding', target: 'attention', targetHandle: 'in' },
    { id: 'embedding-ple', source: 'embedding', target: 'ple', targetHandle: 'in' },
    { id: 'tokens-ple', source: 'tokens', target: 'ple', targetHandle: 'tokens' },
    { id: 'attention-injection', source: 'attention', target: 'injection', targetHandle: 'in' },
    { id: 'ple-injection', source: 'ple', target: 'injection', targetHandle: 'ple' },
    { id: 'injection-memory', source: 'injection', target: 'memory', targetHandle: 'in' },
    { id: 'memory-head', source: 'memory', target: 'head', targetHandle: 'in' },
  ],
}
let current: ModelConfig
let requests: { method: string; url: string; body?: unknown }[]
let unexpected: string[]

function Host() {
  const { loaded, getProject, updateProject } = useProjects()
  const project = getProject('lego-project')
  if (!loaded || !project) return <p>Loading project fixture</p>
  current = project.modelConfig
  return <div data-testid="loaded-workshop"><AssemblyWorkshop config={project.modelConfig} onChange={modelConfig => updateProject(project.id, { modelConfig })} /></div>
}

async function openProject() {
  const view = render(<ProjectProvider><Host /></ProjectProvider>)
  await screen.findByTestId('loaded-workshop')
  return view
}

async function selectNode(id: string) {
  await waitFor(() => expect(document.querySelector(`.react-flow__node[data-id="${id}"]`)).toBeTruthy())
  fireEvent.click(document.querySelector(`.react-flow__node[data-id="${id}"]`)!)
}

function expectNoModelExecution() {
  expect(unexpected).toEqual([])
  expect(requests.every(request =>
    (request.method === 'GET' && request.url.endsWith('/assembly/template')) ||
    (request.method === 'POST' && request.url.endsWith('/assembly/inspect')),
  )).toBe(true)
}

beforeEach(() => {
  localStorage.clear()
  const project: Project = {
    id: 'lego-project', name: 'Synthetic workshop', type: 'pretrain', revision: 1,
    createdAt: '2026-11-28T12:00:00Z', updatedAt: '2026-11-28T12:00:00Z', currentStep: 1,
    modelConfig: { ...defaultTransformerConfig(), d_model: 32, n_heads: 4, n_kv_heads: 2, d_ff: 64,
      vocab_size: 32, max_seq_len: 16, assembly: structuredClone(graph) },
    trainingConfig: defaultTrainingConfig(),
  }
  getProjectTestStore().records.set(project.id, project)
  requests = []; unexpected = []
  vi.stubGlobal('fetch', vi.fn(async (input: string | URL | Request, options?: RequestInit) => {
    const url = String(input), method = options?.method ?? 'GET'
    requests.push({ url, method, body: options?.body ? JSON.parse(String(options.body)) : undefined })
    if (method === 'GET' && url.endsWith('/assembly/template')) {
      return { ok: true, json: async () => ({ assembly: structuredClone(graph) }) }
    }
    if (method === 'POST' && url.endsWith('/assembly/inspect')) {
      return { ok: true, json: async () => ({ valid: true, parameters: 0, fingerprint: 'synthetic-only', expanded_bricks: 7 }) }
    }
    unexpected.push(`${method} ${url}`)
    throw new Error('This fixture does not allow model execution or real API calls')
  }))
})

describe('Workshop building and illustrations without model execution', () => {
  it('undoes exactly the last edit and redoes it when two additions share a React batch', async () => {
    await openProject()
    const canvas = screen.getByRole('main', { name: 'Model canvas' })
    const originalIds = new Set(graph.nodes.map(node => node.id))
    const addedMechanisms = () => current.assembly!.nodes.filter(node => !originalIds.has(node.id)).map(node => node.params?.mechanism)
    act(() => {
      for (const preset of ['attention-mqa', 'attention-mha']) {
        fireEvent.drop(canvas, { clientX: 400, clientY: 280,
          dataTransfer: { getData: (type: string) => type === 'application/llmlab-preset' ? preset : '' } })
      }
    })
    expect(addedMechanisms()).toEqual(['mqa', 'mha'])
    fireEvent.click(screen.getByRole('button', { name: /Undo/ }))
    expect(addedMechanisms()).toEqual(['mqa'])
    fireEvent.click(screen.getByRole('button', { name: /Redo/ }))
    expect(addedMechanisms()).toEqual(['mqa', 'mha'])
    expectNoModelExecution()
  })

  it('keeps a dragged preset distinct from the generic attention default', async () => {
    await openProject()
    fireEvent.drop(screen.getByRole('main', { name: 'Model canvas' }), {
      clientX: 400, clientY: 280,
      dataTransfer: { getData: (type: string) => type === 'application/llmlab-preset' ? 'attention-mqa' : '' },
    })
    const added = current.assembly!.nodes.slice(-1)[0]
    expect(added.kind).toBe('attention')
    expect(added.params).toMatchObject({ mechanism: 'mqa', heads: 4, position: 'rope' })
    expect(added.params?.kv_heads).toBeUndefined()
    await waitFor(() => expect(getProjectTestStore().records.get('lego-project')?.modelConfig.assembly?.nodes.slice(-1)[0]).toEqual(added))
    expectNoModelExecution()
  })

  it('saves distinct attention, FFN and sparse presets and reloads their executable parameters', async () => {
    const view = await openProject()
    const palette = await screen.findByRole('navigation', { name: 'Layer palette' })
    const originalIds = new Set(graph.nodes.map(node => node.id))
    for (const [name, mechanism] of [['MHA Attention', 'mha'], ['GQA Attention', 'gqa'], ['MQA Attention', 'mqa'], ['MLA Attention', 'mla']]) {
      fireEvent.click(within(palette).getByRole('button', { name: new RegExp(name) }))
      const added = current.assembly!.nodes.filter(node => !originalIds.has(node.id)).slice(-1)[0]!
      expect(added.kind).toBe('attention')
      expect(added.params).toMatchObject({ mechanism, heads: 4, position: 'rope' })
      if (mechanism === 'gqa') expect(added.params?.kv_heads).toBe(2)
      else expect(added.params?.kv_heads).toBeUndefined()
    }
    fireEvent.click(within(palette).getByRole('button', { name: /GeGLU FFN(?! · tanh)/ }))
    expect(current.assembly!.nodes.slice(-1)[0]).toMatchObject({ kind: 'swiglu', params: { activation: 'geglu' } })
    fireEvent.change(within(palette).getByLabelText('Search layers and blocks'), { target: { value: 'QSA' } })
    fireEvent.click(within(palette).getByRole('button', { name: /QSA Sparse Attention/ }))
    expect(current.assembly!.nodes.slice(-1)[0]).toMatchObject({ kind: 'modern_attention',
      params: { family: 'qwen4', width: 32, budget: 32, compression: 4, index_dim: 16 } })
    const expected = structuredClone(current.assembly)
    await waitFor(() => expect(getProjectTestStore().records.get('lego-project')?.modelConfig.assembly).toEqual(expected))
    view.unmount()
    await openProject()
    expect(current.assembly).toEqual(expected)
    const payload = buildPretrainPayload(current as unknown as Record<string, unknown>, defaultTrainingConfig())
    expect((payload.model_cfg as ModelConfig).assembly).toEqual(expected)
    expectNoModelExecution()
  })

  it('mounts an existing project and selects a mechanism without changing its graph or running a model', async () => {
    await openProject()
    const saved = structuredClone(current)
    await selectNode('attention')
    const illustration = await screen.findByRole('region', { name: 'Mechanism illustration' })
    expect(within(illustration).getByText(/Illustration.*no model measurements/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Zoom to brick' }))
    await waitFor(() => expect(requests.some(request => request.url.endsWith('/assembly/inspect'))).toBe(true))
    expect(current).toEqual(saved)
    expect(getProjectTestStore().api.patchProject).not.toHaveBeenCalled()
    expectNoModelExecution()
  })

  it('keeps PLE connections and project settings intact when following the illustration to a connected layer', async () => {
    await openProject()
    const saved = structuredClone(current)
    await selectNode('ple')
    const illustration = await screen.findByRole('region', { name: 'Mechanism illustration' })
    fireEvent.click(within(illustration).getByRole('button', { name: 'Inspect Layer zero injection' }))
    await waitFor(() => expect(document.querySelector('.react-flow__node[data-id="injection"]')!.classList.contains('selected')).toBe(true))
    expect(current).toEqual(saved)
    expect(getProjectTestStore().api.patchProject).not.toHaveBeenCalled()
    expectNoModelExecution()
  })

  it('opens the actual nested PLE destination without replacing parent or child connections', async () => {
    const fixture = getProjectTestStore().records.get('lego-project')!
    fixture.modelConfig.assembly!.nodes.push({ id: 'nested-block', kind: 'repeat', label: 'Nested block', params: { count: 1 },
      position: { x: 500, y: 300 }, body: { version: 2, nodes: [
        { id: 'hidden-input', kind: 'input_hidden', position: { x: 100, y: 300 } },
        { id: 'side-input', kind: 'input_ple', params: { width: 16 }, position: { x: 350, y: 300 } },
        { id: 'nested-injection', kind: 'ple_apply', label: 'Nested injection', params: { width: 32, dim: 8, index: 1 }, position: { x: 100, y: 200 } },
        { id: 'hidden-output', kind: 'output_hidden', position: { x: 100, y: 100 } },
      ], edges: [
        { id: 'hidden-injection', source: 'hidden-input', target: 'nested-injection', targetHandle: 'in' },
        { id: 'side-injection', source: 'side-input', target: 'nested-injection', targetHandle: 'ple' },
        { id: 'injection-output', source: 'nested-injection', target: 'hidden-output', targetHandle: 'in' },
      ] } })
    fixture.modelConfig.assembly!.edges.push(
      { id: 'attention-block', source: 'attention', target: 'nested-block', targetHandle: 'in' },
      { id: 'ple-block', source: 'ple', target: 'nested-block', targetHandle: 'ple' },
    )
    await openProject()
    const saved = structuredClone(current)
    await selectNode('ple')
    const illustration = await screen.findByRole('region', { name: 'Mechanism illustration' })
    fireEvent.click(within(illustration).getByRole('button', { name: /Inspect .*Nested injection/ }))
    await waitFor(() => expect(document.querySelector('.react-flow__node[data-id="nested-injection"]')?.classList.contains('selected')).toBe(true))
    fireEvent.click(screen.getByRole('button', { name: 'Model' }))
    await waitFor(() => expect(document.querySelector('.react-flow__node[data-id="ple"]')).toBeTruthy())
    expect(document.querySelector('.react-flow__node[data-id="nested-injection"]')).toBeNull()
    expect(current).toEqual(saved)
    expect(getProjectTestStore().api.patchProject).not.toHaveBeenCalled()
    expectNoModelExecution()
  })

  it('steps the memory illustration and attention controls without writing simulated values into the model', async () => {
    await openProject()
    const saved = structuredClone(current)
    await selectNode('memory')
    let illustration = await screen.findByRole('region', { name: 'Mechanism illustration' })
    fireEvent.click(within(illustration).getByRole('button', { name: 'Next illustration token' }))
    fireEvent.click(within(illustration).getByRole('button', { name: 'Previous illustration token' }))
    await selectNode('attention')
    illustration = await screen.findByRole('region', { name: 'Mechanism illustration' })
    fireEvent.change(within(illustration).getByLabelText('Illustration query position'), { target: { value: '1' } })
    fireEvent.change(within(illustration).getByLabelText('Illustration token count'), { target: { value: '6' } })
    fireEvent.click(screen.getByRole('checkbox', { name: 'Highlight selected connections' }))
    expect(current).toEqual(saved)
    const payload = buildPretrainPayload(current as unknown as Record<string, unknown>, defaultTrainingConfig())
    expect((payload.model_cfg as ModelConfig).assembly).toEqual(saved.assembly)
    expect(getProjectTestStore().api.patchProject).not.toHaveBeenCalled()
    expectNoModelExecution()
  })
})
