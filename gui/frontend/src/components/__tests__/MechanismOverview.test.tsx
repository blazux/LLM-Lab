import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import MechanismOverview, { studyMechanisms } from '../MechanismOverview'
import type { LanguageGraph, LanguageKind } from '../../services/education'

const renderNeurons = vi.hoisted(() => vi.fn())
vi.mock('../NeuronNetwork', () => ({ default: (props: unknown) => {
  renderNeurons(props)
  return <div data-testid="real-ffn-neuron-view"/>
} }))

function ffn(): LanguageGraph {
  return { nodes: [
    { id: 'tokens', kind: 'tokens', params: { context_length: 2 } },
    { id: 'embedding', kind: 'embedding', params: { vocab_size: 8, embedding_dim: 2 } },
    { id: 'up', kind: 'linear', params: { in_features: 2, out_features: 3 } },
    { id: 'act', kind: 'activation', params: { name: 'relu' } },
    { id: 'down', kind: 'linear', params: { in_features: 3, out_features: 2 } },
  ], edges: [
    { source: 'tokens', target: 'embedding' }, { source: 'embedding', target: 'up' },
    { source: 'up', target: 'act' }, { source: 'act', target: 'down' },
  ] }
}

function attention({ heads = false, rope = false, shared = false, local = false } = {}): LanguageGraph {
  const graph: LanguageGraph = { nodes: [], edges: [] }
  const node = (id: string, kind: LanguageKind, params: Record<string, string | number | boolean> = {}) => {
    graph.nodes.push({ id, kind, params })
    return id
  }
  const edge = (source: string, target: string, targetHandle = 'input') => graph.edges.push({ source, target, targetHandle })
  node('tokens', 'tokens', { context_length: 4 })
  node('representation', 'embedding', { vocab_size: 8, embedding_dim: 8 })
  edge('tokens', 'representation')
  const sources: Record<string, string> = {}
  for (const role of ['q', 'k', 'v']) {
    const kv = role !== 'q'
    const projection = node(role, 'linear', { in_features: 8, out_features: shared && kv ? 4 : 8 })
    edge('representation', projection)
    let source = projection
    if (heads || shared || rope) {
      const split = node(role + '-heads', 'split_heads', { heads: shared && kv ? 2 : 4 })
      edge(source, split); source = split
    }
    if (rope && role !== 'v') {
      const rotation = node(role + '-rope', 'rope', { rotary_dim: 2 })
      edge(source, rotation); source = rotation
    }
    if (shared && kv) {
      const repeat = node(role + '-repeat', 'repeat_kv', { repeats: 2 })
      edge(source, repeat); source = repeat
    }
    sources[role] = source
  }
  node('scores', 'attention_scores'); edge(sources.q, 'scores', 'q'); edge(sources.k, 'scores', 'k')
  node('mask', 'causal_mask', local ? { window_size: 3 } : {}); edge('scores', 'mask')
  node('weights', 'softmax'); edge('mask', 'weights')
  node('mix', 'attention_mix'); edge('weights', 'mix', 'weights'); edge(sources.v, 'mix', 'v')
  if (heads || shared || rope) { node('merge', 'merge_heads'); edge('mix', 'merge') }
  node('project', 'linear', { in_features: 8, out_features: 8 }); edge(heads || shared || rope ? 'merge' : 'mix', 'project')
  return graph
}

function gated(): LanguageGraph {
  return { nodes: [
    { id: 'representation', kind: 'embedding', params: { vocab_size: 8, embedding_dim: 2 } },
    { id: 'gate', kind: 'linear', params: { in_features: 2, out_features: 3 } },
    { id: 'silu', kind: 'activation', params: { name: 'silu' } },
    { id: 'up', kind: 'linear', params: { in_features: 2, out_features: 3 } },
    { id: 'product', kind: 'multiply', params: {} },
    { id: 'down', kind: 'linear', params: { in_features: 3, out_features: 2 } },
  ], edges: [
    { source: 'representation', target: 'gate' }, { source: 'gate', target: 'silu' },
    { source: 'representation', target: 'up' }, { source: 'silu', target: 'product', targetHandle: 'a' },
    { source: 'up', target: 'product', targetHandle: 'b' }, { source: 'product', target: 'down' },
  ] }
}

beforeEach(() => vi.clearAllMocks())

describe('Mechanisms are detailed on discovery and expandable on reuse', () => {
  it('groups only a connected FFN and retains the actual operation IDs and links', () => {
    const graph = ffn(), saved = JSON.stringify(graph)
    expect(studyMechanisms(graph)).toEqual([{ id: 'ffn:up:act:down', kind: 'ffn', nodeIds: ['up', 'act', 'down'] }])
    const select = vi.fn()
    render(<MechanismOverview graph={graph} locale="fr" chapterId="10" onSelectNode={select}/>)
    const disclosure = screen.getByRole('button', { name: 'Déplier MLP / FFN 1' })
    expect(disclosure.getAttribute('aria-expanded')).toBe('false')
    expect(screen.queryByTestId('real-ffn-neuron-view')).toBeNull()
    fireEvent.click(disclosure)
    expect(disclosure.getAttribute('aria-expanded')).toBe('true')
    fireEvent.click(screen.getByRole('button', { name: /Activation fonction=relu/ }))
    expect(select).toHaveBeenLastCalledWith('act')
    const props = renderNeurons.mock.calls[renderNeurons.mock.calls.length - 1][0]
    expect(props.graph.nodes.map((node: {id:string}) => node.id)).toEqual(['up','act','down'])
    expect(props.graph.edges).toEqual([{source:'up',target:'act'},{source:'act',target:'down'}])
    expect(props.defaultView).toBe('neurons')
    expect(JSON.stringify(graph)).toBe(saved)
  })

  it.each([
    ['08', attention(), true],
    ['09', attention({ heads: true }), true],
    ['10', attention({ heads: true }), false],
    ['16', attention({ heads: true, rope: true }), true],
    ['17', attention({ heads: true, rope: true, shared: true }), true],
    ['18', attention({ heads: true, local: true }), true],
  ] as const)('opens attention when its studied mechanism is introduced in chapter %s', (chapterId, graph, open) => {
    const select = vi.fn()
    render(<MechanismOverview graph={graph} locale="en" chapterId={chapterId} onSelectNode={select}/>)
    expect(studyMechanisms(graph).map(group => group.kind)).toEqual(['attention'])
    expect(screen.getByRole('button', {name:'Expand Attention 1'}).getAttribute('aria-expanded')).toBe(String(open))
    if (open) {
      fireEvent.click(screen.getByRole('button', {name:/Q\/K scores/}))
      expect(select).toHaveBeenLastCalledWith('scores')
    }
  })

  it.each([['15', true], ['16', false]] as const)('keeps the gated FFN detailed in chapter %s only when it is first studied', (chapterId, open) => {
    const graph = gated()
    expect(studyMechanisms(graph).map(group => ({kind:group.kind, nodeIds:group.nodeIds}))).toEqual([
      { kind:'gated_ffn', nodeIds:['gate','silu','up','product','down'] },
    ])
    render(<MechanismOverview graph={graph} locale="en" chapterId={chapterId} onSelectNode={vi.fn()}/>)
    expect(screen.getByRole('button', {name:'Expand Gated FFN 1'}).getAttribute('aria-expanded')).toBe(String(open))
    expect(renderNeurons).not.toHaveBeenCalled()
  })

  it('keeps incomplete or shared FFN fragments as the original operations rather than inventing a chain', () => {
    const incomplete = ffn()
    incomplete.edges = incomplete.edges.filter(edge => edge.target !== 'act')
    expect(studyMechanisms(incomplete)).toEqual([])
    const shared = ffn()
    shared.nodes.push({id:'side',kind:'linear',params:{in_features:3,out_features:1}})
    shared.edges.push({source:'up',target:'side'})
    expect(studyMechanisms(shared)).toEqual([])
    const select = vi.fn(), saved = JSON.stringify(shared)
    render(<MechanismOverview graph={shared} locale="en" chapterId="10" onSelectNode={select}/>)
    expect(screen.queryByRole('button', {name:/Expand MLP/})).toBeNull()
    fireEvent.click(screen.getByRole('button', {name:/Linear layer 3 → 1/}))
    expect(select).toHaveBeenCalledWith('side')
    expect(renderNeurons).not.toHaveBeenCalled()
    expect(JSON.stringify(shared)).toBe(saved)
  })

  it('does not infer attention projections from names or disconnected operations', () => {
    const graph = attention({heads:true})
    graph.edges = graph.edges.filter(edge => !(edge.source === 'q' && edge.target === 'q-heads'))
    expect(studyMechanisms(graph)).toEqual([])
    expect(studyMechanisms({nodes:ffn().nodes,edges:[]})).toEqual([])
  })

  it('passes the selected captured token and pre-update weights to the real FFN neuron view without another calculation', () => {
    const graph = ffn()
    const before = [[1,0],[0,2],[1,1]], after = [[101,100],[100,102],[101,101]]
    const observation = {
      phase:'training',step:7,update_applied:true,
      sample:{input_ids:[4,5],input_tokens:['A','B']},
      layers:[
        {node_id:'embedding',activation_shape:[1,2,2],activations:[[1,2],[3,4]]},
        {node_id:'up',activation_shape:[1,2,3],activations:[[1,4,3],[3,8,7]],gradients:[[.1,.2,.3],[.4,.5,.6]],weights_before:before,weights_after:after,bias_before:[0,0,0]},
        {node_id:'act',activation_shape:[1,2,3],activations:[[1,4,3],[3,8,7]]},
        {node_id:'down',activation_shape:[1,2,2],activations:[[4,7],[10,15]],weights_before:[[1,0,1],[0,1,1]],weights_after:[[11,10,11],[10,11,11]]},
      ],
    }
    const saved = JSON.stringify(observation)
    render(<MechanismOverview graph={graph} locale="en" chapterId="10" onSelectNode={vi.fn()} observation={observation}/>)
    fireEvent.click(screen.getByRole('button', {name:'Expand MLP / FFN 1'}))
    let actual = renderNeurons.mock.calls[renderNeurons.mock.calls.length - 1][0].observation
    expect(actual.sample).toEqual({normalized_inputs:[1,2],inputs:[1,2],boundary_for_node_id:'up'})
    expect(actual.layers[0].activations).toEqual([1,4,3])
    fireEvent.change(screen.getByLabelText('FFN position'),{target:{value:'1'}})
    actual = renderNeurons.mock.calls[renderNeurons.mock.calls.length - 1][0].observation
    expect(actual.sample.normalized_inputs).toEqual([3,4])
    expect(actual.layers.map((layer:{node_id:string}) => layer.node_id)).toEqual(['up','act','down'])
    expect(actual.layers[0].activations).toEqual([3,8,7])
    expect(actual.layers[0].gradients).toEqual([.4,.5,.6])
    expect(actual.layers[0].weights_before).toEqual(before)
    expect(actual.layers[0].weights_before).not.toEqual(after)
    expect(actual.layers[0].activation_shape).toEqual([1,3])
    expect(actual.layers[2].activations).toEqual([10,15])
    expect(actual.phase).toBe('training')
    expect(actual.step).toBe(7)
    expect(actual.update_applied).toBe(true)
    expect(JSON.stringify(observation)).toBe(saved)
  })
})
