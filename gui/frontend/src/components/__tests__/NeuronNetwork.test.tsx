import { fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import NeuronNetwork, { neuronStructure, type NeuronNetworkProps } from '../NeuronNetwork'
import type { EducationGraph } from '../../services/education'

const graph = (): EducationGraph => ({nodes:[
  {id:'input',kind:'input',params:{features:2}},
  {id:'hidden',kind:'linear',params:{in_features:2,out_features:2}},
  {id:'relu',kind:'activation',params:{name:'relu'}},
  {id:'output',kind:'linear',params:{in_features:2,out_features:2}},
],edges:[{source:'input',target:'hidden'},{source:'hidden',target:'relu'},{source:'relu',target:'output'}]})
function renderNetwork(extra: Partial<NeuronNetworkProps> = {}) {
  return render(<NeuronNetwork graph={graph()} locale="en" selectedNode="hidden" onSelectNode={vi.fn()} {...extra}/>)
}
const capture = () => ({phase:'training',step:4,sample:{inputs:[4,8],normalized_inputs:[.25,.5]},layers:[
  {node_id:'hidden',kind:'linear',activations:[2.1,3.7],weights_before:[[2,3],[4,5]],bias_before:[.1,.2],weights_after:[[200,300],[400,500]],bias_after:[100,200]},
  {node_id:'relu',kind:'activation',activations:[2.1,3.7]},
  {node_id:'output',kind:'linear',activations:[.1,.9]},
]})

describe('NeuronNetwork',()=>{
  it('starts empty without a fabricated model, parameters or a computation',()=>{
    const inspect = vi.fn()
    renderNetwork({graph:{nodes:[],edges:[]},onInspectNeuron:inspect})
    expect(screen.getByText('The network is empty. Add an input, then a layer to display its neurons.')).toBeTruthy()
    expect(screen.queryByRole('group',{name:'Neurons of the constructed graph'})).toBeNull()
    expect(screen.getByText('Architecture · no computed values')).toBeTruthy()
    expect(inspect).not.toHaveBeenCalled()
  })

  it('renders only actual edges of a disconnected or branched draft, independent of node order',()=>{
    const value:EducationGraph={nodes:[
      {id:'right',kind:'linear',params:{in_features:2,out_features:3}},
      {id:'orphan',kind:'linear',params:{in_features:2,out_features:4}},
      {id:'input',kind:'input',params:{features:2}},
      {id:'left',kind:'linear',params:{in_features:2,out_features:2}},
    ],edges:[{source:'input',target:'left'},{source:'input',target:'right'}]}
    const original=JSON.stringify(value)
    const {container}=renderNetwork({graph:value,selectedNode:'left'})
    const rendered=new Set(Array.from(container.querySelectorAll('[data-network-edge]')).map(element=>element.getAttribute('data-network-edge')))
    expect(rendered).toEqual(new Set(['input:left','input:right']))
    expect(neuronStructure(value).widths).toEqual({input:2,orphan:4,left:2,right:3})
    expect(JSON.stringify(value)).toBe(original)
    expect(container.querySelectorAll('[data-neuron-node="left"]')).toHaveLength(2)
    expect(container.querySelectorAll('[data-neuron-node="right"]')).toHaveLength(3)
  })

  it('keeps layer columns stable while a chain is connected one link at a time',()=>{
    const value=graph()
    for(let links=0;links<=value.edges.length;links++){
      expect(neuronStructure({...value,edges:value.edges.slice(0,links)}).nodes.map(node=>node.id)).toEqual(['input','hidden','relu','output'])
    }
  })

  it('keeps elementwise activation connections distinct from learned all-to-all connections',()=>{
    const {container}=renderNetwork()
    expect(container.querySelectorAll('[data-network-edge="input:hidden"]')).toHaveLength(4)
    expect(container.querySelectorAll('[data-network-edge="hidden:relu"]')).toHaveLength(2)
    expect(container.querySelectorAll('[data-network-edge="relu:output"]')).toHaveLength(4)
    expect(screen.getByRole('button',{name:'Select layer 3. RELU'})).toBeTruthy()
  })

  it('shows missing dimensions and incompatible dimensions without changing the construction',()=>{
    const value=graph()
    value.nodes[1].params={in_features:3,out_features:8}
    value.nodes.push({id:'empty',kind:'linear',params:{}})
    renderNetwork({graph:value})
    expect(screen.getByText('Orange connections mark dimensions to check. Brick values remain unchanged.')).toBeTruthy()
    expect(screen.getByText('Enter dimensions')).toBeTruthy()
    expect(value.nodes[1].params.in_features).toBe(3)
    expect(value.nodes[4].params).toEqual({})
  })

  it('renders 64 pixel inputs and ten explicit class outputs when the graph uses digits',()=>{
    const value:EducationGraph={nodes:[{id:'pixels',kind:'input',params:{features:64}},{id:'classes',kind:'linear',params:{in_features:64,out_features:10}}],edges:[{source:'pixels',target:'classes'}]}
    const {container}=renderNetwork({graph:value,dataset:'digits',selectedNode:'classes'})
    expect(container.querySelectorAll('[data-neuron-node="pixels"]')).toHaveLength(64)
    expect(container.querySelectorAll('[data-neuron-node="classes"]')).toHaveLength(10)
    expect(screen.getByRole('button',{name:'Digit output 9 · 2. Linear layer'})).toBeTruthy()
    expect(screen.getByText('8 × 8 pixels → 64 values')).toBeTruthy()
  })

  it.each([['mnist',64,784],['fashion_mnist',64,784],['digits',784,64]])('keeps %s image dimensions separate from an incompatible input of %s values',(dataset,features,expected)=>{
    const value:EducationGraph={nodes:[{id:'pixels',kind:'input',params:{features}},{id:'out',kind:'linear',params:{in_features:features,out_features:10}}],edges:[{source:'pixels',target:'out'}]}
    const original=JSON.stringify(value),select=vi.fn()
    const {container}=renderNetwork({graph:value,dataset,locale:'fr',onSelectNode:select})
    expect(screen.getByRole('status').textContent).toContain(`pixels → ${expected} valeurs`)
    expect(screen.getByRole('status').textContent).toContain(`configurée pour ${features} valeurs`)
    expect(screen.queryByText(`28 × 28 pixels → ${features} valeurs`)).toBeNull()
    expect(container.querySelector('[data-input-image-grid]')).toBeNull()
    expect(container.querySelectorAll('[data-neuron-node="pixels"]')).toHaveLength(8)
    fireEvent.click(screen.getByRole('button',{name:'Sélectionner l’entrée à corriger · 1'}))
    expect(select).toHaveBeenLastCalledWith('pixels')
    expect(JSON.stringify(value)).toBe(original)
  })

  it('shows the full MNIST grid with a readable bounded input preview and selects pixels in row order',()=>{
    const value:EducationGraph={nodes:[{id:'pixels',kind:'input',params:{features:784}},{id:'out',kind:'linear',params:{in_features:784,out_features:10}}],edges:[{source:'pixels',target:'out'}]}
    const select=vi.fn()
    const {container}=renderNetwork({graph:value,dataset:'mnist',selectedNode:'pixels',onSelectNode:select})
    const grid=screen.getByRole('button',{name:'Select a pixel in the image'})
    expect(container.querySelector('[data-input-image-grid="pixels"]')?.getAttribute('width')).toBe('112')
    expect(container.querySelectorAll('[data-neuron-node="pixels"]')).toHaveLength(8)
    expect(container.querySelectorAll('[data-network-edge]')).toHaveLength(80)
    expect(screen.getByText('Pixel grid')).toBeTruthy()
    const first=container.querySelector('[data-neuron-node="pixels"] rect')!
    expect(first.getAttribute('width')).toBe('14')
    fireEvent.keyDown(grid,{key:'ArrowDown'})
    expect((screen.getByLabelText('Neuron index') as HTMLInputElement).value).toBe('28')
    expect(container.querySelector('[data-selected-image-pixel="28"]')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Neuron index'),{target:{value:'783'}})
    expect(container.querySelector('[data-selected-image-pixel="783"]')).toBeTruthy()
    expect(screen.getByRole('button',{name:'Pixel 783 · 1. Input'})).toBeTruthy()
    fireEvent.keyDown(grid,{key:'ArrowRight'})
    expect((screen.getByLabelText('Neuron index') as HTMLInputElement).value).toBe('783')
  })

  it('keeps eight readable values after shrinking an image input and leaves room for the image dimensions',()=>{
    const make=(features:number):EducationGraph=>({nodes:[{id:'pixels',kind:'input',params:{features}}],edges:[]})
    const props={locale:'en' as const,dataset:'mnist',selectedNode:'pixels',onSelectNode:vi.fn()}
    const {container,rerender}=render(<NeuronNetwork {...props} graph={make(784)}/>)
    fireEvent.change(screen.getByLabelText('Neuron index'),{target:{value:'783'}})
    rerender(<NeuronNetwork {...props} graph={make(64)}/>)
    const entries=container.querySelectorAll('[data-neuron-node="pixels"]')
    expect(entries).toHaveLength(8)
    expect(entries[0].getAttribute('data-neuron-index')).toBe('56')
    expect(Number(entries[0].querySelector('circle')?.getAttribute('cy'))).toBeGreaterThanOrEqual(123)
    expect(screen.getByText('28 × 28 pixels → 784 values')).toBeTruthy()
  })

  it('uses a bounded preview for a billion neurons and can select the final actual index',()=>{
    const value:EducationGraph={nodes:[{id:'input',kind:'input',params:{features:64}},{id:'hidden',kind:'linear',params:{in_features:64,out_features:1_000_000_000}}],edges:[{source:'input',target:'hidden'}]}
    const inspect=vi.fn(),select=vi.fn()
    const {container}=renderNetwork({graph:value,onInspectNeuron:inspect,onNeuronSelect:select})
    expect(container.querySelectorAll('[data-neuron-node="hidden"]')).toHaveLength(8)
    expect(container.querySelectorAll('[data-network-edge]')).toHaveLength(64)
    fireEvent.change(screen.getByLabelText('Neuron index'),{target:{value:'999999999'}})
    expect(container.querySelectorAll('[data-neuron-node="hidden"]')).toHaveLength(8)
    expect(screen.getByRole('button',{name:'Neuron 999999999 · 2. Linear layer'})).toBeTruthy()
    expect(select).toHaveBeenLastCalledWith('hidden',999999999)
    expect(inspect).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button',{name:'Compute this neuron'}))
    expect(inspect).toHaveBeenLastCalledWith({nodeId:'hidden',neuronIndex:999999999,inputStart:0})
    expect(value.nodes[1].params.out_features).toBe(1_000_000_000)
  })

  it('lets the learner collapse and reopen the same graph, including a partial feed-forward block',()=>{
    const value=graph()
    value.nodes=value.nodes.slice(1)
    value.edges=value.edges.filter(edge=>edge.source!=='input')
    const select=vi.fn()
    const {container}=renderNetwork({graph:value,onSelectNode:select,defaultView:'compact'})
    expect(screen.getByText('MLP · multilayer perceptron')).toBeTruthy()
    expect(container.querySelector('[data-network-edge]')).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Expand the network'}))
    expect(screen.getByRole('group',{name:'Neurons of the constructed graph'})).toBeTruthy()
    expect(screen.getAllByText('Expected input: 2')).toHaveLength(2)
    expect(container.querySelectorAll('[data-network-edge="input:hidden"]')).toHaveLength(0)
    fireEvent.keyDown(screen.getByRole('button',{name:'Neuron 1 · 1. Linear layer'}),{key:'Enter'})
    expect(select).toHaveBeenLastCalledWith('hidden')
  })

  it('reads normalized inputs and pre-update weights and bias from the same training capture',()=>{
    const inspect=vi.fn()
    renderNetwork({observation:capture(),onInspectNeuron:inspect})
    const rows=within(screen.getByRole('table')).getAllByRole('row')
    expect(within(rows[1]).getAllByRole('cell').map(cell=>cell.textContent)).toEqual(['0','0.25','2','0.5'])
    expect(within(rows[2]).getAllByRole('cell').map(cell=>cell.textContent)).toEqual(['1','0.5','3','1.5'])
    expect(screen.getByText(/^Bias:/).textContent).toBe('Bias: 0.1')
    expect(screen.queryByText('200')).toBeNull()
    expect(screen.queryByText('300')).toBeNull()
    expect(screen.getByText('Inputs, weights and bias before this capture’s update. Weight gradients cover the batch.')).toBeTruthy()
    expect(inspect).not.toHaveBeenCalled()
  })

  it('does not invent weights when a prediction contains only activations',()=>{
    renderNetwork({prediction:{phase:'evaluation',predictions:[{inputs:[4,8],normalized_inputs:[.25,.5],layers:[{node_id:'hidden',activations:[2.1,3.7]}]}]}})
    const cells=within(within(screen.getByRole('table')).getAllByRole('row')[1]).getAllByRole('cell')
    expect(cells.map(cell=>cell.textContent)).toEqual(['0','0.25','—','—'])
    expect(screen.getByText('This prediction retains activations, not weights.')).toBeTruthy()
    expect(screen.queryByText(/The button below can read them/)).toBeNull()
    expect(screen.queryByRole('button',{name:'Compute this neuron'})).toBeNull()
  })

  it('inspects indices outside a bounded capture explicitly and keeps checkpoint replay separate',()=>{
    const value:EducationGraph={nodes:[{id:'input',kind:'input',params:{features:128}},{id:'hidden',kind:'linear',params:{in_features:128,out_features:128}}],edges:[{source:'input',target:'hidden'}]}
    const inspect=vi.fn()
    const props:NeuronNetworkProps={graph:value,locale:'en',selectedNode:'hidden',onSelectNode:vi.fn(),observation:capture(),onInspectNeuron:inspect}
    const view=render(<NeuronNetwork {...props}/>)
    fireEvent.change(screen.getByLabelText('Neuron index'),{target:{value:'67'}})
    expect(screen.getByText('This neuron is not included in the values retained here. The compute button can obtain its values from the saved model.')).toBeTruthy()
    view.rerender(<NeuronNetwork {...props} onInspectNeuron={undefined}/>)
    expect(screen.getByText('This neuron is not included in the values retained here.')).toBeTruthy()
    expect(screen.queryByText(/The compute button can obtain/)).toBeNull()
    expect(screen.queryByRole('button',{name:'Compute this neuron'})).toBeNull()
    view.rerender(<NeuronNetwork {...props} locale="fr" onInspectNeuron={undefined}/>)
    expect(screen.getByText('Ce neurone n’est pas inclus dans les valeurs conservées ici.')).toBeTruthy()
    expect(screen.queryByRole('button',{name:'Calculer ce neurone'})).toBeNull()
    view.rerender(<NeuronNetwork {...props}/>)
    fireEvent.change(screen.getByLabelText('First displayed input'),{target:{value:'126'}})
    fireEvent.click(screen.getByRole('button',{name:'Compute this neuron'}))
    expect(inspect).toHaveBeenCalledWith({nodeId:'hidden',neuronIndex:67,inputStart:126})
    view.rerender(<NeuronNetwork {...props} neuronInspection={{node_id:'hidden',neuron_index:67,input_start:126,input_count:2,input_indices:[126,127],inputs:[.2,.3],weights:[2,3],products:[.4,.9],bias:.1,weighted_sum:9.1,preactivation:9.2,output:9.2,source:'checkpoint',phase:'evaluation',step:10,replay:true}}/>)
    expect(screen.getByText('Saved inspection · replay, no new computation · step 10')).toBeTruthy()
    const rows=within(screen.getByRole('table')).getAllByRole('row')
    expect(rows).toHaveLength(3)
    expect(within(rows[1]).getAllByRole('cell').map(cell=>cell.textContent)).toEqual(['126','0.2','2','0.4'])
    expect(within(rows[2]).getAllByRole('cell').map(cell=>cell.textContent)).toEqual(['127','0.3','3','0.9'])
    expect(inspect).toHaveBeenCalledTimes(1)
  })

  it('clamps a retained neuron index when its editable layer shrinks',()=>{
    const value=graph()
    value.nodes[1].params.out_features=128
    const select=vi.fn()
    const view=renderNetwork({graph:value,onNeuronSelect:select})
    fireEvent.change(screen.getByLabelText('Neuron index'),{target:{value:'127'}})
    const smaller=structuredClone(value)
    smaller.nodes[1].params.out_features=3
    view.rerender(<NeuronNetwork graph={smaller} locale="en" selectedNode="hidden" onSelectNode={vi.fn()} onNeuronSelect={select}/>)
    expect((screen.getByLabelText('Neuron index') as HTMLInputElement).value).toBe('2')
    expect(select).toHaveBeenLastCalledWith('hidden',2)
  })

  it('uses a captured block boundary only when its explicit marker matches the first linear node',()=>{
    const value=graph()
    value.nodes=value.nodes.slice(1)
    value.edges=value.edges.filter(edge=>edge.source!=='input')
    const saved=capture()
    saved.sample={...saved.sample,...{boundary_for_node_id:'hidden'}}
    const view=renderNetwork({graph:value,observation:saved})
    let rows=within(screen.getByRole('table')).getAllByRole('row')
    expect(within(rows[1]).getAllByRole('cell').map(cell=>cell.textContent)).toEqual(['0','0.25','2','0.5'])
    const unmarked={...saved,sample:{inputs:[4,8],normalized_inputs:[.25,.5]}}
    view.rerender(<NeuronNetwork graph={value} locale="en" selectedNode="hidden" onSelectNode={vi.fn()} observation={unmarked}/>)
    rows=within(screen.getByRole('table')).getAllByRole('row')
    expect(within(rows[1]).getAllByRole('cell').map(cell=>cell.textContent)).toEqual(['0','—','2','—'])
  })

  it('restores a saved inspection neuron and input window without executing or resetting on unrelated renders',()=>{
    const value:EducationGraph={nodes:[{id:'input',kind:'input',params:{features:128}},{id:'hidden',kind:'linear',params:{in_features:128,out_features:128}}],edges:[{source:'input',target:'hidden'}]}
    const inspect=vi.fn(),select=vi.fn()
    const props:NeuronNetworkProps={graph:value,locale:'en',selectedNode:'hidden',onSelectNode:select,onInspectNeuron:inspect}
    const view=render(<NeuronNetwork {...props}/>)
    const saved={node_id:'hidden',neuron_index:83,input_start:96,input_count:16,inputs:[.2],weights:[2],products:[.4],output:3.2,bias:.1,saved_artifact:'inferences/one-neuron.json',replay:true}
    view.rerender(<NeuronNetwork {...props} neuronInspection={saved}/>)
    expect((screen.getByLabelText('Neuron index') as HTMLInputElement).value).toBe('83')
    expect((screen.getByLabelText('First displayed input') as HTMLInputElement).value).toBe('96')
    expect(select).toHaveBeenCalledWith('hidden')
    expect(inspect).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText('Neuron index'),{target:{value:'82'}})
    view.rerender(<NeuronNetwork {...props} neuronInspection={{...saved}} inspectionBusy={false}/>)
    expect((screen.getByLabelText('Neuron index') as HTMLInputElement).value).toBe('82')
    expect(inspect).not.toHaveBeenCalled()
  })

  it('connects actual layer ports in two clicks without mutating the graph or selecting a different neuron',()=>{
    const value=graph()
    value.edges=[]
    const original=JSON.stringify(value),connect=vi.fn(),select=vi.fn(),inspect=vi.fn()
    const {container}=renderNetwork({graph:value,onConnect:connect,onSelectNode:select,onInspectNeuron:inspect})
    const target=screen.getByRole('button',{name:'Connect to input of 2. Linear layer'})
    expect(target.hasAttribute('disabled')).toBe(true)
    fireEvent.click(screen.getByRole('button',{name:'Choose output of 1. Input'}))
    expect(screen.getByRole('status').textContent).toContain('Selected output: 1. Input')
    expect(connect).not.toHaveBeenCalled()
    fireEvent.click(target)
    fireEvent.click(target)
    expect(connect).toHaveBeenCalledTimes(1)
    expect(connect).toHaveBeenCalledWith('input','hidden')
    expect(select).not.toHaveBeenCalled()
    expect(inspect).not.toHaveBeenCalled()
    expect(JSON.stringify(value)).toBe(original)
    expect(container.querySelectorAll('[data-network-edge]')).toHaveLength(0)
    expect(screen.queryByRole('button',{name:'Cancel connection'})).toBeNull()
  })

  it('prevents self connections, numeric-input targets and duplicate connections',()=>{
    const connect=vi.fn()
    renderNetwork({onConnect:connect})
    expect(screen.queryByRole('button',{name:'Connect to input of 1. Input'})).toBeNull()
    fireEvent.click(screen.getByRole('button',{name:'Choose output of 2. Linear layer'}))
    const self=screen.getByRole('button',{name:'Connect to input of 2. Linear layer'})
    const duplicate=screen.getByRole('button',{name:'Connect to input of 3. RELU'})
    expect(self.hasAttribute('disabled')).toBe(true)
    expect(duplicate.hasAttribute('disabled')).toBe(true)
    expect(duplicate.getAttribute('title')).toBe('This connection already exists.')
    fireEvent.click(self);fireEvent.click(duplicate)
    expect(connect).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button',{name:'Cancel connection'}))
    expect(screen.getByRole('button',{name:'Choose output of 2. Linear layer'}).getAttribute('aria-pressed')).toBe('false')
    expect(screen.getByRole('button',{name:'Connect to input of 4. Linear layer'}).hasAttribute('disabled')).toBe(true)
    expect(connect).not.toHaveBeenCalled()
  })

  it('offers the same ports in compact view and retains an explicit source across view changes',()=>{
    const value=graph()
    value.edges=[]
    const connect=vi.fn()
    const view=renderNetwork({graph:value,locale:'fr',onConnect:connect,defaultView:'compact'})
    fireEvent.click(screen.getByRole('button',{name:'Choisir la sortie de 1. Entrée'}))
    expect(screen.getByRole('status').textContent).toContain('Sortie choisie: 1. Entrée')
    fireEvent.click(screen.getByRole('button',{name:'Neurones'}))
    expect(screen.getByRole('button',{name:'Choisir la sortie de 1. Entrée'}).getAttribute('aria-pressed')).toBe('true')
    fireEvent.click(screen.getByRole('button',{name:'Relier à l’entrée de 2. Couche linéaire'}))
    expect(connect).toHaveBeenCalledWith('input','hidden')
    expect(connect).toHaveBeenCalledTimes(1)
    view.rerender(<NeuronNetwork graph={value} locale="fr" selectedNode="hidden" onSelectNode={vi.fn()} onConnect={connect} defaultView="compact"/>)
    expect(screen.queryByRole('button',{name:'Annuler la connexion'})).toBeNull()
  })

  it('clears a removed source and hides editing controls in a read-only reused block',()=>{
    const value=graph()
    const connect=vi.fn()
    const props:NeuronNetworkProps={graph:value,locale:'en',selectedNode:'hidden',onSelectNode:vi.fn(),onConnect:connect}
    const view=render(<NeuronNetwork {...props}/>)
    fireEvent.click(screen.getByRole('button',{name:'Choose output of 1. Input'}))
    const smaller={nodes:value.nodes.slice(1),edges:value.edges.filter(edge=>edge.source!=='input')}
    view.rerender(<NeuronNetwork {...props} graph={smaller}/>)
    expect(screen.queryByRole('button',{name:'Cancel connection'})).toBeNull()
    expect(screen.getByRole('button',{name:'Connect to input of 1. Linear layer'}).hasAttribute('disabled')).toBe(true)
    expect(connect).not.toHaveBeenCalled()
    view.rerender(<NeuronNetwork {...props} graph={smaller} onConnect={undefined}/>)
    expect(screen.queryByRole('button',{name:/Choose output of/})).toBeNull()
    expect(screen.queryByRole('button',{name:/Connect to input of/})).toBeNull()
    expect(screen.queryByText(/To connect two layers:/)).toBeNull()
  })
})
