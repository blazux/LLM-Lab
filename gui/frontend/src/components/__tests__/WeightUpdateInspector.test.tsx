import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import WeightUpdateInspector, { type WeightUpdateInspectorProps } from '../WeightUpdateInspector'
import type { EducationGraph } from '../../services/education'

const graph: EducationGraph = { nodes: [
  { id: 'pixels', kind: 'input', params: { features: 3 } },
  { id: 'hidden', kind: 'linear', params: { in_features: 3, out_features: 2 } },
], edges: [{ source: 'pixels', target: 'hidden' }] }
const training = { optimizer: 'sgd', learning_rate: 0.1, weight_decay: 0 }
const layer = (overrides: Record<string, unknown> = {}) => ({ node_id: 'hidden', kind: 'linear', weight_shape: [2, 3],
  weights_before: [[0, 0, 0], [1, 2, -3]], weight_gradients: [[0, 0, 0], [0, 0.5, -0.25]], weights_after: [[0, 0, 0], [1, 1.95, -2.975]], ...overrides })
const observation = (overrides: Record<string, unknown> = {}) => ({ phase: 'training', step: 41, epoch: 2, update_applied: true,
  gradient_scope: 'batch', loss_reduction: 'mean', batch_size: 32, sample: { loss: 0.2 }, batch_loss: 0.7, layers: [layer()], ...overrides })
function renderUpdate(extra: Partial<WeightUpdateInspectorProps> = {}) {
  const props: WeightUpdateInspectorProps = { graph, training, observation: observation(), locale: 'en', selectedNode: 'hidden', onSelectNode: vi.fn(), ...extra }
  return { ...render(<WeightUpdateInspector {...props}/>), props }
}
const number = (label: string) => Number(screen.getByLabelText(label).textContent)

describe('Trace a saved weight update', () => {
  it('starts on the strongest captured gradient in a selected linear layer, with stable ties and zero-valued weights allowed', () => {
    const graphWithOutput: EducationGraph = { nodes: [...graph.nodes, { id: 'output', kind: 'linear', params: { in_features: 2, out_features: 1 } }], edges: [...graph.edges, { source: 'hidden', target: 'output' }] }
    renderUpdate({ graph: graphWithOutput, observation: observation({ layers: [
      layer({ weights_before: [[1, 0, 2]], weight_gradients: [[0.000000265, -3, 3]], weights_after: [[0.9999999735, 0.3, 1.7]] }),
      layer({ node_id: 'output', weights_before: [[4]], weight_gradients: [[10]], weights_after: [[3]] }),
    ] }) })
    expect(screen.getByText('w[0, 1]')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(0)
    expect(number('Captured gradient')).toBe(-3)
    expect(number('Recorded weight after')).toBe(0.3)
    expect((screen.getByRole('combobox', { name: 'Captured linear layer' }) as HTMLSelectElement).value).toBe('hidden')
  })

  it('chooses the strongest gradient across captured linear layers when no linear layer is selected', () => {
    const graphWithOutput: EducationGraph = { nodes: [...graph.nodes, { id: 'output', kind: 'linear', params: { in_features: 2, out_features: 1 } }], edges: [...graph.edges, { source: 'hidden', target: 'output' }] }
    const select = vi.fn()
    renderUpdate({ graph: graphWithOutput, selectedNode: 'pixels', onSelectNode: select, observation: observation({ layers: [
      layer(),
      layer({ node_id: 'output', weights_before: [[4]], weight_gradients: [[-5]], weights_after: [[4.5]] }),
    ] }) })
    expect((screen.getByRole('combobox', { name: 'Captured linear layer' }) as HTMLSelectElement).value).toBe('output')
    expect(number('Captured gradient')).toBe(-5)
    expect(number('Recorded weight before')).toBe(4)
    expect(select).toHaveBeenLastCalledWith('output')
  })

  it('skips larger gradients whose before, gradient or after values are missing or nonfinite', () => {
    renderUpdate({ observation: observation({ layers: [layer({
      weights_before: [[1, NaN, 2, 3, 0]],
      weight_gradients: [[1e9, 1e9, Infinity, -20, 0.5]],
      weights_after: [[undefined, 1, 1, NaN, -0.05]],
    })] }) })
    expect(screen.getByText('w[0, 4]')).toBeTruthy()
    expect(number('Captured gradient')).toBe(0.5)
    expect(number('Recorded weight before')).toBe(0)
    expect(number('Recorded weight after')).toBe(-0.05)
  })

  it('starts on an informative two-dimensional weight and reconstructs plain SGD from its recorded inputs', () => {
    const snapshot = observation()
    const original = JSON.stringify(snapshot)
    const select = vi.fn()
    const { rerender, props } = renderUpdate({ observation: snapshot, onSelectNode: select })
    expect(screen.getByRole('region', { name: 'Follow one update' })).toBeTruthy()
    expect((screen.getByRole('spinbutton', { name: 'Output neuron index' }) as HTMLInputElement).value).toBe('1')
    expect((screen.getByRole('spinbutton', { name: 'Input index' }) as HTMLInputElement).value).toBe('1')
    expect(screen.getByText('w[1, 1]')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(2)
    expect(number('Captured gradient')).toBe(0.5)
    expect(number('Learning rate')).toBe(0.1)
    expect(number('Calculated SGD change')).toBe(-0.05)
    expect(number('Calculated weight after')).toBe(1.95)
    expect(number('Recorded weight after')).toBe(1.95)
    expect(number('Recorded − calculated difference')).toBe(0)
    expect(screen.getByText('w_after = w_before − rate × gradient')).toBeTruthy()
    expect(screen.queryByText(/Active weight decay/)).toBeNull()
    expect(number('Displayed example loss')).toBe(0.2)
    expect(number('Mean batch loss')).toBe(0.7)
    expect(screen.getByText(/mean loss of the batch examples/)).toBeTruthy()
    expect(screen.getByText(/Step : 41 · Batch size : 32/)).toBeTruthy()
    expect(screen.getByText('The before/after values come from the same update.')).toBeTruthy()
    expect(select).toHaveBeenLastCalledWith('hidden')
    expect(JSON.stringify(snapshot)).toBe(original)
    rerender(<WeightUpdateInspector {...props} training={{ ...training, learning_rate: 0 }} observation={observation({ layers: [layer({ weights_after: [[0, 0, 0], [1, 2, -3]] })] })}/>)
    expect(number('Learning rate')).toBe(0)
    expect(number('Captured gradient')).toBe(0.5)
    expect(number('Calculated SGD change')).toBe(0)
    expect(number('Calculated weight after')).toBe(2)
    expect(number('Recorded weight after')).toBe(2)
    expect(number('Recorded − calculated difference')).toBe(0)
  })

  it('includes the active SGD penalty before calculating the change', () => {
    renderUpdate({ training: { ...training, weight_decay: 0.2 }, observation: observation({ layers: [layer({ weights_after: [[0, 0, 0], [0.98, 1.91, -2.84]] })] }) })
    expect(screen.getByText(/Active weight decay: add this penalty to the gradient/)).toBeTruthy()
    expect(screen.getByText('0.2 × 2 = 0.4')).toBeTruthy()
    expect(number('Calculated SGD change')).toBe(-0.09)
    expect(number('Calculated weight after')).toBe(1.91)
    expect(number('Recorded weight after')).toBe(1.91)
    expect(screen.getByText('w_after = w_before − rate × (gradient + weight_decay × w_before)')).toBeTruthy()
  })

  it('keeps the recorded float value separate from the formula and exposes its rounding difference', () => {
    renderUpdate({ observation: observation({ layers: [layer({ weights_after: [[0, 0, 0], [1, 1.9500000477, -2.9]] })] }) })
    expect(number('Calculated weight after')).toBe(1.95)
    expect(number('Recorded weight after')).toBeCloseTo(1.9500000477, 8)
    expect(number('Recorded − calculated difference')).toBeCloseTo(0.0000000477, 14)
  })

  it('shows Adam’s observed change without pretending that one gradient reconstructs the optimizer state', () => {
    renderUpdate({ training: { ...training, optimizer: 'adam' }, observation: observation({ layers: [layer({ weights_after: [[0, 0, 0], [1, 1.999, -2.999]] })] }) })
    expect(number('Captured gradient')).toBe(0.5)
    expect(number('Recorded weight before')).toBe(2)
    expect(number('Recorded weight after')).toBe(1.999)
    expect(number('Recorded change')).toBe(-0.001)
    expect(screen.getByText(/historical averages of gradients and their squares/)).toBeTruthy()
    expect(screen.queryByLabelText('Calculated SGD change')).toBeNull()
    expect(screen.queryByLabelText('Calculated weight after')).toBeNull()
    expect(screen.queryByText(/w_after =/)).toBeNull()
  })

  it('does not turn a nonfinite gradient into zero or a calculated updated weight', () => {
    renderUpdate({ observation: observation({ layers: [layer({ weight_gradients: [[null]], weights_before: [[2]], weights_after: [[1.95]] })] }) })
    expect(screen.getByLabelText('Captured gradient').textContent).toBe('Nonfinite')
    expect(number('Recorded weight before')).toBe(2)
    expect(number('Recorded weight after')).toBe(1.95)
    expect(screen.queryByLabelText('Calculated weight after')).toBeNull()
    expect(screen.getByText(/some values are missing or nonfinite/)).toBeTruthy()
  })

  it('keeps missing values and incomplete legacy optimizer settings explicit', () => {
    const { rerender, props } = renderUpdate({ observation: observation({ layers: [layer({ weights_before: undefined })] }) })
    expect(screen.getByLabelText('Recorded weight before').textContent).toBe('Not captured')
    expect(screen.getByLabelText('Recorded change').textContent).toBe('Not captured')
    expect(screen.queryByLabelText('Calculated weight after')).toBeNull()
    rerender(<WeightUpdateInspector {...props} observation={observation()} training={{ optimizer: 'sgd', learning_rate: 0.1 }}/>)
    expect(number('Recorded weight after')).toBe(1.95)
    expect(screen.queryByLabelText('Calculated weight after')).toBeNull()
    expect(screen.getByText(/SGD formula cannot be reconstructed/)).toBeTruthy()
  })

  it('does not invent an applied update for failed or legacy captures', () => {
    const { rerender, props } = renderUpdate({ observation: observation({ update_applied: false }) })
    expect(screen.getByText('Update not applied. No new weight is calculated for this capture.')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(2)
    expect(number('Captured gradient')).toBe(0.5)
    expect(screen.queryByLabelText('Recorded weight after')).toBeNull()
    expect(screen.queryByLabelText('Recorded change')).toBeNull()
    expect(screen.queryByLabelText('Calculated weight after')).toBeNull()
    rerender(<WeightUpdateInspector {...props} observation={observation({ update_applied: undefined })}/>)
    expect(screen.getByText(/update status is absent/)).toBeTruthy()
    expect(screen.queryByLabelText('Calculated weight after')).toBeNull()
    rerender(<WeightUpdateInspector {...props} observation={{ layers: [] }}/>)
    expect(screen.getByText(/no identifiable linear-layer weights/)).toBeTruthy()
  })

  it('uses captured row/column coordinates, preserves a manual choice on rerender and never uses full model widths as bounds', () => {
    const snapshot = observation({ layers: [layer({ weight_shape: [1_000_000_000, 1_000_000_000], weights_before: [[5], [1, 2, -3]], weight_gradients: [[0], [0, 0.5, -0.25]], weights_after: [[5], [1, 1.95, -2.975]] })] })
    const { rerender, props } = renderUpdate({ observation: snapshot })
    const neuron = screen.getByRole('spinbutton', { name: 'Output neuron index' }) as HTMLInputElement
    const input = screen.getByRole('spinbutton', { name: 'Input index' }) as HTMLInputElement
    expect(neuron.max).toBe('1')
    expect(input.max).toBe('2')
    fireEvent.change(input, { target: { value: '2' } })
    expect(number('Recorded weight before')).toBe(-3)
    expect(number('Captured gradient')).toBe(-0.25)
    expect(number('Calculated SGD change')).toBe(0.025)
    expect(number('Calculated weight after')).toBe(-2.975)
    rerender(<WeightUpdateInspector {...props} observation={JSON.parse(JSON.stringify(snapshot))}/>)
    expect(input.value).toBe('2')
    expect(screen.getByText('w[1, 2]')).toBeTruthy()
    fireEvent.change(input, { target: { value: '999999999' } })
    expect(input.value).toBe('2')
    fireEvent.change(neuron, { target: { value: '0' } })
    expect(input.max).toBe('0')
    expect(input.value).toBe('0')
    expect(number('Recorded weight before')).toBe(5)
    expect(screen.getByText('w[0, 0]')).toBeTruthy()
  })

  it('can select another captured layer and chooses an informative weight again only when a new capture arrives', () => {
    const graphWithOutput: EducationGraph = { nodes: [...graph.nodes, { id: 'output', kind: 'linear', params: { in_features: 2, out_features: 1 } }], edges: [...graph.edges, { source: 'hidden', target: 'output' }] }
    const snapshot = observation({ layers: [layer(), layer({ node_id: 'output', weight_shape: [1, 1], weights_before: [[4]], weight_gradients: [[1]], weights_after: [[3.9]] })] })
    const select = vi.fn()
    const { rerender, props } = renderUpdate({ graph: graphWithOutput, observation: snapshot, onSelectNode: select })
    fireEvent.change(screen.getByRole('combobox', { name: 'Captured linear layer' }), { target: { value: 'output' } })
    expect(number('Recorded weight before')).toBe(4)
    expect(select).toHaveBeenLastCalledWith('output')
    rerender(<WeightUpdateInspector {...props} observation={JSON.parse(JSON.stringify(snapshot))}/>)
    expect(number('Recorded weight before')).toBe(4)
    rerender(<WeightUpdateInspector {...props} observation={{ ...snapshot, step: 81 }}/>)
    expect(screen.getByText('w[1, 1]')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(2)
  })

  it('can follow the same layer and coordinates across captures and empty loading frames', () => {
    const graphWithOutput: EducationGraph = { nodes: [...graph.nodes, { id: 'output', kind: 'linear', params: { in_features: 3, out_features: 2 } }], edges: [...graph.edges, { source: 'hidden', target: 'output' }] }
    const snapshot = observation({ layers: [layer(), layer({ node_id: 'output' })] })
    const select = vi.fn()
    const { rerender, props } = renderUpdate({ graph: graphWithOutput, observation: snapshot, preserveSelection: true, onSelectNode: select })
    fireEvent.change(screen.getByRole('combobox', { name: 'Captured linear layer' }), { target: { value: 'output' } })
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Input index' }), { target: { value: '2' } })
    expect(screen.getByText('w[1, 2]')).toBeTruthy()
    const next = observation({ step: 81, layers: [layer(), layer({ node_id: 'output', weights_before: [[10, 11, 12], [13, 14, 15]], weight_gradients: [[9, 0, 0], [0, 0, .1]], weights_after: [[9.1, 11, 12], [13, 14, 14.99]] })] })
    rerender(<WeightUpdateInspector {...props} observation={next}/>)
    expect((screen.getByRole('combobox', { name: 'Captured linear layer' }) as HTMLSelectElement).value).toBe('output')
    expect(screen.getByText('w[1, 2]')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(15)
    expect(number('Captured gradient')).toBe(.1)
    const calls = select.mock.calls.length
    rerender(<WeightUpdateInspector {...props} observation={{}}/>)
    expect(screen.queryByRole('spinbutton', { name: 'Input index' })).toBeNull()
    expect(select).toHaveBeenCalledTimes(calls)
    rerender(<WeightUpdateInspector {...props} observation={{ ...next, step: 121 }}/>)
    expect((screen.getByRole('combobox', { name: 'Captured linear layer' }) as HTMLSelectElement).value).toBe('output')
    expect(screen.getByText('w[1, 2]')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(15)
  })

  it('only clamps followed coordinates when new captured dimensions are available', () => {
    const { rerender, props } = renderUpdate({ preserveSelection: true })
    fireEvent.change(screen.getByRole('spinbutton', { name: 'Input index' }), { target: { value: '2' } })
    rerender(<WeightUpdateInspector {...props} observation={observation({ step: 82, layers: [layer({ weights_before: undefined, weight_gradients: undefined, weights_after: undefined })] })}/>)
    expect((screen.getByRole('spinbutton', { name: 'Output neuron index' }) as HTMLInputElement).value).toBe('1')
    expect((screen.getByRole('spinbutton', { name: 'Input index' }) as HTMLInputElement).value).toBe('2')
    rerender(<WeightUpdateInspector {...props} observation={observation({ step: 83, layers: [layer({ weights_before: [[5, 6]], weight_gradients: [[.1, .2]], weights_after: [[4.99, 5.98]] })] })}/>)
    expect(screen.getByText('w[0, 1]')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(6)
  })

  it('applies an external layer choice made while a followed capture is loading', () => {
    const graphWithOutput: EducationGraph = { nodes: [...graph.nodes, { id: 'output', kind: 'linear', params: { in_features: 3, out_features: 2 } }], edges: [...graph.edges, { source: 'hidden', target: 'output' }] }
    const { rerender, props } = renderUpdate({ graph: graphWithOutput, preserveSelection: true })
    rerender(<WeightUpdateInspector {...props} observation={{}} selectedNode="output"/>)
    rerender(<WeightUpdateInspector {...props} observation={observation({ step: 82, layers: [layer(), layer({ node_id: 'output' })] })} selectedNode="output"/>)
    expect((screen.getByRole('combobox', { name: 'Captured linear layer' }) as HTMLSelectElement).value).toBe('output')
    expect(screen.getByText('w[1, 1]')).toBeTruthy()
  })

  it('limits retained coordinates to 64 per axis even if a payload contains more values', () => {
    const before = Array.from({ length: 70 }, () => Array(70).fill(1))
    const gradients = Array.from({ length: 70 }, () => Array(70).fill(0))
    gradients[63][63] = 0.5
    gradients[69][69] = 9
    const after = before.map((row, neuron) => row.map((weight, input) => weight - 0.1 * gradients[neuron][input]))
    renderUpdate({ observation: observation({ layers: [layer({ weights_before: before, weight_gradients: gradients, weights_after: after, weight_shape: [70, 70] })] }) })
    const neuron = screen.getByRole('spinbutton', { name: 'Output neuron index' }) as HTMLInputElement
    const input = screen.getByRole('spinbutton', { name: 'Input index' }) as HTMLInputElement
    expect(neuron.max).toBe('63')
    expect(input.max).toBe('63')
    expect(screen.getByText('w[63, 63]')).toBeTruthy()
    expect(number('Captured gradient')).toBe(0.5)
    fireEvent.change(neuron, { target: { value: '69' } })
    fireEvent.change(input, { target: { value: '69' } })
    expect(screen.getByText('w[63, 63]')).toBeTruthy()
    expect(number('Recorded weight before')).toBe(1)
  })

  it('does not use the plain SGD formula when a momentum state would be needed', () => {
    renderUpdate({ training: { ...training, momentum: 0.9 } })
    expect(number('Recorded weight after')).toBe(1.95)
    expect(screen.queryByLabelText('Calculated weight after')).toBeNull()
    expect(screen.getByText(/SGD formula cannot be reconstructed/)).toBeTruthy()
  })

  it('explains the same saved calculation in neutral French', () => {
    renderUpdate({ locale: 'fr' })
    expect(screen.getByRole('heading', { name: 'Suivre une mise à jour' })).toBeTruthy()
    expect(screen.getByRole('combobox', { name: 'Couche linéaire capturée' })).toBeTruthy()
    expect(screen.getByRole('spinbutton', { name: 'Indice du neurone de sortie' })).toBeTruthy()
    expect(screen.getByRole('spinbutton', { name: 'Indice d’entrée' })).toBeTruthy()
    expect(screen.getByLabelText('Poids après calculé').textContent).toBe('1,95')
    expect(screen.getByText(/perte moyenne des exemples du batch/)).toBeTruthy()
    expect(screen.getByText('Les valeurs avant/après proviennent de la même mise à jour.')).toBeTruthy()
  })
})
