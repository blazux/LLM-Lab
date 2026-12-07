import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import TrainingTensorExplorer, { type TrainingTensorExplorerProps } from '../TrainingTensorExplorer'
import { capturedTensor, tensorColor, tensorDifference, tensorPeak, tensorStats } from '../../utils/training-tensors'
import type { EducationGraph } from '../../services/education'

const graph: EducationGraph = { nodes: [
  { id: 'pixels', kind: 'input', params: { features: 2 } },
  { id: 'hidden', kind: 'linear', params: { in_features: 2, out_features: 2 } },
  { id: 'scores', kind: 'linear', params: { in_features: 2, out_features: 2 } },
], edges: [{ source: 'pixels', target: 'hidden' }, { source: 'hidden', target: 'scores' }] }
const observation = (step = 1, gradient: unknown = 0.1) => ({ _runId: 'run', step, epoch: step, layers: [
  { node_id: 'hidden', weight_shape: [2, 2], weights_after: [[1, 2], [3, 4 + step]], weight_gradients: [[0, gradient], [-.3, .4]], activations: [.1, .2], gradients: [.01, .02] },
  { node_id: 'scores', weight_shape: [2, 2], weights_after: [[5, 6], [7, 8 + step]], weight_gradients: [[0, gradient], [-.7, .8]] },
] })
function renderExplorer(extra: Partial<TrainingTensorExplorerProps> = {}) {
  const props: TrainingTensorExplorerProps = { graph, locale: 'en', observation: observation(), referenceObservation: observation(), onSelectNode: vi.fn(), ...extra }
  return { ...render(<TrainingTensorExplorer {...props}/>), props }
}
beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ clearRect: vi.fn(), fillRect: vi.fn(), strokeRect: vi.fn() } as unknown as CanvasRenderingContext2D)
})
afterEach(() => vi.restoreAllMocks())

describe('Saved training tensor projections', () => {
  it('preserves actual 2D coordinates, missing/nonfinite values and capture bounds', () => {
    const matrix = capturedTensor([[1, undefined, null, Infinity], [2, 3]])!
    expect(matrix).toEqual([[1, undefined, null, null], [2, 3]])
    expect(capturedTensor(Array.from({ length: 1_000 }, () => Array(1_000).fill(.1)))).toHaveLength(64)
    expect(capturedTensor(Array(1_000).fill(.1))![0]).toHaveLength(64)
    expect(capturedTensor(undefined)).toBeUndefined()
    expect(tensorPeak(matrix)).toBe(3)
    expect(tensorStats(matrix, 1)).toEqual({ finite: 3, missing: 1, nonfinite: 2, clipped: 2 })
  })

  it('computes changes only for comparable matrices and preserves missing/nonfinite cells', () => {
    expect(tensorDifference([[2, null, undefined]], [[1, 4, 5]])).toEqual([[1, null, undefined]])
    expect(tensorDifference([[2, 3]], [[1]])).toBeUndefined()
    expect(tensorDifference([[2]], undefined)).toBeUndefined()
    expect(tensorDifference([[Number.MAX_VALUE]], [[-Number.MAX_VALUE]])).toEqual([[null]])
  })

  it('keeps colors tied to a supplied reference amplitude and distinguishes sign, missing and nonfinite cells', () => {
    const color = tensorColor(.1, 1)
    expect(tensorColor(.1, 1)).toBe(color)
    expect(tensorColor(.1, 2)).not.toBe(color)
    expect(tensorColor(-.1, 1)).not.toBe(color)
    expect(tensorColor(undefined, 1)).not.toBe(tensorColor(0, 1))
    expect(tensorColor(null, 1)).not.toBe(tensorColor(0, 1))
    expect(tensorColor(2, 1)).toBe(tensorColor(1, 1))
    expect(tensorColor(.0001, 0)).not.toBe(tensorColor(0, 0))
  })
})

describe('Training tensor explorer', () => {
  it('inspects exact cells, retains coordinates/layer on new captures, and uses the first capture scale', () => {
    const { props, rerender } = renderExplorer()
    expect(screen.getAllByRole('img')).toHaveLength(2)
    fireEvent.change(screen.getByLabelText('Observed layer'), { target: { value: 'scores' } })
    fireEvent.change(screen.getByLabelText('Captured row'), { target: { value: '1' } })
    fireEvent.change(screen.getByLabelText('Captured column'), { target: { value: '1' } })
    expect(screen.getByLabelText('Weight value').textContent).toBe('9')
    expect(screen.getByLabelText('Gradient value').textContent).toBe('0.8')
    expect(props.onSelectNode).toHaveBeenLastCalledWith('scores')
    rerender(<TrainingTensorExplorer {...props} observation={observation(2, .2)} previousObservation={observation(1)} />)
    expect((screen.getByLabelText('Observed layer') as HTMLSelectElement).value).toBe('scores')
    expect((screen.getByLabelText('Captured row') as HTMLInputElement).value).toBe('1')
    expect(screen.getByLabelText('Weight value').textContent).toBe('10')
    expect(screen.getByText('−9')).toBeTruthy()
    expect(screen.getByText(/1 outside scale/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Changes' }))
    expect(screen.getByLabelText('Weight change').textContent).toBe('1')
    expect(screen.getByLabelText('Gradient change').textContent).toBe('0')
    expect(screen.getByText(/a gradient change alone does not measure improvement/)).toBeTruthy()
  })

  it('does not present loading, missing or nonfinite values as zero, and retains selection across loading', () => {
    const { props, rerender } = renderExplorer({ observation: observation(1, null) })
    fireEvent.change(screen.getByLabelText('Captured column'), { target: { value: '1' } })
    expect(screen.getByLabelText('Gradient value').textContent).toBe('Nonfinite')
    rerender(<TrainingTensorExplorer {...props} observation={{}} loading />)
    expect(screen.getByLabelText('Gradient value').textContent).toBe('—')
    expect(screen.getByLabelText('Weight value').textContent).toBe('—')
    expect((screen.getByLabelText('Captured column') as HTMLInputElement).value).toBe('1')
    rerender(<TrainingTensorExplorer {...props} observation={observation(2, .6)} />)
    expect(screen.getByLabelText('Gradient value').textContent).toBe('0.6')
  })

  it('refuses cross-run or full-shape changes instead of fabricating tensor differences', () => {
    const before = observation(1)
    const { props, rerender } = renderExplorer({ observation: observation(2), previousObservation: { ...before, _runId: 'other' } })
    fireEvent.click(screen.getByRole('button', { name: 'Changes' }))
    expect(screen.getByLabelText('Weight change').textContent).toBe('Not captured')
    expect(screen.getByText(/matching dimensions/)).toBeTruthy()
    const changedShape = observation(1)
    changedShape.layers[0].weight_shape = [3, 2]
    rerender(<TrainingTensorExplorer {...props} observation={observation(2)} previousObservation={changedShape} />)
    expect(screen.getByLabelText('Weight change').textContent).toBe('Not captured')
  })

  it('keeps a failed capture without after-weights explicit and offers activation gradients separately in French', () => {
    const failed = observation(1)
    delete (failed.layers[0] as Partial<typeof failed.layers[0]>).weights_after
    renderExplorer({ locale: 'fr', observation: failed })
    expect(screen.getByLabelText('Valeur du poids').textContent).toBe('Non capturé')
    fireEvent.change(screen.getByLabelText('Tableaux de valeurs'), { target: { value: 'activations' } })
    expect(screen.getByLabelText('Valeur de l’activation').textContent).toBe('0,1')
    expect(screen.getByLabelText('Valeur du gradient').textContent).toBe('0,01')
    expect(screen.getByRole('region', { name: 'Explorer les valeurs et les gradients' })).toBeTruthy()
  })
})
