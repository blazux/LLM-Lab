import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import SamplingProbabilities from '../SamplingProbabilities'
import { samplingCandidates, samplingPreview, samplingStep } from './sampling-fixtures'

describe('Recorded sampling probability trace', () => {
  it('shows the real transformation stages, filter reasons, chosen token and legend', () => {
    render(<SamplingProbabilities preview={samplingStep} title="Recorded choice" />)
    expect(screen.getByRole('columnheader', { name: 'Model logit' })).toBeTruthy()
    expect(screen.getByRole('columnheader', { name: 'Model · T = 1' })).toBeTruthy()
    expect(screen.getByRole('columnheader', { name: 'Final · top-p' })).toBeTruthy()
    expect(screen.getByText('Removed by top-k')).toBeTruthy()
    expect(screen.getAllByText('Removed by top-p')).toHaveLength(2)
    expect(screen.getByText(/Chosen token/)).toHaveProperty('textContent', expect.stringContaining('ID 10'))
    expect(screen.getByText('Purple: after temperature')).toBeTruthy()
    expect(screen.getByText(/A token can be a word fragment/)).toBeTruthy()
    expect(screen.getByText(/Showing 5 recorded candidates out of a vocabulary of 512/)).toBeTruthy()
  })
  it('includes a chosen tail token and filter boundaries outside the small initial candidate table', () => {
    const candidates = Array.from({ length: 20 }, (_, index) => ({ ...samplingCandidates[0], token_id: index, text: ` token${index}`, base_probability: .05, temperature_probability: .05, top_k_probability: .05, probability: .05 }))
    candidates[19] = { ...candidates[19], text: ' tail' }
    candidates[18] = { ...candidates[18], retained: false, removed_by: 'top_k', probability: 0 }
    candidates[17] = { ...candidates[17], retained: false, removed_by: 'top_p', probability: 0 }
    render(<SamplingProbabilities preview={{ ...samplingStep, candidates, chosen: { token_id: 19, text: ' tail', base_probability: .05, probability: .05 } }} title="Tail choice" />)
    expect(screen.getByText(/Showing 11 recorded candidates/)).toBeTruthy()
    expect(screen.getByText('ID 19')).toBeTruthy()
    expect(screen.getByText('Removed by top-k')).toBeTruthy()
    expect(screen.getByText('Removed by top-p')).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Candidate rows'), { target: { value: '64' } })
    expect(screen.getByText(/Showing 20 recorded candidates/)).toBeTruthy()
  })
  it('identifies stale previews and supports several uniquely labelled trace regions', () => {
    render(<><SamplingProbabilities preview={samplingPreview} title="First trace" stale /><SamplingProbabilities preview={samplingPreview} title="Second trace" /></>)
    expect(screen.getByText(/The controls have changed/)).toBeTruthy()
    const first = screen.getByRole('region', { name: 'First trace' })
    const second = screen.getByRole('region', { name: 'Second trace' })
    expect(first.getAttribute('aria-labelledby')).not.toBe(second.getAttribute('aria-labelledby'))
  })
})
