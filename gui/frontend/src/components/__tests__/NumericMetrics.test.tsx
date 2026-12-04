import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import NumericMetrics from '../NumericMetrics'
import type { EducationEvent, EducationRun } from '../../services/education'

const t = (fr: string, _en: string) => fr
const run = (id: string, events: EducationEvent[]): EducationRun => ({ id, status: 'completed', events })
const metric = (epoch: number, step: number, train_loss: number, stage?: string): EducationEvent => ({ type: 'metric', epoch, step, train_loss, validation_loss: train_loss + .1, ...(stage ? { evaluation_stage: stage } : {}) })
const xCoordinates = (line: Element) => line.getAttribute('points')!.split(' ').map(point => Number(point.split(',')[0]))

describe('Numeric loss curves', () => {
  it('identifies an older run starting at update 3000 without inventing an initial measurement', () => {
    render(<NumericMetrics runs={[run('older-run', [
      { type: 'metric', epoch: 0, step: 0, train_loss: null },
      metric(1, 3000, 2), metric(2, 6000, 1),
    ])]} t={t}/>)
    expect(screen.getByText('Tentative older-ru : premier point enregistré · époque 1 · mise à jour 3000.')).toBeTruthy()
    expect(screen.queryByText(/Avant la première mise à jour/)).toBeNull()
    const graph = screen.getByRole('img', { name: 'Courbes de perte' })
    expect(within(graph).getByText('Mises à jour')).toBeTruthy()
    expect(within(graph).getByText('6000')).toBeTruthy()
    expect(xCoordinates(graph.querySelector('polyline')!)).toEqual([332.5, 620])
  })

  it.each(['fr', 'en'] as const)('shows a real initial measurement before training in %s', locale => {
    const translate = (fr: string, en: string) => locale === 'fr' ? fr : en
    render(<NumericMetrics runs={[run('fresh-run', [metric(0, 0, 2.3, 'initial'), metric(1, 3000, .4, 'epoch_end')])]} t={translate}/>)
    expect(screen.getByText(locale === 'fr'
      ? 'Tentative fresh-ru : premier point enregistré · époque 0 · mise à jour 0. Avant la première mise à jour des poids.'
      : 'Attempt fresh-ru : first recorded point · epoch 0 · update 0. Before the first weight update.')).toBeTruthy()
    const graph = screen.getByRole('img', { name: translate('Courbes de perte', 'Loss curves') })
    expect(xCoordinates(graph.querySelector('polyline')!)).toEqual([45, 620])
  })

  it('renders a visible marker for a single initial measurement with its exact loss and position in the title', () => {
    render(<NumericMetrics runs={[run('initial-run', [metric(0, 0, 2.3123456789, 'initial')])]} t={t}/>)
    const graph = screen.getByRole('img', { name: 'Courbes de perte' })
    const title = 'Tentative initial- · entraînement · perte 2.3123456789 · époque 0 · mise à jour 0'
    const point = within(graph).getByRole('img', { name: title })
    expect(point.tagName).toBe('circle')
    expect(point.getAttribute('cx')).toBe('45')
    expect(Number(point.getAttribute('cy'))).toBeGreaterThan(15)
    expect(Number(point.getAttribute('r'))).toBeGreaterThan(0)
    expect(point.querySelector('title')?.textContent).toBe(title)
    expect(graph.querySelectorAll('circle')).toHaveLength(2)
    expect(xCoordinates(graph.querySelector('polyline')!)).toEqual([45])
  })

  it('identifies the exact resumed checkpoint and keeps its nonzero update coordinate', () => {
    render(<NumericMetrics runs={[run('resumed-run', [metric(2, 6000, .5, 'resumed_checkpoint'), metric(3, 9000, .3, 'epoch_end')])]} t={t}/>)
    expect(screen.getByText('Tentative resumed- : premier point enregistré · époque 2 · mise à jour 6000. Mesure du checkpoint de reprise, avant de poursuivre l’entraînement.')).toBeTruthy()
    expect(screen.queryByText(/Avant la première mise à jour/)).toBeNull()
    const points = xCoordinates(screen.getByRole('img', { name: 'Courbes de perte' }).querySelector('polyline')!)
    expect(points[0]).toBeCloseTo(45 + 6000 / 9000 * 575)
    expect(points[1]).toBe(620)
  })

  it('reports the starting point separately for each compared run', () => {
    render(<NumericMetrics runs={[
      run('selected-run', [metric(1, 3000, 1), metric(2, 6000, .4)]),
      run('compared-run', [metric(0, 0, 2.3, 'initial'), metric(1, 1500, .8)]),
    ]} t={t}/>)
    const items = within(screen.getByRole('list', { name: 'Origine des courbes' })).getAllByRole('listitem')
    expect(items[0].textContent).toBe('Tentative selected : premier point enregistré · époque 1 · mise à jour 3000.')
    expect(items[1].textContent).toBe('Tentative compared : premier point enregistré · époque 0 · mise à jour 0. Avant la première mise à jour des poids.')
    const lines = screen.getByRole('img', { name: 'Courbes de perte' }).querySelectorAll('polyline')
    expect(xCoordinates(lines[0])).toEqual([332.5, 620])
    expect(xCoordinates(lines[2])).toEqual([45, 188.75])
  })

  it('keeps epoch-only legacy coordinates and leaves missing positions unspecified', () => {
    const { rerender } = render(<NumericMetrics runs={[run('legacy', [
      { type: 'metric', epoch: 1, train_loss: 1 }, { type: 'metric', epoch: 2, train_loss: .5 },
    ])]} t={t}/>)
    expect(screen.getByText('Tentative legacy : premier point enregistré · époque 1.')).toBeTruthy()
    expect(within(screen.getByRole('img', { name: 'Courbes de perte' })).getByText('Époques')).toBeTruthy()
    rerender(<NumericMetrics runs={[run('unknown', [{ type: 'metric', train_loss: 1 }])]} t={t}/>)
    expect(screen.getByText('Tentative unknown : premier point enregistré · position non renseignée.')).toBeTruthy()
    expect(screen.getByRole('img', { name: 'Courbes de perte' }).querySelector('polyline')!.getAttribute('points')).toBe('')
  })
})
