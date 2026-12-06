import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import TrainingStatus from '../TrainingStatus'
import type { EducationRun } from '../../services/education'

const run = (status: string, checkpoint = false): EducationRun => ({ id: 'training-state', status, events: checkpoint ? [{ type: 'checkpoint', artifact: 'checkpoint.pt' }] : [] })

describe('TrainingStatus', () => {
  it('switches visibly from running to ready only when a completed run has a checkpoint', () => {
    const { rerender } = render(<TrainingStatus run={run('running')} locale="fr"/>)
    const status = screen.getByRole('status', { name: 'État de l’entraînement' })
    expect(status.textContent).toBe('Entraînement en cours…')
    expect(status.querySelector('.animate-pulse')).toBeTruthy()
    expect(status.className).toContain('rose')
    rerender(<TrainingStatus run={run('completed', true)} locale="fr"/>)
    expect(status.textContent).toBe('Modèle prêt !')
    expect(status.querySelector('.animate-pulse')).toBeNull()
    expect(status.className).toContain('emerald')
  })

  it('reports the pending start request instead of a previously ready model', () => {
    render(<TrainingStatus run={run('completed', true)} pending locale="en"/>)
    const status = screen.getByRole('status', { name: 'Training status' })
    expect(status.textContent).toBe('Starting training…')
    expect(screen.queryByText('Model ready!')).toBeNull()
  })

  it('accepts a checkpoint in the final result and exposes polite live updates', () => {
    render(<TrainingStatus run={{ ...run('completed'), result: { checkpoint: 'checkpoint.pt' } }} locale="en"/>)
    const status = screen.getByRole('status', { name: 'Training status' })
    expect(status.textContent).toBe('Model ready!')
    expect(status.getAttribute('aria-live')).toBe('polite')
    expect(status.getAttribute('aria-atomic')).toBe('true')
  })

  it.each(['failed', 'error', 'interrupted', 'stopped'])('never marks a %s run ready even if a checkpoint survives', status => {
    render(<TrainingStatus run={run(status, true)} locale="en"/>)
    const banner = screen.getByRole('status', { name: 'Training status' })
    expect(banner.textContent).toBe(status === 'interrupted' ? 'Training interrupted' : status === 'stopped' ? 'Training stopped' : 'Training failed')
    expect(banner.className).not.toContain('emerald')
  })

  it('does not present a missing checkpoint as a usable model', () => {
    render(<TrainingStatus run={{ ...run('completed'), events: [{ type: 'checkpoint', artifact: '' }] }} locale="en"/>)
    expect(screen.getByRole('status').textContent).toBe('Training finished · model unavailable')
    expect(screen.getByRole('status').className).not.toContain('emerald')
  })

  it.each([['queued', 'Training queued'], ['starting', 'Starting training…'], ['stopping', 'Stopping training…']])('reports %s as an active transition', (status, label) => {
    render(<TrainingStatus run={run(status)} locale="en"/>)
    expect(screen.getByRole('status').textContent).toBe(label)
  })

  it('shows a neutral idle state before training', () => {
    render(<TrainingStatus locale="fr"/>)
    expect(screen.getByRole('status').textContent).toBe('Prêt à entraîner')
  })
})
