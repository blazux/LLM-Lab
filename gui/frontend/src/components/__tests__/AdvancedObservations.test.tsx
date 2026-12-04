import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import AdvancedObservations from '../AdvancedObservations'

describe('Advanced mechanism measurements',()=>{
  it('leaves ordinary language-model evaluation to the training summary',()=>{
    const {container}=render(<AdvancedObservations locale="fr" result={{family:'language',metric_definition:'language_cross_entropy_v1',loss_definition:'Mean cross-entropy',evaluation:{train:{loss:.4,cross_entropy:.4,perplexity:1.5,count:8}}}}/>)
    expect(container.textContent).toBe('')
  })
  it('shows assistant metrics only for a post-training stage and preserves negative factual flags',()=>{
    render(<AdvancedObservations locale="fr" result={{stage:'sft',frozen_state_unchanged:false,evaluation:{train:{cross_entropy:.4,perplexity:1.5,count:8}}}}/>)
    expect(screen.getByText('Entropie croisée assistant')).toBeTruthy()
    expect(screen.getByText('Perplexité assistant')).toBeTruthy()
    expect(screen.getByText('Évaluation · entraînement')).toBeTruthy()
    expect(screen.getByText('Non')).toBeTruthy()
  })
  it('recognizes a nested DPO stage when labeling evaluated pairs',()=>{
    render(<AdvancedObservations locale="en" result={{post_training:{stage:'dpo'},evaluation:{test:{loss:.2,count:3}}}}/>)
    expect(screen.getByText('Evaluated pairs')).toBeTruthy()
    expect(screen.queryByText('Evaluated examples')).toBeNull()
  })
  it('preserves older adaptation reports without inventing assistant metrics from an absent stage',()=>{
    render(<AdvancedObservations locale="en" result={{trainable_parameters:12,post_training:{base_run_id:'base'},evaluation:{test:{verified_reward_mean:0,cross_entropy:.4,perplexity:1.5,loss:0}}}}/>)
    expect(screen.getByText('Trainable parameters')).toBeTruthy()
    expect(screen.getByText('12')).toBeTruthy()
    expect(screen.getByText('Mean verified reward')).toBeTruthy()
    expect(screen.getByText('Cross-entropy')).toBeTruthy()
    expect(screen.getByText('Perplexity')).toBeTruthy()
    expect(screen.queryByText('Assistant cross-entropy')).toBeNull()
    expect(screen.queryByText('Assistant perplexity')).toBeNull()
  })
  it('names captured operations in the selected language and explains actual expert counters',()=>{
    render(<AdvancedObservations locale="fr" observation={{layers:[{kind:'expert_bank',node_id:'experts-1',advanced:{executed_assignments:6,stored_expert_parameters:256}}]}}/>)
    expect(screen.getByText('Banque d’experts · experts-1')).toBeTruthy()
    expect(screen.getByText('Affectations exécutées')).toBeTruthy()
    expect(screen.getByText(/Nombre de couples position\/expert effectivement calculés/)).toBeTruthy()
    expect(screen.getByText('6')).toBeTruthy()
  })
  it('keeps speculative execution results available without pretending they are assistant evaluation',()=>{
    render(<AdvancedObservations locale="en" result={{proposed:5,accepted:3,acceptance_rate:.6,rounds:[{accepted:3}]}}/>)
    expect(screen.getByText('Proposed tokens')).toBeTruthy()
    expect(screen.getByText('Acceptance rate')).toBeTruthy()
    expect(screen.queryByText('Assistant cross-entropy')).toBeNull()
    const details=screen.getByText('Actually executed steps').closest('details')!
    expect(details.open).toBe(false)
    fireEvent.click(details.querySelector('summary')!)
    expect(details.open).toBe(true)
    expect(details.textContent).toContain('"accepted": 3')
  })
})
