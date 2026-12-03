import { useState } from 'react'
import { describe, expect, it } from 'vitest'
import { render, screen, fireEvent, within } from '@testing-library/react'
import DatasetStep from '../steps/DatasetStep'
import { defaultTrainingConfig, defaultSFTConfig, defaultRLHFConfig, type ProjectType, type RLHFAlgorithm, type TrainingConfig } from '../../types'
import { buildPretrainPayload } from '../../services/api'
import { PRETRAINING_CORPORA, SFT_CORPORA, PREFERENCE_CORPORA, PROMPT_CORPORA } from '../../content/pretraining-datasets'

let latest: TrainingConfig
function Harness({ type = 'pretrain', algorithm = 'grpo' }: { type?: ProjectType; algorithm?: RLHFAlgorithm }) {
  const [config, setConfig] = useState<TrainingConfig>(() => type === 'sft' ? defaultSFTConfig() : type === 'rlhf' ? { ...defaultRLHFConfig(), algorithm } : defaultTrainingConfig())
  latest = config
  return <DatasetStep projectType={type} config={config} onChange={setConfig} sequenceLength={512} />
}

describe('Guided pretraining sources', () => {
  for (const corpus of PRETRAINING_CORPORA) {
    it(`sends actual ${corpus.title} sources, document ranges and revision to training`, () => {
      render(<Harness />)
      fireEvent.change(screen.getByLabelText('Learning goal'), { target: { value: corpus.id } })
      fireEvent.click(screen.getByRole('button', { name: `Use ${corpus.title} — replace data sources` }))
      const cfg = buildPretrainPayload({}, latest).training_cfg as TrainingConfig
      expect(cfg.datasets).toEqual([{ ...corpus.source, text_field: 'text', skip: corpus.validationSplit ? 0 : 512, take: 40000 }])
      expect(cfg.validation_datasets).toEqual([{ ...corpus.source, text_field: 'text', split: corpus.validationSplit ?? 'train', take: 512 }])
      expect(cfg.datasets[0].revision).toMatch(/^[a-f0-9]{40}$/)
      expect(screen.getByRole('link', { name: 'Read dataset card' }).getAttribute('href')).toContain(corpus.source.revision)
    })
  }
  it('filters the language and selects a budget without changing stored sources before explicit application', () => {
    render(<Harness />)
    const initial = latest.datasets
    fireEvent.change(screen.getByLabelText('Corpus language'), { target: { value: 'French' } })
    expect(within(screen.getByLabelText('Learning goal')).queryByRole('option', { name: /TinyStories/ })).toBeNull()
    expect(screen.getByRole('button', { name: 'Use FineWeb2 · French — replace data sources' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: '2,000 · pipeline check' }))
    expect(latest.datasets).toBe(initial)
    fireEvent.click(screen.getByRole('button', { name: 'Use FineWeb2 · French — replace data sources' }))
    expect(latest.datasets[0]).toMatchObject({ name: 'HuggingFaceFW/fineweb-2', subset: 'fra_Latn', skip: 0, take: 2000 })
    expect(latest.validation_datasets![0]).toMatchObject({ split: 'test', take: 512 })
  })
  it('keeps manual source controls available, including an explicit unlimited range', () => {
    render(<Harness />)
    fireEvent.click(screen.getByRole('button', { name: 'Use TinyStories — replace data sources' }))
    const train = within(screen.getByRole('group', { name: 'Training sources' }))
    fireEvent.change(train.getByLabelText('Text column'), { target: { value: 'body' } })
    fireEvent.change(train.getByLabelText('Take documents (optional)'), { target: { value: '' } })
    expect(latest.datasets[0]).toMatchObject({ text_field: 'body', take: undefined })
    expect(latest.validation_datasets![0].text_field).toBe('text')
    fireEvent.click(screen.getByRole('button', { name: 'Add custom dataset' }))
    expect(latest.datasets).toHaveLength(2)
  })
  it('builds a bounded bilingual mixture and preserves independent validation sources and editable sampling weights', () => {
    render(<Harness />)
    fireEvent.change(screen.getByLabelText('Learning goal'), { target: { value: 'web-edu' } })
    fireEvent.click(screen.getByRole('button', { name: 'Use FineWeb-Edu — replace data sources' }))
    fireEvent.change(screen.getByLabelText('Corpus language'), { target: { value: 'French' } })
    fireEvent.click(screen.getByRole('button', { name: '200,000 · larger sample' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add FineWeb2 · French to mixture' }))
    expect(latest.datasets.map(source => [source.name, source.take])).toEqual([['HuggingFaceFW/fineweb-edu', 40000], ['HuggingFaceFW/fineweb-2', 200000]])
    expect(latest.validation_datasets!.map(source => [source.name, source.split, source.take])).toEqual([['HuggingFaceFW/fineweb-edu', 'train', 512], ['HuggingFaceFW/fineweb-2', 'test', 512]])
    expect((screen.getByRole('button', { name: 'Add FineWeb2 · French to mixture' }) as HTMLButtonElement).disabled).toBe(true)
    const weights = within(screen.getByRole('group', { name: 'Training sources' })).getAllByLabelText('Document sampling weight')
    fireEvent.change(weights[1], { target: { value: '2' } })
    expect(latest.datasets[1].weight).toBe(2)
  })
  it('applies a bounded training budget separately from the corpus choice', () => {
    render(<Harness />)
    const original = latest.datasets
    fireEvent.click(screen.getByRole('button', { name: 'Apply short test training settings' }))
    expect(latest).toMatchObject({ max_steps: 1000, warmup_steps: 100, batch_size: 1, gradient_accumulation_steps: 4, eval_every: 100, eval_steps: 20 })
    expect(latest.datasets).toEqual(original)
    expect(screen.getByText(/approximately 2,044,000 tokens/)).toBeTruthy()
  })
  it('explains the fallback when separate validation is disabled', () => {
    render(<Harness />)
    fireEvent.click(screen.getByRole('button', { name: 'Use TinyStories — replace data sources' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'Use separate validation documents' }))
    expect(latest.validation_datasets).toBeUndefined()
    expect(screen.getByText(/Legacy fallback/)).toBeTruthy()
    expect((buildPretrainPayload({}, latest).training_cfg as TrainingConfig).validation_datasets).toBeNull()
  })
})

describe('Stage-specific data suggestions', () => {
  it('starts new SFT and reward-scored projects with sources matching their actual schemas', () => {
    expect(defaultSFTConfig().datasets).toEqual([SFT_CORPORA[0].source])
    expect(defaultRLHFConfig().datasets).toEqual([PROMPT_CORPORA[0].source])
  })
  it.each(SFT_CORPORA)('applies $title as conversation data, with no ignored pretraining fields', corpus => {
    render(<Harness type="sft" />)
    fireEvent.change(screen.getByLabelText('Dataset suggestion'), { target: { value: corpus.id } })
    fireEvent.click(screen.getByRole('button', { name: `Use ${corpus.title} — replace data sources` }))
    expect(latest.datasets).toEqual([corpus.source])
    expect(screen.queryByLabelText('Pretraining dataset guide')).toBeNull()
    expect(screen.queryByLabelText('Take documents (optional)')).toBeNull()
    expect(screen.queryByLabelText('Hub revision (commit recommended)')).toBeNull()
    expect(screen.getByText(/Apache 2.0|Dataset license: MIT/)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Add custom dataset' })).toBeTruthy()
  })
  it('warns about conversation data in DPO and replaces it with a string preference source explicitly', () => {
    render(<Harness type="rlhf" algorithm="dpo" />)
    expect(screen.getByRole('alert').textContent).toContain('chosen/rejected')
    fireEvent.click(screen.getByRole('button', { name: 'Use HH-RLHF — replace data sources' }))
    expect(latest.datasets).toEqual([PREFERENCE_CORPORA[0].source])
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByText(/Message lists in chosen\/rejected need conversion first/)).toBeTruthy()
  })
  it.each(['ppo', 'grpo'] as const)('uses a real prompt column for %s', algorithm => {
    render(<Harness type="rlhf" algorithm={algorithm} />)
    fireEvent.click(screen.getByRole('button', { name: 'Use UltraChat prompts — replace data sources' }))
    expect(latest.datasets).toEqual([PROMPT_CORPORA[0].source])
    expect(screen.getByText(/prompt: a nonempty string/)).toBeTruthy()
    expect(screen.queryByLabelText('Take documents (optional)')).toBeNull()
  })
})
