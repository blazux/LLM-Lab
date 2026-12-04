import { describe, expect, it } from 'vitest'
import type { EducationProject } from '../../services/education'
import { numericSettingsIssues, type NumericSettingField } from '../numeric-settings'

const project = (): EducationProject => ({
  chapter_id: '01', name: 'Settings study', graph: { nodes: [], edges: [] },
  task: { dataset: 'digits', normalization: 'unit', noise: 0, train_fraction: .7, validation_fraction: .15 },
  training: { seed: 42, epochs: 20, batch_size: 32, learning_rate: .001, weight_decay: 0, optimizer: 'adam', device: 'cuda' },
})
const fields = (draft: EducationProject, scope: 'data' | 'training' = 'training') => numericSettingsIssues(draft, scope).map(issue => issue.field)

describe('numeric workshop settings', () => {
  it('validates explicit image variations without coercing or changing the draft',()=>{
    const draft=project();draft.task={dataset:'mnist',normalization:'unit',noise:0,train_fraction:.9,validation_fraction:.1,
      augmentation:{translate_pixels:4,rotation_degrees:15,scale_min:.7,scale_max:1.2}}
    const before=structuredClone(draft)
    expect(fields(draft)).toEqual([])
    expect(draft).toEqual(before)
    for (const augmentation of [true,{translate_pixels:4},
      {translate_pixels:4,rotation_degrees:15,scale_min:0,scale_max:1.2},
      {translate_pixels:4,rotation_degrees:15,scale_min:.7,scale_max:''},
      {translate_pixels:4,rotation_degrees:15,scale_min:.7,scale_max:Infinity}]) {
      draft.task.augmentation=augmentation
      expect(fields(draft)).toEqual(['augmentation'])
    }
    draft.task.augmentation={translate_pixels:4,rotation_degrees:15,scale_min:.7,scale_max:1.2};draft.task.dataset='circles'
    expect(fields(draft)).toEqual(['augmentation','validation_fraction'])
  })

  it('identifies the missing normalization from an otherwise complete chapter-one request', () => {
    const draft = project()
    delete draft.task.normalization
    expect(fields(draft)).toEqual(['normalization'])
    expect(numericSettingsIssues(draft, 'data')).toEqual([{field: 'normalization', message: {fr: 'Choisir une normalisation.', en: 'Choose a normalization.'}}])
  })

  it('collects every missing setting once in data-then-training field order', () => {
    const draft = project()
    draft.task = {}; draft.training = {}
    expect(fields(draft, 'data')).toEqual(['dataset', 'normalization', 'noise', 'train_fraction', 'validation_fraction', 'seed'])
    expect(fields(draft)).toEqual(['dataset', 'normalization', 'noise', 'train_fraction', 'validation_fraction', 'seed', 'epochs', 'batch_size', 'learning_rate', 'weight_decay', 'optimizer', 'device'])
  })

  it('accepts explicit zeros, no normalization, and both supported dataset and training choices', () => {
    const draft = project()
    draft.task = {...draft.task, dataset: 'circles', normalization: 'none', noise: 0, validation_fraction: 0}
    draft.training = {...draft.training, seed: 0, learning_rate: 0, weight_decay: 0, optimizer: 'sgd', device: 'cpu'}
    expect(fields(draft)).toEqual([])
    expect(fields(project())).toEqual([])
  })

  it.each([
    [{train_fraction: 0}, ['train_fraction']],
    [{train_fraction: 1}, ['train_fraction']],
    [{train_fraction: -.1, validation_fraction: -.2}, ['train_fraction', 'validation_fraction']],
    [{validation_fraction: 1}, ['validation_fraction']],
    [{train_fraction: .8, validation_fraction: .2}, ['validation_fraction']],
    [{train_fraction: .9, validation_fraction: .15}, ['validation_fraction']],
  ])('rejects split settings %j while preserving a test share', (settings, expected) => {
    const draft = project()
    draft.task = {...draft.task, ...settings}
    expect(fields(draft)).toEqual(expected)
  })

  const numericFields: NumericSettingField[] = ['noise', 'train_fraction', 'validation_fraction', 'seed', 'epochs', 'batch_size', 'learning_rate', 'weight_decay']
  it.each([undefined, '', '0', NaN, Infinity, -Infinity, true, false])('rejects missing or nonnumeric numeric values %s without coercion', value => {
    const draft = project()
    for (const field of numericFields) {
      const settings = field === 'noise' || field === 'train_fraction' || field === 'validation_fraction' ? draft.task : draft.training
      settings[field] = value
    }
    expect(fields(draft)).toEqual(numericFields)
  })

  it('rejects invalid discrete choices without inferring replacements', () => {
    const draft = project()
    draft.task.dataset = 'unknown'; draft.task.normalization = true
    draft.training.optimizer = ''; draft.training.device = 'auto'
    expect(fields(draft)).toEqual(['dataset', 'normalization', 'optimizer', 'device'])
  })

  it('accepts MNIST fractions with an independent official test set', () => {
    const draft=project();draft.task={...draft.task,dataset:'mnist',train_fraction:.9,validation_fraction:.1};expect(fields(draft)).toEqual([])
    draft.task.dataset='fashion_mnist';expect(fields(draft)).toEqual([])
    draft.task.train_fraction=1;draft.task.validation_fraction=0;expect(fields(draft)).toEqual([])
    draft.task.train_fraction=.7;draft.task.validation_fraction=.15;expect(fields(draft)).toEqual(['validation_fraction'])
  })

  it('checks integer and nonnegative ranges without imposing size caps', () => {
    const draft = project()
    draft.training = {...draft.training, seed: .5, epochs: 0, batch_size: Number.MAX_SAFE_INTEGER + 1, learning_rate: -.01, weight_decay: -1}
    expect(fields(draft)).toEqual(['seed', 'epochs', 'batch_size', 'learning_rate', 'weight_decay'])
    draft.training = {...draft.training, seed: Number.MAX_SAFE_INTEGER, epochs: Number.MAX_SAFE_INTEGER, batch_size: Number.MAX_SAFE_INTEGER, learning_rate: Number.MAX_VALUE, weight_decay: Number.MAX_VALUE}
    draft.task.noise = Number.MAX_VALUE
    expect(fields(draft)).toEqual([])
  })

  it('validates data independently of unfinished training and leaves all draft values untouched', () => {
    const draft = project()
    draft.training = {seed: 0}
    // An empty or invalid graph remains a separate model-building concern.
    draft.graph = {nodes: [{id: 'wide', kind: 'linear', params: {out_features: 1000000}}], edges: []}
    const before = structuredClone(draft)
    Object.freeze(draft.task); Object.freeze(draft.training)
    Object.freeze(draft.graph); Object.freeze(draft)
    expect(fields(draft, 'data')).toEqual([])
    expect(fields(draft)).toEqual(['epochs', 'batch_size', 'learning_rate', 'weight_decay', 'optimizer', 'device'])
    expect(draft).toEqual(before)
  })
})
