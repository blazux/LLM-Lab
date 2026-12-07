import { describe, expect, it } from 'vitest'
import { CHAPTERS, type Locale } from '../curriculum'
import { chapterActivity } from '../chapter-activities'
import { NUMERIC_NORMALIZATION_LABELS, NUMERIC_TUTORIAL_STAGES, NUMERIC_TUTORIALS, type NumericTutorialField } from '../numeric-tutorial'

const locales: Locale[] = ['fr', 'en']
const fields: NumericTutorialField[] = ['dataset', 'normalization', 'noise', 'train_fraction', 'validation_fraction', 'test_fraction', 'epochs', 'batch_size', 'learning_rate', 'seed', 'weight_decay', 'optimizer', 'device']

describe('numeric tutorials beside workshop controls', () => {
  it('covers the four numeric chapters in both languages without adding project settings', () => {
    expect(Object.keys(NUMERIC_TUTORIALS)).toEqual(['01', '02', '03', '04'])
    expect(NUMERIC_TUTORIAL_STAGES).toEqual(['network', 'data', 'training', 'observation', 'try'])
    for (const [id, tutorial] of Object.entries(NUMERIC_TUTORIALS)) {
      expect(CHAPTERS.find(chapter => chapter.id === id)?.numericTutorial).toBe(tutorial)
      expect(Object.keys(tutorial.fields).sort()).toEqual([...fields].sort())
      const stepIds: string[] = []
      for (const stage of NUMERIC_TUTORIAL_STAGES) {
        const section = tutorial.sections[stage]
        if (id === '02' && stage === 'try') expect(section.steps).toEqual([])
        else expect(section.steps.length).toBeGreaterThan(0)
        for (const locale of locales) {
          expect(section.title[locale].trim()).not.toBe('')
          for (const step of section.steps) {
            expect(step.title[locale].trim()).not.toBe('')
            expect(step.body[locale].trim()).not.toBe('')
            expect(Object.keys(step).sort()).toEqual(['body', 'id', 'title'])
          }
        }
        stepIds.push(...section.steps.map(step => step.id))
      }
      expect(new Set(stepIds).size).toBe(stepIds.length)
      for (const field of fields) {
        for (const locale of locales) expect(tutorial.fields[field][locale].trim()).not.toBe('')
      }
      expect(Object.keys(tutorial).sort()).toEqual(['fields', 'sections'])
      expect(tutorial).not.toHaveProperty('graph')
      expect(tutorial).not.toHaveProperty('training')
      expect(tutorial).not.toHaveProperty('defaults')
      expect(tutorial).not.toHaveProperty('preset')
    }
  })

  it('keeps the first guided path focused on construction, MNIST, training and drawing', () => {
    const sections=NUMERIC_TUTORIALS['01'].sections
    expect(sections.network.steps.map(step=>step.id)).toEqual(['01','02','03','04'])
    expect(sections.data.steps.map(step=>step.id)).toEqual(['05'])
    expect(sections.training.steps.map(step=>step.id)).toEqual(['09'])
    expect(sections.observation.steps.map(step=>step.id)).toEqual(['curves'])
    expect(sections.try.steps.map(step=>step.id)).toEqual(['11'])
    for(const locale of locales) {
      const model=sections.network.steps.map(step=>step.body[locale]).join(' ')
      for(const width of ['784','256','128','64 → 10']) expect(model).toContain(width)
      expect(model).toContain('ReLU')
      expect(model).not.toContain('Adam')
      expect(sections.data.steps.map(step=>step.body[locale]).join(' ')).toContain('MNIST')
      expect(sections.try.steps[0].body[locale]).toMatch(/Effacer|Clear/)
    }
  })

  it('describes the actual port-based construction without resurrecting a second connection form', () => {
    for(const locale of locales) {
      const model=NUMERIC_TUTORIALS['01'].sections.network.steps.map(step=>step.body[locale]).join(' ')
      expect(model).toContain(locale==='fr'?'Sortie →':'Output →')
      expect(model).toContain(locale==='fr'?'← Entrée':'← Input')
      expect(model).toContain('relu')
      expect(model).not.toMatch(/connect button|bouton Relier/i)
      const batch=NUMERIC_TUTORIALS['01'].fields.batch_size[locale]
      expect(batch).toContain('64')
      expect(batch).not.toMatch(/pixel|circl|cercl/i)
    }
  })

  it('keeps normalization choices available while explaining the fixed first-lesson scaling directly', () => {
    expect(NUMERIC_NORMALIZATION_LABELS.unit).toEqual({fr:'Échelle unité (0 à 1)',en:'Unit scale (0 to 1)'})
    expect(NUMERIC_NORMALIZATION_LABELS.none).toEqual({fr:'Sans normalisation',en:'No normalization'})
    for(const tutorial of Object.values(NUMERIC_TUTORIALS)) for(const locale of locales) {
      expect(tutorial.fields.normalization[locale]).toContain('255')
      expect(tutorial.fields.normalization[locale]).toContain('0')
      expect(tutorial.fields.normalization[locale]).toContain('1')
    }
  })

  it('specifies the guided optimizer and budget without turning reading material into presets', () => {
    expect(NUMERIC_TUTORIALS['01'].fields.optimizer.en).toContain('Adam')
    expect(NUMERIC_TUTORIALS['01'].fields.learning_rate.en).toContain('0.001')
    expect(NUMERIC_TUTORIALS['02'].fields.optimizer.en).toContain('SGD')
    expect(NUMERIC_TUTORIALS['02'].fields.learning_rate.en).toContain('0.05')
    for(const tutorial of Object.values(NUMERIC_TUTORIALS)) {
      expect(tutorial.fields.epochs.en).toContain('3')
      expect(tutorial.fields.device.en).toContain('CPU')
      expect(tutorial.fields.device.en).toContain('CUDA')
      expect(tutorial).not.toHaveProperty('graph')
      expect(tutorial).not.toHaveProperty('training')
    }
  })

  it('uses classic MNIST and retains its separate official test images across all four chapters', () => {
    for(const id of ['01','02','03','04']) for(const locale of locales) {
      const tutorial=NUMERIC_TUTORIALS[id]
      expect(tutorial.fields.dataset[locale]).toContain('MNIST')
      expect(tutorial.fields.dataset[locale]).not.toMatch(/fashion|clothing|vêtements/i)
      expect(tutorial.fields.test_fraction[locale]).toContain(locale==='fr'?'10 000':'10,000')
    }
    expect(NUMERIC_TUTORIALS['01'].fields.train_fraction.fr).toContain('54 000')
    expect(NUMERIC_TUTORIALS['01'].fields.validation_fraction.fr).toContain('6 000')
  })

  it('keeps the full discovery recipe and saved-network guidance with an explicit rebuild fallback', () => {
    for(const locale of locales) {
      const model=NUMERIC_TUTORIALS['01'].sections.network.steps.map(step=>step.body[locale]).join(' ')
      for(const dimensions of ['256 → 128','128 → 64','64 → 10'])expect(model).toContain(dimensions)
      expect(model).toMatch(/784.*256/)
      expect(NUMERIC_TUTORIALS['02'].sections.network.steps[0].body[locale]).toMatch(/chapitre 1|chapter 1/i)
      for(const id of ['03','04']) {
        expect(chapterActivity(id)!.setup[locale]).toMatch(/reprendre|reuse/i)
        const fallback=NUMERIC_TUTORIALS[id].sections.network.steps.map(step=>step.body[locale]).join(' ')
        expect(fallback).toContain('784 → 256 → 128 → 64 → 10')
        expect(fallback).toContain('ReLU')
      }
    }
  })

  it('does not ask beginners to toggle away the essential image variations', () => {
    for(const locale of locales) {
      const text=Object.values(NUMERIC_TUTORIALS['01'].sections).flatMap(section=>section.steps.map(step=>step.body[locale])).join(' ')
      expect(text).not.toMatch(/Cocher « Varier|Check “Vary/)
      expect(text).not.toMatch(/Fashion-MNIST/i)
      expect(NUMERIC_TUTORIALS['01'].sections.try.steps[0].body[locale]).toMatch(/prédiction|prediction/i)
    }
  })
})
