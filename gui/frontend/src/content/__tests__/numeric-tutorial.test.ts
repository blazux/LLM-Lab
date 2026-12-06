import { describe, expect, it } from 'vitest'
import { CHAPTERS, type Locale } from '../curriculum'
import { CHAPTER_ONE_FASHION_EXTENSION, NUMERIC_NORMALIZATION_LABELS, NUMERIC_TUTORIAL_STAGES, NUMERIC_TUTORIALS, type NumericTutorialField } from '../numeric-tutorial'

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

  it('places first-chapter construction, settings, observation and drawing at their point of use', () => {
    const { sections } = NUMERIC_TUTORIALS['01']
    expect(sections.network.steps.map(step => step.id)).toEqual(['01', '02', '03', '04'])
    expect(sections.data.steps.map(step => step.id)).toEqual(['05', 'variation'])
    expect(sections.training.steps.map(step => step.id)).toEqual(['09'])
    expect(sections.try.steps.map(step => step.id)).toEqual(['10', '11'])
    expect(sections.observation.steps.map(step => step.id)).toEqual(['curves', 'capture'])
    for (const locale of locales) {
      const network = sections.network.steps.map(step => step.body[locale]).join(' ')
      expect(network).toContain('784')
      expect(network).toContain('256')
      expect(network).toContain('128')
      expect(network).toContain('64 → 10')
      expect(network).toContain('ReLU')
      expect(network).not.toContain('Adam')
      expect(network).not.toContain('0,001')
      expect(network).not.toContain('0.001')
      expect(sections.training.steps.map(step => step.body[locale]).join(' ')).not.toMatch(/graine|seed/i)
      for (const stage of NUMERIC_TUTORIAL_STAGES) {
        expect(sections[stage].steps.every(step => !/^\d+\./.test(step.title[locale]))).toBe(true)
      }
    }
  })

  it('uses the workshop controls to guide construction and defines batch size without unrelated dimensions', () => {
    const tutorial = NUMERIC_TUTORIALS['01']
    const constructionLabels = {
      fr: ['+ Entrée', 'Nombre d’entrées', '+ Linéaire', 'Dimension d’entrée', 'Nombre de neurones', 'Sortie →', '← Entrée', '+ Activation', 'Fonction d’activation', 'relu'],
      en: ['+ Input', 'Input features', '+ Linear', 'Input dimension', 'Number of neurons', 'Output →', '← Input', '+ Activation', 'Activation function', 'relu'],
    }
    for (const locale of locales) {
      const construction = tutorial.sections.network.steps.map(step => step.body[locale]).join(' ')
      for (const label of constructionLabels[locale]) expect(construction).toContain(label)
      expect(tutorial.fields.batch_size[locale]).toContain('128')
      expect(tutorial.fields.batch_size[locale]).not.toMatch(/pixel|circl|cercl/i)
      expect(tutorial.fields.dataset[locale]).not.toMatch(/circl|cercl/i)
    }
    expect(tutorial.fields.batch_size.fr).toContain('mise à jour des poids')
    expect(tutorial.fields.batch_size.en).toContain('weight update')
  })

  it('names the actual normalization choices and explains the digit pixel scale beside the field', () => {
    expect(NUMERIC_NORMALIZATION_LABELS.unit).toEqual({ fr: 'Échelle unité (0 à 1)', en: 'Unit scale (0 to 1)' })
    expect(NUMERIC_NORMALIZATION_LABELS.none).toEqual({ fr: 'Sans normalisation', en: 'No normalization' })
    for (const tutorial of Object.values(NUMERIC_TUTORIALS)) {
      for (const locale of locales) {
        const hint = tutorial.fields.normalization[locale]
        expect(hint).toContain(NUMERIC_NORMALIZATION_LABELS.unit[locale])
        expect(hint).toContain(NUMERIC_NORMALIZATION_LABELS.none[locale])
        expect(hint).toContain('255')
      }
      expect(tutorial.fields.normalization.fr).toContain('diviser par 255')
      expect(tutorial.fields.normalization.en).toContain('dividing by 255')
    }
  })

  it('adapts recommendations to the learning exercise without selecting them', () => {
    expect(NUMERIC_TUTORIALS['01'].fields.optimizer.fr).toContain('Adam')
    expect(NUMERIC_TUTORIALS['02'].fields.optimizer.fr).toContain('SGD')
    expect(NUMERIC_TUTORIALS['02'].fields.learning_rate.fr).toContain('0,05')
    expect(NUMERIC_TUTORIALS['02'].fields.learning_rate.en).toContain('0.05')
    expect(NUMERIC_TUTORIALS['01'].fields.seed.fr).toContain('découpage')
    expect(NUMERIC_TUTORIALS['01'].fields.seed.en).toContain('split')
    for (const locale of locales) {
      expect(NUMERIC_TUTORIALS['01'].fields.epochs[locale]).toContain('20')
      expect(NUMERIC_TUTORIALS['01'].fields.batch_size[locale]).toContain('128')
      expect(NUMERIC_TUTORIALS['01'].fields.learning_rate[locale]).toContain(locale === 'fr' ? '0,001' : '0.001')
      expect(NUMERIC_TUTORIALS['01'].fields.seed[locale]).toContain('42')
      for (const id of ['02', '03', '04']) {
        expect(NUMERIC_TUTORIALS[id].fields.epochs[locale]).toContain('3')
        expect(NUMERIC_TUTORIALS[id].fields.batch_size[locale]).toContain('64')
      }
    }
    expect(NUMERIC_TUTORIALS['03'].fields.dataset.fr).toContain('dessin personnel')
    expect(CHAPTERS.find(chapter => chapter.id === '04')!.experiments.fr.join(' ')).toContain('0,2 dans « Probabilité de dropout »')
    for (const tutorial of Object.values(NUMERIC_TUTORIALS)) {
      expect(tutorial.fields.device.fr).toContain('CPU')
      expect(tutorial.fields.device.fr).toContain('CUDA GPU')
      expect(tutorial.fields.device.en).toContain('CPU')
      expect(tutorial.fields.device.en).toContain('CUDA GPU')
    }
  })

  it('uses the official MNIST test and retrains the same image construction for clothing', () => {
    const tutorial=NUMERIC_TUTORIALS['01']
    for(const locale of locales){
      expect(tutorial.fields.dataset[locale]).toContain('MNIST')
      expect(tutorial.fields.dataset[locale]).toContain('Fashion-MNIST')
      expect(tutorial.fields.epochs[locale]).toContain('20')
      expect(tutorial.fields.train_fraction[locale]).toContain(locale==='fr'?'54 000':'54,000')
      expect(tutorial.fields.validation_fraction[locale]).toContain(locale==='fr'?'6 000':'6,000')
      expect(tutorial.fields.test_fraction[locale]).toContain(locale==='fr'?'10 000':'10,000')
      expect(CHAPTER_ONE_FASHION_EXTENSION.body[locale]).toContain('784')
      expect(CHAPTER_ONE_FASHION_EXTENSION.body[locale]).toContain(locale==='fr'?'nouveaux poids':'new weights')
    }
    expect(NUMERIC_TUTORIALS['02'].fields.normalization.fr).toContain('diviser par 255')
    expect(NUMERIC_TUTORIALS['02'].fields.batch_size.fr).toContain('64')
    for (const id of ['02','03','04']) {
      expect(NUMERIC_TUTORIALS[id].sections.network.steps.map(step => step.body.fr).join(' ')).toContain('784')
      expect(NUMERIC_TUTORIALS[id].sections.network.steps.map(step => step.body.en).join(' ')).toContain('784')
      expect(NUMERIC_TUTORIALS[id].fields.test_fraction.en).toContain('10,000')
    }
  })

  it('keeps the recommended four-layer MLP consistent when it is rebuilt in later numeric chapters', () => {
    for (const locale of locales) {
      const first = NUMERIC_TUTORIALS['01'].sections.network.steps
      expect(first[1].title[locale]).toContain('256')
      expect(first[2].body[locale]).toContain('256 → 128')
      expect(first[2].body[locale]).toContain('128 → 64')
      expect(first[3].body[locale]).toContain('64 → 10')
      const second = NUMERIC_TUTORIALS['02'].sections.network.steps.map(step => step.body[locale]).join(' ')
      for (const dimensions of ['784 → 256', '256 → 128', '128 → 64', '64 → 10']) expect(second).toContain(dimensions)
      for (const id of ['03', '04']) {
        expect(NUMERIC_TUTORIALS[id].sections.network.steps[0].body[locale]).toContain('784 → 256 → 128 → 64 → 10')
      }
      for (const tutorial of Object.values(NUMERIC_TUTORIALS)) {
        const network = tutorial.sections.network.steps.map(step => step.body[locale]).join(' ')
        expect(network).not.toMatch(/64 → 16|16 → 10/)
      }
    }
  })

  it('places explicit training-only image variation instructions beside chapter-one data preparation in both languages', () => {
    const tutorial = NUMERIC_TUTORIALS['01']
    const variation = tutorial.sections.data.steps.find(step => step.id === 'variation')!
    expect(variation.body.fr).toContain('Cocher « Varier les images pendant l’entraînement »')
    expect(variation.body.en).toContain('Check “Vary images during training”')
    for (const locale of locales) {
      const body = variation.body[locale]
      expect(body).toContain('−4')
      expect(body).toContain('+4 pixels')
      expect(body).toContain('−15°')
      expect(body).toContain('+15°')
      expect(body).toContain(locale === 'fr' ? '0,7 à 1,2' : '0.7 to 1.2')
      expect(body).toContain(locale === 'fr' ? 'uniquement aux exemples d’entraînement' : 'only to training examples')
      expect(body).toContain(locale === 'fr' ? 'validation et de test conservent leurs pixels' : 'Validation and test images keep their pixels')
      expect(body).toContain(locale === 'fr' ? 'dessin libre est transmis au modèle sans transformation' : 'Freehand drawings are sent to the model without transformation')
      expect(tutorial.sections.network.steps.some(step => step.body[locale].includes('−15°'))).toBe(false)
    }
  })

})
