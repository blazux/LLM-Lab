import { describe, expect, it } from 'vitest'
import { CHAPTERS } from '../curriculum'
import { LEARNING_CONCEPTS } from '../learning-concepts'
import { NUMERIC_TUTORIALS } from '../numeric-tutorial'

const chapter3 = CHAPTERS.find(chapter => chapter.id === '03')!
const chapter4 = CHAPTERS.find(chapter => chapter.id === '04')!

describe('chapters 03–04: data and generalization', () => {
  it('guides collection, in-place corrections and data preparation with the available controls', () => {
    const data = NUMERIC_TUTORIALS['03'].sections.data
    expect(data.steps.map(step => step.id)).toEqual(['source', 'collect', 'edit', 'prepare'])
    const fr = data.steps.map(step => step.body.fr).join(' ')
    const en = data.steps.map(step => step.body.en).join(' ')
    for (const label of ['Étiquette réelle', 'Ajouter aux données', 'Modifier l’exemple', 'Enregistrer la correction', 'Annuler la correction', 'Retirer l’exemple', 'Préparer et inspecter les données']) expect(fr).toContain(label)
    for (const label of ['True label', 'Add to data', 'Edit example', 'Save correction', 'Cancel correction', 'Remove example', 'Prepare and inspect data']) expect(en).toContain(label)
    expect(fr).toContain('Entraînement')
    expect(fr).toContain('Validation')
    expect(fr).toContain('Test')
    expect(NUMERIC_TUTORIALS['03'].fields.dataset.fr).toContain('même si les fractions changent')
    expect(NUMERIC_TUTORIALS['03'].fields.dataset.en).toContain('even if fractions change')
    expect(NUMERIC_TUTORIALS['03'].fields.noise.fr).toContain('seuls exemples d’entraînement')
    expect(NUMERIC_TUTORIALS['03'].fields.noise.en).toContain('only to training examples')
  })

  it('keeps entered settings and describes optional personal-only training without inventing dataset controls', () => {
    for (const chapter of [chapter3, chapter4]) {
      expect(chapter).not.toHaveProperty('graph')
      expect(chapter).not.toHaveProperty('training')
      expect(chapter).not.toHaveProperty('preset')
      for (const locale of ['fr', 'en'] as const) {
        const paragraphs = [...chapter.instructions[locale], ...chapter.data[locale], ...chapter.observations[locale], ...chapter.experiments[locale], ...chapter.usage[locale]].join(' ')
        expect(paragraphs).not.toMatch(/sous-ensemble|training subset|cercles|circles|fixed split/i)
      }
    }
    expect(chapter3.experiments.fr.join(' ')).toContain('Utiliser uniquement les exemples ajoutés')
    expect(chapter3.experiments.en.join(' ')).toContain('Use only added examples')
    expect(NUMERIC_TUTORIALS['03'].fields.test_fraction.fr).toContain('tailles réelles')
    expect(NUMERIC_TUTORIALS['03'].fields.test_fraction.en).toContain('actual split sizes')
  })

  it('introduces overfitting, dropout and weight decay before optional baseline variants', () => {
    const evaluation = LEARNING_CONCEPTS.find(concept => concept.id === 'evaluation')!
    expect(evaluation.firstChapter).toBe(4)
    const fr = evaluation.details.fr.join(' ')
    const en = evaluation.details.en.join(' ')
    expect(fr).toContain('surapprentissage')
    expect(en).toContain('Overfitting')
    expect(fr).toContain('20 %')
    expect(en).toContain('20%')
    expect(fr).toContain('régularisation des poids')
    expect(en).toContain('Weight decay')
    expect(NUMERIC_TUTORIALS['04'].sections.network.steps.some(step => step.id === 'dropout')).toBe(false)
    const experimentsFr = chapter4.experiments.fr.join(' ')
    const experimentsEn = chapter4.experiments.en.join(' ')
    expect(experimentsFr).toContain('Activation → Dropout → Linéaire')
    expect(experimentsEn).toContain('Activation → Dropout → Linear')
    expect(experimentsFr).toContain('Charger cette configuration dans l’atelier')
    expect(experimentsEn).toContain('Load this configuration into the workshop')
    expect(NUMERIC_TUTORIALS['04'].fields.weight_decay.fr).toContain('0,01')
    expect(NUMERIC_TUTORIALS['04'].fields.weight_decay.en).toContain('0.01')
  })
})
