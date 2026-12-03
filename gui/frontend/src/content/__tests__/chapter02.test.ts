import { describe, expect, it } from 'vitest'
import { CHAPTERS } from '../curriculum'
import { LEARNING_CONCEPTS } from '../learning-concepts'
import { NUMERIC_TUTORIALS } from '../numeric-tutorial'

const chapter = CHAPTERS.find(item => item.id === '02')!
const tutorial = NUMERIC_TUTORIALS['02']
const trainingConcept = LEARNING_CONCEPTS.find(item => item.id === 'training')!

describe('chapter 02: from loss to a recorded update', () => {
  it('keeps the first SGD run as entered settings and uses the update viewer at observation time', () => {
    expect(tutorial.fields.optimizer.fr).toContain('SGD')
    expect(tutorial.fields.learning_rate.fr).toContain('0,05')
    expect(tutorial.fields.learning_rate.en).toContain('0.05')
    expect(tutorial.fields.weight_decay.fr).toContain('Saisir 0')
    expect(tutorial.fields.seed.fr).toContain('42')
    expect(tutorial.fields.batch_size.fr).toContain('64')
    expect(tutorial.fields.epochs.fr).toContain('3')
    expect(tutorial.sections.network.steps[0].body.fr).toContain('Réseau vide')
    expect(tutorial.sections.network.steps[0].body.en).toContain('empty Network')
    const update = tutorial.sections.observation.steps.find(item => item.id === 'update')!
    expect(update.body.fr).toContain('Suivre une mise à jour')
    expect(update.body.en).toContain('Follow one update')
    for (const locale of ['fr', 'en'] as const) {
      expect(tutorial.sections.try.steps[0].body[locale]).not.toContain('Adam')
      expect(chapter.data[locale].join(' ')).not.toMatch(/cercles|circles/i)
    }
    expect(tutorial).not.toHaveProperty('graph')
    expect(tutorial).not.toHaveProperty('training')
    expect(tutorial).not.toHaveProperty('preset')
  })

  it('identifies the numeric SGD calculation as illustrative and connects the gradient to mean batch loss', () => {
    const fr = trainingConcept.details.fr.join(' ')
    const en = trainingConcept.details.en.join(' ')
    expect(fr).toContain('Exemple illustratif')
    expect(fr).toContain('0,5 − 0,05 × (−0,2) = 0,51')
    expect(fr).toContain('correction de +0,01')
    expect(en).toContain('Illustrative example')
    expect(en).toContain('0.5 − 0.05 × (−0.2) = 0.51')
    expect(en).toContain('correction of +0.01')
    expect(fr).toContain('gradient négatif')
    expect(fr).toContain('gradient positif')
    expect(fr).toContain('perte moyenne du batch')
    expect(en).toContain('negative gradient')
    expect(en).toContain('positive gradient')
    expect(en).toContain('mean batch loss')
    expect(trainingConcept.details.fr).toHaveLength(trainingConcept.details.en.length)
  })

  it('places independent optimizer comparisons in optional experiments with the saved reference and matching budget', () => {
    const fr = chapter.experiments.fr.join(' ')
    const en = chapter.experiments.en.join(' ')
    expect(fr).toContain('Charger cette configuration dans l’atelier')
    expect(en).toContain('Load this configuration into the workshop')
    expect(fr).toContain('Lancer l’expérience')
    expect(en).toContain('Run the experiment')
    expect(fr).not.toContain('Continuer l’entraînement')
    expect(en).not.toContain('Continue training')
    expect(fr).toContain('SGD à 0,05')
    expect(fr).toContain('Adam et un taux de 0,001')
    expect(en).toContain('SGD reference at 0.05')
    expect(en).toContain('Adam and rate 0.001')
    for (const value of ['3', '64']) {
      expect(fr).toContain(value)
      expect(en).toContain(value)
    }
    expect(chapter.usage.fr.join(' ')).toContain('Comparer des entraînements (facultatif)')
    expect(chapter.usage.en.join(' ')).toContain('Compare training attempts (optional)')
    expect(chapter.usage.fr.join(' ')).toContain('Superposer et comparer')
    expect(chapter.usage.en.join(' ')).toContain('Overlay and compare')
  })
})
