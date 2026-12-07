import { describe, expect, it } from 'vitest'
import { CHAPTERS } from '../curriculum'
import { LEARNING_CONCEPTS } from '../learning-concepts'
import { NUMERIC_TUTORIALS } from '../numeric-tutorial'
import { chapterActivity } from '../chapter-activities'

const chapter = CHAPTERS.find(item => item.id === '02')!
const tutorial = NUMERIC_TUTORIALS['02']
const trainingConcept = LEARNING_CONCEPTS.find(item => item.id === 'training')!

describe('chapter 02: from loss to a recorded update', () => {
  it('reuses chapter-one configuration explicitly and focuses the SGD exercise on curves and recorded updates', () => {
    expect(tutorial.fields.optimizer.fr).toContain('SGD')
    expect(tutorial.fields.learning_rate.fr).toContain('0,05')
    expect(tutorial.fields.learning_rate.en).toContain('0.05')
    expect(tutorial.fields.weight_decay.fr).toContain('Sans régularisation')
    expect(tutorial.fields.seed.fr).toContain('42')
    expect(tutorial.fields.batch_size.fr).toContain('64')
    expect(tutorial.fields.epochs.fr).toContain('3')
    expect(tutorial.sections.network.steps[0].body.fr).toContain('Reprendre le réseau construit au chapitre 1')
    expect(tutorial.sections.network.steps[0].body.en).toContain('Reuse the network built in chapter 1')
    expect(tutorial.sections.network.steps[0].body.fr).toContain('initialise de nouveaux poids')
    expect(tutorial.sections.network.steps[0].body.en).toContain('initializes new weights')
    expect(tutorial.sections.observation.steps.map(item => item.id)).toEqual(['curves', 'gradient', 'update'])
    expect(tutorial.sections.try.steps).toEqual([])
    const update = tutorial.sections.observation.steps.find(item => item.id === 'update')!
    expect(update.body.fr).toContain('poids après = poids avant − taux × gradient')
    expect(update.body.fr).toContain('captures espacées')
    expect(update.body.en).toContain('weight after = weight before − rate × gradient')
    expect(update.body.en).toContain('spaced captures')
    for (const locale of ['fr', 'en'] as const) {
      expect(chapter.data[locale].join(' ')).not.toMatch(/cercles|circles/i)
      expect(chapter.usage[locale].join(' ')).not.toMatch(/dessin|drawing|Test du modèle|Test the model/)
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

  it('keeps rate and optimizer experiments optional and separates them from drawing tests', () => {
    const activity=chapterActivity('02')!
    const fr=activity.explorations.map(item=>item.change.fr).join(' ')
    const en=activity.explorations.map(item=>item.change.en).join(' ')
    for (const word of ['SGD','Adam']) { expect(fr).toContain(word);expect(en).toContain(word) }
    expect(fr).toContain('0,001');expect(en).toContain('0.001')
    expect(activity.explorations).toHaveLength(2)
    expect(chapter.experiments.fr.join(' ')).toContain('0,005')
    expect(chapter.experiments.en.join(' ')).toContain('0.005')
    expect(tutorial.sections.try.steps).toEqual([])
    for(const locale of ['fr','en'] as const) {
      expect(chapter.usage[locale].join(' ')).not.toMatch(/drawing|dessiner/i)
      for(const item of activity.explorations) expect(item.observe[locale].length).toBeGreaterThan(20)
    }
  })
})
