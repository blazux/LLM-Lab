import { describe, expect, it } from 'vitest'
import { CHAPTERS, CURRICULUM_VERSION, type Locale } from '../curriculum'
import { LEARNING_CONCEPTS } from '../learning-concepts'

const locales: Locale[] = ['fr', 'en']
const sections = ['instructions', 'data', 'observations', 'experiments', 'usage'] as const

describe('versioned curriculum', () => {
  it('has a stable ordered chapter identity and non-blocking prerequisite references', () => {
    expect(CURRICULUM_VERSION).toMatch(/^\d+(?:\.\d+)*$/)
    expect(CHAPTERS).toHaveLength(44)
    expect(new Set(CHAPTERS.map(chapter => chapter.id)).size).toBe(44)
    CHAPTERS.forEach((chapter, index) => {
      expect(chapter.number).toBe(index + 1)
      expect(chapter.id).toBe(String(index + 1).padStart(2, '0'))
      chapter.prerequisites.forEach(id => {
        const prerequisite = CHAPTERS.find(candidate => candidate.id === id)
        expect(prerequisite).toBeDefined()
        expect(prerequisite!.number).toBeLessThan(chapter.number)
      })
      expect(chapter).not.toHaveProperty('locked')
      expect(chapter).not.toHaveProperty('passingScore')
    })
  })

  it('publishes the same available material in French and English', () => {
    expect(CHAPTERS.filter(chapter => chapter.availability === 'available').map(chapter => chapter.id)).toEqual(Array.from({ length: 44 }, (_, i) => String(i + 1).padStart(2, '0')))
    CHAPTERS.forEach(chapter => {
      locales.forEach(locale => {
        expect(chapter.title[locale].trim().length).toBeGreaterThan(0)
        expect(chapter.objective[locale].trim().length).toBeGreaterThan(0)
      })
      sections.forEach(section => {
        expect(chapter[section].fr.length).toBe(chapter[section].en.length)
        if (chapter.availability === 'available') {
          locales.forEach(locale => {
            expect(chapter[section][locale].length).toBeGreaterThan(0)
            expect(chapter[section][locale].every(paragraph => paragraph.trim().length > 0)).toBe(true)
          })
        }
      })
      if (chapter.availability === 'available') {
        expect(chapter.formula?.length).toBeGreaterThan(0)
        chapter.formula!.forEach(formula => {
          expect(formula.expression.trim()).not.toBe('')
          expect(formula.code.trim()).not.toBe('')
          locales.forEach(locale => {
            expect(formula.title[locale].trim()).not.toBe('')
            expect(formula.explanation[locale].trim()).not.toBe('')
          })
        })
      }
    })
  })

  it('keeps recommendations separate from executable graph and training state', () => {
    CHAPTERS.forEach(chapter => {
      expect(chapter).not.toHaveProperty('graph')
      expect(chapter).not.toHaveProperty('nodes')
      expect(chapter).not.toHaveProperty('training')
      expect(chapter).not.toHaveProperty('preset')
      expect(chapter).not.toHaveProperty('weights')
    })
  })

  it('uses neutral wording throughout the French and English chapter material', () => {
    const addressedReader = /(?<![\p{L}\p{N}_])(?:tu|toi|ton|ta|tes|vous|votre|vos|mon|ma|mes|nous|notre|nos|you|your|yours|my|mine|our|ours)(?![\p{L}\p{N}_])/iu
    const strings = (value: unknown): string[] => {
      if (typeof value === 'string') return [value]
      if (Array.isArray(value)) return value.flatMap(strings)
      if (value && typeof value === 'object') return Object.values(value).flatMap(strings)
      return []
    }
    for (const chapter of CHAPTERS) {
      for (const paragraph of strings(chapter)) expect(paragraph).not.toMatch(addressedReader)
    }
    for (const concept of LEARNING_CONCEPTS) {
      for (const paragraph of strings(concept)) expect(paragraph).not.toMatch(addressedReader)
    }
    expect(CHAPTERS[0].title).toEqual({ fr: 'Premier MLP', en: 'First MLP' })
  })

  it('explains the problem before introducing mechanisms, with explicit discovery and reuse references', () => {
    const concepts = new Map(LEARNING_CONCEPTS.map(concept => [concept.id, concept]))
    CHAPTERS.filter(chapter => chapter.availability === 'available').forEach(chapter => {
      expect(chapter.learning).toBeDefined()
      locales.forEach(locale => expect(chapter.learning!.problem[locale].trim().length).toBeGreaterThan(20))
      expect(chapter.learning!.discovers.length).toBeGreaterThan(0)
      chapter.learning!.discovers.forEach(id => {
        const concept = concepts.get(id)
        expect(concept).toBeDefined()
        expect(concept!.firstChapter).toBe(chapter.number)
      })
      chapter.learning!.reuses.forEach(id => {
        const concept = concepts.get(id)
        expect(concept).toBeDefined()
        expect(concept!.firstChapter).toBeLessThan(chapter.number)
      })
    })
    LEARNING_CONCEPTS.forEach(concept => {
      expect(concept.details.fr.length).toBe(concept.details.en.length)
      locales.forEach(locale => {
        expect(concept.title[locale]).not.toBe('')
        expect(concept.summary[locale]).not.toBe('')
        expect(concept.details[locale].every(paragraph => paragraph.trim().length > 0)).toBe(true)
      })
      expect(concept).not.toHaveProperty('graph')
      expect(concept).not.toHaveProperty('training')
    })
    const transformer = CHAPTERS.find(chapter => chapter.id === '10')!
    expect(transformer.learning!.reuses).toContain('mlp')
    expect(transformer.learning!.reuses).toContain('attention')
    expect(transformer.learning!.discovers).toContain('ffn')
  })
})
