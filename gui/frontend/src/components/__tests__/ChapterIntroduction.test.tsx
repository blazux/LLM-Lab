import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { CHAPTERS } from '../../content/curriculum'
import { chapterTeaching } from '../../content/chapter-teaching'
import { chapterActivity } from '../../content/chapter-activities'
import { LEARNING_CONCEPTS } from '../../content/learning-concepts'
import ChapterIntroduction from '../ChapterIntroduction'

const chapter = (id: string) => CHAPTERS.find(item => item.id === id)!

describe('Explain mechanisms before building', () => {
  it.each(['fr', 'en'] as const)('shows a compact, visible MLP explanation in %s without changing the chapter', locale => {
    const source = chapter('01')
    const original = JSON.stringify(source)
    const { container } = render(<ChapterIntroduction chapter={source} locale={locale}/>)
    expect(screen.getByRole('heading', { name: locale === 'fr' ? 'Le problème' : 'The problem' })).toBeTruthy()
    expect(screen.getByRole('heading', { name: locale === 'fr' ? 'Comprendre le MLP' : 'Understand the MLP' })).toBeTruthy()
    expect(screen.getByText(source.learning!.problem[locale])).toBeTruthy()
    expect(screen.getByText(source.objective[locale])).toBeTruthy()
    expect(screen.getByText(locale === 'fr' ? /Un MLP est un perceptron multicouche/ : /An MLP is a multilayer perceptron/).closest('details')).toBeNull()
    const network = screen.getByRole('img', { name: /784.*256.*128.*64.*10/ })
    expect(network.getAttribute('width')).toBe('480')
    expect(network.classList.contains('w-full')).toBe(true)
    expect(network.getAttribute('class')).not.toContain('min-w-')
    expect(container.querySelectorAll('svg')).toHaveLength(1)
    expect(container.querySelector('details')).toBeNull()
    expect(container.querySelector('button')).toBeNull()
    expect(JSON.stringify(source)).toBe(original)
  })

  it.each(['fr', 'en'] as const)('keeps the %s overview focused on the problem and classic MNIST images', locale => {
    const source = chapter('01')
    const { container } = render(<ChapterIntroduction chapter={source} locale={locale} section="overview"/>)
    expect(screen.getByText(source.learning!.problem[locale])).toBeTruthy()
    expect(screen.getByText(source.objective[locale])).toBeTruthy()
    const images = screen.getAllByRole('img')
    expect(images.map(image => image.getAttribute('src'))).toEqual([
      '/images/education/mnist-2.png', '/images/education/mnist-3.png', '/images/education/mnist-7.png', '/images/education/mnist-8.png',
    ])
    for (const image of images) expect(image.getAttribute('alt')!.length).toBeGreaterThan(10)
    expect(container.textContent).not.toMatch(/Fashion|Pantalon|Trousers/)
    expect(container.querySelector('svg')).toBeNull()
    expect(screen.queryByRole('heading', { name: locale === 'fr' ? 'Comprendre le MLP' : 'Understand the MLP' })).toBeNull()
  })

  it.each(['fr', 'en'] as const)('separates the %s mechanism from the overview without repeating the problem', locale => {
    const source = chapter('01')
    const { container } = render(<>
      <ChapterIntroduction chapter={source} locale={locale} section="overview"/>
      <ChapterIntroduction chapter={source} locale={locale} section="concepts"/>
    </>)
    expect(screen.getAllByText(source.learning!.problem[locale])).toHaveLength(1)
    expect(screen.getAllByText(source.objective[locale])).toHaveLength(1)
    expect(screen.getAllByRole('img', { name: /784.*256.*128.*64.*10/ })).toHaveLength(1)
    expect(container.querySelector('details')).toBeNull()
  })

  it.each(['fr', 'en'] as const)('makes the %s learning mechanism visible in chapter two', locale => {
    const source = chapter('02')
    const { container } = render(<ChapterIntroduction chapter={source} locale={locale} section="concepts"/>)
    expect(screen.getByRole('heading', { name: locale === 'fr' ? 'Comment les poids apprennent' : 'How weights learn' })).toBeTruthy()
    expect(screen.getByText(locale === 'fr' ? /La rétropropagation calcule les gradients/ : /Backpropagation calculates gradients/).closest('details')).toBeNull()
    expect(screen.getByText(locale === 'fr' ? 'Prédictions → perte → gradients → correction des poids' : 'Predictions → loss → gradients → weight update')).toBeTruthy()
    expect(screen.queryByText(source.learning!.problem[locale])).toBeNull()
    expect(screen.queryByText(source.objective[locale])).toBeNull()
    expect(container.querySelector('details')).toBeNull()
  })

  it.each(['fr', 'en'] as const)('keeps the %s transformer concept and reused FFN visible with its explanatory drawing', locale => {
    const source = chapter('10')
    const teaching = chapterTeaching(source.id)!
    const { container } = render(<ChapterIntroduction chapter={source} locale={locale}/>)
    expect(screen.getByRole('heading', { name: teaching.concept.title[locale] })).toBeTruthy()
    expect(screen.getByText(teaching.concept.body[locale]).closest('details')).toBeNull()
    expect(screen.getByText(teaching.technique[locale], { exact: false }).closest('details')).toBeNull()
    expect(screen.getByText(chapterActivity(source.id)!.visual.caption[locale])).toBeTruthy()
    expect(container.querySelector('button')).toBeNull()
  })

  it.each(['fr', 'en'] as const)('presents the %s core concept and goal without hidden prerequisites throughout the curriculum', locale => {
    const concepts = new Map(LEARNING_CONCEPTS.map(concept => [concept.id, concept]))
    for (const source of CHAPTERS.filter(item => item.learning)) {
      const { container, unmount } = render(<ChapterIntroduction chapter={source} locale={locale}/>)
      expect(screen.getByText(source.learning!.problem[locale]).closest('details')).toBeNull()
      expect(screen.getByText(source.objective[locale]).closest('details')).toBeNull()
      if (source.number >= 3) {
        const teaching = chapterTeaching(source.id)
        if (teaching) {
          expect(screen.getByRole('heading', { name: teaching.concept.title[locale] })).toBeTruthy()
          expect(screen.getByText(teaching.concept.body[locale]).closest('details')).toBeNull()
          expect(container.querySelector('figure')).toBeTruthy()
        } else {
          for (const id of source.learning!.discovers) {
            expect(screen.getByText(concepts.get(id)!.summary[locale]).closest('details')).toBeNull()
          }
        }
      }
      expect(container.querySelector('details')).toBeNull()
      unmount()
    }
  })

  it('does not invent an introduction when a chapter has no learning material', () => {
    const { container } = render(<ChapterIntroduction chapter={{ ...chapter('21'), learning: undefined }} locale="fr"/>)
    expect(container.textContent).toBe('')
  })
})
