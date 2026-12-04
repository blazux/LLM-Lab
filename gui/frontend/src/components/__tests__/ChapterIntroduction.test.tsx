import { fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { CHAPTERS } from '../../content/curriculum'
import { LEARNING_CONCEPTS } from '../../content/learning-concepts'
import ChapterIntroduction from '../ChapterIntroduction'

describe('Explain mechanisms before building', () => {
  it('groups the problem, goal and visible MLP definition in a compact introduction with the network selected', () => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '01')!
    const original = JSON.stringify(chapter)
    const { container } = render(<ChapterIntroduction chapter={chapter} locale="fr"/>)
    expect(container.querySelectorAll('section')).toHaveLength(1)
    const headings = Array.from(container.querySelectorAll('h2,h3,h4')).slice(0,3).map(heading => heading.textContent)
    expect(headings).toEqual(['Le problème', 'Objectif du chapitre', 'Comprendre le MLP'])
    expect(container.querySelector('h2')).toBeNull()
    expect(screen.getByRole('heading', {name:'Le problème',level:3})).toBeTruthy()
    expect(screen.getByRole('heading', {name:'Objectif du chapitre',level:4})).toBeTruthy()
    expect(screen.getByRole('heading', {name:'Comprendre le MLP',level:3})).toBeTruthy()
    expect(screen.getByText(chapter.learning!.problem.fr)).toBeTruthy()
    expect(screen.getByText(chapter.objective.fr)).toBeTruthy()
    expect(screen.getByText(/MLP signifie « multilayer perceptron »/).closest('details')).toBeNull()
    expect(Array.from(container.querySelectorAll('details')).every(details => !details.open)).toBe(true)
    expect(screen.getByRole('button', {name:'Un réseau'}).getAttribute('aria-pressed')).toBe('true')
    const network = screen.getByRole('img', {name:'Exemple de MLP : 784 entrées, couches cachées de 256, 128 et 64 neurones, puis 10 sorties'})
    expect(network.getAttribute('width')).toBe('480')
    expect(network.getAttribute('height')).toBe('160')
    expect(network.style.maxWidth).toBe('480px')
    expect(network.classList.contains('w-full')).toBe(true)
    expect(network.getAttribute('class')).not.toContain('min-w-')
    expect(container.querySelectorAll('svg')).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', {name:'Un neurone'}))
    expect(screen.getByRole('button', {name:'Un neurone'}).getAttribute('aria-pressed')).toBe('true')
    expect(screen.getByRole('img', {name:'Trois entrées sont pondérées, additionnées avec un biais puis transformées par ReLU'})).toBeTruthy()
    expect(screen.getByText(/Chaque entrée x est multipliée par un poids w/)).toBeTruthy()
    expect(JSON.stringify(chapter)).toBe(original)
  })

  it('keeps the compact explanation bilingual and reveals additional calculations only on request', () => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '01')!
    render(<ChapterIntroduction chapter={chapter} locale="en"/>)
    expect(screen.getByRole('heading', {name:'The problem'})).toBeTruthy()
    expect(screen.getByText(/MLP stands for multilayer perceptron/).closest('details')).toBeNull()
    expect(screen.getByRole('button', {name:'A network'}).getAttribute('aria-pressed')).toBe('true')
    const details = screen.getByText('Explore further: layers, weights and ReLU').closest('details')!
    expect(details.open).toBe(false)
    fireEvent.click(details.querySelector('summary')!)
    expect(details.open).toBe(true)
    expect(within(details).getByText(/Each connection multiplies an input/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', {name:'One neuron'}))
    expect(screen.getByText(/Each input x is multiplied by a weight w/)).toBeTruthy()
    expect(screen.getByRole('img', {name:'Three inputs are weighted, summed with a bias and transformed by ReLU'})).toBeTruthy()
  })

  it('summarizes reused MLP and attention mechanisms in the transformer lesson while allowing them to reopen', () => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '10')!
    const { container } = render(<ChapterIntroduction chapter={chapter} locale="en"/>)
    expect(screen.getAllByText('Reuse the MLP: the FFN').some(element => !element.closest('details'))).toBe(true)
    const review = screen.getByText('Review: previously explored mechanisms').closest('details')!
    expect(review.open).toBe(false)
    fireEvent.click(review.querySelector('summary')!)
    expect(review.open).toBe(true)
    const mlp = screen.getByText('An MLP: a multilayer perceptron').closest('details')!
    const attention = screen.getByText('Mix positions with attention').closest('details')!
    expect(mlp.open).toBe(false)
    expect(attention.open).toBe(false)
    fireEvent.click(screen.getByText('An MLP: a multilayer perceptron'))
    // The accessible summary remains a native disclosure, rather than a locked prerequisite.
    expect(mlp.open).toBe(true)
    expect(mlp.querySelector('summary')).toBeTruthy()
    expect(mlp.querySelector('a')?.getAttribute('href')).toBe('#view=curriculum&chapter=01')
    expect(attention.querySelector('a')?.getAttribute('href')).toBe('#view=curriculum&chapter=08')
    expect(container.querySelectorAll('svg')).toHaveLength(0)
  })

  it('does not add invented introductions when a chapter has no learning material', () => {
    const { container } = render(<ChapterIntroduction chapter={{...CHAPTERS.find(chapter => chapter.id === '21')!,learning:undefined}} locale="fr"/>)
    expect(container.textContent).toBe('')
  })

  it.each(['fr', 'en'] as const)('keeps the %s overview focused on the problem and goal', locale => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '01')!
    const { container } = render(<ChapterIntroduction chapter={chapter} locale={locale} section="overview"/>)
    expect(screen.getByText(chapter.learning!.problem[locale])).toBeTruthy()
    expect(screen.getByText(chapter.objective[locale])).toBeTruthy()
    expect(screen.getByRole('heading', { name: locale === 'fr' ? 'Le problème' : 'The problem' })).toBeTruthy()
    expect(screen.getByRole('heading', { name: locale === 'fr' ? 'Objectif du chapitre' : 'Chapter objective' })).toBeTruthy()
    expect(container.querySelector('details')).toBeNull()
    const images = screen.getAllByRole('img')
    expect(images).toHaveLength(8)
    expect(images.map(image => image.getAttribute('src'))).toEqual([
      '/images/education/mnist-2.png','/images/education/mnist-3.png','/images/education/mnist-7.png','/images/education/mnist-8.png',
      '/images/education/fashion-mnist-0.png','/images/education/fashion-mnist-1.png','/images/education/fashion-mnist-7.png','/images/education/fashion-mnist-9.png',
    ])
    for (const image of images) expect(image.getAttribute('alt')!.length).toBeGreaterThan(10)
    expect(screen.getByText(locale === 'fr' ? 'Pantalon' : 'Trousers')).toBeTruthy()
    expect(container.querySelectorAll('svg')).toHaveLength(0)
    expect(screen.queryByText(locale === 'fr' ? 'Un MLP : un perceptron multicouche' : 'An MLP: a multilayer perceptron')).toBeNull()
  })

  it.each(['fr', 'en'] as const)('separates the %s concepts from the overview without repeating the lesson', locale => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '01')!
    render(<>
      <ChapterIntroduction chapter={chapter} locale={locale} section="overview"/>
      <ChapterIntroduction chapter={chapter} locale={locale} section="concepts"/>
    </>)
    const mechanisms = screen.getByRole('region', { name: locale === 'fr' ? 'Comprendre le MLP' : 'Understand the MLP' })
    const disclosure = within(mechanisms).getByText(locale === 'fr' ? 'Comprendre le MLP' : 'Understand the MLP').closest('details')!
    expect(disclosure.open).toBe(true)
    expect(within(mechanisms).queryByText(chapter.learning!.problem[locale])).toBeNull()
    expect(within(mechanisms).queryByText(chapter.objective[locale])).toBeNull()
    expect(screen.getAllByText(chapter.learning!.problem[locale])).toHaveLength(1)
    expect(screen.getAllByText(chapter.objective[locale])).toHaveLength(1)
    const mlp = screen.getAllByText(locale === 'fr' ? 'Un MLP : un perceptron multicouche' : 'An MLP: a multilayer perceptron')
    expect(mlp).toHaveLength(1)
    expect(mlp[0].closest('details')!.open).toBe(true)
    expect(within(mechanisms).getByRole('img')).toBeTruthy()
    fireEvent.click(within(mechanisms).getByRole('button', { name: locale === 'fr' ? 'Un réseau' : 'A network' }))
    expect(within(mechanisms).getByRole('img').getAttribute('aria-label')).toContain(locale === 'fr' ? 'Exemple de MLP' : 'Example MLP')
    fireEvent.click(disclosure.querySelector('summary')!)
    expect(disclosure.open).toBe(false)
  })

  it.each(['fr', 'en'] as const)('preserves the complete %s language introduction by default', locale => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '10')!
    const { container, rerender } = render(<ChapterIntroduction chapter={chapter} locale={locale}/>)
    const completeIntroduction = container.innerHTML
    expect(screen.getByText(chapter.learning!.problem[locale])).toBeTruthy()
    expect(screen.getByText(chapter.objective[locale])).toBeTruthy()
    expect(screen.getAllByText(locale === 'fr' ? 'Réutiliser le MLP : le FFN' : 'Reuse the MLP: the FFN').some(element => !element.closest('details'))).toBe(true)
    rerender(<ChapterIntroduction chapter={chapter} locale={locale} section="all"/>)
    expect(container.innerHTML).toBe(completeIntroduction)

    rerender(<ChapterIntroduction chapter={chapter} locale={locale} section="concepts"/>)
    const disclosure = screen.getByText(locale === 'fr' ? 'Comprendre le mécanisme' : 'Understand the mechanism').closest('details')!
    expect(disclosure.open).toBe(true)
    expect(screen.queryByText(chapter.learning!.problem[locale])).toBeNull()
    expect(screen.queryByText(chapter.objective[locale])).toBeNull()
  })

  it.each(['fr', 'en'] as const)('opens newly discovered %s training concepts while keeping reused concepts closed', locale => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '02')!
    const { rerender } = render(<ChapterIntroduction chapter={chapter} locale={locale} section="concepts"/>)
    const title = locale === 'fr' ? 'Comprendre le mécanisme' : 'Understand the mechanism'
    const disclosure = screen.getByText(title).closest('details')!
    expect(disclosure.open).toBe(true)
    const training = screen.getByText(locale === 'fr' ? 'Apprendre en corrigeant les poids' : 'Learn by adjusting weights').closest('details')!
    expect(training.open).toBe(true)
    const reusedMLP = screen.getByText(locale === 'fr' ? 'Un MLP : un perceptron multicouche' : 'An MLP: a multilayer perceptron').closest('details')!
    expect(reusedMLP.open).toBe(false)

    rerender(<ChapterIntroduction chapter={{ ...chapter, learning: { ...chapter.learning!, discovers: [] } }} locale={locale} section="concepts"/>)
    expect(screen.getByText(title).closest('details')!.open).toBe(false)
    expect(screen.queryByText(locale === 'fr' ? 'Apprendre en corrigeant les poids' : 'Learn by adjusting weights')).toBeNull()
    expect(screen.getByText(locale === 'fr' ? 'Un MLP : un perceptron multicouche' : 'An MLP: a multilayer perceptron').closest('details')!.open).toBe(false)
  })

  it.each(['fr', 'en'] as const)('shows discovered definitions directly and keeps computations, formulas and reminders optional throughout the %s curriculum', locale => {
    const concepts = new Map(LEARNING_CONCEPTS.map(concept => [concept.id, concept]))
    for (const chapter of CHAPTERS.filter(chapter => chapter.learning)) {
      const { container, unmount } = render(<ChapterIntroduction chapter={chapter} locale={locale} section="all"/>)
      expect(container.querySelector('h2')).toBeNull()
      expect(screen.getByRole('heading', {name:locale === 'fr'?'Le problème':'The problem',level:3})).toBeTruthy()
      expect(screen.getByRole('heading', {name:locale === 'fr'?'Objectif du chapitre':'Chapter objective',level:4})).toBeTruthy()
      expect(screen.getAllByText(chapter.learning!.problem[locale]).some(element => !element.closest('details'))).toBe(true)
      expect(screen.getAllByText(chapter.objective[locale]).some(element => !element.closest('details'))).toBe(true)
      for (const id of chapter.learning!.discovers) {
        const concept = concepts.get(id)!
        expect(concept).toBeDefined()
        expect(screen.getAllByText(concept.summary[locale]).some(element => !element.closest('details'))).toBe(true)
        for (const paragraph of concept.details[locale]) {
          expect(screen.getAllByText(paragraph).some(element => !!element.closest('details'))).toBe(true)
        }
      }
      for (const id of chapter.learning!.reuses) {
        const concept = concepts.get(id)!
        expect(screen.getAllByText(concept.summary[locale]).some(element => !!element.closest('details'))).toBe(true)
      }
      for (const details of container.querySelectorAll('details')) expect(details.open).toBe(false)
      if (chapter.formula?.length) {
        const formulas = screen.getByText(locale === 'fr'?'Formules et code du chapitre':'Chapter formulas and code').closest('details')!
        expect(formulas.open).toBe(false)
        fireEvent.click(formulas.querySelector('summary')!)
        expect(formulas.open).toBe(true)
        const code = Array.from(formulas.querySelectorAll('pre')).map(element => element.textContent)
        for (const formula of chapter.formula) expect(code).toContain(formula.code)
      }
      expect(container.querySelectorAll('svg')).toHaveLength(chapter.number === 1 ? 1 : 0)
      unmount()
    }
  })
})
