import { fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { CHAPTERS } from '../../content/curriculum'
import ChapterIntroduction from '../ChapterIntroduction'

describe('Explain mechanisms before building', () => {
  it('places problem and concrete goal before the first MLP explanation', () => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '01')!
    const original = JSON.stringify(chapter)
    const { container } = render(<ChapterIntroduction chapter={chapter} locale="fr"/>)
    const headings = Array.from(container.querySelectorAll('h2,h3')).map(heading => heading.textContent)
    expect(headings).toEqual(['Le problème', 'Objectif du chapitre', 'Comprendre le mécanisme'])
    expect(screen.getByText('Un MLP : un perceptron multicouche')).toBeTruthy()
    expect(screen.getByText(/Chaque connexion multiplie une entrée/)).toBeTruthy()
    expect(screen.getByRole('img', {name:'Trois entrées sont pondérées, additionnées avec un biais puis transformées par ReLU'})).toBeTruthy()
    expect(screen.getByText(/Illustration du mécanisme, sans poids ni prédictions calculés/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', {name:'Un réseau'}))
    expect(screen.getByRole('button', {name:'Un réseau'}).getAttribute('aria-pressed')).toBe('true')
    expect(screen.getByRole('img', {name:'Exemple de MLP : 784 entrées, couches cachées de 256, 128 et 64 neurones, puis 10 sorties'})).toBeTruthy()
    expect(JSON.stringify(chapter)).toBe(original)
  })

  it('keeps explanations bilingual and clearly separates illustrative values from calculated observations', () => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '01')!
    render(<ChapterIntroduction chapter={chapter} locale="en"/>)
    expect(screen.getByRole('heading', {name:'The problem'})).toBeTruthy()
    expect(screen.getByText('An MLP: a multilayer perceptron')).toBeTruthy()
    expect(screen.getByText(/Mechanism illustration without computed weights or predictions/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', {name:'A network'}))
    expect(screen.getByText(/each neuron of a linear layer receives every value/)).toBeTruthy()
  })

  it('summarizes reused MLP and attention mechanisms in the transformer lesson while allowing them to reopen', () => {
    const chapter = CHAPTERS.find(chapter => chapter.id === '10')!
    const { container } = render(<ChapterIntroduction chapter={chapter} locale="en"/>)
    expect(screen.getByText('Reuse the MLP: the FFN')).toBeTruthy()
    const mlp = screen.getByText('An MLP: a multilayer perceptron').closest('details')!
    const attention = screen.getByText('Mix positions with attention').closest('details')!
    expect(mlp.open).toBe(false)
    expect(attention.open).toBe(false)
    fireEvent.click(screen.getByText('An MLP: a multilayer perceptron'))
    // The accessible summary remains a native disclosure, rather than a locked prerequisite.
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
    expect(screen.getByText(locale === 'fr' ? 'Réutiliser le MLP : le FFN' : 'Reuse the MLP: the FFN')).toBeTruthy()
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
})
