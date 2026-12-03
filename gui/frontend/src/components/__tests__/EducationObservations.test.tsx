import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { DatasetInspector } from '../EducationObservations'

const digit = (label: number) => ({ inputs: Array(64).fill(label), label, split: 'train' })

describe('Browse dataset examples', () => {
  it.each(['fr', 'en'] as const)('keeps %s navigation, selection and the loaded example in sync', locale => {
    const t = (fr: string, en: string) => locale === 'fr' ? fr : en
    const examples = [digit(2), digit(7), digit(9)]
    const onSelectExample = vi.fn()
    render(<DatasetInspector data={{ examples }} t={t} onSelectExample={onSelectExample}/>)
    const previous = screen.getByRole('button', { name: t('Exemple précédent', 'Previous example') }) as HTMLButtonElement
    const next = screen.getByRole('button', { name: t('Exemple suivant', 'Next example') }) as HTMLButtonElement
    const select = screen.getByRole('combobox', { name: t('Exemple à examiner', 'Example to inspect') }) as HTMLSelectElement
    expect(previous.disabled).toBe(true)
    expect(next.disabled).toBe(false)
    expect(screen.getByText(t('Exemple 1 sur 3', 'Example 1 of 3'))).toBeTruthy()

    fireEvent.click(next)
    expect(select.value).toBe('1')
    expect(previous.disabled).toBe(false)
    expect(screen.getByRole('img', { name: t('Chiffre réel 7', 'Real digit 7') })).toBeTruthy()
    expect(screen.getByText(new RegExp(t('Étiquette \\(réponse attendue\\): 7', 'Label \\(expected answer\\): 7')))).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: t('Charger cet exemple à prédire', 'Load this example for prediction') }))
    expect(onSelectExample).toHaveBeenLastCalledWith(examples[1])

    fireEvent.change(select, { target: { value: '2' } })
    expect(screen.getByText(t('Exemple 3 sur 3', 'Example 3 of 3'))).toBeTruthy()
    expect(next.disabled).toBe(true)
    fireEvent.click(previous)
    expect(select.value).toBe('1')
    expect(screen.getByRole('img', { name: t('Chiffre réel 7', 'Real digit 7') })).toBeTruthy()
  })

  it('clamps both the displayed and loaded example after a shorter response, without restoring an obsolete index', () => {
    const t = (fr: string) => fr
    const onSelectExample = vi.fn()
    const initialExamples = [digit(1), digit(3), digit(5)]
    const { rerender } = render(<DatasetInspector data={{ examples: initialExamples }} t={t} onSelectExample={onSelectExample}/>)
    fireEvent.change(screen.getByRole('combobox', { name: 'Exemple à examiner' }), { target: { value: '2' } })
    expect(screen.getByRole('img', { name: 'Chiffre réel 5' })).toBeTruthy()

    const shorterExamples = [digit(8), digit(9)]
    rerender(<DatasetInspector data={{ examples: shorterExamples }} t={t} onSelectExample={onSelectExample}/>)
    expect((screen.getByRole('combobox', { name: 'Exemple à examiner' }) as HTMLSelectElement).value).toBe('1')
    expect(screen.getByText('Exemple 2 sur 2')).toBeTruthy()
    expect(screen.getByRole('img', { name: 'Chiffre réel 9' })).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Exemple suivant' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: 'Charger cet exemple à prédire' }))
    expect(onSelectExample).toHaveBeenLastCalledWith(shorterExamples[1])

    rerender(<DatasetInspector data={{ examples: initialExamples }} t={t} onSelectExample={onSelectExample}/>)
    expect(screen.getByRole('img', { name: 'Chiffre réel 3' })).toBeTruthy()
    expect(screen.getByText('Exemple 2 sur 3')).toBeTruthy()
  })

  it('resets navigation when an empty response is followed by new examples', () => {
    const t = (_fr: string, en: string) => en
    const { rerender } = render(<DatasetInspector data={{ samples: [digit(1), digit(2)] }} t={t}/>)
    fireEvent.click(screen.getByRole('button', { name: 'Next example' }))
    rerender(<DatasetInspector data={{ samples: [] }} t={t}/>)
    expect(screen.queryByRole('combobox', { name: 'Example to inspect' })).toBeNull()
    expect(screen.queryByRole('img')).toBeNull()

    rerender(<DatasetInspector data={{ samples: [digit(4), digit(6)] }} t={t}/>)
    expect(screen.getByText('Example 1 of 2')).toBeTruthy()
    expect(screen.getByRole('img', { name: 'Real digit 4' })).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Previous example' }) as HTMLButtonElement).disabled).toBe(true)
  })
})
