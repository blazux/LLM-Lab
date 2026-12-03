import { describe, expect, it } from 'vitest'
import { localizeError } from './error-messages'

describe('readable API failures', () => {
  it('gives a French action for a common training failure while preserving English when selected', () => {
    expect(localizeError('Choose normalization before starting.', 'fr')).toContain('Choisir une normalisation')
    expect(localizeError('Choose normalization before starting.', 'en')).toBe('Choose normalization before starting.')
  })
  it('keeps unknown diagnostics as text, including prototype property names and accented corpus names', () => {
    for (const diagnostic of ['constructor', '__proto__', 'Cannot load corpus café']) {
      expect(localizeError(diagnostic, 'fr')).toBe(`La demande a échoué. Détail technique : ${diagnostic}`)
    }
  })
})
