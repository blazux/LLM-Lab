import { describe, expect, it } from 'vitest'
import { LEARNING_CONCEPTS } from '../learning-concepts'

const concept = (id: string) => LEARNING_CONCEPTS.find(item => item.id === id)!

describe('dense-model concept measurement contracts', () => {
  it('distinguishes weighted accumulation, consumed targets and mixed-precision state', () => {
    const fr = concept('budget').details.fr.join(' ')
    const en = concept('budget').details.en.join(' ')
    expect(fr).toContain('pondérée par son nombre de cibles actives')
    expect(en).toContain('weighted by its active-target count')
    expect(fr).toContain('Un token revu compte à nouveau')
    expect(en).toContain('A revisited token counts again')
    expect(fr).toContain('durée initiale')
    expect(en).toContain('original duration')
    expect(fr).toContain('prolonger le budget ne la recommence pas')
    expect(en).toContain('extending the budget does not restart it')
    expect(fr).toContain('états d’optimiseur restent ici en float32')
    expect(en).toContain('optimizer states remain float32 here')
  })

  it('states that a local mask remains dense and describes cache overflow and padding protocols', () => {
    const localFr = concept('attention-field').details.fr.join(' ')
    const localEn = concept('attention-field').details.en.join(' ')
    expect(localFr).toContain('position courante et les 3 précédentes')
    expect(localEn).toContain('current position and the 3 preceding ones')
    expect(localFr).toContain('tableau complet')
    expect(localEn).toContain('full table')
    const cacheFr = concept('kv-cache').details.fr.join(' ')
    const cacheEn = concept('kv-cache').details.en.join(' ')
    expect(cacheFr).toMatch(/compact.*causal/)
    expect(cacheEn).toContain('compact causal protocol')
    expect(cacheFr).toContain('positions à zéro')
    expect(cacheEn).toContain('positions to zero')
    expect(cacheFr).toContain('remplissage fixe')
    expect(cacheEn).toContain('Fixed padding')
  })

  it('separates quantization, kernel selection and process memory from operation measurements', () => {
    const fr = concept('profiling').details.fr.join(' ')
    const en = concept('profiling').details.en.join(' ')
    for (const word of ['int8', 'CPU', 'float32', 'SDPA', 'FlashAttention', 'RSS']) {
      expect(fr).toContain(word)
      expect(en).toContain(word)
    }
    expect(fr).toContain('depuis son démarrage')
    expect(en).toContain('since startup')
    expect(fr).toContain('mesures par opération')
    expect(en).toContain('Per-operation measurements cover only the stated computation')
    expect(fr).toContain('ne garantit pas l’utilisation de FlashAttention')
    expect(en).toContain('does not guarantee FlashAttention')
  })
})
