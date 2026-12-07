import { describe, expect, it } from 'vitest'
import { LANGUAGE_TUTORIALS } from '../language-tutorial'

describe('self-contained language tutorials 05–11', () => {
  it.each(['05', '06', '07', '08', '09', '10', '11'])('provides data, training and generation settings from an empty chapter %s', id => {
    const tutorial = LANGUAGE_TUTORIALS[id]
    const context = ['05', '06', '07'].includes(id) ? '8' : '16'
    const frData = tutorial.data.fr.join(' ')
    const enData = tutorial.data.en.join(' ')
    expect(frData).toContain(id === '05' || id === '07' ? 'noms fictifs' : 'phrases structurées')
    expect(enData).toContain(id === '05' || id === '07' ? 'fictional names' : 'structured sentences')
    expect(frData).toContain(`contexte de ${context}`)
    expect(enData).toContain(`context length ${context}`)
    expect(frData).toContain('tokenizer caractères')
    expect(enData).toContain('character tokenizer')
    expect(frData).toContain('0,7')
    expect(frData).toContain('0,15')
    expect(enData).toContain('0.7')
    expect(enData).toContain('0.15')
    expect(frData).toContain('graine de 42')
    expect(enData).toContain('seed 42')
    expect(frData).toContain('Construire le tokenizer et inspecter les données')
    expect(enData).toContain('Build tokenizer and inspect data')
    expect(frData).toContain('V')
    expect(enData).toContain('V')

    const frTraining = tutorial.training.fr.join(' ')
    const enTraining = tutorial.training.en.join(' ')
    for (const word of ['Adam', '10', '32', '42', 'CPU', 'CUDA GPU']) {
      expect(frTraining).toContain(word)
      expect(enTraining).toContain(word)
    }
    expect(frTraining).toContain(id === '07' ? '0,02' : '0,003')
    expect(enTraining).toContain(id === '07' ? '0.02' : '0.003')
    expect(frTraining).toMatch(/régularisation(?: des poids de)? 0/)
    expect(enTraining).toContain('weight decay 0')
    expect(frTraining).toContain('Lancer l’expérience')
    expect(enTraining).toContain('Run the experiment')
    const frTry = tutorial.try.fr.join(' ')
    const enTry = tutorial.try.en.join(' ')
    expect(frTry).toContain('température de 0,8')
    expect(enTry).toContain('temperature 0.8')
    expect(frTry).toMatch(/graine (?:de génération )?de 42/)
    expect(enTry).toMatch(/seed (?:of )?42/)
  })

  it('finishes the tokenizer comparison with actual BPE dimensions before training', () => {
    const tutorial = LANGUAGE_TUTORIALS['07']
    expect(tutorial.data.fr.join(' ')).toContain('terminer avec BPE')
    expect(tutorial.data.en.join(' ')).toContain('finish with BPE')
    for (const locale of ['fr', 'en'] as const) {
      expect(tutorial.data[locale].join(' ')).toContain('300')
      expect(tutorial.data[locale].join(' ')).toContain('2')
      expect(tutorial.network[locale].join(' ')).toContain('16 → V')
    }
  })

  it('keeps a unique output head and reconnects both incoming edges of the second transformer stage', () => {
    const tutorial = LANGUAGE_TUTORIALS['11']
    const fr = tutorial.network.fr.join(' ')
    const en = tutorial.network.en.join(' ')
    expect(fr).toContain('Choisir les briques du bloc')
    expect(en).toContain('Choose bricks for the block')
    expect(fr).toContain('Exclure Tokens, les embeddings, l’addition x et la tête de sortie')
    expect(en).toContain('Exclude Tokens, embeddings, addition x and the output head')
    expect(fr).toContain('premier LayerNorm de la copie et au port a')
    expect(en).toContain('copy’s first LayerNorm and to port a')
    expect(fr).toContain('Supprimer la connexion du premier z')
    expect(en).toContain('Delete the connection from the first z')
    expect(tutorial.training.fr.join(' ')).toContain('Xavier uniforme')
    expect(tutorial.training.en.join(' ')).toContain('Xavier uniform')
    expect(tutorial.training.fr.join(' ')).toMatch(/(?:limitation|clipping).*1/)
    expect(tutorial.training.en.join(' ')).toContain('gradient-size limit 1')
  })
})
