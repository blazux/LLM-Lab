import type { Localized } from './curriculum'

export interface CurriculumTheme {
  id: string
  title: Localized
  description: Localized
  chapterIds: string[]
}

const text = (fr: string, en: string): Localized => ({ fr, en })
const chapters = (first: number, last: number) => Array.from({ length: last - first + 1 }, (_, index) => String(first + index).padStart(2, '0'))

export const CURRICULUM_THEMES: CurriculumTheme[] = [
  {
    id: 'foundations', title: text('Les bases de l’apprentissage', 'Learning foundations'),
    description: text('Construire un premier réseau, faire apprendre ses poids et comprendre le rôle des données.', 'Build a first network, train its weights and understand the role of data.'),
    chapterIds: chapters(1, 4),
  },
  {
    id: 'language', title: text('Représenter le langage', 'Represent language'),
    description: text('Passer du texte aux tokens et aux représentations apprises.', 'Move from text to tokens and learned representations.'),
    chapterIds: chapters(5, 7),
  },
  {
    id: 'transformer', title: text('Construire un transformer', 'Build a transformer'),
    description: text('Assembler attention, têtes, positions et blocs profonds.', 'Assemble attention, heads, positions and deep blocks.'),
    chapterIds: chapters(8, 11),
  },
  {
    id: 'method', title: text('Données et méthode d’entraînement', 'Data and training methods'),
    description: text('Préparer un corpus, conduire l’apprentissage et comparer les expériences.', 'Prepare a corpus, conduct training and compare experiments.'),
    chapterIds: chapters(12, 14),
  },
  {
    id: 'attention-variants', title: text('Faire évoluer le transformer', 'Evolve the transformer'),
    description: text('Étudier la normalisation, les positions et les variantes de l’attention.', 'Study normalization, positions and attention variants.'),
    chapterIds: chapters(15, 18),
  },
  {
    id: 'inference', title: text('Exécuter et mesurer', 'Run and measure'),
    description: text('Réutiliser les calculs et mesurer le temps, la mémoire et les différences de résultats.', 'Reuse computation and measure time, memory and output differences.'),
    chapterIds: chapters(19, 20),
  },
  {
    id: 'advanced-mechanisms', title: text('Architectures et mécanismes avancés', 'Advanced architectures and mechanisms'),
    description: text('Explorer les experts, les mémoires, le partage des calculs et la prédiction de plusieurs tokens.', 'Explore experts, memory, shared computation and multi-token prediction.'),
    chapterIds: chapters(21, 33),
  },
  {
    id: 'families', title: text('Les familles de modèles', 'Model families'),
    description: text('Composer les architectures caractéristiques de GPT, Llama, Gemma et Qwen.', 'Compose the characteristic architectures of GPT, Llama, Gemma and Qwen.'),
    chapterIds: chapters(34, 37),
  },
  {
    id: 'adaptation', title: text('Adapter un modèle', 'Adapt a model'),
    description: text('Apprendre des réponses, des préférences et des récompenses, puis transmettre une capacité.', 'Learn from answers, preferences and rewards, then transfer a capability.'),
    chapterIds: chapters(38, 42),
  },
  {
    id: 'delivery', title: text('Livrer et construire un projet', 'Deliver and build a project'),
    description: text('Exporter un modèle et l’utiliser dans un démonstrateur.', 'Export a model and use it in a demonstrator.'),
    chapterIds: chapters(43, 44),
  },
]

export function getChapterTheme(chapterId: string): CurriculumTheme | undefined {
  return CURRICULUM_THEMES.find(theme => theme.chapterIds.includes(chapterId))
}
