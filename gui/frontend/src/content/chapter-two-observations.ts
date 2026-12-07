import type { Localized } from './curriculum'

const text = (fr: string, en: string): Localized => ({ fr, en })

export interface ChapterTwoObservationCopy {
  reading: {
    weights: Localized
    gradients: Localized
    orientation: Localized
    colors: Localized
    zeroBands: Localized
  }
  evolution: { title: Localized; body: Localized }
  signals: {
    title: Localized
    items: { id: string; title: Localized; body: Localized }[]
  }
  further: { body: Localized; chapterId: '11' }
}

export const CHAPTER_TWO_OBSERVATIONS: ChapterTwoObservationCopy = {
  reading: {
    weights: text(
      'Chaque case représente le poids d’une connexion, après la mise à jour ; les deux cartes repèrent la même connexion.',
      'Each cell represents one connection’s weight after the update; both maps identify the same connection.',
    ),
    gradients: text(
      'Le gradient indique comment une petite variation du poids ferait varier la perte moyenne du batch. Il est calculé avec les poids avant la correction.',
      'The gradient indicates how a small change in the weight would change mean batch loss. It is calculated using the weights before the update.',
    ),
    orientation: text(
      'Ligne : neurone de cette couche. Colonne : entrée qu’il reçoit.',
      'Row: a neuron in this layer. Column: an input it receives.',
    ),
    colors: text(
      'Orange : négatif ; cyan : positif ; sombre : proche de zéro ; gris : valeur indisponible. L’échelle reste fixée sur la première capture ; « hors échelle » indique que la valeur dépasse la limite représentée par la couleur.',
      'Orange: negative; cyan: positive; dark: near zero; gray: unavailable value. The scale stays fixed to the first capture; “outside scale” means that the value exceeds the limit represented by the color.',
    ),
    zeroBands: text(
      'Une entrée nulle sur le batch donne une colonne de gradients nuls, par exemple un pixel noir sur toutes les images ou une sortie de ReLU restée à zéro. Suivre ces bandes sur plusieurs captures.',
      'An input that is zero across the batch produces a column of zero gradients, such as a pixel that is black in every image or a ReLU output that stays zero. Follow these bands across several captures.',
    ),
  },
  evolution: {
    title: text('Quand l’apprentissage progresse', 'When learning progresses'),
    body: text(
      'En parcourant les captures, les poids évoluent par corrections successives. La progression se lit dans la tendance à la baisse des pertes d’entraînement et de validation, à l’étape 3. Les gradients fluctuent avec les images des batchs.',
      'Across captures, weights evolve through successive updates. Progress appears in the downward trend of training and validation loss in step 3. Gradients fluctuate with the images in each batch.',
    ),
  },
  signals: {
    title: text('Interpréter les difficultés', 'Interpret difficulties'),
    items: [
      {
        id: 'instability',
        title: text('Corrections instables', 'Unstable updates'),
        body: text(
          'Si gradients et corrections grossissent fortement tandis que la perte bondit, réduire le taux d’apprentissage pour un nouvel essai. Un affichage « Non fini » indique que le calcul ne donne plus un nombre utilisable : consulter le message d’erreur de l’entraînement.',
          'If gradients and updates grow sharply while loss jumps, reduce the learning rate for a new run. A “Nonfinite” display means the calculation no longer produces a usable number: inspect the training error message.',
        ),
      },
      {
        id: 'stagnation',
        title: text('Apprentissage qui stagne', 'Stalled learning'),
        body: text(
          'Si la perte stagne et que les corrections restent presque nulles sur plusieurs couches et captures, vérifier le taux et comparer les poids avant/après.',
          'If loss stalls and updates stay near zero across several layers and captures, check the learning rate and compare weights before and after updates.',
        ),
      },
      {
        id: 'validation',
        title: text('Validation qui se dégrade', 'Worsening validation'),
        body: text(
          'Si la perte d’entraînement baisse alors que la validation se dégrade durablement, les progrès ne se retrouvent pas sur les nouvelles images ; le chapitre 4 approfondit cette situation.',
          'If training loss falls while validation worsens persistently, the improvement does not carry over to new images; chapter 4 examines this situation further.',
        ),
      },
    ],
  },
  further: {
    chapterId: '11',
    body: text(
      'Le chapitre 11 approfondit l’explosion et la disparition des gradients, l’initialisation, les chemins résiduels et le clipping, qui limite la taille des gradients.',
      'Chapter 11 explores exploding and vanishing gradients, initialization, residual paths and clipping, which limits gradient size, in more detail.',
    ),
  },
}
