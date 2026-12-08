/** Versioned reading material; chapters never supply a graph or training settings. */
import { LANGUAGE_CHAPTERS } from './language-chapters'
import { ADVANCED_CHAPTERS } from './advanced-chapters'
import { DENSE_CHAPTERS } from './dense-chapters'
import { CHAPTER_LEARNING, type ChapterLearning } from './learning-concepts'
import { NUMERIC_TUTORIALS, numericTutorialInstructions, type NumericTutorial } from './numeric-tutorial'

export const CURRICULUM_VERSION = '6'
export type Locale = 'fr' | 'en'
export type Localized<T = string> = Record<Locale, T>

export interface ChapterFormula {
  title: Localized
  expression: string
  code: string
  explanation: Localized
}

export interface Chapter {
  id: string
  number: number
  title: Localized
  prerequisites: string[]
  availability: 'available' | 'planned'
  objective: Localized
  instructions: Localized<string[]>
  data: Localized<string[]>
  observations: Localized<string[]>
  experiments: Localized<string[]>
  usage: Localized<string[]>
  formula?: ChapterFormula[]
  learning?: ChapterLearning
  numericTutorial?: NumericTutorial
}

const text = (fr: string, en: string): Localized => ({ fr, en })
const lines = (fr: string[], en: string[]): Localized<string[]> => ({ fr, en })

const firstChapters: Chapter[] = [
  {
    id: '01', number: 1, title: text('Premier MLP', 'First MLP'), prerequisites: [], availability: 'available',
    objective: text('Construire un MLP qui apprend à reconnaître les chiffres de MNIST, puis essayer un chiffre dessiné à la main.', 'Build an MLP that learns to recognize MNIST digits, then try a hand-drawn digit.'),
    instructions: numericTutorialInstructions('01'),
    data: lines([
      'MNIST associe des images 28 × 28 à une étiquette de 0 à 9. Les 784 luminosités constituent l’entrée du réseau ; l’étiquette est la réponse attendue.',
      '54 000 images servent à apprendre et 6 000 à suivre les progrès en validation. Les 10 000 images du test officiel restent séparées. Les pixels sont ramenés entre 0 et 1.',
    ], [
      'MNIST pairs 28 × 28 images with labels from 0 to 9. The 784 brightness values form the network input; the label is the expected answer.',
      '54,000 images are used for learning and 6,000 track progress through validation. The 10,000 official test images remain separate. Pixels are scaled between 0 and 1.',
    ]),
    observations: lines([
      'La perte mesure l’erreur des réponses. Sa baisse indique que le modèle se rapproche des étiquettes attendues.',
      'La validation suit la progression sur des images qui ne servent pas à ajuster les poids.',
    ], [
      'Loss measures answer error. A decrease indicates that the model is getting closer to expected labels.',
      'Validation tracks progress on images that are not used to adjust weights.',
    ]),
    experiments: lines([
      'Modifier le nombre de neurones d’une couche et adapter la dimension d’entrée de la suivante, puis entraîner à nouveau.',
    ], [
      'Change a layer’s number of neurons and adapt the next layer’s input dimension, then train again.',
    ]),
    usage: lines([
      'Dessiner un chiffre et demander une prédiction. Examiner les dix probabilités et comparer la réponse avec le chiffre dessiné.',
      'Effacer avant chaque nouvel essai. Une probabilité élevée peut accompagner une mauvaise réponse.',
    ], [
      'Draw a digit and request a prediction. Inspect the ten probabilities and compare the answer with the drawn digit.',
      'Clear before each new attempt. A wrong answer can have a high probability.',
    ]),
    formula: [
      {
        title: text('Un neurone suivi de ReLU', 'One neuron followed by ReLU'), expression: 'z = Σᵢ wᵢxᵢ + b ; h = max(0, z)',
        code: 'z = (inputs * weights).sum() + bias\nh = torch.relu(z)',
        explanation: text('Pour un exemple, le neurone multiplie chaque entrée x par son poids w, additionne les contributions et le biais b. ReLU laisse passer la partie positive de cette somme. Une couche effectue ce calcul pour plusieurs neurones.', 'For one example, the neuron multiplies each input x by its weight w, adds the contributions and bias b. ReLU keeps the positive part of that sum. A layer performs this calculation for several neurons.'),
      },
      {
        title: text('Calculer toute une couche', 'Compute a whole layer'), expression: 'z = xWᵀ + b',
        code: 'z = torch.nn.functional.linear(x, weight, bias)',
        explanation: text('À la première couche, chaque ligne de x décrit une image avec 784 valeurs. Une couche de 256 neurones possède 256 lignes de poids et produit 256 valeurs par image. Cette écriture regroupe les sommes de tous les neurones.', 'At the first layer, each row of x describes an image with 784 values. A layer with 256 neurons has 256 weight rows and produces 256 values per image. This notation groups every neuron’s sums.'),
      },
      {
        title: text('Lire une réponse et mesurer son erreur', 'Read an answer and measure its error'), expression: 'pₖ = exp(zₖ) / Σⱼ exp(zⱼ) ; L = −log(pᵧ)',
        code: 'loss = torch.nn.functional.cross_entropy(logits, labels)\nprobabilities = torch.softmax(logits, dim=-1)',
        explanation: text('Le softmax transforme les dix scores en probabilités dont la somme vaut 1. La perte d’entropie croisée compare les scores au chiffre correct y et calcule ce passage de façon stable. La couche de sortie reste donc linéaire ; le softmax sert à afficher la réponse.', 'Softmax transforms ten scores into probabilities summing to 1. Cross-entropy compares scores with the correct digit y and performs this conversion stably. The output layer therefore remains linear; softmax is used to display the answer.'),
      },
    ],
  },
  {
    id: '02', number: 2, title: text('Comment les poids apprennent', 'How weights learn'), prerequisites: ['01'], availability: 'available',
    objective: text('Comprendre comment les batchs font évoluer les poids, lire les courbes de perte et vérifier comment un gradient devient une correction.', 'Understand how batches change weights, read loss curves and check how a gradient becomes an update.'),
    instructions: numericTutorialInstructions('02'),
    data: lines([
      'Reprendre le réseau et les données du chapitre 1. Chaque nouvel entraînement repart de poids initialisés avec la même graine.',
      'La validation suit les progrès sur de nouvelles images et ne modifie aucun poids.',
    ], [
      'Reuse the chapter 1 network and data. Each new training run starts from weights initialized with the same seed.',
      'Validation tracks progress on new images without changing any weights.',
    ]),
    observations: lines([
      'Déplacer « Capture d’entraînement » pour parcourir les mises à jour enregistrées. Lire l’époque et le numéro de mise à jour : ces batchs ne sont pas consécutifs.',
      'Choisir une couche et cliquer sur une cellule pour lire le poids avant, son gradient et le poids après. Avec SGD sans régularisation, la correction vaut −taux × gradient.',
      '« Variations entre captures » affiche la capture choisie moins la précédente. Les batchs contiennent des exemples différents ; la variation d’un gradient ne mesure pas à elle seule une amélioration.',
    ], [
      'Move “Training capture” to browse recorded updates. Read the epoch and update number: these batches are not consecutive.',
      'Choose a layer and click a cell to read its weight before the update, gradient and weight after. With SGD and no weight decay, the change is −rate × gradient.',
      '“Changes between captures” displays the selected capture minus the previous one. Batches contain different examples; a gradient change alone does not measure improvement.',
    ]),
    experiments: lines([
      'Avec SGD, relancer au taux de 0,005 au lieu de 0,05, en gardant les autres réglages. Observer les corrections des poids et la progression des pertes.',
      'Choisir ensuite Adam avec un taux de 0,001 et relancer. Garder les mêmes données, le même réseau, 3 époques et un batch de 64 pour comparer ces deux réglages d’optimisation.',
    ], [
      'With SGD, train again at rate 0.005 instead of 0.05, keeping other settings fixed. Observe weight updates and loss progression.',
      'Then choose Adam with rate 0.001 and train again. Keep the same data, network, 3 epochs and batch size 64 to compare these two optimization settings.',
    ]),
    usage: lines([
      'Choisir un entraînement enregistré pour relire ses courbes et parcourir ses captures.',
      'Relier les corrections observées à la progression de la perte sur l’entraînement et la validation.',
    ], [
      'Choose a saved training run to read its curves and browse its captures.',
      'Relate observed weight updates to loss progression on training and validation data.',
    ]),
    formula: [
      {
        title: text('Une mise à jour SGD', 'An SGD update'), expression: 'gₜ = ∂L/∂θₜ ; θₜ₊₁ = θₜ − ηgₜ',
        code: 'loss = torch.nn.functional.cross_entropy(model(inputs), labels)\noptimizer.zero_grad()\nloss.backward()\noptimizer.step()',
        explanation: text('θ désigne les paramètres, g les gradients de la perte moyenne du batch et η le taux d’apprentissage. zero_grad efface les gradients précédents, backward calcule les nouveaux gradients et step met à jour les paramètres. Cette formule décrit SGD sans momentum ni pénalité.', 'θ denotes parameters, g the gradients of mean batch loss, and η the learning rate. zero_grad clears previous gradients, backward calculates new gradients and step updates parameters. This formula describes SGD without momentum or a penalty.'),
      },
      {
        title: text('L’état d’Adam', 'Adam’s state'), expression: 'mₜ = β₁mₜ₋₁ + (1−β₁)gₜ ; vₜ = β₂vₜ₋₁ + (1−β₂)gₜ² ; θₜ = θₜ₋₁ − ηm̂ₜ/(√v̂ₜ + ε)',
        code: 'optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)\noptimizer.zero_grad()\nloss.backward()\noptimizer.step()',
        explanation: text('Adam garde des moyennes du gradient et de son carré. Les chapeaux indiquent la correction du biais initial. Ces moyennes servent à calculer la mise à jour. Pour une capture Adam, comparer les poids avant et après enregistrés ; le gradient du batch seul ne suffit pas à reconstruire cette correction.', 'Adam keeps averages of the gradient and its square. Hats indicate correction for the initial bias. These averages are used to calculate the update. For an Adam capture, compare recorded weights before and after the update; the batch gradient alone is insufficient to reconstruct that correction.'),
      },
    ],
  },
  {
    id: '03', number: 3, title: text('Construire des données', 'Build a dataset'), prerequisites: ['01', '02'], availability: 'available',
    objective: text('Constituer des exemples étiquetés à partir de dessins réalisés dans l’atelier, examiner leur préparation et adapter le reconnaisseur à ces écritures.', 'Create labeled examples from the drawings, inspect their preprocessing and adapt the recognizer to these writing styles.'),
    instructions: numericTutorialInstructions('03'),
    data: lines([
      'Le dessin est enregistré sous forme de 784 luminosités entre 0 et 255. L’outil applique la normalisation choisie aux chiffres fournis et aux ajouts, pendant l’entraînement et la prédiction.',
      'Chaque ajout conserve son groupe explicite. Les fractions répartissent les 60 000 images d’entraînement officielles entre entraînement et validation ; elles ne déplacent pas les dessins déjà affectés à Entraînement, Validation ou Test.',
      'Garder un dessin et ses copies dans un même groupe. Dessiner d’autres exemples pour la validation et le test permet de mesurer la reconnaissance au-delà des images apprises.',
      'Les données personnelles restent locales, sauf exportation ou transmission volontaire. Un petit jeu personnel décrit une écriture particulière, pas toutes les écritures possibles.',
    ], [
      'The drawing is stored as 784 brightness values between 0 and 255. The tool applies the chosen normalization to supplied digits and additions during training and prediction.',
      'Each addition keeps its explicit split. Fractions divide the 60,000 official training images between training and validation; they do not move drawings already assigned to Training, Validation or Test.',
      'Keep a drawing and its copies in one split. Drawing other examples for validation and test measures recognition beyond learned images.',
      'Personal data stays local unless explicitly exported or transmitted. A small personal dataset describes one particular handwriting style, rather than every possible writing style.',
    ]),
    observations: lines([
      'Comparer le nombre d’exemples par chiffre et par groupe. Une classe peu représentée dispose de peu d’exemples pour apprendre ou pour mesurer son résultat.',
      'Dans « Évaluation finale », chaque ligne du tableau correspond à un chiffre attendu et chaque colonne à une réponse du modèle. Repérer les chiffres souvent confondus.',
      'Une classe sans exemple dans un groupe ne peut pas y être évaluée. Avec seulement quelques dessins, une seule erreur peut modifier fortement le pourcentage de bonnes réponses.',
    ], [
      'Compare counts by digit and split. A sparsely represented class has few examples for learning or measuring its result.',
      'In “Final evaluation”, each table row is an expected digit and each column is a model answer. Identify digits that are often confused.',
      'A class without examples in a split cannot be evaluated there. With only a few drawings, one error can greatly change the percentage of correct answers.',
    ]),
    experiments: lines([
      'Ajouter plusieurs dessins d’un même chiffre dans Entraînement. Préparer les données et observer le changement des effectifs par classe. Lancer une nouvelle expérience en conservant les dessins de validation et de test, puis examiner leurs prédictions.',
      'Pour un entraînement sur les seuls ajouts, cocher « Utiliser uniquement les exemples ajoutés ». Collecter des dessins dans les trois groupes, préparer les données et lancer une nouvelle expérience. Essayer les mêmes nouveaux dessins dans Test du modèle ; les mesures globales des deux tentatives portent désormais sur des jeux de tailles différentes.',
    ], [
      'Add several drawings of one digit to Training. Prepare data and inspect the change in class counts. Run a new experiment while retaining validation and test drawings, then inspect their predictions.',
      'To train on additions alone, check “Use only added examples”. Collect drawings in all three splits, prepare data and run a new experiment. Try the same new drawings in Test the model; the two attempts’ overall measurements now cover datasets of different sizes.',
    ]),
    usage: lines([
      'Tester une écriture nouvelle dans Test du modèle. Pour transformer ensuite un dessin en exemple d’apprentissage, le réaliser dans le formulaire d’ajout avec son étiquette et le groupe Entraînement.',
      'Enregistrer le projet après la collecte. Chaque tentative conserve les données utilisées ; « Charger cette configuration dans l’atelier » permet de repartir de cette version pour une autre expérience.',
    ], [
      'Test new handwriting in Test the model. To turn a drawing into a learning example afterward, make it in the addition form with its label and the Training split.',
      'Save the project after collecting examples. Each attempt retains the data it used; “Load this configuration into the workshop” restores that version for another experiment.',
    ]),
    formula: [
      {
        title: text('Normaliser les pixels fournis', 'Normalize the supplied pixels'), expression: 'xᵢ = pixelᵢ / 255 ; x ∈ [0, 1]⁷⁸⁴',
        code: 'x = torch.as_tensor(pixels, dtype=torch.float32).reshape(-1, 784) / 255.0',
        explanation: text('Les chiffres fournis et les dessins de l’atelier utilisent des pixels bruts sur une échelle 0–255. Le choix « Échelle unité (0 à 1) » applique cette division une fois, à l’entraînement comme à la prédiction. Le choix « Sans normalisation » conserve l’échelle brute.', 'The supplied digits and workshop drawings use raw pixels on a 0–255 scale. Selecting “Unit scale (0 to 1)” applies this division once, for both training and prediction. Selecting “No normalization” keeps the raw scale.'),
      },
      {
        title: text('Exactitude par classe', 'Per-class accuracy'), expression: 'A_c = (Σᵢ 𝟙[yᵢ=c]𝟙[ŷᵢ=yᵢ]) / (Σᵢ 𝟙[yᵢ=c])',
        code: 'mask = labels == class_id\naccuracy = (predictions[mask] == labels[mask]).float().mean() if mask.any() else None',
        explanation: text('𝟙 vaut 1 lorsque sa condition est vraie et 0 sinon. On divise le nombre de prédictions correctes de la classe c par son effectif. Une classe sans exemple n’a pas d’exactitude mesurée : None signifie « non mesuré », pas zéro. Quelques exemples donnent une mesure instable.', '𝟙 is 1 when its condition is true and 0 otherwise. Divide correct predictions for class c by its count. A class with no examples has no measured accuracy: None means “not measured”, rather than zero. A few examples yield an unstable measurement.'),
      },
    ],
  },
  {
    id: '04', number: 4, title: text('Généraliser à d’autres écritures', 'Generalize to different handwriting'), prerequisites: ['01', '02', '03'], availability: 'available',
    objective: text('Comparer une référence, le dropout seul et les variations d’images seules sur MNIST et sur les mêmes dessins enregistrés.', 'Compare a baseline, dropout only and image variations only on MNIST and on the same saved drawings.'),
    instructions: numericTutorialInstructions('04'),
    data: lines([
      'Garder MNIST, les fractions 0,9 et 0,1, la normalisation entre 0 et 1 et la graine 42 pour les trois versions. Le test officiel reste séparé.',
      'La référence et le dropout seul n’utilisent aucune variation d’image. La troisième version utilise uniquement des déplacements jusqu’à 4 pixels, des rotations jusqu’à 15° et des changements de taille d’un facteur de 0,7 à 1,2 pendant l’entraînement.',
      'Les dessins de comparaison restent enregistrés localement et sont réutilisés tels quels pour les trois modèles. Ils ne servent pas à ajuster les poids. Quelques dessins donnent une observation limitée à ces exemples.',
    ], [
      'Keep MNIST, fractions 0.9 and 0.1, normalization between 0 and 1 and seed 42 for all three versions. The official test stays separate.',
      'The baseline and dropout only use no image variations. The third version uses only shifts of up to 4 pixels, rotations of up to 15° and scaling by a factor from 0.7 to 1.2 during training.',
      'Comparison drawings remain saved locally and are reused unchanged for all three models. They are not used to adjust weights. A few drawings provide an observation limited to those examples.',
    ]),
    observations: lines([
      'Les courbes comparent les trois versions sur les mêmes groupes MNIST, sans variations aléatoires ni masque de dropout pendant les mesures de fin d’époque.',
      'Une perte d’entraînement en baisse avec une perte de validation en hausse peut signaler du surapprentissage. De bons résultats MNIST avec des erreurs sur les dessins peuvent venir d’écritures différentes : position, taille ou tracé.',
      'Comparer aussi les réponses aux mêmes dessins et leurs probabilités. Ni le dropout ni les variations ne garantissent une amélioration ; une réponse très probable peut être fausse.',
    ], [
      'The curves compare all three versions on the same MNIST splits, without random image variations or dropout masking during end-of-epoch measurements.',
      'Falling training loss alongside rising validation loss can indicate overfitting. Good MNIST results with drawing errors may reflect different handwriting: position, size or strokes.',
      'Also compare predictions and probabilities on the same drawings. Neither dropout nor image variations guarantee improvement; a highly probable answer can be wrong.',
    ]),
    experiments: lines([
      'Facultatif — Repartir de « Référence », sans dropout ni variations d’images, et essayer une régularisation des poids de 0,001 au lieu de 0. Conserver les autres réglages et comparer la validation.',
      'Facultatif — Repartir de « Référence », réduire la première couche cachée de 256 à 128 neurones et régler l’entrée de la couche linéaire suivante sur 128. Garder les autres réglages et comparer les deux courbes.',
    ], [
      'Optional — Start again from “Baseline”, without dropout or image variations, and try weight decay 0.001 instead of 0. Keep other settings fixed and compare validation.',
      'Optional — Start again from “Baseline”, reduce the first hidden layer from 256 to 128 neurons and set the next linear layer’s input to 128. Keep other settings fixed and compare both curves.',
    ]),
    usage: lines([
      'Conserver les mêmes dessins de comparaison pour les trois modèles : les redessiner changerait les exemples évalués. Comparer les réponses au chiffre attendu et relever les erreurs.',
      'Utiliser la validation pour choisir les réglages, puis mesurer le résultat sur le test officiel. Si les dessins ou le test servent à choisir encore des variantes, prévoir d’autres exemples pour une mesure finale indépendante.',
    ], [
      'Keep the same comparison drawings for all three models: redrawing them would change the evaluated examples. Compare predictions with the expected digit and record errors.',
      'Use validation to choose settings, then measure the result on the official test. If drawings or test results are used to choose further variants, use other examples for an independent final measurement.',
    ]),
    formula: [
      {
        title: text('Mesurer sur de nouveaux exemples', 'Measure on new examples'), expression: 'L_eval = (1/N) Σᵢ −log p(yᵢ | xᵢ)',
        code: 'model.eval()\nwith torch.no_grad():\n    logits = model(held_out_inputs)\n    loss = torch.nn.functional.cross_entropy(logits, held_out_labels)',
        explanation: text('Le modèle ne reçoit aucune mise à jour pendant cette mesure. eval change notamment le comportement du dropout ; no_grad évite de préparer le calcul des gradients. Une moyenne porte sur les exemples effectivement évalués.', 'The model receives no update during this measurement. eval changes behavior such as dropout; no_grad avoids preparing gradient calculations. The average covers the examples actually evaluated.'),
      },
      {
        title: text('Dropout pendant l’entraînement', 'Dropout during training'), expression: 'h̃ᵢ = mᵢhᵢ/(1−p) ; mᵢ ∼ Bernoulli(1−p)',
        code: 'dropout = torch.nn.Dropout(p=0.2)\nh = dropout(h)',
        explanation: text('p est la probabilité de mise à zéro d’une activation. La division par 1−p conserve la valeur moyenne attendue pendant l’entraînement. L’évaluation utilise les activations sans masque aléatoire.', 'p is the probability of zeroing an activation. Dividing by 1−p preserves its expected average during training. Evaluation uses activations without a random mask.'),
      },
    ],
  },
]

type PlannedChapter = [number: number, titleFr: string, titleEn: string, objectiveFr: string, objectiveEn: string]
const plannedChapters: PlannedChapter[] = [
  [5, 'Prédire le prochain caractère', 'Predict the next character', 'Construire des exemples à contexte fixe et un générateur de noms fictifs.', 'Build fixed-context examples and a fictional-name generator.'],
  [6, 'Apprendre des représentations', 'Learn representations', 'Construire des embeddings et un MLP pour compléter de courtes séquences.', 'Build embeddings and an MLP to complete short sequences.'],
  [7, 'Construire un tokenizer', 'Build a tokenizer', 'Comparer caractères, octets et BPE puis construire le tokenizer du générateur.', 'Compare characters, bytes and BPE, then build the generator’s tokenizer.'],
  [8, 'Construire l’attention', 'Build attention', 'Assembler Q/K/V, scores et masque causal pour compléter de petites phrases.', 'Assemble Q/K/V, scores and a causal mask to complete short sentences.'],
  [9, 'Plusieurs regards et un ordre', 'Multiple heads and an order', 'Combiner plusieurs têtes et des positions apprises pour une autocomplétion sensible à l’ordre.', 'Combine multiple heads and learned positions for order-sensitive completion.'],
  [10, 'Assembler un premier transformer', 'Assemble a first transformer', 'Relier attention, FFN, résidus et normalisation pour construire un petit générateur GPT.', 'Connect attention, FFN, residuals and normalization to build a small GPT-style generator.'],
  [11, 'Faire apprendre un réseau profond', 'Train a deep network', 'Comparer une variante plus profonde et observer initialisation, gradients et stabilité.', 'Compare a deeper variant and inspect initialization, gradients and stability.'],
  [12, 'Choisir et préparer un corpus', 'Choose and prepare a corpus', 'Examiner provenance, licence, qualité et mélanges pour entraîner un générateur spécialisé.', 'Inspect provenance, license, quality and mixtures to train a specialized generator.'],
  [13, 'Préentraîner méthodiquement', 'Pretrain methodically', 'Construire un entraînement suivi, arrêtable et reprenable avec un budget explicite.', 'Build a monitored, stoppable and resumable training run with an explicit budget.'],
  [14, 'Comparer sans se tromper', 'Compare carefully', 'Comparer un seul changement à la fois avec les mêmes données, graines et budgets.', 'Compare one change at a time using the same data, seeds and budgets.'],
  [15, 'Normaliser et contrôler les transformations', 'Normalize and gate transformations', 'Construire RMSNorm et un FFN à porte pour une variante dense moderne.', 'Build RMSNorm and a gated FFN for a modern dense variant.'],
  [16, 'Représenter les positions avec RoPE', 'Represent positions with RoPE', 'Construire des rotations positionnelles et observer leur effet selon la longueur.', 'Build rotary positions and inspect their effects across sequence lengths.'],
  [17, 'Partager les têtes K/V', 'Share K/V heads', 'Comparer MHA, MQA et GQA ainsi que leurs dimensions et coûts K/V.', 'Compare MHA, MQA and GQA, including dimensions and K/V costs.'],
  [18, 'Choisir le champ de vision', 'Choose the attention field', 'Définir quelles couches consultent le voisinage, tout le passé ou des blocs de positions.', 'Define which layers read nearby positions, all past positions or position blocks.'],
  [19, 'Conserver le calcul pendant la génération', 'Reuse computation during generation', 'Suivre le premier calcul sur le texte de départ, puis réutiliser les clés et valeurs conservées pour générer la suite.', 'Follow the first computation on the starting text, then reuse stored keys and values to generate the continuation.'],
  [20, 'Mesurer et réduire le coût', 'Measure and reduce cost', 'Mesurer qualité, temps d’attente et mémoire en comparant précision, quantification et chemins de calcul.', 'Measure quality, waiting time and memory while comparing precision, quantization and execution paths.'],
  [21, 'Construire un MoE', 'Build an MoE', 'Assembler routeur, top-k et experts et distinguer paramètres stockés et actifs.', 'Assemble a router, top-k selection and experts, distinguishing stored and active parameters.'],
  [22, 'Faire travailler les experts', 'Train the experts', 'Observer équilibrage, concentration du routage, pertes auxiliaires et experts partagés.', 'Inspect balancing, routing concentration, auxiliary losses and shared experts.'],
  [23, 'Construire une mémoire récurrente', 'Build recurrent memory', 'Introduire état, convolution causale et DeltaNet pour construire un générateur récurrent.', 'Introduce state, causal convolution and DeltaNet to build a recurrent generator.'],
  [24, 'Combiner mémoire et attention', 'Combine memory and attention', 'Alterner mémoire et attention en séparant les documents.', 'Alternate memory and attention while keeping documents separate.'],
  [25, 'Compresser la mémoire d’attention', 'Compress attention memory', 'Construire une variante MLA documentée et comparer son cache latent à GQA.', 'Build a documented MLA variant and compare its latent cache with GQA.'],
  [26, 'Partager entre les couches', 'Share between layers', 'Partager les mêmes K/V entre plusieurs couches et suivre les connexions.', 'Share the same K/V across layers and trace the connections.'],
  [27, 'Réinjecter l’identité des tokens', 'Reinject token identity', 'Construire embeddings par couche, projections, portes et ajouts au chemin résiduel PLE.', 'Build per-layer embeddings, projections, gates and PLE residual injections.'],
  [28, 'Construire plusieurs flux résiduels', 'Build multiple residual streams', 'Assembler lectures, écritures et portes entre plusieurs flux résiduels.', 'Assemble reads, writes and gates between multiple residual streams.'],
  [29, 'Ajouter une mémoire par recherche dans une table', 'Add lookup memory', 'Construire tables de n-grammes et injections puis mesurer stockage et transferts.', 'Build n-gram tables and injections, then measure storage and transfers.'],
  [30, 'Sélectionner où porter l’attention', 'Select where to attend', 'Construire indexeur et sélection de blocs pour une attention éparse.', 'Build an indexer and block selection for sparse attention.'],
  [31, 'Explorer l’optimisation structurée', 'Explore structured optimization', 'Examiner les mises à jour matricielles et comparer Muon aux optimiseurs déjà étudiés.', 'Inspect matrix updates and compare Muon with previously studied optimizers.'],
  [32, 'Prédire plusieurs tokens', 'Predict multiple tokens', 'Construire cibles décalées, têtes et modules séquentiels avec des pertes MTP distinctes.', 'Build shifted targets, heads and sequential modules with distinct MTP losses.'],
  [33, 'Proposer puis vérifier', 'Propose then verify', 'Assembler le décodage spéculatif et mesurer acceptations, rejets et coût réel.', 'Assemble speculative decoding and measure acceptances, rejections and actual cost.'],
  [34, 'Reconstruire GPT', 'Rebuild GPT', 'Reconstruire une variante GPT-2 réduite puis étudier les mécanismes de gpt-oss.', 'Rebuild a reduced GPT-2 variant, then study gpt-oss mechanisms.'],
  [35, 'Reconstruire Llama', 'Rebuild Llama', 'Reconstruire des variantes Llama avec leurs conventions d’attention et d’experts documentées.', 'Rebuild Llama variants with their documented attention and expert conventions.'],
  [36, 'Reconstruire Gemma', 'Rebuild Gemma', 'Assembler l’ordre des couches, les normalisations, les dimensions et les partages d’une variante Gemma documentée.', 'Assemble layer order, normalization, dimensions and sharing for a documented Gemma variant.'],
  [37, 'Reconstruire Qwen', 'Rebuild Qwen', 'Comparer dense, hybride et MoE puis reconstruire une variante Qwen documentée.', 'Compare dense, hybrid and MoE designs, then rebuild a documented Qwen variant.'],
  [38, 'Apprendre à répondre', 'Learn to answer', 'Préparer démonstrations, format conversationnel et masquage de perte pour le SFT.', 'Prepare demonstrations, a conversation format and loss masking for SFT.'],
  [39, 'Adapter sans tout réentraîner', 'Adapt without retraining everything', 'Construire LoRA puis explorer QLoRA sur le modèle construit ou des poids importés volontairement.', 'Build LoRA, then explore QLoRA on the constructed model or explicitly imported weights.'],
  [40, 'Apprendre des préférences', 'Learn from preferences', 'Construire des paires de préférences, un modèle de référence et l’objectif DPO.', 'Build preference pairs, a reference model and the DPO objective.'],
  [41, 'Apprendre avec une récompense', 'Learn with a reward', 'Construire une boucle sur tâche vérifiable puis explorer GRPO et les dérives de récompense.', 'Build a loop on a verifiable task, then explore GRPO and reward failure modes.'],
  [42, 'Transmettre une capacité', 'Transfer a capability', 'Construire une distillation et comparer le petit modèle à son professeur.', 'Build a distillation experiment and compare the smaller model with its teacher.'],
  [43, 'Livrer un modèle', 'Deliver a model', 'Exporter architecture, poids, tokenizer et prétraitements puis recharger indépendamment.', 'Export architecture, weights, tokenizer and preprocessing, then reload independently.'],
  [44, 'Construire un projet', 'Build a project', 'Choisir un besoin personnel, assembler, entraîner, adapter, comparer et livrer un démonstrateur.', 'Choose a personal need, assemble, train, adapt, compare and deliver a demonstrator.'],
]

const chapterDefinitions: Chapter[] = [
  ...firstChapters,
  ...LANGUAGE_CHAPTERS,
  ...DENSE_CHAPTERS,
  ...ADVANCED_CHAPTERS,
]

export const CHAPTERS: Chapter[] = chapterDefinitions.map(chapter => ({
  ...chapter,
  ...(CHAPTER_LEARNING[chapter.id] ? { learning: CHAPTER_LEARNING[chapter.id] } : {}),
  ...(NUMERIC_TUTORIALS[chapter.id] ? { numericTutorial: NUMERIC_TUTORIALS[chapter.id] } : {}),
}))
