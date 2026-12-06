import type { Localized } from './curriculum'

export const NUMERIC_TUTORIAL_STAGES = ['network', 'data', 'training', 'observation', 'try'] as const
export type NumericTutorialStage = typeof NUMERIC_TUTORIAL_STAGES[number]
export type NumericTutorialField = 'dataset' | 'normalization' | 'noise' | 'train_fraction' | 'validation_fraction' | 'test_fraction' | 'epochs' | 'batch_size' | 'learning_rate' | 'seed' | 'weight_decay' | 'optimizer' | 'device'

export interface NumericTutorialStep {
  id: string
  title: Localized
  body: Localized
}

export interface NumericTutorialSection {
  title: Localized
  steps: NumericTutorialStep[]
}

/** Reading and field help only: these values never initialize a project. */
export interface NumericTutorial {
  sections: Record<NumericTutorialStage, NumericTutorialSection>
  fields: Record<NumericTutorialField, Localized>
}

const text = (fr: string, en: string): Localized => ({ fr, en })
const step = (id: string, titleFr: string, titleEn: string, fr: string, en: string): NumericTutorialStep => ({ id, title: text(titleFr, titleEn), body: text(fr, en) })
const section = (fr: string, en: string, steps: NumericTutorialStep[]): NumericTutorialSection => ({ title: text(fr, en), steps })

export const NUMERIC_NORMALIZATION_LABELS = {
  unit: text('Échelle unité (0 à 1)', 'Unit scale (0 to 1)'),
  none: text('Sans normalisation', 'No normalization'),
}

const commonFields: NumericTutorial['fields'] = {
  dataset: text('Choisir « MNIST · chiffres 28 × 28 ». Chaque image est accompagnée du chiffre attendu : son étiquette.', 'Choose “MNIST · digits 28 × 28”. Each image comes with its expected digit: its label.'),
  normalization: text('Les pixels ont des valeurs de 0 à 255. Choisir « Échelle unité (0 à 1) » pour les diviser par 255 et les ramener entre 0 et 1. « Sans normalisation » garde les valeurs de 0 à 255.', 'Pixel values range from 0 to 255. Choose “Unit scale (0 to 1)”: dividing by 255 brings them between 0 and 1. “No normalization” keeps values from 0 to 255.'),
  noise: text('Le bruit ajoute une variation aléatoire aux valeurs d’entrée. Saisir 0 pour ce premier entraînement.', 'Noise adds a random variation to input values. Enter 0 for this first training run.'),
  train_fraction: text('Saisir 0,9 pour utiliser 54 000 des 60 000 images d’entraînement officielles : elles serviront à ajuster les poids.', 'Enter 0.9 to use 54,000 of the 60,000 official training images: they will be used to adjust weights.'),
  validation_fraction: text('Saisir 0,1 pour réserver les 6 000 autres images à la validation : elles servent à suivre les progrès pendant l’entraînement et à comparer les réglages.', 'Enter 0.1 to hold out the other 6,000 images for validation: they track progress during training and help compare settings.'),
  test_fraction: text('Les 10 000 images du test officiel restent séparées. Elles servent à mesurer le résultat final, après le choix des réglages.', 'The 10,000 official test images remain separate. They measure the final result after settings have been chosen.'),
  epochs: text('Une époque est un passage sur tous les exemples d’entraînement. Commencer par 3 époques.', 'One epoch is a pass through all training examples. Begin with 3 epochs.'),
  batch_size: text('Un batch est un groupe d’exemples utilisé pour calculer une mise à jour des poids. Essayer 64 exemples par groupe.', 'A batch is a group of examples used to calculate one weight update. Try 64 examples per group.'),
  learning_rate: text('Ce nombre règle l’ampleur des corrections des poids. Essayer 0,001 avec Adam.', 'This number controls the size of weight corrections. Try 0.001 with Adam.'),
  seed: text('La graine est le nombre de départ des tirages aléatoires, utilisés notamment pour le découpage des données. Saisir 42 ; garder la même graine pour comparer deux réglages.', 'The seed is the starting number for random draws, used for tasks such as the dataset split. Enter 42; keep the same seed when comparing two settings.'),
  weight_decay: text('Ce réglage ajoute une pénalité aux poids de grande valeur. Saisir 0 pour ce premier entraînement.', 'This setting adds a penalty to large weights. Enter 0 for this first training run.'),
  optimizer: text('L’optimiseur est la méthode qui ajuste les poids à partir des erreurs. Choisir Adam pour ce premier essai.', 'The optimizer is the method that adjusts weights using errors. Choose Adam for this first trial.'),
  device: text('Choisir où effectuer les calculs : CPU utilise le processeur ; CUDA GPU utilise une carte graphique NVIDIA compatible, si elle est disponible.', 'Choose where to run calculations: CPU uses the processor; CUDA GPU uses a compatible NVIDIA graphics card when available.'),
}

const rebuildNetwork = () => section('Reconstruire le réseau', 'Rebuild the network', [
  step('rebuild', 'Retrouver le MLP', 'Rebuild the MLP', 'Ajouter une entrée de 784 valeurs, puis des couches linéaires 784 → 256 → 128 → 64 → 10. Placer une ReLU après chacune des trois couches cachées. Dans le graphe, cliquer sur « Sortie → » d’une brique, puis sur « ← Entrée » de la suivante pour les relier. Un bloc enregistré peut aussi être inséré puis modifié.', 'Add a 784-value input, then linear layers 784 → 256 → 128 → 64 → 10. Put a ReLU after each of the three hidden layers. In the graph, click “Output →” on one brick, then “← Input” on the next to connect them. A saved block can also be inserted and edited.'),
  step('output', 'Vérifier la sortie', 'Check the output', 'Les dix sorties sont les scores des chiffres 0 à 9. Garder la dernière couche sans activation : la perte d’entropie croisée reçoit directement ces scores et les étiquettes. Les largeurs cachées restent modifiables.', 'The ten outputs are scores for digits 0 through 9. Keep the final layer without an activation: cross-entropy receives these scores and labels directly. The hidden widths remain editable.'),
])

const firstTraining = () => section('Faire apprendre les poids', 'Train the weights', [
  step('settings', 'Lancer une référence', 'Run a baseline', 'Choisir Adam et renseigner les réglages ci-dessous, puis cliquer sur « Lancer l’expérience ». Cette première tentative conserve le réseau, les données et les réglages qui serviront de référence aux variantes.', 'Choose Adam and fill in the settings below, then click “Run the experiment”. This first attempt retains the network, data and settings that will serve as the baseline for variants.'),
])

export const CHAPTER_ONE_FASHION_EXTENSION = step(
  'fashion', 'Reconnaître aussi des vêtements', 'Recognize clothing too',
  'Fashion-MNIST contient des vêtements au même format 28 × 28. Le réseau conserve 784 entrées et 10 sorties. Choisir ces données et entraîner de nouveaux poids : les dix réponses désignent alors des catégories de vêtements.',
  'Fashion-MNIST contains clothing in the same 28 × 28 format. The network keeps 784 inputs and 10 outputs. Choose this dataset and train new weights: the ten answers then identify clothing categories.',
)

export const CHAPTER_ONE_CONCLUSION = {
  title: text('Conclusion', 'Conclusion'),
  paragraphs: [
    text('Le MLP transforme les 784 pixels d’une image en dix scores. Les poids appris pendant l’entraînement déterminent ces calculs.', 'The MLP transforms an image’s 784 pixels into ten scores. The weights learned during training determine these calculations.'),
    text('Comparer les réponses aux étiquettes attendues et examiner les dix probabilités permet de repérer les réussites, les hésitations et les erreurs.', 'Comparing answers with expected labels and examining all ten probabilities helps identify correct answers, uncertainty and errors.'),
    text('Le chapitre 2 détaille comment la perte et les gradients guident la mise à jour des poids.', 'Chapter 2 explains how loss and gradients guide weight updates.'),
  ],
  extension: CHAPTER_ONE_FASHION_EXTENSION,
}

export const NUMERIC_TUTORIALS: Record<string, NumericTutorial> = {
  '01': {
    sections: {
      network: section('Construire un premier réseau', 'Build a first network', [
        step('01', 'Faire entrer les pixels', 'Provide the pixels', 'Ajouter une Entrée de 784 valeurs : les 28 × 28 pixels de l’image, lus ligne par ligne.', 'Add an Input with 784 values: the image’s 28 × 28 pixels, read row by row.'),
        step('02', 'Ajouter la première couche', 'Add the first layer', 'Ajouter une couche Linéaire de 784 entrées et 256 neurones. Relier la sortie de l’Entrée à cette couche avec « Sortie → » puis « ← Entrée ».', 'Add a Linear layer with 784 inputs and 256 neurons. Connect the Input to this layer using “Output →” then “← Input”.'),
        step('03', 'Ajouter les couches cachées', 'Add the hidden layers', 'Ajouter une Activation relu, puis Linéaire 256 → 128, Activation relu, Linéaire 128 → 64 et Activation relu. Relier chaque opération à la suivante. ReLU garde les valeurs positives et met les négatives à zéro.', 'Add an Activation relu, then Linear 256 → 128, Activation relu, Linear 128 → 64 and Activation relu. Connect each operation to the next. ReLU keeps positive values and sets negative values to zero.'),
        step('04', 'Produire les dix scores', 'Produce the ten scores', 'Terminer par une couche Linéaire 64 → 10, sans activation à la suite. Ses dix scores correspondent aux chiffres 0 à 9.', 'End with a Linear layer 64 → 10, with no following activation. Its ten scores correspond to digits 0 through 9.'),
      ]),
      data: section('Les exemples d’apprentissage', 'Learning examples', [
        step('05', 'Choisir MNIST', 'Choose MNIST', 'MNIST associe des images de chiffres à leur étiquette, le chiffre attendu. Le réseau apprend sur 54 000 images ; 6 000 autres servent à suivre ses progrès. Les pixels sont ramenés entre 0 et 1. Les données se chargent au lancement de l’entraînement.', 'MNIST pairs digit images with labels, the expected digits. The network learns from 54,000 images; another 6,000 track its progress. Pixels are scaled between 0 and 1. Data loads when training starts.'),
      ]),
      training: section('Faire apprendre le réseau', 'Train the network', [
        step('09', 'Lancer l’apprentissage', 'Start learning', 'Pour commencer, saisir 3 époques, un batch de 64 et un taux d’apprentissage de 0,001, puis lancer l’entraînement. Une époque parcourt les exemples d’entraînement ; un batch est un groupe d’exemples traité ensemble. Adam ajuste les poids pour réduire l’erreur, appelée perte.', 'Start with 3 epochs, batch size 64 and learning rate 0.001, then start training. An epoch goes through the training examples; a batch is a group processed together. Adam adjusts weights to reduce error, called loss.'),
      ]),
      observation: section('Lire le résultat', 'Read the result', [
        step('curves', 'Observer la perte', 'Observe loss', 'Une perte qui baisse indique que les réponses se rapprochent des étiquettes attendues. La validation suit la progression sur des images qui ne servent pas à ajuster les poids.', 'Falling loss indicates that answers are getting closer to the expected labels. Validation tracks progress on images that are not used to adjust weights.'),
      ]),
      try: section('Essayer le modèle', 'Try the model', [
        step('11', 'Dessiner un chiffre', 'Draw a digit', 'Dessiner un chiffre, demander sa prédiction et examiner les dix probabilités. Effacer le dessin avant chaque nouvel essai. Comparer plusieurs écritures : une réponse très probable peut aussi être fausse.', 'Draw a digit, request a prediction and inspect the ten probabilities. Clear the drawing before each new attempt. Compare different handwriting: a highly probable answer can still be wrong.'),
      ]),
    },
    fields: {
      ...commonFields,
      dataset: text('MNIST fournit des chiffres manuscrits. Fashion-MNIST fournit des vêtements au même format.', 'MNIST supplies handwritten digits. Fashion-MNIST supplies clothing in the same format.'),
      normalization: text('Les pixels sont divisés par 255 pour obtenir des valeurs entre 0 et 1.', 'Pixels are divided by 255 to obtain values between 0 and 1.'),
      train_fraction: text('54 000 images servent à ajuster les poids.', '54,000 images are used to adjust weights.'),
      validation_fraction: text('6 000 images réservées permettent de suivre l’apprentissage.', '6,000 held-out images track learning.'),
      test_fraction: text('Les 10 000 images du test officiel restent séparées de l’apprentissage.', 'The 10,000 official test images remain separate from learning.'),
      epochs: text('Une époque parcourt tous les exemples d’entraînement. Essayer 3.', 'An epoch goes through all training examples. Try 3.'),
      batch_size: text('Le nombre d’exemples traités ensemble avant une mise à jour des poids. Essayer 64.', 'The number of examples processed together before a weight update. Try 64.'),
      optimizer: text('Adam ajuste les poids pendant l’entraînement.', 'Adam adjusts weights during training.'),
      learning_rate: text('La taille des ajustements des poids. Essayer 0,001.', 'The size of weight adjustments. Try 0.001.'),
    },
  },
  '02': {
    sections: {
      network: section('Reprendre le réseau', 'Reuse the network', [
        step('reuse', 'Reprendre le réseau du chapitre 1', 'Reuse the chapter 1 network', 'Reprendre le réseau construit au chapitre 1. L’architecture et les données restent les mêmes ; un nouvel entraînement initialise de nouveaux poids avec la même graine.', 'Reuse the network built in chapter 1. The architecture and data stay the same; a new training run initializes new weights using the same seed.'),
      ]),
      data: section('Conserver les mêmes exemples', 'Keep the same examples', [
        step('prepare', 'Conserver les données de référence', 'Keep the reference data', 'Le réseau utilise les mêmes données et leur même préparation. La validation mesure la progression sur des images réservées, sans modifier les poids.', 'The network uses the same data and preparation. Validation measures progress on held-out images without changing weights.'),
      ]),
      training: section('Suivre l’apprentissage', 'Follow learning', [
        step('sgd', 'Commencer avec SGD', 'Start with SGD', 'Choisir SGD, un taux de 0,05, un batch de 64 et 3 époques, puis lancer l’entraînement. Pour chaque batch, le modèle calcule une perte moyenne, en déduit les gradients et corrige les poids. Le batch suivant utilise ces nouveaux poids.', 'Choose SGD, rate 0.05, batch size 64 and 3 epochs, then start training. For each batch, the model computes a mean loss, obtains gradients and updates weights. The next batch uses those updated weights.'),
      ]),
      observation: section('Comprendre les mises à jour', 'Understand weight updates', [
        step('curves', 'Lire la progression', 'Read training progress', 'Suivre les pertes d’entraînement et de validation. La première mesure l’erreur sur les exemples utilisés pour apprendre ; la seconde porte sur des exemples réservés.', 'Follow training and validation loss. The former measures error on examples used for learning; the latter uses held-out examples.'),
        step('gradient', 'Parcourir les mises à jour', 'Browse weight updates', 'Déplacer « Capture d’entraînement » sous les cartes. Choisir une couche et cliquer sur une cellule pour lire un poids et son gradient. L’époque et le numéro de mise à jour situent la capture ; un batch est enregistré par époque.', 'Move “Training capture” below the maps. Choose a layer and click a cell to read a weight and its gradient. The epoch and update number locate the capture; one batch is recorded per epoch.'),
        step('update', 'Relier le gradient à la correction', 'Relate the gradient to the update', 'Comparer le poids avant et après. Avec SGD sans régularisation, poids après = poids avant − taux × gradient. Le mode « Variations entre captures » montre les écarts entre deux captures espacées. Leurs batchs contiennent des exemples différents.', 'Compare the weight before and after the update. With SGD and no weight decay, weight after = weight before − rate × gradient. “Changes between captures” shows differences between two spaced captures. Their batches contain different examples.'),
      ]),
      try: section('Analyse de l’entraînement', 'Training analysis', []),
    },
    fields: {
      ...commonFields,
      optimizer: text('Choisir SGD pour ce premier essai. Cet optimiseur corrige les poids à partir du gradient du batch et du taux d’apprentissage. SGD suit la pente mesurée à chaque étape, tandis qu’Adam s’appuie sur la tendance des pentes précédentes et adapte ses pas pour atténuer les zigzags d’un batch à l’autre.', 'Choose SGD for this first trial. This optimizer adjusts weights using the batch gradient and learning rate. SGD follows the slope measured at each step, while Adam draws on the trend of previous slopes and adjusts its steps to soften zigzags from one batch to the next.'),
      learning_rate: text('Essayer 0,05 avec SGD, puis 0,001 avec Adam.', 'Try 0.05 with SGD, then 0.001 with Adam.'),
      weight_decay: text('Sans régularisation, SGD applique poids après = poids avant − taux × gradient.', 'Without weight decay, SGD applies weight after = weight before − rate × gradient.'),
    },
  },
  '03': {
    sections: {
      network: rebuildNetwork(),
      data: section('Constituer des exemples', 'Build examples', [
        step('source', 'Compléter les images MNIST', 'Supplement the MNIST images', 'Choisir « MNIST · chiffres 28 × 28 » et « Échelle unité (0 à 1) », puis renseigner les autres champs. Chaque image fournit 784 valeurs. Dans « Ajouter des exemples (facultatif) », garder « Utiliser uniquement les exemples ajoutés » décoché pour utiliser les images officielles et les dessins ajoutés.', 'Choose “MNIST · digits 28 × 28” and “Unit scale (0 to 1)”, then fill in the other fields. Each image supplies 784 values. In “Add examples (optional)”, leave “Use only added examples” unchecked to use both official images and added drawings.'),
        step('collect', 'Dessiner, étiqueter et choisir un groupe', 'Draw, label and choose a split', 'La grille 28 × 28 enregistre 784 luminosités entre 0 et 255. Dessiner un chiffre et saisir son étiquette de 0 à 9 dans « Étiquette réelle ». Choisir Entraînement pour apprendre, Validation pour comparer les réglages, ou Test pour la mesure finale. Cliquer sur « Ajouter aux données », puis répéter avec d’autres dessins. Le groupe choisi est conservé ; réserver des dessins différents à la validation et au test.', 'The 28 × 28 grid records 784 brightness values from 0 to 255. Draw a digit and enter its label from 0 to 9 in “True label”. Choose Training for learning, Validation for comparing settings, or Test for the final measurement. Click “Add to data”, then repeat with other drawings. The chosen split is retained; hold out different drawings for validation and test.'),
        step('edit', 'Vérifier et corriger les ajouts', 'Check and correct additions', 'Examiner les dessins dans la liste. Le bouton « Modifier l’exemple » permet de changer le dessin, l’étiquette ou le groupe ; cliquer ensuite sur « Enregistrer la correction ». « Annuler la correction » conserve la version précédente. Le bouton « Retirer l’exemple » supprime cet ajout.', 'Inspect drawings in the list. “Edit example” allows the drawing, label or split to be changed; then click “Save correction”. “Cancel correction” keeps the previous version. “Remove example” deletes that addition.'),
        step('prepare', 'Inspecter le jeu préparé', 'Inspect the prepared dataset', 'Cliquer sur « Préparer et inspecter les données ». Examiner les effectifs par chiffre et par groupe, puis cliquer sur « Voir les exemples ajoutés » pour vérifier les dessins et leurs étiquettes. Après un ajout ou une correction, préparer les données à nouveau pour actualiser cet aperçu.', 'Click “Prepare and inspect data”. Inspect counts by digit and split, then click “View added examples” to check the drawings and their labels. After adding or correcting an example, prepare data again to refresh this preview.'),
      ]),
      training: firstTraining(),
      observation: section('Examiner la qualité des données', 'Inspect data quality', [
        step('inspect', 'Relier une erreur à son exemple', 'Relate an error to its example', 'Dans les données de la tentative, cliquer sur « Voir les exemples ajoutés ». Choisir un dessin avec « Charger cet exemple à prédire », puis demander sa prédiction dans Test du modèle. Comparer la réponse au chiffre attendu et lire les erreurs par classe dans « Évaluation finale ».', 'In the attempt’s data, click “View added examples”. Select a drawing with “Load this example for prediction”, then request its prediction in Test the model. Compare the answer with the expected digit and read per-class errors in “Final evaluation”.'),
      ]),
      try: section('Tester les images et les dessins', 'Test images and drawings', [
        step('predict', 'Tester une image MNIST', 'Test an MNIST image', 'Ouvrir « Choisir une image du test MNIST », charger des exemples, puis cliquer sur « Charger cet exemple à prédire ». Cliquer sur « Prédire l’exemple ». Comparer la réponse à l’étiquette attendue et examiner les dix probabilités. Les images du test n’ont pas servi à ajuster les poids.', 'Open “Choose an MNIST test image”, load examples, then click “Load this example for prediction”. Click “Predict the example”. Compare the answer with the expected label and inspect all ten probabilities. Test images were not used to adjust the weights.'),
        step('draw', 'Dessiner sans ajouter aux données', 'Draw without adding to data', 'Cliquer sur « Effacer le dessin », dessiner un chiffre nouveau, puis cliquer sur « Prédire l’exemple ». Comparer la réponse au chiffre dessiné et examiner les dix probabilités. Effacer avant chaque nouvel essai. Seule la normalisation enregistrée s’applique aux pixels transmis. Les exemples d’apprentissage s’ajoutent dans le formulaire de collecte.', 'Click “Clear drawing”, draw a new digit, then click “Predict the example”. Compare the answer with the drawn digit and inspect all ten probabilities. Clear before each new trial. Only the saved normalization is applied to submitted pixels. Learning examples are added through the collection form.'),
      ]),
    },
    fields: {
      ...commonFields,
      dataset: text('Choisir « MNIST · chiffres 28 × 28 » pour compléter les images officielles avec des dessins. Chaque dessin personnel garde le groupe choisi lors de son ajout, même si les fractions changent ensuite.', 'Choose “MNIST · digits 28 × 28” to supplement official images with drawings. Each personal drawing keeps the split selected when added, even if fractions change later.'),
      noise: text('Le bruit ajoute des variations aux seuls exemples d’entraînement, avant la normalisation. Saisir 0 pour commencer avec les dessins collectés.', 'Noise adds variations only to training examples, before normalization. Enter 0 to begin with the collected drawings.'),
      train_fraction: text('Saisir 0,9 pour affecter 54 000 images MNIST à l’entraînement. Les dessins ajoutés gardent leur groupe choisi.', 'Enter 0.9 to assign 54,000 MNIST images to training. Added drawings keep their chosen split.'),
      validation_fraction: text('Saisir 0,1 pour réserver 6 000 images MNIST à la validation. Les dessins ajoutés avec le groupe Validation s’y ajoutent.', 'Enter 0.1 to hold out 6,000 MNIST images for validation. Drawings added to the Validation split join them.'),
      test_fraction: text('Les 10 000 images du test officiel restent séparées ; les dessins affectés à Test s’y ajoutent. Les effectifs préparés donnent les tailles réelles des groupes.', 'The 10,000 official test images remain separate; drawings assigned to Test join them. Prepared counts give the actual split sizes.'),
      batch_size: text('Le nombre d’exemples par mise à jour. Essayer 64, puis l’adapter à la taille réelle du groupe d’entraînement.', 'The number of examples per update. Try 64, then adapt it to the actual size of the training split.'),
    },
  },
  '04': {
    sections: {
      network: section('Construire une référence', 'Build a baseline', [
        ...rebuildNetwork().steps,
      ]),
      data: section('Séparer apprentissage et mesure', 'Separate learning and measurement', [
        step('split', 'Préparer les trois groupes MNIST', 'Prepare the three MNIST splits', 'Choisir « MNIST · chiffres 28 × 28 » et « Échelle unité (0 à 1) » : chaque image fournit 784 valeurs. Renseigner les autres champs, puis cliquer sur « Préparer et inspecter les données ». Examiner les effectifs d’entraînement, de validation et de test. Conserver données, fractions et graine pour comparer les variantes sur les mêmes groupes.', 'Choose “MNIST · digits 28 × 28” and “Unit scale (0 to 1)”: each image supplies 784 values. Fill in the other fields, then click “Prepare and inspect data”. Inspect training, validation and test counts. Keep data, fractions and seed fixed to compare variants on the same splits.'),
      ]),
      training: firstTraining(),
      observation: section('Repérer la mémorisation', 'Spot memorization', [
        step('generalize', 'Lire l’écart entre les courbes', 'Read the gap between curves', 'Comparer les pertes d’entraînement et de validation en fin d’époque. Une baisse sur l’entraînement accompagnée d’une hausse en validation peut signaler du surapprentissage : le modèle s’adapte aux exemples vus et réussit moins bien sur les images réservées.', 'Compare training and validation losses at the end of each epoch. Falling training loss alongside rising validation loss can indicate overfitting: the model adapts to familiar examples and performs worse on held-out images.'),
        step('compare', 'Comparer une seule modification', 'Compare one change', 'Après une expérience facultative, ouvrir « Comparer des entraînements (facultatif) », choisir la référence et cliquer sur « Superposer et comparer ». Lire les pertes de validation et les différences de configuration. Choisir une variante avec la validation, puis lire sa mesure sur le test dans « Évaluation finale ».', 'After an optional experiment, open “Compare training attempts (optional)”, select the baseline and click “Overlay and compare”. Read validation losses and configuration differences. Choose a variant using validation, then read its test measurement in “Final evaluation”.'),
      ]),
      try: section('Tester la variante choisie', 'Test the selected variant', [
        step('predict', 'Tester la variante sur MNIST', 'Test the variant on MNIST', 'Après avoir choisi une variante avec la validation, ouvrir « Choisir une image du test MNIST ». Charger des exemples, puis cliquer sur « Charger cet exemple à prédire » et « Prédire l’exemple ». Comparer la réponse à l’étiquette attendue et examiner les probabilités. Ces images du test n’ont pas servi à ajuster les poids.', 'After choosing a variant using validation, open “Choose an MNIST test image”. Load examples, then click “Load this example for prediction” and “Predict the example”. Compare the answer with the expected label and inspect the probabilities. These test images were not used to adjust the weights.'),
        step('draw', 'Essayer de nouvelles écritures', 'Try new handwriting', 'Cliquer sur « Effacer le dessin », dessiner un chiffre, puis cliquer sur « Prédire l’exemple ». Relever les réponses et les erreurs, puis effacer avant chaque nouvel essai. Seule la normalisation enregistrée s’applique aux pixels transmis. Une probabilité élevée peut accompagner une mauvaise réponse.', 'Click “Clear drawing”, draw a digit, then click “Predict the example”. Record answers and errors, then clear before each new trial. Only the saved normalization is applied to submitted pixels. A high probability can accompany a wrong answer.'),
      ]),
    },
    fields: {
      ...commonFields,
      weight_decay: text('Cette pénalité freine les poids de grande valeur. Saisir 0 pour la référence ; une expérience facultative comparera ce réglage à 0,01.', 'This penalty discourages large weights. Enter 0 for the baseline; an optional experiment compares this setting with 0.01.'),
    },
  },
}

/** Complete reading fallback for consumers that do not place sections beside controls. */
export function numericTutorialInstructions(chapterId: string): Localized<string[]> {
  const tutorial = NUMERIC_TUTORIALS[chapterId]
  const steps = tutorial ? NUMERIC_TUTORIAL_STAGES.flatMap(stage => tutorial.sections[stage].steps) : []
  return {
    fr: steps.map(item => `${item.title.fr}. ${item.body.fr}`),
    en: steps.map(item => `${item.title.en}. ${item.body.en}`),
  }
}
