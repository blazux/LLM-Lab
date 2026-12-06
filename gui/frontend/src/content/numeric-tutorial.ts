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
  'fashion', 'Extension : reconnaître des vêtements', 'Extension: recognize clothing',
  'Fashion-MNIST utilise le même format 28 × 28, avec dix catégories de vêtements. Dans Données, choisir « Fashion-MNIST · vêtements 28 × 28 » et préparer les images. Conserver le réseau à 784 entrées et 10 sorties, puis lancer une nouvelle expérience pour apprendre de nouveaux poids. Tester ensuite des images de la galerie et comparer les catégories prédites aux étiquettes attendues.',
  'Fashion-MNIST uses the same 28 × 28 format, with ten clothing categories. In Data, choose “Fashion-MNIST · clothing 28 × 28” and prepare the images. Keep the 784-input, 10-output network, then start a new experiment to learn new weights. Test images from the gallery and compare the predicted categories with the expected labels.',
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
        step('01', 'Faire entrer les pixels', 'Provide the pixels', 'Cliquer sur « + Entrée ». Dans « Éditer une brique », saisir 784 dans « Nombre d’entrées ». Les 28 × 28 pixels de l’image fournissent 784 valeurs, lues ligne par ligne.', 'Click “+ Input”. In “Edit a brick”, enter 784 in “Input features”. The image’s 28 × 28 pixels supply 784 values, read row by row.'),
        step('02', 'Ajouter 256 neurones', 'Add 256 neurons', 'Cliquer sur « + Linéaire ». Régler « Dimension d’entrée » sur 784 et « Nombre de neurones » sur 256. Dans le graphe, cliquer sur « Sortie → » de la brique Entrée, puis sur « ← Entrée » de cette couche. Cette couche calcule 256 nouvelles valeurs.', 'Click “+ Linear”. Set “Input dimension” to 784 and “Number of neurons” to 256. In the graph, click “Output →” on the Input brick, then “← Input” on this layer. This layer computes 256 new values.'),
        step('03', 'Ajouter les transformations suivantes', 'Add the next transformations', 'Cliquer sur « + Activation » et choisir « relu » dans « Fonction d’activation ». ReLU garde les valeurs positives et met les négatives à zéro. Relier la couche précédente à cette activation. Ajouter et relier ensuite : Linéaire 256 → 128, Activation relu, Linéaire 128 → 64, Activation relu. Chaque flèche indique entrées → neurones.', 'Click “+ Activation” and choose “relu” in “Activation function”. ReLU keeps positive values and sets negative values to zero. Connect the preceding layer to this activation. Then add and connect: Linear 256 → 128, Activation relu, Linear 128 → 64, Activation relu. Each arrow means inputs → neurons.'),
        step('04', 'Produire les dix scores', 'Produce the ten scores', 'Ajouter une dernière couche « Linéaire » de 64 entrées et 10 neurones, puis la relier à l’activation précédente. Terminer le réseau par cette couche 64 → 10, sans activation à la suite. Ses dix scores, ou logits, correspondent aux chiffres 0 à 9. Le chiffre prédit correspond au score le plus élevé.', 'Add a final “Linear” layer with 64 inputs and 10 neurons, then connect it to the preceding activation. End the network with this 64 → 10 layer, with no activation after it. Its ten scores, or logits, correspond to digits 0 through 9. The predicted digit is the one with the highest score.'),
      ]),
      data: section('Préparer les chiffres', 'Prepare the digits', [
        step('05', 'Préparer les exemples MNIST', 'Prepare the MNIST examples', 'Choisir « MNIST · chiffres 28 × 28 » et renseigner les champs, puis cliquer sur « Préparer et inspecter les données ». Le premier chargement récupère les images officielles. Dans l’aperçu, parcourir plusieurs images et comparer chacune avec son étiquette : le chiffre attendu.', 'Choose “MNIST · digits 28 × 28” and fill in the fields, then click “Prepare and inspect data”. The first preparation retrieves the official images. Browse several preview images and compare each with its label: the expected digit.'),
        step('variation', 'Varier les images d’entraînement', 'Vary training images', 'Cocher « Varier les images pendant l’entraînement ». Le modèle reçoit des versions déplacées de −4 à +4 pixels, tournées de −15° à +15° et réduites ou agrandies avec une échelle de 0,7 à 1,2. Ces variations s’appliquent uniquement aux exemples d’entraînement. Les images de validation et de test conservent leurs pixels. Le dessin libre est transmis au modèle sans transformation.', 'Check “Vary images during training”. The model receives versions shifted by −4 to +4 pixels, rotated by −15° to +15°, and reduced or enlarged with a scale from 0.7 to 1.2. These variations apply only to training examples. Validation and test images keep their pixels. Freehand drawings are sent to the model without transformation.'),
      ]),
      training: section('Faire apprendre le réseau', 'Train the network', [
        step('09', 'Lancer l’apprentissage', 'Start learning', 'Renseigner les réglages, puis cliquer sur « Lancer l’expérience ». Le modèle compare ses scores au chiffre attendu pour calculer une erreur, appelée perte. L’optimiseur ajuste ensuite les poids pour réduire cette perte, batch après batch.', 'Fill in the settings, then click “Run the experiment”. The model compares its scores with the expected digit to calculate an error, called loss. The optimizer then adjusts weights to reduce this loss, batch after batch.'),
      ]),
      observation: section('Regarder ce qui a été appris', 'Inspect what was learned', [
        step('curves', 'Lire les résultats', 'Read the results', 'La perte mesure l’erreur ; l’exactitude mesure la proportion de réponses correctes. Comparer l’entraînement avec la validation, qui utilise des images réservées. Si seul l’entraînement s’améliore, le modèle peut être en train de mémoriser les images vues.', 'Loss measures error; accuracy measures the fraction of correct answers. Compare training with validation, which uses held-out images. If only training improves, the model may be memorizing familiar images.'),
        step('capture', 'Suivre le calcul pour une image', 'Follow the calculation for one image', 'Une capture conserve les valeurs calculées pour une image, à une étape précise de l’entraînement. En choisir une, puis cliquer sur « Déplier la vue neuronale de cette capture ». Suivre l’image à travers les couches : leurs valeurs calculées sont les activations.', 'A capture saves the values computed for an image at a particular training step. Choose one, then click “Expand the neuron view of this capture”. Follow the image through the layers: the values they compute are the activations.'),
      ]),
      try: section('Tester le reconnaisseur', 'Test the recognizer', [
        step('10', 'Essayer une image MNIST', 'Try an MNIST image', 'Ouvrir « Choisir une image du test MNIST », charger des exemples, puis cliquer sur « Charger cet exemple à prédire ». Demander la prédiction et comparer la réponse à l’étiquette attendue. Ces images du groupe test n’ont pas servi à ajuster les poids.', 'Open “Choose an MNIST test image”, load examples, then click “Load this example for prediction”. Request a prediction and compare the answer with the expected label. These test images were not used to adjust the weights.'),
        step('11', 'Essayer un dessin libre', 'Try a freehand drawing', 'Cliquer sur « Effacer le dessin » et dessiner un chiffre. Le champ facultatif « Chiffre dessiné » indique la réponse attendue. Cliquer sur « Prédire l’exemple ». Comparer la réponse au chiffre dessiné et examiner les dix probabilités. Effacer avant chaque nouvel essai. Le modèle peut se tromper même avec une probabilité élevée.', 'Click “Clear drawing” and draw a digit. The optional “Drawn digit” field indicates the expected answer. Click “Predict the example”. Compare the answer with the drawn digit and inspect all ten probabilities. Clear before each new trial. The model can be wrong even with a high probability.'),
      ]),
    },
    fields: {
      ...commonFields,
      dataset: text('Commencer par « MNIST · chiffres 28 × 28 ». L’étiquette de chaque image est le chiffre attendu. Fashion-MNIST propose ensuite le même format avec des catégories de vêtements.', 'Begin with “MNIST · digits 28 × 28”. Each image’s label is its expected digit. Fashion-MNIST then offers the same format with clothing categories.'),
      normalization: text('Les pixels ont des valeurs de 0 à 255. Choisir « Échelle unité (0 à 1) » pour les diviser par 255. « Sans normalisation » garde leur valeur d’origine.', 'Pixel values range from 0 to 255. Choose “Unit scale (0 to 1)”: dividing by 255 brings them between 0 and 1. “No normalization” keeps the original values.'),
      train_fraction: text('Saisir 0,9 pour utiliser 90 % des 60 000 images d’entraînement officielles, soit 54 000 images. Elles servent à ajuster les poids.', 'Enter 0.9 to use 90% of the 60,000 official training images, or 54,000 images. They are used to adjust weights.'),
      validation_fraction: text('Saisir 0,1 pour réserver les 10 % restants à la validation, soit 6 000 images. Elles servent à suivre les progrès et à comparer les réglages.', 'Enter 0.1 to hold out the remaining 10% for validation, or 6,000 images. They track progress and help compare settings.'),
      test_fraction: text('Les 10 000 images du test officiel restent séparées. Elles servent à mesurer le résultat final, après le choix des réglages.', 'The 10,000 official test images remain separate. They measure the final result after settings have been chosen.'),
      epochs: text('Une époque est un passage sur tous les exemples d’entraînement. Saisir 20 époques, puis examiner les résultats.', 'One epoch is a pass through all training examples. Enter 20 epochs, then inspect the results.'),
      batch_size: text('Un batch est un groupe d’exemples utilisé pour calculer une mise à jour des poids. Essayer 128 exemples par groupe.', 'A batch is a group of examples used to calculate one weight update. Try 128 examples per group.'),
    },
  },
  '02': {
    sections: {
      network: section('Construire le réseau à entraîner', 'Build the network to train', [
        step('rebuild', 'Assembler le reconnaisseur', 'Assemble the recognizer', 'Dans le Réseau vide, ajouter une Entrée de 784 valeurs, puis les couches Linéaires 784 → 256, 256 → 128, 128 → 64 et 64 → 10. Ajouter une Activation relu après chacune des trois premières couches. Un bloc enregistré peut aussi être inséré explicitement.', 'In the empty Network, add an Input with 784 values, then Linear layers 784 → 256, 256 → 128, 128 → 64 and 64 → 10. Add an Activation relu after each of the first three layers. A saved block can also be explicitly inserted.'),
        step('output', 'Relier les calculs', 'Connect the computations', 'Dans le graphe, cliquer sur « Sortie → » d’une brique, puis sur « ← Entrée » de la suivante. Répéter pour relier chaque opération. Le réseau se termine par la couche Linéaire de dix scores. Ces scores et le chiffre attendu servent à calculer la perte : la mesure de l’erreur.', 'In the graph, click “Output →” on one brick, then “← Input” on the next. Repeat to connect every operation. The network ends with the Linear layer of ten scores. These scores and the expected digit are used to calculate loss: the error measurement.'),
      ]),
      data: section('Fixer les exemples de référence', 'Set the reference examples', [
        step('prepare', 'Préparer les images MNIST', 'Prepare the MNIST images', 'Dans Données, choisir « MNIST · chiffres 28 × 28 » et « Échelle unité (0 à 1) ». Renseigner les autres champs, puis cliquer sur « Préparer et inspecter les données ». Examiner les images et leurs étiquettes. Conserver données, fractions et graine pour comparer ensuite les réglages d’apprentissage.', 'In Data, choose “MNIST · digits 28 × 28” and “Unit scale (0 to 1)”. Fill in the other fields, then click “Prepare and inspect data”. Inspect images and labels. Keep data, fractions and seed fixed when later comparing learning settings.'),
      ]),
      training: section('Faire une première tentative avec SGD', 'Run a first attempt with SGD', [
        step('sgd', 'Lancer les corrections des poids', 'Start the weight updates', 'Dans Entraînement, choisir SGD et renseigner les réglages ci-dessous, puis cliquer sur « Lancer l’expérience ». Pour chaque batch, le modèle calcule une perte moyenne, en déduit les gradients, puis l’optimiseur corrige les poids. Une capture permet de revoir une de ces mises à jour.', 'In Training, choose SGD and fill in the settings below, then click “Run the experiment”. For each batch, the model computes a mean loss, obtains gradients from it, then the optimizer adjusts weights. A capture allows one of these updates to be replayed.'),
      ]),
      observation: section('Suivre une correction enregistrée', 'Follow a recorded update', [
        step('gradient', 'Choisir le calcul à examiner', 'Choose the computation to inspect', 'Dans Tentatives d’entraînement, aller à « Revoir un calcul enregistré » et choisir une capture d’entraînement avec une mise à jour appliquée. Les activations décrivent l’image affichée. La perte moyenne du batch sert à calculer les gradients des poids.', 'In Training attempts, go to “Replay a recorded computation” and choose a training capture with an applied update. Activations describe the displayed image. The mean batch loss is used to calculate weight gradients.'),
        step('update', 'Vérifier la mise à jour d’un poids', 'Check one weight update', 'Dans « Suivre une mise à jour », choisir une couche Linéaire, un neurone, puis une entrée. Lire le poids avant, son gradient du batch et la correction calculée. Comparer le résultat au poids après enregistré dans la capture. Avec SGD et une régularisation des poids de 0, la correction vaut −taux × gradient.', 'In “Follow one update”, choose a Linear layer, a neuron and an input. Read the weight before the update, its batch gradient and the calculated correction. Compare the result with the weight after the update recorded in the capture. With SGD and weight decay 0, the correction is −rate × gradient.'),
      ]),
      try: section('Tester le reconnaisseur entraîné', 'Test the trained recognizer', [
        step('predict', 'Tester une image MNIST', 'Test an MNIST image', 'Ouvrir « Choisir une image du test MNIST », charger des exemples, puis cliquer sur « Charger cet exemple à prédire ». Cliquer sur « Prédire l’exemple ». Comparer la réponse à l’étiquette attendue et examiner les dix probabilités. Ces images du test n’ont pas servi à ajuster les poids.', 'Open “Choose an MNIST test image”, load examples, then click “Load this example for prediction”. Click “Predict the example”. Compare the answer with the expected label and inspect all ten probabilities. These test images were not used to adjust the weights.'),
        step('draw', 'Essayer un dessin libre', 'Try a freehand drawing', 'Cliquer sur « Effacer le dessin », dessiner un chiffre, puis cliquer sur « Prédire l’exemple ». Comparer la réponse au chiffre dessiné et examiner les dix probabilités. Effacer avant chaque nouvel essai. Les pixels sont transmis sans recadrage ni recentrage ; seule la normalisation enregistrée s’applique.', 'Click “Clear drawing”, draw a digit, then click “Predict the example”. Compare the answer with the drawn digit and inspect all ten probabilities. Clear before each new trial. Pixels are sent without cropping or recentering; only the saved normalization is applied.'),
      ]),
    },
    fields: {
      ...commonFields,
      optimizer: text('Choisir SGD pour ce premier essai. Cet optimiseur corrige les poids à partir du gradient du batch et du taux d’apprentissage. SGD suit la pente mesurée à chaque étape, tandis qu’Adam s’appuie sur la tendance des pentes précédentes et adapte ses pas pour atténuer les zigzags d’un batch à l’autre.', 'Choose SGD for this first trial. This optimizer adjusts weights using the batch gradient and learning rate. SGD follows the slope measured at each step, while Adam draws on the trend of previous slopes and adjusts its steps to soften zigzags from one batch to the next.'),
      learning_rate: text('Essayer 0,05 avec SGD. Ce nombre multiplie le gradient pour déterminer la taille de la correction. Pour l’expérience facultative avec Adam, essayer 0,001.', 'Try 0.05 with SGD. This number multiplies the gradient to determine the correction size. For the optional Adam experiment, try 0.001.'),
      weight_decay: text('Saisir 0 pour suivre la correction SGD seule : poids suivant = poids précédent − taux × gradient.', 'Enter 0 to follow the SGD correction alone: next weight = previous weight − rate × gradient.'),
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
