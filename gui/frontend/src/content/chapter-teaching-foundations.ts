import type { Localized } from './curriculum'
import type { ChapterTeaching } from './chapter-teaching'

const text = (fr: string, en: string): Localized => ({ fr, en })
const option = (fr: string, en: string, bodyFr: string, bodyEn: string) => ({ title: text(fr, en), body: text(bodyFr, bodyEn) })
const guide = (whatFr: string, whatEn: string, interpretFr: string, interpretEn: string, watchFr: string, watchEn: string) => ({ what: text(whatFr, whatEn), interpret: text(interpretFr, interpretEn), watch: text(watchFr, watchEn) })
const relu = option('ReLU', 'ReLU', 'ReLU garde les valeurs positives et met les négatives à zéro. Cette transformation simple permet au réseau d’apprendre des relations non linéaires ; certaines activations deviennent nulles.', 'ReLU keeps positive values and sets negative ones to zero. This simple transformation lets the network learn nonlinear relationships; some activations become zero.')
const gelu = option('GELU', 'GELU', 'GELU atténue les valeurs avec une transition progressive autour de zéro. Elle est courante dans les FFN de transformers ; sa différence avec ReLU se compare sur les mêmes données.', 'GELU attenuates values through a smooth transition around zero. It is common in transformer FFNs; compare it with ReLU on the same data.')

export const FOUNDATION_TEACHING: Record<string, ChapterTeaching> = {
  '05': {
    concept: {
      title: text('Prédire la suite d’un texte', 'Predict the continuation of text'),
      body: text('Un modèle de langage apprend quels tokens peuvent suivre un contexte. Ici, un token est un caractère : les noms fournis créent de nombreux exemples « début du nom → caractère suivant ». Répéter cette prédiction permet de produire une suite.', 'A language model learns which tokens can follow a context. Here, each token is a character: the supplied names produce many “name prefix → next character” examples. Repeating this prediction produces a continuation.'),
    },
    technique: text('Le one-hot représente chaque caractère par une case active dans le vocabulaire. Le contexte est aplati puis traité par le MLP. L’entropie croisée ajuste ses poids à partir du prochain caractère attendu.', 'One-hot represents each character with one active vocabulary entry. The context is flattened and processed by the MLP. Cross-entropy adjusts its weights using the expected next character.'),
    options: {
      'sampling:greedy': option('Choisir le plus probable', 'Choose the most likely token', 'Une température de 0 choisit le token le plus probable à chaque étape. Un même modèle et un même préfixe donnent alors la même continuation.', 'Temperature 0 chooses the most likely token at each step. The same model and prefix then produce the same continuation.'),
      'sampling:temperature': option('Tirer parmi les propositions', 'Sample from the proposals', 'Une température positive permet un tirage. Une valeur plus élevée répartit davantage les chances entre les candidats : les suites varient, avec un risque accru de propositions peu plausibles.', 'A positive temperature enables sampling. A higher value spreads chances more broadly among candidates: continuations vary, with greater risk of implausible proposals.'),
      'activation:relu': relu,
    },
    observations: {
      data: guide('Le contexte contient les identifiants lus par le MLP ; la cible est le prochain caractère attendu.', 'The context contains the IDs read by the MLP; the target is the expected next character.', 'Un même caractère conserve le même identifiant dans ce vocabulaire. Le remplissage permet de représenter les débuts de noms courts.', 'A character keeps the same ID in this vocabulary. Padding represents short name prefixes.', 'Une cible incorrecte apprend une association incorrecte ; vérifier les morceaux de texte, au-delà de leurs numéros.', 'An incorrect target teaches an incorrect association; check the text pieces as well as their numbers.'),
      generation: guide('Le curseur parcourt les tokens générés et leurs candidats ; les barres donnent les probabilités du prochain token.', 'The slider browses generated tokens and their candidates; bars show next-token probabilities.', 'Après apprentissage, les suites devraient davantage ressembler aux noms du corpus. Le token de fin peut arrêter la génération.', 'After learning, continuations should more closely resemble corpus names. An end token can stop generation before the budget.', 'Des répétitions ou une forte confiance sur une suite étrange invitent à examiner les préfixes et la validation ; varier la température change le tirage, pas les poids.', 'Repetition or confidence in an odd continuation calls for inspecting prefixes and validation; changing temperature changes sampling, not weights.'),
    },
  },
  '06': {
    concept: {
      title: text('Apprendre une représentation des tokens', 'Learn token representations'),
      body: text('Le one-hot distingue les tokens sans décrire de relations entre eux. Un embedding associe à chaque token un petit vecteur ajusté par l’apprentissage : des coordonnées réutilisées à toutes ses occurrences.', 'One-hot distinguishes tokens without describing relationships between them. An embedding assigns each token a small vector adjusted through learning: coordinates reused at every occurrence.'),
    },
    technique: text('Une table d’embeddings remplace le one-hot. Le MLP reçoit les vecteurs du contexte et apprend la même tâche de prédiction suivante ; les gradients modifient aussi les lignes de la table utilisées par les exemples.', 'An embedding table replaces one-hot. The MLP receives the context vectors and learns the same next-token task; gradients also update the table rows used by the examples.'),
    observations: {
      data: guide('Les tokens du contexte et la cible décrivent le même problème de prédiction qu’au chapitre 5.', 'Context tokens and the target describe the same prediction problem as chapter 5.', 'Les identifiants choisissent des lignes de la table ; ils ne sont pas eux-mêmes les coordonnées des embeddings.', 'IDs select table rows; they are not themselves embedding coordinates.', 'Après un changement de vocabulaire, ses dimensions doivent encore correspondre à la table et aux scores de sortie.', 'After changing vocabulary, its size must still match the table and output scores.'),
      mechanism: guide('Dans la carte d’embeddings, une ligne correspond à une position du contexte et une colonne à une coordonnée du vecteur.', 'In the embedding map, a row is one context position and a column is one vector coordinate.', 'Un même token utilise le même vecteur. Parcourir les captures montre comment ses coordonnées évoluent avec l’apprentissage.', 'The same token uses the same vector. Browsing captures shows how its coordinates evolve during learning.', 'Des coordonnées proches ne suffisent pas à établir une proximité de sens ; relier les changements aux prédictions et à la validation.', 'Nearby coordinates do not establish semantic similarity on their own; relate changes to predictions and validation.'),
    },
  },
  '07': {
    concept: {
      title: text('Choisir les unités que le modèle lira', 'Choose the units the model will read'),
      body: text('Un tokenizer découpe le texte en tokens et leur attribue des identifiants. Le choix du découpage change la longueur des suites et la taille du vocabulaire. Le décodage doit permettre de retrouver le texte représenté.', 'A tokenizer splits text into tokens and assigns IDs. Tokenization changes sequence length and vocabulary size. Decoding should recover the represented text.'),
    },
    technique: text('L’expérience compare caractères, octets UTF-8 et BPE sur les mêmes textes. BPE part des octets et apprend à fusionner des paires fréquentes dans les documents d’entraînement ; aucun réseau de langage n’est entraîné ici.', 'The experiment compares characters, UTF-8 bytes and BPE on the same texts. BPE starts with bytes and learns to merge frequent pairs in training documents; no language network is trained here.'),
    options: {
      'tokenizer:character': option('Caractères', 'Characters', 'Un token représente un caractère rencontré à l’apprentissage. Le découpage est facile à lire, mais un caractère absent du vocabulaire devient inconnu.', 'A token represents one character seen during fitting. Tokenization is easy to read, but a character absent from the vocabulary becomes unknown.'),
      'tokenizer:byte': option('Octets UTF-8', 'UTF-8 bytes', 'Le vocabulaire de départ couvre les 256 octets. Tout texte UTF-8 peut être représenté ; un caractère accentué peut demander plusieurs tokens.', 'The initial vocabulary covers all 256 bytes. Any UTF-8 text can be represented; an accented character may require several tokens.'),
      'tokenizer:bpe': option('BPE', 'BPE', 'BPE fusionne les paires fréquentes pour représenter certains morceaux avec moins de tokens. Le vocabulaire grandit ; les fusions apprises dépendent des textes d’entraînement.', 'BPE merges frequent pairs to represent some pieces with fewer tokens. Vocabulary grows; learned merges depend on training texts.'),
    },
    observations: {
      data: guide('Les cases montrent les morceaux et leurs identifiants ; le curseur BPE rejoue une fusion réellement apprise.', 'Cells show pieces and their IDs; the BPE slider replays an actually learned merge.', 'Une fusion réduit le nombre de tokens lorsqu’elle rencontre sa paire dans ce texte. Comparer les découpages sur le même texte et vérifier sa reconstruction.', 'A merge reduces token count when its pair occurs in this text. Compare tokenizations on the same text and check reconstruction.', 'Des octets peuvent être illisibles séparément ; le texte décodé complet fait référence. Des tokens inconnus peuvent modifier la reconstruction.', 'Individual bytes may be unreadable; use the complete decoded text as reference. Unknown tokens can change reconstruction.'),
      mechanism: guide('Le texte reconstruit est le décodage des identifiants produits par le tokenizer.', 'The reconstructed text decodes the IDs produced by the tokenizer.', 'Retrouver le texte de départ confirme ce trajet texte → identifiants → texte.', 'Recovering the input text confirms the text → IDs → text round trip.', 'Une différence demande d’examiner les tokens inconnus et le texte utilisé pour construire le vocabulaire.', 'A difference calls for inspecting unknown tokens and the text used to fit vocabulary.'),
    },
  },
  '08': {
    concept: {
      title: text('Mélanger l’information du contexte', 'Mix information from context'),
      body: text('L’attention permet à une position de combiner les informations d’autres positions. Une requête Q compare ce qu’elle cherche aux clés K ; les valeurs V fournissent les informations à mélanger.', 'Attention lets a position combine information from other positions. A query Q compares what it seeks with keys K; values V provide the information to mix.'),
    },
    technique: text('Les scores QK deviennent des poids par softmax, après application d’un masque causal. Ce masque interdit de lire les tokens futurs pendant la prédiction ; les poids servent ensuite à combiner V.', 'QK scores become weights through softmax after applying a causal mask. The mask prevents reading future tokens during prediction; the weights then combine V.'),
    observations: {
      mechanism: guide('Dans la carte Softmax, les lignes sont les positions qui interrogent et les colonnes celles qu’elles peuvent lire.', 'In the Softmax map, rows are querying positions and columns are positions they can read.', 'Chaque ligne répartit son poids entre les positions autorisées. Scores QK, poids d’attention et scores du prochain token ont des rôles différents.', 'Each row distributes weight over allowed positions. QK scores, attention weights and next-token scores describe different computations.', 'Après softmax, les positions futures doivent recevoir zéro. Relier une carte concentrée ou diffuse aux prédictions pour juger son effet.', 'Future positions must receive zero weight after softmax. Judge concentrated or diffuse maps alongside predictions; a map alone does not explain an answer.'),
    },
  },
  '09': {
    concept: {
      title: text('Plusieurs lectures du même contexte', 'Several readings of the same context'),
      body: text('Plusieurs têtes d’attention calculent des mélanges en parallèle sur des coordonnées différentes. Les positions apportent l’ordre des tokens, afin de distinguer des textes contenant les mêmes éléments dans un ordre différent.', 'Multiple attention heads compute parallel mixtures over different coordinates. Positions supply token order, distinguishing texts containing the same elements in a different order.'),
    },
    technique: text('Des embeddings de positions sont additionnés aux embeddings de tokens. Q, K et V sont séparés en têtes, puis les résultats sont réunis et projetés vers la représentation commune.', 'Position embeddings are added to token embeddings. Q, K and V are split into heads, then results are joined and projected into the common representation.'),
    options: {
      'heads:single': option('Une tête', 'One head', 'Une tête produit une seule répartition d’attention par requête. Elle sert de référence pour observer ce que change la séparation de la représentation.', 'One head produces one attention distribution per query. It provides a baseline for observing the effect of splitting the representation.'),
      'heads:multi': option('Plusieurs têtes', 'Multiple heads', 'Les têtes peuvent apprendre des mélanges différents. À largeur totale inchangée, augmenter leur nombre réduit la largeur de chacune ; cette séparation ne garantit pas des rôles distincts.', 'Heads can learn different mixtures. At fixed total width, more heads make each head narrower; this split does not guarantee distinct roles.'),
    },
    observations: {
      mechanism: guide('Dans Softmax, une ligne est une requête et une colonne une clé. Les autres opérations montrent leurs coordonnées calculées.', 'In Softmax, a row is a query and a column a key. Other operations show their computed coordinates.', 'Comparer les mêmes positions entre têtes et après permutation du texte montre les calculs liés à l’ordre.', 'Comparing the same positions across heads and after permuting text reveals order-related computations.', 'La largeur totale doit être divisible par le nombre de têtes. Une erreur de dimensions demande de vérifier découpage et réunion.', 'Total width must be divisible by head count. A shape error calls for checking splitting and joining.'),
    },
  },
  '10': {
    concept: {
      title: text('Composer un bloc transformer', 'Compose a transformer block'),
      body: text('Un bloc transformer combine deux transformations : l’attention échange des informations entre positions, puis le FFN transforme chaque position séparément. Le chemin résiduel ajoute une correction à la représentation reçue.', 'A transformer block combines two transformations: attention exchanges information between positions, then the FFN transforms each position independently. The residual path adds a correction to the incoming representation.'),
    },
    technique: text('Le bloc applique une normalisation avant chaque transformation, conserve les additions résiduelles et utilise un FFN non linéaire. Ces chemins permettent d’empiler des transformations tout en conservant une voie directe pour les valeurs et les gradients.', 'The block normalizes before each transformation, retains residual additions and uses a nonlinear FFN. These paths let transformations stack while retaining a direct route for values and gradients.'),
    options: { 'activation:relu': relu, 'activation:gelu': gelu },
    observations: {
      mechanism: guide('La carte montre la sortie de la normalisation ou de l’addition choisie : lignes pour les positions, colonnes pour les coordonnées.', 'The map shows the selected operation’s output: normalization or addition. Rows are positions and columns are coordinates.', 'Le FFN conserve les positions ; le résidu conserve leur largeur. Suivre une position dans ces opérations relie le schéma au calcul.', 'The FFN preserves positions; the residual preserves their width to add its update. Following a position through these operations connects diagram and computation.', 'Une addition exige des formes identiques. Une baisse de perte sur les textes réservés aide à juger la composition obtenue.', 'Addition requires identical shapes. Lower loss on held-out texts helps assess the resulting composition.'),
    },
  },
  '11': {
    concept: {
      title: text('Faire circuler les gradients en profondeur', 'Carry gradients through depth'),
      body: text('Empiler des blocs allonge les transformations et le chemin des gradients. Des gradients très atténués peuvent freiner l’apprentissage ; des gradients qui s’amplifient peuvent produire des corrections instables.', 'Stacking blocks lengthens transformations and gradient paths. Strongly attenuated gradients can slow learning; amplified gradients can produce unstable updates.'),
    },
    technique: text('L’expérience compare plusieurs profondeurs, avec chemins résiduels et normalisation. L’initialisation choisit l’échelle de départ ; le clipping limite la norme globale des gradients avant la correction des poids.', 'The experiment compares depths while using residual paths and normalization. Initialization sets the starting scale; clipping limits the global gradient norm before weight updates.'),
    options: {
      'initialization:default': option('Initialisation standard', 'Standard initialization', 'Les couches utilisent leur initialisation PyTorch habituelle. Cette référence permet de comparer un autre choix en conservant architecture, données et graine.', 'Layers use their usual PyTorch initialization. This baseline allows another choice to be compared with matching architecture, data and seed.'),
      'initialization:xavier': option('Xavier', 'Xavier', 'Xavier règle l’échelle des poids à partir des largeurs d’entrée et de sortie. Elle vise une circulation raisonnable des valeurs au départ, à évaluer avec l’activation choisie.', 'Xavier sets weight scale using input and output widths. It aims for reasonable initial value propagation, to be assessed with the chosen activation.'),
      'initialization:kaiming': option('Kaiming', 'Kaiming', 'Kaiming adapte l’échelle de départ à une transformation de type ReLU. Son intérêt se compare avec les activations et les profondeurs réellement utilisées.', 'Kaiming adapts the initial scale to a ReLU-like transformation. Assess its benefit with the activations and depths actually used.'),
      'training:gradient_clip': option('Clipping de norme', 'Norm clipping', 'Au-delà du seuil global, les gradients sont tous réduits par un même facteur. Cela limite une correction trop grande ; les gradients affichés dans les captures précèdent cette réduction.', 'Above the global threshold, all gradients are reduced by one factor. This limits excessive updates; captured gradients are displayed before this reduction.'),
    },
    observations: {
      mechanism: guide('Chaque barre donne la norme des gradients des paramètres d’une opération, avant clipping.', 'Each bar gives an operation’s parameter-gradient norm before clipping.', 'Comparer les mêmes couches sur plusieurs captures et relier leurs normes aux pertes montre comment l’apprentissage circule en profondeur.', 'Compare the same layers across captures and relate their norms to loss to see how learning propagates through depth.', 'Une forte hausse avec perte instable, ou des gradients durablement faibles avec perte bloquée, invite à revoir taux et initialisation. Le seuil global ne borne pas ces barres avant clipping.', 'Sharp growth with unstable loss, or persistently weak gradients with stalled loss, calls for reviewing rate and initialization. The global threshold does not bound these pre-clipping bars.'),
    },
  },
  '12': {
    concept: {
      title: text('Définir ce que le modèle apprend', 'Define what the model learns'),
      body: text('Un corpus est un ensemble de documents. Leur contenu, leurs répétitions et leur répartition définissent les exemples d’apprentissage et la valeur de l’évaluation. Des textes réservés doivent permettre de mesurer un comportement nouveau.', 'A corpus is a set of documents. Content, repetition and splitting define training examples and evaluation value. Held-out texts should measure behavior on unseen material.'),
    },
    technique: text('Les documents sont préparés et séparés avant l’apprentissage du vocabulaire. La déduplication retire des répétitions ; les exemples restent dans les frontières de leur document et les cibles de remplissage sont exclues de la perte.', 'Documents are prepared and split before vocabulary fitting. Deduplication removes repetitions; examples stay within document boundaries and padding targets are excluded from loss.'),
    options: {
      'examples:prefix': option('Préfixes', 'Prefixes', 'Chaque prochain token fournit un exemple avec son contexte précédent. Cette construction convient au MLP à contexte fixe ; certaines positions participent à plusieurs exemples.', 'Each next token supplies an example with its preceding context. This suits the fixed-context MLP; some positions participate in multiple examples.'),
      'examples:blocks': option('Blocs successifs', 'Successive blocks', 'Les documents sont découpés en blocs sans chevauchement. Chaque position prédit sa suivante une fois ; cette construction demande une sortie séquentielle du modèle.', 'Documents are split into nonoverlapping blocks. Each position predicts its successor once; this construction requires a sequence output.'),
      'corpus:deduplicate': option('Retirer les doublons', 'Remove duplicates', 'Retirer les répétitions évite de donner un poids excessif à certains textes et peut réduire les copies entre groupes. Examiner aussi les documents conservés et les répétitions restantes.', 'Removing repetition avoids overweighting some texts and can reduce copies across splits. Also inspect retained documents and remaining repetition.'),
    },
    observations: {
      data: guide('Le tableau compte les documents et exemples retenus par groupe ; les doublons reçus décrivent les textes avant préparation.', 'The table counts retained documents and examples in each split; input duplicates describe texts before preparation.', 'Comparer les groupes et les cibles permet de vérifier la séparation, le décalage d’un token et les positions de remplissage ignorées.', 'Comparing splits and targets checks separation, one-token shifting and ignored padding positions.', 'Des copies entre groupes peuvent embellir la validation. Un groupe vide ou des cibles mal alignées demandent d’examiner le corpus.', 'Copies across splits can inflate validation performance. Empty splits or misaligned targets make evaluation uninformative; inspect the corpus before proceeding.'),
    },
  },
  '13': {
    concept: {
      title: text('Piloter le travail de l’entraînement', 'Control training work'),
      body: text('Une époque, une mise à jour et un token appris mesurent des quantités différentes. Un budget explicite permet de suivre le travail réellement effectué et de comparer des expériences sur une base commune.', 'An epoch, an optimizer update and a learned token measure different quantities. An explicit budget tracks actual work and provides a common basis for comparing experiments.'),
    },
    technique: text('L’expérience limite le calcul à 20 mises à jour, avec un batch par correction et un taux constant. Les compteurs montrent le travail consommé lorsque ce budget est atteint. Les variantes facultatives étudient ensuite l’accumulation de batchs et l’évolution du taux.', 'The experiment limits computation to 20 updates, with one batch per update and a constant rate. Counters show consumed work when that budget is reached. Optional variants then study batch accumulation and rate scheduling.'),
    options: {
      'schedule:constant': option('Taux constant', 'Constant rate', 'Après un éventuel warmup, la taille du pas reste constante. Cette référence permet de voir ce que change une décroissance du taux.', 'After optional warmup, step size remains constant. This baseline shows what rate decay changes.'),
      'schedule:linear': option('Décroissance linéaire', 'Linear decay', 'Le taux diminue régulièrement vers sa fraction finale. Les corrections peuvent ainsi devenir plus fines à l’approche du budget prévu.', 'The rate decreases steadily toward its final fraction. Updates can become finer near the planned budget.'),
      'schedule:cosine': option('Décroissance cosinus', 'Cosine decay', 'Le taux suit une courbe douce vers sa fraction finale. Son rythme de baisse diffère du programme linéaire et se compare à budget identique.', 'The rate follows a smooth curve toward its final fraction. Its decay rate differs from linear scheduling and should be compared at equal budget.'),
      'budget:accumulation': option('Accumuler des batchs', 'Accumulate batches', 'Plusieurs calculs de gradients sont regroupés avant une mise à jour, en tenant compte du nombre réel de cibles. Cela augmente le groupe effectif sans stocker toutes ses activations simultanément.', 'Several gradient computations are combined before one update, accounting for actual target count. This enlarges the effective group without storing all activations simultaneously.'),
      'precision:float32': option('Float32', 'Float32', 'Cette précision sert de référence numérique. Elle consomme généralement plus de mémoire pour les calculs que les précisions réduites.', 'This precision provides a numerical baseline. Computation generally uses more memory than reduced precision.'),
      'precision:bfloat16': option('BFloat16', 'BFloat16', 'BFloat16 garde une large plage de valeurs avec moins de chiffres significatifs. Sur du matériel compatible, il peut réduire le coût des calculs ; la validation et les erreurs numériques restent à suivre.', 'BFloat16 retains a wide value range with fewer significant digits. On compatible hardware it can reduce computation cost; validation and numerical errors still need monitoring.'),
      'precision:float16': option('Float16', 'Float16', 'Float16 utilise moins de chiffres et une plage plus étroite ; le GPU et la mise à l’échelle des gradients permettent son usage ici. Des dépassements numériques peuvent interrompre l’entraînement.', 'Float16 uses fewer digits and a narrower range; GPU support and gradient scaling enable it here. Numerical overflow can interrupt training.'),
    },
    observations: {
      training: guide('Les compteurs indiquent les mises à jour et tokens réellement consommés ; le taux affiché est celui appliqué.', 'Counters show actual consumed updates and tokens; the displayed rate is the applied rate.', 'Dans l’expérience guidée, chaque batch fournit une mise à jour. Lire les pertes avec le nombre de corrections et de tokens permet de suivre le travail effectué.', 'In the guided experiment, each batch supplies one update. Reading losses alongside update and token counts follows actual work.', 'Un budget peut arrêter l’entraînement avant les époques prévues. Pour reprendre, augmenter le budget total au-delà du travail sauvegardé.', 'A budget limit can stop training before all planned epochs. To resume, increase the total budget beyond the saved work.'),
      mechanism: guide('Les probabilités décrivent un calcul avec le checkpoint initial ou final choisi, pour le texte saisi.', 'Probabilities describe computation with the selected initial or final checkpoint, on the supplied text.', 'Conserver le préfixe permet de voir comment l’apprentissage déplace les propositions du prochain token.', 'Keeping the prefix fixed shows how learning changes next-token proposals.', 'Un préfixe réussi ne suffit pas à mesurer les progrès sur le corpus réservé ; le relier aux pertes et au travail consommé.', 'One successful prefix does not measure held-out corpus progress; relate it to loss and consumed work.'),
    },
  },
  '14': {
    concept: {
      title: text('Attribuer un résultat à une modification', 'Relate a result to one change'),
      body: text('Une ablation compare une référence à une variante dont un mécanisme est modifié. Garder les autres conditions comparables aide à comprendre l’effet de cette modification, plutôt que celui d’un changement de données ou de budget.', 'An ablation compares a baseline with a variant that changes one mechanism. Comparable remaining conditions help reveal that change’s effect, rather than a change in data or budget.'),
    },
    technique: text('L’expérience change l’activation du FFN puis réentraîne avec les mêmes données, tokenizer, graine et budget. Le rapport contrôle les protocoles et conserve les différences de configuration avant de comparer les mesures.', 'The experiment changes the FFN activation and retrains with the same data, tokenizer, seed and budget. The report checks protocols and records configuration differences before comparing measurements.'),
    options: { 'activation:relu': relu, 'activation:gelu': gelu },
    observations: {
      comparison: guide('Les courbes et le tableau confrontent les deux entraînements ; les différences de configuration montrent ce qui a changé.', 'Curves and the table compare both runs; configuration differences show what changed.', 'Une meilleure perte sur les mêmes cibles réservées soutient l’intérêt de la variante dans ces conditions. Répéter avec d’autres graines renforce cette comparaison.', 'Lower loss on the same held-out targets supports the variant under these conditions. Repeating with other seeds strengthens the comparison.', 'Des données, tokenizers ou cibles différents empêchent une comparaison directe des pertes. Plusieurs modifications à la fois rendent leur effet difficile à isoler.', 'Different data, tokenizers or targets prevent direct loss comparison. Several changes at once make their effects difficult to isolate.'),
    },
  },
  '15': {
    concept: {
      title: text('Moduler le FFN avec une porte', 'Modulate the FFN with a gate'),
      body: text('Une porte est une branche apprise qui module une autre branche par multiplication. Le même token produit les deux vecteurs : selon leurs valeurs, le produit atténue, amplifie ou inverse certaines coordonnées. Ce choix dépend donc de l’entrée reçue.', 'A gate is a learned branch that modulates another branch through multiplication. The same token produces both vectors: their product attenuates, amplifies or reverses coordinates according to their values. Modulation therefore depends on the input.'),
    },
    technique: text('Dans le FFN SwiGLU, une projection passée par SiLU multiplie une seconde projection ; le résultat est reprojeté vers le résidu. L’expérience conserve LayerNorm et les positions apprises pour observer cette nouvelle porte. La comparaison avec RMSNorm est une exploration facultative.', 'In a SwiGLU FFN, a SiLU-transformed projection multiplies another projection; the result is projected back into the residual. The experiment retains LayerNorm and learned positions to inspect this new gate. Comparison with RMSNorm is an optional exploration.'),
    options: {
      'normalization:layer_norm': option('LayerNorm', 'LayerNorm', 'LayerNorm centre les coordonnées d’une position puis règle leur dispersion, avec une échelle et un décalage appris. Elle agit sur les coordonnées de cette position.', 'LayerNorm centers a position’s coordinates and sets their spread, with learned scale and shift. It acts on that position’s coordinates.'),
      'normalization:rms_norm': option('RMSNorm', 'RMSNorm', 'RMSNorm règle la taille moyenne des coordonnées sans les centrer. Ce calcul plus simple conserve une échelle apprise ; son intérêt se compare à résultat et coût mesurés.', 'RMSNorm sets typical coordinate magnitude without centering. This simpler computation retains a learned scale; assess it through measured quality and cost.'),
      'activation:silu': option('SiLU dans SwiGLU', 'SiLU in SwiGLU', 'SiLU multiplie une valeur par sa sigmoid. La porte reste une transformation réelle, avec des sorties éventuellement négatives ; elle ne représente pas une probabilité.', 'SiLU multiplies a value by its sigmoid. The gate remains a real-valued transformation with potentially negative outputs; it does not represent a probability.'),
      'activation:gelu': gelu,
    },
    observations: {
      mechanism: guide('Les cartes affichent les deux branches et leur produit ; une ligne correspond à une position et une colonne à une coordonnée.', 'Maps display both branches and their product; a row is a position and a column is a coordinate.', 'Suivre la même cellule dans les trois cartes : la sortie multiplie les valeurs de A et B. Les mesures RMS résument leur amplitude. Une porte SiLU peut produire des valeurs négatives.', 'Follow the same cell in all three maps: output multiplies A and B values. RMS measurements summarize magnitude. A SiLU gate can produce negative values.', 'Une branche presque nulle atténue le produit. Des amplitudes croissantes avec une perte instable invitent à examiner les branches et le taux ; les valeurs de la porte ne sont pas des probabilités.', 'A near-zero branch attenuates the product. Growing magnitudes with unstable loss call for inspecting branches and the learning rate; gate values are not probabilities.'),
    },
  },
  '16': {
    concept: {
      title: text('Introduire les positions par des rotations', 'Introduce positions through rotations'),
      body: text('RoPE fait tourner les coordonnées de Q et K selon leur position. Les comparaisons entre requêtes et clés dépendent alors de leurs positions relatives, tout en réutilisant les mêmes projections apprises.', 'RoPE rotates Q and K coordinates according to position. Query-key comparisons then depend on relative positions while reusing the same learned projections.'),
    },
    technique: text('Les dimensions sont associées par paires. Chaque paire tourne à une fréquence propre ; la base règle ces fréquences et la dimension rotative choisit combien de coordonnées tournent. V reste inchangé par cette opération.', 'Dimensions are paired. Each pair rotates at its own frequency; the base sets these frequencies and rotary width selects how many coordinates rotate. This operation leaves V unchanged.'),
    observations: {
      mechanism: guide('La carte des angles associe lignes aux positions et colonnes aux paires de coordonnées ; l’autre montre les valeurs après rotation.', 'In the angle map, rows are positions and columns are coordinate pairs; the other map shows values after rotation.', 'Les angles partent de zéro à la position 0 puis évoluent à des vitesses différentes selon la paire.', 'Angles start at zero at position 0, then evolve at different rates for each pair.', 'La dimension rotative doit être paire et tenir dans une tête. Des angles différents ne mesurent pas une meilleure prédiction.', 'Rotary width must be even and fit within one head’s width. Different angles do not by themselves measure improved prediction.'),
    },
  },
  '17': {
    concept: {
      title: text('Partager les clés et valeurs entre têtes', 'Share keys and values across heads'),
      body: text('Les têtes de requêtes peuvent garder leurs recherches propres tout en partageant K et V. Réduire les producteurs K/V diminue la quantité d’états distincts à conserver, avec un compromis possible sur la représentation.', 'Query heads can keep distinct searches while sharing K and V. Fewer K/V producers reduce the distinct states to retain, with a possible representational tradeoff.'),
    },
    technique: text('Le graphe sépare le nombre de têtes Q et K/V. Répéter K/V rend les têtes partagées compatibles avec le calcul des scores ; les requêtes restent distinctes.', 'The graph separates Q and K/V head counts. Repeating K/V makes shared heads compatible with score computation; queries remain distinct.'),
    options: {
      'heads:mha': option('MHA', 'MHA', 'Chaque tête Q dispose de ses propres K/V. Cette référence conserve le plus de producteurs distincts parmi ces trois organisations.', 'Each Q head has its own K/V. This baseline retains the most distinct producers of these three organizations.'),
      'heads:gqa': option('GQA', 'GQA', 'Des groupes de têtes Q partagent K/V. Cette organisation réduit le nombre de producteurs tout en conservant plusieurs groupes distincts.', 'Groups of Q heads share K/V. This reduces producer count while retaining several distinct groups.'),
      'heads:mqa': option('MQA', 'MQA', 'Toutes les têtes Q partagent une seule tête K/V. Le stockage distinct est plus réduit ; la qualité se vérifie sur les mêmes données.', 'All Q heads share one K/V head. Distinct storage is smaller; check quality on the same data.'),
    },
    observations: {
      mechanism: guide('Les compteurs donnent les têtes Q/K/V et les octets du tenseur sélectionné avant puis après répétition.', 'Counters show Q/K/V heads and the selected tensor’s bytes before and after repetition.', 'Des têtes K/V répétées portent les mêmes valeurs, mais des requêtes différentes peuvent encore produire des mélanges différents.', 'Repeated K/V heads contain the same values, but different queries can still produce different mixtures.', 'Le nombre de têtes Q doit être un multiple du nombre K/V. Ces octets de batch ne donnent pas la mémoire totale du cache de génération, étudié au chapitre 19.', 'Q head count must be a multiple of K/V head count. These batch bytes do not give total generation-cache memory, studied in chapter 19.'),
    },
  },
  '18': {
    concept: {
      title: text('Choisir jusqu’où chaque position peut lire', 'Choose how far each position can read'),
      body: text('Le masque fixe les positions accessibles avant le calcul des poids d’attention. Restreindre cet accès change les informations disponibles à chaque couche ; alterner local et global permet de combiner des champs de lecture différents.', 'The mask sets accessible positions before attention weights are computed. Restricting access changes information available to each layer; alternating local and global combines different reading ranges.'),
    },
    technique: text('Le masque causal interdit toujours le futur. Une fenêtre limite le passé récent ; une taille de bloc limite les clés au bloc de la requête. Les calculs de cette expérience restent fondés sur des matrices denses.', 'The causal mask always blocks the future. A window restricts recent history; block size restricts keys to the query’s block. Computation in this experiment still uses dense matrices.'),
    options: {
      'attention:global': option('Attention causale globale', 'Global causal attention', 'Chaque position peut lire tout son passé et elle-même. Cela conserve les liens lointains dans la longueur de contexte disponible.', 'Each position can read all preceding positions and itself. This retains long-range links within the available context.'),
      'attention:local': option('Fenêtre locale', 'Local window', 'Chaque position lit seulement les positions récentes de sa fenêtre. Les liens lointains demandent alors d’autres couches ou une couche globale.', 'Each position reads only recent positions in its window. Long-range links then require other layers or a global layer.'),
      'attention:block': option('Blocs séparés', 'Separate blocks', 'Chaque position lit les clés causales de son propre bloc. Les clés des autres blocs restent inaccessibles dans cette opération.', 'Each position reads causal keys within its own block. Keys in other blocks remain inaccessible in this operation.'),
    },
    observations: {
      mechanism: guide('La carte du masque montre les scores aux positions autorisées. Après softmax, les positions interdites reçoivent zéro.', 'The mask map shows retained scores at allowed positions. After softmax, forbidden positions have zero weight.', 'Une fenêtre forme une bande diagonale ; les blocs séparent les zones accessibles. Comparer les mêmes positions avec un masque global.', 'A local window forms a band near the diagonal; blocks separate accessible regions. Compare the same positions with a global mask.', 'Des relations nécessaires peuvent disparaître hors de la fenêtre. Un masque restreint ne garantit pas un gain de temps dans ce calcul dense.', 'Required relationships can fall outside the window. A more restrictive mask does not guarantee shorter runtime in this dense computation.'),
    },
  },
}
