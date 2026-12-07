import type { Localized } from './curriculum'
import type { ChapterTeaching } from './chapter-teaching'

const text = (fr: string, en: string): Localized => ({ fr, en })
const guide = (what: [string, string], interpret: [string, string], watch: [string, string]) => ({ what: text(...what), interpret: text(...interpret), watch: text(...watch) })
const option = (fr: string, en: string, bodyFr: string, bodyEn: string) => ({ title: text(fr, en), body: text(bodyFr, bodyEn) })

export const ADVANCED_TEACHING: Record<string, ChapterTeaching> = {
  '19': {
    concept: {
      title: text('Réutiliser les calculs du passé', 'Reuse past computation'),
      body: text('Pour générer le token suivant, le modèle relit un texte presque identique au précédent. Le cache K/V garde les clés K et les valeurs V déjà calculées. Les réutiliser évite de refaire une partie du travail.', 'To generate the next token, the model reads almost the same text again. A K/V cache keeps the keys K and values V already calculated. Reusing them avoids repeating part of the work.'),
    },
    technique: text('Le modèle choisit à chaque étape le token le plus probable, avec puis sans cache. Le texte est envoyé sans cases de remplissage et les positions sont identiques dans les deux cas. Quand le contexte atteint sa taille maximale, le cache est reconstruit sur le texte conservé.', 'The model chooses the most likely token at each step, with and without caching. Text is sent without padding slots and positions match in both cases. When the context reaches its maximum size, the cache is rebuilt from the retained text.'),
    options: {
      'cache:off': option('Sans cache', 'Without cache', 'Le contexte est recalculé à chaque token. Cette exécution fournit la référence pour comparer les sorties et le travail effectué.', 'The context is recomputed for every token. This run supplies a reference for comparing outputs and actual work.'),
      'cache:on': option('Avec cache K/V', 'With K/V caching', 'Les états déjà calculés sont conservés. Le cache utilise de la mémoire pour éviter des calculs répétés ; son intérêt dépend du contexte et du modèle.', 'Previously computed states are retained. The cache uses memory to avoid repeated computation; its benefit depends on context and model.'),
    },
    observations: {
      runtime: guide(
        ['Les colonnes comparent le temps, la mémoire du cache et les calculs pour lire le texte de départ, puis produire la suite.', 'Columns compare time, cache memory and computations for reading the starting text, then producing its continuation.'],
        ['Le cache doit être réellement utilisé ; lire ensemble le travail réutilisé et les écarts entre les scores de sortie sur les mêmes préfixes.', 'Caching must actually be enabled; read reused work alongside differences in output scores on the same prefixes.'],
        ['Des écarts importants demandent de vérifier positions et fenêtre ; une reconstruction du cache peut aussi réduire le gain de temps.', 'Large differences call for checking positions and windowing; cache rebuilds can also reduce time savings.'],
      ),
    },
  },
  '20': {
    concept: {
      title: text('Coût d’exécution et précision numérique', 'Execution cost and numerical precision'),
      body: text('Un même modèle peut utiliser différents formats de nombres et différentes méthodes de calcul de l’attention. Ils changent le temps de calcul, la mémoire et parfois les scores. La quantification représente les poids avec un ensemble plus petit de valeurs possibles pour réduire leur place.', 'The same model can run with different number formats and attention calculation methods. They change computation time, memory and sometimes scores. Quantization represents weights with a smaller set of possible values to reduce their storage.'),
    },
    technique: text('La mesure compare une référence float32, où chaque nombre utilise 32 bits, aux réglages choisis, sur le même matériel et les mêmes débuts de texte. Modifier une option à la fois permet de relier un écart de coût à cette option.', 'Measurement compares a float32 reference, where each number uses 32 bits, with the selected settings on the same device and starting texts. Changing one option at a time helps connect a cost difference to that option.'),
    options: {
      'precision:float32': option('Float32', 'Float32', 'Chaque nombre utilise 32 bits. Ce format sert de référence pour mesurer les écarts introduits par des formats plus compacts.', 'Each number uses 32 bits. This format supplies the reference for measuring differences introduced by more compact formats.'),
      'precision:bfloat16': option('BFloat16', 'BFloat16', 'Ce format de 16 bits conserve une grande plage de valeurs avec moins de chiffres précis. Le matériel compatible peut l’exécuter plus efficacement.', 'This 16-bit format retains a broad numerical range with fewer precise digits. Compatible hardware may execute it more efficiently.'),
      'precision:float16': option('Float16', 'Float16', 'Ce format de 16 bits réduit la place des nombres. Sa plage plus étroite rend les valeurs extrêmes plus délicates ; vérifier le matériel et les écarts mesurés.', 'This 16-bit format reduces number storage. Its narrower range makes extreme values more delicate; check hardware support and measured differences.'),
      'quantization:none': option('Sans quantification', 'Without quantization', 'Les couches linéaires gardent des poids flottants. Cette exécution permet d’isoler ensuite l’effet du passage aux poids int8.', 'Linear layers retain floating-point weights. This run lets you isolate the effect of switching weights to int8 later.'),
      'quantization:dynamic_int8': option('Quantification int8 dynamique', 'Dynamic int8 quantization', 'Les couches linéaires utilisent des poids stockés sous forme d’entiers sur 8 bits, sur CPU. Comparer la place occupée par les poids et les écarts entre les scores produits.', 'Linear layers use weights stored as 8-bit integers on CPU. Compare weight storage and differences in output scores.'),
      'attention:manual': option('Attention explicite', 'Explicit attention', 'Les produits de matrices, le masque et softmax sont calculés séparément. Ce chemin fournit une référence lisible pour comparer l’exécution.', 'Matrix products, masking and softmax are computed separately. This path supplies a readable execution reference.'),
      'attention:sdpa': option('Attention SDPA', 'SDPA attention', 'PyTorch choisit un chemin de calcul adapté au matériel pour la même opération d’attention. Le temps et les écarts numériques dépendent du chemin effectivement disponible.', 'PyTorch selects a hardware-appropriate computation path for the same attention operation. Time and numerical differences depend on the path actually available.'),
    },
    observations: {
      runtime: guide(
        ['Le tableau sépare temps, tokens produits par seconde, mémoire et écart entre les scores de sortie. Chaque mesure décrit un aspect différent du calcul.', 'The table separates time, tokens produced per second, memory and differences in output scores. Each measure describes a different aspect of computation.'],
        ['Lire le coût avec la fidélité des sorties : un petit écart de score peut changer le token choisi si deux scores sont proches.', 'Read cost alongside output fidelity: a small score difference can change the selected token when two scores are close.'],
        ['Une option non prise en charge produit une erreur ; répéter les mesures sur le même matériel avant de conclure à un gain.', 'An unsupported option produces an error; repeat measurements on the same hardware before concluding there is a gain.'],
      ),
    },
  },
  '21': {
    concept: {
      title: text('Spécialiser plusieurs réseaux d’experts', 'Specialize several expert networks'),
      body: text('Un mélange d’experts possède plusieurs petits réseaux pour transformer les tokens. Un routeur choisit lesquels utiliser pour chaque token : le modèle peut disposer de nombreux paramètres tout en n’activant qu’une partie des experts.', 'A mixture of experts has several small networks for transforming tokens. A router chooses which ones to use for each token: the model can hold many parameters while activating only some experts.'),
    },
    technique: text('Le routeur produit un score par expert. Top-k choisit les k experts les mieux notés et répartit les poids entre eux pour que leur somme vaille 1. La banque calcule leurs sorties ; le mélange additionne ensuite chaque sortie multipliée par son poids.', 'The router produces one score per expert. Top-k selects the k highest-scoring experts and scales their weights to sum to 1. The bank computes their outputs; the mixture then adds each output multiplied by its weight.'),
    options: {
      'routing:top_k': option('Nombre d’experts retenus', 'Selected expert count', 'Un petit k limite les affectations exécutées. Augmenter k combine davantage d’experts par token et augmente leur travail ; mesurer aussi la qualité des prédictions.', 'A small k limits executed assignments. Increasing k combines more experts per token and increases their work; also measure prediction quality.'),
    },
    observations: {
      mechanism: guide(
        ['Les poids de routage indiquent les experts choisis ; les barres comptent les affectations token–expert.', 'Routing weights identify selected experts; bars count token–expert assignments.'],
        ['Avec k experts par token, un token compte dans k affectations : comparer le total au routage configuré.', 'With k experts per token, one token counts in k assignments: compare the total with configured routing.'],
        ['Un expert rarement sélectionné sur plusieurs batchs reçoit peu d’exemples pour apprendre ; examiner ensuite l’équilibrage au chapitre 22.', 'An expert rarely selected across several batches receives few examples to learn from; examine balancing in chapter 22.'],
      ),
      training: guide(
        ['Les courbes suivent la perte de prédiction des tokens ; le routage ajoute des termes auxiliaires à l’objectif utilisé pour corriger les poids.', 'Curves track token-prediction loss; routing adds auxiliary terms to the objective used for weight updates.'],
        ['Relier son évolution à la validation et à l’utilisation des experts.', 'Relate its evolution to validation and expert usage.'],
        ['Un coefficient auxiliaire change les corrections ; vérifier que la prédiction progresse aussi.', 'An auxiliary coefficient changes updates; check that prediction also improves.'],
      ),
    },
  },
  '22': {
    concept: {
      title: text('Éviter que quelques experts fassent tout', 'Avoid concentrating all work on a few experts'),
      body: text('Un routeur peut privilégier très tôt les mêmes experts, qui apprennent alors davantage que les autres. Une perte d’équilibrage encourage une utilisation plus répartie, tout en conservant la prédiction du prochain token comme objectif principal.', 'A router can favor the same experts early, so they learn more than the others. A balancing loss encourages more distributed use while retaining next-token prediction as the primary objective.'),
    },
    technique: text('Comparer les compteurs d’affectation avec un coefficient d’équilibrage nul puis positif. Cette pénalité ajoute un signal aux corrections du routeur ; les données, le nombre d’experts et le budget restent identiques.', 'Compare assignment counts with a zero then positive balancing coefficient. This penalty adds a signal to router updates; data, expert count and budget remain identical.'),
    options: {
      'balance:none': option('Sans perte d’équilibrage', 'Without balancing loss', 'Le routeur apprend depuis la prédiction principale. Cette référence permet d’observer si le travail se concentre sur quelques experts.', 'The router learns from the main prediction task. This baseline lets you observe whether work concentrates on a few experts.'),
      'balance:auxiliary': option('Avec perte d’équilibrage', 'With balancing loss', 'Une pénalité encourage le routeur à mieux répartir les affectations. Un coefficient trop important peut faire privilégier l’équilibrage à la prédiction.', 'A penalty encourages the router to distribute assignments more evenly. An excessive coefficient can prioritize balancing over prediction.'),
      'balance:shared': option('Expertise partagée', 'Shared expertise', 'Un FFN commun traite chaque token en plus des experts sélectionnés. Il peut porter les traitements fréquents et laisser d’autres transformations aux experts spécialisés.', 'A common FFN processes every token alongside selected experts. It can handle frequent transformations and leave others to specialized experts.'),
    },
    observations: {
      mechanism: guide(
        ['Les barres montrent les affectations et les mesures distinguent perte d’équilibrage et perte z.', 'Bars show assignments, while metrics distinguish balancing loss from z-loss.'],
        ['Une utilisation mieux répartie se juge sur plusieurs batchs, avec la qualité en validation.', 'More distributed usage is assessed over several batches alongside validation quality.'],
        ['Une répartition uniforme n’est pas une preuve de bonne spécialisation ; vérifier que la prédiction progresse aussi.', 'Uniform usage does not establish useful specialization; check that prediction also improves.'],
      ),
      comparison: guide(
        ['La comparaison rapproche la référence et une modification du routage ou du FFN partagé.', 'Comparison places the baseline alongside a routing or shared-FFN change.'],
        ['Conserver données, tokenizer, graine et budget pour isoler l’option étudiée.', 'Keep data, tokenizer, seed and budget to isolate the studied option.'],
        ['Changer à la fois le nombre d’experts et le coefficient empêche d’attribuer l’écart à ce seul coefficient.', 'Changing both expert count and coefficient prevents attributing the difference to that coefficient alone.'],
      ),
    },
  },
  '23': {
    concept: {
      title: text('Résumer le contexte dans un état mémoire', 'Summarize context in a memory state'),
      body: text('Une mémoire récurrente résume les tokens déjà lus dans un tableau de taille fixe, appelé état mémoire. Cet état évolue pendant la lecture du texte ; les poids qui règlent ce calcul sont appris pendant l’entraînement.', 'Recurrent memory summarizes previously read tokens in a fixed-size table called its memory state. This state changes while reading text; the weights governing that computation are learned during training.'),
    },
    technique: text('Une convolution causale mélange quelques positions voisines sans lire le futur. La règle delta ajuste l’échelle de Q/K, conserve une partie de l’état et le corrige avec la nouvelle valeur. Des branches apprises, appelées portes, règlent ce qui est conservé et écrit. L’état repart à zéro pour chaque exemple.', 'A causal convolution mixes neighboring positions without reading the future. The delta rule sets the scale of Q/K, retains part of the state and corrects it with the new value. Learned branches called gates control what is retained and written. State starts at zero for each example.'),
    observations: {
      mechanism: guide(
        ['La carte montre les sorties du premier exemple. La norme décrit l’état final ; les portes moyennes résument l’écriture et la rétention sur le batch.', 'The map shows outputs for the first example. The norm describes final state; mean gates summarize writing and retention across the batch.'],
        ['Comparer ces mesures et la validation entre captures ; une grande norme ne mesure pas à elle seule une bonne mémoire.', 'Compare these measures and validation across captures; a large norm alone does not measure useful memory.'],
        ['Des valeurs non finies signalent un calcul instable ; vérifier l’erreur et le taux d’apprentissage.', 'Nonfinite values signal unstable computation; check the error and learning rate.'],
      ),
    },
  },
  '24': {
    concept: {
      title: text('Combiner mémoire et attention', 'Combine memory and attention'),
      body: text('La mémoire résume le passé dans un état ; l’attention mélange des positions du contexte selon leurs scores. Les associer permet d’étudier comment une représentation résumée peut être enrichie par des lectures sélectives du texte.', 'Memory summarizes the past in a state; attention mixes context positions according to their scores. Combining them lets you study how selective text reads can enrich a summarized representation.'),
    },
    technique: text('La sortie résiduelle de la mémoire alimente un bloc d’attention causale, puis le FFN. Le graphe conserve les chemins résiduels pour transporter la représentation entre ces transformations.', 'The memory residual output feeds a causal attention block, then the FFN. The graph retains residual paths to carry the representation between these transformations.'),
    observations: {
      mechanism: guide(
        ['Sélectionner la mémoire pour lire ses sorties et son état final, puis softmax pour lire le mélange d’attention.', 'Select memory to read outputs and final state, then softmax to read attention mixing.'],
        ['Les deux vues décrivent des étapes successives du même chemin ; comparer leur effet sur les prédictions.', 'Both views describe successive steps along one path; compare their effect on predictions.'],
        ['Vérifier les connexions et le masque causal si les dimensions sont incompatibles ou si des positions futures deviennent accessibles.', 'Check connections and the causal mask if dimensions conflict or future positions become accessible.'],
      ),
    },
  },
  '25': {
    concept: {
      title: text('Compresser les représentations K/V', 'Compress K/V representations'),
      body: text('Les clés et valeurs peuvent être produites depuis un même résumé de faible largeur, appelé latent. Ce partage réduit la représentation à conserver, avec un compromis possible sur l’information disponible pour l’attention.', 'Keys and values can be produced from one narrow summary, called a latent. This sharing reduces the representation to retain, with a possible trade-off in information available to attention.'),
    },
    technique: text('Une couche linéaire crée ce résumé. Deux autres couches l’agrandissent pour produire K et V : ce sont les expansions latentes. La requête Q garde sa propre couche linéaire.', 'One linear layer creates this summary. Two other layers expand it into K and V: these are the latent expansions. Query Q keeps its own linear layer.'),
    observations: {
      mechanism: guide(
        ['Les dimensions distinguent la largeur du latent et celle des valeurs développées pour les têtes.', 'Dimensions distinguish latent width from the expanded values supplied to heads.'],
        ['Un résumé plus étroit conserve moins de valeurs. Comparer les résultats de validation et mesurer la mémoire du cache pendant la génération.', 'A narrower summary retains fewer values. Compare validation results and measure cache memory during generation.'],
        ['Une largeur trop faible peut perdre de l’information. Les calculs d’expansion ajoutent du travail : mesurer le temps séparément des octets.', 'An excessively narrow latent may lose information. Expansion adds work: measure time separately from bytes.'],
      ),
    },
  },
  '26': {
    concept: {
      title: text('Partager les producteurs K/V entre couches', 'Share K/V producers across layers'),
      body: text('Plusieurs couches peuvent lire les mêmes clés et valeurs tout en calculant leurs propres requêtes. Le partage réduit les représentations distinctes à produire et conserver, mais limite l’indépendance des informations utilisées par chaque couche.', 'Several layers can read the same keys and values while computing their own queries. Sharing reduces distinct representations to produce and retain, but limits each layer’s independent information.'),
    },
    technique: text('Les ports K/V de plusieurs attentions sont reliés aux mêmes producteurs du graphe. Les projections Q, les résidus et les FFN restent propres à chaque étage.', 'K/V ports from several attention operations connect to the same graph producers. Q projections, residual paths and FFNs remain specific to each stage.'),
    observations: {
      mechanism: guide(
        ['La liste relie chaque producteur K/V aux opérations d’attention qui le lisent.', 'The list connects each K/V producer to the attention operations that read it.'],
        ['Un même producteur doit apparaître avec plusieurs lecteurs pour que le partage soit effectif.', 'The same producer must have several readers for sharing to take effect.'],
        ['Des copies de projections avec des paramètres distincts produisent des représentations différentes ; vérifier les identifiants et les connexions.', 'Projection copies with separate parameters produce different representations; check identifiers and connections.'],
      ),
    },
  },
  '27': {
    concept: {
      title: text('Réintroduire l’identité du token', 'Reintroduce token identity'),
      body: text('Les couches transforment progressivement la représentation du texte. Une branche issue directement des identifiants apporte de nouveau l’information du token courant, afin que les transformations profondes puissent l’utiliser.', 'Layers progressively transform the text representation. A branch directly from token IDs supplies current-token information again, so deeper transformations can use it.'),
    },
    technique: text('Une petite table d’embeddings est projetée à la largeur du résidu. Une porte apprise règle sa contribution, puis une addition l’intègre à la représentation courante.', 'A small embedding table is projected to residual width. A learned gate controls its contribution, then an addition integrates it into the current representation.'),
    observations: {
      mechanism: guide(
        ['Les cartes distinguent les entrées de la porte ou de l’addition et leur sortie.', 'Maps distinguish gate or addition inputs and their output.'],
        ['Suivre le produit puis le résidu permet de voir ce que la nouvelle branche ajoute au calcul.', 'Following the product then residual shows what the new branch adds to the computation.'],
        ['Une porte sigmoïde proche de zéro atténue cette branche ; observer plusieurs tokens avant d’en déduire qu’elle reste inutilisée.', 'A sigmoid gate near zero attenuates this branch; inspect several tokens before concluding it remains unused.'],
      ),
    },
  },
  '28': {
    concept: {
      title: text('Conserver plusieurs flux résiduels', 'Retain several residual streams'),
      body: text('Plusieurs flux peuvent porter des représentations distinctes du même texte. Des échanges appris leur permettent de partager une transformation tout en conservant des voies de circulation séparées.', 'Several streams can carry different representations of the same text. Learned exchanges let them share a transformation while retaining separate paths.'),
    },
    technique: text('Deux flux alimentent une transformation commune. Chaque flux reçoit sa correction à travers une porte, puis les flux mis à jour sont réunis avant la tête de sortie.', 'Two streams feed a common transformation. Each receives its update through a gate, then updated streams are merged before the output head.'),
    observations: {
      mechanism: guide(
        ['Les entrées A/B et la sortie appartiennent à l’addition ou au produit sélectionné.', 'Inputs A/B and output belong to the selected addition or product.'],
        ['Les amplitudes RMS aident à suivre la contribution de chaque branche dans le même calcul.', 'RMS amplitudes help trace each branch’s contribution within the same computation.'],
        ['Si une branche domine durablement, examiner les portes et les pertes ; une carte plus vive peut aussi utiliser une autre échelle.', 'If one branch persistently dominates, inspect gates and losses; a brighter map may also use a different scale.'],
      ),
    },
  },
  '29': {
    concept: {
      title: text('Retrouver des motifs dans une table apprise', 'Look up patterns in a learned table'),
      body: text('Des suites courtes de tokens reviennent souvent. Une table peut leur associer une représentation apprise, ajoutée à celle du token, pour fournir directement des indices sur ces motifs récurrents.', 'Short token sequences often recur. A table can associate them with learned representations, added to the token representation, to supply direct clues about recurring patterns.'),
    },
    technique: text('Un calcul appelé hachage attribue un numéro de case au motif formé par les derniers tokens, sans lire le futur. L’ordre indique combien de tokens forment ce motif ; le nombre de cases fixe la taille de la table.', 'A calculation called hashing assigns a table slot to the pattern formed by the last tokens, without reading the future. Order specifies how many tokens form the pattern; the number of slots sets table size.'),
    observations: {
      mechanism: guide(
        ['Chaque numéro de case indique la ligne de table consultée pour le motif qui se termine à ce token.', 'Each bucket number identifies the table row looked up for the pattern ending at that token.'],
        ['Des motifs identiques retrouvent la même case ; comparer les sorties et la validation après ajout de cette branche.', 'Identical patterns find the same bucket; compare outputs and validation after adding this branch.'],
        ['Deux motifs différents peuvent partager une case : cette collision est possible avec le hachage ; augmenter les cases augmente aussi les paramètres.', 'Different patterns can share a bucket: hashing permits collisions; increasing buckets also increases parameters.'],
      ),
    },
  },
  '30': {
    concept: {
      title: text('Choisir les blocs de contexte à lire', 'Choose which context blocks to read'),
      body: text('Comparer chaque requête à toutes les clés devient coûteux quand le contexte grandit. Un indexeur peut sélectionner quelques blocs prometteurs pour concentrer le calcul d’attention sur leurs positions accessibles.', 'Comparing every query with every key becomes expensive as context grows. An indexer can select promising blocks to focus attention computation on their accessible positions.'),
    },
    technique: text('L’indexeur attribue un score aux blocs passés et à la partie déjà visible du bloc courant. Top-k choisit les blocs ; le bloc courant est inclus. Pendant l’entraînement, une attention sur toutes les positions sert de cible. Ce calcul de référence est séparé du calcul de gradient de l’indexeur.', 'The indexer scores past blocks and the visible prefix of the current block. Top-k chooses blocks, including the current block. During training, attention over all positions supplies a target. This reference calculation is kept separate from the indexer’s gradient calculation.'),
    observations: {
      mechanism: guide(
        ['La sélection liste les blocs lus ; les compteurs comparent les paires Q/K exécutées à la référence causale dense.', 'Selection lists read blocks; counters compare executed Q/K pairs with a dense causal reference.'],
        ['Lire ensemble sélection, perte de l’indexeur et validation pour vérifier que les lectures réduites restent utiles.', 'Read selection, indexer loss and validation together to check that reduced reads remain useful.'],
        ['Moins de paires ne garantit pas moins de temps : l’index et sa cible dense ajoutent du travail.', 'Fewer pairs do not guarantee less time: indexing and its dense target add work.'],
      ),
    },
  },
  '31': {
    concept: {
      title: text('Traiter une correction comme une matrice', 'Treat an update as a matrix'),
      body: text('Un gradient matriciel contient des directions qui peuvent avoir des amplitudes très différentes. Muon transforme une direction accumulée pour rééquilibrer ces directions, tandis qu’AdamW adapte ses corrections coordonnée par coordonnée.', 'A matrix gradient contains directions with potentially very different magnitudes. Muon transforms an accumulated direction to rebalance those directions, while AdamW adapts updates coordinate by coordinate.'),
    },
    technique: text('Muon garde une moyenne des corrections passées, appelée momentum, puis rééquilibre les matrices par des calculs répétés appelés itérations de Newton–Schulz. Les vecteurs, scalaires et noyaux de convolution utilisent ici le chemin AdamW associé. Les deux méthodes sont comparées sur la même construction et les mêmes données.', 'Muon keeps an average of past updates, called momentum, then rebalances matrices through repeated calculations called Newton–Schulz iterations. Vectors, scalars and convolution kernels use the associated AdamW path here. Both methods are compared on the same construction and data.'),
    options: {
      'optimizer:adamw': option('AdamW', 'AdamW', 'L’historique des gradients règle l’amplitude des corrections de chaque paramètre. La décroissance des poids est appliquée séparément de ce calcul adaptatif.', 'Gradient history controls each parameter’s update magnitude. Weight decay is applied separately from that adaptive computation.'),
      'optimizer:muon': option('Muon', 'Muon', 'Le momentum conserve une tendance des corrections ; la transformation matricielle rééquilibre ses directions avant la mise à jour des poids.', 'Momentum retains an update trend; the matrix transformation rebalances its directions before weights are updated.'),
    },
    observations: {
      mechanism: guide(
        ['La première carte montre le gradient de la matrice ; la seconde montre la différence réelle entre poids après et avant.', 'The first map shows the matrix gradient; the second shows the actual difference between weights after and before.'],
        ['Le changement appliqué dépend de l’optimiseur et de son état accumulé ; comparer aussi les pertes à budget égal.', 'The applied change depends on optimizer and accumulated state; also compare losses at equal budget.'],
        ['Une grande norme ou une carte différente ne prouve pas une amélioration ; des valeurs non finies demandent d’examiner l’erreur.', 'A large norm or different map does not establish improvement; nonfinite values call for inspecting the error.'],
      ),
      comparison: guide(
        ['La comparaison rapproche deux optimiseurs avec leurs taux et budgets enregistrés.', 'Comparison places two optimizers alongside their recorded rates and budgets.'],
        ['Conserver données, tokenizer et graine ; lire la validation avec les corrections observées.', 'Keep data, tokenizer and seed; read validation alongside observed updates.'],
        ['Des taux ou budgets différents peuvent expliquer un écart ; les pertes ne suffisent pas à départager les optimiseurs hors de ce protocole.', 'Different rates or budgets may explain a difference; losses alone cannot rank optimizers beyond this protocol.'],
      ),
    },
  },
  '32': {
    concept: {
      title: text('Anticiper plusieurs tokens pendant l’apprentissage', 'Anticipate multiple tokens during training'),
      body: text('Prédire seulement le prochain token donne un objectif immédiat. Des couches de sortie supplémentaires, appelées têtes auxiliaires, prédisent aussi les tokens qui viennent plus loin. Leurs erreurs aident à entraîner la représentation commune du contexte.', 'Predicting only the next token supplies an immediate objective. Additional output layers, called auxiliary heads, also predict tokens farther ahead. Their errors help train the shared context representation.'),
    },
    technique: text('La tête principale prédit t+1. La brique multi-token ajoute des têtes pour t+2, t+3 et les positions futures choisies ; leurs pertes sont pondérées puis ajoutées à l’objectif. La génération principale continue à choisir le prochain token.', 'The main head predicts t+1. The multi-token block adds heads for t+2, t+3 and selected horizons; their weighted losses are added to the objective. Main generation continues to select the next token.'),
    options: {
      'horizons:one': option('Référence au prochain token', 'Next-token baseline', 'La projection finale apprend uniquement t+1. Cette référence permet de mesurer l’effet d’une supervision supplémentaire sur la même représentation.', 'The output projection learns only t+1. This baseline lets you measure additional supervision on the same representation.'),
      'horizons:multiple': option('Horizon auxiliaire', 'Auxiliary horizon', 'Un horizon maximal de 3 ajoute t+2 et t+3. Le coefficient auxiliaire règle leur contribution à l’objectif et peut modifier l’équilibre avec la prédiction principale.', 'Maximum horizon 3 adds t+2 and t+3. The auxiliary coefficient controls their contribution and may change the balance with main prediction.'),
    },
    observations: {
      mechanism: guide(
        ['Chaque barre donne la perte d’une tête pour son horizon futur ; les cibles absentes et PAD sont ignorées.', 'Each bar gives one head’s loss for its future horizon; absent targets and PAD are ignored.'],
        ['Suivre un même horizon entre captures, puis vérifier si la prédiction principale progresse en validation.', 'Follow the same horizon across captures, then check whether main prediction improves in validation.'],
        ['Les horizons n’ont pas toujours le même nombre de cibles actives ; la perte principale peut baisser alors qu’une tête auxiliaire reste peu utile.', 'Horizons do not always have equal active-target counts; primary loss may fall while an auxiliary head remains unhelpful.'],
      ),
      training: guide(
        ['Les courbes suivent la perte principale t+1 ; les pertes auxiliaires par horizon contribuent aussi à l’objectif d’entraînement.', 'Curves track primary t+1 loss; auxiliary losses by horizon also contribute to the training objective.'],
        ['Comparer la perte principale et chaque horizon avec les mêmes cibles et le même coefficient auxiliaire.', 'Compare primary loss and each horizon using matching targets and auxiliary coefficient.'],
        ['Modifier le coefficient change aussi l’échelle de l’objectif ; la baisse du total ne mesure pas seule un progrès sur t+1.', 'Changing the coefficient also changes objective scale; lower total loss alone does not measure improvement on t+1.'],
      ),
    },
  },
  '33': {
    concept: {
      title: text('Proposer vite, faire vérifier par la cible', 'Propose quickly, verify with the target'),
      body: text('Un petit modèle peut proposer plusieurs tokens à faible coût. Le modèle cible vérifie ces propositions ensemble quand le graphe et la fenêtre le permettent. L’intérêt est de produire la même suite de tokens les plus probables en consacrant moins d’appels au modèle cible.', 'A small model can propose several tokens cheaply. The target verifies those proposals together when the graph and window permit it. The goal is the same sequence of most likely tokens with fewer target-model calls.'),
    },
    technique: text('Le brouillon et la cible utilisent le même tokenizer. Au premier désaccord, la cible émet son propre token et les propositions suivantes sont abandonnées. Une génération indépendante de la cible vérifie l’égalité de la séquence obtenue.', 'Draft and target use the same tokenizer. At the first disagreement, the target emits its own token and remaining proposals are discarded. An independent target generation verifies equality of the resulting sequence.'),
    observations: {
      runtime: guide(
        ['Les tours distinguent propositions acceptées, rejetées et non vérifiées ; le tableau mesure les appels et les durées des deux boucles.', 'Rounds distinguish accepted, rejected and unverified proposals; the table measures calls and duration for both loops.'],
        ['La vérification indépendante doit confirmer la même séquence ; le temps total inclut aussi le travail du brouillon.', 'The independent check should confirm the same sequence; total time also includes draft-model work.'],
        ['Beaucoup de rejets peuvent annuler le gain attendu. Un échec de vérification demande de contrôler modèle, tokenizer et protocole avant d’interpréter le temps.', 'Many rejections can cancel expected gains. Failed verification calls for checking model, tokenizer and protocol before interpreting time.'],
      ),
    },
  },
}
