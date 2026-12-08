import type { Localized } from './curriculum'
import { CHAPTER_ONE_CONCLUSION } from './numeric-tutorial'

const text = (fr: string, en: string): Localized => ({ fr, en })
const conclusion = (...paragraphs: Localized[]) => ({ paragraphs })

export const CHAPTER_CONCLUSIONS: Record<string, { paragraphs: Localized[] }> = {
  '01': { paragraphs: CHAPTER_ONE_CONCLUSION.paragraphs },
  '02': conclusion(
    text('La perte mesure l’erreur des prédictions. Ses gradients indiquent comment une variation des poids modifie cette perte ; l’optimiseur en déduit une correction.', 'Loss measures prediction error. Its gradients indicate how changing weights affects that loss; the optimizer uses them to calculate an update.'),
    text('Comparer les poids avant et après une mise à jour permet de vérifier le calcul. Avec SGD sans régularisation, la correction va dans le sens opposé au gradient. La validation suit les effets de ces corrections sur des exemples non utilisés pour apprendre.', 'Comparing weights before and after an update checks the calculation. With SGD and no weight decay, the update goes against the gradient. Validation tracks the effects of these updates on examples not used for training.'),
    text('Chaque batch utilise les poids modifiés par le précédent. Les mises à jour s’accumulent au fil des époques ; les courbes donnent une vue d’ensemble de leurs effets, et les captures permettent d’examiner des corrections précises.', 'Each batch uses the weights updated by the previous one. Updates accumulate over epochs; curves give an overview of their effects, while captures allow specific updates to be inspected.'),
  ),
  '03': conclusion(
    text('Un jeu de données associe chaque dessin à une étiquette et à un groupe : entraînement, validation ou test. Le contenu, la préparation et la répartition des exemples déterminent ce que le reconnaisseur peut apprendre et ce qui peut être évalué.', 'A dataset associates each drawing with a label and a split: training, validation or test. The content, preparation and distribution of examples determine what the recognizer can learn and what can be evaluated.'),
    text('Examiner le nombre d’exemples et les confusions par chiffre permet de repérer des classes peu représentées. Avec quelques dessins seulement, une seule erreur peut fortement changer l’exactitude mesurée.', 'Inspecting counts and confusions by digit helps identify underrepresented classes. With only a few drawings, a single error can substantially change measured accuracy.'),
  ),
  '04': conclusion(
    text('Réussir sur de nouvelles images MNIST et reconnaître les dessins de l’atelier sont deux observations différentes. Un écart peut venir d’écritures différentes ; une validation qui se dégrade pendant que l’entraînement progresse peut signaler du surapprentissage.', 'Success on new MNIST images and recognition of workshop drawings are two different observations. A gap may reflect different handwriting styles; worsening validation while training improves can indicate overfitting.'),
    text('Le dropout masque des activations ; les variations déplacent, tournent et redimensionnent les images d’entraînement. Comparer chaque méthode à la référence sur les mêmes données et les mêmes dessins permet d’observer son effet, sans gain garanti.', 'Dropout masks activations; image variations shift, rotate and resize training images. Comparing each method with the baseline on the same data and drawings reveals its effect, without a guaranteed improvement.'),
  ),
  '05': conclusion(
    text('Le modèle reçoit un contexte de caractères et produit des scores pour le caractère suivant. La génération répète cette prédiction en ajoutant chaque caractère choisi au contexte.', 'The model receives a character context and produces scores for the next character. Generation repeats this prediction, adding each chosen character to the context.'),
    text('La perte mesure l’erreur de prédiction ; la perplexité exprime cette difficulté sur une autre échelle. Les comparer avec le même découpage du texte et les mêmes réponses attendues. Examiner aussi les textes générés permet de relever répétitions, terminaisons et erreurs sur des débuts de texte non utilisés pour apprendre.', 'Loss measures prediction error; perplexity expresses this difficulty on another scale. Compare them using the same text tokenization and expected answers. Inspecting generated text also reveals repetitions, endings and errors on text prefixes not used for training.'),
  ),
  '06': conclusion(
    text('Une table d’embeddings associe à chaque identifiant de token un vecteur appris. Ces vecteurs deviennent les entrées du réseau qui calcule les scores de continuation.', 'An embedding table associates each token ID with a learned vector. These vectors become the inputs to the network that computes continuation scores.'),
    text('Suivre un token dans la table et les couches suivantes relie sa représentation aux calculs effectués. La proximité de deux vecteurs se mesure dans cet espace appris ; elle ne suffit pas à établir une signification commune.', 'Following a token through the table and subsequent layers connects its representation to the computation. Two vectors can be close in this learned space without establishing that they share a meaning.'),
  ),
  '07': conclusion(
    text('Le tokenizer convertit le texte en identifiants et reconstruit du texte à partir de ces identifiants. Caractères, octets et fusions BPE produisent des vocabulaires et des longueurs de séquence différents.', 'The tokenizer converts text into IDs and reconstructs text from those IDs. Characters, bytes and BPE merges produce different vocabularies and sequence lengths.'),
    text('Vérifier la reconstruction du texte et les fusions apprises sur l’entraînement permet d’examiner ce découpage. La perplexité résume la difficulté à prévoir le prochain token. Calculée par caractère, par octet ou par token BPE, elle ne porte pas sur la même unité.', 'Checking text reconstruction and merges learned from training data helps inspect this segmentation. Perplexity summarizes how difficult it is to predict the next token. Per character, byte or BPE token, it uses different units.'),
  ),
  '08': conclusion(
    text('L’attention utilise les requêtes Q et les clés K pour calculer des coefficients, puis mélange les valeurs V. Le masque causal limite ce mélange au présent et au passé.', 'Attention uses queries Q and keys K to calculate coefficients, then mixes values V. The causal mask limits this mixture to the present and past.'),
    text('Vérifier les positions autorisées et la somme des coefficients aide à contrôler le calcul. Une carte d’attention décrit un mélange interne ; les probabilités des tokens de sortie sont calculées plus loin dans le réseau.', 'Checking allowed positions and coefficient sums helps verify the computation. An attention map describes an internal mixture; output-token probabilities are calculated later in the network.'),
  ),
  '09': conclusion(
    text('Plusieurs têtes calculent des mélanges d’attention en parallèle. Leurs sorties sont réunies, tandis que les représentations positionnelles donnent au modèle une information sur l’ordre des tokens.', 'Multiple heads compute attention mixtures in parallel. Their outputs are joined, while positional representations give the model information about token order.'),
    text('Vérifier les dimensions par tête et la réunion des sorties permet de suivre le calcul. Une table positionnelle apprise possède un nombre limité de positions utilisables.', 'Checking per-head dimensions and joined outputs helps trace the computation. A learned positional table has a limited number of usable positions.'),
  ),
  '10': conclusion(
    text('Un bloc transformer combine l’attention entre positions et un FFN appliqué à chaque position. Les connexions résiduelles ajoutent les transformations à leurs entrées ; les normalisations règlent l’échelle des représentations.', 'A transformer block combines attention across positions with an FFN applied at each position. Residual connections add transformations to their inputs; normalization controls representation scale.'),
    text('Suivre ces chemins dans une capture permet de relier le graphe aux activations et aux gradients. La validation et les générations à partir de nouveaux textes servent à évaluer le comportement du modèle assemblé.', 'Tracing these paths in a capture connects the graph to activations and gradients. Validation and generation from new texts help evaluate the assembled model’s behavior.'),
  ),
  '11': conclusion(
    text('Ajouter des couches allonge le trajet des représentations et des gradients. L’initialisation, les résidus et les normalisations influencent la stabilité de l’apprentissage.', 'Adding layers lengthens the path of representations and gradients. Initialization, residuals and normalization affect learning stability.'),
    text('Comparer plusieurs couches et étapes, leurs normes et la perte, permet de diagnostiquer une évolution. Une seule mesure de leur taille ne démontre ni disparition ni explosion des gradients ; des valeurs infinies ou invalides signalent un calcul à examiner.', 'Comparing layers and steps, their norms and loss helps diagnose a trend. One size measurement does not establish vanishing or exploding gradients; infinite or invalid values signal a computation to inspect.'),
  ),
  '12': conclusion(
    text('Le corpus et sa préparation définissent les exemples de préentraînement. Les limites entre documents, les copies et la répartition en groupes influencent ce que le modèle voit et ce que les mesures évaluent.', 'The corpus and its preparation define pretraining examples. Document boundaries, copies and group assignments affect what the model sees and what the measurements evaluate.'),
    text('Le rapport de corpus permet de vérifier sources, licences, langues et effectifs. Les résultats décrivent les documents évalués ; une baisse de perte sur ce corpus ne démontre pas une compétence générale.', 'The corpus report helps check sources, licenses, languages and counts. Results describe the evaluated documents; lower loss on this corpus does not establish general capability.'),
  ),
  '13': conclusion(
    text('Un budget de mises à jour limite le nombre de corrections des poids. Dans l’expérience guidée, chaque batch produit une correction, le taux reste constant et le budget s’arrête à 20 mises à jour.', 'An update budget limits how many times weights are corrected. In the guided experiment, each batch supplies one update, the rate remains constant and the budget ends at 20 updates.'),
    text('Les compteurs distinguent mises à jour, époques et tokens consommés. Les explorations facultatives montrent comment plusieurs batchs peuvent contribuer à une correction et comment un programme peut faire évoluer le taux.', 'Counters distinguish updates, epochs and consumed tokens. Optional explorations show how several batches can contribute to one update and how a schedule can change the learning rate.'),
  ),
  '14': conclusion(
    text('Une ablation compare une modification à une référence en conservant les conditions qui donnent un sens à la mesure. Les différences de configuration et les différences de résultats se lisent séparément.', 'An ablation compares one change with a baseline while preserving conditions that make the measurement meaningful. Configuration differences and result differences are read separately.'),
    text('Comparer données, tokenizer, cibles, budget et graines, puis examiner les cas d’échec, permet d’interpréter un écart. L’absence de doublon détecté ne garantit pas l’absence de tout chevauchement entre les données d’apprentissage et d’évaluation.', 'Comparing data, tokenizer, targets, budget and seeds, then inspecting failures, helps interpret a difference. Finding no duplicates does not guarantee that all contamination is absent.'),
  ),
  '15': conclusion(
    text('Dans SwiGLU, une branche passée par SiLU module une autre branche par multiplication. Le produit est projeté vers le résidu. Le parcours guidé conserve LayerNorm et les positions apprises pour étudier cette porte.', 'In SwiGLU, a SiLU-transformed branch modulates another branch through multiplication. The product is projected into the residual stream. The guided path retains LayerNorm and learned positions to study this gate.'),
    text('Suivre une même coordonnée dans les deux branches et leur sortie permet de comprendre le produit. Les facteurs SiLU peuvent être négatifs. La comparaison de LayerNorm avec RMSNorm constitue une exploration facultative distincte.', 'Following one coordinate through both branches and their output explains the product. SiLU factors can be negative. Comparing LayerNorm with RMSNorm is a separate optional exploration.'),
  ),
  '16': conclusion(
    text('RoPE fait tourner les composantes de Q et K par paires selon leur position. Ces rotations introduisent une information positionnelle dans les scores d’attention.', 'RoPE rotates Q and K components in pairs according to their position. These rotations introduce positional information into attention scores.'),
    text('Examiner une paire avant et après rotation permet de vérifier son angle et sa norme, aux arrondis près. Les scores et coefficients d’attention montrent ensuite l’effet sur le mélange des positions.', 'Inspecting a pair before and after rotation helps check its angle and length, allowing for rounding. Attention scores and coefficients then show the effect on the mixture of positions.'),
  ),
  '17': conclusion(
    text('MHA, MQA et GQA diffèrent par le partage des têtes de clés et de valeurs entre les têtes de requêtes. Le nombre de têtes Q et le nombre de têtes K/V se règlent séparément.', 'MHA, MQA and GQA differ in how key and value heads are shared among query heads. Query-head and K/V-head counts are configured separately.'),
    text('Suivre la répétition de K/V et mesurer les tableaux de nombres conservés dans le cache permet de vérifier le partage. Comparer aussi les paramètres et les prédictions ; un cache plus petit ne garantit pas une réduction de tous les coûts.', 'Tracing K/V repetition and measuring the arrays of numbers stored in the cache helps verify sharing. Also compare parameters and predictions; a smaller cache does not guarantee that every cost decreases.'),
  ),
  '18': conclusion(
    text('Le masque d’attention définit les positions accessibles à chaque requête. Une fenêtre de 4 autorise la position courante et jusqu’à trois positions précédentes. Cette expérience conserve la profondeur du réseau pour observer le changement de masque.', 'The attention mask defines which positions each query can access. A window of 4 allows the current position and up to three preceding ones. This experiment retains network depth to inspect the mask change.'),
    text('Examiner le masque puis les coefficients distingue les accès autorisés du mélange réellement calculé. Une restriction locale appliquée à une matrice dense ne garantit pas un calcul plus rapide.', 'Inspecting the mask and then the coefficients distinguishes allowed access from the computed mixture. A local restriction applied to a dense matrix does not guarantee faster computation.'),
  ),
  '19': conclusion(
    text('Le cache KV conserve des clés et valeurs déjà calculées pour la génération suivante. Le préremplissage traite le contexte initial ; le décodage ajoute ensuite les nouveaux tokens.', 'The KV cache retains computed keys and values for subsequent generation. Prefill processes the initial context; decoding then adds new tokens.'),
    text('Comparer les scores de sortie à la référence sans cache permet de vérifier l’accord des résultats. Lire aussi les positions et les octets conservés, ainsi que le recalcul du cache quand les derniers tokens remplacent les plus anciens dans le contexte.', 'Comparing output scores with the uncached reference checks agreement between results. Also inspect stored positions and bytes, and cache rebuilds when the latest tokens replace the oldest in the context.'),
  ),
  '20': conclusion(
    text('Le coût d’une génération dépend du travail effectué, du chemin de calcul et du matériel. Chargement, préremplissage, décodage, débit et mémoire décrivent des aspects différents de cette exécution.', 'Generation cost depends on the work, computation path and hardware. Loading, prefill, decoding, throughput and memory describe different aspects of the execution.'),
    text('Comparer les mêmes contextes et les scores de sortie avant conversion en probabilités permet de mesurer les écarts de précision. Pour comparer les performances, répéter les mesures de temps et préciser ce que comptent les mesures de mémoire.', 'Comparing the same contexts and output scores before conversion to probabilities helps measure numerical differences. To compare performance, repeat timing measurements and state what memory measurements include.'),
  ),
  '21': conclusion(
    text('Un MoE utilise un routeur pour sélectionner des experts à chaque position. Les poids de routage combinent les sorties des experts retenus.', 'An MoE uses a router to select experts at each position. Routing weights combine the selected experts’ outputs.'),
    text('Comparer affectations, poids Top-k et calculs exécutés permet de suivre cette sélection. Le nombre total de paramètres inclut les experts qui ne sont pas activés pour un token donné.', 'Comparing assignments, Top-k weights and executed computations helps trace selection. Total parameter count includes experts that are not activated for a given token.'),
  ),
  '22': conclusion(
    text('La perte d’équilibrage ajoute une mesure d’erreur pour encourager le routeur à mieux répartir les tokens. Le parcours guidé change son coefficient en conservant les mêmes experts et le même Top-k.', 'Balance loss adds an error measure that encourages the router to distribute tokens more evenly. The guided path changes its coefficient while retaining the same experts and Top-k.'),
    text('Comparer les affectations par expert avec la perte de validation permet d’examiner l’effet obtenu. Un routage équilibré ne suffit pas à établir la qualité des prédictions. L’ajout d’une branche partagée est une exploration facultative qui ajoute aussi des calculs et des paramètres.', 'Comparing assignments per expert alongside validation loss helps inspect the effect. Balanced routing does not establish prediction quality. Adding a shared branch is an optional exploration that also adds computation and parameters.'),
  ),
  '23': conclusion(
    text('Une mémoire récurrente met à jour un état au fil des positions et en extrait une sortie. Ses portes règlent l’écriture et la rétention ; la convolution causale utilise le présent et le passé.', 'A recurrent memory updates a state across positions and reads an output from it. Its gates control writing and retention; the causal convolution uses the present and past.'),
    text('Suivre l’état, les portes et les sorties permet de relier chaque réponse aux mises à jour précédentes. Les normes indiquent la taille globale des valeurs enregistrées ; elles ne mesurent pas à elles seules la qualité de la mémoire.', 'Tracing the state, gates and outputs connects each response to preceding updates. Norms describe the combined size of recorded values; they do not measure memory quality on their own.'),
  ),
  '24': conclusion(
    text('Un réseau hybride combine des états récurrents et des mélanges d’attention. La sortie d’un étage de mémoire devient une représentation utilisée par l’étage suivant.', 'A hybrid network combines recurrent states and attention mixtures. The output of a memory stage becomes a representation used by the next stage.'),
    text('Suivre cette représentation jusqu’aux requêtes d’attention permet de vérifier leur articulation. Les frontières des documents délimitent les exemples ; les états ne sont pas transmis d’un document à l’autre.', 'Tracing this representation into attention queries helps verify how the stages connect. Document boundaries delimit examples; states are not carried from one document to another.'),
  ),
  '25': conclusion(
    text('Un goulot latent produit une représentation compacte commune, à partir de laquelle les clés et valeurs sont reconstruites. Le cache peut conserver ces latents partagés.', 'A latent bottleneck produces a shared compact representation from which keys and values are reconstructed. The cache can retain these shared latents.'),
    text('Examiner les tableaux de nombres réellement conservés et compter chaque donnée partagée une seule fois permet de mesurer la place occupée par le cache. La validation et les prédictions indiquent l’effet de cette contrainte sur le modèle.', 'Inspecting stored arrays of numbers and counting each shared item once measures cache storage. Validation and predictions show how this constraint affects the model.'),
  ),
  '26': conclusion(
    text('Plusieurs couches peuvent utiliser les mêmes clés et valeurs. Dans le graphe, elles sont reliées aux mêmes briques, qui effectuent le calcul une seule fois avec les mêmes poids.', 'Several layers can use the same keys and values. In the graph, they connect to the same bricks, which calculate them once using the same weights.'),
    text('Suivre ces connexions permet de vérifier quelles couches partagent réellement le calcul. Comparer les paramètres, le cache et les prédictions avec une référence sans partage en mesure les effets.', 'Following these connections shows which layers actually share computation. Comparing parameters, cache and predictions with an unshared baseline measures its effects.'),
  ),
  '27': conclusion(
    text('Une table propre à chaque couche fournit une représentation du token d’origine. Une projection et une porte règlent l’injection ajoutée au flux résiduel.', 'A layer-specific table provides a representation of the original token. A projection and gate control the injection added to the residual stream.'),
    text('Examiner séparément l’embedding, la projection, la porte et la somme résiduelle permet de suivre cette contribution. Son effet sur les prédictions se mesure par comparaison avec la même construction sans injection.', 'Inspecting the embedding, projection, gate and residual sum separately helps trace this contribution. Its effect on predictions is measured against the same construction without injection.'),
  ),
  '28': conclusion(
    text('Deux flux résiduels conservent des représentations entre les blocs. Des portes apprises contrôlent leur lecture et l’écriture des nouvelles contributions.', 'Two residual streams retain representations between blocks. Learned gates control reading from them and writing new contributions.'),
    text('Suivre chaque lecture et chaque flux mis à jour permet de vérifier les échanges du graphe. Les activations et gradients doivent être rattachés au flux et à l’étape observés.', 'Tracing each read and updated stream helps verify exchanges in the graph. Activations and gradients must be associated with the observed stream and step.'),
  ),
  '29': conclusion(
    text('Des motifs locaux de tokens, ou n-grammes, adressent une table de vecteurs appris par hachage. La représentation récupérée enrichit les calculs du réseau.', 'Local token patterns, or n-grams, address a table of learned vectors through hashing. The retrieved representation enriches the network computation.'),
    text('Examiner les indices et les vecteurs permet de suivre ces accès. Deux motifs peuvent partager une case par collision ; la taille de la table influence son stockage et les motifs qu’elle peut distinguer.', 'Inspecting indices and vectors helps trace these lookups. Two patterns can collide in one slot; table size affects storage and the patterns it can distinguish.'),
  ),
  '30': conclusion(
    text('Un indexeur sélectionne des blocs du passé, puis l’attention calcule les scores des clés retenues. Une perte auxiliaire entraîne l’indexeur à partir d’une attention dense de référence détachée du gradient.', 'An indexer selects past blocks, then attention computes scores for the retained keys. An auxiliary loss trains the indexer using a detached dense attention reference.'),
    text('Lire les blocs retenus et les clés calculées permet de vérifier la sélection. Le bilan de coût doit inclure le calcul auxiliaire d’entraînement, en plus de l’attention sélectionnée.', 'Reading selected blocks and computed keys helps verify selection. The cost assessment must include auxiliary training computation as well as the selected attention.'),
  ),
  '31': conclusion(
    text('Muon transforme par itérations la direction de mise à jour des paramètres matriciels. Les paramètres vectoriels suivent le traitement AdamW associé.', 'Muon iteratively transforms the update direction of matrix parameters. Vector parameters use the associated AdamW treatment.'),
    text('Comparer directions, normes et poids avant et après mise à jour permet d’examiner ce traitement. Les comparaisons avec AdamW doivent conserver une référence explicite, en relevant aussi le taux d’apprentissage et la durée.', 'Comparing directions, norms and weights before and after updates helps inspect this treatment. Comparisons with AdamW need an explicit baseline, including learning rate and elapsed time.'),
  ),
  '32': conclusion(
    text('La tête principale prédit le prochain token. Une seule brique multi-token ajoute des têtes auxiliaires pour les horizons suivants, en conservant la normalisation finale et le reste de la construction.', 'The main head predicts the next token. One multi-token block adds auxiliary heads for later horizons while retaining final normalization and the rest of the construction.'),
    text('Comparer le coefficient 0 à 0,2 sur le même graphe isole l’ajout de la contribution auxiliaire. Les pertes par horizon suivent les cibles actives ; les positions sans cible future et les cibles PAD sont ignorées.', 'Comparing coefficient 0 with 0.2 on the same graph isolates the added auxiliary contribution. Losses by horizon follow active targets; positions without a future target and PAD targets are ignored.'),
  ),
  '33': conclusion(
    text('Le brouillon propose plusieurs tokens, puis la cible les vérifie. Dans le protocole glouton, une proposition est acceptée si elle correspond au choix de la cible ; au premier désaccord, la cible fournit son token.', 'The draft proposes several tokens, then the target checks them. In the greedy protocol, a proposal is accepted when it matches the target choice; at the first disagreement, the target supplies its token.'),
    text('Comparer la continuation à celle de la cible seule vérifie la fidélité. Le nombre de propositions acceptées, les appels exécutés et la durée mesurent le coût ; ajouter un brouillon ne garantit pas une accélération.', 'Comparing the continuation with the target-only continuation checks fidelity. Accepted proposals, executed calls and elapsed time measure cost; adding a draft does not guarantee a speedup.'),
  ),
  '34': conclusion(
    text('Le GPT-2 réduit combine positions apprises, attention causale, FFN, résidus et LayerNorm. Les dossiers d’architecture rattachent ces mécanismes à une variante et à une révision précises.', 'The reduced GPT-2 combines learned positions, causal attention, FFNs, residuals and LayerNorm. Architecture dossiers connect these mechanisms to a specific variant and revision.'),
    text('Comparer le graphe exécuté aux configurations permet de repérer les conventions communes et les différences avec gpt-oss. Les résultats de la petite construction évaluent ses propres poids, données et dimensions.', 'Comparing the executed graph with configurations reveals shared conventions and differences with gpt-oss. Results from the small construction evaluate its own weights, data and dimensions.'),
  ),
  '35': conclusion(
    text('La variante dense associe RMSNorm, RoPE, GQA et SwiGLU. Une variante à experts ajoute un routage et une branche partagée selon la construction choisie.', 'The dense variant combines RMSNorm, RoPE, GQA and SwiGLU. An expert variant adds routing and a shared branch according to the chosen construction.'),
    text('Lire les formes Q/K/V, les sorties du FFN et les paramètres sélectionnés permet de comparer ces calculs. La variante et la révision du dossier Llama déterminent les conventions de référence.', 'Reading Q/K/V shapes, FFN outputs and selected parameters helps compare these computations. The Llama dossier’s variant and revision determine the reference conventions.'),
  ),
  '36': conclusion(
    text('La répartition de l’attention entre les couches indique lesquelles lisent les positions voisines ou tout le passé. Les variantes d’injection par couche et de partage K/V changent les valeurs ou les briques qui les calculent.', 'The attention pattern across layers specifies which read nearby positions or the entire past. Layer-specific injection and K/V-sharing variants change the values or the bricks that calculate them.'),
    text('Vérifier les masques et les liens entre les briques qui calculent les valeurs et celles qui les utilisent permet de suivre ces choix. La configuration Gemma référencée fournit la répartition des couches et les partages à comparer aux mécanismes construits.', 'Checking masks and links between the bricks that calculate values and those that use them helps trace these choices. The referenced Gemma configuration provides the layer pattern and sharing to compare with the constructed mechanisms.'),
  ),
  '37': conclusion(
    text('Les variantes dense, hybride et à experts combinent différemment FFN, mémoire récurrente, attention et routage. Leur graphe détermine quelles transformations sont exécutées à chaque étage.', 'Dense, hybrid and expert variants combine FFNs, recurrent memory, attention and routing differently. Their graph determines which transformations execute at each stage.'),
    text('Comparer les connexions, les états et les experts sélectionnés permet de distinguer ces variantes. Les dossiers Qwen précisent les références et leur portée ; les mesures décrivent la construction effectivement entraînée.', 'Comparing connections, states and selected experts helps distinguish these variants. Qwen dossiers specify the references and their scope; measurements describe the construction actually trained.'),
  ),
  '38': conclusion(
    text('Le SFT ajuste un modèle à partir de démonstrations de conversations. Le masque de perte supervise les tokens de réponse assistant et de fin, en laissant les questions et les en-têtes hors de la perte.', 'SFT adapts a model using conversation demonstrations. The loss mask supervises assistant-response and end tokens, excluding questions and headers from the loss.'),
    text('Vérifier le format des messages et les cibles actives permet de contrôler cette adaptation. Les réponses à des nouvelles questions complètent la perte pour évaluer ce que le modèle produit.', 'Checking message format and active targets helps verify this adaptation. Answers to new questions complement loss when evaluating what the model produces.'),
  ),
  '39': conclusion(
    text('LoRA apprend une correction de faible rang sur les projections choisies, tandis que la base reste gelée. QLoRA conserve une base quantifiée sur 4 bits et des adaptateurs en virgule flottante.', 'LoRA learns a low-rank correction on selected projections while the base stays frozen. QLoRA keeps a 4-bit quantized base and floating-point adapters.'),
    text('Comparer paramètres entraînables, stockage et réponses depuis la même base permet de mesurer l’adaptation. Le format de quantification et les métadonnées des adaptateurs font partie du modèle à conserver.', 'Comparing trainable parameters, storage and answers from the same base helps measure adaptation. Quantization format and adapter metadata are part of the model that must be retained.'),
  ),
  '40': conclusion(
    text('DPO compare une réponse préférée et une réponse rejetée pour une même question, relativement à une référence gelée. L’objectif modifie leur marge de log-probabilités selon le coefficient beta.', 'DPO compares preferred and rejected answers to the same question relative to a frozen reference. The objective changes their log-probability margin according to the beta coefficient.'),
    text('Examiner les deux réponses et leurs scores permet de suivre cette préférence. Une préférence du jeu de données ne prouve pas la vérité d’une réponse ; l’évaluation doit aussi porter sur les résultats attendus.', 'Inspecting both answers and their scores helps trace the preference. A dataset preference does not establish an answer’s truth; evaluation must also consider expected results.'),
  ),
  '41': conclusion(
    text('GRPO échantillonne des réponses en groupe et utilise leurs récompenses relatives pour ajuster le modèle. La récompense vérifie ici le résultat d’un calcul arithmétique.', 'GRPO samples answers in groups and uses their relative rewards to update the model. Here, the reward checks an arithmetic result.'),
    text('Lire réponses, récompenses et avantages ensemble permet d’interpréter la mise à jour. Des récompenses toutes identiques donnent des avantages nuls ; la réussite sur de nouvelles questions reste la mesure du comportement recherché.', 'Reading answers, rewards and advantages together helps interpret the update. Identical rewards produce zero advantages; success on new questions remains the measure of the intended behavior.'),
  ),
  '42': conclusion(
    text('La distillation entraîne un petit modèle, l’étudiant, à partir des réponses attendues et des probabilités d’un professeur dont les poids restent fixes. La température règle la place donnée aux réponses moins probables.', 'Distillation trains a smaller model, the student, from expected answers and probabilities supplied by a teacher with fixed weights. Temperature controls how much attention is given to less likely answers.'),
    text('Vérifier la correspondance des identifiants du tokenizer et les contributions de perte permet de contrôler le transfert. Comparer aussi étudiant et professeur sur les mêmes exemples non utilisés pour apprendre, avec leurs coûts respectifs.', 'Checking tokenizer-ID correspondence and loss contributions helps verify the transfer. Also compare student and teacher on the same examples not used for training, along with their respective costs.'),
  ),
  '43': conclusion(
    text('Un modèle rechargeable réunit construction, poids, tokenizer et règles de préparation. Les petites corrections apprises par les adaptateurs et les poids quantifiés exigent aussi les réglages nécessaires pour reconstruire leurs calculs.', 'A reloadable model includes its construction, weights, tokenizer and preparation rules. Learned adapter corrections and quantized weights also require settings that reconstruct their computations.'),
    text('Recharger l’archive puis comparer scores de sortie et texte généré avec le même préfixe, la même graine et les mêmes options permet de vérifier l’export.', 'Reloading the archive and comparing output scores and generated text with the same prefix, seed and options helps verify the export.'),
  ),
  '44': conclusion(
    text('Un démonstrateur relie un usage précis à un modèle et à des essais enregistrés. La construction, les données et le protocole d’évaluation rendent ses résultats vérifiables.', 'A demonstrator connects a specific use to a model and recorded trials. Its construction, data and evaluation protocol make its results verifiable.'),
    text('Présenter ensemble réussites, erreurs, coût et limites des mesures permet d’en préciser le périmètre. Un export rechargeable conserve le modèle utilisé pour ces essais.', 'Presenting successes, errors, cost and measurement limits together clarifies their scope. A reloadable export preserves the model used for those trials.'),
  ),
}
