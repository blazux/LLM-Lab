import type { Localized } from './curriculum'
import type { ChapterTeaching } from './chapter-teaching'

const text = (fr: string, en: string): Localized => ({ fr, en })
const guide = (what: [string, string], interpret: [string, string], watch: [string, string]) => ({ what: text(...what), interpret: text(...interpret), watch: text(...watch) })
const option = (fr: string, en: string, bodyFr: string, bodyEn: string) => ({ title: text(fr,en), body: text(bodyFr,bodyEn) })

const familyTraining = guide(
  ['Les pertes mesurent la prédiction du prochain token ; les captures suivent les valeurs des blocs assemblés.', 'Losses measure next-token prediction; captures follow values in the assembled blocks.'],
  ['Une progression se lit sur plusieurs étapes et sur les textes de validation, avec le même tokenizer et les mêmes cibles.', 'Progress is read across several steps and on validation texts, using the same tokenizer and targets.'],
  ['Une perte instable ou des valeurs non finies demandent de revoir le taux et l’échelle des activations ; comparer les familles avec le même protocole.', 'Unstable loss or nonfinite values call for checking the learning rate and activation scale; compare families using the same protocol.'],
)
const familyGeneration = guide(
  ['Chaque continuation est produite par les poids entraînés sur le petit corpus.', 'Each continuation is produced by weights trained on the small corpus.'],
  ['Comparer plusieurs préfixes réservés avec les mêmes options permet de suivre le comportement appris.', 'Comparing several held-out prefixes with identical options follows learned behavior.'],
  ['Un texte plausible isolé reste un exemple : relever aussi les répétitions, erreurs et arrêts précoces.', 'One plausible text remains one example: also record repetition, errors and early stops.'],
)
const conversationData = guide(
  ['Chaque exemple associe des messages à une réponse assistant ; le groupe réserve des exemples à l’évaluation.', 'Each example pairs messages with an assistant answer; its data group keeps examples separate for evaluation.'],
  ['Les questions fournissent le contexte ; les tokens des réponses attendues servent de cibles avec le tokenizer de la base.', 'Questions supply context; expected-answer tokens provide targets using the base tokenizer.'],
  ['Vérifier réponses, groupes et tokens inconnus : une réponse mal étiquetée ou inconnue du vocabulaire fournit un mauvais signal.', 'Check answers, data groups and unknown tokens: a mislabeled answer or one outside the vocabulary provides a poor learning signal.'],
)

export const FAMILY_TEACHING: Record<string, ChapterTeaching> = {
  '34': {
    concept: {
      title: text('GPT : répéter un même bloc causal', 'GPT: repeat one causal block'),
      body: text('Un modèle GPT apprend à poursuivre un texte en empilant des blocs qui lisent seulement les tokens précédents. La profondeur permet de transformer plusieurs fois la même représentation.', 'A GPT model learns to continue text by stacking blocks that read only preceding tokens. Depth transforms the same representation several times.'),
    },
    technique: text('Cette reconstruction réduite assemble embeddings de tokens et de positions, attention causale multi-tête, résidus, LayerNorm et FFN GELU. Une tête finale donne les scores du prochain token ; les dimensions et le corpus restent ceux de cet exercice.', 'This reduced reconstruction combines token and position embeddings, causal multi-head attention, residual paths, LayerNorm and GELU FFNs. A final head supplies next-token scores; dimensions and corpus remain those of this exercise.'),
    observations: {
      mechanism: guide(
        ['Les cartes suivent les opérations sélectionnées dans les deux blocs, sur un exemple capturé.', 'Maps follow selected operations in both blocks on one captured example.'],
        ['Les résidus conservent un chemin entre les blocs ; les normalisations changent l’échelle des valeurs avant leurs transformations.', 'Residual paths connect blocks; normalization changes value scale before their transformations.'],
        ['Des dimensions incohérentes interrompent le calcul ; une bonne reconstruction du graphe ne garantit pas la qualité du texte appris.', 'Inconsistent dimensions stop computation; correctly reconstructing the graph does not guarantee learned text quality.'],
      ),
      training: familyTraining, generation: familyGeneration,
    },
  },
  '35': {
    concept: {
      title: text('Llama : faire évoluer les blocs connus', 'Llama: evolve familiar blocks'),
      body: text('Les familles de transformers combinent des choix de position, de normalisation et de FFN. Ces mécanismes modifient la circulation des informations et le coût du modèle, tout en gardant la prédiction du prochain token.', 'Transformer families combine choices of position encoding, normalization and FFN. These mechanisms change information flow and model cost while retaining next-token prediction.'),
    },
    technique: text('Le modèle réduit remplace les positions apprises par RoPE, LayerNorm par RMSNorm et le FFN GELU par SwiGLU. GQA partage K/V entre plusieurs têtes de requêtes. Les projections sans biais et les résidus complètent cette composition inspirée de Llama.', 'The reduced model replaces learned positions with RoPE, LayerNorm with RMSNorm and GELU FFNs with SwiGLU. GQA shares K/V among several query heads. Bias-free projections and residual paths complete this Llama-inspired composition.'),
    observations: {
      mechanism: guide(
        ['Les opérations affichent les valeurs après RMSNorm, les rotations et le mélange des branches SwiGLU.', 'Operations display values after RMSNorm, rotations and SwiGLU branch mixing.'],
        ['Suivre une même position relie normalisation, porte multiplicative et résidu ; K/V restent partagés entre les têtes prévues.', 'Following one position connects normalization, multiplicative gating and the residual; K/V remain shared across the intended heads.'],
        ['Vérifier largeur rotative, têtes et répétitions si le graphe échoue ; comparer les résultats à données et budgets identiques.', 'Check rotary width, heads and repetitions if the graph fails; compare results using identical data and budgets.'],
      ),
      training: familyTraining, generation: familyGeneration,
    },
  },
  '36': {
    concept: {
      title: text('Gemma : combiner attention locale et globale', 'Gemma: combine local and global attention'),
      body: text('Une couche locale lit un voisinage récent ; une couche globale peut relier des positions plus éloignées. Les alterner crée des chemins de lecture complémentaires.', 'A local layer reads a recent neighborhood; a global layer can connect more distant positions. Alternating them creates complementary reading paths.'),
    },
    technique: text('Dans cette reconstruction réduite inspirée de Gemma, le premier masque limite la lecture à une fenêtre de quatre positions et le second garde une attention causale globale. Les autres blocs RMSNorm, RoPE et SwiGLU sont repris du modèle précédent.', 'In this reduced Gemma-inspired reconstruction, the first mask limits reading to a four-position window and the second retains global causal attention. RMSNorm, RoPE and SwiGLU blocks are reused from the previous model.'),
    options: {
      local: option('Fenêtre locale', 'Local window', 'Limiter les clés accessibles concentre chaque couche sur un contexte proche. Les tokens plus anciens doivent influencer la suite par les couches et représentations intermédiaires.', 'Limiting accessible keys focuses each layer on nearby context. Older tokens must affect later computation through intermediate layers and representations.'),
      global: option('Attention globale causale', 'Global causal attention', 'Chaque position peut lire tout le passé encore présent dans le contexte. Ce chemin relie directement des éléments éloignés, avec davantage de positions candidates.', 'Each position can read all past positions still in context. This path directly connects distant elements, with more candidate positions.'),
    },
    observations: {
      mechanism: guide(
        ['Les masques et cartes d’attention distinguent les positions accessibles dans chaque bloc.', 'Masks and attention maps distinguish accessible positions in each block.'],
        ['La première couche doit avoir une bande locale ; la seconde autorise tout le passé, sans ouvrir l’accès au futur.', 'The first layer should show a local band; the second allows the entire past without opening access to the future.'],
        ['Une fenêtre trop courte peut perdre des dépendances utiles ; une carte plus clairsemée ne démontre pas à elle seule un gain de vitesse.', 'An overly short window can lose useful dependencies; a sparser map alone does not demonstrate a speed gain.'],
      ),
      training: familyTraining, generation: familyGeneration,
    },
  },
  '37': {
    concept: {
      title: text('Qwen : associer lecture et mémoire', 'Qwen: combine reading and memory'),
      body: text('Une architecture hybride confie certains échanges à une mémoire récurrente et d’autres à l’attention. La mémoire résume le passé dans un état ; l’attention relit les représentations disponibles.', 'A hybrid architecture assigns some exchanges to recurrent memory and others to attention. Memory summarizes the past in a state; attention rereads available representations.'),
    },
    technique: text('Cette petite variante inspirée de Qwen compare un modèle à attention à un modèle qui enchaîne mémoire delta, attention et FFN. Elle réutilise RoPE, GQA et SwiGLU ; le tokenizer octets est préparé avant de régler le vocabulaire du graphe.', 'This small Qwen-inspired variant compares an attention model with a model that combines delta memory, attention and an FFN. It reuses RoPE, GQA and SwiGLU; the byte tokenizer is prepared before setting the graph vocabulary.'),
    options: {
      dense: option('Attention', 'Attention', 'L’attention conserve une lecture directe des positions. Cette référence permet de comparer l’hybride avec les mêmes données et cibles.', 'Attention retains direct reading of positions. This baseline allows comparison with the hybrid using matching data and targets.'),
      hybrid: option('Mémoire + attention', 'Memory + attention', 'Les étages récurrents actualisent un état de taille fixe. Ils peuvent réduire certaines lectures du passé, mais le résumé peut aussi perdre une information utile.', 'Recurrent stages update a fixed-size state. They can reduce some past-position reads, but the summary may also lose useful information.'),
    },
    observations: {
      mechanism: guide(
        ['Les captures suivent les sorties des étages de mémoire et du bloc d’attention conservé.', 'Captures follow outputs of the memory stages and retained attention block.'],
        ['Comparer les mêmes textes relie le changement de chemin aux pertes et aux réponses ; la norme finale de mémoire décrit son échelle.', 'Comparing matching texts connects the path change to losses and answers; final memory norm describes its scale.'],
        ['Une mémoire de grande norme ne prouve pas une meilleure mémorisation. Vérifier contexte, vocabulaire et protocole avant de comparer les variantes.', 'A large memory norm does not prove better recall. Check context, vocabulary and protocol before comparing variants.'],
      ),
      training: familyTraining, generation: familyGeneration,
    },
  },
  '38': {
    concept: {
      title: text('SFT : apprendre comment répondre', 'SFT: learn how to answer'),
      body: text('Un modèle qui poursuit du texte n’a pas forcément appris à répondre à une question. L’adaptation supervisée fournit des échanges et leurs réponses attendues pour lui apprendre ce comportement.', 'A text-continuation model has not necessarily learned to answer a question. Supervised fine-tuning supplies exchanges and expected answers to teach that behavior.'),
    },
    technique: text('SFT signifie adaptation supervisée : reprendre une base et entraîner ses réponses avec des exemples corrects. Les tokens des réponses de l’assistant servent à calculer l’erreur ; les questions et les rôles servent de contexte. Les exemples de validation restent séparés de l’apprentissage.', 'SFT means supervised fine-tuning: reuse a base model and train its answers on correct examples. Assistant-answer tokens supply the error calculation; questions and roles supply context. Validation examples remain separate from learning.'),
    observations: {
      data: conversationData,
      mechanism: guide(
        ['La perte sur les réponses et le nombre de paramètres appris décrivent l’adaptation.', 'Response loss and the learned-parameter count describe adaptation.'],
        ['Une baisse sur la validation et des réponses correctes à des questions de validation indiquent un transfert du comportement attendu.', 'Lower validation loss and correct answers to validation questions indicate transfer of the expected behavior.'],
        ['Des réponses répétées ou des erreurs sur les questions nouvelles invitent à revoir exemples et budget, même si l’entraînement progresse.', 'Repeated answers or errors on new questions call for reviewing examples and budget, even when training improves.'],
      ),
      generation: guide(
        ['Le sélecteur compare la base avant adaptation au modèle final sur la même question.', 'The selector compares the pre-adaptation base with the final model on the same question.'],
        ['Garder question et options identiques permet d’observer le changement de réponse.', 'Keeping question and options identical reveals the response change.'],
        ['Une réussite sur une question apprise doit être complétée par des questions de validation et des formulations différentes.', 'Success on a learned question should be supplemented by validation questions and different wording.'],
      ),
    },
  },
  '39': {
    concept: {
      title: text('LoRA : apprendre une petite correction', 'LoRA: learn a small correction'),
      body: text('Adapter tous les poids peut coûter beaucoup de mémoire. LoRA garde les poids de base fixes et apprend de petites matrices, appelées adaptateurs, pour corriger certaines couches linéaires. Il y a ainsi moins de poids à ajuster.', 'Updating every weight can require substantial memory. LoRA keeps base weights fixed and learns small matrices, called adapters, to adjust selected linear layers. This reduces the number of weights to update.'),
    },
    technique: text('Les couches cochées reçoivent deux petites matrices dont la taille dépend du rang choisi. QLoRA stocke en plus leurs poids de base sur quatre bits pour prendre moins de place, puis les reconvertit en nombres utilisables pour le calcul. Les réponses et le tokenizer suivent le même protocole supervisé que SFT.', 'Selected layers receive two small matrices whose size depends on the chosen rank. QLoRA also stores their base weights in four bits to take less space, then converts them back to usable numbers for computation. Answers and tokenizer follow the same supervised protocol as SFT.'),
    options: {
      'stage:lora': option('LoRA', 'LoRA', 'Les poids de base gardent leur précision habituelle ; seules les petites matrices des couches choisies apprennent. Le rang règle la taille de cette correction et le nombre de paramètres appris.', 'The base retains floating-point weights; only small matrices in selected projections learn. Rank sets the correction size and learned-parameter count.'),
      'stage:qlora': option('QLoRA', 'QLoRA', 'Les poids fixes des couches adaptées sont stockés sur quatre bits pour prendre moins de place. Ils sont reconvertis pour le calcul ; une économie de mémoire ne garantit pas une exécution plus rapide.', 'Frozen weights in adapted projections are stored in four bits to reduce memory. Computation dequantizes them; this saving does not guarantee faster execution.'),
    },
    observations: {
      data: conversationData,
      mechanism: guide(
        ['Les compteurs distinguent paramètres appris, stockage des poids et état de la base aux poids fixes.', 'Counters distinguish learned parameters, weight storage and frozen-base state.'],
        ['Seuls les adaptateurs doivent apprendre ; « base aux poids fixes inchangée » vérifie que les poids conservés n’ont pas été modifiés.', 'Only adapters should learn; “frozen base unchanged” verifies that retained weights were not modified.'],
        ['Une base déjà porteuse d’adaptateurs exige un traitement explicite ; comparer aussi les réponses, car moins de mémoire ne mesure pas leur qualité.', 'A base already carrying adapters requires explicit handling; also compare answers, because less memory does not measure their quality.'],
      ),
      generation: guide(
        ['Les réponses avant et après adaptation utilisent la même base et son tokenizer.', 'Before-and-after answers use the same base and its tokenizer.'],
        ['Tester des questions de validation montre si la petite correction suffit au comportement recherché.', 'Testing validation questions shows whether the small correction is sufficient for the desired behavior.'],
        ['Des réponses inchangées invitent à vérifier projections cochées, rang et données avant d’augmenter le budget.', 'Unchanged answers call for checking selected projections, rank and data before increasing the budget.'],
      ),
    },
  },
  '40': {
    concept: {
      title: text('DPO : apprendre à préférer une réponse', 'DPO: learn to prefer one answer'),
      body: text('Deux réponses à une même question peuvent être classées sans fournir une réponse unique à recopier. DPO utilise ce classement pour améliorer la préférence relative du modèle.', 'Two answers to the same question can be ranked without supplying one answer to copy. DPO uses that ranking to improve the model’s relative preference.'),
    },
    technique: text('Le modèle et une copie aux poids fixes notent les deux réponses. Le score d’une réponse additionne les log-probabilités, c’est-à-dire les logarithmes des probabilités de ses tokens. La perte améliore l’écart choisi–rejeté par rapport à la copie de référence. Le coefficient β règle l’échelle de cet objectif.', 'The model and a fixed-weight copy score both answers. An answer’s score sums log probabilities, meaning the logarithms of its tokens’ probabilities. The loss improves the chosen–rejected gap relative to the reference copy. Coefficient β sets the objective’s scale.'),
    options: {
      dpo_beta: option('Coefficient β', 'Coefficient β', 'β règle la sensibilité de la perte à la marge relative. À zéro, cet objectif ne fournit aucun gradient de préférence ; comparer des valeurs positives avec les mêmes paires et le même budget.', 'β sets loss sensitivity to the relative margin. At zero, this objective supplies no preference gradient; compare positive values using matching pairs and budgets.'),
    },
    observations: {
      data: guide(
        ['Chaque paire associe une question, une réponse préférée et une réponse rejetée.', 'Each pair contains one question, a preferred answer and a rejected answer.'],
        ['La préférence doit décrire un critère cohérent sur des questions comparables.', 'Preference should describe one consistent criterion across comparable questions.'],
        ['Des paires contradictoires ou deux réponses identiques ne donnent pas une direction d’apprentissage exploitable.', 'Contradictory pairs or identical answers do not provide a usable learning direction.'],
      ),
      mechanism: guide(
        ['La marge compare l’écart choisi–rejeté du modèle à celui de la référence aux poids fixes.', 'The margin compares the model’s chosen–rejected gap with the frozen reference’s gap.'],
        ['Une marge positive signifie que la préférence relative s’est améliorée par rapport à cette référence.', 'A positive margin means relative preference improved against that reference.'],
        ['Suivre aussi les paires réservées : une marge accrue sur les paires apprises ne démontre pas un meilleur comportement sur de nouvelles questions.', 'Also follow held-out pairs: a larger margin on learned pairs does not establish better behavior on new questions.'],
      ),
      generation: guide(
        ['La génération montre une réponse complète après l’apprentissage des préférences.', 'Generation shows a full answer after learning preferences.'],
        ['Comparer avant/après sur des questions fixes permet d’observer si le critère choisi apparaît dans les réponses.', 'Comparing before and after on fixed questions reveals whether the chosen criterion appears in answers.'],
        ['Une meilleure marge DPO peut laisser certaines générations inchangées ; relever les réponses obtenues avec les mêmes options.', 'An improved DPO margin can leave some generations unchanged; record answers obtained with matching options.'],
      ),
    },
  },
  '41': {
    concept: {
      title: text('GRPO : apprendre avec une récompense vérifiable', 'GRPO: learn from a verifiable reward'),
      body: text('Une réponse peut être jugée par son résultat, ici un calcul numérique. GRPO génère plusieurs réponses et renforce celles qui réussissent mieux que les autres réponses du groupe.', 'An answer can be judged by its result, here a numerical calculation. GRPO generates several answers and reinforces those that perform better than the others in the group.'),
    },
    technique: text('Le vérificateur donne une récompense à chaque réponse. Chaque récompense est comparée à la moyenne du groupe et ramenée à une échelle commune : ce score relatif est l’avantage. Une pénalité KL mesure et limite l’écart aux probabilités de la référence. Le modèle apprend à partir de ses propres réponses tirées au hasard.', 'The verifier rewards each answer. Each reward is compared with the group average and put on a shared scale: this relative score is its advantage. A KL penalty measures and limits the difference from the reference’s probabilities. The model learns from its own randomly sampled answers.'),
    options: {
      grpo_group_size: option('Réponses par groupe', 'Responses per group', 'Davantage de réponses donnent plus de chances d’obtenir des récompenses différentes pour une question, avec davantage de calcul. Des récompenses toutes égales produisent des avantages nuls.', 'More answers offer more chances to obtain different rewards for one question, at greater compute cost. Equal rewards produce zero advantages.'),
      grpo_temperature: option('Température des réponses', 'Answer temperature', 'Une température plus élevée varie davantage les réponses tirées au hasard, ce qui peut faire apparaître des réussites et erreurs à comparer. Une diversité accrue peut aussi produire davantage de réponses inutiles.', 'Higher temperature produces a wider variety of randomly drawn answers, potentially revealing successes and errors to compare. Greater diversity can also produce more unusable answers.'),
      grpo_kl_beta: option('Pénalité de divergence', 'Divergence penalty', 'Ce coefficient règle l’importance de l’écart avec la référence aux poids fixes. Il freine les changements dans les réponses proposées ; un coefficient élevé peut aussi limiter les progrès sur la récompense.', 'This coefficient sets the importance of the difference from the fixed-weight reference. It restrains changes in proposed answers; a high coefficient can also limit progress on the reward.'),
    },
    observations: {
      data: guide(
        ['Chaque calcul possède une réponse attendue utilisée par le vérificateur numérique.', 'Each calculation has an expected answer used by the numerical verifier.'],
        ['Des questions de validation mesurent la réussite au-delà des calculs utilisés pour apprendre.', 'Held-out questions measure success beyond calculations used for learning.'],
        ['Une réponse attendue incorrecte récompense le mauvais résultat ; vérifier les calculs et leurs groupes.', 'An incorrect expected answer rewards the wrong result; check calculations and their data groups.'],
      ),
      mechanism: guide(
        ['La récompense vérifie le résultat ; l’avantage compare chaque réponse à son groupe.', 'Reward verifies the result; advantage compares each answer with its group.'],
        ['Une hausse de récompense sur les questions de validation indique un progrès ; la perte d’évaluation décrit surtout la pénalité KL.', 'Higher reward on validation questions indicates progress; evaluation loss mainly describes the KL penalty.'],
        ['Si toutes les récompenses du groupe sont égales, les avantages sont nuls : examiner la diversité des réponses et les réglages de leur tirage au hasard.', 'If all group rewards are equal, advantages are zero: inspect answer variety and the random sampling settings.'],
      ),
      generation: guide(
        ['Les réponses générées sont confrontées au résultat numérique attendu.', 'Generated answers are checked against the expected numerical result.'],
        ['Comparer plusieurs questions de validation avant/après aide à mesurer les réussites plutôt que la seule vraisemblance du texte.', 'Comparing several validation questions before and after helps measure successes rather than text likelihood alone.'],
        ['Un texte plus assuré peut rester faux ; conserver la vérification du résultat et des exemples d’échec.', 'More confident text can remain wrong; retain result verification and failure examples.'],
      ),
    },
  },
  '42': {
    concept: {
      title: text('Distillation : apprendre d’un professeur', 'Distillation: learn from a teacher'),
      body: text('Une réponse correcte ne décrit pas toutes les alternatives envisagées par un modèle. La distillation apprend à un modèle étudiant à reproduire les probabilités d’un modèle professeur dont les poids restent fixes.', 'A correct answer does not describe every alternative considered by a model. Distillation teaches a student model to reproduce the probabilities of a teacher model whose weights stay fixed.'),
    },
    technique: text('L’étudiant reçoit les mêmes contextes et identifiants de tokens que le professeur. Sa perte mélange l’erreur sur les réponses attendues, mesurée par l’entropie croisée, et l’écart aux probabilités du professeur, mesuré par la divergence KL à la température choisie.', 'The student receives the same contexts and token IDs as the teacher. Its loss combines expected-answer error, measured by cross-entropy, with the difference from the teacher’s probabilities, measured by KL divergence at the chosen temperature.'),
    options: {
      distillation_temperature: option('Température de distillation', 'Distillation temperature', 'Une température plus élevée adoucit les distributions et rend les alternatives moins probables plus visibles. Le même réglage s’applique au professeur et à l’étudiant pendant cette comparaison.', 'Higher temperature softens distributions and exposes less likely alternatives. The same setting applies to teacher and student during this comparison.'),
      distillation_alpha: option('Part de distillation', 'Distillation share', 'α pondère la distribution du professeur : 0 utilise seulement les réponses attendues, 1 seulement la divergence au professeur. Entre les deux, l’étudiant reçoit ces deux signaux.', 'α weights the teacher distribution: 0 uses only expected answers, 1 only teacher divergence. Between them, the student receives both signals.'),
    },
    observations: {
      data: conversationData,
      mechanism: guide(
        ['L’entropie croisée mesure l’erreur sur les réponses ; la KL mesure l’écart au professeur à la température fixée.', 'Cross-entropy measures answer error; KL measures divergence from the teacher at the fixed temperature.'],
        ['Une KL qui baisse indique un rapprochement des distributions sur ces exemples ; la validation suit aussi les réponses attendues.', 'Lower KL indicates closer distributions on those examples; validation also tracks expected answers.'],
        ['Des tokenizers ou contextes incompatibles rendent la comparaison impossible. Un professeur qui se trompe peut transmettre ses erreurs.', 'Incompatible tokenizers or contexts prevent comparison. A teacher that makes mistakes can transfer those mistakes.'],
      ),
      generation: guide(
        ['L’étudiant génère avec les poids appris pendant la distillation.', 'The student generates using weights learned during distillation.'],
        ['Des questions de validation vérifient si le rapprochement des distributions améliore les réponses utiles.', 'Held-out questions check whether closer distributions improve useful answers.'],
        ['Une baisse de KL peut coexister avec des réponses encore erronées : examiner les résultats et le budget de l’étudiant.', 'Lower KL can coexist with still-incorrect answers: inspect outcomes and the student’s budget.'],
      ),
    },
  },
  '43': {
    concept: {
      title: text('Livrer le calcul complet du modèle', 'Deliver the model’s complete computation'),
      body: text('Des poids seuls ne suffisent pas à reproduire une réponse : il faut aussi la construction, le tokenizer et les options qui déterminent les entrées et la génération.', 'Weights alone do not reproduce an answer: construction, tokenizer and options determining inputs and generation are also required.'),
    },
    technique: text('L’archive regroupe le modèle sauvegardé et le script qui permet de générer du texte. Une réponse de référence et ses options sont conservées avant l’export ; après rechargement, les identifiants générés sont comparés avec les mêmes conditions.', 'The archive includes the saved model and the script used to generate text. A reference answer and its options are retained before export; after reloading, generated IDs are compared under matching conditions.'),
    observations: {
      generation: guide(
        ['Cette réponse sert de référence au modèle rechargé.', 'This answer is the reference for the reloaded model.'],
        ['Le texte, le format, la graine, le budget et les options doivent rester identiques.', 'Text, format, seed, budget and options must stay identical.'],
        ['Changer une option entre les deux exécutions empêche d’attribuer un écart au seul rechargement.', 'Changing an option between runs prevents attributing a difference solely to reloading.'],
      ),
      delivery: guide(
        ['La vérification compare les identifiants de tokens générés au résultat de référence.', 'Verification compares generated token IDs with the reference result.'],
        ['Des identifiants identiques reproduisent cet exemple et ce protocole après rechargement.', 'Matching IDs reproduce this example and protocol after reloading.'],
        ['En cas d’écart, vérifier le modèle sauvegardé, le découpage du texte, les options, la précision des nombres et le matériel ; ce contrôle porte sur l’exemple choisi.', 'If results differ, check the saved model, text tokenization, options, number precision and device; this check covers the chosen example.'],
      ),
    },
  },
  '44': {
    concept: {
      title: text('Relier un modèle à un usage vérifiable', 'Connect a model to a verifiable use'),
      body: text('Une application de démonstration utilise le modèle pour accomplir une tâche précise. Son intérêt se juge sur des entrées représentatives, des réponses attendues et les erreurs rencontrées.', 'A demonstration application uses the model for a specific task. Its usefulness is judged using representative inputs, expected answers and observed errors.'),
    },
    technique: text('Le projet réutilise un modèle sauvegardé et son générateur. L’objectif et les exemples d’évaluation sont conservés dans le navigateur ; les outils et projets LLM prolongent cette expérimentation vers un usage plus complet.', 'The project reuses a saved model and generator. The objective and evaluation examples are retained in the browser; LLM tools and projects extend this experiment toward a more complete use.'),
    observations: {
      generation: guide(
        ['Chaque réponse est un résultat du démonstrateur sur une entrée choisie.', 'Each answer is a demonstrator result on a selected input.'],
        ['Comparer les réponses au besoin défini et aux résultats attendus rend les réussites observables.', 'Comparing answers with the defined need and expected outcomes makes successes observable.'],
        ['Inclure des formulations nouvelles et des cas difficiles pour repérer les limites de l’usage proposé.', 'Include new wording and difficult cases to identify limits of the proposed use.'],
      ),
      project: guide(
        ['Les notes rapprochent entrée, résultat attendu et réponse observée.', 'Notes bring input, expected outcome and observed answer together.'],
        ['Des cas réservés et des conditions constantes permettent de comparer deux versions du projet.', 'Held-out cases and constant conditions allow comparison of two project versions.'],
        ['Quelques démonstrations réussies peuvent masquer des échecs récurrents ; relever les deux avec leur contexte.', 'A few successful demonstrations can hide recurring failures; record both with their context.'],
      ),
    },
  },
}
