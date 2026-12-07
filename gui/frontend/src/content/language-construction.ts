import type { Locale, Localized } from './curriculum'

type Pair = [fr: string, en: string]
const lines = (...pairs: Pair[]): Localized<string[]> => ({
  fr: pairs.map(([fr]) => fr),
  en: pairs.map(([, en]) => en),
})

/** Construction guidance for the model used by each lesson; it never edits the graph. */
const construction: Record<number, Localized<string[]>> = {
  5: lines(
    ['Choisir les textes à l’étape 1 et attendre la préparation des exemples. Les dimensions à saisir seront indiquées ici à partir du vocabulaire obtenu.', 'Choose the texts in step 1 and wait for examples to be prepared. The dimensions to enter will appear here using the resulting vocabulary.'],
  ),
  6: lines(
    ['Dans le réseau du chapitre 05, remplacer One-hot par Embedding (vocabulaire V, dimension 16), en gardant Tokens 8 et Aplatir.', 'In the chapter 05 network, replace One-hot with Embedding (vocabulary V, width 16), retaining Tokens 8 and Flatten.'],
    ['Régler la première couche linéaire sur 128 → 64, puis garder ReLU → Linéaire 64 → V, avec le V du corpus préparé.', 'Set the first linear layer to 128 → 64, then retain ReLU → Linear 64 → V, using V from the prepared corpus.'],
  ),
  7: lines(
    ['Découper le même texte avec les tokenizers caractères, octets et BPE ; pour BPE, essayer une taille cible de 300 et une fréquence minimale de 2.', 'Split the same text using character, byte and BPE tokenizers; for BPE, try target size 300 and minimum frequency 2.'],
    ['Comparer les morceaux obtenus et leur nombre, puis vérifier le texte reconstruit à partir de leurs identifiants.', 'Compare the resulting pieces and their count, then check the text reconstructed from their IDs.'],
  ),
  8: lines(
    ['Dans le réseau 06, retirer Aplatir et le MLP, garder Tokens → Embedding (V, 16) et régler le contexte sur 16 dans les données et dans Tokens.', 'In network 06, remove Flatten and the MLP, retain Tokens → Embedding (V, 16), and set context length to 16 in both data and Tokens.'],
    ['Depuis Embedding, créer trois Linéaires 16 → 16 pour Q, K et V ; relier Q/K aux ports q/k de Scores QK → Masque causal → Softmax.', 'From Embedding, create three Linear 16 → 16 layers for Q, K and V; connect Q/K to the q/k ports of QK scores → Causal mask → Softmax.'],
    ['Relier Softmax et V aux ports weights/v de Mélanger les valeurs, puis terminer par Linéaire 16 → V.', 'Connect Softmax and V to the weights/v ports of Mix values, then finish with Linear 16 → V.'],
  ),
  9: lines(
    ['Depuis Tokens 16, ajouter Positions → Embedding (16, 16), puis additionner cette sortie à l’embedding de tokens : cette somme remplace l’entrée commune de Q, K et V.', 'From Tokens 16, add Positions → Embedding (16, 16), then add its output to the token embedding: this sum replaces the shared Q, K and V input.'],
    ['Après chacune des projections Q/K/V 16 → 16, insérer Séparer les têtes (4), en conservant les liaisons vers les scores et le mélange.', 'After each Q/K/V 16 → 16 projection, insert Split heads (4), retaining the connections to scoring and mixing.'],
    ['Après le mélange, ajouter Réunir les têtes → Linéaire 16 → 16, avant l’unique tête Linéaire 16 → V.', 'After mixing, add Merge heads → Linear 16 → 16, before the single Linear 16 → V output head.'],
  ),
  10: lines(
    ['Appeler x la somme des embeddings du chapitre 09 et insérer LayerNorm (largeur 16, epsilon 0,00001) entre x et les trois projections Q/K/V.', 'Call the chapter 09 embedding sum x and insert LayerNorm (width 16, epsilon 0.00001) between x and the three Q/K/V projections.'],
    ['Additionner la projection finale de l’attention à x pour obtenir y, puis construire depuis y : LayerNorm (16) → Linéaire 16 → 64 → GELU → Linéaire 64 → 16.', 'Add the attention output projection to x to obtain y, then build from y: LayerNorm (16) → Linear 16 → 64 → GELU → Linear 64 → 16.'],
    ['Additionner la sortie de ce FFN à y, puis terminer par LayerNorm (16) → Linéaire 16 → V.', 'Add this FFN output to y, then finish with LayerNorm (16) → Linear 16 → V.'],
  ),
  11: lines(
    ['Cliquer sur « Ajouter un étage identique » pour ajouter un second bloc attention + FFN aux mêmes dimensions, avec ses propres paramètres.', 'Click “Add an identical stage” to add a second attention + FFN block with the same dimensions and its own parameters.'],
    ['La sortie du premier bloc alimente la normalisation et le chemin résiduel du second ; la tête de sortie reste unique, après le dernier bloc.', 'The first block’s output feeds the second block’s normalization and residual path; the single output head stays after the last block.'],
  ),
  12: lines(
    ['Conserver le transformer du chapitre 10 : ce chapitre fait varier le corpus, pas l’architecture.', 'Retain the chapter 10 transformer: this chapter changes the corpus, rather than the architecture.'],
    ['Après préparation du nouveau corpus, reporter sa taille V dans l’embedding de tokens et dans la sortie Linéaire 16 → V, et garder le même contexte dans les données et Tokens.', 'After preparing the new corpus, enter its size V in the token embedding and the Linear 16 → V output, retaining the same context length in data and Tokens.'],
  ),
  13: lines(
    ['Conserver le réseau et les données du chapitre 12. Fixer un budget total de 20 mises à jour, une accumulation de 1 et un taux constant de 0,003.', 'Retain the chapter 12 network and data. Set a total budget of 20 updates, accumulation 1 and constant learning rate 0.003.'],
    ['Suivre le compteur de mises à jour et les tokens traités. L’accumulation et les programmes de taux sont des explorations facultatives.', 'Follow update counts and processed tokens. Accumulation and learning rate schedules are optional explorations.'],
  ),
  14: lines(
    ['Conserver une référence du chapitre 13, puis changer seulement GELU en ReLU dans le FFN pour une seconde expérience.', 'Retain a chapter 13 baseline, then change only GELU to ReLU in the FFN for a second experiment.'],
    ['Garder les mêmes documents, tokenizer, contexte, graine et budget pour comparer les pertes sur les mêmes cibles.', 'Retain the same documents, tokenizer, context, seed and budget to compare losses on the same targets.'],
  ),
  15: lines(
    ['Dans le transformer 10, conserver les positions apprises, toutes les LayerNorm, l’attention et les résidus. Seule la transformation interne du FFN change.', 'In transformer 10, retain learned positions, every LayerNorm, attention and residual paths. Only the internal FFN transformation changes.'],
    ['Après la normalisation du FFN, créer deux Linéaires 16 → 32, appliquer SiLU à l’une et relier les deux branches aux ports a/b de Produit de porte.', 'After the FFN normalization, create two Linear 16 → 32 layers, apply SiLU to one, and connect both branches to Gated product ports a/b.'],
    ['Projeter le produit par Linéaire 32 → 16 et le relier à l’addition résiduelle du FFN, en gardant la normalisation finale et la tête Linéaire 16 → V.', 'Project the product with Linear 32 → 16 and connect it to the FFN residual addition, retaining the final normalization and Linear 16 → V head.'],
  ),
  16: lines(
    ['Dans le modèle 15, retirer la branche Positions et son addition ; l’embedding de tokens alimente maintenant directement le premier bloc. Insérer RoPE sur Q et K après Séparer les têtes, avant les scores.', 'In model 15, remove the Positions branch and its addition; token embeddings now feed the first block directly. Insert RoPE on Q and K after Split heads, before scoring.'],
    ['Régler chaque RoPE sur une dimension rotative de 4 et une base de 10 000, en gardant les 4 têtes et V sans rotation.', 'Set each RoPE to rotary width 4 and base 10,000, retaining 4 heads and leaving V unrotated.'],
  ),
  17: lines(
    ['Garder Q 16 → 16 et ses 4 têtes ; modifier les projections K/V en 16 → 8 et leur séparation en 2 têtes.', 'Retain Q 16 → 16 and its 4 heads; change K/V projections to 16 → 8 and their splitting to 2 heads.'],
    ['Insérer Répéter K/V (2 répétitions) après RoPE sur K et après Séparer les têtes sur V, puis reconnecter les scores et le mélange.', 'Insert Repeat K/V (2 repetitions) after RoPE on K and after Split heads on V, then reconnect scoring and mixing.'],
  ),
  18: lines(
    ['Régler la fenêtre locale du masque du modèle 17 sur 4 : chaque requête peut lire sa position et les trois précédentes.', 'Set model 17’s mask local window to 4: each query can read its position and the preceding three.'],
    ['Conserver la profondeur, les données et tous les autres réglages pour comparer cette fenêtre à la référence globale. L’alternance de blocs locaux et globaux est une exploration facultative.', 'Retain depth, data and every other setting to compare this window with the global baseline. Alternating local and global blocks is an optional exploration.'],
  ),
  19: lines(
    ['Utiliser un modèle causal déjà entraîné du chapitre 18 et générer un même début de texte sans remplissage du contexte, d’abord sans cache puis avec cache K/V.', 'Use an already trained causal model from chapter 18 and generate from the same prefix with compact positioning, first without and then with a K/V cache.'],
    ['Garder température 0, graine et budget identiques pour comparer les calculs réutilisés sur la même génération.', 'Retain temperature 0, seed and budget to compare reused computation on the same generation.'],
  ),
  20: lines(
    ['Conserver le modèle entraîné du chapitre 19 et mesurer une référence float32 sur le même périphérique et le même début de texte.', 'Retain the trained model from chapter 19 and measure a float32 baseline on the same device and starting text.'],
    ['Comparer ensuite une condition d’exécution à la fois, par exemple int8 dynamique sur CPU, en gardant le budget et le nombre de répétitions.', 'Then compare one execution condition at a time, such as dynamic int8 on CPU, retaining the budget and repetition count.'],
  ),
  21: lines(
    ['Dans le modèle 18, conserver l’attention, la normalisation d’entrée et le résidu du FFN ; remplacer ses branches internes par Routeur (largeur 16, 4 experts) → Top-k (2).', 'In model 18, retain attention and the FFN input normalization and residual; replace its internal branches with Router (width 16, 4 experts) → Top-k (2).'],
    ['Relier la normalisation et Top-k aux ports input/routing d’une Banque d’experts (4 experts, 16 → 32 → 16, SiLU).', 'Connect the normalization and Top-k to the input/routing ports of an Expert bank (4 experts, 16 → 32 → 16, SiLU).'],
    ['Relier la banque et Top-k aux ports experts/weights de Mélange d’experts, puis sa sortie à l’addition résiduelle conservée.', 'Connect the bank and Top-k to the experts/weights ports of Expert mixture, then its output to the retained residual addition.'],
  ),
  22: lines(
    ['Conserver les quatre experts et le Top-k 2 du chapitre 21, puis comparer le coefficient d’équilibrage 0 à 0,01 en gardant le coefficient de perte z à 0.', 'Retain chapter 21’s four experts and Top-k 2, then compare balance coefficient 0 with 0.01 while retaining z-loss coefficient 0.'],
  ),
  23: lines(
    ['Dans le modèle 16, remplacer le chemin d’attention par Convolution causale (largeur 16, noyau 3, groupes 16), depuis la même normalisation, en gardant les résidus et le FFN.', 'In model 16, replace the attention path with Causal convolution (width 16, kernel 3, groups 16), from the same normalization, retaining the residual paths and FFN.'],
    ['Depuis la convolution, créer Q/K/V par Linéaire 16 → 8 → Séparer les têtes (2), et beta/decay par Linéaire 16 → 2 → Séparer les têtes (2), puis relier les cinq ports correspondants de Mémoire delta.', 'From the convolution, create Q/K/V through Linear 16 → 8 → Split heads (2), and beta/decay through Linear 16 → 2 → Split heads (2), then connect Delta memory’s five corresponding ports.'],
    ['Relier Mémoire delta → Réunir les têtes → Linéaire 8 → 16 à l’addition résiduelle qui recevait l’ancienne attention.', 'Connect Delta memory → Merge heads → Linear 8 → 16 to the residual addition that previously received attention.'],
  ),
  24: lines(
    ['Depuis le résidu qui suit la mémoire 23, ajouter LayerNorm (16), puis Q 16 → 16 à 4 têtes et K/V 16 → 8 à 2 têtes.', 'From the residual following chapter 23’s memory, add LayerNorm (16), then Q 16 → 16 with 4 heads and K/V 16 → 8 with 2 heads.'],
    ['Appliquer RoPE (dimension 4, base 10 000) sur Q/K, répéter K/V deux fois, puis relier scores → masque causal → Softmax et mélange comme au chapitre 17.', 'Apply RoPE (width 4, base 10,000) on Q/K, repeat K/V twice, then connect scoring → causal mask → Softmax and mixing as in chapter 17.'],
    ['Réunir les têtes, projeter 16 → 16 et additionner à l’entrée de cette attention, puis relier cette somme au FFN conservé.', 'Merge heads, project 16 → 16 and add to this attention stage’s input, then connect the sum to the retained FFN.'],
  ),
  25: lines(
    ['Depuis l’entrée commune des projections Q/K/V du modèle 17, créer Linéaire 16 → 8 : cette sortie est le latent partagé.', 'From the shared input of model 17’s Q/K/V projections, create Linear 16 → 8: this output is the shared latent.'],
    ['Remplacer les branches K/V, y compris leurs séparations, RoPE et répétitions, par deux Expansions latentes (entrée 8, sortie 16, 4 têtes) recevant ce même latent.', 'Replace the K/V branches, including their splitting, RoPE and repetitions, with two Latent expansions (input 8, output 16, 4 heads) receiving that same latent.'],
    ['Relier ces sorties aux ports k des scores et v du mélange, en gardant Q, la réunion des têtes et la suite du bloc.', 'Connect these outputs to scoring port k and mixing port v, retaining Q, head merging and the rest of the block.'],
  ),
  26: lines(
    ['Depuis le modèle 25, cliquer sur « Ajouter un étage identique » : dans ce chapitre, le second étage partage les briques qui calculent le latent, K et V avec le premier.', 'From model 25, click “Add an identical stage”: in this chapter, the second stage shares the latent, K and V producers with the first.'],
    ['Suivre les liaisons : le second bloc possède ses propres Q et FFN, mais ses scores et son mélange lisent les mêmes sorties K/V que le premier bloc.', 'Follow the connections: the second block has its own Q and FFN, but its scoring and mixing read the same K/V outputs as the first block.'],
    ['Le dernier résidu du premier bloc alimente le second, et l’unique tête de sortie reste après le dernier bloc.', 'The first block’s final residual feeds the second, and the single output head stays after the last block.'],
  ),
  27: lines(
    ['Depuis Tokens du modèle 16, créer une nouvelle table Embedding (V, 4), puis Linéaire 4 → 16 : cette branche porte l’identité du token.', 'From model 16’s Tokens, create a new Embedding (V, 4) table, then Linear 4 → 16: this branch carries token identity.'],
    ['Depuis le dernier résidu de largeur 16, créer Linéaire 16 → 16 → Sigmoid et multiplier cette porte par la nouvelle branche avec Produit de porte.', 'From the final width 16 residual, create Linear 16 → 16 → Sigmoid and multiply this gate by the new branch using Gated product.'],
    ['Additionner le produit à ce résidu avant la tête LayerNorm (16) → Linéaire 16 → V.', 'Add the product to that residual before the LayerNorm (16) → Linear 16 → V head.'],
  ),
  28: lines(
    ['Depuis l’embedding du modèle 27, créer deux flux : x1 est cet embedding et x2 est sa projection Linéaire 16 → 16, en retirant l’ancienne injection et le chemin d’attention.', 'From model 27’s embedding, create two streams: x1 is this embedding and x2 is its Linear 16 → 16 projection, removing the previous injection and attention path.'],
    ['Additionner x1 et x2, puis appliquer LayerNorm (16) → Linéaire 16 → 32 → SiLU → Linéaire 32 → 16 pour obtenir une transformation commune u.', 'Add x1 and x2, then apply LayerNorm (16) → Linear 16 → 32 → SiLU → Linear 32 → 16 to obtain a shared transformation u.'],
    ['Depuis chaque flux, créer une porte Linéaire 16 → 16 → Sigmoid, multiplier u par cette porte et ajouter le produit au flux correspondant ; additionner les deux flux mis à jour avant la tête de sortie.', 'From each stream, create a Linear 16 → 16 → Sigmoid gate, multiply u by that gate and add the product to its corresponding stream; add both updated streams before the output head.'],
  ),
  29: lines(
    ['Dans le modèle 27, retirer l’injection après le FFN et créer depuis Tokens une Mémoire n-grammes (vocabulaire V, dimension 16, ordre 3, 64 cases).', 'In model 27, remove the post-FFN injection and create N-gram memory (vocabulary V, width 16, order 3, 64 buckets) from Tokens.'],
    ['Additionner cette sortie à l’embedding principal et utiliser cette somme comme entrée du bloc attention + FFN, en conservant ses chemins résiduels.', 'Add its output to the main embedding and use that sum as the attention + FFN block’s input, retaining its residual paths.'],
  ),
  30: lines(
    ['Dans un bloc du modèle 18, conserver les projections Q/K/V et remplacer scores, masque, Softmax et mélange par Attention sélectionnée.', 'In one block of model 18, retain the Q/K/V projections and replace scoring, masking, Softmax and mixing with Selected attention.'],
    ['Depuis la même entrée de largeur 16, ajouter Indexeur de blocs (dimension d’index 8, taille de bloc 4), puis relier Q/K/V et l’indexeur aux ports q/k/v/index.', 'From the same width 16 input, add Block indexer (index width 8, block size 4), then connect Q/K/V and the indexer to ports q/k/v/index.'],
    ['Régler Attention sélectionnée sur des blocs de 4, un Top-k de 2 et un coefficient de perte d’index de 0,1, puis reconnecter sa sortie à Réunir les têtes.', 'Set Selected attention to block size 4, Top-k 2 and index-loss coefficient 0.1, then reconnect its output to Merge heads.'],
  ),
  31: lines(
    ['Conserver le modèle 15 et les mêmes données pour comparer AdamW et Muon sur les mêmes matrices.', 'Retain model 15 and the same data to compare AdamW and Muon on the same matrices.'],
    ['Pour Muon, essayer un momentum de 0,95, Nesterov activé et 5 itérations Newton–Schulz, en gardant la graine et le budget de la référence.', 'For Muon, try momentum 0.95, Nesterov enabled and 5 Newton–Schulz iterations, retaining the baseline seed and budget.'],
  ),
  32: lines(
    ['Dans le modèle 16, conserver la normalisation finale et insérer juste après Prédiction multi-token (largeur 16, vocabulaire V, horizon maximal 3). Saisir d’abord un coefficient auxiliaire de 0 pour la référence.', 'In model 16, retain the final normalization and insert Multi-token prediction directly after it (width 16, vocabulary V, maximum horizon 3). Start with auxiliary coefficient 0 for the baseline.'],
    ['Relier la normalisation finale à cette brique, puis à l’unique Linéaire 16 → V : la sortie principale prédit t+1 et les têtes auxiliaires t+2 et t+3. Comparer ensuite au coefficient 0,2, avec le même graphe et le même budget.', 'Connect the final normalization to this brick, then to the single Linear 16 → V: the main output predicts t+1 and auxiliary heads predict t+2 and t+3. Then compare with coefficient 0.2 using the same graph and budget.'],
  ),
  33: lines(
    ['Choisir deux modèles déjà entraînés avec le même tokenizer et le même contexte : une cible et un brouillon plus petit.', 'Choose two already trained models with the same tokenizer and context: a target and a smaller draft.'],
    ['Avec un même début de texte, essayer 3 propositions par tour et un budget de 8 nouveaux tokens, puis suivre les acceptations et rejets par la cible.', 'With the same prefix, try 3 proposals per round and a budget of 8 new tokens, then follow target acceptances and rejections.'],
  ),
  34: lines(
    ['Pour ce GPT-2 réduit, reprendre le modèle 10 avec un contexte de 32, Tokens 32 et une table de positions Embedding (32, 16), en conservant l’embedding de tokens (V, 16).', 'For this reduced GPT-2, reuse model 10 with context length 32, Tokens 32 and an Embedding (32, 16) position table, retaining the token embedding (V, 16).'],
    ['Garder LayerNorm, l’attention causale à 4 têtes de largeur 4 et le FFN GELU 16 → 64 → 16.', 'Retain LayerNorm, causal attention with 4 heads of width 4, and the GELU 16 → 64 → 16 FFN.'],
    ['Cliquer sur « Ajouter un étage identique » pour ajouter le second bloc aux mêmes dimensions, avec ses propres paramètres et l’unique tête LayerNorm (16) → Linéaire 16 → V après les deux blocs.', 'Click “Add an identical stage” to add the second block with the same dimensions, its own parameters and the single LayerNorm (16) → Linear 16 → V head after both blocks.'],
  ),
  35: lines(
    ['Dans le petit GPT du chapitre 34, remplacer chaque LayerNorm par RMSNorm (16, epsilon 0,000001), retirer la branche de positions et garder l’embedding de tokens seul.', 'In chapter 34’s small GPT, replace every LayerNorm with RMSNorm (16, epsilon 0.000001), remove the position branch and retain the token embedding alone.'],
    ['Dans chaque bloc, garder Q 16 → 16 à 4 têtes, régler K/V sur 16 → 8 à 2 têtes, puis ajouter RoPE (4, base 10 000) sur Q/K et Répéter K/V (2) comme au chapitre 17.', 'In each block, retain Q 16 → 16 with 4 heads, set K/V to 16 → 8 with 2 heads, then add RoPE (4, base 10,000) on Q/K and Repeat K/V (2) as in chapter 17.'],
    ['Remplacer chaque FFN par SwiGLU (deux branches 16 → 32, SiLU sur l’une, produit puis 32 → 16), conserver les résidus et désactiver les biais des projections linéaires.', 'Replace each FFN with SwiGLU (two 16 → 32 branches, SiLU on one, product then 32 → 16), retain residual paths and disable linear projection biases.'],
  ),
  36: lines(
    ['Reprendre le petit modèle 35 à deux blocs, avec contexte 32, largeur 16, quatre têtes Q et deux têtes K/V.', 'Reuse small model 35 with two blocks, context length 32, width 16, four Q heads and two K/V heads.'],
    ['Régler la fenêtre locale du premier masque sur 4 et laisser celle du second vide, sans taille de bloc, pour alterner attention locale et globale.', 'Set the first mask’s local window to 4 and leave the second empty, without a block size, to alternate local and global attention.'],
    ['Garder une seule tête RMSNorm (16) → Linéaire 16 → V après le second bloc.', 'Retain one RMSNorm (16) → Linear 16 → V head after the second block.'],
  ),
  37: lines(
    ['Reprendre la référence à attention du chapitre 35 avec un tokenizer octets et un contexte de 32 dans les données et Tokens, puis reporter le V obtenu dans Embedding (V, 16) et la sortie Linéaire 16 → V.', 'Reuse chapter 35’s attention baseline with a byte tokenizer and context length 32 in both data and Tokens, then enter the resulting V in Embedding (V, 16) and the Linear 16 → V output.'],
    ['Pour la variante hybride réduite, remplacer le premier bloc par trois étages de mémoire du chapitre 23 en série : chaque sortie projetée 8 → 16 alimente l’étage suivant, puis le bloc attention + FFN conservé.', 'For the reduced hybrid variant, replace the first block with three chapter 23 memory stages in sequence: each projected 8 → 16 output feeds the next stage, then the retained attention + FFN block.'],
    ['Garder une seule tête RMSNorm (16) → Linéaire 16 → V après ce dernier bloc.', 'Retain a single RMSNorm (16) → Linear 16 → V head after that final block.'],
  ),
}

export function languageConstruction(chapterId: string, locale: Locale, prepared?: { vocabSize?: number; contextLength?: number }): string[] {
  if (Number(chapterId) === 5 && prepared && [prepared.vocabSize, prepared.contextLength].every(value => typeof value === 'number' && Number.isSafeInteger(value) && value > 0)) {
    const vocabulary = prepared.vocabSize!, context = prepared.contextLength!, width = context * vocabulary
    return lines(
      [`Ajouter Tokens et saisir ${context} dans « Longueur du contexte ». Ajouter One-hot et saisir ${vocabulary} dans « Taille du vocabulaire » : les textes préparés utilisent ${vocabulary} tokens différents. Relier Tokens → One-hot → Aplatir.`, `Add Tokens and enter ${context} in “Context length”. Add One-hot and enter ${vocabulary} in “Vocabulary size”: the prepared texts use ${vocabulary} distinct tokens. Connect Tokens → One-hot → Flatten.`],
      [`One-hot produit ${vocabulary} valeurs pour chacune des ${context} positions. Aplatir les met bout à bout, dans leur ordre : ${context} × ${vocabulary} = ${width} valeurs pour le MLP.`, `One-hot produces ${vocabulary} values for each of the ${context} positions. Flatten places them end to end, in order: ${context} × ${vocabulary} = ${width} values for the MLP.`],
      [`Ajouter Linéaire (entrée ${width}, sortie 64) → ReLU → Linéaire (entrée 64, sortie ${vocabulary}). Relier Aplatir à cette chaîne. La sortie donne un score pour chacun des ${vocabulary} tokens possibles, sans softmax final.`, `Add Linear (input ${width}, output 64) → ReLU → Linear (input 64, output ${vocabulary}). Connect Flatten to this chain. The output gives one score for each of the ${vocabulary} possible tokens, without a final softmax.`],
    )[locale]
  }
  if (Number(chapterId) === 6 && prepared?.vocabSize && prepared?.contextLength) {
    const size = prepared.vocabSize, context = prepared.contextLength
    return lines(
      [`Reprendre le réseau du chapitre 05. Remplacer One-hot par Embedding : saisir ${size} dans « Taille du vocabulaire » et 16 dans « Dimension des embeddings ». Garder le contexte ${context} dans les données et Tokens.`, `Reuse the chapter 05 network. Replace One-hot with Embedding: enter ${size} in “Vocabulary size” and 16 in “Embedding dimension”. Keep context length ${context} in the data and Tokens.`],
      [`Garder Aplatir : ${context} positions × 16 coordonnées donnent ${context * 16} valeurs. Régler la suite sur Linéaire ${context * 16} → 64 → ReLU → Linéaire 64 → ${size}.`, `Keep Flatten: ${context} positions × 16 coordinates give ${context * 16} values. Set the following layers to Linear ${context * 16} → 64 → ReLU → Linear 64 → ${size}.`],
    )[locale]
  }
  const instructions = construction[Number(chapterId)]?.[locale] || []
  if (!prepared?.vocabSize) {
    const needsVocabulary = instructions.some(line => /(?:vocabulaire |vocabulary |Embedding \(|→ )V\b/.test(line))
    return needsVocabulary ? [locale === 'fr'
      ? 'Reprendre la référence et préparer les textes à l’étape 1. Les dimensions exactes de construction apparaîtront ici avec la taille du vocabulaire obtenue.'
      : 'Reuse the baseline and prepare texts in step 1. Exact construction dimensions will appear here with the resulting vocabulary size.'] : instructions
  }
  const size = String(prepared.vocabSize)
  // Vocabulary dimensions only: the V projection in Q/K/V keeps its name.
  return instructions.map(line => line
    .replace(/(vocabulaire |vocabulary |taille |size )V\b/g, `$1${size}`)
    .replace(/(Embedding \()V(?=,)/g, `$1${size}`)
    .replace(/(→ )V\b/g, `$1${size}`)
    .replace(/\ble V obtenu\b/g, `la taille ${size}`)
    .replace(/\bthe resulting V\b/g, size)
    .replace(/\bwith the V from the prepared corpus\b/g, `using vocabulary size ${size}`)
    .replace(/\bavec le V du corpus préparé\b/g, `avec un vocabulaire de ${size} tokens`))
}
