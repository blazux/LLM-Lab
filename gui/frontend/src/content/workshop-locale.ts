import { useCallback } from 'react'
import { useLocale } from '../context/LocaleContext'
import { MECHANISM_FR } from './mechanism-locale'
import type { Locale } from './curriculum'

/** Display translations only. Graph identifiers and parameter values stay unchanged. */
const french: Record<string, string> = {
  ...MECHANISM_FR,
  'Medium': 'Moyen', 'Nano': 'Nano', 'Forward and backward passes succeeded. This does not measure the quality of a trained model.': 'Les calculs avant et arrière ont réussi. Ce test ne mesure pas la qualité du modèle entraîné.', 'Test ran on': 'Test exécuté sur', 'tokens read from tokenizer.': 'tokens lus dans le tokenizer.',
  'Local attention': 'Attention locale', 'Global attention': 'Attention globale', 'Chunked attention': 'Attention par blocs', 'Gated attention': 'Attention à porte', 'NoPE attention': 'Attention NoPE', 'QSA sparse attention': 'Attention parcimonieuse QSA', 'PLE injection': 'Injection PLE', 'N-gram embeddings': 'Embeddings de n-grammes',
  'Input:': 'Entrée :', 'Output:': 'Sortie :', 'brick': 'brique', 'bricks': 'briques', 'stack': 'groupe', 'stacks': 'groupes', 'Inspect layer': 'Examiner la couche',
  'Query heads (n_heads)': 'Têtes de requête (n_heads)', 'Key/value heads (n_kv_heads)': 'Têtes de clés/valeurs (n_kv_heads)', 'Latent KV dimension': 'Dimension latente KV',
  'Sliding window (0 = full causal; includes current token)': 'Fenêtre glissante (0 = causal complet, token courant inclus)', 'RoPE fraction': 'Fraction RoPE', 'RoPE base (theta)': 'Base RoPE (theta)', 'FFN hidden dimension (d_ff)': 'Largeur cachée du FFN (d_ff)', 'Number of layers (N)': 'Nombre de couches (N)', 'Normalization epsilon': 'Epsilon de normalisation', 'Sinusoidal base': 'Base sinusoïdale',
  'preset': 'modèle', 'path': 'chemin', 'type': 'type', 'encoding': 'encodage', 'norm_type': 'normalisation', 'attn_bias': 'biais Q/K/V', 'output_gate': 'porte de sortie', 'sparse (DSA)': 'parcimonieuse (DSA)', 'top_k tokens': 'tokens top-k', 'router': 'routeur', 'aux-free bias': 'biais d’équilibrage', 'shared expert': 'expert partagé', 'activation': 'activation', 'tie_embed': 'poids partagés', 'dropout': 'dropout', 'hybrid GDN': 'hybride GDN',
  'Tiny': 'Très petit', 'Small': 'Petit', 'Large': 'Grand', 'Custom path…': 'Chemin personnalisé…', 'off': 'désactivé', 'none': 'aucun', 'Sinusoidal': 'Sinusoïdal', 'Softmax (classic)': 'Softmax (classique)', 'Off — all attention': 'Désactivé — attention seule',
  'RoPE — in attention': 'RoPE — dans l’attention', 'Sinusoidal — added to embeddings': 'Sinusoïdal — ajouté aux embeddings', 'ALiBi — attention bias': 'ALiBi — biais d’attention', 'YaRN — extended context': 'YaRN — contexte étendu', 'Final LayerNorm': 'Normalisation finale', 'Transformer Block': 'Bloc transformer',
  'Dense pre-norm decoder · GQA · SwiGLU · untied LM Head · RoPE θ=500k': 'Décodeur dense avec pré-normalisation · GQA · SwiGLU · sortie non partagée · RoPE θ=500k',
  '2B-style decoder · MQA · tanh-GeGLU · unit-offset RMSNorm · scaled embeddings': 'Décodeur de type 2B · MQA · tanh-GeGLU · RMSNorm avec décalage unité · embeddings mis à l’échelle',
  '0.5B-style decoder · GQA · SwiGLU · Q/K/V biases · tied LM Head · RoPE θ=1M': 'Décodeur de type 0,5B · GQA · SwiGLU · biais Q/K/V · sortie partagée · RoPE θ=1M',
  'Dense stable candidate · scaled educational text architecture': 'Architecture textuelle dense réduite',
  'Experimental integration · training and numerical validation pending': 'Intégration expérimentale · entraînement et validation numérique à vérifier',
  'Text backbone with random weights. Lab sizes reduce dimensions, depth and expert counts. No vision/audio encoders or MTP training heads.': 'Réseau textuel à poids aléatoires. Les tailles proposées réduisent les dimensions, la profondeur et le nombre d’experts. Aucun encodeur visuel/audio ni tête d’entraînement MTP.',
  '3 Gated DeltaNet blocks + 1 gated full-attention block · SwiGLU · partial RoPE': '3 blocs DeltaNet + 1 bloc d’attention complète à porte · SwiGLU · RoPE partiel',
  '3:1 DeltaNet / attention · routed + gated shared experts': '3:1 DeltaNet / attention · experts routés et partagés à porte',
  'MoE in every block · RoPE / NoPE · chunked attention · L2 Q/K normalization': 'MoE dans chaque bloc · RoPE / NoPE · attention par blocs · normalisation L2 Q/K',
  'Alternating dense / MoE FFNs · RoPE / NoPE · shared expert · temperature tuning': 'Alternance de FFN denses / MoE · RoPE / NoPE · expert partagé · réglage de température',
  '4 local + 1 global · PLE · shared KV · double-width FFN in shared layers': '4 locales + 1 globale · PLE · KV partagés · FFN de largeur double dans les couches partagées',
  '5 local + 1 global · PLE · shared KV · dual rotary configurations': '5 locales + 1 globale · PLE · KV partagés · deux configurations rotatives',
  '5 local + 1 global · dense FFN · global K=V · pre/post RMSNorm': '5 locales + 1 globale · FFN dense · K=V global · RMSNorm avant/après',
  'Local / global attention · parallel dense + routed FFNs · global K=V': 'Attention locale / globale · FFN denses et routés en parallèle · K=V global',
  '3:1 DeltaNet / QSA · 4 gated residual streams · n-gram embeddings · MoE': '3:1 DeltaNet / QSA · 4 flux résiduels à portes · embeddings de n-grammes · MoE',
  'Model workshop · learn by building': 'Atelier de modèles',
  'Build a model.': 'Construire un modèle',
  'Connect layers, expand blocks and test architectures. The engine executes the assembled graph. Undo a change, make mistakes and try again.': 'Ajouter des couches, les relier et tester le graphe construit. Les blocs se déplient pour examiner et modifier leurs opérations.',
  'Start from a blank canvas ↗': 'Commencer avec un graphe vide ↗',
  'Input IDs at the bottom, LM Head at the top. Add a Token Embedding and connect the layers between them.': 'Les identifiants de tokens sont en bas, la projection de sortie en haut. Ajouter une table d’embeddings, puis relier les couches intermédiaires.',
  'Explore a small Transformer ↗': 'Ouvrir un petit transformer ↗',
  'A pre-norm decoder with d_model = 64 and 2 blocks. Explore the residual paths, remove a layer and observe what changes.': 'Un décodeur avec normalisation avant chaque sous-couche, une largeur de 64 et deux blocs. Examiner les connexions résiduelles et modifier une opération.',
  'Undo · restore the previous model': 'Annuler · restaurer le modèle précédent',
  'Existing model · read-only until replaced': 'Modèle existant · consultation avant remplacement',
  'Model Assembly Workshop': 'Atelier de construction du modèle',
  'Data flows upward. Connections define the model; positions organize the diagram.': 'Le calcul se lit du bas vers le haut. Les connexions définissent le modèle ; la position des briques organise le schéma.',
  'Layers & blocks': 'Couches et blocs', 'Inspector': 'Inspecteur', 'Architecture templates': 'Modèles d’architecture',
  '↑ Arrange layers': '↑ Disposer les couches', '↶ Undo': '↶ Annuler', '↷ Redo': '↷ Rétablir',
  'Running…': 'Calcul en cours…', '▷ Test forward & backward': '▷ Tester le calcul et les gradients',
  'Compact layers': 'Regrouper les couches', 'compact': 'groupes', '· open a layer to edit its operations.': '· ouvrir une couche pour modifier ses opérations.',
  'Show all layers': 'Afficher toutes les couches', 'All layers are shown for direct graph editing.': 'Toutes les couches sont affichées pour modifier leurs connexions.',
  'Collapse all stacks': 'Replier tous les groupes', 'Brick library': 'Bibliothèque de briques', 'Model canvas': 'Graphe du modèle', 'Zoom to brick': 'Centrer sur la brique',
  'Model': 'Modèle', 'Connection legend': 'Légende des connexions', 'Highlight selected connections': 'Mettre en évidence les connexions sélectionnées', 'Model inspector': 'Inspecteur du modèle',
  'Starting point:': 'Architecture de départ :', '· editable': '· modifiable', 'Experimental architecture · reference implementation.': 'Architecture expérimentale · implémentation de référence.',
  'Model dimension (d_model)': 'Largeur du modèle (d_model)', 'Model dimension': 'Largeur du modèle', 'Context length (tokens)': 'Longueur du contexte (tokens)',
  'Tie Token Embedding and LM Head weights': 'Partager les poids de la table d’embeddings et de la projection de sortie',
  'parameters': 'paramètres', 'Graph validated ·': 'Graphe valide ·', 'expanded operations': 'opérations dépliées', 'graph': 'graphe',
  'Current vocab_size:': 'Vocabulaire actuel :', '. Read the tokenizer in Input IDs to update this count.': '. Lire le tokenizer dans la brique d’entrée pour actualiser ce nombre.',
  'Understand & experiment': 'Comprendre et expérimenter', 'Show affected layer': 'Afficher la couche concernée', 'Operation details': 'Détail de l’opération', 'Understand this layer': 'Comprendre cette couche',
  'Local tokenizer or Hugging Face ID': 'Tokenizer local ou identifiant Hugging Face', 'Dimension (empty = d_model)': 'Largeur (vide = d_model)',
  'Gated FFNs have three weight matrices; standard FFNs have two. This changes both computation and parameter count.': 'Un FFN à porte possède trois matrices de poids ; un FFN classique en possède deux. Le calcul et le nombre de paramètres diffèrent.',
  'For an absolute-position baseline, set each attention layer’s positional method to None. Combining position methods is allowed as an explicit experiment.': 'Pour utiliser uniquement des positions absolues, choisir « Aucune » dans la méthode de position de chaque couche d’attention. Plusieurs méthodes peuvent aussi être combinées pour une expérience.',
  'RoPE rotates Q/K inside attention; ALiBi biases scores. Neither adds vectors to Token Embedding. YaRN context extension is not a base-model layer.': 'RoPE fait tourner Q/K dans l’attention ; ALiBi ajoute un biais aux scores. Ces méthodes n’ajoutent pas de vecteurs à la table d’embeddings. YaRN étend le contexte de RoPE.',
  'Boundary dimension': 'Largeur de l’interface', 'Logit softcap (0 = disabled)': 'Softcap des logits (0 = désactivé)', 'Expand & edit block ↗': 'Déplier et modifier le bloc ↗', 'Duplicate': 'Dupliquer', 'Remove': 'Retirer',
  'Select a layer to learn its role and adjust its parameters. B = batch, T = tokens, D = model dimension.': 'Sélectionner une couche pour examiner son rôle et ses paramètres. B désigne le batch, T les tokens et D la largeur du modèle.',
  'Start from a known architecture': 'Partir d’une architecture connue',
  'Build a fresh, scaled architecture with random weights. Keep the tokenizer, then edit any layer. These are versioned starting points, not pretrained checkpoints.': 'Construire une architecture réduite avec des poids aléatoires. Le tokenizer est conservé et chaque couche reste modifiable. Ces modèles d’architecture ne sont pas préentraînés.',
  'Architecture template': 'Architecture de départ', 'Starting size': 'Taille de départ', 'Reference': 'Référence',
  'layers ·': 'couches ·', 'KV heads · FFN': 'têtes KV · FFN', '· context': '· contexte',
  'Applying a template replaces the graph. Undo restores the previous model. Parameter count depends on the tokenizer vocabulary.': 'Appliquer une architecture remplace le graphe. Annuler restaure le modèle précédent. Le nombre de paramètres dépend du vocabulaire du tokenizer.',
  'Building…': 'Construction…', 'Build editable template': 'Construire cette architecture',
  'Layer palette': 'Palette de couches', 'Drag a brick onto the canvas, or select it to add.': 'Glisser une brique sur le graphe, ou cliquer pour l’ajouter.',
  'Search layers and blocks': 'Rechercher des couches et blocs', 'Search bricks…': 'Rechercher des briques…', 'Clear brick search': 'Effacer la recherche de briques', 'matching': 'correspondances',
  'No matching bricks. Try attention, PLE or normalization.': 'Aucune brique correspondante. Essayer attention, PLE ou normalisation.',
  'RoPE and ALiBi act inside attention. Fixed and learned position vectors are added after embedding.': 'RoPE et ALiBi agissent dans l’attention. Les vecteurs de position fixes ou appris sont ajoutés après la table d’embeddings.',
  'Add an interface here, then connect its port on the parent block.': 'Ajouter une interface ici, puis relier son port sur le bloc parent.',
  'The decoder block template is still loading.': 'Le modèle de bloc décodeur est en cours de chargement.',
  'Mechanism illustration': 'Schéma du mécanisme', 'Inside this brick': 'À l’intérieur de cette brique', 'Illustration · no model measurements': 'Schéma explicatif · aucune mesure du modèle',
  'Layer stack': 'Groupe de couches', 'layers': 'couches', 'layer': 'couche', 'decoder': 'décodeur', '· individual settings': '· réglages individuels', 'variants': 'variantes', 'Selected:': 'Sélection :',
  'Select to browse layers': 'Sélectionner pour parcourir les couches', 'Expand stack': 'Déplier le groupe', 'Layer stack inspector': 'Inspecteur du groupe de couches',
  'Grouped canvas view': 'Vue regroupée du graphe', 'Open any layer to inspect its own graph and settings.': 'Ouvrir une couche pour examiner son graphe et ses réglages.',
  'Actual layer order': 'Ordre réel des couches', 'Actual sequence of layer mechanisms': 'Ordre réel des mécanismes des couches',
  'Each coloured position is an existing layer block in flow order. Mixed means its body contains more than one mixer type.': 'Chaque case colorée représente un bloc existant dans l’ordre du calcul. « Mixte » indique plusieurs types de mélange dans ce bloc.',
  'Operations in these layers': 'Opérations de ces couches', 'execution copies across': 'copies exécutées dans', 'blocks. Repeated bodies remain one entry in the layer list.': 'blocs. Un bloc répété conserve une seule entrée dans la liste.',
  'Stack connections': 'Connexions du groupe', 'PLE input connected': 'Entrée PLE reliée', 'blocks': 'blocs', 'block': 'bloc', 'KV reuse input connected': 'Entrée de partage KV reliée',
  'KV wires inside stack': 'Connexions KV internes', 'All internal wires': 'Toutes les connexions internes', 'Boundary connections ·': 'Connexions aux interfaces ·', 'in /': 'entrées /', 'out': 'sorties',
  'No boundary wires are connected.': 'Aucune connexion aux interfaces.', 'Find a layer': 'Rechercher une couche', 'Search stack layers': 'Rechercher dans les couches du groupe',
  'Layer 64, QSA, PLE, a name…': 'Couche 64, QSA, PLE, un nom…', 'Go to a layer': 'Accéder à une couche', 'Choose stack layer': 'Choisir une couche du groupe', 'No matching layer': 'Aucune couche correspondante',
  'Selected stack layer': 'Couche sélectionnée du groupe', 'Block': 'Bloc', 'This block executes': 'Ce bloc exécute', 'independent repetitions of its body.': 'répétitions indépendantes de son graphe.',
  'Open layer': 'Ouvrir la couche', 'Layer settings': 'Réglages de la couche', 'Inside': 'À l’intérieur de', 'This layer’s wires ·': 'Connexions de cette couche ·', 'Stack layer list': 'Liste des couches du groupe',
  'Previous layers page': 'Page précédente de couches', '← Previous': '← Précédent', 'Next layers page': 'Page suivante de couches', 'Next →': 'Suivant →',
  'Expand stack reveals these same blocks and their wires on the canvas.': 'Déplier affiche les blocs et leurs connexions sur le graphe.',
  'No matching layers. Try a layer number, name or mechanism.': 'Aucune couche correspondante. Essayer un numéro, un nom ou un mécanisme.', 'Open to inspect its operations': 'Ouvrir pour examiner ses opérations',
  'Resize the whole model': 'Redimensionner le modèle entier',
  'Adjusts all layer dimensions, FFN sizes and head counts together. Keeps the connections, activation choices and FFN expansion ratios. For modern templates, depth edits rebuild the root graph and keep surviving layer bodies. Custom root-level additions may be replaced. Width-only changes preserve the entire graph.': 'Ajuster ensemble les largeurs, les FFN et les nombres de têtes. Les connexions, activations et rapports de largeur des FFN sont conservés. Une modification de profondeur peut remplacer les ajouts au graphe principal ; une modification de largeur conserve tout le graphe.',
  'Global model dimension': 'Largeur globale du modèle', 'Global layer count': 'Nombre global de couches', 'Global context length': 'Longueur globale du contexte', 'Resizing…': 'Redimensionnement…', 'Apply global size': 'Appliquer les dimensions',
  '(from tokenizer)': '(fourni par le tokenizer)', 'click to collapse': 'cliquer pour replier', 'residual': 'résidu', 'estimated size': 'taille estimée', 'params': 'paramètres',
  'Rough estimate: bf16 weights + gradients + AdamW optimizer states + checkpointed activations, batch size 1. Actual usage varies.': 'Estimation pour les poids bf16, gradients, états AdamW et activations avec recalcul, batch de 1. La consommation réelle peut varier.',
  'GB VRAM to train': 'Go de VRAM pour entraîner', 'WHAT IT DOES': 'FONCTIONNEMENT', 'Trade-offs ·': 'Compromis ·', 'In production ·': 'Utilisé par ·', 'click node to configure ↓': 'cliquer sur une brique pour la configurer ↓',
  'Waiting for metrics…': 'En attente des mesures…', 'Perplexity monitoring': 'Suivi de la perplexité', 'Step': 'Mise à jour',
  'Lower perplexity means the model predicts the next token with less uncertainty. Compare runs using the same tokenizer and evaluation data.': 'Une perplexité plus basse indique moins d’incertitude sur le token suivant. Comparer des tentatives avec le même tokenizer et les mêmes données d’évaluation.',
  'Perplexity is exp(token-weighted cross-entropy). Auxiliary objectives and z-loss are excluded. Missing or overflowing values are not plotted.': 'La perplexité est l’exponentielle de l’entropie croisée pondérée par token. Les objectifs auxiliaires et la z-loss en sont exclus. Les valeurs absentes ou hors plage ne sont pas tracées.',
  'Legacy metrics: reported perplexity may include auxiliary objectives. Treat it as an approximation and do not compare it directly with language perplexity from newer runs.': 'Anciennes mesures : la perplexité peut inclure des objectifs auxiliaires. Elle reste approximative et n’est pas directement comparable aux nouvelles tentatives.',
  'Logarithmic perplexity scale': 'Échelle logarithmique de perplexité', 'Reported perplexity': 'Perplexité mesurée', 'Waiting for reported perplexity…': 'En attente de la perplexité…',
  'Auxiliary objectives': 'Objectifs auxiliaires', 'Learning rate': 'Taux d’apprentissage', 'Throughput': 'Débit', 'Next-token prediction error': 'Erreur de prédiction du token suivant',
  'Cross-entropy measures prediction error per token. Compare training and held-out validation: lower training error alone does not show that learning transfers to unseen examples.': 'L’entropie croisée mesure l’erreur de prédiction par token. Comparer entraînement et validation : une baisse sur l’entraînement seule ne montre pas de progrès sur des exemples nouveaux.',
  'More training measurements': 'Autres mesures d’entraînement', 'Charts replay the saved events for the selected run, including after reopening this view.': 'Les courbes utilisent les événements sauvegardés de la tentative sélectionnée.', 'Loss': 'Perte',
  'Training perplexity': 'Perplexité d’entraînement', 'Validation perplexity': 'Perplexité de validation', 'Training auxiliary loss': 'Perte auxiliaire d’entraînement', 'Validation auxiliary loss': 'Perte auxiliaire de validation',
  'Training cross-entropy': 'Entropie croisée d’entraînement', 'Validation cross-entropy': 'Entropie croisée de validation', 'Training objective': 'Objectif d’entraînement', 'Training loss': 'Perte d’entraînement', 'Validation loss': 'Perte de validation', 'Tokens / second': 'Tokens / seconde', 'Waiting…': 'En attente…',
  'Embeddings': 'Embeddings', 'Feed-forward networks': 'Réseaux MLP / FFN', 'Normalization': 'Normalisation', 'Residuals & blocks': 'Résidus et blocs', 'Sparse & hybrid attention': 'Attention parcimonieuse et hybride',
  'Per-layer inputs': 'Entrées par couche', 'Mixture of experts': 'Mélange d’experts', 'Modern normalization': 'Normalisations modernes', 'Gated residual streams': 'Flux résiduels à portes', 'Block interfaces': 'Interfaces des blocs',
  'Token Embedding': 'Table d’embeddings', 'Tokenizer / Input IDs': 'Tokenizer / identifiants d’entrée', 'Sinusoidal Positions': 'Positions sinusoïdales', 'Learned Positions': 'Positions apprises',
  'Residual Add': 'Addition résiduelle', 'Decoder Block × N': 'Bloc décodeur × N', 'Decoder Block': 'Bloc décodeur', 'Positional Encoding': 'Encodage de position', 'Feed-Forward Network': 'Réseau MLP / FFN',
  'Causal Self-Attention': 'Auto-attention causale', 'LM Head': 'Projection de sortie', 'Add': 'Addition', 'Block Input': 'Entrée du bloc', 'Block Output': 'Sortie du bloc',
  'QSA Sparse Attention': 'Attention parcimonieuse QSA', 'Qwen Gated Attention': 'Attention Qwen à porte', 'Gemma Local Attention': 'Attention locale Gemma', 'Gemma Global Attention': 'Attention globale Gemma', 'Shared-KV Attention': 'Attention à KV partagés',
  'Llama RoPE Attention': 'Attention Llama RoPE', 'Llama NoPE Attention': 'Attention Llama NoPE', 'GQA · no positions': 'GQA · sans positions', 'Per-Layer Embeddings': 'Embeddings par couche', 'PLE Gated Injection': 'Injection PLE à porte',
  'N-gram Embedding': 'Embedding de n-grammes', 'RMSNorm · unit offset': 'RMSNorm · décalage unité', 'Expand Residual Streams': 'Déployer les flux résiduels', 'Gated Residual Read': 'Lecture résiduelle à porte', 'Gated Residual Write': 'Écriture résiduelle à porte',
  'Combine Residual Streams': 'Combiner les flux résiduels', 'Residual Scale': 'Échelle résiduelle', 'Token IDs Input': 'Entrée d’identifiants de tokens', 'Shared KV Input': 'Entrée KV partagée', 'Per-Layer Inputs': 'Entrées par couche', 'KV Output': 'Sortie KV',
  'Local Attention': 'Attention locale', 'Global Attention': 'Attention globale', 'Chunked Attention': 'Attention par blocs', 'Gated Attention': 'Attention à porte', 'Mixture of Experts': 'Mélange d’experts',
  'Look up a learned vector for each token': 'Associer un vecteur appris à chaque token', 'Independent keys and values for every head · RoPE': 'Clés et valeurs indépendantes par tête · RoPE',
  'Groups of query heads share keys and values · RoPE': 'Les groupes de têtes de requête partagent leurs clés et valeurs · RoPE', 'All query heads share one set of keys and values · RoPE': 'Toutes les têtes de requête partagent les mêmes clés et valeurs · RoPE',
  'A shared low-rank key/value bottleneck · RoPE': 'Un espace comprimé partagé pour les clés et valeurs · RoPE', 'Feed-forward network with a SiLU gate': 'Réseau MLP avec une porte SiLU', 'Feed-forward network with a GELU gate': 'Réseau MLP avec une porte GELU',
  'Feed-forward network with a ReLU gate': 'Réseau MLP avec une porte ReLU', 'Two projections with a smooth activation': 'Deux projections avec une activation lisse', 'Two projections with a rectified activation': 'Deux projections avec une activation rectifiée',
  'Two projections with squared ReLU': 'Deux projections avec ReLU au carré', 'Two projections with a SiLU activation': 'Deux projections avec une activation SiLU', 'Keep a small slope for negative values': 'Conserver une petite pente pour les valeurs négatives', 'Gated FFN with the tanh GELU approximation': 'FFN à porte avec l’approximation tanh de GELU',
  'Normalize the scale of each token vector': 'Normaliser l’échelle de chaque vecteur de token', 'Center and normalize each token vector': 'Centrer et normaliser chaque vecteur de token', 'Add fixed position vectors after embedding': 'Ajouter des vecteurs de position fixes après les embeddings',
  'Add trainable position vectors after embedding': 'Ajouter des vecteurs de position appris après les embeddings', 'Bias attention scores by token distance': 'Ajouter un biais aux scores selon la distance entre tokens', 'Attention without RoPE or distance bias': 'Attention sans RoPE ni biais de distance',
  'Add a sublayer output to a bypass': 'Additionner la sortie d’une sous-couche à une connexion directe', 'Open, edit and repeat a group of layers': 'Ouvrir, modifier et répéter un groupe de couches', 'Qwen4 indexer, compressed keys and a selection budget': 'Indexeur Qwen4, clés comprimées et budget de sélection',
  'Qwen 3.5 attention with an output gate': 'Attention Qwen 3.5 avec une porte de sortie', 'Qwen 3.5 recurrent memory and causal convolution': 'Mémoire récurrente et convolution causale Qwen 3.5', 'Qwen4 recurrent mixer, separate Q/K and V heads': 'Mélange récurrent Qwen4, têtes Q/K et V séparées',
  'Attend inside a sliding token window': 'Lire les tokens dans une fenêtre glissante', 'Attend to the full causal prefix': 'Lire tout le préfixe causal', 'Gemma 4 attention with a connected K/V source': 'Attention Gemma 4 avec une source K/V reliée',
  'Llama 4 attention with full-head rotary positions': 'Attention Llama 4 avec rotations sur toute la tête', 'Llama 4 attention without rotary positions': 'Attention Llama 4 sans rotations de position', 'Gemma 4 features from token IDs and hidden states': 'Représentations Gemma 4 issues des identifiants et états cachés',
  'Gate and inject the features for one decoder layer': 'Contrôler et injecter les représentations d’une couche décodeur', 'Qwen4 hashed local context for residual streams': 'Contexte local haché Qwen4 pour les flux résiduels', 'Routed feed-forward experts and a shared expert': 'Experts FFN routés et un expert partagé',
  'Qwen4 routed and shared feed-forward experts': 'Experts FFN routés et partagés Qwen4', 'Llama 4 experts with top-1 routing': 'Experts Llama 4 avec routage top-1', 'Routed experts with a separate router input': 'Experts routés avec une entrée distincte pour le routeur',
  'Unit-offset normalization for modern Qwen blocks': 'Normalisation avec décalage unité des blocs Qwen modernes', 'Gemma 4 learned-scale normalization': 'Normalisation Gemma 4 à échelle apprise', 'Multiply normalized vectors by 1 + weight': 'Multiplier les vecteurs normalisés par 1 + poids',
  'Create parallel Qwen4 residual streams': 'Créer des flux résiduels parallèles Qwen4', 'Mix streams and expose the residual state': 'Mélanger les flux et exposer leur état résiduel', 'Write a sublayer result into the saved streams': 'Écrire la sortie d’une sous-couche dans les flux conservés',
  'Read parallel streams into one hidden vector': 'Réunir les flux parallèles dans un vecteur caché', 'Multiply hidden states by a fixed factor': 'Multiplier les états cachés par un facteur fixe', 'Receive token IDs from the parent graph': 'Recevoir les identifiants de tokens du graphe parent',
  'Receive keys and values from an earlier layer': 'Recevoir les clés et valeurs d’une couche précédente', 'Receive packed PLE features from the parent graph': 'Recevoir les représentations PLE regroupées du graphe parent', 'Pass this block’s keys and values to other layers': 'Transmettre les clés et valeurs de ce bloc aux autres couches',
  'Hidden states': 'États cachés', 'Output': 'Sortie', 'Token IDs': 'Identifiants de tokens', 'Input A': 'Entrée A', 'Input B': 'Entrée B', 'Context': 'Contexte', 'Gate': 'Porte', 'Write gate': 'Porte d’écriture', 'Shared K/V': 'K/V partagés', 'Residual bypass': 'Connexion résiduelle directe', 'Addition branch': 'Branche d’addition', 'Residual context': 'Contexte résiduel',
  'Double-click to expand ↗': 'Double-cliquer pour déplier ↗', 'Shape available after validation': 'Dimensions disponibles après validation', 'Mixed': 'Mixte', 'Other': 'Autre', 'Other operations': 'Autres opérations', 'KV reuse': 'Partage KV',
  'Embedding scaling': 'Échelle des embeddings', 'Multiply by √d_model': 'Multiplier par √d_model', 'No scaling': 'Aucune mise à l’échelle', 'Unit-offset weights (Gemma: 1 + weight)': 'Poids avec décalage unité (Gemma : 1 + poids)', 'FFN activation': 'Activation du FFN', 'Linear biases': 'Biais des projections',
  'Absolute position encoding': 'Encodage de position absolue', 'Sinusoidal (fixed)': 'Sinusoïdal (fixe)', 'Learned position embeddings': 'Embeddings de position appris', 'Attention execution backend': 'Moteur de calcul de l’attention', 'Auto — PyTorch SDPA dispatch': 'Automatique — PyTorch SDPA', 'Math reference': 'Référence mathématique',
  'Attention mechanism': 'Mécanisme d’attention', 'MHA — Multi-Head Attention': 'MHA — têtes indépendantes', 'MQA — Multi-Query Attention': 'MQA — une tête KV partagée', 'GQA — Grouped-Query Attention': 'GQA — têtes KV partagées par groupes', 'MLA — latent KV compression': 'MLA — compression latente de KV',
  'Attention positional method': 'Méthode de position de l’attention', 'RoPE — rotary Q/K positions': 'RoPE — rotations de position Q/K', 'ALiBi — attention distance bias': 'ALiBi — biais de distance', 'None — no attention position method': 'Aucune — sans méthode de position dans l’attention', 'RoPE frequency convention': 'Convention des fréquences RoPE', 'Legacy LLM-Lab': 'Historique LLM-Lab', 'Standard inverse frequencies': 'Fréquences inverses standard', 'Q/K/V projection biases': 'Biais des projections Q/K/V', 'Sigmoid output gate': 'Porte de sortie sigmoid',
  'Read tokenizer': 'Lire le tokenizer', 'Reading…': 'Lecture…', 'This uses an existing tokenizer. Its vocabulary determines the size of the Token Embedding and LM Head.': 'Le vocabulaire du tokenizer détermine la taille de la table d’embeddings et de la projection de sortie.',
  'The graph is valid. Test it, then change one thing to observe its effect.': 'Le graphe est valide. Tester le calcul, puis modifier un seul facteur pour observer son effet.', 'Validating graph…': 'Validation du graphe…',
  'Show all layers to rearrange the full model.': 'Afficher toutes les couches pour réorganiser le modèle entier.',
  'The compute server is unavailable. A draft can be edited and validated when the server returns.': 'Le serveur de calcul est indisponible. Le brouillon reste modifiable ; la validation sera disponible au retour du serveur.',
  'The server could not validate this model.': 'Le serveur n’a pas pu valider ce modèle.', 'Validation unavailable': 'Validation indisponible', 'The computation failed.': 'Le calcul a échoué.', 'The model changed during the test. Run it again to check this version.': 'Le modèle a changé pendant le test. Relancer le test pour vérifier cette version.', 'Test failed': 'Échec du test', 'Could not read tokenizer': 'Lecture du tokenizer impossible',
  'Could not load architecture templates.': 'Chargement des architectures impossible.', 'Invalid architecture catalog.': 'Catalogue d’architectures invalide.', 'Could not build template.': 'Construction de l’architecture impossible.', 'Could not resize model.': 'Redimensionnement du modèle impossible.', 'The model changed while resizing. Apply the size again to resize the current graph.': 'Le modèle a changé pendant le redimensionnement. Appliquer à nouveau les dimensions au graphe actuel.',
  'width': 'largeur', 'heads': 'têtes', 'kv heads': 'têtes KV', 'head dim': 'largeur par tête', 'family': 'famille', 'position': 'position', 'rope base': 'base RoPE', 'rotary fraction': 'fraction rotative', 'window': 'fenêtre', 'qk norm': 'normalisation Q/K', 'temperature': 'température', 'temperature scale': 'échelle de température', 'temperature floor': 'seuil de température', 'k eq v': 'K égal à V', 'kv shared': 'KV partagés', 'eps': 'epsilon', 'index heads': 'têtes d’indexeur', 'index dim': 'largeur d’indexeur', 'budget': 'budget', 'compression': 'compression', 'index loss': 'perte d’indexeur', 'key heads': 'têtes de clés', 'value heads': 'têtes de valeurs', 'key dim': 'largeur des clés', 'value dim': 'largeur des valeurs', 'conv kernel': 'noyau de convolution', 'experts': 'experts', 'top k': 'top-k', 'hidden': 'largeur cachée', 'shared hidden': 'largeur de l’expert partagé', 'aux weight': 'coefficient auxiliaire', 'learned scale': 'échelle apprise', 'dim': 'dimension', 'index': 'indice', 'streams': 'flux', 'rank': 'rang', 'ngram size': 'ordre des n-grammes', 'heads per ngram': 'têtes par n-gramme', 'buckets': 'cases de hachage', 'eos id': 'identifiant de fin', 'seed': 'graine', 'factor': 'facteur',
}

export function workshopText(value: string, locale: Locale): string {
  if (locale !== 'fr' || !value) return value
  const trimmed = value.trim()
  if (Object.prototype.hasOwnProperty.call(french, trimmed)) return value.replace(trimmed, french[trimmed])
  return value
    .replace(/· dense text/g, '· texte dense').replace(/· MoE text/g, '· texte MoE').replace(/ text$/g, ' texte').replace(/· text/g, '· texte')
    .replace(/^Showing (.+) of (\d+)( matching)? layers$/, 'Affichage $1 sur $2 couches')
    .replace(/\bLayer (\d+)/g, 'Couche $1')
    .replace(/\bBlock (\d+)/g, 'Bloc $1')
    .replace(/\bInput: /g, 'Entrée : ').replace(/\bOutput: /g, 'Sortie : ')
    .replace(/Stack input: /g, 'Entrée du groupe : ').replace(/Stack output: /g, 'Sortie du groupe : ')
    .replace(/\b(\d+) heads\b/g, '$1 têtes').replace(/\b(\d+) values\b/g, '$1 valeurs')
    .replace(/\bNormalize (\d+) values/, 'Normaliser $1 valeurs').replace(/\bCenter and normalize (\d+) values/, 'Centrer et normaliser $1 valeurs')
    .replace(/\bAdd position vectors · width /, 'Ajouter les vecteurs de position · largeur ')
    .replace(/\bindependent cop(?:y|ies) · double-click to expand/, 'copies indépendantes · double-cliquer pour déplier')
    .replace(/\bno positions\b/g, 'sans positions').replace(/\bfull causal\b/g, 'causal complet').replace(/\btied weights\b/g, 'poids partagés')
    .replace(/\bvalues\/token\b/g, 'valeurs/token').replace(/\bKV states\b/g, 'États KV').replace(/\bPLE inputs\b/g, 'Entrées PLE')
    .replace(/\btwo projections\b/g, 'deux projections').replace(/\bgated\b/g, 'à porte').replace(/\bbiases\b/g, 'biais')
    .replace(/\bhidden states\b/g, 'états cachés').replace(/\bparallel streams\b/g, 'flux parallèles').replace(/\bstreams\b/g, 'flux')
    .replace(/\bwidth\b/g, 'largeur').replace(/\blayers\b/g, 'couches').replace(/\bfeatures\b/g, 'représentations')
    .replace(/\bseparate dense branch\b/g, 'branche dense distincte').replace(/\bshared expert\b/g, 'expert partagé')
    .replace(/\bNo learned scale\b/g, 'Sans échelle apprise').replace(/\bLearned scale\b/g, 'Échelle apprise')
    .replace(/\bUnit-offset normalization\b/g, 'Normalisation avec décalage unité').replace(/\btoken window\b/g, 'fenêtre de tokens')
}

export function useWorkshopText() {
  const { locale } = useLocale()
  return useCallback((value: string) => workshopText(value, locale), [locale])
}
