import type { Localized } from './curriculum'
import type { LanguageKind, LanguageProject } from '../services/education'

export type LanguageLessonMode = 'tokenizer' | 'model' | 'runtime' | 'adaptation' | 'delivery' | 'project'
export interface LanguageLesson {
  mode: LanguageLessonMode
  focusKinds: LanguageKind[]
  observationKinds: LanguageKind[]
  instruction: Localized
  baseChapterId?: string
}
const text = (fr: string, en: string): Localized => ({ fr, en })
type Entry = [LanguageKind[], string, string, string?]
const entries: Record<number, Entry> = {
  5: [['tokens','one_hot','flatten','linear','activation'], 'Relier les caractères au MLP, puis observer le prochain caractère proposé pour un début de texte.', 'Connect characters to the MLP, then observe the next character proposed for some starting text.'],
  6: [['embedding','flatten','linear'], 'Remplacer le one-hot par une table d’embeddings et suivre le vecteur d’un token.', 'Replace one-hot inputs with an embedding table and follow a token’s vector.', '05'],
  7: [[], 'Découper le même texte en caractères, octets et BPE, puis examiner sa reconstruction.', 'Split the same text into characters, bytes and BPE, then inspect its reconstruction.', '06'],
  8: [['linear','attention_scores','causal_mask','softmax','attention_mix'], 'Construire Q, K et V. Sélectionner un token pour suivre les positions qu’il peut lire.', 'Build Q, K and V. Select a token to follow the positions it can read.', '06'],
  9: [['positions','embedding','split_heads','merge_heads','add'], 'Répartir l’attention entre plusieurs têtes et observer l’effet de l’ordre des tokens.', 'Split attention into multiple heads and observe the effect of token order.', '08'],
  10: [['layer_norm','add','linear','activation'], 'Assembler attention, résidus et MLP dans un bloc transformer.', 'Assemble attention, residual paths and the MLP into a transformer block.', '09'],
  11: [['layer_norm','add','dropout'], 'Reprendre le bloc transformer et suivre les gradients à travers plusieurs couches.', 'Reuse the transformer block and follow gradients through several layers.', '10'],
  12: [[], 'Réunir les documents, examiner les doublons et séparer les groupes avant de construire le vocabulaire.', 'Collect documents, inspect duplicates and split the data before fitting the vocabulary.', '10'],
  13: [[], 'Fixer un budget et observer les mises à jour, les tokens appris et le taux réellement appliqué.', 'Set a budget and observe updates, learned tokens and the applied learning rate.', '12'],
  14: [[], 'Comparer deux entraînements en conservant les mêmes données et en identifiant le réglage modifié.', 'Compare two training runs using the same data and identify the changed setting.', '13'],
  15: [['rms_norm','multiply','linear','activation'], 'Observer comment une branche multiplie les valeurs de l’autre branche dans le FFN à porte.', 'Observe how one branch multiplies the other branch’s values in the gated FFN.', '10'],
  16: [['rope'], 'Suivre la rotation de Q et K quand la position change.', 'Follow the rotation of Q and K as position changes.', '15'],
  17: [['repeat_kv','split_heads','merge_heads'], 'Partager K et V entre les têtes et observer les états conservés.', 'Share K and V between heads and observe the retained states.', '16'],
  18: [['causal_mask'], 'Changer les positions accessibles et observer la carte d’attention.', 'Change accessible positions and observe the attention map.', '17'],
  19: [[], 'Générer le même texte avec et sans cache pour observer les calculs réutilisés.', 'Generate the same text with and without a cache to observe reused computation.', '18'],
  20: [[], 'Comparer temps, mémoire et écart de sortie sur un modèle déjà entraîné.', 'Compare time, memory and output differences on an already trained model.', '19'],
  21: [['router','top_k','expert_bank','expert_mix'], 'Suivre le chemin de chaque token vers les experts sélectionnés.', 'Follow each token’s route to the selected experts.', '18'],
  22: [['top_k','linear','activation','add'], 'Observer la répartition des tokens entre experts, puis modifier un seul coefficient d’équilibrage.', 'Observe token allocation across experts, then change one balancing coefficient.', '21'],
  23: [['causal_conv','delta_rule'], 'Observer les sorties de la mémoire, puis la taille globale de son état final et ce que ses portes écrivent ou conservent en moyenne.', 'Observe memory outputs, then the overall size of its final state and what its gates write or retain on average.', '16'],
  24: [['delta_rule','attention_scores','causal_mask','softmax','attention_mix','rope','repeat_kv','add'], 'Suivre la sortie de mémoire jusqu’aux requêtes de l’attention.', 'Follow memory output into attention queries.', '23'],
  25: [['latent_expand','linear'], 'Compresser les états K/V et observer les dimensions et les octets conservés.', 'Compress K/V states and observe retained dimensions and bytes.', '17'],
  26: [['attention_scores','attention_mix','add'], 'Relier plusieurs couches aux mêmes producteurs K/V et suivre les états partagés.', 'Connect several layers to the same K/V producers and follow shared states.', '25'],
  27: [['embedding','add'], 'Réinjecter l’identité des tokens et suivre sa contribution au résidu.', 'Reinject token identity and follow its contribution to the residual stream.', '16'],
  28: [['linear','multiply','add'], 'Suivre séparément les flux résiduels et leurs échanges.', 'Follow residual streams and their exchanges separately.', '27'],
  29: [['ngram_lookup','add'], 'Associer des motifs de tokens aux cases d’une table et observer les lectures.', 'Map token patterns to table buckets and observe lookups.', '27'],
  30: [['block_indexer','selected_attention'], 'Observer les blocs sélectionnés par l’indexeur et les positions réellement lues.', 'Observe indexer-selected blocks and the positions actually read.', '18'],
  31: [[], 'Comparer les corrections d’une même matrice avec AdamW et Muon.', 'Compare updates to the same matrix using AdamW and Muon.', '15'],
  32: [['mtp'], 'Aligner les cibles t+1, t+2 et t+3 et lire leurs pertes séparées.', 'Align t+1, t+2 and t+3 targets and read their separate losses.', '16'],
  33: [[], 'Choisir un brouillon et une cible, puis suivre les tokens proposés, acceptés et rejetés.', 'Choose draft and target models, then follow proposed, accepted and rejected tokens.', '32'],
  34: [['embedding','positions','layer_norm','add','linear','activation'], 'Assembler GPT avec les blocs connus et suivre son chemin résiduel.', 'Assemble GPT using known blocks and follow its residual path.', '10'],
  35: [['rms_norm','rope','repeat_kv','multiply'], 'Composer une architecture Llama et observer ses différences avec GPT.', 'Compose a Llama architecture and observe its differences from GPT.', '34'],
  36: [['rms_norm','rope','causal_mask','multiply'], 'Composer une architecture Gemma et suivre ses normalisations et son attention.', 'Compose a Gemma architecture and follow its normalization and attention.', '35'],
  37: [['rms_norm','rope','repeat_kv','multiply','causal_conv','delta_rule'], 'Composer une architecture Qwen et observer les mécanismes réutilisés.', 'Compose a Qwen architecture and observe its reused mechanisms.', '35'],
  38: [[], 'Adapter une base à des questions et réponses, puis comparer ses réponses avant et après.', 'Adapt a base model to questions and answers, then compare its responses before and after.', '37'],
  39: [[], 'Geler la base, choisir les projections adaptées et observer les petites matrices apprises.', 'Freeze the base, choose adapted projections and observe the learned small matrices.', '38'],
  40: [[], 'Indiquer la réponse préférée et observer son évolution face à la réponse rejetée.', 'Specify the preferred answer and observe its evolution against the rejected answer.', '38'],
  41: [[], 'Générer des groupes de réponses et relier leurs récompenses aux avantages calculés.', 'Generate groups of answers and relate their rewards to calculated advantages.', '38'],
  42: [[], 'Comparer les distributions du professeur et de l’étudiant pendant la distillation.', 'Compare teacher and student distributions during distillation.', '38'],
  43: [[], 'Choisir un modèle, l’exporter et comparer sa réponse après rechargement.', 'Choose a model, export it and compare its response after reloading.'],
  44: [[], 'Construire un démonstrateur avec un modèle existant et conserver des exemples d’évaluation.', 'Build a demonstrator using an existing model and retain evaluation examples.', '43'],
}

export function getLanguageLesson(chapterId: string): LanguageLesson {
  const number = Number(chapterId)
  const entry = entries[number] || entries[5]
  const mode: LanguageLessonMode = number === 7 ? 'tokenizer' : [19,20,33].includes(number) ? 'runtime' : number >= 38 && number <= 42 ? 'adaptation' : number === 43 ? 'delivery' : number === 44 ? 'project' : 'model'
  return { mode, focusKinds: entry[0], observationKinds: entry[0], instruction: text(entry[1], entry[2]), baseChapterId: entry[3] }
}

const missing = (value: unknown) => value === undefined || value === null || value === ''
function defaults(target: Record<string, unknown>, values: Record<string, unknown>) {
  for (const [key, value] of Object.entries(values)) if (missing(target[key])) target[key] = value
}

/** Supplies preparation defaults, preserving the graph and explicitly selected experiment settings. */
export function lessonProjectDefaults(project: LanguageProject): LanguageProject {
  const number = Number(project.chapter_id)
  const task = { ...project.task }, training = { ...project.training }
  defaults(training, { seed: 42, optimizer: 'adamw', weight_decay: 0, initialization: 'default' })
  const stages: Record<number, string> = { 38:'sft', 39:'lora', 40:'dpo', 41:'grpo', 42:'distillation' }
  if (stages[number]) {
    training.stage = number === 39 && ['lora','qlora'].includes(String(training.stage)) ? training.stage : stages[number]
    task.dataset = number === 40 ? 'preferences' : number === 41 ? 'arithmetic' : 'conversations'
    defaults(task, { train_fraction: .7, validation_fraction: .15 })
    if (number === 39) defaults(training, { lora_rank: 4, lora_alpha: 8, lora_dropout: 0 })
    if (number === 40) defaults(training, { dpo_beta: .1 })
    if (number === 41) defaults(training, { grpo_group_size: 4, grpo_max_new_tokens: 4, grpo_temperature: .8, grpo_kl_beta: .01, grpo_clip: .2 })
    if (number === 42) defaults(training, { distillation_temperature: 2, distillation_alpha: .5 })
  } else {
    defaults(task, { dataset: number === 5 ? 'names' : 'sentences', context_length: number <= 9 ? 8 : 32, train_fraction: .7, validation_fraction: .15 })
    const tokenizer = task.tokenizer && typeof task.tokenizer === 'object' && !Array.isArray(task.tokenizer) ? { ...task.tokenizer as Record<string, unknown> } : {}
    defaults(tokenizer, { type: 'character' })
    if (tokenizer.type === 'bpe') defaults(tokenizer, { vocab_size: 300, min_frequency: 2 })
    task.tokenizer = tokenizer
  }
  if (training.optimizer === 'muon') defaults(training, { muon_momentum: .95, muon_nesterov: true, muon_ns_steps: 5, betas: [.9,.999], eps: 1e-8 })
  return { ...project, task, training }
}
