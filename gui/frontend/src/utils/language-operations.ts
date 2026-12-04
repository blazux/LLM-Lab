import type { LanguageKind, LanguageNode } from '../services/education'

/** Use the same operation names in the editor, architecture and saved computations. */
export function languageOperationLabels(t: (fr: string, en: string) => string): Record<LanguageKind, string> {
  return {
    tokens: t('Tokens', 'Tokens'), one_hot: 'One-hot', embedding: 'Embedding',
    positions: t('Positions', 'Positions'), flatten: t('Aplatir', 'Flatten'),
    last_token: t('Dernière position', 'Last position'), linear: t('Linéaire', 'Linear'),
    activation: t('Activation', 'Activation'), dropout: 'Dropout',
    layer_norm: 'LayerNorm', rms_norm: 'RMSNorm',
    add: t('Addition résiduelle', 'Residual addition'), multiply: t('Produit de porte', 'Gated product'),
    rope: 'RoPE', repeat_kv: t('Répéter K/V', 'Repeat K/V'),
    split_heads: t('Séparer les têtes', 'Split heads'), merge_heads: t('Réunir les têtes', 'Merge heads'),
    attention_scores: t('Scores QK', 'QK scores'), causal_mask: t('Masque causal', 'Causal mask'),
    softmax: 'Softmax', attention_mix: t('Mélanger les valeurs', 'Mix values'),
    router: t('Routeur', 'Router'), top_k: 'Top-k',
    expert_bank: t('Banque d’experts', 'Expert bank'), expert_mix: t('Mélange d’experts', 'Expert mixture'),
    causal_conv: t('Convolution causale', 'Causal convolution'), delta_rule: t('Mémoire delta', 'Delta memory'),
    latent_expand: t('Expansion latente', 'Latent expansion'), ngram_lookup: t('Mémoire n-grammes', 'N-gram memory'),
    block_indexer: t('Indexeur de blocs', 'Block indexer'), selected_attention: t('Attention sélectionnée', 'Selected attention'),
    mtp: t('Prédiction multi-token', 'Multi-token prediction'),
  }
}

export function languageOperationSummary(node: LanguageNode, t: (fr: string, en: string) => string): string {
  if (node.kind === 'linear') return `${node.params.in_features ?? '?'} → ${node.params.out_features ?? '?'}`
  if (node.kind === 'embedding') return `${node.params.vocab_size ?? '?'} × ${node.params.embedding_dim ?? '?'}`
  const names: Record<string, string> = {
    context_length: t('contexte', 'context'), vocab_size: t('vocabulaire', 'vocabulary'),
    embedding_dim: t('dimension', 'dimension'), in_features: t('entrée', 'input'),
    out_features: t('sortie', 'output'), hidden_features: t('largeur cachée', 'hidden width'),
    features: t('largeur', 'width'), heads: t('têtes', 'heads'), name: t('fonction', 'function'),
    activation: t('activation', 'activation'), p: 'p', eps: 'ε',
    rotary_dim: t('dimension rotative', 'rotary dimension'), base: t('base', 'base'),
    repeats: t('répétitions', 'repeats'), window_size: t('fenêtre', 'window'),
    block_size: t('taille de bloc', 'block size'), experts: t('experts', 'experts'),
    top_k: t('retenus', 'selected'),
    aux_weight: t('équilibrage', 'balance'), z_weight: t('perte z', 'z-loss'),
    kernel_size: t('noyau', 'kernel'), groups: t('groupes', 'groups'),
    order: t('ordre', 'order'), buckets: t('cases', 'buckets'),
    index_dim: t('dimension d’index', 'index dimension'),
    index_loss_weight: t('perte d’index', 'index loss'),
    horizons: t('horizon', 'horizon'), loss_weight: t('coefficient auxiliaire', 'auxiliary coefficient'),
  }
  return Object.entries(node.params).filter(([key]) => key !== 'bias')
    .map(([key, value]) => `${names[key] || key}=${value}`).join(' · ')
}
