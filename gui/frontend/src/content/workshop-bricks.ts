import type { AssemblyNode, BrickKind, ModelConfig } from '../types'

export interface BrickPreset {
  id: string
  title: string
  subtitle: string
  kind: BrickKind
  params?: Record<string, number | string | boolean>
  category: string
}

export type BrickGlyph = 'embedding' | 'attention' | 'sparse' | 'memory' | 'ple' | 'ffn' | 'norm' | 'residual' | 'repeat' | 'position' | 'head' | 'io' | 'moe'
export interface BrickDescription { title: string; subtitle: string; color: string; glyph: BrickGlyph }

export const BRICK_CATEGORIES = [
  { title: 'Embeddings', expanded: true },
  { title: 'Attention', expanded: true },
  { title: 'Feed-forward networks', expanded: true },
  { title: 'Normalization', expanded: true },
  { title: 'Positions', expanded: true },
  { title: 'Residuals & blocks', expanded: true },
  { title: 'Sparse & hybrid attention', expanded: false },
  { title: 'Per-layer inputs', expanded: false },
  { title: 'Mixture of experts', expanded: false },
  { title: 'Modern normalization', expanded: false },
  { title: 'Gated residual streams', expanded: false },
  { title: 'Block interfaces', expanded: false },
] as const

export const BRICK_PRESETS: readonly BrickPreset[] = [
  { id: 'token-embedding', title: 'Token Embedding', subtitle: 'Look up a learned vector for each token', kind: 'embedding', category: 'Embeddings' },
  { id: 'attention-mha', title: 'MHA Attention', subtitle: 'Independent keys and values for every head · RoPE', kind: 'attention', params: { mechanism: 'mha', heads: 4, position: 'rope' }, category: 'Attention' },
  { id: 'attention-gqa', title: 'GQA Attention', subtitle: 'Groups of query heads share keys and values · RoPE', kind: 'attention', params: { mechanism: 'gqa', heads: 4, kv_heads: 2, position: 'rope' }, category: 'Attention' },
  { id: 'attention-mqa', title: 'MQA Attention', subtitle: 'All query heads share one set of keys and values · RoPE', kind: 'attention', params: { mechanism: 'mqa', heads: 4, position: 'rope' }, category: 'Attention' },
  { id: 'attention-mla', title: 'MLA Attention', subtitle: 'A shared low-rank key/value bottleneck · RoPE', kind: 'attention', params: { mechanism: 'mla', heads: 4, position: 'rope' }, category: 'Attention' },
  { id: 'ffn-swiglu', title: 'SwiGLU FFN', subtitle: 'Feed-forward network with a SiLU gate', kind: 'swiglu', params: { activation: 'swiglu' }, category: 'Feed-forward networks' },
  { id: 'ffn-geglu', title: 'GeGLU FFN', subtitle: 'Feed-forward network with a GELU gate', kind: 'swiglu', params: { activation: 'geglu' }, category: 'Feed-forward networks' },
  { id: 'ffn-reglu', title: 'ReGLU FFN', subtitle: 'Feed-forward network with a ReLU gate', kind: 'swiglu', params: { activation: 'reglu' }, category: 'Feed-forward networks' },
  { id: 'ffn-gelu', title: 'GELU FFN', subtitle: 'Two projections with a smooth activation', kind: 'swiglu', params: { activation: 'gelu' }, category: 'Feed-forward networks' },
  { id: 'ffn-relu', title: 'ReLU FFN', subtitle: 'Two projections with a rectified activation', kind: 'swiglu', params: { activation: 'relu' }, category: 'Feed-forward networks' },
  { id: 'ffn-relu2', title: 'ReLU² FFN', subtitle: 'Two projections with squared ReLU', kind: 'swiglu', params: { activation: 'relu2' }, category: 'Feed-forward networks' },
  { id: 'ffn-silu', title: 'SiLU FFN', subtitle: 'Two projections with a SiLU activation', kind: 'swiglu', params: { activation: 'silu' }, category: 'Feed-forward networks' },
  { id: 'ffn-leaky-relu', title: 'Leaky ReLU FFN', subtitle: 'Keep a small slope for negative values', kind: 'swiglu', params: { activation: 'leaky_relu' }, category: 'Feed-forward networks' },
  { id: 'ffn-geglu-tanh', title: 'GeGLU FFN · tanh', subtitle: 'Gated FFN with the tanh GELU approximation', kind: 'swiglu', params: { activation: 'geglu_tanh' }, category: 'Feed-forward networks' },
  { id: 'norm-rms', title: 'RMSNorm', subtitle: 'Normalize the scale of each token vector', kind: 'rmsnorm', category: 'Normalization' },
  { id: 'norm-layer', title: 'LayerNorm', subtitle: 'Center and normalize each token vector', kind: 'layernorm', category: 'Normalization' },
  { id: 'position-sinusoidal', title: 'Sinusoidal Positions', subtitle: 'Add fixed position vectors after embedding', kind: 'position', params: { encoding: 'sinusoidal', base: 10000 }, category: 'Positions' },
  { id: 'position-learned', title: 'Learned Positions', subtitle: 'Add trainable position vectors after embedding', kind: 'position', params: { encoding: 'learned' }, category: 'Positions' },
  { id: 'attention-alibi', title: 'GQA + ALiBi', subtitle: 'Bias attention scores by token distance', kind: 'attention', params: { mechanism: 'gqa', heads: 4, kv_heads: 2, position: 'alibi' }, category: 'Positions' },
  { id: 'attention-no-position', title: 'GQA · no positions', subtitle: 'Attention without RoPE or distance bias', kind: 'attention', params: { mechanism: 'gqa', heads: 4, kv_heads: 2, position: 'none' }, category: 'Positions' },
  { id: 'residual-add', title: 'Residual Add', subtitle: 'Add a sublayer output to a bypass', kind: 'add', category: 'Residuals & blocks' },
  { id: 'decoder-block', title: 'Decoder Block × N', subtitle: 'Open, edit and repeat a group of layers', kind: 'repeat', params: { count: 2 }, category: 'Residuals & blocks' },
  { id: 'attention-qsa', title: 'QSA Sparse Attention', subtitle: 'Qwen4 indexer, compressed keys and a selection budget', kind: 'modern_attention', params: { family: 'qwen4', budget: 32, compression: 4, index_dim: 16 }, category: 'Sparse & hybrid attention' },
  { id: 'attention-qwen35', title: 'Qwen Gated Attention', subtitle: 'Qwen 3.5 attention with an output gate', kind: 'modern_attention', params: { family: 'qwen35' }, category: 'Sparse & hybrid attention' },
  { id: 'deltanet-qwen35', title: 'Gated DeltaNet', subtitle: 'Qwen 3.5 recurrent memory and causal convolution', kind: 'gated_deltanet', params: { family: 'qwen35' }, category: 'Sparse & hybrid attention' },
  { id: 'deltanet-qwen4', title: 'Gated DeltaNet · Qwen4', subtitle: 'Qwen4 recurrent mixer, separate Q/K and V heads', kind: 'gated_deltanet', params: { family: 'qwen4' }, category: 'Sparse & hybrid attention' },
  { id: 'attention-gemma-local', title: 'Gemma Local Attention', subtitle: 'Attend inside a sliding token window', kind: 'modern_attention', params: { family: 'gemma4', window: 128, rotary_fraction: 1 }, category: 'Sparse & hybrid attention' },
  { id: 'attention-gemma-global', title: 'Gemma Global Attention', subtitle: 'Attend to the full causal prefix', kind: 'modern_attention', params: { family: 'gemma4', window: 0, rotary_fraction: 1 }, category: 'Sparse & hybrid attention' },
  { id: 'attention-gemma-shared-kv', title: 'Shared-KV Attention', subtitle: 'Gemma 4 attention with a connected K/V source', kind: 'modern_attention', params: { family: 'gemma4', kv_shared: true, rotary_fraction: 1 }, category: 'Sparse & hybrid attention' },
  { id: 'attention-llama-rope', title: 'Llama RoPE Attention', subtitle: 'Llama 4 attention with full-head rotary positions', kind: 'modern_attention', params: { family: 'llama4', rotary_fraction: 1 }, category: 'Sparse & hybrid attention' },
  { id: 'attention-llama-nope', title: 'Llama NoPE Attention', subtitle: 'Llama 4 attention without rotary positions', kind: 'modern_attention', params: { family: 'llama4', position: 'none', rotary_fraction: 1 }, category: 'Sparse & hybrid attention' },
  { id: 'ple-table', title: 'Per-Layer Embeddings', subtitle: 'Gemma 4 features from token IDs and hidden states', kind: 'ple_embedding', category: 'Per-layer inputs' },
  { id: 'ple-injection', title: 'PLE Gated Injection', subtitle: 'Gate and inject the features for one decoder layer', kind: 'ple_apply', category: 'Per-layer inputs' },
  { id: 'ngram-embedding', title: 'N-gram Embedding', subtitle: 'Qwen4 hashed local context for residual streams', kind: 'ngram', category: 'Per-layer inputs' },
  { id: 'moe-qwen35', title: 'MoE · Qwen', subtitle: 'Routed feed-forward experts and a shared expert', kind: 'moe', params: { family: 'qwen35' }, category: 'Mixture of experts' },
  { id: 'moe-qwen4', title: 'MoE · Qwen4', subtitle: 'Qwen4 routed and shared feed-forward experts', kind: 'moe', params: { family: 'qwen4' }, category: 'Mixture of experts' },
  { id: 'moe-llama', title: 'MoE · Llama', subtitle: 'Llama 4 experts with top-1 routing', kind: 'moe', params: { family: 'llama4', top_k: 1 }, category: 'Mixture of experts' },
  { id: 'moe-gemma', title: 'MoE · Gemma', subtitle: 'Routed experts with a separate router input', kind: 'moe', params: { family: 'gemma4' }, category: 'Mixture of experts' },
  { id: 'norm-qwen', title: 'Qwen RMSNorm', subtitle: 'Unit-offset normalization for modern Qwen blocks', kind: 'qwen_norm', category: 'Modern normalization' },
  { id: 'norm-gemma4', title: 'Gemma 4 RMSNorm', subtitle: 'Gemma 4 learned-scale normalization', kind: 'gemma4_norm', category: 'Modern normalization' },
  { id: 'norm-gemma1', title: 'RMSNorm · unit offset', subtitle: 'Multiply normalized vectors by 1 + weight', kind: 'rmsnorm', params: { unit_offset: true }, category: 'Modern normalization' },
  { id: 'residual-expand', title: 'Expand Residual Streams', subtitle: 'Create parallel Qwen4 residual streams', kind: 'residual_expand', category: 'Gated residual streams' },
  { id: 'residual-read', title: 'Gated Residual Read', subtitle: 'Mix streams and expose the residual state', kind: 'gr_read', category: 'Gated residual streams' },
  { id: 'residual-write', title: 'Gated Residual Write', subtitle: 'Write a sublayer result into the saved streams', kind: 'gr_write', category: 'Gated residual streams' },
  { id: 'residual-combine', title: 'Combine Residual Streams', subtitle: 'Read parallel streams into one hidden vector', kind: 'gr_collapse', category: 'Gated residual streams' },
  { id: 'residual-scale', title: 'Residual Scale', subtitle: 'Multiply hidden states by a fixed factor', kind: 'scale', category: 'Gated residual streams' },
  { id: 'block-token-input', title: 'Token IDs Input', subtitle: 'Receive token IDs from the parent graph', kind: 'input_tokens', category: 'Block interfaces' },
  { id: 'block-kv-input', title: 'Shared KV Input', subtitle: 'Receive keys and values from an earlier layer', kind: 'input_kv', category: 'Block interfaces' },
  { id: 'block-ple-input', title: 'Per-Layer Inputs', subtitle: 'Receive packed PLE features from the parent graph', kind: 'input_ple', category: 'Block interfaces' },
  { id: 'block-kv-output', title: 'KV Output', subtitle: 'Pass this block’s keys and values to other layers', kind: 'output_kv', category: 'Block interfaces' },
]

export function getBrickPreset(id: string): BrickPreset | undefined {
  return BRICK_PRESETS.find(preset => preset.id === id)
}

const COLORS: Record<BrickGlyph, string> = { embedding: '#818cf8', attention: '#38bdf8', sparse: '#e879f9', memory: '#2dd4bf', ple: '#f472b6', ffn: '#fb923c', norm: '#facc15', residual: '#4ade80', repeat: '#f59e0b', position: '#a78bfa', head: '#fb7185', io: '#94a3b8', moe: '#c084fc' }
const familyName = (family: string) => ({ qwen35: 'Qwen 3.5', qwen4: 'Qwen4 preview', gemma4: 'Gemma 4', llama4: 'Llama 4' } as Record<string, string>)[family] || family
const activationName = (activation: string) => ({ swiglu: 'SwiGLU', geglu: 'GeGLU', geglu_tanh: 'GeGLU (tanh)', reglu: 'ReGLU', gelu: 'GELU', relu: 'ReLU', relu2: 'ReLU²', silu: 'SiLU', leaky_relu: 'Leaky ReLU' } as Record<string, string>)[activation] || activation

/** Describe the executable node settings, independently of palette defaults. */
export function describeBrick(node: AssemblyNode, config: ModelConfig): BrickDescription {
  const p = node.params ?? {}, width = Number(p.width ?? config.d_model)
  const describe = (title: string, subtitle: string, glyph: BrickGlyph): BrickDescription => ({ title, subtitle, glyph, color: COLORS[glyph] })
  switch (node.kind) {
    case 'tokens': return describe('Tokenizer / Input IDs', config.tokenizer_name, 'io')
    case 'embedding': return describe('Token Embedding', `${config.vocab_size.toLocaleString('en-US')} tokens → ${width} values${p.scale === 'none' ? '' : ' · ×√D'}`, 'embedding')
    case 'attention': {
      const mechanism = String(p.mechanism ?? 'gqa'), heads = Number(p.heads ?? 4)
      const kv = mechanism === 'mqa' ? 1 : mechanism === 'gqa' ? Number(p.kv_heads ?? 2) : heads
      const position = ({ rope: 'RoPE', alibi: 'ALiBi', none: 'no positions' } as Record<string, string>)[String(p.position ?? 'rope')]
      const context = Number(p.window ?? 0) ? `${p.window}-token window` : 'full causal'
      if (mechanism === 'mla') return describe('MLA Attention', `${heads} heads · latent ${p.latent ?? Math.max(1, Math.floor(width / 4))} · ${position} · ${context}`, 'attention')
      return describe(`${mechanism.toUpperCase()} Attention`, `${heads} Q / ${kv} KV · ${position} · ${context}`, 'attention')
    }
    case 'swiglu': {
      const activation = String(p.activation ?? 'swiglu'), gated = ['swiglu', 'geglu', 'geglu_tanh', 'reglu'].includes(activation)
      return describe(`${activationName(activation)} FFN`, `${width} → ${p.hidden ?? width * 4} → ${width} · ${gated ? 'gated' : 'two projections'}${p.bias ? ' · biases' : ''}`, 'ffn')
    }
    case 'rmsnorm': return describe(p.unit_offset ? 'RMSNorm · unit offset' : 'RMSNorm', `Normalize ${width} values${p.unit_offset ? ' · 1 + weight' : ''}`, 'norm')
    case 'layernorm': return describe('LayerNorm', `Center and normalize ${width} values`, 'norm')
    case 'position': return describe(p.encoding === 'learned' ? 'Learned Positions' : 'Sinusoidal Positions', `Add position vectors · width ${width}`, 'position')
    case 'add': return describe('Add', 'a + b · two matching tensors', 'residual')
    case 'repeat': return describe(node.label || 'Decoder Block', `${p.count ?? 1} independent ${Number(p.count ?? 1) === 1 ? 'copy' : 'copies'} · double-click to expand`, 'repeat')
    case 'head': return describe('LM Head', `${width} values → ${config.vocab_size.toLocaleString('en-US')} logits${config.tie_word_embeddings ? ' · tied weights' : ''}`, 'head')
    case 'modern_attention': {
      const family = String(p.family ?? 'qwen35'), shared = !!p.kv_shared, window = Number(p.window ?? 0)
      const heads = `${p.heads ?? 4} Q / ${p.kv_heads ?? 1} KV × ${p.head_dim ?? 16}`
      if (family === 'qwen4') return describe('QSA Sparse Attention', `${heads} · budget ${p.budget ?? 32} · compression ×${p.compression ?? 4}`, 'sparse')
      const title = shared ? 'Shared-KV Attention' : window ? family === 'llama4' ? 'Chunked Attention' : 'Local Attention' : family === 'qwen35' ? 'Gated Attention' : 'Global Attention'
      const position = p.position === 'none' ? 'NoPE' : 'RoPE'
      return describe(title, `${familyName(family)} · ${heads} · ${window ? `${window}-token ${family === 'llama4' ? 'chunks' : 'window'}` : position}${p.k_eq_v ? ' · K=V' : ''}`, 'attention')
    }
    case 'gated_deltanet': return describe('Gated DeltaNet', `${familyName(String(p.family ?? 'qwen35'))} · ${p.key_heads ?? 2} Q/K / ${p.value_heads ?? 4} V · conv ${p.conv_kernel ?? 4}`, 'memory')
    case 'moe': return describe('Mixture of Experts', `${familyName(String(p.family ?? 'qwen35'))} · ${p.experts ?? 8} experts · top-${p.top_k ?? 2}${p.family === 'gemma4' ? ' · separate dense branch' : ' + shared expert'}`, 'moe')
    case 'qwen_norm': return describe('Qwen RMSNorm', `Unit-offset normalization · width ${width}`, 'norm')
    case 'gemma4_norm': return describe('Gemma 4 RMSNorm', `${p.learned_scale === false ? 'No learned scale' : 'Learned scale'} · width ${width}`, 'norm')
    case 'ple_embedding': return describe('Per-Layer Embeddings', `Gemma 4 · ${p.layers ?? 5} layers × ${p.dim ?? 16} features`, 'ple')
    case 'ple_apply': return describe('PLE Gated Injection', `Layer ${Number(p.index ?? 0) + 1} · ${p.dim ?? 16} features → ${width} values`, 'ple')
    case 'ngram': return describe('N-gram Embedding', `Qwen4 preview · 2–${p.ngram_size ?? 3} grams · ${p.streams ?? 4} streams`, 'embedding')
    case 'residual_expand': return describe('Expand Residual Streams', `${width} values → ${p.streams ?? 4} parallel streams`, 'residual')
    case 'gr_read': return describe('Gated Residual Read', `Mix ${p.streams ?? 4} streams · expose write state`, 'residual')
    case 'gr_write': return describe('Gated Residual Write', `Write into ${p.streams ?? 4} saved streams`, 'residual')
    case 'gr_collapse': return describe('Combine Residual Streams', `${p.streams ?? 4} streams → ${width} values`, 'residual')
    case 'scale': return describe('Residual Scale', `hidden states × ${p.factor ?? 1}`, 'residual')
    case 'input_hidden': return describe('Block Input', 'Hidden states from the parent graph', 'io')
    case 'output_hidden': return describe('Block Output', 'Hidden states returned to the parent graph', 'io')
    case 'input_tokens': return describe('Token IDs Input', 'Token IDs from the parent graph', 'io')
    case 'input_kv': return describe('Shared KV Input', `Keys and values from another layer · width ${width}`, 'io')
    case 'output_kv': return describe('KV Output', 'Keys and values available to other layers', 'io')
    case 'input_ple': return describe('Per-Layer Inputs', `Packed PLE features · width ${width}`, 'ple')
  }
}
