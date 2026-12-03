import { describe, expect, it } from 'vitest'
import { BRICK_CATEGORIES, BRICK_PRESETS, describeBrick, getBrickPreset } from '../workshop-bricks'
import modernCatalog from '../modern-bricks.json'
import { defaultTransformerConfig, type AssemblyNode } from '../../types'

const config = defaultTransformerConfig()
const node = (kind: AssemblyNode['kind'], params?: AssemblyNode['params']): AssemblyNode => ({ id: 'test-node', kind, params })
const modern = modernCatalog as Record<string, { params: Record<string, { type: string; default: string | number | boolean; min?: number; max?: number; options?: string[] }> }>

describe('Executable brick presets', () => {
  it('uses unique stable IDs and existing categories and does not invent standalone rotary operations', () => {
    expect(new Set(BRICK_PRESETS.map(item => item.id)).size).toBe(BRICK_PRESETS.length)
    for (const item of BRICK_PRESETS) expect(BRICK_CATEGORIES.some(category => category.title === item.category)).toBe(true)
    expect(getBrickPreset('attention-mqa')).toMatchObject({ kind: 'attention', params: { mechanism: 'mqa', position: 'rope' } })
    expect(getBrickPreset('position-learned')).toMatchObject({ kind: 'position', params: { encoding: 'learned' } })
    expect(getBrickPreset('unknown-preset')).toBeUndefined()
    expect(BRICK_PRESETS.some(item => ['rope', 'yarn', 'alibi'].includes(item.kind))).toBe(false)
    for (const id of ['attention-mha', 'attention-mqa', 'attention-mla']) expect(getBrickPreset(id)?.params).not.toHaveProperty('kv_heads')
  })

  it('maps modern presets only to supported parameter names and values', () => {
    for (const preset of BRICK_PRESETS) {
      const catalog = modern[preset.kind]
      if (!catalog) continue
      for (const [key, value] of Object.entries(preset.params ?? {})) {
        const field = catalog.params[key]
        expect(field, `${preset.id}: unknown parameter ${key}`).toBeTruthy()
        if (field.type === 'select') expect(field.options).toContain(value)
        else if (field.type === 'boolean') expect(typeof value).toBe('boolean')
        else { expect(typeof value).toBe('number'); expect(Number(value)).toBeGreaterThanOrEqual(field.min!); expect(Number(value)).toBeLessThanOrEqual(field.max!) }
      }
      const p = { ...Object.fromEntries(Object.entries(catalog.params).map(([key, field]) => [key, field.default])), ...preset.params }
      if (preset.kind === 'modern_attention') {
        expect(Number(p.heads) % Number(p.kv_heads)).toBe(0)
        expect(Number(p.head_dim) * Number(p.rotary_fraction) % 2).toBe(0)
        if (p.family === 'llama4') expect(p.rotary_fraction).toBe(1)
        if (p.family === 'qwen4') { expect(Number(p.budget)).toBeGreaterThanOrEqual(Number(p.compression)); expect(Number(p.index_dim)).toBeGreaterThanOrEqual(Number(p.head_dim) * Number(p.rotary_fraction)) }
      }
      if (preset.kind === 'gated_deltanet') expect(Number(p.value_heads) % Number(p.key_heads)).toBe(0)
    }
  })
})

describe('Actual node descriptions', () => {
  it('uses the node’s mechanism, position and dimensions instead of global config or a stale label', () => {
    const described = describeBrick({ ...node('attention', { mechanism: 'mqa', heads: 8, position: 'alibi', window: 96 }), label: 'GQA' }, { ...config, attention_type: 'mha' })
    expect(described.title).toBe('MQA Attention')
    expect(described.subtitle).toBe('8 Q / 1 KV · ALiBi · 96-token window')
    expect(described.glyph).toBe('attention')
    const mla = describeBrick(node('attention', { mechanism: 'mla', latent: 24 }), config)
    expect(mla.title).toBe('MLA Attention')
    expect(mla.subtitle).toContain('latent 24')
    expect(mla.subtitle).not.toContain('KV')
  })

  it('shows the selected activation and distinguishes gated networks from ordinary FFNs', () => {
    expect(describeBrick(node('swiglu', { activation: 'geglu', hidden: 192 }), { ...config, d_model: 64 })).toMatchObject({ title: 'GeGLU FFN', subtitle: '64 → 192 → 64 · gated', glyph: 'ffn' })
    expect(describeBrick(node('swiglu', { activation: 'relu', width: 32 }), config)).toMatchObject({ title: 'ReLU FFN', subtitle: '32 → 128 → 32 · two projections' })
  })

  it('recognizes sparse selection, recurrence, PLE and independent n-gram embeddings', () => {
    expect(describeBrick(node('modern_attention', { family: 'qwen4', budget: 64, compression: 8 }), config)).toMatchObject({ title: 'QSA Sparse Attention', glyph: 'sparse' })
    expect(describeBrick(node('modern_attention', { family: 'qwen4', budget: 64, compression: 8 }), config).subtitle).toContain('budget 64 · compression ×8')
    expect(describeBrick(node('gated_deltanet', { family: 'qwen4', key_heads: 2, value_heads: 6 }), config)).toMatchObject({ title: 'Gated DeltaNet', glyph: 'memory' })
    expect(describeBrick(node('ple_apply', { index: 3, dim: 12 }), config).subtitle).toContain('Layer 4 · 12 features')
    expect(describeBrick(node('ple_embedding', { layers: 8, dim: 12 }), config).subtitle).toBe('Gemma 4 · 8 layers × 12 features')
    expect(describeBrick(node('ngram'), config).title).toBe('N-gram Embedding')
    expect(describeBrick(node('modern_attention', { family: 'gemma4', kv_shared: true }), config).title).toBe('Shared-KV Attention')
  })

  it('describes every preset and preserves the layer label on an expandable block', () => {
    for (const preset of BRICK_PRESETS) {
      const described = describeBrick(node(preset.kind, preset.params), config)
      expect(described.title).toBeTruthy(); expect(described.subtitle).toBeTruthy(); expect(described.color).toMatch(/^#[a-f0-9]{6}$/)
    }
    expect(describeBrick({ ...node('repeat', { count: 1 }), label: 'Layer 3 · QSA' }, config)).toMatchObject({ title: 'Layer 3 · QSA', subtitle: '1 independent copy · double-click to expand' })
    expect(describeBrick(node('tokens'), config).subtitle).toBe(config.tokenizer_name)
  })
})
