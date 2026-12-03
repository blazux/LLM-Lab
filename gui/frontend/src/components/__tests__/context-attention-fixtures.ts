import type { ContextAttentionMetadata, ContextAttentionObservation, ContextResult } from '../../services/contextAttention'
import { sampledSession, samplingPreview } from './sampling-fixtures'

function context(prompt: string, pieces: string[]): ContextResult {
  const tokens = pieces.map((text, position) => ({ position, token_id: position + 70, text, piece: text }))
  const predictions = pieces.map((_text, position) => ({
    ...samplingPreview,
    position,
    decoded_prefix: pieces.slice(0, position + 1).join(''),
    candidates: [{ ...samplingPreview.candidates[0], token_id: position + 500, text: ` candidate-${position}`, base_probability: .5 + position * .1, logit: 2 + position }],
  }))
  return { prompt, tokens, predictions_by_position: predictions, next_token: predictions[predictions.length - 1], attention: {
    layer: 0, head: 0,
    query_positions: tokens.map(token => token.position), key_positions: tokens.map(token => token.position),
    matrix: tokens.map((_token, row) => tokens.map((_key, column) => column > row ? 0 : row === 1 && column === 0 ? 0 : column === row ? 1 : 0)),
    allowed: tokens.map((_token, row) => tokens.map((_key, column) => column <= row)),
  }, elapsed_seconds: .025 }
}
export const contextMetadata: ContextAttentionMetadata = {
  checkpoint: sampledSession.checkpoint, supported: true, unsupported_reason: null,
  layers: [{ index: 0, name: 'block.0.attention', heads: 2, kv_heads: 1, mechanism: 'GQA' }, { index: 1, name: 'block.1.attention', heads: 2, kv_heads: 1, mechanism: 'GQA' }],
  max_observation_tokens: 128,
}
export const contextObservation: ContextAttentionObservation = {
  observation_id: 'observation-a', checkpoint: sampledSession.checkpoint, device: 'cuda', layer: 0, head: 0,
  protocol: { attention_path: 'explicit_math', scope: 'One recorded attention head, full-model predictions.' },
  created_at: '2026-11-20T10:00:00Z', comparison: { same_checkpoint: true },
  contexts: { a: context('Ada finds a', ['Ada', ' finds', ' a']), b: context('Ada finds a red', ['Ada', ' finds', ' a', ' red']) },
}
