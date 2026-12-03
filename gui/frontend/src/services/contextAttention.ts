import axios from 'axios'
import type { LearningDevice } from './learning'
import type { SamplingCandidate, SamplingCheckpoint } from './sampling'

export const CONTEXT_ATTENTION_EXPERIMENT_ID = 'context-attention'
const BASE = '/api/context-attention'
export interface ContextAttentionRecipe {
  format: 'llm-lab-learning'
  version: 1
  experiment_id: typeof CONTEXT_ATTENTION_EXPERIMENT_ID
  prompt_a: string
  prompt_b: string
  layer: number
  head: number
}
export interface ContextAttentionDescriptor {
  id: typeof CONTEXT_ATTENTION_EXPERIMENT_ID
  default_prompt_a: string
  default_prompt_b: string
  max_observation_tokens: number
}
export interface AttentionLayer { index: number; name: string; heads: number; kv_heads: number; mechanism: string }
export interface ContextAttentionMetadata {
  checkpoint: SamplingCheckpoint
  supported: boolean
  unsupported_reason: string | null
  layers: AttentionLayer[]
  max_observation_tokens: number
}
export interface ContextToken { position: number; token_id: number; text: string; piece: string }
export interface ContextPrediction {
  position: number
  decoded_prefix: string
  candidates: SamplingCandidate[]
  vocabulary_size: number
  shown_candidates: number
  remaining_probability_mass: { base?: number; temperature?: number; final?: number }
}
export interface ContextResult {
  prompt: string
  tokens: ContextToken[]
  next_token: {
    candidates: SamplingCandidate[]
    vocabulary_size: number
    shown_candidates: number
    remaining_probability_mass: number | { base?: number; final?: number }
  }
  predictions_by_position: ContextPrediction[]
  attention: { layer: number; head: number; matrix: number[][]; allowed: boolean[][]; query_positions: number[]; key_positions: number[] }
  embeddings?: { dimension: number; positions: { position: number; token_id: number; l2_norm: number; first_components: number[] }[] }
  elapsed_seconds: number
}
export interface ContextAttentionObservation {
  observation_id: string
  checkpoint: SamplingCheckpoint & { device?: string; device_name?: string; dtype?: string }
  device?: LearningDevice
  layer: number
  head: number
  protocol: { attention_path: string; scope?: string; [key: string]: unknown }
  created_at: string
  contexts: { a: ContextResult; b: ContextResult }
  comparison: Record<string, unknown>
}
export interface ContextAttentionSummary {
  observation_id: string
  checkpoint: Pick<SamplingCheckpoint, 'id' | 'run_id' | 'name'>
  layer: number
  head: number
  created_at: string
  prompt_a?: string
  prompt_b?: string
}
export function parseContextAttentionRecipe(source: string): ContextAttentionRecipe {
  let parsed: unknown
  try { parsed = JSON.parse(source.replace(/^\uFEFF/, '')) } catch { throw new Error('The recipe must contain valid JSON.') }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('This is not an LLM-Lab context and attention recipe.')
  const value = parsed as Record<string, unknown>
  const keys = ['format', 'version', 'experiment_id', 'prompt_a', 'prompt_b', 'layer', 'head']
  if (Object.keys(value).some(key => !keys.includes(key)) || value.format !== 'llm-lab-learning' || value.version !== 1 || value.experiment_id !== CONTEXT_ATTENTION_EXPERIMENT_ID) throw new Error('Use a version 1 context and attention recipe from Understanding AI.')
  for (const field of ['prompt_a', 'prompt_b']) if (typeof value[field] !== 'string' || !(value[field] as string).trim() || (value[field] as string).length > 2000) throw new Error('Each recipe prompt must contain 1–2000 characters.')
  for (const field of ['layer', 'head']) if (!Number.isInteger(value[field]) || Number(value[field]) < 0 || Number(value[field]) > 1023) throw new Error('Layer and head must be non-negative integers below 1024.')
  return value as unknown as ContextAttentionRecipe
}
export async function getContextAttentionDescriptor(): Promise<ContextAttentionDescriptor> { return (await axios.get(`${BASE}/descriptor`)).data }
export async function getContextAttentionMetadata(checkpoint: string, device: LearningDevice): Promise<ContextAttentionMetadata> { return (await axios.get(`${BASE}/checkpoints/${encodeURIComponent(checkpoint)}`, { params: { device } })).data }
export async function listContextAttentionObservations(): Promise<ContextAttentionSummary[]> { return (await axios.get(`${BASE}/observations`)).data.observations }
export async function getContextAttentionObservation(id: string): Promise<ContextAttentionObservation> { return (await axios.get(`${BASE}/observations/${encodeURIComponent(id)}`)).data }
export async function deleteContextAttentionObservation(id: string): Promise<void> { await axios.delete(`${BASE}/observations/${encodeURIComponent(id)}`) }
export async function createContextAttentionObservation(value: { checkpoint_id: string; prompt_a: string; prompt_b: string; layer: number; head: number; device: LearningDevice }): Promise<ContextAttentionObservation> { return (await axios.post(`${BASE}/observations`, value)).data }
