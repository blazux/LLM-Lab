import axios from 'axios'
import type { LearningDevice } from './learning'

export const SAMPLING_EXPERIMENT_ID = 'sampling'
const BASE = '/api/sampling'

export interface SamplingSettings { temperature: number; top_k: number; top_p: number }
export interface SamplingCheckpointChoice { id: string; run_id: string; name: string; size_mb: number; modified: number }
export interface SamplingCheckpoint extends SamplingCheckpointChoice {
  sha256: string
  weights_sha256: string
  tokenizer_sha256: string
  step: number
  context_length: number
  vocabulary_size: number
}
export interface SamplingCandidate {
  token_id: number
  text: string
  logit: number
  base_probability: number
  temperature_probability: number
  top_k_probability: number
  probability: number
  retained: boolean
  removed_by: null | 'top_k' | 'top_p' | 'temperature'
}
export interface SamplingPreview {
  position: number
  settings: SamplingSettings
  candidates: SamplingCandidate[]
  vocabulary_size: number
  retained_count: number
  shown_candidates: number
  remaining_probability_mass: { base: number; temperature: number; final: number }
}
export interface SamplingStep extends SamplingPreview {
  chosen: { token_id: number; text: string; base_probability: number; probability: number }
  elapsed_seconds: number
}
export type SamplingStopReason = 'eos' | 'context_limit' | 'token_budget'
export interface SamplingSession {
  session_id: string
  checkpoint: SamplingCheckpoint
  prompt: string
  prompt_token_ids: number[]
  generated_token_ids: number[]
  continuation: string
  seed: number
  max_new_tokens: number
  device: LearningDevice
  status: 'ready' | 'completed'
  stop_reason: SamplingStopReason | null
  steps: SamplingStep[]
  created_at: string
  updated_at: string
}
export type SamplingSessionSummary = Pick<SamplingSession, 'session_id' | 'prompt' | 'seed' | 'status' | 'stop_reason' | 'created_at' | 'updated_at'> & {
  checkpoint: Pick<SamplingCheckpoint, 'id' | 'run_id' | 'name'>
}
export interface SamplingDescriptor {
  id: typeof SAMPLING_EXPERIMENT_ID
  default_settings: SamplingSettings
  [key: string]: unknown
}
export interface SamplingPreset extends SamplingSettings {
  format: 'llm-lab-learning'
  version: 1
  experiment_id: typeof SAMPLING_EXPERIMENT_ID
  seed: number
  prompt: string
  max_new_tokens: number
}
export function parseSamplingPreset(source: string): SamplingPreset {
  let parsed: unknown
  try { parsed = JSON.parse(source.replace(/^\uFEFF/, '')) } catch { throw new Error('The recipe must contain valid JSON.') }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('This is not an LLM-Lab sampling recipe.')
  const data = parsed as Record<string, unknown>
  const fields = ['format', 'version', 'experiment_id', 'seed', 'prompt', 'max_new_tokens', 'temperature', 'top_k', 'top_p']
  if (Object.keys(data).some(key => !fields.includes(key)) || data.format !== 'llm-lab-learning' || data.version !== 1 || data.experiment_id !== SAMPLING_EXPERIMENT_ID) throw new Error('Use a version 1 sampling recipe from Understanding AI.')
  if (typeof data.prompt !== 'string' || !data.prompt.trim() || data.prompt.length > 2000) throw new Error('The recipe prompt must contain 1–2000 characters.')
  if (!Number.isInteger(data.seed) || Number(data.seed) < 0 || Number(data.seed) > 2147483647) throw new Error('The recipe seed must be an integer from 0 to 2147483647.')
  if (!Number.isInteger(data.max_new_tokens) || Number(data.max_new_tokens) < 1 || Number(data.max_new_tokens) > 64) throw new Error('Choose a generation budget from 1 to 64 tokens.')
  if (!validSamplingSettings(data as unknown as SamplingSettings)) throw new Error('Sampling settings are outside the supported ranges.')
  return data as unknown as SamplingPreset
}
export function validSamplingSettings(value: SamplingSettings) {
  return typeof value.temperature === 'number' && Number.isFinite(value.temperature) && value.temperature >= 0 && value.temperature <= 3
    && Number.isInteger(value.top_k) && value.top_k >= 0 && value.top_k <= 512
    && typeof value.top_p === 'number' && Number.isFinite(value.top_p) && value.top_p >= .01 && value.top_p <= 1
}
export interface SamplingComparison {
  session_a: SamplingSession
  session_b: SamplingSession
  comparability: {
    comparable: boolean
    checks: { id: string; label: string; match: boolean | null; detail?: string }[]
    warnings: string[]
  }
  settings_differences: { field: string; a: unknown; b: unknown }[]
}

export async function getSamplingDescriptor(): Promise<SamplingDescriptor> {
  return (await axios.get(`${BASE}/descriptor`)).data
}
export async function getSamplingCheckpoints(): Promise<{ checkpoints: SamplingCheckpointChoice[]; available_devices: LearningDevice[]; default_device: LearningDevice }> {
  return (await axios.get(`${BASE}/checkpoints`)).data
}
export async function listSamplingSessions(): Promise<SamplingSessionSummary[]> {
  return (await axios.get(`${BASE}/sessions`)).data.sessions
}
export async function deleteSamplingSession(id: string): Promise<void> {
  await axios.delete(`${BASE}/sessions/${encodeURIComponent(id)}`)
}
export async function getSamplingSession(id: string): Promise<SamplingSession> {
  return (await axios.get(`${BASE}/sessions/${encodeURIComponent(id)}`)).data
}
export async function createSamplingSession(settings: { checkpoint_id: string; prompt: string; seed: number; max_new_tokens: number; device: LearningDevice }): Promise<SamplingSession> {
  return (await axios.post(`${BASE}/sessions`, settings)).data
}
export async function previewSamplingSession(id: string, settings: SamplingSettings): Promise<SamplingPreview> {
  return (await axios.post(`${BASE}/sessions/${encodeURIComponent(id)}/preview`, settings)).data
}
export async function stepSamplingSession(id: string, settings: SamplingSettings): Promise<SamplingSession> {
  return (await axios.post(`${BASE}/sessions/${encodeURIComponent(id)}/step`, settings)).data
}
export async function generateSamplingSession(id: string, settings: SamplingSettings & { max_new_tokens?: number }): Promise<SamplingSession> {
  return (await axios.post(`${BASE}/sessions/${encodeURIComponent(id)}/generate`, settings)).data
}
export async function compareSamplingSessions(first: string, second: string): Promise<SamplingComparison> {
  return (await axios.get(`${BASE}/comparisons`, { params: { session_a: first, session_b: second } })).data
}
