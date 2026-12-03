import type { SamplingCandidate, SamplingCheckpoint, SamplingComparison, SamplingPreview, SamplingSession, SamplingSettings, SamplingStep } from '../../services/sampling'

export const samplingSettings: SamplingSettings = { temperature: 1, top_k: 4, top_p: .7 }
export const samplingCheckpoint: SamplingCheckpoint = { id: 'checkpoint-1', run_id: 'trained-run', name: 'final_model.pt', size_mb: .4, modified: 1,
  sha256: 'c'.repeat(64), weights_sha256: 'w'.repeat(64), tokenizer_sha256: 't'.repeat(64), step: 120, context_length: 64, vocabulary_size: 512 }
export const samplingCandidates: SamplingCandidate[] = [
  { token_id: 10, text: ' fox', logit: Math.log(.4), base_probability: .4, temperature_probability: .4, top_k_probability: .4/.95, probability: 4/7, retained: true, removed_by: null },
  { token_id: 20, text: ' runs', logit: Math.log(.3), base_probability: .3, temperature_probability: .3, top_k_probability: .3/.95, probability: 3/7, retained: true, removed_by: null },
  { token_id: 30, text: '.', logit: Math.log(.15), base_probability: .15, temperature_probability: .15, top_k_probability: .15/.95, probability: 0, retained: false, removed_by: 'top_p' },
  { token_id: 40, text: '\n', logit: Math.log(.1), base_probability: .1, temperature_probability: .1, top_k_probability: .1/.95, probability: 0, retained: false, removed_by: 'top_p' },
  { token_id: 50, text: '[EOS]', logit: Math.log(.05), base_probability: .05, temperature_probability: .05, top_k_probability: 0, probability: 0, retained: false, removed_by: 'top_k' },
]
export const samplingPreview: SamplingPreview = { position: 2, settings: samplingSettings, candidates: samplingCandidates,
  vocabulary_size: 512, retained_count: 2, shown_candidates: 5, remaining_probability_mass: { base: 0, temperature: 0, final: 0 } }
export const samplingStep: SamplingStep = { ...samplingPreview, chosen: { token_id: 10, text: ' fox', base_probability: .4, probability: 4/7 }, elapsed_seconds: .01 }
export const readySamplingSession: SamplingSession = { session_id: 'session-a', checkpoint: samplingCheckpoint, prompt: 'Ada finds', prompt_token_ids: [2, 3],
  generated_token_ids: [], continuation: '', seed: 42, max_new_tokens: 32, device: 'cuda', status: 'ready', stop_reason: null,
  steps: [], created_at: '2026-11-19T12:00:00Z', updated_at: '2026-11-19T12:00:00Z' }
export const sampledSession: SamplingSession = { ...readySamplingSession, generated_token_ids: [10], continuation: ' fox', steps: [samplingStep], updated_at: '2026-11-19T12:00:01Z' }
export const secondSamplingSession: SamplingSession = { ...sampledSession, session_id: 'session-b', generated_token_ids: [20], continuation: ' runs',
  steps: [{ ...samplingStep, settings: { temperature: 1.4, top_k: 4, top_p: .7 }, chosen: { token_id: 20, text: ' runs', base_probability: .3, probability: 3/7 } }] }
export const samplingComparison: SamplingComparison = { session_a: sampledSession, session_b: secondSamplingSession,
  comparability: { comparable: true, checks: [{ id: 'checkpoint', label: 'Checkpoint weights', match: true }], warnings: [] },
  settings_differences: [{ field: 'step[0].temperature', a: 1, b: 1.4 }] }
