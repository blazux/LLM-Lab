import axios from 'axios'
import { readLocale } from '../context/LocaleContext'
import { localizeError } from '../utils/error-messages'

export type EducationKind = 'input' | 'linear' | 'activation' | 'dropout'
export interface EducationNode { id: string; kind: EducationKind; params: Record<string, string | number | boolean>; position?: { x: number; y: number } }
export interface EducationGraph { nodes: EducationNode[]; edges: { source: string; target: string }[] }
export interface PersonalSample { inputs: number[]; label: number; split?: 'train' | 'validation' | 'test' }
export interface EducationProject {
  id?: string; revision?: number; chapter_id: string; name: string; graph: EducationGraph;
  curriculum_version?: string;
  task: Record<string, unknown> & { personal_samples?: PersonalSample[] };
  training: Record<string, unknown>; updated_at?: string;
}
export interface EducationEvent { type: string; artifact?: string; [key: string]: any }
export interface EducationRun {
  id: string; status: string; created_at?: string; project_id?: string;
  chapter_id?: string; family?: 'classification' | 'language';
  request?: { graph: EducationGraph; task: Record<string, unknown>; training: Record<string, unknown>; resume_run_id?: string };
  events: EducationEvent[]; result?: Record<string, any>;
  error?: { message: string; node_id?: string; code?: string } | string;
}
const BASE = '/api/education'
export async function listEducationProjects(): Promise<EducationProject[]> { return (await axios.get(`${BASE}/projects`)).data.projects }
export async function saveEducationProject(project: EducationProject): Promise<EducationProject> {
  return project.id
    ? (await axios.put(`${BASE}/projects/${encodeURIComponent(project.id)}`, { ...project, expected_revision: project.revision })).data
    : (await axios.post(`${BASE}/projects`, project)).data
}
export async function listEducationRuns(projectId?: string,chapterId?:string): Promise<EducationRun[]> { return (await axios.get(`${BASE}/runs`, { params: { ...(projectId?{project_id:projectId}:{}),...(chapterId?{chapter_id:chapterId}:{}) } })).data.runs }
export async function getEducationRun(id: string): Promise<EducationRun> { return (await axios.get(`${BASE}/runs/${encodeURIComponent(id)}`)).data }
export async function getEducationComparison(runA:string,runB:string):Promise<Record<string,any>> {
  return (await axios.get(`${BASE}/comparisons`,{params:{run_a:runA,run_b:runB}})).data
}
export async function getEducationProject(id: string): Promise<EducationProject> { return (await axios.get(`${BASE}/projects/${encodeURIComponent(id)}`)).data }
export async function startEducationRun(project: EducationProject, resumeRunId?: string): Promise<EducationRun> {
  return (await axios.post(`${BASE}/runs`, { project_id: project.id, graph: project.graph, task: project.task, training: project.training, ...(resumeRunId ? { resume_run_id: resumeRunId } : {}) })).data
}
export async function stopEducationRun(id: string): Promise<{ id: string; status: string }> { return (await axios.post(`${BASE}/runs/${encodeURIComponent(id)}/stop`)).data }
export async function predictEducationRun(id: string, inputs: number[][]): Promise<Record<string, any>> { return (await axios.post(`${BASE}/runs/${encodeURIComponent(id)}/predict`, { inputs })).data }
export async function inspectEducationNeuron(id:string, options:{inputs:number[];node_id:string;neuron_index:number;input_start?:number;input_count?:number}):Promise<Record<string,any>> {
  return (await axios.post(`${BASE}/runs/${encodeURIComponent(id)}/inspect-neuron`,options)).data
}
export async function getEducationArtifact(id: string, name: string): Promise<Record<string, any>> { return (await axios.get(`${BASE}/runs/${encodeURIComponent(id)}/artifacts/${encodeURIComponent(name)}`)).data }
export function educationExportUrl(id: string): string { return `${BASE}/runs/${encodeURIComponent(id)}/export` }
export function educationLogUrl(id: string): string { return `${BASE}/runs/${encodeURIComponent(id)}/log` }
export async function previewEducationDataset(task: Record<string, unknown>, seed: number): Promise<Record<string, any>> { return (await axios.post(`${BASE}/dataset-preview`, { task, seed })).data }
export interface DatasetExampleQuery { offset: number; limit: number; split?: string; label?: number }
export interface DatasetExamplePage { examples: Record<string, any>[]; offset: number; limit: number; total: number; next_offset?: number|null; fingerprint?:string; image?:{width:number;height:number;pixel_max:number}; class_labels?:string[] }
export async function educationDatasetExamples(task:Record<string,unknown>,seed:number,page:DatasetExampleQuery):Promise<DatasetExamplePage> { return (await axios.post(`${BASE}/dataset-examples`,{task,seed,...page})).data }
export function educationError(error: any): string {
  const detail = error?.response?.data?.detail
  if (typeof detail === 'string') return localizeError(detail, readLocale())
  if (Array.isArray(detail)) return localizeError(detail.map(item => `${item.loc?.join('.')}: ${item.msg}`).join('\n'), readLocale())
  return localizeError(detail?.message || error?.message || String(error), readLocale())
}

export type LanguageKind = 'tokens' | 'one_hot' | 'embedding' | 'positions' | 'flatten' | 'last_token' | 'linear' | 'activation' | 'dropout' | 'layer_norm' | 'rms_norm' | 'add' | 'multiply' | 'rope' | 'repeat_kv' | 'split_heads' | 'merge_heads' | 'attention_scores' | 'causal_mask' | 'softmax' | 'attention_mix' | 'router' | 'top_k' | 'expert_bank' | 'expert_mix' | 'causal_conv' | 'delta_rule' | 'latent_expand' | 'ngram_lookup' | 'block_indexer' | 'selected_attention' | 'mtp'
export type PostTrainingStage = 'sft' | 'lora' | 'qlora' | 'dpo' | 'grpo' | 'distillation'
export interface ConversationMessage { role: 'system' | 'user' | 'assistant'; content: string }
export interface ConversationExample { messages: ConversationMessage[]; split?: 'train' | 'validation' | 'test' }
export interface PreferenceExample { prompt: string; chosen: string; rejected: string; split?: 'train' | 'validation' | 'test' }
export interface ArithmeticExample { prompt: string; answer: string; split?: 'train' | 'validation' | 'test' }
export interface LanguageNode { id: string; kind: LanguageKind; params: Record<string, string | number | boolean>; position?: { x: number; y: number } }
export interface LanguageGraph { nodes: LanguageNode[]; edges: { source: string; target: string; targetHandle?: string }[] }
export interface LanguageProject extends Omit<EducationProject, 'graph'> { graph: LanguageGraph }
export interface LanguageRun extends Omit<EducationRun, 'request'> {
  request?: { graph: LanguageGraph; task: Record<string, any>; training: Record<string, any>; resume_run_id?: string }
  metric_definition?: string;
}
export async function listLanguageProjects(): Promise<LanguageProject[]> { return (await axios.get(`${BASE}/projects`)).data.projects }
export async function saveLanguageProject(project: LanguageProject): Promise<LanguageProject> {
  return project.id
    ? (await axios.put(`${BASE}/projects/${encodeURIComponent(project.id)}`, { ...project, expected_revision: project.revision })).data
    : (await axios.post(`${BASE}/projects`, project)).data
}
export async function listLanguageRuns(id?: string,chapterId?:string): Promise<LanguageRun[]> { return ((await axios.get(`${BASE}/runs`, { params: { ...(id?{project_id:id}:{}),...(chapterId?{chapter_id:chapterId}:{}) } })).data.runs || []).map((run:LanguageRun)=>({...run,events:Array.isArray(run.events)?run.events:[]})) }
export async function getLanguageRun(id: string): Promise<LanguageRun> { return (await axios.get(`${BASE}/runs/${encodeURIComponent(id)}`)).data }
export async function startLanguageRun(project: LanguageProject, resumeRunId?: string, resumeCheckpoint?: string): Promise<LanguageRun> {
  return (await axios.post(`${BASE}/runs`, { project_id: project.id, graph: project.graph, task: project.task, training: project.training, ...(resumeRunId ? { resume_run_id: resumeRunId } : {}), ...(resumeCheckpoint ? { resume_checkpoint: resumeCheckpoint } : {}) })).data
}
export interface LanguageRuntimeOptions {
  checkpoint?: 'initial' | 'final';
  prompt_mode?: 'raw' | 'assistant'; use_cache?: boolean; precision?: 'float32' | 'bfloat16' | 'float16'; quantization?: 'none' | 'dynamic_int8';
  attention_backend?: 'manual' | 'sdpa'; padding_protocol?: 'fixed_left_padding' | 'compact_causal'; device?: 'cpu' | 'cuda';
}
export interface LanguageGenerationOptions extends LanguageRuntimeOptions { prompt: string; max_new_tokens: number; temperature: number; seed: number; top_k?: number; top_p?: number }
export interface LanguageInspectionOptions extends LanguageRuntimeOptions { temperature?:number; top_k?:number; top_p?:number }
export interface LanguageProfileOptions {
  prompt_mode?: LanguageRuntimeOptions['prompt_mode'];
  prompt: string; max_new_tokens: number; seed: number; temperature?: number; repetitions?: number;
  padding_protocol?: LanguageRuntimeOptions['padding_protocol'];
  device?: LanguageRuntimeOptions['device'];
  scenarios?: { name?: string; options: LanguageRuntimeOptions }[];
}
export async function generateEducationLanguage(id: string, options: LanguageGenerationOptions): Promise<Record<string, any>> {
  return (await axios.post(`${BASE}/runs/${encodeURIComponent(id)}/generate`, options)).data
}
export async function inspectEducationLanguage(id: string, prompt: string, options?: LanguageInspectionOptions): Promise<Record<string, any>> {
  return (await axios.post(`${BASE}/runs/${encodeURIComponent(id)}/inspect`, { prompt, ...options })).data
}
export async function previewLanguageDataset(task: Record<string, unknown>, seed: number, baseRunId?: string): Promise<Record<string, any>> {
  return (await axios.post(`${BASE}/dataset-preview`, { task, seed, family: 'language', ...(baseRunId ? { base_run_id: baseRunId } : {}) })).data
}
export interface SpeculationOptions { draft_run_id: string; prompt: string; max_new_tokens: number; draft_tokens: number; seed: number; device?: 'cpu' | 'cuda' }
export async function speculateEducationLanguage(targetRunId: string, options: SpeculationOptions): Promise<Record<string, any>> {
  return (await axios.post(`${BASE}/runs/${encodeURIComponent(targetRunId)}/speculate`, options)).data
}
export async function compareEducationLanguage(runA: string, runB: string): Promise<Record<string, any>> {
  return (await axios.post(`${BASE}/comparisons`, { run_a: runA, run_b: runB })).data
}
export const compareEducationRuns = compareEducationLanguage
export async function verifyEducationResume(runA: string, runB: string): Promise<Record<string, any>> {
  return (await axios.post(`${BASE}/verifications`, {kind:'resume_equivalence',run_a:runA,run_b:runB})).data
}
export async function profileEducationLanguage(id: string, options: LanguageProfileOptions): Promise<Record<string, any>> {
  return (await axios.post(`${BASE}/runs/${encodeURIComponent(id)}/profile`, options)).data
}
