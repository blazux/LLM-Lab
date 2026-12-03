import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import RunStep from '../steps/RunStep'
import { ProjectProvider, useProjects } from '../../context/ProjectContext'
import { defaultTrainingConfig, defaultTransformerConfig, type Project, type TrainingStatus } from '../../types'
import { projectSettingsFromImportedRun } from '../../utils/importedRun'
import * as api from '../../services/api'
import { getProjectTestStore } from '../../test-setup'
const projectTestStore = getProjectTestStore()

vi.mock('../MetricsPanel', () => ({ default: () => <div>Saved metrics</div> }))
vi.mock('../../services/api', async original => ({ ...await original<typeof api>(), getTrainingStatus: vi.fn(), listRuns: vi.fn(), getRun: vi.fn(), listCheckpoints: vi.fn(), importRun: vi.fn(), startPretraining: vi.fn(), createMetricsStream: vi.fn(() => ({ close: vi.fn() })) }))
const initialProject: Project = {
  id: 'import-project', name: 'Training project', type: 'pretrain', currentStep: 3,
  createdAt: '2026-11-20T00:00:00Z', updatedAt: '2026-11-20T00:00:00Z',
  modelConfig: defaultTransformerConfig(), trainingConfig: { ...defaultTrainingConfig(), optimizer: 'lion', output_dir: '/app/data/my-next-experiment' },
}
const assembly = {
  version: 2,
  nodes: [{ id: 'tokens', kind: 'tokens' }, { id: 'embedding', kind: 'embedding', params: { width: 1024 } },
    { id: 'block', kind: 'repeat', params: { count: 12 }, body: { version: 2, nodes: [{ id: 'input', kind: 'input_hidden' }, { id: 'attn', kind: 'attention', params: { mechanism: 'gqa', heads: 16, kv_heads: 4, qk_norm: true, gate: true } }, { id: 'output', kind: 'output_hidden' }], edges: [{ id: 'inside', source: 'input', target: 'attn', targetHandle: 'hidden' }] } }, { id: 'head', kind: 'head' }],
  edges: [{ id: 'outer', source: 'tokens', target: 'embedding' }],
}
const importedRun: TrainingStatus = {
  run_id: 'imported-run', project_id: initialProject.id, training_type: 'pretraining', output_dir: '/external/checkpoint-folder',
  is_training: false, current_step: 200, max_steps: 200, current_loss: 2, current_ppl: 7.3, current_lr: 0, status: 'completed', error: null,
  model_config: { model_architecture: 'transformer', assembly_template: 'qwen4-like', assembly, tokenizer_name: '/app/data/tokenizer8192', d_model: 1024, n_layers: 12, vocab_size: 8192, max_seq_len: 512, attention_type: 'gqa', n_heads: 16, n_kv_heads: 4, d_ff: null, sliding_window: null, d_latent: null, d_rope_latent: null, nope_every: null, hybrid_pattern: null, sparse_indexer_heads: 8, sparse_indexer_dim: 64 },
  training_config: { optimizer: 'adamw', lr: .0005, max_steps: 200, warmup_steps: 20, batch_size: 2, gradient_accumulation_steps: 8, use_doc_masks: true, gradient_checkpointing: false, use_8bit_optimizer: false, output_dir: '/external/checkpoint-folder', datasets: [{ name: 'English', split: 'train', take: 40000 }, { name: 'French', split: 'train', take: 40000 }], validation_datasets: [{ name: 'French', split: 'test', take: 512 }] },
}
const stored = () => projectTestStore.records.get(initialProject.id)!
function ProjectUnderTest() {
  const { getProject } = useProjects()
  const project = getProject(initialProject.id)
  if (!project) return <p>Loading project fixture…</p>
  return <><output aria-label="Project configuration">{JSON.stringify(project)}</output><RunStep project={project} /></>
}
function renderProject() { return render(<ProjectProvider><ProjectUnderTest /></ProjectProvider>) }
async function requestImport() {
  fireEvent.click(await screen.findByText('Import an existing pretraining run'))
  fireEvent.change(screen.getByLabelText('Existing run folder'), { target: { value: '/external/checkpoint-folder' } })
  fireEvent.click(screen.getByRole('button', { name: 'Import checkpoint folder' }))
}
beforeEach(() => {
  vi.clearAllMocks(); localStorage.clear(); localStorage.setItem('llmlab-education-locale', 'en')
  localStorage.setItem('llmlab_v2_projects', JSON.stringify([initialProject]))
  HTMLElement.prototype.scrollIntoView = vi.fn()
  vi.mocked(api.getTrainingStatus).mockResolvedValue({ ...importedRun, run_id: null, project_id: null, status: 'idle' })
  vi.mocked(api.listRuns).mockResolvedValue([])
  vi.mocked(api.getRun).mockResolvedValue(importedRun)
  vi.mocked(api.listCheckpoints).mockResolvedValue([])
  vi.mocked(api.importRun).mockImplementation(async () => { vi.mocked(api.listRuns).mockResolvedValue([importedRun]); return { run_id: importedRun.run_id! } })
})

describe('Explicit checkpoint import into a project', () => {
  it('adopts the saved model and training settings, keeps Run selected and persists them through a real provider reload', async () => {
    const original = structuredClone(importedRun)
    const view = renderProject()
    await requestImport()
    await waitFor(() => expect(stored().lastRunId).toBe('imported-run'))
    const project = stored()
    expect(project.currentStep).toBe(3)
    expect(project.modelConfig).toMatchObject({ architecture: 'transformer', d_model: 1024, vocab_size: 8192, tokenizer_name: '/app/data/tokenizer8192', assembly_template: 'qwen4-like', norm_type: 'rmsnorm', d_ff: '', sliding_window: '', d_latent: '', d_rope_latent: '', nope_every: '', hybrid_pattern: '' })
    expect(project.modelConfig.assembly).toEqual(assembly)
    expect(project.modelConfig).toMatchObject({ sparse_indexer_heads: 8, sparse_indexer_dim: 64 })
    expect(project.trainingConfig).toMatchObject({ optimizer: 'adamw', batch_size: 2, gradient_accumulation_steps: 8, scheduler: 'cosine', use_doc_masks: true, gradient_checkpointing: false, use_8bit_optimizer: false, output_dir: '/app/data' })
    expect(project.trainingConfig.datasets).toEqual(importedRun.training_config!.datasets)
    expect(importedRun).toEqual(original)
    expect(api.importRun).toHaveBeenCalledWith('/external/checkpoint-folder', initialProject.id)
    expect(api.startPretraining).not.toHaveBeenCalled()
    view.unmount(); renderProject()
    await screen.findByText('ADAMW')
    expect(JSON.parse(screen.getByLabelText('Project configuration').textContent!)).toEqual(project)
    expect(stored()).toEqual(project)
    expect(api.importRun).toHaveBeenCalledTimes(1)
  })
  it('keeps false-valued performance flags and the exact graph in a future pretraining payload', () => {
    const imported = projectSettingsFromImportedRun(importedRun)
    const payload = api.buildPretrainPayload(imported.modelConfig as unknown as Record<string, unknown>, imported.trainingConfig)
    expect(payload.training_cfg).toMatchObject({ gradient_checkpointing: false, use_8bit_optimizer: false, use_doc_masks: true, output_dir: '/app/data' })
    expect(payload.model_cfg).toMatchObject({ model_architecture: 'transformer', assembly, sparse_indexer_heads: 8, d_ff: null, hybrid_pattern: null })
    const withoutFlags = api.buildPretrainPayload({}, defaultTrainingConfig()).training_cfg as Record<string, unknown>
    expect(Object.prototype.hasOwnProperty.call(withoutFlags, 'gradient_checkpointing')).toBe(false)
    expect(Object.prototype.hasOwnProperty.call(withoutFlags, 'use_8bit_optimizer')).toBe(false)
  })
  it.each(['registration', 'read saved configuration'] as const)('does not mutate project settings when %s fails', async failure => {
    if (failure === 'registration') vi.mocked(api.importRun).mockRejectedValueOnce(new Error('Could not import checkpoint.'))
    else vi.mocked(api.getRun).mockRejectedValue(new Error('Could not read imported configuration.'))
    renderProject()
    await requestImport()
    await screen.findByText(failure === 'registration' ? 'Could not import checkpoint.' : 'Could not read imported configuration.')
    expect(stored().modelConfig).toEqual(initialProject.modelConfig)
    expect(stored().trainingConfig).toEqual(initialProject.trainingConfig)
    expect(stored().lastRunId).toBeUndefined()
    expect(api.startPretraining).not.toHaveBeenCalled()
  })
  it('rejects missing saved settings before replacing either part of the project', async () => {
    vi.mocked(api.getRun).mockResolvedValue({ ...importedRun, model_config: null })
    renderProject(); await requestImport()
    await screen.findByText('The imported run has no saved model configuration.')
    expect(stored().modelConfig).toEqual(initialProject.modelConfig)
    expect(stored().trainingConfig).toEqual(initialProject.trainingConfig)
    expect(stored().lastRunId).toBeUndefined()
  })
  it('does not adopt model or training settings just by monitoring another recorded run', async () => {
    vi.mocked(api.listRuns).mockResolvedValue([importedRun])
    renderProject()
    await screen.findByText('ADAMW')
    expect(stored().modelConfig).toEqual(initialProject.modelConfig)
    expect(stored().trainingConfig).toEqual(initialProject.trainingConfig)
    expect(api.importRun).not.toHaveBeenCalled()
  })
  it('blocks pretraining imports in SFT projects instead of silently changing their type', async () => {
    localStorage.setItem('llmlab_v2_projects', JSON.stringify([{ ...initialProject, type: 'sft' }]))
    renderProject()
    fireEvent.click(await screen.findByText('Import an existing pretraining run'))
    expect(screen.getByText('Import a pretraining run into a pretraining project.')).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Import checkpoint folder' }) as HTMLButtonElement).disabled).toBe(true)
    expect(api.importRun).not.toHaveBeenCalled()
    expect(stored().type).toBe('sft')
  })
})
