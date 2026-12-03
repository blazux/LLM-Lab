import { defaultTrainingConfig, defaultTransformerConfig, type ModelConfig, type Project, type TrainingConfig, type TrainingStatus } from '../types'

function configuration(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value) || Object.keys(value).length === 0) throw new Error(`The imported run has no saved ${label} configuration.`)
  return value as Record<string, unknown>
}

/** Adapt saved pretraining settings for editing a new run in an existing project. */
export function projectSettingsFromImportedRun(run: TrainingStatus): Pick<Project, 'modelConfig' | 'trainingConfig' | 'lastRunId' | 'currentStep'> {
  if (!run.run_id) throw new Error('The imported run has no recorded run ID.')
  if (run.training_type !== 'pretraining' && run.training_type !== 'pretrain') throw new Error('Only pretraining runs can be imported into this project.')
  const { model_architecture, ...savedModel } = configuration(run.model_config, 'model')
  const savedTraining = configuration(run.training_config, 'training')
  const model: Record<string, unknown> = {
    ...defaultTransformerConfig(), ...savedModel,
    architecture: model_architecture ?? savedModel.architecture ?? 'transformer',
  }
  // These controls use an empty input for the backend's optional values.
  for (const field of ['d_ff', 'sliding_window', 'd_latent', 'd_rope_latent', 'nope_every', 'hybrid_pattern']) if (model[field] == null) model[field] = ''
  const training: Record<string, unknown> = { ...defaultTrainingConfig(), ...savedTraining, output_dir: '/app/data' }
  if (training.validation_datasets == null) delete training.validation_datasets
  for (const field of ['gradient_checkpointing', 'use_8bit_optimizer']) if (training[field] == null) delete training[field]
  return { modelConfig: model as unknown as ModelConfig, trainingConfig: training as unknown as TrainingConfig, lastRunId: run.run_id, currentStep: 3 }
}
