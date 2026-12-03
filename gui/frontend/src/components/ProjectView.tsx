import { useProjectLocale } from '../content/project-copy'
import { useState, useCallback, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  ArrowLeft,
  Cpu,
  Database,
  Settings,
  Play,
  Brain,
  GitBranch,
  FlaskConical,
} from 'lucide-react'
import { useProjects } from '../context/ProjectContext'
import type { ModelConfig, TrainingConfig, ProjectType } from '../types'
import Stepper, { type Step } from './Stepper'
import ModelStep from './steps/ModelStep'
import DatasetStep from './steps/DatasetStep'
import TrainingStep from './steps/TrainingStep'
import RunStep from './steps/RunStep'

// ─── Step definitions ─────────────────────────────────────────────────────────

function getSteps(type: ProjectType): Step[] {
  if (type === 'pretrain' || type === 'sft') {
    return [
      { id: 0, label: 'Model', icon: <Cpu size={14} /> },
      { id: 1, label: 'Dataset', icon: <Database size={14} /> },
      { id: 2, label: 'Training', icon: <Settings size={14} /> },
      { id: 3, label: 'Run', icon: <Play size={14} /> },
    ]
  }
  // RLHF
  return [
    { id: 0, label: 'Model', icon: <Brain size={14} /> },
    { id: 1, label: 'Dataset', icon: <Database size={14} /> },
    { id: 2, label: 'Training', icon: <Settings size={14} /> },
    { id: 3, label: 'Run', icon: <Play size={14} /> },
  ]
}

const TYPE_COLOR: Record<ProjectType, string> = {
  pretrain: 'text-blue-400',
  sft: 'text-purple-400',
  rlhf: 'text-amber-400',
}

const TYPE_ICON: Record<ProjectType, React.ReactNode> = {
  pretrain: <Cpu size={14} />,
  sft: <Brain size={14} />,
  rlhf: <GitBranch size={14} />,
}

// ─── ProjectView ──────────────────────────────────────────────────────────────

interface Props {
  projectId: string
  onBack: () => void
}

export default function ProjectView({ projectId, onBack }: Props) {
  const { tr } = useProjectLocale()
  const { getProject, updateProject, loading, loaded } = useProjects()
  const project = getProject(projectId)

  const [currentStep, setCurrentStep] = useState(project?.currentStep ?? 0)
  useEffect(() => { if (project) setCurrentStep(project.currentStep ?? 0) }, [projectId, project?.currentStep])

  const handleStepChange = useCallback(
    (step: number) => {
      setCurrentStep(step)
      updateProject(projectId, { currentStep: step })
    },
    [projectId, updateProject]
  )

  const handleModelChange = useCallback(
    (config: ModelConfig) => {
      updateProject(projectId, { modelConfig: config })
    },
    [projectId, updateProject]
  )

  const handleTrainingChange = useCallback(
    (config: TrainingConfig) => {
      updateProject(projectId, { trainingConfig: config })
    },
    [projectId, updateProject]
  )

  if (!project) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center">
        <div className="text-center">
          <p className="text-slate-500 mb-4">{!loaded ? loading ? tr('Loading project…') : tr('Project data is unavailable.') : tr('Project not found')}</p>
          <button onClick={onBack} className="text-accent hover:underline text-sm">{tr(" Back to dashboard ")}</button>
        </div>
      </div>
    )
  }

  const steps = getSteps(project.type).map(step => ({ ...step, label: tr(step.label) }))
  const isModelReadOnly = project.type === 'sft' || project.type === 'rlhf'

  function renderStepContent() {
    switch (currentStep) {
      case 0:
        return (
          <ModelStep
            config={project!.modelConfig}
            onChange={handleModelChange}
            readOnly={isModelReadOnly}
          />
        )
      case 1:
        return (
          <DatasetStep
            projectType={project!.type}
            config={project!.trainingConfig}
            onChange={handleTrainingChange}
            sequenceLength={project!.modelConfig.max_seq_len}
          />
        )
      case 2:
        return (
          <TrainingStep
            projectType={project!.type}
            modelConfig={project!.modelConfig}
            config={project!.trainingConfig}
            onChange={handleTrainingChange}
          />
        )
      case 3:
        return <RunStep project={project!} />
      default:
        return null
    }
  }

  const isRunStep = currentStep === 3
  const isModelStep = currentStep === 0

  return (
    <div className={`${isModelStep ? 'h-[calc(100dvh-53px)] min-h-[580px]' : 'min-h-screen'} bg-slate-950 flex flex-col`}>
      {project.type !== 'pretrain' && <p role="status" className="bg-amber-950/40 px-6 py-2 text-xs text-amber-200">{tr("Experimental training stage: checkpoint and metric guarantees currently cover dense pretraining.")}</p>}
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/50 backdrop-blur flex-none">
        <div className="px-6 py-3 flex items-center gap-4">
          <button
            onClick={onBack}
            className="flex items-center gap-1.5 text-slate-500 hover:text-slate-300 transition-colors text-sm"
          >
            <ArrowLeft size={16} />{tr(" Projects ")}</button>
          <div className="w-px h-4 bg-slate-700" />
          <FlaskConical size={16} className="text-accent" />
          <span className="font-semibold text-slate-100">{project.name}</span>
          <span className={`flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-slate-800 ${TYPE_COLOR[project.type]}`}>
            {TYPE_ICON[project.type]}
            {tr(project.type === 'pretrain' ? 'Pretrain' : project.type.toUpperCase())}
          </span>
        </div>
      </header>

      {isModelStep && <div className="flex shrink-0 items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/30 px-3 py-2">
        <Stepper steps={steps} current={currentStep} onChange={handleStepChange} orientation="horizontal" />
        <button className="shrink-0 rounded-lg border border-accent/20 bg-accent/10 px-3 py-2 text-xs font-medium text-accent" onClick={() => handleStepChange(1)}>{tr("Next →")}</button>
      </div>}

      {/* Body */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Sidebar stepper */}
        {!isModelStep && <aside className="w-52 flex-none bg-slate-900/50 border-r border-slate-800 px-4 py-6">
          <Stepper
            steps={steps}
            current={currentStep}
            onChange={handleStepChange}
          />

          {/* Nav buttons */}
          <div className="mt-8 flex flex-col gap-2">
            {currentStep > 0 && (
              <button
                onClick={() => handleStepChange(currentStep - 1)}
                className="w-full py-2 text-xs text-slate-500 hover:text-slate-300 border border-slate-800 rounded-lg transition-colors"
              >{tr(" ← Back ")}</button>
            )}
            {currentStep < steps.length - 1 && (
              <button
                onClick={() => handleStepChange(currentStep + 1)}
                className="w-full py-2 text-xs bg-accent/10 text-accent hover:bg-accent/20 border border-accent/20 rounded-lg font-medium transition-colors"
              >{tr(" Next → ")}</button>
            )}
          </div>

          {/* Step info */}
          <div className="mt-6 text-xs text-slate-600">{tr(" Step ")}{currentStep + 1}{tr(" of ")}{steps.length}
          </div>
        </aside>}

        {/* Main content */}
        <main
          className={`flex-1 min-w-0 ${(isRunStep || isModelStep) ? 'overflow-hidden p-0' : 'overflow-auto p-8'}`}
          style={isRunStep ? { height: 'calc(100vh - 52px)' } : undefined}
        >
          {/* Step header — hidden for model and run steps */}
          {!isRunStep && !isModelStep && (
            <div className="mb-6 flex-none">
              <h2 className="text-xl font-bold text-slate-100">{steps[currentStep]?.label}</h2>
              <p className="text-sm text-slate-500 mt-0.5">
                {currentStep === 1 && tr('Select training datasets')}
                {currentStep === 2 && tr('Configure training hyperparameters')}
              </p>
            </div>
          )}

          <AnimatePresence mode="wait">
            <motion.div
              key={currentStep}
              initial={{ opacity: 0, x: 12 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -12 }}
              transition={{ duration: 0.15 }}
              className={(isRunStep || isModelStep) ? 'h-full' : ''}
            >
              {renderStepContent()}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
    </div>
  )
}
