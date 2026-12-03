import { useProjectLocale } from '../../content/project-copy'
import { useState, useEffect, useRef, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Play, Square, Cpu, Database, Settings, Activity, AlertCircle } from 'lucide-react'
import type { Project, TrainingStatus, MetricPoint, SFTConfig, RLHFConfig, ModelConfig, TrainingConfig } from '../../types'
import {
  startPretraining,
  startSFT,
  startRLHF,
  stopTraining,
  getTrainingStatus,
  listRuns,
  getRun,
  listCheckpoints,
  importRun,
  resumeRun,
  createMetricsStream,
  buildPretrainPayload,
  buildSFTPayload,
  buildRLHFPayload,
  errMessage,
  sanitizeModelConfig,
  type CheckpointInfo,
} from '../../services/api'
import MetricsPanel from '../MetricsPanel'
import { finiteMetric, mergeMetricEvent } from '../../utils/metrics'
import { estimateParams } from '../../utils/estimate'
import { useProjects } from '../../context/ProjectContext'
import { projectSettingsFromImportedRun } from '../../utils/importedRun'

// ─── Helpers ──────────────────────────────────────────────────────────────────

function formatDuration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`
  return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`
}

function formatNumber(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return n.toString()
}

// ─── Summary card row ─────────────────────────────────────────────────────────

function SummaryRow({ icon, label, value }: { icon: React.ReactNode; label: string; value: string | number }) {
  return (
    <div className="flex items-center gap-3 py-2">
      <div className="text-slate-500 flex-none">{icon}</div>
      <span className="text-sm text-slate-500 flex-1">{label}</span>
      <span className="text-sm text-slate-200 font-medium">{value}</span>
    </div>
  )
}

// ─── Log line ─────────────────────────────────────────────────────────────────

interface LogLine {
  id: number
  ts: string
  msg: string
  type: 'info' | 'success' | 'error' | 'metric'
}

// ─── RunStep ──────────────────────────────────────────────────────────────────

interface Props {
  project: Project
}

export default function RunStep({ project }: Props) {
  const { tr, locale, t } = useProjectLocale()
  const { updateProject } = useProjects()
  const [status, setStatus] = useState<TrainingStatus | null>(null)
  const [selectedRunId, setSelectedRunId] = useState(project.lastRunId ?? '')
  const [runs, setRuns] = useState<TrainingStatus[]>([])
  const [activeStatus, setActiveStatus] = useState<TrainingStatus | null>(null)
  const [showAllRuns, setShowAllRuns] = useState(false)
  const [importFolder, setImportFolder] = useState('')
  const [isImporting, setIsImporting] = useState(false)
  const [additionalSteps, setAdditionalSteps] = useState(0)
  const autoSelect = useRef(true)
  const seenEvents = useRef(new Set<number>())
  const [metrics, setMetrics] = useState<MetricPoint[]>([])
  const [logs, setLogs] = useState<LogLine[]>([])
  const [isStarting, setIsStarting] = useState(false)
  const [isStopping, setIsStopping] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [pollError, setPollError] = useState<string | null>(null)
  const [selectedRunError, setSelectedRunError] = useState<string | null>(null)
  const [pollRevision, setPollRevision] = useState(0)
  const [trainingStatusAvailable, setTrainingStatusAvailable] = useState(false)
  const [checkpointFiles, setCheckpointFiles] = useState<CheckpointInfo[]>([])
  const [checkpointRunId, setCheckpointRunId] = useState('')
  const [checkingCheckpoints, setCheckingCheckpoints] = useState(false)
  const [checkpointError, setCheckpointError] = useState<string | null>(null)
  const esRef = useRef<EventSource | null>(null)
  const logIdRef = useRef(0)
  const logsEndRef = useRef<HTMLDivElement>(null)

  const addLog = useCallback((msg: string, type: LogLine['type'] = 'info', timestamp?: number) => {
    const id = logIdRef.current++
    const ts = new Date(timestamp !== undefined ? timestamp * 1000 : Date.now()).toLocaleTimeString()
    setLogs((prev) => [...prev.slice(-499), { id, ts, msg, type }])
  }, [])

  // Selection is persistent on the project; the server owns actual run configuration.
  useEffect(() => {
    setStatus(null)
    setSelectedRunError(null)
    setError(null)
    setSelectedRunId(project.lastRunId ?? '')
    autoSelect.current = true
  }, [project.id])

  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      const [active, records, selected] = await Promise.allSettled([
        getTrainingStatus(), listRuns(), selectedRunId ? getRun(selectedRunId) : Promise.resolve(null),
      ])
      if (cancelled) return
      const failures: string[] = []
      setTrainingStatusAvailable(active.status === 'fulfilled')
      if (active.status === 'fulfilled') setActiveStatus(active.value)
      else failures.push('Could not refresh training status: ' + errMessage(active.reason))
      if (records.status === 'fulfilled') {
        setRuns(records.value)
        if (!selectedRunId && autoSelect.current) {
          autoSelect.current = false
          const latest = records.value.find(r => r.project_id === project.id)
          if (latest?.run_id) setSelectedRunId(latest.run_id)
        }
      } else failures.push('Could not refresh recorded runs: ' + errMessage(records.reason))
      if (selected.status === 'fulfilled') {
        setStatus(selected.value)
        setSelectedRunError(null)
      } else {
        setSelectedRunError('Could not load the selected run: ' + errMessage(selected.reason))
        if (selected.reason?.response?.status === 404) setStatus(null)
      }
      setPollError(failures.length ? failures.join(' · ') : null)
      timer = setTimeout(poll, 2000)
    }
    poll()
    return () => { cancelled = true; clearTimeout(timer) }
  }, [selectedRunId, project.id, pollRevision])

  // File availability is a lightweight read, separate from model loading and
  // from the two-second status poll. Resume validates the chosen file itself.
  useEffect(() => {
    let cancelled = false
    setCheckpointFiles([]); setCheckpointRunId(''); setCheckpointError(null)
    if (!selectedRunId || status?.run_id !== selectedRunId || status.is_training || status.training_type !== 'pretraining') {
      setCheckingCheckpoints(false)
      return
    }
    setCheckingCheckpoints(true)
    listCheckpoints(selectedRunId, false).then(files => {
      if (cancelled) return
      setCheckpointFiles(files.filter(file => !file.error &&
        ['final_model.pt', 'latest_checkpoint.pt', 'best_model.pt'].includes(file.path.split(/[\\/]/).pop() || ''))
        .sort((a, b) => b.modified - a.modified))
      setCheckpointRunId(selectedRunId)
    }).catch(error => {
      if (!cancelled) setCheckpointError('Could not check saved checkpoints: ' + errMessage(error))
    }).finally(() => { if (!cancelled) setCheckingCheckpoints(false) })
    return () => { cancelled = true }
  }, [selectedRunId, status?.run_id, status?.status, status?.current_step, status?.is_training, status?.training_type, pollRevision])

  // SSE stream
  useEffect(() => {
    let closed = false
    setMetrics([])
    setLogs([])
    seenEvents.current.clear()
    if (!selectedRunId) return
    const es = createMetricsStream(
      (data) => {
        if (closed || data.run_id !== selectedRunId) return
        if (data.type === 'snapshot' || data.type === 'status') {
          setStatus(data as unknown as TrainingStatus)
          return
        }
        const eventId = finiteMetric(data.event_id)
        if (eventId !== undefined) {
          if (seenEvents.current.has(eventId)) return
          seenEvents.current.add(eventId)
        }
        // Backend log lines (including "Training failed: ...")
        if (data.type === 'log' && typeof data.message === 'string') {
          const level = data.level === 'error' ? 'error' : data.level === 'success' ? 'success' : 'info'
          addLog(data.message, level, finiteMetric(data.timestamp))
          return
        }
        setMetrics(prev => mergeMetricEvent(prev, data))
        if (data.type === 'eval_metrics') {
          const l = finiteMetric(data.eval_loss)
          const p = finiteMetric(data.eval_perplexity)
          if (l !== undefined) addLog(`eval  loss=${l.toFixed(4)}${p ? `  ppl=${p.toFixed(1)}` : ''}`, 'success')
          return
        }

        const step = finiteMetric(data.step)
        const loss = finiteMetric(data.loss)
        const lr = finiteMetric(data.lr)
        const tps = finiteMetric(data.tokens_per_second)

        if (step !== undefined && loss !== undefined) {
          addLog(`step=${step}  loss=${loss.toFixed(4)}${lr ? `  lr=${lr.toExponential(2)}` : ''}${tps ? `  tok/s=${Math.round(tps)}` : ''}`, 'metric')
        }
      },
      () => {
        // EventSource reconnects with Last-Event-ID; the server replays missing events.
      },
      selectedRunId
    )
    esRef.current = es
    return () => {
      closed = true
      es.close()
      esRef.current = null
    }
  }, [addLog, selectedRunId])

  // Auto-scroll logs
  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [logs])

  async function handleStart() {
    setError(null)
    setIsStarting(true)
    addLog(tr('Sending start request to backend…'))
    try {
      const modelCfg = { ...project.modelConfig } as unknown as Record<string, unknown>
      const trainCfg = project.trainingConfig

      if (project.type === 'pretrain') {
        if (project.modelConfig.assembly) {
          const tokenizerResponse = await fetch('/api/assembly/tokenizer', { method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name: project.modelConfig.tokenizer_name }) })
          const tokenizer = await tokenizerResponse.json()
          if (!tokenizerResponse.ok) throw new Error(typeof tokenizer.detail === 'string' ? tokenizer.detail : tr('Could not read tokenizer.'))
          modelCfg.vocab_size = tokenizer.vocab_size
          updateProject(project.id, { modelConfig: { ...project.modelConfig, vocab_size: tokenizer.vocab_size } })
          const response = await fetch('/api/assembly/inspect', { method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_cfg: sanitizeModelConfig(modelCfg) }) })
          if (!response.ok) throw new Error(tr('Could not validate the graph before training.'))
          const inspection = await response.json()
          if (!inspection.valid) throw new Error(inspection.errors?.[0]?.message ?? tr('Fix the graph before training.'))
        }
        const payload = buildPretrainPayload(modelCfg, trainCfg)
        const started = await startPretraining({ ...payload, project_id: project.id })
        selectRun(started.run_id)
        addLog(tr('Pretraining started'), 'success')
      } else if (project.type === 'sft') {
        const payload = buildSFTPayload(modelCfg, trainCfg as SFTConfig)
        const started = await startSFT({ ...payload, project_id: project.id })
        selectRun(started.run_id)
        addLog(tr('SFT training started'), 'success')
      } else if (project.type === 'rlhf') {
        const cfg = trainCfg as RLHFConfig
        if (!cfg.policy_checkpoint) {
          setError(tr('Set policy_checkpoint in the Training step — RLHF starts from an SFT (or pretrained) checkpoint.'))
          addLog(tr('RLHF start blocked: no policy checkpoint'), 'error')
          return
        }
        if (cfg.batch_size % (cfg.mini_batch_size || 1) !== 0) {
          setError(t(`La taille du batch (${cfg.batch_size}) doit être divisible par celle du sous-batch (${cfg.mini_batch_size}).`, `batch_size (${cfg.batch_size}) must be divisible by mini_batch_size (${cfg.mini_batch_size}).`))
          addLog(tr('RLHF start blocked: batch_size not divisible by mini_batch_size'), 'error')
          return
        }
        const started = await startRLHF({ ...buildRLHFPayload(cfg), project_id: project.id })
        selectRun(started.run_id)
        addLog(t(`Entraînement ${cfg.algorithm.toUpperCase()} démarré`, `${cfg.algorithm.toUpperCase()} training started`), 'success')
      }
    } catch (err: unknown) {
      const msg = errMessage(err)
      setError(msg)
      addLog(`${tr('Failed to start:')} ${msg}`, 'error')
    } finally {
      setIsStarting(false)
    }
  }

  async function handleStop() {
    setIsStopping(true)
    addLog(tr('Stopping training…'))
    try {
      await stopTraining(selectedRunId)
      addLog(tr('Stop requested; finishing the current update and saving a checkpoint.'), 'info')
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : tr('Unknown error')
      addLog(`${tr('Failed to stop:')} ${msg}`, 'error')
    } finally {
      setIsStopping(false)
    }
  }

  function selectRun(runId: string) {
    autoSelect.current = false
    setStatus(null)
    setSelectedRunError(null)
    setSelectedRunId(runId)
    updateProject(project.id, { lastRunId: runId })
  }

  async function handleImport() {
    if (isImporting || !importFolder.trim()) return
    if (project.type !== 'pretrain') { setError(tr('Import a pretraining run into a pretraining project.')); return }
    setIsImporting(true)
    setError(null)
    try {
      const imported = await importRun(importFolder.trim(), project.id)
      const saved = await getRun(imported.run_id)
      const settings = projectSettingsFromImportedRun(saved)
      updateProject(project.id, settings)
      autoSelect.current = false
      setStatus(saved)
      setSelectedRunId(imported.run_id)
      setRuns(previous => [saved, ...previous.filter(run => run.run_id !== imported.run_id)])
    }
    catch (error) { setError(errMessage(error)) }
    finally { setIsImporting(false) }
  }

  async function handleResume() {
    setIsStarting(true); setError(null)
    try { selectRun((await resumeRun(selectedRunId, additionalSteps)).run_id) }
    catch (error) { setError(errMessage(error)) }
    finally { setIsStarting(false) }
  }

  const displayedTraining = status?.training_config ? status.training_config as unknown as TrainingConfig : project.trainingConfig
  const displayedModel = status?.model_config ? { ...status.model_config,
    architecture: status.model_config.model_architecture ?? status.model_config.architecture ?? 'transformer' } as unknown as ModelConfig : project.modelConfig
  const selectedType = status?.training_type === 'pretraining' ? 'pretrain' : status?.training_type ?? project.type
  const visibleRuns = runs.filter(r => showAllRuns || r.project_id === project.id || !r.project_id || r.run_id === selectedRunId)
  const lastCompletedRun = runs.filter(r => r.project_id === project.id && r.status === 'completed' && r.run_id && r.run_id !== selectedRunId)
    .sort((a, b) => (Date.parse(b.created_at || '') || 0) - (Date.parse(a.created_at || '') || 0))[0]
  const canRecoverPrevious = selectedRunId && lastCompletedRun?.run_id &&
    (selectedRunError || (status && ['error', 'failed', 'interrupted'].includes(status.status)))
  const isTraining = status?.is_training ?? false
  const currentStep = status?.current_step ?? 0
  const totalSteps = (status?.max_steps || displayedTraining.max_steps) ?? 0
  const progress = totalSteps > 0 ? Math.min((currentStep / totalSteps) * 100, 100) : 0
  const effectiveBatch = displayedTraining.batch_size * displayedTraining.gradient_accumulation_steps

  return (
    <div className="grid grid-cols-2 gap-6 h-full min-h-0">
      {/* Left column: summary + controls */}
      <div className="flex flex-col gap-4 overflow-y-auto">
        <section className="space-y-3 rounded-xl border border-slate-700 bg-slate-900 p-4">
          <label className="block text-xs text-slate-400">{tr("Recorded run ")}<select aria-label={tr("Recorded run")} value={selectedRunId} disabled={isImporting} onChange={e => selectRun(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-800 p-2 text-sm text-slate-200">
              <option value="">{tr("New run / project settings")}</option>
              {selectedRunId && !visibleRuns.some(r => r.run_id === selectedRunId) && <option value={selectedRunId}>{tr("Selected run · ")}{selectedRunId}</option>}
              {visibleRuns.map(r => <option key={r.run_id} value={r.run_id ?? ''}>{r.created_at ? new Date(r.created_at).toLocaleString(locale) : r.run_id} · {tr(r.training_type || '—')} · {tr(r.status)}{tr(" · step ")}{r.current_step}</option>)}
            </select>
          </label>
          {(pollError || selectedRunError) && <div role="alert" className="space-y-2 rounded-lg border border-red-500/30 bg-red-500/10 p-2.5 text-xs text-red-300">
            {pollError && <p>{tr(pollError)}</p>}{selectedRunError && <p>{tr(selectedRunError)}</p>}
            <button type="button" onClick={() => setPollRevision(value => value + 1)} className="underline">{tr("Retry status")}</button>
          </div>}
          {canRecoverPrevious && lastCompletedRun && <div className="space-y-2 rounded-lg border border-slate-700 bg-slate-800/50 p-2.5 text-xs text-slate-300">
            <p>{tr("A previous run completed at step ")}{lastCompletedRun.current_step.toLocaleString(locale)}{tr(". Its saved history is still available.")}</p>
            <button type="button" onClick={() => selectRun(lastCompletedRun.run_id!)} className="text-accent hover:underline">{tr("View last completed run")}</button>
          </div>}
          <label className="flex gap-2 text-xs text-slate-400"><input type="checkbox" checked={showAllRuns} onChange={e => setShowAllRuns(e.target.checked)} />{tr("Show runs from all projects")}</label>
          {status?.output_dir && <p className="break-all text-xs text-slate-400">{tr("Saved output: ")}{status.output_dir}</p>}
          {status?.run_id && <p className="break-all text-xs text-slate-500">{tr("Run ID: ")}{status.run_id} · {tr(status.status)}</p>}
          <details><summary className="cursor-pointer text-xs text-accent">{tr("Import an existing pretraining run")}</summary>
            <input aria-label={tr("Existing run folder")} className="mt-2 w-full rounded bg-slate-800 p-2 text-sm text-slate-200" placeholder={tr("/path/to/run")} value={importFolder} disabled={isImporting || project.type !== 'pretrain'} onChange={e => setImportFolder(e.target.value)} />
            <button className="mt-2 text-xs text-accent disabled:opacity-40" disabled={!importFolder.trim() || isImporting || project.type !== 'pretrain'} onClick={handleImport}>{isImporting ? tr('Importing…') : tr('Import checkpoint folder')}</button>
            <p className="mt-1 text-xs text-slate-500">{project.type !== 'pretrain' ? tr('Import a pretraining run into a pretraining project.') : tr('Replaces this project’s model and training settings with the saved pretraining configuration and opens its recorded evaluation. Earlier curves require saved metric events.')}</p>
          </details>
          {status?.run_id && !status.is_training && status.training_type === 'pretraining' && <div className="space-y-2 border-t border-slate-700 pt-2">
            {checkingCheckpoints ? <p role="status" className="text-xs text-slate-400">{tr("Checking saved checkpoint files…")}</p>
              : checkpointError ? <div role="alert" className="text-xs text-red-300"><p>{tr(checkpointError)}</p><button type="button" className="mt-1 underline" onClick={() => setPollRevision(value => value + 1)}>{tr("Retry checkpoint check")}</button></div>
                : checkpointRunId === status.run_id && !checkpointFiles.length ? <p className="text-xs text-slate-400">{tr("No saved checkpoint is available for this run.")}</p> : null}
            {checkpointRunId === status.run_id && checkpointFiles.length > 0 && <>
              <p className="break-all text-xs text-slate-300">{tr("Latest checkpoint file: ")}{checkpointFiles[0].path}</p>
              <p className="text-xs text-slate-500">{tr("The file is available. Its contents are checked before resuming.")}</p>
              <label className="block text-xs text-slate-400">{tr("Additional optimizer steps (0 continues the saved budget)")}<input aria-label={tr("Additional optimizer steps")} type="number" min={0} step={1} value={additionalSteps} onChange={e => setAdditionalSteps(Number(e.target.value))} className="mt-1 w-full rounded bg-slate-800 p-2 text-sm text-slate-200" /></label>
              <button onClick={handleResume} disabled={isStarting || isImporting || !trainingStatusAvailable || !!activeStatus?.is_training} className="text-xs text-accent disabled:opacity-40">{tr("Resume saved checkpoint into a new run folder")}</button>
            </>}
          </div>}
          {activeStatus?.is_training && activeStatus.run_id !== selectedRunId && <p className="text-xs text-amber-200">{tr("Another run is active. Select it to monitor or stop it.")}</p>}
        </section>
        {/* Project summary */}
        {(!selectedRunId || status) && <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-4">
          <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">{status?.run_id ? tr('Saved run configuration') : tr('Project settings for a new run')}</h4>
          <div className="divide-y divide-slate-800">
            <SummaryRow icon={<Cpu size={14} />} label={tr("Architecture")} value={status?.run_id && !status.model_config ? tr('From policy checkpoint') : displayedModel.assembly ? tr('Visual assembly') : displayedModel.architecture} />
            <SummaryRow icon={<Cpu size={14} />} label={tr("Parameters")} value={status?.run_id && !status.model_config ? tr('Not recorded') : `~${formatNumber(estimateParams(displayedModel))}`} />
            <SummaryRow icon={<Settings size={14} />} label={tr("Optimizer")} value={displayedTraining.optimizer.toUpperCase()} />
            {selectedType === 'rlhf' ? (
              <SummaryRow icon={<Settings size={14} />} label={tr("Algorithm")} value={((displayedTraining as RLHFConfig).algorithm ?? 'grpo').toUpperCase()} />
            ) : (
              <SummaryRow icon={<Settings size={14} />} label={tr("Scheduler")} value={displayedTraining.scheduler} />
            )}
            <SummaryRow icon={<Database size={14} />} label={tr("Datasets")} value={displayedTraining.datasets.length} />
            <SummaryRow icon={<Activity size={14} />} label={tr("Max steps")} value={displayedTraining.max_steps.toLocaleString(locale)} />
            <SummaryRow icon={<Activity size={14} />} label={tr("Effective batch")} value={effectiveBatch} />
            {selectedType !== 'rlhf' && (
              <SummaryRow icon={<Activity size={14} />} label={tr("Loss fn")} value={displayedTraining.loss_fn} />
            )}
          </div>
        </div>}

        {/* Status panel */}
        {status && (
          <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-4">
            <div className="flex items-center gap-2 mb-3">
              <div className={`w-2 h-2 rounded-full ${isTraining ? 'bg-accent animate-pulse' : 'bg-slate-600'}`} />
              <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                {tr(status.status)}
              </span>
            </div>

            {/* Progress bar */}
            <div className="mb-3">
              <div className="flex justify-between text-xs text-slate-500 mb-1">
                <span>{tr("Step ")}{currentStep.toLocaleString(locale)}</span>
                <span>{totalSteps.toLocaleString(locale)}{tr(" total")}</span>
              </div>
              <div className="w-full bg-slate-700 rounded-full h-1.5">
                <motion.div
                  className="bg-accent h-1.5 rounded-full"
                  animate={{ width: `${progress}%` }}
                  transition={{ duration: 0.5 }}
                />
              </div>
              <div className="text-right text-xs text-slate-600 mt-0.5">{progress.toFixed(1)}%</div>
            </div>

            {/* Stats grid */}
            <div className="grid grid-cols-3 gap-2">
              {status.current_loss != null && (
                <div className="bg-slate-900 rounded-lg p-2 text-center">
                  <div className="text-xs text-slate-500">{tr("Objective loss")}</div>
                  <div className="text-sm font-semibold text-slate-200">{status.current_loss.toFixed(4)}</div>
                </div>
              )}
              {status.current_ppl != null && (
                <div className="bg-slate-900 rounded-lg p-2 text-center">
                  <div className="text-xs text-slate-500">{tr("Reported perplexity")}</div>
                  <div className="text-sm font-semibold text-slate-200">{status.current_ppl.toFixed(1)}</div>
                </div>
              )}
              {status.current_lr != null && (
                <div className="bg-slate-900 rounded-lg p-2 text-center">
                  <div className="text-xs text-slate-500">{tr("LR")}</div>
                  <div className="text-sm font-semibold text-slate-200">{status.current_lr.toExponential(2)}</div>
                </div>
              )}
            </div>

            {/* Backend-reported failure */}
            {status.error && (
              <div className="mt-3 flex items-start gap-2 bg-red-500/10 border border-red-500/30 rounded-lg p-2.5">
                <AlertCircle size={13} className="text-red-400 flex-none mt-0.5" />
                <p className="text-xs text-red-400 break-all">{tr(status.error)}</p>
              </div>
            )}
          </div>
        )}

        {/* Error */}
        <AnimatePresence>
          {error && (
            <motion.div
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="flex items-start gap-2 bg-red-500/10 border border-red-500/30 rounded-xl p-3"
            >
              <AlertCircle size={14} className="text-red-400 flex-none mt-0.5" />
              <p className="text-xs text-red-400">{tr(error)}</p>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Controls */}
        <div className="flex gap-3">
          {!isTraining ? (
            <button
              onClick={handleStart}
              disabled={isStarting || isImporting || !trainingStatusAvailable || !!activeStatus?.is_training}
              className="flex-1 flex items-center justify-center gap-2 py-3 bg-accent hover:bg-accent-dim text-slate-950 font-semibold rounded-xl transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <Play size={16} />
              {isStarting ? tr('Starting…') : tr('Start new training from project settings')}
            </button>
          ) : (
            <button
              onClick={handleStop}
              disabled={isStopping}
              className="flex-1 flex items-center justify-center gap-2 py-3 bg-red-500/20 hover:bg-red-500/30 text-red-400 border border-red-500/30 font-semibold rounded-xl transition-colors disabled:opacity-50"
            >
              <Square size={16} />
              {isStopping ? tr('Stopping…') : tr('Stop Training')}
            </button>
          )}
        </div>


      </div>

      {/* Right column: metrics + logs */}
      <div className="flex flex-col gap-4 min-h-0 overflow-y-auto">
        {/* Charts */}
        <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-4">
          <h4 className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-4">{tr("Metrics")}</h4>
          <MetricsPanel metrics={metrics} metricDefinition={status?.metric_definition} />
        </div>

        {/* Logs */}
        <div className="flex-1 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden flex flex-col min-h-0">
          <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between">
            <span className="text-xs text-slate-500 font-medium uppercase tracking-wider">{tr("Event Log")}</span>
            <button
              onClick={() => setLogs([])}
              className="text-xs text-slate-600 hover:text-slate-400 transition-colors"
            >{tr(" Clear ")}</button>
          </div>
          <div className="flex-1 overflow-y-auto p-3 font-mono text-xs space-y-1">
            {logs.length === 0 && (
              <div className="text-slate-700 italic">{tr("No events yet")}</div>
            )}
            {logs.map((line) => (
              <div key={line.id} className={`flex gap-2 ${
                line.type === 'error' ? 'text-red-400' :
                line.type === 'success' ? 'text-accent' :
                line.type === 'metric' ? 'text-slate-400' :
                'text-slate-500'
              }`}>
                <span className="text-slate-700 flex-none">{line.ts}</span>
                <span>{tr(line.msg)}</span>
              </div>
            ))}
            <div ref={logsEndRef} />
          </div>
        </div>
      </div>
    </div>
  )
}
