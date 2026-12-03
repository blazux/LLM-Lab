import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, BookOpen, CheckCircle2, Copy, ExternalLink, FlaskConical, Play, RefreshCw, Upload } from 'lucide-react'
import { errMessage } from '../services/api'
import type { LearningDevice } from '../services/learning'
import {
  compareSamplingSessions, createSamplingSession, deleteSamplingSession, generateSamplingSession, getSamplingCheckpoints, getSamplingDescriptor,
  getSamplingSession, listSamplingSessions, parseSamplingPreset, previewSamplingSession, SAMPLING_EXPERIMENT_ID,
  stepSamplingSession, validSamplingSettings, type SamplingCheckpointChoice, type SamplingComparison,
  type SamplingDescriptor, type SamplingPreview, type SamplingSession, type SamplingSessionSummary, type SamplingSettings, type SamplingStep,
} from '../services/sampling'
import SamplingProbabilities from './SamplingProbabilities'

const PANEL = 'rounded-2xl border border-slate-800 bg-slate-900/60'
const FIELD = 'w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-slate-200 disabled:opacity-50'
const BUTTON = 'inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700 px-3 py-2.5 text-sm text-slate-200 hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-40'
const initial = (key: string) => new URLSearchParams(window.location.hash.slice(1)).get(key) || ''
const tokenLabel = (text: string) => text ? JSON.stringify(text) : '""'
const sameSettings = (a: SamplingSettings, b: SamplingSettings) => a.temperature === b.temperature && a.top_k === b.top_k && a.top_p === b.top_p
function persist(first: string, second: string, active: 'A' | 'B') {
  const params = new URLSearchParams({ experiment: SAMPLING_EXPERIMENT_ID })
  if (first) params.set('session', first)
  if (second) params.set('compare', second)
  if (active === 'B' && second) params.set('active', 'B')
  window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}#${params}`)
}
function stopExplanation(session: SamplingSession) {
  if (session.stop_reason === 'eos') return 'The model selected EOS, the end-of-sequence token. The session stops here; EOS is not printed as ordinary text.'
  if (session.stop_reason === 'context_limit') return 'The checkpoint’s context is full. Prompt and generated tokens share that space; no further token can be added in this session.'
  if (session.stop_reason === 'token_budget') return 'The selected generation budget has been reached. This is a length limit, not evidence that the model finished a complete answer.'
  return 'The next selection uses the prompt and every token already generated in this session.'
}
function sessionName(session: SamplingSessionSummary) {
  return `${session.checkpoint?.name || 'Recorded checkpoint'} · ${session.prompt?.slice(0, 32) || 'Saved prompt'} · ${session.status} · ${session.session_id.slice(0, 8)}`
}
function readFile(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error('Could not read the recipe file.'))
    reader.readAsText(file, 'UTF-8')
  })
}
function ContinuationComparison({ comparison }: { comparison: SamplingComparison }) {
  const a = comparison.session_a, b = comparison.session_b
  const sameTokenizer = Boolean(a.checkpoint.tokenizer_sha256 && a.checkpoint.tokenizer_sha256 === b.checkpoint.tokenizer_sha256)
  const samePromptTokens = a.prompt_token_ids.length === b.prompt_token_ids.length && a.prompt_token_ids.every((id, index) => id === b.prompt_token_ids[index])
  const canComparePrefix = sameTokenizer && samePromptTokens
  let common = 0
  while (canComparePrefix && common < a.generated_token_ids.length && common < b.generated_token_ids.length && a.generated_token_ids[common] === b.generated_token_ids[common]) common++
  const diverged = canComparePrefix && common < Math.min(a.generated_token_ids.length, b.generated_token_ids.length)
  const differentLength = a.generated_token_ids.length !== b.generated_token_ids.length
  return <div className="space-y-4">
    <div className={`rounded-xl border p-4 text-sm ${comparison.comparability.comparable ? 'border-emerald-500/30 bg-emerald-950/20 text-emerald-200' : 'border-amber-500/30 bg-amber-950/20 text-amber-200'}`}><p className="font-medium">{comparison.comparability.comparable ? 'The recorded comparison conditions match.' : 'Some comparison conditions differ or were not recorded.'}</p>{comparison.comparability.warnings.map((warning, i) => <p key={i} className="mt-2 leading-6">{warning}</p>)}</div>
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-sm text-slate-400"><p>{!sameTokenizer ? 'The tokenizers differ or were not recorded. A common token-ID prefix cannot be established for this pair.' : !samePromptTokens ? 'The prompt tokens differ, so these continuations start from different contexts.' : diverged ? `The continuations share their first ${common} generated token${common === 1 ? '' : 's'} and first differ at token ${common + 1}.` : differentLength ? `The first ${common} generated tokens match; one continuation then ends earlier.` : `All ${common} recorded generated tokens match.`}</p><p className="mt-2 text-xs leading-5">{canComparePrefix ? 'Blue marks matching generated token IDs; amber marks the first differing token. After a divergence, the model reads different contexts, so later probabilities answer different next-token questions.' : 'Token IDs are shown without a shared-prefix highlight. Compare the recorded text and conditions before drawing conclusions from this pair.'}</p></div>
    <div className="grid gap-4 lg:grid-cols-2">{([{ side: 'A', session: a }, { side: 'B', session: b }]).map(({ side, session }) => <article key={side} className={`${PANEL} p-5`}><h4 className="font-medium text-slate-100">Session {side}</h4><p className="mt-1 text-xs text-slate-500">{session.checkpoint.name} · seed {session.seed} · {session.device} · {session.steps.length}/{session.max_new_tokens} generated tokens</p><p className="mt-4 text-xs text-slate-500">Prompt</p><p className="mt-1 whitespace-pre-wrap break-words text-sm text-slate-300">{session.prompt}</p><p className="mt-4 text-xs text-slate-500">Continuation</p><p className="mt-1 min-h-16 whitespace-pre-wrap break-words rounded-lg bg-slate-950/70 p-3 text-sm leading-7 text-slate-200">{session.continuation || 'No visible continuation recorded yet.'}</p><div className="mt-3 flex flex-wrap gap-1.5" aria-label={`Session ${side} generated token IDs`}>{session.steps.map((step, index) => <span key={index} title={`Token ${index + 1} · ID ${step.chosen.token_id}`} className={`rounded border px-2 py-1 font-mono text-xs ${index < common ? 'border-sky-400/30 bg-sky-400/10 text-sky-200' : diverged && index === common ? 'border-amber-400/50 bg-amber-400/10 text-amber-200' : 'border-slate-700 text-slate-400'}`}>{tokenLabel(step.chosen.text)}<span className="ml-1 text-[10px] opacity-60">#{step.chosen.token_id}</span></span>)}</div><p className="mt-4 text-xs leading-5 text-slate-500">{stopExplanation(session)}</p></article>)}</div>
    <details className="rounded-xl border border-slate-800 p-4"><summary className="cursor-pointer text-sm text-slate-400">Comparison checks and setting differences</summary><div className="mt-4 overflow-x-auto"><table className="w-full min-w-[480px] text-left text-xs"><thead className="text-slate-500"><tr><th className="p-2" scope="col">Condition</th><th className="p-2" scope="col">Result</th><th className="p-2" scope="col">Details</th></tr></thead><tbody>{comparison.comparability.checks.map(check => <tr key={check.id} className="border-t border-slate-800"><th className="p-2 font-normal text-slate-300" scope="row">{check.label}</th><td className="p-2 text-slate-400">{check.match === true ? 'Match' : check.match === false ? 'Different' : 'Not recorded'}</td><td className="p-2 text-slate-500">{check.detail || (check.match === true ? 'Recorded values match.' : check.match === false ? 'Recorded values differ.' : 'Not recorded.')}</td></tr>)}</tbody></table></div>{comparison.settings_differences.length > 0 && <div className="mt-4 overflow-x-auto"><table className="w-full min-w-[400px] text-left text-xs"><thead className="text-slate-500"><tr><th className="p-2" scope="col">Setting</th><th className="p-2" scope="col">A</th><th className="p-2" scope="col">B</th></tr></thead><tbody>{comparison.settings_differences.map(row => <tr key={row.field} className="border-t border-slate-800"><th className="p-2 font-normal text-slate-300" scope="row">{row.field}</th><td className="p-2 text-slate-400">{JSON.stringify(row.a)}</td><td className="p-2 text-slate-400">{JSON.stringify(row.b)}</td></tr>)}</tbody></table></div>}</details>
  </div>
}

export default function SamplingExperiment({ onBack }: { onBack: () => void }) {
  const [descriptor, setDescriptor] = useState<SamplingDescriptor | null>(null)
  const [checkpoints, setCheckpoints] = useState<SamplingCheckpointChoice[]>([])
  const [sessions, setSessions] = useState<SamplingSessionSummary[]>([])
  const [checkpointId, setCheckpointId] = useState('')
  const [devices, setDevices] = useState<LearningDevice[]>([])
  const [device, setDevice] = useState<LearningDevice>('cpu')
  const [prompt, setPrompt] = useState('Ada finds')
  const [seed, setSeed] = useState(42)
  const [budget, setBudget] = useState(32)
  const [settings, setSettings] = useState<SamplingSettings>({ temperature: .8, top_k: 0, top_p: .9 })
  const [firstId, setFirstId] = useState(() => initial('session'))
  const [secondId, setSecondId] = useState(() => initial('compare'))
  const [side, setSide] = useState<'A' | 'B'>(() => initial('active') === 'B' ? 'B' : 'A')
  const [first, setFirst] = useState<SamplingSession | null>(null)
  const [second, setSecond] = useState<SamplingSession | null>(null)
  const [preview, setPreview] = useState<SamplingPreview | null>(null)
  const [shownStep, setShownStep] = useState<number | null>(null)
  const [comparison, setComparison] = useState<SamplingComparison | null>(null)
  const [comparisonError, setComparisonError] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState('')
  const [loadingSession, setLoadingSession] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const [deleteId, setDeleteId] = useState('')
  const mounted = useRef(true)
  const settingsEdited = useRef(false)
  const active = side === 'B'
    ? second?.session_id === secondId ? second : null
    : first?.session_id === firstId ? first : null
  const activeId = active?.session_id || ''
  const currentSelection = useRef({ A: firstId, B: secondId })
  currentSelection.current = { A: firstId, B: secondId }
  const currentActive = useRef(activeId)
  currentActive.current = activeId

  useEffect(() => {
    mounted.current = true
    let current = true
    getSamplingDescriptor().then(value => { if (current) { setDescriptor(value); if (!settingsEdited.current) setSettings(value.default_settings) } }).catch(err => { if (current) setError(errMessage(err)) })
    getSamplingCheckpoints().then(value => {
      if (!current) return
      setCheckpoints(value.checkpoints); setDevices(value.available_devices); setDevice(value.default_device)
      const requestedRun = initial('run')
      setCheckpointId(previous => previous || value.checkpoints.find(checkpoint => checkpoint.run_id === requestedRun)?.id || value.checkpoints[0]?.id || '')
    }).catch(err => { if (current) setError(errMessage(err)) })
    listSamplingSessions().then(value => { if (current) setSessions(value) }).catch(err => { if (current) setError(errMessage(err)) })
    return () => { current = false; mounted.current = false }
  }, [refresh])

  useEffect(() => {
    const change = () => { setFirstId(initial('session')); setSecondId(initial('compare')); setSide(initial('active') === 'B' ? 'B' : 'A') }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    let current = true
    if (!firstId) { setFirst(null); setLoadingSession(false); return }
    setLoadingSession(true); setFirst(previous => previous?.session_id === firstId ? previous : null)
    getSamplingSession(firstId).then(value => { if (current) { setFirst(value); setLoadingSession(false) } }).catch(err => { if (current) { setError(`Could not load session A: ${errMessage(err)}`); setLoadingSession(false) } })
    return () => { current = false }
  }, [firstId, refresh])
  useEffect(() => {
    let current = true
    if (!secondId) { setSecond(null); return }
    setSecond(previous => previous?.session_id === secondId ? previous : null)
    getSamplingSession(secondId).then(value => { if (current) setSecond(value) }).catch(err => { if (current) setError(`Could not load session B: ${errMessage(err)}`) })
    return () => { current = false }
  }, [secondId, refresh])
  useEffect(() => {
    const saved = active?.steps[active.steps.length - 1]?.settings
    if (saved) { settingsEdited.current = true; setSettings(saved) }
  }, [activeId])
  useEffect(() => {
    setPreview(null)
    setShownStep(active?.steps.length ? active.steps.length - 1 : null)
  }, [activeId, active?.updated_at, active?.generated_token_ids.length])
  useEffect(() => {
    let current = true
    setComparison(null); setComparisonError('')
    if (!firstId || !secondId || firstId === secondId) return
    compareSamplingSessions(firstId, secondId).then(value => { if (current) setComparison(value) }).catch(err => { if (current) setComparisonError(errMessage(err)) })
    return () => { current = false }
  }, [firstId, secondId, first?.updated_at, second?.updated_at, refresh])

  function remember(session: SamplingSession, target: 'A' | 'B') {
    if (currentSelection.current[target] === session.session_id) (target === 'A' ? setFirst : setSecond)(session)
    setSessions(previous => [session, ...previous.filter(item => item.session_id !== session.session_id)])
  }
  function selectSession(id: string, target: 'A' | 'B') {
    setError(''); setNotice('')
    if (target === 'A') { setFirstId(id); setSide('A'); persist(id, secondId, 'A') }
    else { setSecondId(id); persist(firstId, id, side) }
  }
  function workOn(target: 'A' | 'B') { setSide(target); persist(firstId, secondId, target); setNotice('') }
  const validSetup = checkpointId && prompt.trim() && prompt.length <= 2000 && Number.isInteger(seed) && seed >= 0 && seed <= 2147483647 && Number.isInteger(budget) && budget >= 1 && budget <= 64
  async function openSession(matchingB = false) {
    if (busy || (!matchingB && !validSetup) || (matchingB && !first)) return
    setBusy(matchingB ? 'create-b' : 'create'); setError(''); setNotice('')
    try {
      const value = await createSamplingSession(matchingB && first ? { checkpoint_id: first.checkpoint.id, prompt: first.prompt, seed: first.seed, max_new_tokens: first.max_new_tokens, device: first.device }
        : { checkpoint_id: checkpointId, prompt, seed, max_new_tokens: budget, device })
      if (!mounted.current) return
      if (matchingB) { setSecondId(value.session_id); setSecond(value); setSide('B'); persist(firstId, value.session_id, 'B') }
      else { setFirstId(value.session_id); setFirst(value); setSide('A'); persist(value.session_id, secondId, 'A') }
      setSessions(previous => [value, ...previous.filter(item => item.session_id !== value.session_id)])
      setNotice(matchingB ? 'Session B is ready with the same checkpoint, prompt, seed and budget. Change its sampling controls, then preview or generate explicitly.' : 'Session A is ready. Preview the probabilities or choose the next token explicitly.')
    } catch (err) { if (mounted.current) setError(errMessage(err)) }
    finally { if (mounted.current) setBusy('') }
  }
  async function inspect() {
    if (!active || active.status !== 'ready' || busy || loadingSession || !validSamplingSettings(settings)) return
    const id = active.session_id
    setBusy('preview'); setError('')
    try {
      const value = await previewSamplingSession(id, settings)
      if (!mounted.current || currentActive.current !== id) return
      setPreview(value); setShownStep(null)
      setNotice('Preview updated. No token was generated and the random generator was not advanced.')
    } catch (err) { if (mounted.current) setError(errMessage(err)) }
    finally { if (mounted.current) setBusy('') }
  }
  async function advance(continuation = false) {
    if (!active || active.status !== 'ready' || busy || loadingSession || !validSamplingSettings(settings)) return
    const id = active.session_id, target = side
    setBusy(continuation ? 'generate' : 'step'); setError(''); setNotice('')
    try {
      const value = continuation ? await generateSamplingSession(id, { ...settings, max_new_tokens: Math.max(1, active.max_new_tokens - active.steps.length) }) : await stepSamplingSession(id, settings)
      if (!mounted.current) return
      remember(value, target)
      if (currentActive.current === id) { setPreview(null); setShownStep(value.steps.length ? value.steps.length - 1 : null) }
    } catch (err) { if (mounted.current) setError(errMessage(err)) }
    finally { if (mounted.current) setBusy('') }
  }
  async function importRecipe(file?: File) {
    if (!file) return
    setError(''); setNotice('')
    if (file.size > 65536) { setError('The recipe must be 64 KB or smaller.'); return }
    try {
      const preset = parseSamplingPreset(await readFile(file))
      if (!mounted.current) return
      setPrompt(preset.prompt); setSeed(preset.seed); setBudget(preset.max_new_tokens)
      settingsEdited.current = true
      setSettings({ temperature: preset.temperature, top_k: preset.top_k, top_p: preset.top_p })
      setNotice('Recipe loaded without opening a session or generating tokens. Choose a recorded checkpoint and device, then open a session explicitly.')
    } catch (err) { if (mounted.current) setError(errMessage(err)) }
  }
  async function removeSession() {
    if (!deleteId || busy) return
    setBusy('delete'); setError('')
    try {
      await deleteSamplingSession(deleteId)
      if (!mounted.current) return
      const nextFirst = firstId === deleteId ? '' : firstId
      const nextSecond = secondId === deleteId ? '' : secondId
      const nextSide = side === 'A' && !nextFirst && nextSecond ? 'B' : side === 'B' && !nextSecond ? 'A' : side
      if (!nextFirst) { setFirstId(''); setFirst(null) }
      if (!nextSecond) { setSecondId(''); setSecond(null) }
      setSessions(previous => previous.filter(session => session.session_id !== deleteId))
      setSide(nextSide); persist(nextFirst, nextSecond, nextSide); setDeleteId('')
      setNotice('Saved sampling session deleted. Its trained checkpoint remains available.')
    } catch (err) { if (mounted.current) setError(errMessage(err)) }
    finally { if (mounted.current) setBusy('') }
  }
  const trace: SamplingPreview | SamplingStep | null = preview || (active && shownStep != null ? active.steps[shownStep] || null : null)
  const ready = active?.status === 'ready'
  return <div className="min-h-screen bg-slate-950 text-slate-200">
    <header className="border-b border-slate-800 bg-slate-900/60"><div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6"><button onClick={onBack} className="flex items-center gap-2 rounded-lg px-2 py-1 text-sm text-slate-400 hover:text-white"><ArrowLeft size={16} />Back to Learn</button><span className="flex items-center gap-2 text-sm font-medium"><FlaskConical size={18} className="text-accent" />LLM Lab · Sampling experiment</span><a href="https://www.thelastserver.com/understanding-ai/#experiment-sampling" target="_blank" rel="noreferrer" className="flex items-center gap-2 text-sm text-accent hover:underline"><BookOpen size={15} />Understand sampling<ExternalLink size={12} /></a></div></header>
    <main className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">
      <section className="max-w-3xl"><p className="mb-3 text-xs font-medium uppercase tracking-[.18em] text-accent">Inspect one choice at a time</p><h1 className="text-3xl font-semibold tracking-tight text-slate-50 sm:text-4xl">How does the model choose the next token?</h1><p className="mt-4 text-base leading-7 text-slate-400">A language model assigns probabilities to possible next tokens. Choose one, add it to the text, then repeat: this is generation. Use a checkpoint already trained in the Lab to inspect these choices one at a time. Sampling uses the saved weights; it does not train the model.</p></section>
      {error && <div role="alert" className="rounded-xl border border-red-500/30 bg-red-950/30 p-4 text-sm text-red-200">{error}<button onClick={() => { setError(''); setRefresh(value => value + 1) }} className="ml-3 underline">Reload saved data</button></div>}
      {notice && <p role="status" className="rounded-xl border border-accent/30 bg-accent/5 p-4 text-sm text-accent">{notice}</p>}
      <section className={`${PANEL} p-5 sm:p-6`} aria-labelledby="sampling-setup"><p className="text-xs font-medium uppercase tracking-widest text-slate-500">01 · Choose the fixed starting point</p><h2 id="sampling-setup" className="mt-2 text-xl font-semibold">A checkpoint, a prompt and a seed</h2><div className="mt-5 grid gap-5 lg:grid-cols-2"><div className="space-y-4"><label className="block space-y-1.5 text-sm text-slate-400"><span>Recorded checkpoint</span><select value={checkpointId} onChange={event => setCheckpointId(event.target.value)} disabled={Boolean(busy)} className={FIELD}><option value="">Choose a checkpoint from a recorded run</option>{checkpoints.map(checkpoint => <option key={checkpoint.id} value={checkpoint.id}>{checkpoint.name} · run {checkpoint.run_id.slice(0, 8)} · {checkpoint.size_mb.toLocaleString('en-US', { maximumFractionDigits: 1 })} MB</option>)}</select></label>{checkpoints.length === 0 && <p className="text-xs leading-5 text-slate-500">Train a small model first, then return to select its saved checkpoint. <a href="#experiment=small-model-learning" className="text-accent underline">Open the first learning experiment</a>. No model is downloaded or imported here.</p>}<label className="block space-y-1.5 text-sm text-slate-400"><span>Prompt for a new session</span><textarea value={prompt} onChange={event => setPrompt(event.target.value)} maxLength={2000} disabled={Boolean(busy)} rows={3} className={FIELD} /></label></div><div className="space-y-4"><div className="grid gap-4 sm:grid-cols-2"><label className="space-y-1.5 text-sm text-slate-400"><span>Session seed</span><input type="number" min="0" max="2147483647" value={Number.isNaN(seed) ? '' : seed} onChange={event => setSeed(event.target.value === '' ? NaN : Number(event.target.value))} disabled={Boolean(busy)} className={FIELD} /></label><label className="space-y-1.5 text-sm text-slate-400"><span>Generation budget</span><input type="number" min="1" max="64" value={Number.isNaN(budget) ? '' : budget} onChange={event => setBudget(event.target.value === '' ? NaN : Number(event.target.value))} disabled={Boolean(busy)} className={FIELD} /></label></div><label className="block space-y-1.5 text-sm text-slate-400"><span>Compute device</span><select value={device} onChange={event => setDevice(event.target.value as LearningDevice)} disabled={Boolean(busy) || !devices.length} className={FIELD}>{devices.map(value => <option key={value} value={value}>{value === 'cuda' ? 'NVIDIA GPU' : 'CPU'}</option>)}</select></label><p className="text-xs leading-5 text-slate-500">The budget counts new tokens, not words. The same seed makes the random selections repeatable when checkpoint, prompt and sampling settings also match.</p><div className="flex flex-wrap gap-3"><button onClick={() => void openSession()} disabled={Boolean(busy) || !validSetup || !descriptor} className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-accent-dim disabled:opacity-40"><Play size={15} />{busy === 'create' ? 'Opening…' : 'Open sampling session'}</button><label className={`${BUTTON} cursor-pointer ${busy ? 'pointer-events-none opacity-40' : ''}`}><Upload size={15} />Import recipe<input type="file" aria-label="Import sampling recipe" accept="application/json,.json" className="sr-only" disabled={Boolean(busy)} onChange={event => { void importRecipe(event.target.files?.[0]); event.target.value = '' }} /></label></div></div></div></section>
      <section aria-labelledby="sampling-work" className="space-y-4"><div className="flex flex-wrap items-end justify-between gap-4"><div><p className="text-xs font-medium uppercase tracking-widest text-slate-500">02 · Inspect, then choose</p><h2 id="sampling-work" className="mt-2 text-xl font-semibold">Step through the continuation</h2></div><span className="rounded-full border border-accent/30 bg-accent/5 px-3 py-1.5 text-xs text-accent">Working on session {side}</span></div><div className="grid gap-4 lg:grid-cols-2">{([{ label: 'A', id: firstId }, { label: 'B', id: secondId }] as const).map(item => <div key={item.label} className={`${PANEL} p-4`}><label className="block space-y-1.5 text-sm text-slate-400"><span>Session {item.label}</span><select value={item.id} disabled={Boolean(busy)} onChange={event => selectSession(event.target.value, item.label)} className={FIELD}><option value="">Choose a recorded session</option>{item.id && !sessions.some(session => session.session_id === item.id) && <option value={item.id}>{item.id.slice(0, 12)} · selected from link</option>}{sessions.map(session => <option key={session.session_id} value={session.session_id}>{sessionName(session)}</option>)}</select></label><button onClick={() => workOn(item.label)} disabled={Boolean(busy) || !(item.label === 'A' ? first : second) || side === item.label} className={`${BUTTON} mt-3 py-2 text-xs`}>Work on {item.label}</button><button onClick={() => setDeleteId(item.id)} disabled={Boolean(busy) || !item.id} aria-label={`Delete session ${item.label}`} className="ml-3 text-xs text-slate-500 hover:text-red-300 disabled:opacity-40">Delete saved session</button></div>)}</div>
        {deleteId && <div role="alert" className="flex flex-wrap items-center gap-3 rounded-xl border border-red-500/30 bg-red-950/20 p-4 text-sm text-red-200"><span>Delete saved session {deleteId.slice(0, 12)} and its token history?</span><button onClick={() => void removeSession()} disabled={Boolean(busy)} className="rounded border border-red-500/40 px-3 py-1.5 disabled:opacity-40">Delete session</button><button onClick={() => setDeleteId('')} disabled={Boolean(busy)} className="underline">Cancel</button></div>}
        {loadingSession && <p role="status" className="text-sm text-slate-400">Loading the saved session…</p>}
        {active ? <>
          <div className={`${PANEL} p-5 sm:p-6`}><div className="flex flex-wrap items-start justify-between gap-4"><div><h3 className="font-medium text-slate-100">Session {side} · {active.checkpoint.name}</h3><p className="mt-1 text-xs leading-5 text-slate-500">Checkpoint update {active.checkpoint.step ?? 'not recorded'} · seed {active.seed} · {active.device} · context {active.prompt_token_ids.length + active.generated_token_ids.length}/{active.checkpoint.context_length} tokens</p></div>{active.status === 'completed' && <span className="flex items-center gap-1.5 text-xs text-accent"><CheckCircle2 size={15} />Session stopped</span>}</div><p className="mt-4 text-xs text-slate-500">Prompt · {active.prompt_token_ids.length} tokens</p><p className="mt-1 whitespace-pre-wrap break-words text-sm leading-6 text-slate-300">{active.prompt}</p><p className="mt-4 text-xs text-slate-500">Generated continuation · {active.generated_token_ids.length}/{active.max_new_tokens} token budget</p><p className="mt-2 min-h-16 whitespace-pre-wrap break-words rounded-xl bg-slate-950/70 p-4 text-base leading-8 text-slate-100">{active.continuation || 'No visible continuation generated yet.'}</p><p className="mt-3 text-xs leading-5 text-slate-400">{stopExplanation(active)}</p>{active.steps.length > 0 && <div className="mt-4"><p className="mb-2 text-xs text-slate-500">Select a generated token to inspect the saved probabilities used for its choice.</p><div className="flex flex-wrap gap-1.5">{active.steps.map((step, index) => <button key={index} onClick={() => { setShownStep(index); setPreview(null) }} disabled={Boolean(busy)} aria-label={`Inspect token ${index + 1}: ID ${step.chosen.token_id}`} className={`rounded-lg border px-2 py-1.5 text-left font-mono text-xs ${shownStep === index && !preview ? 'border-accent/50 bg-accent/10 text-accent' : 'border-slate-700 text-slate-400 hover:border-slate-500'}`}><span className="mr-1.5 text-[10px] opacity-60">{index + 1}</span>{tokenLabel(step.chosen.text)}</button>)}</div></div>}<details className="mt-4 text-xs text-slate-500"><summary className="cursor-pointer">Prompt token IDs and checkpoint identity</summary><p className="mt-2 break-all font-mono">{active.prompt_token_ids.join(', ')}</p><p className="mt-2">Checkpoint weights: {active.checkpoint.weights_sha256?.slice(0, 16) || 'not recorded'}… · tokenizer: {active.checkpoint.tokenizer_sha256?.slice(0, 16) || 'not recorded'}…</p></details></div>
          <div className={`${PANEL} p-5 sm:p-6`}><h3 className="font-medium text-slate-100">Sampling controls for session {side}</h3><div className="mt-5 grid gap-5 md:grid-cols-3">{([{ key: 'temperature', label: 'Temperature', min: 0, max: 3, step: .05, note: '0 chooses the highest-scoring token. Values above 0 reshape the probability distribution.' }, { key: 'top_k', label: 'Top-k', min: 0, max: 512, step: 1, note: 'Keep this many candidates with the highest scores. 0 disables this filter.' }, { key: 'top_p', label: 'Top-p', min: .01, max: 1, step: .01, note: 'Keep the smallest prefix of the remaining probability distribution that reaches this cumulative mass.' }] as const).map(control => <div key={control.key}><label className="text-sm text-slate-300" htmlFor={`sampling-${control.key}`}>{control.label}</label><div className="mt-2 flex items-center gap-3"><input id={`sampling-${control.key}`} aria-label={control.label} type="range" min={control.min} max={control.max} step={control.step} value={settings[control.key]} disabled={Boolean(busy) || !ready} onChange={event => { settingsEdited.current = true; setSettings(value => ({ ...value, [control.key]: Number(event.target.value) })) }} className="min-w-0 flex-1 accent-emerald-400" /><input aria-label={`${control.label} value`} type="number" min={control.min} max={control.max} step={control.step} value={Number.isNaN(settings[control.key]) ? '' : settings[control.key]} disabled={Boolean(busy) || !ready} onChange={event => { settingsEdited.current = true; setSettings(value => ({ ...value, [control.key]: event.target.value === '' ? NaN : Number(event.target.value) })) }} className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-2 text-sm text-slate-100" /></div><p className="mt-2 text-xs leading-5 text-slate-500">{control.note}</p></div>)}</div><div className="mt-5 flex flex-wrap gap-3"><button onClick={() => void inspect()} disabled={Boolean(busy) || loadingSession || !ready || !validSamplingSettings(settings)} className={BUTTON}><RefreshCw size={15} />{busy === 'preview' ? 'Reading scores…' : 'Preview probabilities'}</button><button onClick={() => void advance()} disabled={Boolean(busy) || loadingSession || !ready || !validSamplingSettings(settings)} className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-accent-dim disabled:opacity-40"><ArrowRight size={15} />{busy === 'step' ? 'Selecting…' : 'Draw next token'}</button><button onClick={() => void advance(true)} disabled={Boolean(busy) || loadingSession || !ready || !validSamplingSettings(settings)} className={BUTTON}><Play size={15} />{busy === 'generate' ? 'Generating…' : 'Generate continuation'}</button></div><p className="mt-3 text-xs leading-5 text-slate-500">Preview changes no token and consumes no random draw. Draw chooses one token; Generate continues until EOS, the remaining budget or the context limit. Settings are saved separately for every generated token.</p></div>
          {trace ? <SamplingProbabilities key={`${active.session_id}:${preview ? 'preview' : shownStep}`} preview={trace} title={preview ? `Preview for generated token ${active.steps.length + 1}` : `Recorded choice for generated token ${(shownStep ?? 0) + 1}`} stale={!sameSettings(settings, trace.settings)} /> : <div className={`${PANEL} p-6 text-sm leading-6 text-slate-400`}>Choose Preview probabilities to inspect the next distribution without drawing, or Draw next token to record the first choice.</div>}
        </> : <div className={`${PANEL} p-6 text-sm leading-6 text-slate-400`}>Open a session above or select one from the saved history. Opening this page does not start inference.</div>}
      </section>
      <section className="space-y-4" aria-labelledby="sampling-comparison"><div className="flex flex-wrap items-end justify-between gap-4"><div><p className="text-xs font-medium uppercase tracking-widest text-slate-500">03 · Change the sampling, keep the model</p><h2 id="sampling-comparison" className="mt-2 text-xl font-semibold">Compare continuations A/B</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-slate-400">Generate A, create a matching B, then change B’s controls and generate it explicitly. Each selection above retains its saved history; Work on A/B chooses which session receives the next preview or draw.</p></div><button onClick={() => void openSession(true)} disabled={Boolean(busy) || !first} className={BUTTON}><Copy size={15} />Create matching session B</button></div>{firstId && firstId === secondId && <p role="status" className="text-sm text-amber-200">Choose two different sessions to compare continuations.</p>}{comparisonError && <p role="alert" className="rounded-lg border border-red-500/30 bg-red-950/20 p-4 text-sm text-red-200">{comparisonError}</p>}{comparison ? <ContinuationComparison comparison={comparison} /> : firstId && secondId && firstId !== secondId ? <p className="text-sm text-slate-500">Loading the recorded comparison…</p> : <p className="text-sm text-slate-500">Select a second saved session or create a matching B. Creating B does not generate its continuation.</p>}</section>
      <section className="grid gap-3 md:grid-cols-3">{[{ id: 'experiment-sampling', title: 'Sampling and the next token', text: 'Read what temperature and the filters change in the selection process.' }, { id: 'tech-bpe', title: 'A token is not a word', text: 'Understand the text pieces and IDs that appear in the recorded trace.' }, { id: 'tech-transformer', title: 'Where the scores come from', text: 'Follow the model’s computation before the sampling step.' }].map(concept => <a key={concept.id} href={`https://www.thelastserver.com/understanding-ai/#${concept.id}`} target="_blank" rel="noreferrer" className={`${PANEL} p-5 hover:border-accent/40`}><h3 className="flex items-center justify-between gap-3 text-sm font-semibold text-accent">{concept.title}<ExternalLink size={13} /></h3><p className="mt-2 text-xs leading-6 text-slate-400">{concept.text}</p></a>)}</section>
    </main>
  </div>
}
