import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, BookOpen, ExternalLink, RefreshCw, ScanEye, Upload } from 'lucide-react'
import { errMessage } from '../services/api'
import type { LearningDevice } from '../services/learning'
import { getSamplingCheckpoints, type SamplingCheckpointChoice } from '../services/sampling'
import { CONTEXT_ATTENTION_EXPERIMENT_ID, createContextAttentionObservation, deleteContextAttentionObservation, getContextAttentionDescriptor, getContextAttentionMetadata, getContextAttentionObservation, listContextAttentionObservations, parseContextAttentionRecipe, type ContextAttentionDescriptor, type ContextAttentionMetadata, type ContextAttentionObservation, type ContextAttentionSummary, type ContextResult } from '../services/contextAttention'
import AttentionInspector from './AttentionInspector'

const PANEL = 'rounded-2xl border border-slate-800 bg-slate-900/60'
const FIELD = 'w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-slate-200 disabled:opacity-50'
const BUTTON = 'inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700 px-3 py-2.5 text-sm text-slate-300 hover:border-slate-500 disabled:opacity-40'
const initial = (key: string) => new URLSearchParams(window.location.hash.slice(1)).get(key) || ''
function initialQuery(key: string) { const value = initial(key); return value && /^\d+$/.test(value) ? Number(value) : null }
function persist(id: string, queryA: number | null, queryB: number | null) {
  const params = new URLSearchParams({ experiment: CONTEXT_ATTENTION_EXPERIMENT_ID })
  if (id) params.set('observation', id)
  if (id && queryA != null) params.set('query_a', String(queryA))
  if (id && queryB != null) params.set('query_b', String(queryB))
  window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}#${params}`)
}
const deviceKind = (value?: string): LearningDevice | null => value?.startsWith('cuda') ? 'cuda' : value === 'cpu' ? 'cpu' : null
const last = (values: number[]) => values[values.length - 1] ?? null
const normalizeQuery = (context: ContextResult, query: number | null) => query != null && context.attention.query_positions.includes(query) ? query : last(context.attention.query_positions)
const percent = (value: number) => Number.isFinite(value) ? value > 0 && value < .0001 ? '<0.01%' : `${(value * 100).toLocaleString('en-US', { maximumFractionDigits: 2 })}%` : 'Not recorded'
function NextTokenPredictions({ context, label, query, onQueryChange }: { context: ContextResult; label: string; query: number; onQueryChange: (position: number) => void }) {
  const [limit, setLimit] = useState(8)
  const prediction = context.predictions_by_position?.find(item => item.position === query)
  const candidates = [...(prediction?.candidates || [])].sort((a, b) => b.base_probability - a.base_probability).slice(0, limit)
  const mass = Math.max(0, 1 - candidates.reduce((sum, token) => sum + token.base_probability, 0))
  return <div className={`${PANEL} p-4 sm:p-5`}><div className="flex flex-wrap items-start justify-between gap-3"><div><h3 className="font-semibold text-slate-100">Next-token probabilities · {label} · query {query}</h3><p className="mt-1 text-xs leading-5 text-slate-500">After positions 0–{query}, predict position {query + 1}. These are the whole model’s probabilities at temperature 1, without sampling filters.</p></div><label className="text-xs text-slate-400">Candidates<select aria-label={`Candidate rows · ${label}`} value={limit} onChange={event => setLimit(Number(event.target.value))} className="ml-2 rounded border border-slate-700 bg-slate-950 px-2 py-1"><option value="8">8</option><option value="16">16</option><option value="128">All recorded</option></select></label></div><label className="mt-4 block text-xs text-slate-400">Prediction query position · {label}<select aria-label={`Prediction query position · ${label}`} value={query} onChange={event => onQueryChange(Number(event.target.value))} className="ml-2 max-w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5">{context.tokens.map(token => <option key={token.position} value={token.position}>{token.position} · {JSON.stringify(token.text)}</option>)}</select></label>{prediction ? <><p className="mt-4 text-xs text-slate-500">Decoded prefix available to this prediction</p><p className="mt-1 whitespace-pre-wrap break-words rounded-lg bg-slate-950 p-3 text-sm text-slate-300">{prediction.decoded_prefix}</p><p className="mt-2 text-xs leading-5 text-slate-500">{context.tokens.some(token => token.position === query + 1) ? 'The next token is already present later in the recorded prompt, but the causal mask hides it from this position.' : 'This is the last prompt position: the next token would extend beyond the recorded prompt.'} No token is drawn here.</p><div className="mt-4 overflow-x-auto"><table className="w-full text-left text-xs"><caption className="sr-only">{label} real next-token predictions</caption><thead className="border-b border-slate-700 text-slate-500"><tr><th scope="col" className="p-2 font-normal">Token / ID</th><th scope="col" className="p-2 font-normal">Logit</th><th scope="col" className="min-w-32 p-2 font-normal">Probability</th></tr></thead><tbody>{candidates.map(token => <tr key={token.token_id} className="border-b border-slate-800"><th scope="row" className="max-w-48 p-2 font-normal"><code className="break-words text-slate-200">{JSON.stringify(token.text)}</code><span className="mt-1 block text-slate-500">ID {token.token_id}</span></th><td className="p-2 tabular-nums text-slate-400">{Number.isFinite(token.logit) ? token.logit.toFixed(3) : 'Not recorded'}</td><td className="p-2"><div className="h-2 overflow-hidden rounded bg-slate-800"><div className="h-full rounded bg-sky-400" style={{ width: `${Math.max(0, Math.min(100, token.base_probability * 100))}%` }} /></div><span className="mt-1 block tabular-nums text-sky-200">{percent(token.base_probability)}</span></td></tr>)}</tbody></table></div><p className="mt-3 text-xs leading-5 text-slate-500">Showing {candidates.length} of {prediction.vocabulary_size} vocabulary tokens. Tokens not shown carry {percent(mass)} of the probability. Blue bars show probabilities, not attention weights.</p></> : <p className="mt-4 text-sm text-slate-500">Prediction for this position was not recorded.</p>}</div>
}
function readFile(file: File): Promise<string> { return new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(String(reader.result)); reader.onerror = () => reject(new Error('Could not read the recipe file.')); reader.readAsText(file, 'UTF-8') }) }

export default function ContextAttentionExperiment({ onBack }: { onBack: () => void }) {
  const [descriptor, setDescriptor] = useState<ContextAttentionDescriptor | null>(null)
  const [checkpoints, setCheckpoints] = useState<SamplingCheckpointChoice[]>([])
  const [checkpointStatus, setCheckpointStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  const [devices, setDevices] = useState<LearningDevice[]>([])
  const [checkpointId, setCheckpointId] = useState('')
  const [device, setDevice] = useState<LearningDevice>('cpu')
  const [metadata, setMetadata] = useState<ContextAttentionMetadata | null>(null)
  const [loadingMetadata, setLoadingMetadata] = useState(false)
  const [promptA, setPromptA] = useState('Ada finds a')
  const [promptB, setPromptB] = useState('Ada finds a red')
  const [layer, setLayer] = useState(0)
  const [head, setHead] = useState(0)
  const [observations, setObservations] = useState<ContextAttentionSummary[]>([])
  const [selectedId, setSelectedId] = useState(() => initial('observation'))
  const [observation, setObservation] = useState<ContextAttentionObservation | null>(null)
  const [queryA, setQueryA] = useState<number | null>(() => initialQuery('query_a'))
  const [queryB, setQueryB] = useState<number | null>(() => initialQuery('query_b'))
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const setupEdited = useRef(false)
  const deviceEdited = useRef(false)
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    let current = true
    setCheckpointStatus('loading')
    getContextAttentionDescriptor().then(value => { if (current) { setDescriptor(value); if (!setupEdited.current) { setPromptA(value.default_prompt_a); setPromptB(value.default_prompt_b) } } }).catch(err => { if (current) setError(errMessage(err)) })
    getSamplingCheckpoints().then(value => { if (current) { setCheckpoints(value.checkpoints); setCheckpointStatus('ready'); setDevices(value.available_devices); setDevice(previous => deviceEdited.current ? previous : value.default_device); const run = initial('run'); setCheckpointId(previous => previous || value.checkpoints.find(item => item.run_id === run)?.id || value.checkpoints[0]?.id || '') } }).catch(err => { if (current) { setCheckpointStatus('error'); setError(errMessage(err)) } })
    listContextAttentionObservations().then(value => { if (current) setObservations(value) }).catch(err => { if (current) setError(errMessage(err)) })
    return () => { current = false; mounted.current = false }
  }, [refresh])
  useEffect(() => {
    const change = () => { setSelectedId(initial('observation')); setQueryA(initialQuery('query_a')); setQueryB(initialQuery('query_b')) }
    window.addEventListener('hashchange', change); return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    let current = true
    setMetadata(null)
    if (!checkpointId) { setLoadingMetadata(false); return }
    setLoadingMetadata(true)
    getContextAttentionMetadata(checkpointId, device).then(value => { if (current) { setMetadata(value); setLoadingMetadata(false) } }).catch(err => { if (current) { setError(errMessage(err)); setLoadingMetadata(false) } })
    return () => { current = false }
  }, [checkpointId, device, refresh])
  function showObservation(value: ContextAttentionObservation) {
    setObservation(value)
  }
  useEffect(() => {
    let current = true
    setObservation(null); setConfirmDelete(false)
    if (!selectedId) { setLoading(false); return }
    setLoading(true)
    getContextAttentionObservation(selectedId).then(value => { if (current) { showObservation(value); setLoading(false) } }).catch(err => { if (current) { setError(`Could not load the saved observation: ${errMessage(err)}`); setLoading(false) } })
    return () => { current = false }
  }, [selectedId, refresh])
  const selectedLayer = metadata?.layers.find(item => item.index === layer)
  const validLayer = Boolean(selectedLayer && Number.isInteger(head) && head >= 0 && head < selectedLayer.heads)
  const validPrompts = promptA.trim() && promptB.trim() && promptA.length <= 2000 && promptB.length <= 2000
  const ready = Boolean(checkpointStatus === 'ready' && checkpointId && validPrompts && validLayer && metadata?.supported && !loadingMetadata && descriptor)
  const recorded = observation?.observation_id === selectedId ? observation : null
  const effectiveQueryA = recorded ? normalizeQuery(recorded.contexts.a, queryA) : null
  const effectiveQueryB = recorded ? normalizeQuery(recorded.contexts.b, queryB) : null
  useEffect(() => {
    if (!recorded || (queryA === effectiveQueryA && queryB === effectiveQueryB)) return
    setQueryA(effectiveQueryA); setQueryB(effectiveQueryB)
    persist(recorded.observation_id, effectiveQueryA, effectiveQueryB)
  }, [recorded, queryA, queryB, effectiveQueryA, effectiveQueryB])
  const stale = Boolean(recorded && (recorded.checkpoint.id !== checkpointId || recorded.contexts.a.prompt !== promptA || recorded.contexts.b.prompt !== promptB || recorded.layer !== layer || recorded.head !== head || ((deviceKind(recorded.checkpoint.device) || recorded.device) && (deviceKind(recorded.checkpoint.device) || recorded.device) !== device)))
  async function compare() {
    if (busy || !ready) return
    setBusy(true); setError(''); setNotice('')
    try {
      const value = await createContextAttentionObservation({ checkpoint_id: checkpointId, prompt_a: promptA, prompt_b: promptB, layer, head, device })
      if (!mounted.current) return
      setSelectedId(value.observation_id); showObservation(value)
      const a = last(value.contexts.a.attention.query_positions) ?? null, b = last(value.contexts.b.attention.query_positions) ?? null
      setQueryA(a); setQueryB(b); persist(value.observation_id, a, b)
      setObservations(previous => [{ observation_id: value.observation_id, checkpoint: value.checkpoint, layer: value.layer, head: value.head, created_at: value.created_at, prompt_a: value.contexts.a.prompt, prompt_b: value.contexts.b.prompt }, ...previous.filter(item => item.observation_id !== value.observation_id)])
      setNotice('Both contexts were measured and saved. Select a query position to explore the recorded attention matrix.')
    } catch (err) { if (mounted.current) setError(errMessage(err)) }
    finally { if (mounted.current) setBusy(false) }
  }
  async function importRecipe(file?: File) {
    if (!file) return
    setError(''); setNotice('')
    if (file.size > 65536) { setError('The recipe must be 64 KB or smaller.'); return }
    try { const recipe = parseContextAttentionRecipe(await readFile(file)); if (!mounted.current) return; setupEdited.current = true; setPromptA(recipe.prompt_a); setPromptB(recipe.prompt_b); setLayer(recipe.layer); setHead(recipe.head); setNotice('Recipe loaded. Choose a recorded checkpoint and device, then select Compare contexts to measure it. No observation was created.') }
    catch (err) { if (mounted.current) setError(errMessage(err)) }
  }
  async function removeObservation() {
    if (busy || !recorded) return
    setBusy(true); setError('')
    try { await deleteContextAttentionObservation(recorded.observation_id); if (!mounted.current) return; setObservations(previous => previous.filter(item => item.observation_id !== recorded.observation_id)); setSelectedId(''); setObservation(null); setConfirmDelete(false); setQueryA(null); setQueryB(null); persist('', null, null); setNotice('Saved observation deleted. Its trained checkpoint remains available.') }
    catch (err) { if (mounted.current) setError(errMessage(err)) }
    finally { if (mounted.current) setBusy(false) }
  }
  function changeQuery(side: 'a' | 'b', query: number) { if (side === 'a') setQueryA(query); else setQueryB(query); persist(selectedId, side === 'a' ? query : queryA, side === 'b' ? query : queryB) }
  return <div className="min-h-screen bg-slate-950 text-slate-200">
    <header className="border-b border-slate-800 bg-slate-900/60"><div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6"><button onClick={onBack} className="flex items-center gap-2 rounded-lg px-2 py-1 text-sm text-slate-400 hover:text-white"><ArrowLeft size={16} />Back to Learn</button><span className="flex items-center gap-2 text-sm font-medium"><ScanEye size={18} className="text-accent" />LLM Lab · Context and attention</span><a href="https://www.thelastserver.com/understanding-ai/#experiment-context-attention" target="_blank" rel="noreferrer" className="flex items-center gap-2 text-sm text-accent hover:underline"><BookOpen size={15} />Understand context and attention<ExternalLink size={12} /></a></div></header>
    <main className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6"><section className="max-w-3xl"><p className="mb-3 text-xs font-medium uppercase tracking-[.18em] text-accent">Discover · 03</p><h1 className="text-3xl font-semibold tracking-tight text-slate-50 sm:text-4xl">How does context change a prediction?</h1><p className="mt-4 text-base leading-7 text-slate-400">Keep the same trained model and change the text it reads. Compare actual next-token probabilities, then inspect how one attention head mixes information from earlier token positions.</p></section>
    {error && <div role="alert" className="rounded-xl border border-red-500/30 bg-red-950/30 p-4 text-sm text-red-200">{error}<button onClick={() => { setError(''); setRefresh(value => value + 1) }} className="ml-3 inline-flex items-center gap-1 underline"><RefreshCw size={12} />Reload saved data</button></div>}
    {notice && <p role="status" className="rounded-xl border border-accent/30 bg-accent/5 p-4 text-sm leading-6 text-accent">{notice}</p>}
    <section className={`${PANEL} p-5 sm:p-6`} aria-labelledby="context-setup"><h2 id="context-setup" className="text-xl font-semibold">Change the context, keep the model</h2><p className="mt-2 text-sm leading-6 text-slate-400">Replace a word or remove a fragment from Prompt B. Compare contexts records both prompts with the selected checkpoint, layer and head.</p><div className="mt-5 grid gap-4 md:grid-cols-2"><label className="block space-y-1.5 text-sm text-slate-400"><span>Recorded checkpoint</span><select value={checkpointId} onChange={event => { setupEdited.current = true; setCheckpointId(event.target.value) }} disabled={busy || checkpointStatus !== 'ready'} className={FIELD}><option value="">Choose a saved checkpoint</option>{checkpoints.map(item => <option key={item.id} value={item.id}>{item.name} · run {item.run_id.slice(0, 8)}</option>)}</select></label><label className="block space-y-1.5 text-sm text-slate-400"><span>Compute device</span><select value={device} onChange={event => { deviceEdited.current = true; setDevice(event.target.value as LearningDevice) }} disabled={busy || !devices.length} className={FIELD}>{devices.map(value => <option key={value} value={value}>{value === 'cuda' ? 'NVIDIA GPU' : 'CPU'}</option>)}</select></label></div>
    {checkpointStatus === 'loading' && <p role="status" className="mt-3 text-sm text-slate-400">Loading recorded checkpoints…</p>}
    {checkpointStatus === 'ready' && checkpoints.length === 0 && <p className="mt-3 text-sm leading-6 text-slate-400">No trained checkpoint is available. <a href="#experiment=small-model-learning" className="text-accent underline">Prepare the small model</a>, then return here to inspect it. Opening a learning experiment does not start training.</p>}
    <div className="mt-5 grid gap-4 lg:grid-cols-2">{([{ side: 'A', value: promptA, set: setPromptA }, { side: 'B', value: promptB, set: setPromptB }]).map(item => <label key={item.side} className="block space-y-1.5 text-sm text-slate-400"><span>Prompt {item.side}</span><textarea value={item.value} onChange={event => { setupEdited.current = true; item.set(event.target.value) }} maxLength={2000} rows={3} disabled={busy} className={FIELD} /></label>)}</div><button onClick={() => { setupEdited.current = true; setPromptB(promptA) }} disabled={busy} className="mt-3 text-xs text-accent hover:underline disabled:opacity-40">Copy A into B, then edit</button>
    <div className="mt-5 flex flex-wrap items-end gap-4"><label className="min-w-40 space-y-1.5 text-sm text-slate-400"><span>Layer</span><select value={layer} onChange={event => { setupEdited.current = true; setLayer(Number(event.target.value)); setHead(0) }} disabled={busy || loadingMetadata || !metadata?.supported} className={FIELD}>{metadata?.layers.map(item => <option key={item.index} value={item.index}>Layer {item.index + 1} · {item.mechanism}</option>)}{!metadata?.layers.some(item => item.index === layer) && <option value={layer}>Layer {layer + 1}{metadata ? ' · unavailable' : ''}</option>}</select></label><label className="min-w-32 space-y-1.5 text-sm text-slate-400"><span>Head</span><select value={head} onChange={event => { setupEdited.current = true; setHead(Number(event.target.value)) }} disabled={busy || loadingMetadata || !metadata?.supported} className={FIELD}>{Array.from({ length: selectedLayer?.heads || 0 }, (_, index) => <option key={index} value={index}>Head {index + 1}</option>)}{(!selectedLayer || head >= selectedLayer.heads) && <option value={head}>Head {head + 1}{metadata ? ' · unavailable' : ''}</option>}</select></label><button onClick={() => void compare()} disabled={busy || !ready} className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-accent-dim disabled:opacity-40"><ScanEye size={16} />{busy ? 'Measuring both contexts…' : 'Compare contexts'}</button><label className={`${BUTTON} cursor-pointer ${busy ? 'pointer-events-none opacity-40' : ''}`}><Upload size={15} />Import recipe<input type="file" aria-label="Import context and attention recipe" accept="application/json,.json" className="sr-only" disabled={busy} onChange={event => { void importRecipe(event.target.files?.[0]); event.target.value = '' }} /></label></div>
    {loadingMetadata && <p className="mt-3 text-xs text-slate-500">Reading checkpoint architecture…</p>}{metadata && !metadata.supported && <p role="alert" className="mt-3 text-sm text-amber-200">{metadata.unsupported_reason || 'This checkpoint does not expose a supported causal attention head.'}</p>}{metadata?.supported && !validLayer && <p role="alert" className="mt-3 text-sm text-amber-200">Choose a layer and head available in this checkpoint.</p>}<p className="mt-4 text-xs leading-5 text-slate-500">Each context can contain up to {metadata?.max_observation_tokens ?? descriptor?.max_observation_tokens ?? 'the supported number of'} tokens. The actual tokenization is shown after measurement; a token can be a word fragment, punctuation or bytes. Nothing is trained, downloaded or sampled.</p></section>
    <section className="space-y-4" aria-labelledby="context-observations"><div className="flex flex-wrap items-end justify-between gap-4"><div><h2 id="context-observations" className="text-xl font-semibold">Explore a recorded observation</h2><p className="mt-2 text-sm text-slate-400">A/B token positions are independent. Different text can produce a different number of tokens.</p></div><label className="w-full max-w-md text-xs text-slate-400">Saved observation<select aria-label="Saved observation" value={selectedId} disabled={busy} onChange={event => { setSelectedId(event.target.value); setQueryA(null); setQueryB(null); setNotice(''); persist(event.target.value, null, null) }} className={`${FIELD} mt-1.5`}><option value="">Choose a saved observation</option>{selectedId && !observations.some(item => item.observation_id === selectedId) && <option value={selectedId}>{selectedId.slice(0, 12)} · selected from link</option>}{observations.map(item => <option key={item.observation_id} value={item.observation_id}>{item.prompt_a?.slice(0, 22) || item.checkpoint.name} → {item.prompt_b?.slice(0, 22) || 'Prompt B'} · layer {item.layer + 1}, head {item.head + 1} · {item.observation_id.slice(0, 8)}</option>)}</select></label></div>
    {loading && <p role="status" className="text-sm text-slate-400">Loading the saved observation…</p>}
    {recorded ? <><div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4 text-xs leading-6 text-slate-400">Recorded checkpoint: <span className="text-slate-200">{recorded.checkpoint.name}</span> · update {recorded.checkpoint.step ?? 'not recorded'} · layer {recorded.layer + 1}, head {recorded.head + 1} · attention path: {recorded.protocol.attention_path}.<br />Measured on {recorded.checkpoint.device_name || recorded.checkpoint.device || recorded.device || 'device not recorded'} · {recorded.checkpoint.dtype || 'precision not recorded'}.<br />Choose an earlier query to reveal the future positions hidden by the causal mask. Changing the layer or head above requires a new Compare contexts measurement.<button onClick={() => { setupEdited.current = true; setCheckpointId(recorded.checkpoint.id); setPromptA(recorded.contexts.a.prompt); setPromptB(recorded.contexts.b.prompt); setLayer(recorded.layer); setHead(recorded.head); const savedDevice = deviceKind(recorded.checkpoint.device) || recorded.device; if (savedDevice) { deviceEdited.current = true; setDevice(savedDevice) } setNotice('The saved setup is ready to edit. Select Compare contexts to record a new observation.') }} disabled={busy} className="mt-2 block text-accent hover:underline disabled:opacity-40">Use this observation’s setup</button></div>{stale && <p role="status" className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-4 text-sm leading-6 text-amber-200">The setup has changed. The results below still belong to the saved prompts and attention head printed here. Select Compare contexts to measure the new setup.</p>}
      <div className="grid gap-4 lg:grid-cols-2">{(['a', 'b'] as const).map(side => <article key={side} className={`${PANEL} p-4 sm:p-5`}><h3 className="font-semibold text-slate-200">Recorded prompt {side.toUpperCase()}</h3><p className="mt-3 whitespace-pre-wrap break-words text-sm leading-7 text-slate-300">{recorded.contexts[side].prompt}</p><p className="mt-3 text-xs text-slate-500">{recorded.contexts[side].tokens.length} tokens · measured in {recorded.contexts[side].elapsed_seconds.toLocaleString('en-US', { maximumFractionDigits: 3 })} s</p></article>)}</div>
      <div className="grid gap-4 xl:grid-cols-2"><NextTokenPredictions context={recorded.contexts.a} label="A" query={effectiveQueryA ?? 0} onQueryChange={query => changeQuery('a', query)} /><NextTokenPredictions context={recorded.contexts.b} label="B" query={effectiveQueryB ?? 0} onQueryChange={query => changeQuery('b', query)} /></div>
      <div className="grid items-start gap-4 xl:grid-cols-2"><AttentionInspector key={`${recorded.observation_id}:a`} context={recorded.contexts.a} label="A" query={effectiveQueryA ?? 0} onQueryChange={query => changeQuery('a', query)} /><AttentionInspector key={`${recorded.observation_id}:b`} context={recorded.contexts.b} label="B" query={effectiveQueryB ?? 0} onQueryChange={query => changeQuery('b', query)} /></div>
      <button onClick={() => setConfirmDelete(true)} disabled={busy} className="text-xs text-slate-500 hover:text-red-300 disabled:opacity-40">Delete saved observation</button>{confirmDelete && <div role="alert" className="flex flex-wrap items-center gap-3 rounded-xl border border-red-500/30 bg-red-950/20 p-4 text-sm text-red-200"><span>Delete this observation and its recorded measurements?</span><button onClick={() => void removeObservation()} disabled={busy} className="rounded border border-red-500/40 px-3 py-1.5">Delete observation</button><button onClick={() => setConfirmDelete(false)} disabled={busy} className="underline">Cancel</button></div>}
      <p className="text-sm leading-7 text-slate-400">The prediction uses the whole model. An attention map shows one head in one layer; changing the selected map does not change the model’s weights or isolate the cause of its output.</p>
    </> : !loading && <div className={`${PANEL} p-6 text-sm leading-6 text-slate-400`}>Choose a checkpoint and compare two prompts, or reopen a saved observation. This page does not run the model until Compare contexts is selected.</div>}</section>
    <section className="flex flex-wrap gap-3 border-t border-slate-800 pt-6 text-sm"><a href="https://www.thelastserver.com/understanding-ai/#tech-transformer" target="_blank" rel="noreferrer" className="text-accent hover:underline">Transformer attention ↗</a><a href="https://www.thelastserver.com/understanding-ai/#tech-bpe" target="_blank" rel="noreferrer" className="text-accent hover:underline">Tokens and BPE ↗</a></section>
    </main>
  </div>
}
