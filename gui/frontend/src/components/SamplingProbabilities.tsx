import { useId, useState } from 'react'
import type { SamplingCandidate, SamplingPreview, SamplingStep } from '../services/sampling'

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const pct = (value: number) => !finite(value) ? 'Not recorded' : value > 0 && value < .0001 ? '<0.01%' : `${(value * 100).toLocaleString('en-US', { maximumFractionDigits: 2 })}%`
const tokenText = (text: string) => text === '' ? '"" (empty piece)' : JSON.stringify(text)
const reason = (token: SamplingCandidate, greedy: boolean) => token.retained ? 'Eligible' : token.removed_by === 'top_k' ? 'Removed by top-k' : token.removed_by === 'top_p' ? 'Removed by top-p' : token.removed_by === 'temperature' || greedy ? 'Not the greedy choice' : 'Filtered out'

function ProbabilityBar({ probability, color, label }: { probability: number; color: string; label: string }) {
  return <div aria-label={`${label}: ${pct(probability)}`} className="min-w-[105px]">
    <div className="relative h-2 overflow-hidden rounded-full bg-slate-800"><span className={`absolute inset-y-0 left-0 rounded-full ${color}`} style={{ width: `${finite(probability) ? Math.max(0, Math.min(100, probability * 100)) : 0}%` }} /></div>
    <span className="mt-1 block text-xs tabular-nums text-slate-300">{pct(probability)}</span>
  </div>
}

export default function SamplingProbabilities({ preview, title, stale = false }: { preview: SamplingPreview | SamplingStep; title: string; stale?: boolean }) {
  const [limit, setLimit] = useState(8)
  const titleId = useId()
  const chosen = 'chosen' in preview ? preview.chosen : undefined
  const candidates = [...preview.candidates].sort((a, b) => b.base_probability - a.base_probability)
  const visible = candidates.slice(0, limit)
  // Keep the selected token and both filter boundaries visible even if their
  // model probability placed them outside the small initial table.
  const extras = [chosen && candidates.find(token => token.token_id === chosen.token_id), candidates.find(token => token.removed_by === 'top_k'), candidates.find(token => token.removed_by === 'top_p')]
  for (const token of extras) if (token && !visible.some(row => row.token_id === token.token_id)) visible.push(token)
  visible.sort((a, b) => b.base_probability - a.base_probability)
  const missingMass = (field: 'base_probability' | 'temperature_probability' | 'probability') => Math.max(0, Math.min(1, 1 - visible.reduce((total, row) => total + (finite(row[field]) ? row[field] : 0), 0)))
  const settings = preview.settings
  return <section aria-labelledby={titleId} className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 sm:p-6">
    <div className="flex flex-wrap items-start justify-between gap-3"><div><h3 id={titleId} className="text-lg font-semibold text-slate-100">{title}</h3><p className="mt-1 text-xs leading-5 text-slate-500">{settings.temperature === 0 ? 'Greedy selection (temperature 0)' : `Temperature ${settings.temperature}`} · top-k {settings.top_k === 0 ? 'off' : settings.top_k} · top-p {settings.top_p} · {preview.retained_count} eligible token{preview.retained_count === 1 ? '' : 's'}</p></div><label className="text-xs text-slate-400">Candidate rows<select aria-label="Candidate rows" value={limit} onChange={event => setLimit(Number(event.target.value))} className="ml-2 rounded border border-slate-700 bg-slate-950 px-2 py-1"><option value="8">8 + boundaries</option><option value="16">16 + boundaries</option><option value="64">All recorded candidates</option></select></label></div>
    {stale && <p role="status" className="rounded-lg border border-amber-500/20 bg-amber-950/20 p-3 text-xs leading-5 text-amber-200">The controls have changed. This table still shows the settings printed above. Preview again to inspect the next selection under the new settings.</p>}
    {chosen && <p className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-3 text-sm text-emerald-200">Chosen token <code>{tokenText(chosen.text)}</code> · ID {chosen.token_id} · final probability {pct(chosen.probability)}</p>}
    <div className="flex flex-wrap gap-x-5 gap-y-2 text-xs text-slate-400" aria-label="Probability colors">
      {[['bg-sky-400', 'Blue: model probability at T = 1'], ['bg-violet-400', 'Purple: after temperature'], ['bg-cyan-400', 'Cyan: after top-k'], ['bg-amber-400', 'Amber: final probability after top-p']].map(([color, label]) => <span key={label} className="flex items-center gap-2"><span className={`h-2 w-5 rounded-full ${color}`} />{label}</span>)}
    </div>
    <div className="overflow-x-auto"><table className="w-full min-w-[830px] text-left"><caption className="sr-only">Recorded token probabilities before and after sampling transformations</caption><thead className="border-b border-slate-700 text-xs text-slate-500"><tr><th className="px-2 py-3" scope="col">Token text / ID</th><th className="px-2 py-3" scope="col">Model logit</th><th className="px-2 py-3" scope="col">Model · T = 1</th><th className="px-2 py-3" scope="col">Temperature</th><th className="px-2 py-3" scope="col">Top-k</th><th className="px-2 py-3" scope="col">Final · top-p</th><th className="px-2 py-3" scope="col">Selection</th></tr></thead><tbody>{visible.map(token => <tr key={token.token_id} className={`border-b border-slate-800/70 ${chosen?.token_id === token.token_id ? 'bg-emerald-500/5' : ''}`}><th className="max-w-[185px] px-2 py-3 align-top text-xs font-normal" scope="row"><code className="break-words text-slate-200">{tokenText(token.text)}</code><span className="mt-1 block text-slate-500">ID {token.token_id}</span></th><td className="px-2 py-3 text-xs tabular-nums text-slate-400">{finite(token.logit) ? token.logit.toLocaleString('en-US', { maximumFractionDigits: 3 }) : 'Not recorded'}</td><td className="px-2 py-3"><ProbabilityBar probability={token.base_probability} color="bg-sky-400" label="Model probability" /></td><td className="px-2 py-3"><ProbabilityBar probability={token.temperature_probability} color="bg-violet-400" label="After temperature" /></td><td className="px-2 py-3"><ProbabilityBar probability={token.top_k_probability} color="bg-cyan-400" label="After top-k" /></td><td className="px-2 py-3"><ProbabilityBar probability={token.probability} color="bg-amber-400" label="Final probability" /></td><td className="px-2 py-3 text-xs"><span className={token.retained ? 'text-emerald-300' : 'text-slate-500'}>{chosen?.token_id === token.token_id ? 'Chosen' : reason(token, settings.temperature === 0)}</span></td></tr>)}</tbody></table></div>
    <p className="text-xs leading-5 text-slate-500">Showing {visible.length} recorded candidates out of a vocabulary of {preview.vocabulary_size} tokens. Tokens not shown carry {pct(missingMass('base_probability'))} of the model probability, {pct(missingMass('temperature_probability'))} after temperature and {pct(missingMass('probability'))} of the final probability. A hidden candidate is not necessarily excluded.</p>
    <p className="text-xs leading-5 text-slate-400">A token can be a word fragment, punctuation or bytes. Quotes preserve leading spaces; <code>\n</code> marks a line break. Some byte tokens look incomplete alone. The continuation is decoded from the full sequence of token IDs.</p>
    <p className="text-xs leading-5 text-slate-500">Logits are model scores, not probabilities. Temperature changes their scale before softmax; top-k keeps the highest-scoring candidates, then top-p keeps enough of that distribution to reach its cumulative threshold. The remaining probabilities are normalized before selection.</p>
  </section>
}
