import { useWorkshopText } from "../../content/workshop-locale"
import { useId, useState } from 'react'
import type { AssemblyNode, ModelConfig } from '../../types'
import { control, modernDefault, numberParam } from './shared'

export interface AttentionExampleSettings {
  window: number
  chunked: boolean
  sparse: boolean
  budget: number
  compression: number
}
export type KeyAvailability = 'future' | 'window' | 'available' | 'selected' | 'skipped' | 'tail'

/** An example mask, not a forward pass or an estimate of learned scores. */
export function attentionExampleRow(query: number, count: number, settings: AttentionExampleSettings, newestFirst = false): KeyAvailability[] {
  const available = Array.from({ length: count }, (_, key) => key).filter(key => key <= query &&
    (!settings.window || (settings.chunked ? Math.floor(key / settings.window) === Math.floor(query / settings.window) : query - key < settings.window)))
  const fullGroups = Math.floor(available.length / Math.max(1, settings.compression))
  const groupBudget = Math.floor(settings.budget / Math.max(1, settings.compression))
  const order = Array.from({ length: fullGroups }, (_, index) => index)
  if (newestFirst) order.reverse()
  const selectedGroups = new Set(order.slice(0, groupBudget))
  const visible = new Set(available)
  return Array.from({ length: count }, (_, key): KeyAvailability => {
    if (key > query) return 'future'
    if (!visible.has(key)) return 'window'
    if (!settings.sparse) return 'available'
    const offset = available.indexOf(key)
    const group = Math.floor(offset / Math.max(1, settings.compression))
    if (group >= fullGroups) return 'tail'
    return selectedGroups.has(group) ? 'selected' : 'skipped'
  })
}

const COLORS: Record<KeyAvailability, string> = { future: '#0b1220', window: '#1e293b', available: '#38bdf8', selected: '#a78bfa', skipped: '#334155', tail: '#fbbf24' }
const REASONS: Record<KeyAvailability, string> = { future: 'future position: masked', window: 'outside the configured window: masked', available: 'available to attention', selected: 'chosen example group', skipped: 'eligible group omitted in this example', tail: 'incomplete tail: always included' }

function HeadSharing({ heads, kvHeads, selected, latent, width, latentWidth }: { heads: number; kvHeads: number; selected: number; latent: boolean; width: number; latentWidth: number }) {
  const wt = useWorkshopText()
  if (latent) return <div><svg viewBox="0 0 300 128" className="w-full" role="img" aria-label={wt("Shared latent bottleneck for keys and values")}>
    <path d="M 34 60 H 64 M 34 60 V 18 H 260 V 37 M 152 60 H 188 M 230 78 V 102" fill="none" stroke="#64748b" strokeWidth="2" />
    <rect x="2" y="43" width="40" height="34" rx="6" fill="#0f172a" stroke="#64748b" /><text x="22" y="64" textAnchor="middle" fill="#e2e8f0" fontSize="11">{wt("x")}</text>
    <rect x="64" y="39" width="88" height="42" rx="7" fill="#2e1065" stroke="#a78bfa" /><text x="108" y="56" textAnchor="middle" fill="#ddd6fe" fontSize="10">{wt("KV bottleneck")}</text><text x="108" y="72" textAnchor="middle" fill="#c4b5fd" fontSize="10">{width} → {latentWidth}</text>
    <rect x="188" y="39" width="96" height="42" rx="7" fill="#082f49" stroke="#38bdf8" /><text x="236" y="56" textAnchor="middle" fill="#bae6fd" fontSize="10">{wt("Expand K and V")}</text><text x="236" y="72" textAnchor="middle" fill="#7dd3fc" fontSize="10">{heads}{wt(" heads")}</text>
    <text x="146" y="12" textAnchor="middle" fill="#94a3b8" fontSize="10">{wt("Separate query projection Q")}</text><text x="230" y="119" textAnchor="middle" fill="#94a3b8" fontSize="10">{wt("Attention")}</text>
  </svg><p className="text-[11px] text-slate-400">{wt("This brick compresses the input used to form K/V, then expands them again. The bottleneck has ")}{latentWidth}{wt(" values per token.")}</p></div>
  const valid = heads > 0 && kvHeads > 0 && heads % kvHeads === 0
  if (!valid) return <p className="text-amber-200">{wt("Head sharing needs a positive query count divisible by the KV count. Adjust the brick settings to see the grouping.")}</p>
  const shown = Array.from({ length: Math.min(heads, 8) }, (_, index) => index)
  if (!shown.includes(selected)) shown[shown.length - 1] = selected
  const groups = Array.from(new Set(shown.map(head => Math.floor(head / (heads / kvHeads)))))
  const qX = (index: number) => 18 + index * 264 / Math.max(1, shown.length - 1)
  const kvX = (index: number) => groups.length === 1 ? 150 : 22 + index * 256 / (groups.length - 1)
  return <div><svg viewBox="0 0 300 110" className="w-full" role="img" aria-label={`${heads} ${wt('query heads share')} ${kvHeads} ${wt('key/value heads')}`}>
    {shown.map((head, index) => <path key={head} d={`M ${qX(index)} 34 L ${kvX(groups.indexOf(Math.floor(head / (heads / kvHeads))))} 76`} stroke={head === selected ? '#a78bfa' : '#334155'} strokeWidth={head === selected ? 2.5 : 1.5} />)}
    {shown.map((head, index) => <g key={head}><rect x={qX(index) - 16} y="9" width="32" height="26" rx="5" fill={head === selected ? '#4c1d95' : '#0f172a'} stroke={head === selected ? '#a78bfa' : '#475569'} /><text x={qX(index)} y="26" textAnchor="middle" fill="#e2e8f0" fontSize="9">{wt("Q")}{head}</text></g>)}
    {groups.map((group, index) => <g key={group}><rect x={kvX(index) - 21} y="76" width="42" height="26" rx="5" fill="#082f49" stroke="#38bdf8" /><text x={kvX(index)} y="93" textAnchor="middle" fill="#bae6fd" fontSize="9">{wt("KV")}{group}</text></g>)}
  </svg><p className="text-[11px] text-slate-400">{wt("Q = query, K = matching key, V = value to read. Query head ")}{selected}{wt(" uses KV head ")}{Math.floor(selected / (heads / kvHeads))}. {heads > 8 && wt('Eight query heads are shown; the selector can inspect the others.')}{wt(" Sharing K/V does not make the queries identical.")}</p></div>
}

export default function AttentionMechanism({ node, config }: { node: AssemblyNode; config: ModelConfig }) {
  const wt = useWorkshopText()
  const modern = node.kind === 'modern_attention'
  const family = String(node.params?.family ?? 'qwen35')
  const heads = numberParam(node, 'heads', 4)
  const mechanism = modern ? '' : String(node.params?.mechanism ?? 'gqa')
  const kvHeads = modern ? numberParam(node, 'kv_heads', 1) : mechanism === 'mqa' ? 1 : mechanism === 'mha' || mechanism === 'mla' ? heads : numberParam(node, 'kv_heads', 2)
  const width = numberParam(node, 'width', config.d_model)
  const dimension = modern ? numberParam(node, 'head_dim', 16) : width / Math.max(1, heads)
  const settings: AttentionExampleSettings = { window: Math.max(0, numberParam(node, 'window', 0)), chunked: modern && family === 'llama4', sparse: modern && family === 'qwen4', budget: Math.max(1, numberParam(node, 'budget', modernDefault('modern_attention', 'budget'))), compression: Math.max(1, numberParam(node, 'compression', modernDefault('modern_attention', 'compression'))) }
  const maxCount = Math.max(1, Math.min(64, Math.floor(config.max_seq_len)))
  const [length, setLength] = useState(Math.min(maxCount, settings.sparse ? 16 : 8))
  const count = Math.max(1, Math.min(maxCount, length))
  const [query, setQuery] = useState(count - 1)
  const selectedQuery = Math.min(query, count - 1)
  const [head, setHead] = useState(0)
  const selectedHead = Math.max(0, Math.min(head, Math.max(0, heads - 1)))
  const [newest, setNewest] = useState(false)
  const id = useId().replace(/:/g, '')
  const rows = Array.from({ length: count }, (_, row) => attentionExampleRow(row, count, settings, newest))
  const row = rows[selectedQuery]
  const readable = row.filter(state => state === 'available' || state === 'selected' || state === 'tail').length
  const eligible = row.filter(state => state !== 'future' && state !== 'window').length
  const title = mechanism === 'mla' ? 'Latent KV bottleneck' : heads === kvHeads ? 'MHA · independent KV heads' : kvHeads === 1 ? 'MQA · one shared KV head' : 'GQA · grouped KV heads'
  const cell = 276 / count
  return <div className="space-y-4">
    <div><h4 className="font-medium text-sky-200">{wt(settings.sparse ? 'QSA · select groups before attention' : 'Causal attention')}</h4><p className="mt-1">{wt(title)}</p><p className="mt-1 text-[11px] text-slate-400">{wt("Configured: ")}{heads}{wt(" query heads · ")}{kvHeads}{wt(" KV heads · ")}{dimension}{wt(" values per head.")}</p></div>
    <label className="block text-slate-400">{wt("Query head to follow")}<select aria-label={wt("Illustration query head")} className={control} value={selectedHead} onChange={event => setHead(Number(event.target.value))}>{Array.from({ length: Math.max(1, Math.min(256, heads)) }, (_, index) => <option key={index} value={index}>{wt("Q")}{index}</option>)}</select></label>
    <HeadSharing heads={heads} kvHeads={kvHeads} selected={selectedHead} latent={mechanism === 'mla'} width={width} latentWidth={numberParam(node, 'latent', Math.max(1, Math.floor(width / 4)))} />
    <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-3"><p className="font-medium text-slate-200">{wt("Which positions can this query read?")}</p><p className="mt-1 text-[11px] text-slate-400">{wt("Numbered positions illustrate one continuous sequence, without document boundaries. They are not a tokenized prompt or learned attention weights.")}</p>
      <label className="mt-3 block text-slate-400">{wt("Example length · ")}{count}{wt(" positions")}<input aria-label={wt("Illustration token count")} type="range" min={1} max={maxCount} value={count} onChange={event => setLength(Number(event.target.value))} className="mt-2 w-full accent-sky-400" /></label>
      <p className="text-[10px] text-slate-500">{wt("Model context limit: ")}{config.max_seq_len}{wt(" tokens. The drawing shows up to 64.")}</p>
      <label className="mt-2 block text-slate-400">{wt("Query position")}<select aria-label={wt("Illustration query position")} className={control} value={selectedQuery} onChange={event => setQuery(Number(event.target.value))}>{Array.from({ length: count }, (_, index) => <option key={index} value={index}>{wt("Position ")}{index}</option>)}</select></label>
      <p className="mt-2 text-[11px] text-slate-400">{settings.window ? `${wt(settings.chunked ? 'Chunked window' : 'Sliding window')}: ${settings.window} ${wt('positions, including the current token.')}${settings.chunked ? ' ' + wt('Queries only read earlier positions in their own fixed chunk.') : ''}` : wt('Full causal mask: each query can read itself and all earlier positions.')}</p>
      {settings.sparse && <div className="mt-3 space-y-2"><p className="text-[11px] text-violet-200">{wt("Configured QSA budget: ")}{settings.budget}{wt(" tokens · groups of ")}{settings.compression}{wt(". Select up to ")}{Math.floor(settings.budget / settings.compression)}{wt(" complete groups, then keep the incomplete tail. The tail can add up to ")}{settings.compression - 1}{wt(" keys beyond the complete groups.")}</p><label className="block text-slate-400">{wt("Example indexer ranking")}<select aria-label={wt("Example indexer ranking")} value={newest ? 'newest' : 'oldest'} onChange={event => setNewest(event.target.value === 'newest')} className={control}><option value="oldest">{wt("Earlier groups first")}</option><option value="newest">{wt("Later groups first")}</option></select></label><p className="text-[11px] text-amber-200">{wt("This ranking is an explicit example, not indexer scores. The real indexer pools keys, scores groups with learned projections and selects its top groups before attention.")}</p></div>}
      <svg viewBox="0 0 312 318" className="mt-3 w-full" role="img" aria-label={wt("Illustration attention availability matrix")}>
        <defs><pattern id={`future-${id}`} width="6" height="6" patternUnits="userSpaceOnUse"><path d="M 0 6 L 6 0" stroke="#1e293b" strokeWidth="1" /></pattern></defs>
        <text x="170" y="13" textAnchor="middle" fill="#94a3b8" fontSize="10">{wt("key position →")}</text><text x="13" y="164" transform="rotate(-90 13 164)" textAnchor="middle" fill="#94a3b8" fontSize="10">{wt("query position →")}</text>
        {rows.flatMap((states, q) => states.map((state, key) => <g key={`${q}-${key}`}><rect data-query={q} data-key={key} data-state={state} x={30 + key * cell} y={24 + q * cell} width={cell - .5} height={cell - .5} fill={COLORS[state]}><title>{wt("Query ")}{q}{wt(", key ")}{key}: {wt(REASONS[state])}</title></rect>{state === 'future' && <rect x={30 + key * cell} y={24 + q * cell} width={cell - .5} height={cell - .5} fill={`url(#future-${id})`} />}</g>))}
        <rect x="29" y={23 + selectedQuery * cell} width="278" height={cell + 1} fill="none" stroke="#f5d0fe" strokeWidth="2" />
        <text x="30" y="313" fill="#94a3b8" fontSize="9">0</text><text x="302" y="313" textAnchor="end" fill="#94a3b8" fontSize="9">{count - 1}</text>
      </svg>
      <p role="status" className="text-[11px] text-sky-200">{wt("Query ")}{selectedQuery}: {eligible}{wt(" eligible positions; ")}{readable} {wt(settings.sparse ? 'keys kept in this example' : 'keys available')}{wt(". Future positions are always masked.")}</p>
      <ul className="mt-2 space-y-1 text-[10px] text-slate-400"><li>{wt("Outlined row: selected query. Columns: keys it could read.")}</li><li>{wt("Striped dark cells: future. Slate cells: outside the window.")}</li>{settings.sparse ? <><li>{wt("Purple: selected complete groups. Grey: groups omitted in this example.")}</li><li>{wt("Amber: incomplete tail, always included.")}</li></> : <li>{wt("Blue: available positions, with no claim about their learned weights.")}</li>}</ul>
    </div>
    <p className="text-[11px] text-slate-400">{wt("Q compares with K to form scores. Softmax distributes weight over the permitted keys; their V vectors are mixed into the output. A permitted position need not receive a large weight.")}</p>
  </div>
}
