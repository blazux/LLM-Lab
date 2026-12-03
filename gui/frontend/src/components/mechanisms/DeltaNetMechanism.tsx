import { useWorkshopText } from "../../content/workshop-locale"
import { useId, useState } from 'react'
import type { AssemblyNode, ModelConfig } from '../../types'
import { modernDefault, numberParam, smallButton } from './shared'

const STAGES = [
  { id: 'conv', label: 'Local convolution', explanation: 'Project the hidden vector into Q, K and V. A causal depthwise convolution mixes each channel with its recent history, then applies SiLU. No future position enters this step.' },
  { id: 'decay', label: 'Retain memory', explanation: 'A learned retention factor scales the previous memory. A factor near one preserves more; a smaller factor forgets more. This is a matrix state, not a list of past tokens.' },
  { id: 'correct', label: 'Correct memory', explanation: 'Use K to read the stored value, compare it with V, and write a gated correction. The update learns a key/value association rather than appending a new token to a cache.' },
  { id: 'read', label: 'Read with Q', explanation: 'After the correction, Q reads the updated memory to produce this position’s output. Q and K are L2-normalized in the reference delta-rule operation.' },
  { id: 'norm', label: 'Gate output', explanation: 'Normalize each value-head output with RMSNorm, multiply by a SiLU output gate, then project all value heads back to the hidden width.' },
] as const

export default function DeltaNetMechanism({ node, config }: { node: AssemblyNode; config: ModelConfig }) {
  const wt = useWorkshopText()
  const keyHeads = numberParam(node, 'key_heads', modernDefault(node.kind, 'key_heads'))
  const valueHeads = numberParam(node, 'value_heads', modernDefault(node.kind, 'value_heads'))
  const keyDim = numberParam(node, 'key_dim', modernDefault(node.kind, 'key_dim'))
  const valueDim = numberParam(node, 'value_dim', modernDefault(node.kind, 'value_dim'))
  const kernel = numberParam(node, 'conv_kernel', modernDefault(node.kind, 'conv_kernel'))
  const width = numberParam(node, 'width', config.d_model)
  const count = Math.max(1, Math.min(6, Math.floor(config.max_seq_len)))
  const [token, setToken] = useState(0)
  const current = Math.min(token, count - 1)
  const [stage, setStage] = useState<(typeof STAGES)[number]['id']>('conv')
  const selected = STAGES.find(item => item.id === stage)!
  const id = useId().replace(/:/g, '')
  const color = (focus: string) => stage === focus ? '#a78bfa' : '#475569'
  const start = Math.max(0, current - kernel + 1)
  return <div className="space-y-3">
    <h4 className="font-medium text-sky-200">{wt("Read, forget and correct a matrix memory")}</h4>
    <p className="text-[11px] text-slate-400">{wt("Configured: ")}{keyHeads}{wt(" Q/K heads × ")}{keyDim}{wt(" values; ")}{valueHeads}{wt(" V heads × ")}{valueDim}{wt(" values. Each value head carries a memory matrix of ")}{keyDim} × {valueDim}{wt(" values. Q/K heads are shared across value heads when their counts differ.")}</p>
    <div className="flex items-center justify-between gap-2"><button className={smallButton} aria-label={wt("Previous illustration token")} disabled={current === 0} onClick={() => setToken(Math.max(0, current - 1))}>{wt("← Previous")}</button><span className="text-[11px] text-violet-200">{wt("Example position ")}{current}</span><button className={smallButton} aria-label={wt("Next illustration token")} disabled={current === count - 1} onClick={() => setToken(Math.min(count - 1, current + 1))}>{wt("Next →")}</button></div>
    <div className="flex gap-1" aria-label={wt("Illustration convolution history")}>{Array.from({ length: count }, (_, index) => <div key={index} data-position={index} data-convolution-visible={index >= start && index <= current} className={`flex-1 rounded border py-2 text-center text-[10px] ${index === current ? 'border-violet-400 bg-violet-500/15 text-violet-200' : index > current ? 'border-dashed border-slate-800 text-slate-600' : index >= start ? 'border-sky-700 bg-sky-500/10 text-sky-200' : 'border-slate-800 text-slate-500'}`}>{wt("x")}{index}</div>)}</div>
    <p className="text-[10px] text-slate-400">{wt("Convolution kernel: ")}{kernel}{wt(". At position ")}{current}{wt(", its available history is ")}{start === current ? `x${current}` : `x${start}…x${current}`}{wt(" (plus left padding at the sequence start). Violet = current; blue = earlier convolution inputs; dashed = future. The x labels are example positions, not tokenizer output.")}</p>
    <div className="flex flex-wrap gap-1" aria-label={wt("DeltaNet illustration stages")}>{STAGES.map((item, index) => <button key={item.id} aria-pressed={stage === item.id} onClick={() => setStage(item.id)} className={smallButton + (stage === item.id ? ' border-violet-400 text-violet-200' : '')}>{index + 1}. {wt(item.label)}</button>)}</div>
    <svg viewBox="0 0 300 396" className="w-full" role="img" aria-label={wt("Gated DeltaNet: causal convolution, Q K V, recurrent matrix update and gated output")}>
      <defs><marker id={`delta-arrow-${id}`} markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M 0 0 L 6 3 L 0 6" fill="#64748b" /></marker></defs>
      <path d="M 150 19 V 30 M 150 60 V 77 M 50 109 V 126 M 150 109 V 126 M 250 109 V 126 M 150 155 V 196 M 250 155 V 190 L 198 216 M 46 218 H 99 M 50 155 V 281 H 190 M 182 229 L 206 267 M 206 294 V 316 M 206 350 V 363 M 285 19 V 334 H 275" stroke="#64748b" strokeWidth="1.6" fill="none" markerEnd={`url(#delta-arrow-${id})`} />
      <text x="150" y="14" textAnchor="middle" fill="#bae6fd" fontSize="11">{wt("hidden vector x")}{current}</text>
      <rect x="50" y="30" width="200" height="30" rx="6" fill="#0f172a" stroke={color('conv')} /><text x="150" y="49" textAnchor="middle" fill="#e2e8f0" fontSize="10">{wt("Learned Q / K / V projections")}</text>
      <rect x="30" y="77" width="240" height="32" rx="6" fill="#082f49" stroke={color('conv')} strokeWidth="2" /><text x="150" y="97" textAnchor="middle" fill="#bae6fd" fontSize="10">{wt("Causal conv · kernel ")}{kernel}{wt(" · SiLU")}</text>
      {['Q', 'K', 'V'].map((letter, index) => <g key={letter}><circle cx={50 + index * 100} cy="141" r="15" fill="#0f172a" stroke={color(stage === 'read' && letter === 'Q' ? 'read' : 'correct')} /><text x={50 + index * 100} y="145" textAnchor="middle" fill="#e2e8f0" fontSize="12">{letter}</text></g>)}
      <text x="216" y="177" textAnchor="middle" fill={color('correct')} fontSize="9">{wt("β × (V − stored value)")}</text>
      <text x="26" y="198" textAnchor="middle" fill="#94a3b8" fontSize="9">{wt("previous S")}</text><text x="69" y="206" textAnchor="middle" fill={color('decay')} fontSize="10">× α</text><text x="151" y="190" textAnchor="middle" fill={color('correct')} fontSize="9">{wt("write with K")}</text>
      <rect x="2" y="206" width="43" height="40" rx="5" fill="#0f172a" stroke={color('decay')} />
      {Array.from({ length: 9 }, (_, index) => <rect key={index} x={6 + index % 3 * 12} y={210 + Math.floor(index / 3) * 11} width="9" height="8" fill={current === 0 ? '#1e293b' : '#334155'} />)}
      <rect x="100" y="198" width="83" height="62" rx="5" fill="#0f172a" stroke={stage === 'correct' || stage === 'decay' ? '#a78bfa' : '#475569'} strokeWidth="2" />
      {Array.from({ length: 9 }, (_, index) => <rect key={index} x={108 + index % 3 * 23} y={206 + Math.floor(index / 3) * 15} width="19" height="11" fill={stage === 'decay' ? '#334155' : index % 3 === current % 3 ? '#a78bfa' : '#164e63'} />)}
      <text x="142" y="273" textAnchor="middle" fill="#94a3b8" fontSize="9">{wt("updated memory S")}</text>
      <rect x="191" y="267" width="60" height="28" rx="6" fill="#082f49" stroke={color('read')} strokeWidth="2" /><text x="221" y="285" textAnchor="middle" fill="#bae6fd" fontSize="10">{wt("Read SᵀQ")}</text>
      <text x="280" y="286" transform="rotate(-90 280 286)" fill="#94a3b8" fontSize="9">{wt("gate z from hidden x")}</text>
      <rect x="88" y="316" width="185" height="34" rx="7" fill="#0f172a" stroke={color('norm')} strokeWidth="2" /><text x="180" y="337" textAnchor="middle" fill="#e2e8f0" fontSize="10">{wt("RMSNorm(read) ⊙ SiLU(z)")}</text>
      <rect x="88" y="363" width="185" height="29" rx="6" fill="#0f172a" stroke={color('norm')} /><text x="180" y="381" textAnchor="middle" fill="#bae6fd" fontSize="10">{wt("Output projection → ")}{width}{wt(" values")}</text>
    </svg>
    <div role="status" className="rounded-lg border border-violet-400/20 bg-violet-500/5 p-3"><h5 className="font-medium text-violet-200">{wt(selected.label)}</h5><p className="mt-1 text-[11px] text-slate-300">{wt(selected.explanation)}</p></div>
    <p className="text-[10px] text-slate-400">{wt("The small grids are symbolic memory excerpts. Their colours identify operations, not measured values or magnitude. ")}{wt(current === 0 ? 'The previous memory starts at zero for the first position.' : 'Earlier positions have already updated the memory in this illustration.')}{wt(" Each packed document starts a fresh memory and convolution history.")}</p>
    <details className="rounded-lg border border-slate-800 p-2"><summary className="cursor-pointer text-sky-200">{wt("Read the delta-rule update")}</summary><div className="mt-2 space-y-2 text-[11px]"><p>{wt("1. Retain: S̃ = α × S_previous.")}</p><p>{wt("2. Compare: correction = β × (v − S̃ᵀk).")}</p><p>{wt("3. Write: S = S̃ + k ⊗ correction.")}</p><p>{wt("4. Read: output = Sᵀq (with the query scaling used by the attention operation).")}</p><p className="text-slate-400">{wt("α is a learned retention factor; β controls the correction. ⊗ forms a matrix from a key vector and a value correction. The superscript ᵀ transposes the memory so a key or query can read a value vector. The output gate is a separate path.")}</p></div></details>
    <p className="text-[10px] text-slate-500">{wt("Token and stage controls only change this illustration. Progress is manual; no model is running here.")}</p>
  </div>
}
