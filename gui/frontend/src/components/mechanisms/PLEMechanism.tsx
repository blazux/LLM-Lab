import { useWorkshopText } from "../../content/workshop-locale"
import { useId, useState } from 'react'
import type { AssemblyGraph, AssemblyNode } from '../../types'
import type { BrickMechanismInspectorProps } from '../BrickMechanismInspector'
import { modernDefault, nodeLabel, numberParam, smallButton } from './shared'

interface PLEDestination { node: AssemblyNode; childPath: string[]; parents: string[] }

/** Follow connected PLE ports only; equal node kinds or layer indices are not wires. */
export function connectedPLEInjections(graph: AssemblyGraph, source: string): PLEDestination[] {
  const result: PLEDestination[] = []
  const seen = new Set<string>()
  function follow(current: AssemblyGraph, id: string, childPath: string[], parents: string[]) {
    const key = JSON.stringify([childPath, id])
    if (seen.has(key) || childPath.length > 4) return
    seen.add(key)
    for (const edge of current.edges.filter(edge => edge.source === id && (edge.sourceHandle ?? 'out') === 'out' && edge.targetHandle === 'ple')) {
      const target = current.nodes.find(node => node.id === edge.target)
      if (!target) continue
      if (target.kind === 'ple_apply') result.push({ node: target, childPath, parents })
      else if (target.kind === 'repeat' && target.body) {
        for (const boundary of target.body.nodes.filter(node => node.kind === 'input_ple')) {
          follow(target.body, boundary.id, [...childPath, target.id], [...parents, nodeLabel(target)])
        }
      }
    }
  }
  follow(graph, source, [], [])
  return result
}

function InputConnection({ graph, node, port, name, onSelectNode }: Pick<BrickMechanismInspectorProps, 'graph' | 'node' | 'onSelectNode'> & { port: string; name: string }) {
  const wt = useWorkshopText()
  const edge = graph.edges.find(edge => edge.target === node.id && (edge.targetHandle ?? 'in') === port)
  const source = edge && graph.nodes.find(candidate => candidate.id === edge.source)
  return <div className="min-w-0 rounded-lg border border-slate-800 bg-slate-950 p-2"><p className="text-[10px] text-slate-500">{wt(name)}{wt(" · port ")}{port}</p>{source ? onSelectNode ? <button className="mt-1 w-full break-words text-left text-xs text-sky-200 underline decoration-sky-900" aria-label={`${wt('Inspect')} ${nodeLabel(source)}`} onClick={() => onSelectNode(source.id)}>{nodeLabel(source)} →</button> : <p className="mt-1 break-words text-slate-200">{nodeLabel(source)}</p> : <p className="mt-1 text-amber-200">{edge ? `${wt('Missing source:')} ${edge.source}` : wt('Not connected')}</p>}</div>
}

function PLEEmbedding(props: BrickMechanismInspectorProps) {
  const wt = useWorkshopText()
  const { node, graph, config, onSelectNode } = props
  const layers = numberParam(node, 'layers', modernDefault(node.kind, 'layers'))
  const dim = numberParam(node, 'dim', modernDefault(node.kind, 'dim'))
  const width = numberParam(node, 'width', config.d_model)
  const [layer, setLayer] = useState(0)
  const selected = Math.max(0, Math.min(layer, layers - 1))
  const [branch, setBranch] = useState<'identity' | 'projection'>('identity')
  const destinations = connectedPLEInjections(graph, node.id)
  const id = useId().replace(/:/g, '')
  if (!Number.isInteger(layers) || layers < 1 || layers > 64 || dim < 1 || width < 1) return <p className="text-amber-200">{wt("Set a positive PLE width and dimension, and between 1 and 64 layer slices, to inspect this mechanism.")}</p>
  return <div className="space-y-3">
    <h4 className="font-medium text-sky-200">{wt("Two inputs, one feature slice per layer")}</h4>
    <div className="grid grid-cols-2 gap-2"><InputConnection {...props} port="tokens" name="Token identities" /><InputConnection {...props} port="in" name="Hidden vectors" /></div>
    <div className="flex gap-2"><button className={smallButton + (branch === 'identity' ? ' border-violet-400 text-violet-200' : '')} aria-pressed={branch === 'identity'} onClick={() => setBranch('identity')}>{wt("Follow token identity")}</button><button className={smallButton + (branch === 'projection' ? ' border-sky-400 text-sky-200' : '')} aria-pressed={branch === 'projection'} onClick={() => setBranch('projection')}>{wt("Follow hidden vectors")}</button></div>
    <svg viewBox="0 0 300 226" className="w-full" role="img" aria-label={wt("PLE token lookup and hidden-vector projection merge into per-layer slices")}>
      <defs><marker id={`ple-arrow-${id}`} markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M 0 0 L 6 3 L 0 6" fill="#64748b" /></marker></defs>
      <path d="M 72 29 V 55 M 228 29 V 55 M 72 112 V 143 H 139 M 228 112 V 143 H 161 M 150 155 V 179" fill="none" stroke="#64748b" strokeWidth="2" markerEnd={`url(#ple-arrow-${id})`} />
      <text x="72" y="20" textAnchor="middle" fill="#c4b5fd" fontSize="11">{wt("Token IDs")}</text><text x="228" y="20" textAnchor="middle" fill="#7dd3fc" fontSize="11">{wt("Hidden vector x")}</text>
      <rect x="9" y="55" width="126" height="57" rx="8" fill="#1e1234" stroke={branch === 'identity' ? '#a78bfa' : '#334155'} strokeWidth="2" /><text x="72" y="74" textAnchor="middle" fill="#ddd6fe" fontSize="10">{wt("Identity lookup table")}</text><text x="72" y="91" textAnchor="middle" fill="#a78bfa" fontSize="9">{config.vocab_size}{wt(" rows × ")}{layers * dim}{wt(" values")}</text><text x="72" y="105" textAnchor="middle" fill="#94a3b8" fontSize="9">{wt("scaled by √")}{dim}</text>
      <rect x="165" y="55" width="126" height="57" rx="8" fill="#082638" stroke={branch === 'projection' ? '#38bdf8' : '#334155'} strokeWidth="2" /><text x="228" y="74" textAnchor="middle" fill="#bae6fd" fontSize="10">{wt("Project ")}{width} → {layers * dim}</text><text x="228" y="91" textAnchor="middle" fill="#7dd3fc" fontSize="9">{wt("scale by 1/√")}{width}</text><text x="228" y="105" textAnchor="middle" fill="#94a3b8" fontSize="9">{wt("RMSNorm per slice")}</text>
      <circle cx="150" cy="143" r="12" fill="#0f172a" stroke="#fbbf24" /><text x="150" y="147" textAnchor="middle" fill="#fbbf24" fontSize="15">+</text><text x="170" y="163" fill="#94a3b8" fontSize="9">{wt("then × 1/√2")}</text>
      <rect x="32" y="180" width="236" height="31" rx="6" fill="#0f172a" stroke="#64748b" />
      {Array.from({ length: Math.max(1, Math.min(layers, 12)) }, (_, index) => <rect key={index} x={36 + index * 228 / Math.min(layers, 12)} y="184" width={228 / Math.min(layers, 12) - 3} height="23" rx="3" fill={index === selected ? '#a78bfa' : '#334155'} />)}
      <text x="150" y="224" textAnchor="middle" fill="#94a3b8" fontSize="9">{layers}{wt(" slices × ")}{dim}{wt(" values per token")}</text>
    </svg>
    <p role="status" className="text-[11px] text-slate-400">{wt(branch === 'identity' ? 'The token ID retrieves a separate learned vector for every layer. It does not depend on neighbouring tokens.' : 'The connected hidden vector is projected into all layer slices, then normalized. Its context depends on the source wired into port in.')}{wt(" Both contributions are added and scaled by 1/√2.")}</p>
    <div><p className="mb-2 text-[11px] text-slate-400">{wt("Select a packed slice to locate its connected injections.")}</p><div className="flex max-h-32 flex-wrap gap-1 overflow-y-auto">{Array.from({ length: Math.max(0, Math.min(64, Math.floor(layers))) }, (_, index) => <button key={index} aria-label={`${wt('Illustration PLE layer')} ${index + 1}`} aria-pressed={index === selected} onClick={() => setLayer(index)} className={`rounded border px-2 py-1 text-[10px] ${index === selected ? 'border-violet-400 bg-violet-500/10 text-violet-200' : 'border-slate-700 text-slate-400'}`}>{wt("Layer ")}{index + 1}</button>)}</div></div>
    <div className="rounded-lg border border-slate-800 p-3"><h5 className="font-medium text-slate-200">{wt("Connected injections")}</h5>{destinations.length ? <ul className="mt-2 space-y-2">{destinations.map(destination => {
      const index = numberParam(destination.node, 'index', 0)
      const label = nodeLabel(destination.node)
      return <li key={JSON.stringify([destination.childPath, destination.node.id])} data-selected-layer={index === selected} className={`rounded border p-2 text-[11px] ${index === selected ? 'border-violet-400/50 bg-violet-500/10' : 'border-slate-800'}`}><p className="break-words text-slate-400">{destination.parents.length ? destination.parents.join(' / ') + ' / ' : ''}{wt(label)}</p><p>{wt("Layer ")}{index + 1}{wt(" · packed index ")}{index}</p>{onSelectNode && <button className="mt-1 text-sky-200 underline decoration-sky-900" aria-label={`${wt('Inspect')} ${[...destination.parents, label].join(' / ')}`} onClick={() => onSelectNode(destination.node.id, destination.childPath)}>{wt("Inspect injection →")}</button>}</li>
    })}</ul> : <p className="mt-2 text-[11px] text-slate-400">{wt("No PLE injection is connected to this output.")}</p>}</div>
    <p className="text-[10px] text-slate-500">{wt("Connections above follow this graph’s wires. A layer number identifies a slice in the PLE tensor; it does not create a connection to every decoder layer. The slice strip is symbolic")}{layers > 12 ? wt('; its first twelve slices are drawn') : ''}.</p>
  </div>
}

function PLEApply(props: BrickMechanismInspectorProps) {
  const wt = useWorkshopText()
  const { node, config } = props
  const width = numberParam(node, 'width', config.d_model)
  const dim = numberParam(node, 'dim', modernDefault(node.kind, 'dim'))
  const index = numberParam(node, 'index', 0)
  const [focus, setFocus] = useState<'slice' | 'gate' | 'residual'>('slice')
  return <div className="space-y-3"><h4 className="font-medium text-sky-200">{wt("Inject layer ")}{index + 1}{wt(" · packed index ")}{index}</h4>
    <div className="grid grid-cols-2 gap-2"><InputConnection {...props} port="in" name="Residual stream x" /><InputConnection {...props} port="ple" name="Packed PLE features" /></div>
    <div className="flex flex-wrap gap-1">{([['slice', 'Select slice'], ['gate', 'Form gate'], ['residual', 'Project and add']] as const).map(([value, label]) => <button key={value} className={smallButton + (focus === value ? ' border-violet-400 text-violet-200' : '')} aria-pressed={focus === value} onClick={() => setFocus(value)}>{wt(label)}</button>)}</div>
    <svg viewBox="0 0 300 280" className="w-full" role="img" aria-label={`${wt('PLE layer')} ${index + 1}: ${wt('GELU gate, element-wise multiply, projection, normalization and residual addition')}`}>
      <path d="M 67 25 V 54 M 67 25 H 14 V 245 H 135 M 238 25 V 53 M 67 100 V 124 H 140 M 238 100 V 124 H 160 M 150 137 V 156 M 150 215 V 233 M 150 256 V 271" fill="none" stroke="#64748b" strokeWidth="2" />
      <text x="67" y="19" textAnchor="middle" fill="#7dd3fc" fontSize="10">{wt("x · ")}{width}{wt(" values")}</text><text x="238" y="19" textAnchor="middle" fill="#c4b5fd" fontSize="10">{wt("Packed PLE")}</text>
      <rect x="25" y="54" width="112" height="46" rx="7" fill="#082f49" stroke={focus === 'gate' ? '#38bdf8' : '#334155'} strokeWidth="2" /><text x="81" y="73" textAnchor="middle" fill="#bae6fd" fontSize="10">{wt("Gate ")}{width} → {dim}</text><text x="81" y="90" textAnchor="middle" fill="#94a3b8" fontSize="9">{wt("GELU(W_gate x)")}</text>
      <rect x="183" y="54" width="109" height="46" rx="7" fill="#2e1065" stroke={focus === 'slice' ? '#a78bfa' : '#334155'} strokeWidth="2" /><text x="237" y="73" textAnchor="middle" fill="#ddd6fe" fontSize="10">{wt("Take slice ")}{index}</text><text x="237" y="90" textAnchor="middle" fill="#c4b5fd" fontSize="9">{dim}{wt(" values")}</text>
      <circle cx="150" cy="125" r="12" fill="#0f172a" stroke="#fbbf24" /><text x="150" y="129" textAnchor="middle" fill="#fbbf24" fontSize="15">⊙</text>
      <rect x="63" y="156" width="174" height="59" rx="7" fill="#0f172a" stroke={focus === 'residual' ? '#4ade80' : '#334155'} strokeWidth="2" /><text x="150" y="177" textAnchor="middle" fill="#e2e8f0" fontSize="10">{wt("Project ")}{dim} → {width}</text><text x="150" y="197" textAnchor="middle" fill="#94a3b8" fontSize="10">{wt("RMSNorm")}</text>
      <circle cx="150" cy="245" r="12" fill="#0f172a" stroke="#4ade80" /><text x="150" y="250" textAnchor="middle" fill="#4ade80" fontSize="16">+</text><text x="31" y="233" fill="#94a3b8" fontSize="9">{wt("unchanged x")}</text><text x="169" y="274" fill="#94a3b8" fontSize="9">{wt("output y")}</text>
    </svg>
    <p role="status" className="text-[11px] text-slate-400">{focus === 'slice' ? `${wt('Packed index')} ${index} : ${wt('Layer')} ${index + 1}. ${wt('The selected slice is used at every token position.')}` : wt(focus === 'gate' ? 'The current hidden vector forms a GELU gate. Multiply it by the selected PLE features, value by value. This is not a sigmoid gate bounded between zero and one.' : 'Project the gated features back to the residual width, normalize them, then add the original hidden vector through the bypass.')}</p>
    <p className="rounded-lg bg-slate-950 p-2 font-mono text-[10px] leading-5 text-slate-400">{wt("y = x + RMSNorm(W_up (GELU(W_gate x) ⊙ p[")}{index}]))</p><p className="text-[10px] text-slate-500">{wt("⊙ multiplies matching values. + adds the residual. p[")}{index}{wt("] is the selected PLE slice. W_gate and W_up are learned projections; this drawing shows their role, not their weights.")}</p>
  </div>
}

export default function PLEMechanism(props: BrickMechanismInspectorProps) {
  return props.node.kind === 'ple_embedding' ? <PLEEmbedding {...props} /> : <PLEApply {...props} />
}
