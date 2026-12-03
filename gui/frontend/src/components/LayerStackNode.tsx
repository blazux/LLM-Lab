import { useWorkshopText } from "../content/workshop-locale"
import { Handle, Position, type NodeProps } from 'reactflow'
import type { LayerStack } from '../utils/layer-stacks'

const colours: Record<string, string> = {
  in: '#94a3b8', out: '#94a3b8', tokens: '#fbbf24', ple: '#c084fc', kv: '#38bdf8',
  state: '#fb7185', gate: '#fb7185',
}
const labels: Record<string, string> = { in: 'Hidden states', out: 'Output', tokens: 'Token IDs', ple: 'PLE', kv: 'K/V', state: 'Context', gate: 'Gate' }

export default function LayerStackNode({ data, selected }: NodeProps<{
  stack: LayerStack; ports: { inputs: string[]; outputs: string[] }; dimmed: boolean;
  error: boolean; selectedMember?: string; onExpand: () => void
}>) {
  const wt = useWorkshopText()
  const { stack, ports } = data
  const colour = data.error ? '#fb7185' : '#fbbf24'
  return <div className="relative rounded-xl border-2 bg-slate-900 px-4 pb-3 pt-4 text-slate-100"
    style={{ width: 286, borderColor: selected ? colour : '#854d0e', opacity: data.dimmed ? .35 : 1,
      boxShadow: `5px -5px 0 #172033, 5px -5px 0 1px #854d0e, 10px -10px 0 #101827, 10px -10px 0 1px #713f12${selected ? ', 0 0 0 4px #fbbf2420' : ''}` }}>
    {ports.inputs.map((port, index) => <Handle key={port} id={port} type="target" position={Position.Bottom} isConnectable={false}
      title={`Stack input: ${wt(labels[port] ?? port)}`} style={{ left: `${(index + 1) / (ports.inputs.length + 1) * 100}%`, background: colours[port] ?? '#94a3b8', width: 13, height: 13, border: '2px solid #0f172a' }} />)}
    {ports.outputs.map((port, index) => <Handle key={port} id={port} type="source" position={Position.Top} isConnectable={false}
      title={`Stack output: ${wt(labels[port] ?? port)}`} style={{ left: `${(index + 1) / (ports.outputs.length + 1) * 100}%`, background: colours[port] ?? '#94a3b8', width: 13, height: 13, border: '2px solid #0f172a' }} />)}
    <p className="text-[10px] font-semibold uppercase tracking-[.18em] text-amber-400">{wt("Layer stack")}</p>
    <p className="mt-1 text-xl font-semibold text-amber-100">{stack.layerCount.toLocaleString('en-US')}{wt(" layers")}</p>
    <p className="mt-1 text-[11px] text-slate-400">{stack.memberCount}{wt(" decoder ")}{wt(stack.memberCount === 1 ? 'block' : 'blocks')}{wt(" · individual settings")}</p>
    <div className="mt-3 flex flex-wrap gap-1.5">{stack.variants.slice(0, 4).map(variant => <span key={wt(variant.label)}
      className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[10px] text-slate-300">{wt(variant.label)} · {variant.count}</span>)}
      {stack.variants.length > 4 && <span className="py-1 text-[10px] text-slate-400">+{stack.variants.length - 4}{wt(" variants")}</span>}
    </div>
    {data.selectedMember && <p className="mt-2 rounded bg-amber-400/10 px-2 py-1 text-[10px] text-amber-200">{wt("Selected: ")}{data.selectedMember}</p>}
    <div className="mt-3 flex flex-wrap gap-x-3 gap-y-1 border-t border-slate-700 pt-2 text-[10px]">
      {ports.inputs.map(port => <span key={'in-' + port} style={{ color: colours[port] ?? '#94a3b8' }}>↓ {wt(labels[port] ?? port)}</span>)}
      {ports.outputs.filter(port => port !== 'out').map(port => <span key={'out-' + port} style={{ color: colours[port] ?? '#94a3b8' }}>↑ {wt(labels[port] ?? port)}</span>)}
    </div>
    <div className="mt-3 flex items-center justify-between gap-2 text-[10px]"><span className="text-slate-400">{wt("Select to browse layers")}</span>
      <button type="button" className="nodrag nopan rounded border border-amber-700/60 px-2 py-1 text-amber-200 hover:bg-amber-500/10"
        onClick={event => { event.stopPropagation(); data.onExpand() }}>{wt("Expand stack")}</button>
    </div>
  </div>
}
