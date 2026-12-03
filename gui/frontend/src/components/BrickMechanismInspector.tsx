import { useWorkshopText } from "../content/workshop-locale"
import type { AssemblyGraph, AssemblyNode, ModelConfig } from '../types'
import AttentionMechanism from './mechanisms/AttentionMechanism'
import DeltaNetMechanism from './mechanisms/DeltaNetMechanism'
import PLEMechanism from './mechanisms/PLEMechanism'

export interface BrickMechanismInspectorProps {
  node: AssemblyNode
  graph: AssemblyGraph
  config: ModelConfig
  onSelectNode?: (id: string, childPath?: string[]) => void
}

/** Explanatory diagrams only. These controls never execute or edit the model. */
export default function BrickMechanismInspector(props: BrickMechanismInspectorProps) {
  const wt = useWorkshopText()
  const { node, config } = props
  let mechanism
  if (node.kind === 'attention' || node.kind === 'modern_attention') {
    mechanism = <AttentionMechanism key={node.id} node={node} config={config} />
  } else if (node.kind === 'ple_embedding' || node.kind === 'ple_apply') {
    mechanism = <PLEMechanism key={node.id} {...props} />
  } else if (node.kind === 'gated_deltanet') {
    mechanism = <DeltaNetMechanism key={node.id} node={node} config={config} />
  } else return null

  return <section aria-label={wt("Mechanism illustration")} className="mt-5 min-w-0 space-y-4 border-t border-slate-700 pt-4 text-xs leading-5 text-slate-300">
    <header><h3 className="font-semibold text-slate-100">{wt("Inside this brick")}</h3><p className="mt-1 text-[11px] text-amber-200">{wt("Illustration · no model measurements")}</p></header>
    {mechanism}
  </section>
}
