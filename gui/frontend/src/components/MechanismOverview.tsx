import { useMemo, useState } from 'react'
import type { Locale } from '../content/curriculum'
import type { EducationGraph, EducationNode, LanguageGraph, LanguageNode } from '../services/education'
import NeuronNetwork from './NeuronNetwork'

export interface StudyMechanism { id:string; kind:'ffn'|'gated_ffn'|'attention'; nodeIds:string[] }

/** Display groups reference the original operations; no executable graph is rewritten. */
export function studyMechanisms(graph:LanguageGraph):StudyMechanism[] {
  const nodes = new Map(graph.nodes.map(node=>[node.id,node]))
  const incoming = (id:string,port='input') => {
    const edges = graph.edges.filter(edge=>edge.target===id&&(edge.targetHandle||'input')===port)
    return edges.length===1 ? nodes.get(edges[0].source) : undefined
  }
  const onlyConsumer = (id:string,target:string) => {
    const edges=graph.edges.filter(edge=>edge.source===id)
    return edges.length===1&&edges[0].target===target
  }
  const groups:StudyMechanism[]=[],claimed=new Set<string>()
  const add = (kind:StudyMechanism['kind'],ids:string[]) => {
    const unique=Array.from(new Set(ids))
    if(unique.some(id=>claimed.has(id)))return
    unique.forEach(id=>claimed.add(id));groups.push({id:`${kind}:${unique.join(':')}`,kind,nodeIds:unique})
  }
  for(const down of graph.nodes.filter(node=>node.kind==='linear')) {
    const middle=incoming(down.id)
    if(middle?.kind==='activation') {
      const up=incoming(middle.id)
      if(up?.kind==='linear'&&onlyConsumer(up.id,middle.id)&&onlyConsumer(middle.id,down.id))add('ffn',[up.id,middle.id,down.id])
    } else if(middle?.kind==='multiply'&&onlyConsumer(middle.id,down.id)) {
      for(const [gatePort,upPort] of [['a','b'],['b','a']]) {
        const act=incoming(middle.id,gatePort),up=incoming(middle.id,upPort)
        const gate=act?incoming(act.id):undefined
        if(act?.kind==='activation'&&gate?.kind==='linear'&&up?.kind==='linear'&&incoming(gate.id)?.id===incoming(up.id)?.id&&incoming(gate.id)
          &&onlyConsumer(gate.id,act.id)&&onlyConsumer(act.id,middle.id)&&onlyConsumer(up.id,middle.id))add('gated_ffn',[gate.id,act.id,up.id,middle.id,down.id])
      }
    }
  }
  for(const mix of graph.nodes.filter(node=>node.kind==='attention_mix')) {
    const members=[mix.id],seen=new Set<string>()
    let scores=incoming(mix.id,'weights')
    while(scores&&['softmax','causal_mask'].includes(scores.kind)&&!seen.has(scores.id)) {
      seen.add(scores.id);members.push(scores.id);scores=incoming(scores.id)
    }
    if(scores?.kind!=='attention_scores'||!members.some(id=>nodes.get(id)?.kind==='softmax'))continue
    members.push(scores.id)
    const branches=[incoming(scores.id,'q'),incoming(scores.id,'k'),incoming(mix.id,'v')]
    const boundaries:string[]=[]
    let complete=true
    for(let branch of branches) {
      const visited=new Set<string>()
      while(branch&&['rope','split_heads','repeat_kv'].includes(branch.kind)&&!visited.has(branch.id)) {
        visited.add(branch.id);members.push(branch.id);branch=incoming(branch.id)
      }
      if(branch?.kind!=='linear'){complete=false;break}
      members.push(branch.id)
      const boundary=incoming(branch.id)
      if(!boundary){complete=false;break}
      boundaries.push(boundary.id)
    }
    if(!complete||new Set(boundaries).size!==1)continue
    let output=mix
    for(const kind of ['merge_heads','linear']) {
      const edges=graph.edges.filter(edge=>edge.source===output.id)
      const next=edges.length===1?nodes.get(edges[0].target):undefined
      if(next?.kind===kind&&incoming(next.id)?.id===output.id){members.push(next.id);output=next}
    }
    add('attention',members)
  }
  return groups
}

const introduced:Record<string,number>={attention_scores:8,attention_mix:8,causal_mask:8,split_heads:9,merge_heads:9,rope:16,repeat_kv:17,multiply:15}

function startsOpen(group:StudyMechanism,graph:LanguageGraph,chapter:number):boolean {
  return graph.nodes.some(node=>group.nodeIds.includes(node.id)&&((introduced[node.kind]||0)>=chapter||
    chapter<=18&&node.kind==='causal_mask'&&(node.params.window_size!==undefined||node.params.block_size!==undefined)))
}

function tokenObservation(group:StudyMechanism,graph:LanguageGraph,observation:Record<string,any>|undefined,position:number) {
  if(!observation)return undefined
  const layers=Array.isArray(observation.layers)?observation.layers:[]
  const first=group.nodeIds[0],source=graph.edges.find(edge=>edge.target===first&&(edge.targetHandle||'input')==='input')?.source
  const boundary=layers.find((layer:any)=>(layer.node_id||layer.id)===source)
  const vector=(layer:any,key:string)=>layer?.activation_shape?.length===3 ? layer[key]?.[position] : layer?.[key]
  const inputs=vector(boundary,'activations')
  return {...observation,sample:{normalized_inputs:inputs,inputs,boundary_for_node_id:first},layers:layers.filter((layer:any)=>group.nodeIds.includes(layer.node_id||layer.id)).map((layer:any)=>({...layer,
    activations:vector(layer,'activations'),gradients:vector(layer,'gradients'),
    activation_shape:layer.activation_shape?.length===3?[layer.activation_shape[0],layer.activation_shape[2]]:layer.activation_shape}))}
}

export default function MechanismOverview({graph,locale,chapterId,selectedNode,onSelectNode,observation}:{
  graph:LanguageGraph;locale:Locale;chapterId:string;selectedNode?:string;onSelectNode:(id:string)=>void;observation?:Record<string,any>
}) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  const groups=useMemo(()=>studyMechanisms(graph),[graph])
  const [disclosures,setDisclosures]=useState<Record<string,boolean>>({})
  const [position,setPosition]=useState(0)
  const byId=new Map(graph.nodes.map(node=>[node.id,node]))
  const membership=new Map(groups.flatMap(group=>group.nodeIds.map(id=>[id,group] as const)))
  const labels:Record<string,string>={tokens:t('Tokens','Tokens'),embedding:t('Représentations apprises','Learned representations'),positions:t('Indices des positions','Position indices'),one_hot:'One-hot',flatten:t('Assembler les valeurs','Flatten values'),last_token:t('Dernière position','Last position'),linear:t('Couche linéaire','Linear layer'),activation:t('Activation','Activation'),dropout:'Dropout',layer_norm:'LayerNorm',rms_norm:'RMSNorm',add:t('Addition résiduelle','Residual addition'),multiply:t('Produit de porte','Gated product'),rope:'RoPE',repeat_kv:t('Partage K/V','K/V sharing'),split_heads:t('Séparer les têtes','Split heads'),merge_heads:t('Réunir les têtes','Merge heads'),attention_scores:t('Scores Q/K','Q/K scores'),causal_mask:t('Masque causal','Causal mask'),softmax:'Softmax',attention_mix:t('Mélanger les valeurs','Mix values')}
  const label=(node:LanguageNode)=>labels[node.kind]||node.kind
  const name=(group:StudyMechanism)=>group.kind==='attention'?t('Attention','Attention'):group.kind==='gated_ffn'?t('FFN à porte','Gated FFN'):t('MLP / FFN','MLP / FFN')
  const summary=(node:LanguageNode)=>node.kind==='linear'?`${node.params.in_features??'?'} → ${node.params.out_features??'?'}`:Object.entries(node.params).filter(([key])=>key!=='bias').map(([key,value])=>`${key}=${value}`).join(' · ')
  const shown=new Set<string>()
  type OverviewItem={node:LanguageNode;group?:never}|{group:StudyMechanism;node?:never}
  const items=graph.nodes.flatMap<OverviewItem>(node=>{
    const group=membership.get(node.id)
    if(!group)return [{node}]
    if(shown.has(group.id))return []
    shown.add(group.id);return [{group}]
  })
  const tokens=Array.isArray(observation?.sample?.input_ids)?observation!.sample.input_ids:[]
  const selectedPosition=tokens.length?Math.min(position,tokens.length-1):0
  if(!graph.nodes.length)return null
  const operation=(node:LanguageNode)=><button type="button" key={node.id} onClick={()=>onSelectNode(node.id)} aria-pressed={selectedNode===node.id}
    className={`rounded-lg border px-3 py-2 text-left text-xs ${selectedNode===node.id?'border-cyan-300 bg-cyan-950':'border-slate-700 bg-slate-900 hover:border-cyan-500'}`}>
    <span className="block font-semibold text-slate-200">{label(node)}</span><span className="mt-1 block font-mono text-cyan-200">{summary(node)||t('Opération explicite','Explicit operation')}</span>
  </button>
  return <section aria-label={t('Mécanismes du réseau','Network mechanisms')} className="mb-4 rounded-xl border border-slate-700 bg-slate-950/60 p-4">
    <div className="mb-3"><h3 className="font-semibold text-slate-100">{t('Lire l’architecture','Read the architecture')}</h3><p className="mt-1 text-xs text-slate-400">{t('Ouvrir un mécanisme pour retrouver ses opérations et sélectionner la composante à modifier. Pour relier les opérations, utiliser « Connecter les briques » au-dessus ou ouvrir « Relier en glissant et placer les briques ».','Open a mechanism to find its operations and select a component to edit. To connect operations, use “Connect bricks” above or open “Drag to connect and arrange bricks”.')}</p></div>
    <div className="grid items-start gap-3 md:grid-cols-2">{items.map(item=>item.node?<div key={item.node.id}>{operation(item.node)}</div>:(()=>{
      const group=item.group,open=disclosures[group.id]??startsOpen(group,graph,Number(chapterId)),members=group.nodeIds.map(id=>byId.get(id)!).filter(Boolean)
      const classic=group.kind==='ffn'&&members.every(node=>['linear','activation','dropout'].includes(node.kind))
      const selected=!!selectedNode&&group.nodeIds.includes(selectedNode)
      const activation=members.find(node=>node.kind==='activation')?.params.name
      const first=members.find(node=>node.kind==='linear'),last=[...members].reverse().find(node=>node.kind==='linear')
      return <div key={group.id} className={`min-w-0 rounded-xl border p-3 ${selected?'border-cyan-400':'border-slate-700'}`}>
        <button type="button" aria-expanded={open} aria-label={`${t('Déplier','Expand')} ${name(group)} ${groups.indexOf(group)+1}`} onClick={()=>setDisclosures(previous=>({...previous,[group.id]:!open}))} className="flex w-full items-start gap-3 text-left">
          <span className="text-cyan-300" aria-hidden="true">{open?'▾':'▸'}</span><span className="flex-1"><strong className="block text-sm">{name(group)}</strong><span className="mt-1 block text-xs text-slate-400">{members.length} {t('opérations','operations')}{group.kind!=='attention'?` · ${first?.params.in_features??'?'} → ${first?.params.out_features??'?'} → ${last?.params.out_features??'?'}`:''}{activation?` · ${activation}`:''}</span></span>
        </button>
        {open&&<div className="mt-3 space-y-3"><p className="text-xs text-slate-400">{group.kind==='attention'?t('Les projections Q/K/V, les scores, le masque éventuel et le mélange sont les opérations du graphe ci-dessous.','Q/K/V projections, scores, optional mask and mixing are the graph operations below.'):t('Ce réseau transforme la représentation reçue. Dans un transformer, les mêmes poids du FFN sont appliqués séparément à chaque position.','This network transforms its input representation. In a transformer, the same FFN weights are applied independently at each position.')}</p>
          <div className="flex flex-wrap gap-2">{members.map(operation)}</div>
          {classic&&<><label className="text-xs text-slate-400">{t('Position de la capture','Captured position')} {tokens.length>0?<select aria-label={t('Position du FFN','FFN position')} value={selectedPosition} onChange={event=>setPosition(Number(event.target.value))} className="rounded border border-slate-700 bg-slate-900 p-1">{tokens.map((id:number,index:number)=><option key={index} value={index}>{index} · {observation?.sample?.input_tokens?.[index]??id}</option>)}</select>:t('Aucune valeur capturée','No captured value')}</label>
            <NeuronNetwork graph={{nodes:members as EducationNode[],edges:graph.edges.filter(edge=>group.nodeIds.includes(edge.source)&&group.nodeIds.includes(edge.target)).map(({source,target})=>({source,target}))} as EducationGraph} locale={locale} selectedNode={selectedNode} onSelectNode={onSelectNode} observation={tokenObservation(group,graph,observation,selectedPosition)} defaultView="neurons"/>
          </>}
          <details className="text-xs text-slate-400"><summary className="cursor-pointer">{t('Connexions internes','Internal connections')}</summary><ul className="mt-2 space-y-1">{graph.edges.filter(edge=>group.nodeIds.includes(edge.source)&&group.nodeIds.includes(edge.target)).map((edge,index)=><li key={index}>{label(byId.get(edge.source)!)} ({edge.source}) → {label(byId.get(edge.target)!)} ({edge.target}) · {edge.targetHandle||'input'}</li>)}</ul></details>
        </div>}
      </div>
    })())}</div>
    {groups.length>0&&<details className="mt-3 text-xs text-slate-400"><summary className="cursor-pointer">{t('Connexions entre les mécanismes','Connections between mechanisms')}</summary><ul className="mt-2 space-y-1">{graph.edges.filter(edge=>membership.get(edge.source)?.id!==membership.get(edge.target)?.id||!membership.has(edge.source)).map((edge,index)=>{
      const source=byId.get(edge.source),target=byId.get(edge.target)
      return <li key={index}>{membership.has(edge.source)?name(membership.get(edge.source)!):source?label(source):edge.source} ({edge.source}) → {membership.has(edge.target)?name(membership.get(edge.target)!):target?label(target):edge.target} ({edge.target}) · {edge.targetHandle||'input'}</li>
    })}</ul></details>}
  </section>
}
