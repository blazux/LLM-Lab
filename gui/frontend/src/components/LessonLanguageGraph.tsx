import { useEffect, useMemo, useRef, useState } from 'react'
import ReactFlow, { Background, Handle, Position, type Connection, type EdgeChange, type NodeChange, type NodeProps } from 'reactflow'
import 'reactflow/dist/style.css'
import type { Locale } from '../content/curriculum'
import type { LanguageGraph, LanguageKind, LanguageNode } from '../services/education'
import { languageOperationLabels, languageOperationSummary } from '../utils/language-operations'
import { studyMechanisms, type StudyMechanism } from './MechanismOverview'
import FlowControls from './FlowControls'

export interface LessonLanguageGraphProps {
  graph: LanguageGraph
  locale: Locale
  chapterId: string
  focusKinds: LanguageKind[]
  selectedNode?: string
  onSelectNode: (id: string) => void
  onAddNode: (kind: LanguageKind) => void
  onConnect: (sourceId: string, targetId: string, targetPort: string) => void
  onGraphChange: (graph: LanguageGraph) => void
  errorNodeId?: string
}

interface InputPort { id: string; label: string; targets: { id: string; port: string }[] }
interface OutputPort { id: string; label: string; source: string }
interface DisplayNode { id: string; members: string[]; group?: StudyMechanism; inputs: InputPort[]; outputs: OutputPort[]; position: {x:number;y:number} }
const control = 'rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 hover:border-cyan-400 disabled:opacity-30'

function ports(kind: string): string[] {
  if(kind==='tokens')return []
  if(kind==='add'||kind==='multiply')return ['a','b']
  if(kind==='attention_scores')return ['q','k']
  if(kind==='attention_mix')return ['weights','v']
  if(kind==='expert_bank')return ['input','routing']
  if(kind==='expert_mix')return ['experts','weights']
  if(kind==='delta_rule')return ['q','k','v','beta','decay']
  if(kind==='selected_attention')return ['q','k','v','index']
  return ['input']
}
const edgeKey = (edge: LanguageGraph['edges'][number]) => JSON.stringify([edge.source,edge.target,edge.targetHandle||'input'])

function LessonNode({ data, selected }: NodeProps) {
  return <div className={`w-[190px] rounded-xl border-2 bg-slate-900 p-2 text-slate-100 ${data.error?'border-rose-400':selected?'border-cyan-300':data.group?'border-cyan-900':'border-slate-700'}`}>
    <button type="button" className="nodrag w-full text-left text-xs font-semibold text-cyan-100" aria-pressed={selected} onClick={event=>{event.stopPropagation();data.select()}}>{data.title}</button>
    <p className="mt-1 break-words font-mono text-[10px] text-slate-400">{data.summary}</p>
    {data.group&&<p className="mt-1 text-[10px] text-cyan-300">{data.expandLabel}</p>}
    <div className="mt-2 flex flex-wrap gap-1">
      {data.inputs.map((input:InputPort,index:number)=><div key={input.id} className="relative">
        <Handle id={input.id} type="target" position={Position.Left} style={{left:-10,top:11,opacity:.75}}/>
        <button type="button" className={`nodrag ${control} ${data.pending?'border-cyan-700':''}`} disabled={data.pendingDisplay===data.id} aria-label={`${input.label} · ${data.title}`} onClick={event=>{event.stopPropagation();data.connectInput(input)}}>{input.label}</button>
      </div>)}
    </div>
    <div className="mt-2 flex flex-wrap justify-end gap-1">
      {data.outputs.map((output:OutputPort)=><div key={output.id} className="relative">
        <button type="button" className={`nodrag ${control} ${data.pendingSource===output.source?'border-cyan-300 bg-cyan-950':''}`} aria-pressed={data.pendingSource===output.source} aria-label={`${output.label} · ${data.title}`} onClick={event=>{event.stopPropagation();data.chooseOutput(output)}}>{output.label}</button>
        <Handle id={output.id} type="source" position={Position.Right} style={{right:-10,top:11,opacity:.75}}/>
      </div>)}
    </div>
  </div>
}
const nodeTypes={lesson:LessonNode}

/** Projects the executable operations into a single editable diagram. Groups never replace stored operations. */
export default function LessonLanguageGraph({graph,locale,chapterId,focusKinds,selectedNode,onSelectNode,onAddNode,onConnect,onGraphChange,errorNodeId}:LessonLanguageGraphProps) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  const graphRef=useRef(graph);graphRef.current=graph
  const labels=languageOperationLabels(t)
  const groups=useMemo(()=>studyMechanisms(graph),[graph])
  const [disclosures,setDisclosures]=useState<Record<string,boolean>>({})
  const [pending,setPending]=useState<{source:string;display:string}>()
  const pendingRef=useRef(pending);pendingRef.current=pending
  const [selectedEdge,setSelectedEdge]=useState('')
  const groupName=(group:StudyMechanism)=>group.kind==='attention'?t('Attention','Attention'):group.kind==='gated_ffn'?t('FFN à porte','Gated FFN'):'MLP / FFN'
  const expanded=(group:StudyMechanism)=>disclosures[group.id]??(group.kind==='attention'&&['08','09','16','17','18'].includes(chapterId)||group.kind==='gated_ffn'&&chapterId==='15'||group.kind==='ffn'&&chapterId==='05')
  const byId=new Map(graph.nodes.map(node=>[node.id,node]))
  useEffect(()=>{
    if(pending&&!graph.nodes.some(node=>node.id===pending.source)){pendingRef.current=undefined;setPending(undefined)}
  },[graph.nodes,pending?.source])
  const membership=new Map(groups.flatMap(group=>group.nodeIds.map(id=>[id,group] as const)))
  const sourceName=(id:string)=>{const node=byId.get(id);return node?`${labels[node.kind]} ${languageOperationSummary(node,t)}`:id}
  const portName=(port:string)=>port==='input'?t('← Entrée','← Input'):({q:'← Q',k:'← K',v:'← V',a:'← a',b:'← b',weights:t('← Poids','← Weights'),routing:t('← Routage','← Routing'),experts:t('← Experts','← Experts'),beta:'← β',decay:t('← Rétention','← Retention'),index:t('← Index','← Index')} as Record<string,string>)[port]||`← ${port}`
  const displayed:DisplayNode[]=[]
  const seen=new Set<string>()
  for(const [index,node] of graph.nodes.entries()) {
    const group=membership.get(node.id)
    if(group&&!expanded(group)) {
      if(seen.has(group.id))continue
      seen.add(group.id)
      const members=graph.nodes.filter(item=>group.nodeIds.includes(item.id))
      const memberIds=new Set(group.nodeIds)
      const rootPorts=members.flatMap(item=>ports(item.kind).filter(port=>!graph.edges.some(edge=>edge.target===item.id&&(edge.targetHandle||'input')===port&&memberIds.has(edge.source))).map(port=>({id:item.id,port})))
      const outputIds=members.filter(item=>!graph.edges.some(edge=>edge.source===item.id&&memberIds.has(edge.target))||graph.edges.some(edge=>edge.source===item.id&&!memberIds.has(edge.target))).map(item=>item.id)
      displayed.push({id:`__lesson_group__${group.id}`,members:group.nodeIds,group,
        inputs:rootPorts.length?[{id:'input',label:t('← Entrée','← Input'),targets:rootPorts}]:[],
        outputs:outputIds.map(id=>({id:`out:${id}`,source:id,label:outputIds.length>1?`${t('Sortie','Output')} ${sourceName(id)} →`:t('Sortie →','Output →')})),
        position:members[0]?.position||{x:(displayed.length%4)*230,y:Math.floor(displayed.length/4)*205}})
    }else displayed.push({id:node.id,members:[node.id],inputs:ports(node.kind).map(port=>({id:port,label:portName(port),targets:[{id:node.id,port}]})),outputs:[{id:'output',source:node.id,label:t('Sortie →','Output →')}],position:node.position||{x:(displayed.length%4)*230,y:Math.floor(displayed.length/4)*205}})
  }
  const displayFor=new Map(displayed.flatMap(item=>item.members.map(id=>[id,item] as const)))
  const finish=(target:DisplayNode,input:InputPort,source=pendingRef.current?.source,sourceDisplay=pendingRef.current?.display)=>{
    if(!source||sourceDisplay===target.id||!byId.has(source))return
    input.targets.forEach(item=>{if(item.id!==source)onConnect(source,item.id,item.port)})
    pendingRef.current=undefined;setPending(undefined)
  }
  const connect=(connection:Connection)=>{
    const from=displayed.find(item=>item.id===connection.source),to=displayed.find(item=>item.id===connection.target)
    if(!from||!to||from.id===to.id)return
    const output=from.outputs.find(port=>port.id===connection.sourceHandle)||from.outputs[0]
    const input=to.inputs.find(port=>port.id===connection.targetHandle)||to.inputs[0]
    if(output&&input)finish(to,input,output.source,from.id)
  }
  const nodes=displayed.map(item=>{
    const node=byId.get(item.members[0])!
    return {id:item.id,type:'lesson',position:item.position,deletable:false,selected:!!selectedNode&&item.members.includes(selectedNode),data:{id:item.id,title:item.group?groupName(item.group):labels[node.kind],summary:item.group?`${item.members.length} ${t('opérations','operations')}`:languageOperationSummary(node,t),group:!!item.group,expandLabel:t('Cliquer pour ouvrir ce bloc','Click to open this block'),error:!!errorNodeId&&item.members.includes(errorNodeId),inputs:item.inputs,outputs:item.outputs,pending:!!pending,pendingSource:pending?.source,pendingDisplay:pending?.display,
      select:()=>{setSelectedEdge('');if(item.group)setDisclosures(previous=>({...previous,[item.group!.id]:true}));onSelectNode(item.members[0])},
      chooseOutput:(output:OutputPort)=>{const next={source:output.source,display:item.id};pendingRef.current=next;setPending(next);setSelectedEdge('')},
      connectInput:(input:InputPort)=>finish(item,input)}}
  })
  const edgesMap=new Map<string,{id:string;source:string;target:string;sourceHandle:string;targetHandle:string;originals:string[];selected:boolean}>()
  graph.edges.forEach(edge=>{
    const from=displayFor.get(edge.source),to=displayFor.get(edge.target)
    if(!from||!to||from.id===to.id)return
    const output=from.outputs.find(port=>port.source===edge.source)
    const input=to.inputs.find(port=>port.targets.some(target=>target.id===edge.target&&target.port===(edge.targetHandle||'input')))
    if(!output||!input)return
    const id=JSON.stringify([from.id,to.id,output.id,input.id])
    const previous=edgesMap.get(id)
    if(previous)previous.originals.push(edgeKey(edge))
    else edgesMap.set(id,{id,source:from.id,target:to.id,sourceHandle:output.id,targetHandle:input.id,originals:[edgeKey(edge)],selected:id===selectedEdge})
  })
  const edges=[...edgesMap.values()]
  const removeEdge=(id:string)=>{
    const removed=new Set(edgesMap.get(id)?.originals||[])
    if(removed.size){const current=graphRef.current;onGraphChange({...current,edges:current.edges.filter(edge=>!removed.has(edgeKey(edge)))})}
    setSelectedEdge('')
  }
  const changeNodes=(changes:NodeChange[])=>{
    const selection=changes.find((change):change is Extract<NodeChange,{type:'select'}>=>change.type==='select'&&change.selected)
    const selectedDisplay=selection&&displayed.find(item=>item.id===selection.id)
    if(selectedDisplay){setSelectedEdge('');onSelectNode(selectedDisplay.members[0])}
    const moved=changes.filter((change):change is Extract<NodeChange,{type:'position'}>=>change.type==='position'&&!!change.position)
    if(!moved.length)return
    const delta=new Map<string,{x:number;y:number}>()
    moved.forEach(change=>{
      const item=displayed.find(candidate=>candidate.id===change.id)
      if(!item||!change.position)return
      item.members.forEach((id,index)=>{const original=byId.get(id)?.position||{x:item.position.x+(index%3)*230,y:item.position.y+Math.floor(index/3)*205};delta.set(id,{x:original.x+change.position!.x-item.position.x,y:original.y+change.position!.y-item.position.y})})
    })
    const current=graphRef.current
    onGraphChange({...current,nodes:current.nodes.map(node=>delta.has(node.id)?{...node,position:delta.get(node.id)}:node)})
  }
  const focusedGroup=groups.find(group=>group.nodeIds.includes(selectedNode||'')&&expanded(group))
  return <section aria-label={t('Construction du mécanisme','Mechanism construction')} className="min-w-0">
    {focusKinds.length>0&&<div role="toolbar" aria-label={t('Ajouter une opération','Add an operation')} className="mb-2 flex flex-wrap gap-2">{[...new Set(focusKinds)].map(kind=><button key={kind} className={control} onClick={()=>onAddNode(kind)}>+ {labels[kind]}{chapterId==='15'&&kind==='rms_norm'?t(' · facultatif',' · optional'):''}</button>)}</div>}
    <div className="mb-2 flex items-center gap-2 text-xs text-slate-400"><p className="flex-1">{pending?`${t('Sortie choisie','Selected output')} : ${sourceName(pending.source)}. ${t('Choisir son entrée d’arrivée.','Choose its destination input.')}`:t('Cliquer sur une brique pour modifier ses réglages à droite. Relier « Sortie → » à une entrée. Pour retirer une connexion : cliquer sur le trait, puis Suppr.','Click a brick to edit its settings on the right. Connect “Output →” to an input. To remove a connection, click its line and press Delete.')}</p>{pending&&<button className={control} onClick={()=>{pendingRef.current=undefined;setPending(undefined)}}>{t('Annuler','Cancel')}</button>}</div>
    <div tabIndex={0} className="relative h-[430px] overflow-hidden rounded-xl border border-slate-800 bg-slate-950" onKeyDown={event=>{
      if(selectedEdge&&['Delete','Backspace'].includes(event.key)){event.preventDefault();event.stopPropagation();removeEdge(selectedEdge)}
    }}>
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} onConnect={connect} onNodeClick={(_,node)=>node.data.select()} onNodesChange={changeNodes} onEdgesChange={(changes:EdgeChange[])=>{const choices=changes.filter((change):change is Extract<EdgeChange,{type:'select'}>=>change.type==='select');if(choices.length)setSelectedEdge(choices.find(change=>change.selected)?.id||'')}} onEdgeClick={(_,edge)=>setSelectedEdge(edge.id)} onPaneClick={()=>setSelectedEdge('')} nodeDragThreshold={3} deleteKeyCode={null} fitView minZoom={.12} maxZoom={1.6}>
        <Background gap={20} color="#233249"/><FlowControls/>
      </ReactFlow>
      {!nodes.length&&<p className="pointer-events-none absolute inset-0 flex items-center justify-center px-5 text-center text-sm text-slate-400">{t('Ajouter les opérations du mécanisme à construire.','Add the operations for the mechanism being built.')}</p>}
      {focusedGroup&&<button className={`${control} absolute right-2 top-2 z-10 bg-slate-900`} onClick={()=>setDisclosures(previous=>({...previous,[focusedGroup.id]:false}))}>{t('Réduire','Collapse')} {groupName(focusedGroup)}</button>}
      {selectedEdge&&<p className="pointer-events-none absolute bottom-2 right-2 rounded bg-slate-900 px-2 py-1 text-xs text-cyan-100">{t('Connexion sélectionnée · Suppr pour retirer','Connection selected · Delete to remove')}</p>}
    </div>
  </section>
}
