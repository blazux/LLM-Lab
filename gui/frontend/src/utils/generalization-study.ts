import type { EducationGraph, EducationProject, EducationRun } from '../services/education'
import { RECOMMENDED_IMAGE_AUGMENTATION } from './image-augmentation'

export const GENERALIZATION_VARIANTS = ['none', 'dropout', 'augmentation'] as const
export type GeneralizationVariant = typeof GENERALIZATION_VARIANTS[number]
const copy = <T,>(value:T):T => JSON.parse(JSON.stringify(value))

function withoutDropout(graph:EducationGraph):EducationGraph {
  const removed = new Set(graph.nodes.filter(node=>node.kind==='dropout').map(node=>node.id))
  const targets = (id:string, seen=new Set<string>()):string[] => {
    if(!removed.has(id))return [id]
    if(seen.has(id))return []
    const visited = new Set([...seen,id])
    return graph.edges.filter(edge=>edge.source===id).flatMap(edge=>targets(edge.target,visited))
  }
  const edges = graph.edges.filter(edge=>!removed.has(edge.source)).flatMap(edge=>targets(edge.target).map(target=>({source:edge.source,target})))
  return {nodes:copy(graph.nodes.filter(node=>!removed.has(node.id))),edges:edges.filter((edge,index)=>edges.findIndex(other=>other.source===edge.source&&other.target===edge.target)===index)}
}

/** A separate construction: the source project's settings are never mutated. */
export function generalizationBaseline(source:EducationProject):EducationProject {
  return {...copy(source),graph:withoutDropout(source.graph),
    task:{normalization:'unit',train_fraction:.9,validation_fraction:.1,...copy(source.task),noise:0,augmentation:{}},
    training:{...copy(source.training),optimizer:source.training.optimizer||'adam',seed:source.training.seed??42,weight_decay:0}}
}

export function generalizationVariant(source:EducationProject,variant:GeneralizationVariant,probability=.2):EducationProject {
  const result = generalizationBaseline(source)
  if(variant==='augmentation')result.task.augmentation={...RECOMMENDED_IMAGE_AUGMENTATION}
  if(variant==='dropout'){
    if(!Number.isFinite(probability)||probability<=0||probability>=1)throw new Error('dropout_probability')
    const origin = result.graph.nodes.find(node=>node.kind==='activation'&&result.graph.edges.some(edge=>edge.source===node.id))
      ||result.graph.nodes.find(node=>node.kind==='linear'&&result.graph.edges.some(edge=>edge.source===node.id))
    const edge = origin&&result.graph.edges.find(edge=>edge.source===origin.id)
    if(!edge)throw new Error('dropout_connection')
    let id = `${edge.source}-study-dropout`
    while(result.graph.nodes.some(node=>node.id===id))id+='-copy'
    result.graph.nodes.push({id,kind:'dropout',params:{p:probability}})
    result.graph.edges=result.graph.edges.filter(item=>item!==edge)
    result.graph.edges.push({source:edge.source,target:id},{source:id,target:edge.target})
  }
  return result
}

function sorted(value:unknown):unknown {
  if(Array.isArray(value))return value.map(sorted)
  if(value&&typeof value==='object')return Object.fromEntries(Object.entries(value).sort(([a],[b])=>a.localeCompare(b)).map(([key,item])=>[key,sorted(item)]))
  return value
}

/** Match the whole experiment, including the budget; canvas positions are display-only. */
export function generalizationConfiguration(value:Pick<EducationProject,'graph'|'task'|'training'>):string {
  const graph={nodes:value.graph.nodes.map(({position,...node})=>node).sort((a,b)=>a.id.localeCompare(b.id)),
    edges:[...value.graph.edges].sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)))}
  const task={...value.task}
  if(!task.augmentation||!Object.keys(task.augmentation as object).length)delete task.augmentation
  return JSON.stringify(sorted({graph,task,training:value.training}))
}

export function latestGeneralizationRun(runs:EducationRun[],configuration:EducationProject):EducationRun|undefined {
  const signature=generalizationConfiguration(configuration)
  return runs.filter(run=>run.status==='completed'&&!run.request?.resume_run_id&&run.request&&generalizationConfiguration(run.request)===signature)
    .sort((a,b)=>(b.created_at||'').localeCompare(a.created_at||''))[0]
}
