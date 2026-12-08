import axios from 'axios'

export interface CurriculumChapterProgress {
  visited?: boolean
  visited_at?: string
  project_id?: string | null
  run_id?: string | null
  [key: string]: unknown
}
export interface CurriculumState {
  schema_version: number
  revision: number
  data: Record<string, unknown>
  updated_at?: string
}
type Entry = { changes: Record<string, unknown>; base: Record<string, unknown>; known: string[]; replace?: boolean; serial: number }
const endpoint='/api/education/state', pendingKey='llmlab-curriculum-state-pending:1'
const copy=<T,>(value:T):T=>value===undefined?value:JSON.parse(JSON.stringify(value))
function canonical(value:unknown):unknown {
  if(Array.isArray(value))return value.map(canonical)
  if(value&&typeof value==='object')return Object.fromEntries(Object.entries(value).sort(([a],[b])=>a.localeCompare(b)).map(([key,item])=>[key,canonical(item)]))
  return value
}
const equal=(a:unknown,b:unknown)=>JSON.stringify(canonical(a))===JSON.stringify(canonical(b))
const object=(value:unknown):Record<string,unknown>=>value&&typeof value==='object'&&!Array.isArray(value)?value as Record<string,unknown>:{}
const navigation=(key:string,field:string)=>key==='last_chapter'||/^chapter:\d{2}$/.test(key)&&['visited','visited_at','project_id','run_id'].includes(field)
const listeners=new Set<()=>void>()
let state:CurriculumState|undefined, loading:Promise<CurriculumState>|undefined, worker:Promise<CurriculumState>|undefined
let serial=0, retryTimer:ReturnType<typeof setTimeout>|undefined, retryDelay=1500, blocked=false
let retryLoad=false
let legacyMigrated=false
let backupError:Error|undefined
let pending:Record<string,Entry>={}
try {const saved=JSON.parse(localStorage.getItem(pendingKey)||'null');if(saved?.version===1&&saved.entries&&typeof saved.entries==='object'){pending=saved.entries;serial=Math.max(0,...Object.values(pending).map(item=>item.serial||0))}}catch { /* The server copy remains authoritative when no pending envelope can be read. */ }
const notify=()=>listeners.forEach(listener=>listener())
function retain() {
  try{
    if(Object.keys(pending).length)localStorage.setItem(pendingKey,JSON.stringify({version:1,entries:pending}))
    else localStorage.removeItem(pendingKey)
    backupError=undefined
  }catch{backupError=new Error('The local curriculum backup is unavailable.')}
}
function optimistic():CurriculumState|undefined {
  if(!state)return
  const data={...state.data}
  for(const [key,entry] of Object.entries(pending)){
    const value=entry.replace?entry.changes.value:{...object(data[key]),...entry.changes}
    if(value===null)delete data[key];else data[key]=value
  }
  return {...state,data}
}
export function peekCurriculumState(){return optimistic()}
export function getCurriculumBackupError(){return backupError}
export function hasPendingCurriculumState(key?:string){return key?!!pending[key]:Object.keys(pending).length>0}
export function subscribeCurriculumState(listener:()=>void){listeners.add(listener);return()=>{listeners.delete(listener)}}
function scheduleRetry(reload=false){
  retryLoad=retryLoad||reload
  if(blocked||retryTimer)return
  retryTimer=setTimeout(()=>{retryTimer=undefined;const reload=retryLoad;retryLoad=false;void (reload?load().then(()=>drain()):drain()).catch(()=>{})},retryDelay)
  retryDelay=Math.min(retryDelay*2,30000)
}
async function load():Promise<CurriculumState>{
  if(!loading)loading=axios.get<CurriculumState>(endpoint).then(response=>{
    state=response.data;retryDelay=1500
    if(!legacyMigrated){
      legacyMigrated=true
      try{
        const legacy=JSON.parse(localStorage.getItem('llmlab-education-progress')||'null')
        let changed=false
        for(let number=1;number<=44;number++){
          const chapter=String(number).padStart(2,'0'),key=`chapter:${chapter}`
          if(legacy?.[chapter]?.visited===true&&object(state.data[key]).visited!==true){queue(key,{visited:true},false,true);changed=true}
        }
        if(changed)retain()
      }catch{ /* Existing server progress is retained when the older browser record is unreadable. */ }
    }
    notify();return response.data
  }).catch(error=>{if(!error?.response||error.response.status>=500)scheduleRetry(true);throw error}).finally(()=>{loading=undefined})
  return loading
}
export async function getCurriculumState(refresh=false):Promise<CurriculumState>{
  if(!state||refresh)await load()
  if(Object.keys(pending).length&&!worker&&!blocked)void drain().catch(()=>{})
  return optimistic()!
}
export async function getChapterProgress(chapterId:string):Promise<CurriculumChapterProgress>{
  return copy(object((await getCurriculumState()).data[`chapter:${chapterId}`])) as CurriculumChapterProgress
}
function queue(key:string,changes:Record<string,unknown>,replace=false,quiet=false){
  const previous=pending[key]
  const entry:Entry=previous&&!!previous.replace===replace?{...previous,changes:{...previous.changes,...copy(changes)},base:{...previous.base},known:[...previous.known],serial:++serial}:{changes:copy(changes),base:{},known:[],replace,serial:++serial}
  if(state){
    for(const field of Object.keys(changes))if(!entry.known.includes(field)){
      entry.base[field]=copy(replace?state.data[key]:object(state.data[key])[field]);entry.known.push(field)
    }
  }
  pending={...pending,[key]:entry};if(!quiet){retain();notify()}
}
async function drain():Promise<CurriculumState>{
  if(worker)return worker
  if(blocked)throw new Error('The saved curriculum state changed in another browser. Retry to save the pending changes.')
  if(!Object.keys(pending).length){if(!state)await load();return optimistic()!}
  worker=(async()=>{
    try{
      if(!state)await load()
      while(Object.keys(pending).length){
        const batch=copy(pending), changes:Record<string,unknown>={}
        for(const [key,entry] of Object.entries(batch)){
          for(const field of Object.keys(entry.changes))if(!entry.known.includes(field)){
            entry.base[field]=copy(entry.replace?state!.data[key]:object(state!.data[key])[field]);entry.known.push(field)
            if(pending[key]?.serial===entry.serial)pending[key]=copy(entry)
          }
          changes[key]=entry.replace?entry.changes.value:{...object(state!.data[key]),...entry.changes}
        }
        retain()
        try{
          const response=await axios.patch<CurriculumState>(endpoint,{expected_revision:state!.revision,changes})
          state=response.data
          for(const [key,entry] of Object.entries(batch)){
            if(pending[key]?.serial===entry.serial)delete pending[key]
            else if(pending[key])for(const field of pending[key].known)pending[key].base[field]=copy(pending[key].replace?state.data[key]:object(state.data[key])[field])
          }
          retain();retryDelay=1500;notify()
        }catch(error:any){
          const current=error?.response?.status===409?error?.response?.data?.detail?.current:undefined
          if(!current?.data)throw error
          state=current
          const conflict=Object.entries(batch).some(([key,entry])=>Object.keys(entry.changes).some(field=>{
            if(navigation(key,field))return false
            const remote=entry.replace?state!.data[key]:object(state!.data[key])[field]
            const wanted=entry.changes[field]
            return !equal(remote,entry.base[field])&&!equal(remote,wanted)
          }))
          if(conflict){blocked=true;notify();throw error}
          for(const [key,entry] of Object.entries(pending)){
            if(entry.replace||!/^chapter:\d{2}$/.test(key))continue
            const remote=object(state!.data[key]),patch=entry.changes
            if(Object.prototype.hasOwnProperty.call(patch,'visited'))patch.visited=patch.visited===true||remote.visited===true
            if(typeof patch.visited_at==='string'&&typeof remote.visited_at==='string'&&Date.parse(remote.visited_at)>Date.parse(patch.visited_at))patch.visited_at=remote.visited_at
            if(Object.prototype.hasOwnProperty.call(patch,'project_id')&&patch.project_id!==remote.project_id&&!Object.prototype.hasOwnProperty.call(patch,'run_id'))patch.run_id=null
          }
          retain();notify()
          // Other chapter fields changed: rebase only the fields queued here.
        }
      }
      return optimistic()!
    }catch(error:any){if(!blocked&&(!error?.response||error.response.status>=500))scheduleRetry();throw error}
    finally{worker=undefined}
  })()
  return worker
}
export function updateCurriculumState(changes:Record<string,unknown>):Promise<CurriculumState>{
  for(const [key,value] of Object.entries(changes))queue(key,{value},true)
  return drain()
}
export function stageChapterProgress(chapterId:string,changes:Partial<CurriculumChapterProgress>):void {
  const key=`chapter:${chapterId}`, current=object(optimistic()?.data[key])
  const patch={...changes}
  if(Object.prototype.hasOwnProperty.call(patch,'project_id')&&patch.project_id!==current.project_id&&!Object.prototype.hasOwnProperty.call(patch,'run_id'))patch.run_id=null
  queue(key,patch)
}
export function flushCurriculumState(){return drain()}
export function updateChapterProgress(chapterId:string,changes:Partial<CurriculumChapterProgress>):Promise<CurriculumState>{
  stageChapterProgress(chapterId,changes)
  return drain()
}
export function markChapterVisited(chapterId:string):Promise<CurriculumState>{
  queue(`chapter:${chapterId}`,{visited:true,visited_at:new Date().toISOString()})
  queue('last_chapter',{value:chapterId},true)
  return drain()
}
export function selectChapterRun(chapterId:string,runId:string|null,projectId?:string):Promise<CurriculumState>{
  return updateChapterProgress(chapterId,{run_id:runId,...(projectId?{project_id:projectId}:{})})
}
export async function retryCurriculumState():Promise<CurriculumState>{
  if(retryTimer){clearTimeout(retryTimer);retryTimer=undefined}
  await load()
  if(blocked){
    // Explicit retry applies the retained edits to the newly read state.
    for(const [key,entry] of Object.entries(pending))for(const field of Object.keys(entry.changes))entry.base[field]=copy(entry.replace?state!.data[key]:object(state!.data[key])[field])
    blocked=false;retain()
  }
  return drain()
}
