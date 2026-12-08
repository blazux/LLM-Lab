import { useCallback, useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from 'react'
import { readLocale } from '../context/LocaleContext'
import * as api from '../services/education'
import { getChapterProgress, updateChapterProgress } from '../services/curriculumProgress'

export interface CurriculumProjectShape {
  id?:string; revision?:number; chapter_id:string; name:string
  curriculum_version?:string
  graph:{nodes:unknown[];edges:unknown[]}; task:Record<string,unknown>; training:Record<string,unknown>; updated_at?:string
}
interface Options<T extends CurriculumProjectShape> {
  chapterId:string|undefined
  project:T
  setProject:Dispatch<SetStateAction<T>>
  storageKey:string
  saveProject?:(project:T)=>Promise<T>
  onRestore?:(project:T)=>void
  enabled?:boolean
}
type Pending<T>={project:T;visibleSignature:string}
type Snapshot<T>=Pending<T>&{resolve:(value:T)=>void;reject:(error:unknown)=>void}
type Session<T extends CurriculumProjectShape>={current:T; initialSignature:string; pending?:Pending<T>; server?:T; lastSaved:string; ready:boolean; blocked:boolean; issue:string; localIssue?:string; epoch:number; flight?:Promise<T>; snapshots?:Snapshot<T>[]; loading?:Promise<void>; timer?:ReturnType<typeof setTimeout>;retry?:ReturnType<typeof setTimeout>;delay:number; alive:boolean; local:boolean;creationUncertain?:boolean;options?:Options<T>;notify?:()=>void}
const sessions=new Map<string,unknown>()
const copy=<T,>(value:T):T=>JSON.parse(JSON.stringify(value))
const text=(fr:string,en:string)=>readLocale()==='fr'?fr:en
function canonical(value:unknown):unknown {
  if(Array.isArray(value))return value.map(canonical)
  if(value&&typeof value==='object')return Object.fromEntries(Object.entries(value).sort(([a],[b])=>a.localeCompare(b)).map(([key,item])=>[key,canonical(item)]))
  return value
}
function content(value:CurriculumProjectShape){return JSON.stringify(canonical({chapter_id:value.chapter_id,curriculum_version:value.curriculum_version??'4',name:value.name||'',graph:value.graph,task:value.task,training:value.training}))}
const sameSubmission=(draft:CurriculumProjectShape,saved:CurriculumProjectShape)=>content({...draft,name:draft.name||saved.name})===content(saved)
const network=(error:any)=>!error?.response||error.response.status>=500
const pendingKey=(key:string)=>`${key}:pending:1`
function readPending<T extends CurriculumProjectShape>(key:string,chapter:string|undefined):T|undefined{
  try {const saved=JSON.parse(localStorage.getItem(pendingKey(key))||'null');if(saved?.version===1&&saved.project?.chapter_id===chapter&&Array.isArray(saved.project.graph?.nodes))return saved.project as T}catch{ /* Keep the browser draft as a second recovery source. */ }
}

/** Autosave chapter work with the same revision checks as an explicit project save. */
export function useCurriculumPersistence<T extends CurriculumProjectShape>(options:Options<T>) {
  const {chapterId,project,setProject,storageKey}=options
  const enabled=options.enabled!==false&&!!chapterId&&project.chapter_id===chapterId
  const latest=useRef(options);latest.current=options
  const [status,setStatus]=useState({ready:!enabled,saving:false,error:''})
  const session=useMemo<Session<T>>(()=>{
    const retained=sessions.get(storageKey) as Session<T>|undefined
    if(retained&&retained.current.chapter_id===chapterId)return retained
    const pending=readPending<T>(storageKey,chapterId)
    let local=false;try{local=localStorage.getItem(storageKey)!==null}catch{/* The server can still be restored. */}
    const next:Session<T>={current:pending||project,initialSignature:content(project),pending:pending?{project:pending,visibleSignature:content(pending)}:undefined,lastSaved:'',ready:false,blocked:false,issue:'',epoch:0,delay:1500,alive:false,local}
    if(enabled)sessions.set(storageKey,next)
    return next
  },[storageKey,chapterId,enabled])
  session.options=options
  session.notify=()=>setStatus({ready:session.ready,saving:!!session.flight||!!session.pending,error:session.issue||session.localIssue||''})
  if(enabled&&session.alive&&project.chapter_id===chapterId)session.current=project
  const publish=()=>{if(session.alive)session.notify?.()}
  const retain=(value:T,pending:boolean)=>{
    try{
      localStorage.setItem(storageKey,JSON.stringify(value))
      if(pending)localStorage.setItem(pendingKey(storageKey),JSON.stringify({version:1,project:value}))
      else localStorage.removeItem(pendingKey(storageKey))
      session.localIssue=''
    }catch{session.localIssue=text('La copie locale ne peut pas être enregistrée. Garder cette page ouverte jusqu’à la sauvegarde sur le serveur.','The local copy could not be saved. Keep this page open until the server save finishes.');publish()}
  }
  const apply=(value:T,restored=false)=>{
    session.current=value
    if(session.alive){session.options?.setProject(value);if(restored)session.options?.onRestore?.(value)}
  }
  const queue=(value:T,visibleSignature=content(session.current))=>{
    session.pending={project:copy(value),visibleSignature};retain(value,true);publish()
  }
  const acknowledge=(result:T,submitted:Pending<T>,signature:string)=>{
    session.server=result;session.lastSaved=content(result);session.delay=1500;session.issue=''
    const current=session.current
    if(content(current)===signature||content(current)===submitted.visibleSignature)apply(result)
    else apply({...current,id:result.id,revision:result.revision})
    if(session.pending===submitted||session.pending&&content(session.pending.project)===signature)session.pending=content(session.current)===session.lastSaved?undefined:{project:copy(session.current),visibleSignature:content(session.current)}
    else if(session.pending)session.pending.project={...session.pending.project,id:result.id,revision:result.revision}
    retain(session.pending?.project||result,!!session.pending)
    if(result.id)void updateChapterProgress(result.chapter_id,{project_id:result.id}).catch(()=>{})
    for(const snapshot of [...session.snapshots||[]])if(sameSubmission(snapshot.project,result)){
      session.snapshots=session.snapshots!.filter(item=>item!==snapshot)
      snapshot.resolve({...result,...snapshot.project,id:result.id,revision:result.revision})
    }
  }
  const persist=async():Promise<T>=>{
    if(session.flight)return session.flight
    if(session.blocked)throw new Error(session.issue)
    if(!session.ready){await hydrate();if(!session.ready||session.blocked)throw new Error(session.issue)}
    if(session.flight)return session.flight
    if(!session.pending&&!session.snapshots?.length)return session.current
    session.flight=(async()=>{
      try{
        while((session.snapshots?.length||session.pending)&&!session.blocked){
          const snapshot=session.snapshots?.[0],submitted=snapshot||session.pending!,epoch=session.epoch
          const value=copy(submitted.project)
          if(snapshot&&session.server&&!value.id)value.id=session.server.id
          if(session.server&&session.server.id===value.id)value.revision=session.server.revision
          const signature=content(value)
          const save=session.options?.saveProject||((item:T)=>api.saveEducationProject(item as unknown as api.EducationProject) as unknown as Promise<T>)
          try{
            if(!value.id&&session.creationUncertain){
              const candidates=await api.listEducationProjects()
              if(session.epoch!==epoch)continue
              const recovered=(candidates as unknown as T[]).filter(item=>item.chapter_id===value.chapter_id&&sameSubmission(value,item)).sort((a,b)=>(b.updated_at||'').localeCompare(a.updated_at||''))[0]
              if(recovered){session.creationUncertain=false;acknowledge(recovered,submitted,signature);continue}
            }
            const result=await Promise.resolve().then(()=>save(value))
            if(session.epoch!==epoch)continue
            session.creationUncertain=false
            acknowledge(result,submitted,signature)
          }catch(error:any){
            if(session.epoch!==epoch)continue
            const remote=error?.response?.status===409?error?.response?.data?.detail?.current:undefined
            if(remote&&sameSubmission(value,remote)){acknowledge(remote,submitted,signature);continue}
            if(remote){session.server=remote;session.blocked=true;session.issue=text('Cet atelier a été modifié dans une autre page. Les changements restent conservés ; réessayer appliquera ce brouillon à la version actuelle.','This workshop changed in another page. Changes are retained; retrying applies this draft to the current version.')}
            else session.issue=text('La sauvegarde automatique a échoué. Les changements restent en attente.','Automatic saving failed. Changes remain pending.')
            if(network(error)){if(!value.id)session.creationUncertain=true;scheduleRetry()}
            throw error
          }
        }
        return session.current
      }catch(error){
        for(const snapshot of session.snapshots||[])snapshot.reject(error)
        session.snapshots=[]
        throw error
      }finally{session.flight=undefined;publish()}
    })()
    publish()
    return session.flight
  }
  function scheduleRetry(){
    if(session.retry||session.blocked)return
    session.retry=setTimeout(()=>{session.retry=undefined;void (session.ready?persist():hydrate()).catch(()=>{})},session.delay)
    session.delay=Math.min(session.delay*2,30000)
  }
  async function hydrate():Promise<void>{
    if(session.loading)return session.loading
    const epoch=session.epoch,startSignature=content(session.current),wasReady=session.ready
    session.loading=(async()=>{
      try{
        const [projects,progress]=await Promise.all([api.listEducationProjects(),getChapterProgress(chapterId!)])
        if(session.epoch!==epoch)return
        const candidates=projects.filter(item=>item.chapter_id===chapterId) as unknown as T[]
        const edited=content(session.current)!==startSignature||content(session.current)!==(wasReady?session.lastSaved:session.initialSignature)
        const localCandidate=candidates.find(item=>item.id===session.current.id)
        const cleanLocal=!session.pending&&!edited&&localCandidate&&session.current.revision===localCandidate.revision&&sameSubmission(session.current,localCandidate)
        const preferred=cleanLocal&&progress.project_id?progress.project_id:session.current.id||progress.project_id
        const ordered=[...candidates].sort((a,b)=>(b.updated_at||'').localeCompare(a.updated_at||''))
        const recovered=session.pending&&!session.pending.project.id?ordered.find(item=>sameSubmission(session.pending!.project,item)):undefined
        const remote=recovered||candidates.find(item=>item.id===preferred)||ordered[0]
        const legacyDirty=!!session.local&&!!localCandidate&&!sameSubmission(session.current,localCandidate)
        const draft=session.pending?.project||session.current
        if(remote){
          session.server=remote;session.lastSaved=content(remote)
          if(session.pending&&(!draft.id||draft.id===remote.id)&&sameSubmission(draft,remote))acknowledge(remote,session.pending,content(draft))
          else if(session.pending||edited||legacyDirty){
            if(!session.pending)queue(session.current)
            if(draft.id&&draft.id===remote.id&&draft.revision!==remote.revision&&content(draft)!==content(remote)){
              session.blocked=true;session.issue=text('Cet atelier a changé depuis la dernière sauvegarde. Le brouillon local est conservé. Réessayer appliquera ses changements à la version actuelle.','This workshop changed since the last save. The local draft is retained. Retrying applies its changes to the current version.')
            }
            if(session.pending)apply(session.pending.project)
          }else if(session.local&&draft.id===remote.id&&draft.revision===remote.revision&&content(draft)!==content(remote))queue(draft)
          else if(session.local&&!draft.id&&!sameSubmission(draft,remote)&&(draft.graph.nodes.length||typeof draft.task.text==='string'&&draft.task.text.trim()))queue(draft)
          else {apply(remote,true);retain(remote,false)}
        }else{
          session.lastSaved=session.initialSignature
          if(session.pending)apply(session.pending.project)
          else if(edited||session.local&&(draft.graph.nodes.length||Object.keys(draft.training).length||Object.keys(draft.task).some(key=>key!=='dataset')||draft.name))queue(draft)
        }
        session.ready=true;if(!session.blocked)session.issue='';publish()
        if(session.pending&&!session.blocked)void persist().catch(()=>{})
      }catch(error){if(session.epoch===epoch){session.issue=text('Les expériences sauvegardées ne peuvent pas encore être chargées. Le brouillon reste disponible et le chargement sera réessayé.','Saved experiments could not be loaded yet. The draft remains available and loading will be retried.');scheduleRetry();publish()}throw error}
      finally{session.loading=undefined}
    })()
    return session.loading
  }
  const signature=content(project)
  useEffect(()=>{
    if(!enabled){session.alive=false;setStatus({ready:true,saving:false,error:''});return}
    session.alive=true
    if(session.pending)apply(session.pending.project)
    else if(session.ready)apply(session.current)
    void hydrate().catch(()=>{})
    const online=()=>{if(!session.blocked)void (session.ready?persist():hydrate()).catch(()=>{})}
    const leave=()=>{
      if((session.ready||session.pending||content(session.current)!==session.initialSignature)&&content(session.current)!==session.lastSaved)queue(session.current)
      if(session.pending&&!session.blocked)void persist().catch(()=>{})
    }
    window.addEventListener('online',online)
    window.addEventListener('pagehide',leave)
    return()=>{session.alive=false;window.removeEventListener('online',online);window.removeEventListener('pagehide',leave);if(session.timer)clearTimeout(session.timer);leave()}
  },[session,enabled])
  useEffect(()=>{
    if(!enabled)return
    if(signature!==content(session.current))return
    if(signature===session.lastSaved){retain(session.current,!!session.pending);return}
    if(!session.ready){if(signature!==session.initialSignature)queue(session.current);return}
    queue(session.current)
    if(session.timer)clearTimeout(session.timer)
    session.timer=setTimeout(()=>{session.timer=undefined;void persist().catch(()=>{})},500)
    return()=>{if(session.timer)clearTimeout(session.timer)}
  },[session,enabled,signature,project.id,project.revision,status.ready])
  const flush=useCallback(async(override?:T,flushOptions?:{snapshot?:boolean}):Promise<T>=>{
    if(!enabled)return override||latest.current.project
    if(latest.current.chapterId!==chapterId||latest.current.project.chapter_id!==chapterId)throw new Error(text('Le chapitre ouvert a changé.','The open chapter changed.'))
    if(session.timer){clearTimeout(session.timer);session.timer=undefined}
    const value=copy(override||latest.current.project)
    if(content(value)!==session.lastSaved||!value.id)queue(value,content(latest.current.project))
    if(!session.ready)await hydrate()
    if(session.blocked)throw new Error(session.issue)
    if(!flushOptions?.snapshot)return persist()
    if(session.server&&sameSubmission(value,session.server))return {...session.server,...value,id:session.server.id,revision:session.server.revision}
    // Keep an explicit training snapshot ahead of later, coalesced draft edits.
    return new Promise<T>((resolve,reject)=>{
      session.snapshots??=[]
      session.snapshots.push({project:value,visibleSignature:content(latest.current.project),resolve,reject})
      void persist().catch(()=>{})
    })
  },[session,enabled])
  const restore=useCallback((value:T,restoreOptions?:{dirty?:boolean})=>{
    if(value.chapter_id!==chapterId)throw new Error(text('Ouvrir le chapitre correspondant avant de restaurer cet atelier.','Open the matching chapter before restoring this workshop.'))
    for(const snapshot of session.snapshots||[])snapshot.reject(new Error(text('L’atelier ouvert a changé.','The open workshop changed.')))
    session.snapshots=[]
    session.epoch++;if(session.timer)clearTimeout(session.timer);if(session.retry)clearTimeout(session.retry)
    session.timer=undefined;session.retry=undefined;session.loading=undefined;session.issue='';session.blocked=false;session.ready=true;session.current=copy(value)
    session.server=value.id?copy(value):undefined;session.lastSaved=value.id&&!restoreOptions?.dirty?content(value):''
    session.pending=value.id&&!restoreOptions?.dirty?undefined:{project:copy(value),visibleSignature:content(value)}
    apply(copy(value));retain(value,!!session.pending);publish()
    if(value.id)void updateChapterProgress(value.chapter_id,{project_id:value.id}).catch(()=>{})
    if(session.pending)void persist().catch(()=>{})
  },[session])
  const retry=useCallback(async()=>{
    if(session.retry){clearTimeout(session.retry);session.retry=undefined}
    if(!session.ready){await hydrate();return}
    if(session.blocked){session.blocked=false;if(session.pending&&session.server&&session.server.id===session.pending.project.id)session.pending.project.revision=session.server.revision}
    session.issue='';publish();await persist()
  },[session])
  return {...status,ready:!enabled||status.ready,flush,retry,restore}
}

export default useCurriculumPersistence
