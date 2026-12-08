import { useCallback, useEffect, useRef, useState, type SetStateAction } from 'react'
import { readLocale } from '../context/LocaleContext'
import { flushCurriculumState, getChapterProgress, getCurriculumBackupError, hasPendingCurriculumState, peekCurriculumState, retryCurriculumState, stageChapterProgress, subscribeCurriculumState, updateChapterProgress } from '../services/curriculumProgress'

type Options={enabled?:boolean;localStorageKey?:string}
const text=(fr:string,en:string)=>readLocale()==='fr'?fr:en
const encode=(value:unknown)=>JSON.stringify(value)??'undefined'

/** Small chapter UI state; model weights and computed artifacts stay in their existing stores. */
export function useChapterState<T>(chapterId:string|undefined,key:string,initial:T,options:Options={}) {
  const enabled=options.enabled!==false&&!!chapterId
  const scope=`${chapterId||''}:${key}`
  const initialRef=useRef(initial);initialRef.current=initial
  const localKey=options.localStorageKey
  const readInitial=()=>{
    if(localKey)try{const saved=localStorage.getItem(localKey);if(saved!==null)return JSON.parse(saved) as T}catch{ /* The server state can still be restored. */ }
    return initialRef.current
  }
  const [stored,setStored]=useState(()=>({scope,value:readInitial()}))
  const value=stored.scope===scope?stored.value:readInitial()
  const current=useRef({scope,value});current.current={scope,value}
  const [ready,setReady]=useState(false),[saving,setSaving]=useState(false),[error,setError]=useState('')
  const edits=useRef(0),lastSaved=useRef(''),ticket=useRef(0),alive=useRef(true)
  const writeLocal=useCallback((next:T)=>{
    if(!localKey)return
    try {const encoded=JSON.stringify(next);if(encoded===undefined)localStorage.removeItem(localKey);else localStorage.setItem(localKey,encoded)}
    catch {setError(text('La copie locale ne peut pas être enregistrée. Garder cette page ouverte jusqu’à la sauvegarde sur le serveur.','The local copy could not be saved. Keep this page open until the server save finishes.'))}
  },[localKey])
  const setValue=useCallback((update:SetStateAction<T>)=>{
    if(current.current.scope!==scope)return
    const previous=current.current.value
    const next=typeof update==='function'?(update as (value:T)=>T)(previous):update
    edits.current++
    current.current={scope,value:next};setStored({scope,value:next});writeLocal(next)
    if(enabled){setSaving(true);stageChapterProgress(chapterId!,{[key]:next===undefined?null:next});if(getCurriculumBackupError())setError(text('La copie locale de la progression ne peut pas être enregistrée.','The local progress backup could not be saved.'))}
  },[scope,writeLocal,enabled,chapterId,key])
  const load=useCallback(async()=>{
    if(!enabled)return
    const request=++ticket.current,version=edits.current,clean=edits.current===0||encode(current.current.value)===lastSaved.current
    try {
      const state=await getChapterProgress(chapterId!)
      if(!alive.current||request!==ticket.current)return
      if(Object.prototype.hasOwnProperty.call(state,key)){
        const remote=(state[key]===null&&initialRef.current===undefined?undefined:state[key]) as T;lastSaved.current=encode(remote)
        if(clean&&edits.current===version){current.current={scope,value:remote};setStored({scope,value:remote});writeLocal(remote)}
      }else lastSaved.current='undefined'
      setReady(true);setError('')
    }catch{if(alive.current&&request===ticket.current)setError(text('La progression sauvegardée ne peut pas encore être chargée. Les changements restent en attente.','Saved progress could not be loaded yet. Changes remain pending.'))}
  },[chapterId,key,scope,enabled,writeLocal])
  useEffect(()=>{
    alive.current=true;setReady(false);lastSaved.current='';edits.current=0
    const initialValue=readInitial();current.current={scope,value:initialValue};setStored({scope,value:initialValue})
    if(enabled)void load()
    const unsubscribe=subscribeCurriculumState(()=>{
      if(!enabled)return
      if(!lastSaved.current){void load();return}
      const chapter=peekCurriculumState()?.data[`chapter:${chapterId}`] as Record<string,unknown>|undefined
      if(!hasPendingCurriculumState(`chapter:${chapterId}`)&&chapter&&encode(chapter[key])===encode(current.current.value)){
        lastSaved.current=encode(current.current.value);setError('');setSaving(false)
      }
    })
    const online=()=>{if(enabled)void load()}
    window.addEventListener('online',online)
    return()=>{alive.current=false;ticket.current++;unsubscribe();window.removeEventListener('online',online);if(enabled)void flushCurriculumState().catch(()=>{})}
  },[scope,enabled,load])
  useEffect(()=>{
    if(!enabled||!ready||encode(value)===lastSaved.current)return
    const requestScope=scope,submitted=value,signature=encode(submitted)
    const save=()=>{
      if(current.current.scope!==requestScope)return
      setSaving(true)
      void updateChapterProgress(chapterId!,{[key]:submitted===undefined?null:submitted}).then(()=>{
        if(alive.current&&current.current.scope===requestScope){lastSaved.current=signature;setError('')}
      }).catch(()=>{if(alive.current&&current.current.scope===requestScope)setError(text('La sauvegarde automatique de la progression a échoué. Les changements seront réessayés.','Progress could not be saved automatically. Pending changes will be retried.'))})
        .finally(()=>{if(alive.current&&current.current.scope===requestScope)setSaving(false)})
    }
    const timer=window.setTimeout(save,500)
    return()=>{window.clearTimeout(timer)}
  },[scope,enabled,ready,value,chapterId,key])
  const retry=useCallback(async()=>{
    try{
      await retryCurriculumState()
      if(!ready){await load();return}
      await updateChapterProgress(chapterId!,{[key]:current.current.value===undefined?null:current.current.value})
      lastSaved.current=encode(current.current.value);setError('')
    }catch{setError(text('La progression ne peut pas être enregistrée pour le moment.','Progress cannot be saved right now.'))}
  },[chapterId,key,ready,load])
  return {value,setValue,ready:!enabled||ready&&stored.scope===scope,saving,error,retry}
}
