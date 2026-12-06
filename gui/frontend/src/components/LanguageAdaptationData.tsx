import { useState } from 'react'
import type { Locale } from '../content/curriculum'
import { ObservationGuide } from './ChapterTeaching'

export interface LanguageAdaptationDataProps {
  chapterId: string
  task: Record<string, unknown>
  locale: Locale
  onChange: (task: Record<string, unknown>) => void
}

type Row = Record<string, unknown>
type Split = 'train' | 'validation' | 'test'
const control = 'mt-1 block w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm text-slate-100'
const button = 'rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 hover:border-cyan-400'
const PAGE_SIZE = 6

/** Edits local adaptation records while retaining their messages, roles and explicit splits. */
export default function LanguageAdaptationData({ chapterId, task, locale, onChange }: LanguageAdaptationDataProps) {
  const t = (fr:string,en:string) => locale === 'fr' ? fr : en
  const dataset = chapterId === '40' ? 'preferences' : chapterId === '41' ? 'arithmetic' : 'conversations'
  const rows: Row[] = Array.isArray(task[dataset]) ? task[dataset] as Row[] : []
  const [values,setValues] = useState<Record<string,string>>({})
  const [messages,setMessages] = useState<Row[]>()
  const [editing,setEditing] = useState<number>()
  const [split,setSplit] = useState<Split|undefined>('train')
  const [page,setPage] = useState(0)
  const [error,setError] = useState('')
  const pageIndex = Math.min(page, Math.max(0, Math.ceil(rows.length/PAGE_SIZE)-1))
  const roleName = (role:unknown) => role==='system' ? t('Contexte système','System context') : role==='assistant' ? t('Réponse','Answer') : role==='user' ? t('Question','Question') : t('Message','Message')
  const splitName = (value:unknown) => value==='train' ? t('Entraînement','Training') : value==='validation' ? 'Validation' : value==='test' ? 'Test' : t('Répartition automatique','Automatic split')
  const set = (key:string,value:string) => setValues(previous=>({...previous,[key]:value}))
  const reset = () => {setValues({});setMessages(undefined);setEditing(undefined);setSplit('train');setError('')}
  const input = (key:string,label:string,hint?:string) => <label className="block text-xs text-slate-300">{label}<textarea aria-label={label} rows={2} className={control} value={values[key]||''} onChange={event=>set(key,event.target.value)}/>{hint&&<span className="mt-1 block text-[11px] text-slate-400">{hint}</span>}</label>

  function edit(index:number) {
    const row=rows[index]
    if(!row)return
    setError('');setEditing(index)
    setSplit(['train','validation','test'].includes(String(row.split))?row.split as Split:undefined)
    if(dataset==='conversations') {
      if(!Array.isArray(row.messages)||row.messages.some(message=>!message||typeof message!=='object')) {
        setError(t('Les messages de cet exemple ne peuvent pas être ouverts.','This example’s messages cannot be opened.'));setEditing(undefined);return
      }
      setMessages(row.messages.map(message=>({...message})))
      setValues({})
    } else {
      setMessages(undefined)
      setValues(Object.fromEntries(['prompt','chosen','rejected','answer'].map(key=>[key,typeof row[key]==='string'?row[key]:row[key]===undefined?'':String(row[key])])))
    }
  }

  function save() {
    setError('')
    const existing = editing===undefined ? {} : rows[editing]
    let example:Row={...existing}
    if(dataset==='conversations') {
      const nextMessages=messages||[{role:'user',content:values.question||''},{role:'assistant',content:values.answer||''}]
      if(nextMessages.some(message=>typeof message.content!=='string'||!message.content.trim())||!nextMessages.some(message=>message.role==='assistant')) {
        setError(t('Renseigner les messages et au moins une réponse.','Complete the messages and at least one answer.'));return
      }
      example.messages=nextMessages.map(message=>({...message}))
    } else if(dataset==='preferences') {
      if(!values.prompt?.trim()||!values.chosen?.trim()||!values.rejected?.trim()) {setError(t('Renseigner la question et les deux réponses.','Enter the question and both answers.'));return}
      if(values.chosen===values.rejected) {setError(t('Les deux réponses doivent être différentes.','The two answers must differ.'));return}
      example={...example,prompt:values.prompt,chosen:values.chosen,rejected:values.rejected}
    } else {
      if(!values.prompt?.trim()||!values.answer?.trim()) {setError(t('Renseigner le calcul et sa réponse attendue.','Enter the calculation and its expected answer.'));return}
      example={...example,prompt:values.prompt,answer:values.answer}
    }
    if(split)example.split=split
    else delete example.split
    const next=editing===undefined?[...rows,example]:rows.map((row,index)=>index===editing?example:row)
    onChange({...task,dataset,[dataset]:next})
    if(editing===undefined)setPage(Math.floor((next.length-1)/PAGE_SIZE))
    reset()
  }

  function remove(index:number) {
    const remaining=rows.filter((_,position)=>position!==index)
    const next:Record<string,unknown>={...task,dataset}
    if(remaining.length)next[dataset]=remaining
    else delete next[dataset]
    onChange(next)
    if(editing===index)reset()
    else if(editing!==undefined&&editing>index)setEditing(editing-1)
  }

  return <section aria-label={t('Exemples d’adaptation','Adaptation examples')} className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
    <h3 className="font-semibold text-slate-100">{dataset==='preferences'?t('Comparer deux réponses','Compare two answers'):dataset==='arithmetic'?t('Apprendre avec des calculs vérifiables','Learn with verifiable calculations'):t('Questions et réponses','Questions and answers')}</h3>
    <p className="mt-2 text-sm text-slate-400">{rows.length
      ? t('Les exemples ajoutés constituent le jeu d’adaptation. Chaque exemple conserve son groupe.','Added examples form the adaptation dataset. Each example retains its split.')
      : t('Des exemples de calculs sont fournis hors ligne : « 2+3= » et « 5 », par exemple. Les ajouts les remplaceront.','Arithmetic examples are provided offline: “2+3=” and “5”, for example. Added records will replace them.')}</p>
    <p className="mt-1 text-xs text-slate-400">{t('Le modèle de base conserve son tokenizer et son contexte.','The base model retains its tokenizer and context.')}</p>
    <div className="mt-3 grid grid-cols-2 items-start gap-4">
      <div className="space-y-2">
        {editing!==undefined&&<p className="text-xs font-medium text-cyan-200">{t('Modifier l’exemple','Edit example')} {editing+1}</p>}
        {dataset==='conversations'?messages?<div className="space-y-2">{messages.map((message,index)=><label key={index} className="block text-xs text-slate-300">{roleName(message.role)}{messages.length>2?` · ${index+1}`:''}<textarea aria-label={`${roleName(message.role)} ${index+1}`} rows={2} className={control} value={typeof message.content==='string'?message.content:''} onChange={event=>setMessages(current=>current?.map((row,position)=>position===index?{...row,content:event.target.value}:row))}/></label>)}</div>:<>{input('question',t('Question','Question'))}{input('answer',t('Réponse attendue','Expected answer'))}</>:dataset==='preferences'?<>{input('prompt',t('Question','Question'))}{input('chosen',t('Réponse préférée','Preferred answer'))}{input('rejected',t('Réponse rejetée','Rejected answer'))}</>:<>{input('prompt',t('Calcul','Calculation'),t('Exemples : 2+3=, 7-4= ou 2*3=.','Examples: 2+3=, 7-4= or 2*3=.'))}{input('answer',t('Réponse attendue','Expected answer'))}</>}
        <label className="block text-xs text-slate-300">{t('Groupe','Split')}<select aria-label={t('Groupe de l’exemple d’adaptation','Adaptation example split')} className={control} value={split||''} onChange={event=>setSplit(event.target.value as Split)}>{!split&&<option value="" disabled>{t('Répartition automatique enregistrée','Saved automatic split')}</option>}<option value="train">{t('Entraînement','Training')}</option><option value="validation">Validation</option><option value="test">Test</option></select></label>
        <div className="flex gap-2"><button className={`${button} border-cyan-800 text-cyan-100`} onClick={save}>{editing===undefined?t('Ajouter l’exemple','Add example'):t('Enregistrer','Save')}</button>{editing!==undefined&&<button className={button} onClick={reset}>{t('Annuler','Cancel')}</button>}</div>
        {error&&<p role="alert" className="text-xs text-rose-200">{error}</p>}
      </div>
      <div>
        <p className="mb-2 text-xs text-slate-400">{rows.length?`${rows.length} ${t('exemples ajoutés','added examples')}`:t('Jeu hors ligne actif','Offline dataset active')}</p>
        <ol className="space-y-2">{rows.slice(pageIndex*PAGE_SIZE,(pageIndex+1)*PAGE_SIZE).map((row,offset)=>{
          const index=pageIndex*PAGE_SIZE+offset
          const rowMessages=Array.isArray(row.messages)?row.messages as Row[]:[]
          const question=dataset==='conversations'?rowMessages.find(message=>message.role==='user')?.content:row.prompt
          const answer=dataset==='conversations'?rowMessages.filter(message=>message.role==='assistant').slice(-1)[0]?.content:dataset==='preferences'?row.chosen:row.answer
          return <li key={index} className="rounded-lg bg-slate-950 p-2 text-xs">
            <p className="mb-1 text-slate-500">{index+1} · {splitName(row.split)}{rowMessages.length>2?` · ${rowMessages.length} ${t('messages','messages')}`:''}</p>
            <p className="line-clamp-2 whitespace-pre-wrap text-slate-200">{String(question||'—')}</p>
            <p className="mt-1 line-clamp-2 whitespace-pre-wrap text-cyan-100">{String(answer||'—')}</p>
            {dataset==='preferences'&&<p className="mt-1 line-clamp-2 whitespace-pre-wrap text-slate-400">{t('Rejetée','Rejected')} : {String(row.rejected||'—')}</p>}
            <div className="mt-2 flex gap-2"><button className={button} aria-label={`${t('Modifier l’exemple','Edit example')} ${index+1}`} onClick={()=>edit(index)}>{t('Modifier','Edit')}</button><button className={button} aria-label={`${t('Retirer l’exemple','Remove example')} ${index+1}`} onClick={()=>remove(index)}>{t('Retirer','Remove')}</button></div>
          </li>
        })}</ol>
        {rows.length>PAGE_SIZE&&<div className="mt-2 flex items-center gap-2 text-xs text-slate-400"><button className={button} aria-label={t('Exemples précédents','Previous examples')} disabled={pageIndex===0} onClick={()=>setPage(pageIndex-1)}>←</button><span>{pageIndex+1}/{Math.ceil(rows.length/PAGE_SIZE)}</span><button className={button} aria-label={t('Exemples suivants','Next examples')} disabled={(pageIndex+1)*PAGE_SIZE>=rows.length} onClick={()=>setPage(pageIndex+1)}>→</button></div>}
      </div>
    </div>
    <ObservationGuide chapterId={chapterId} place="data" locale={locale}/>
  </section>
}
