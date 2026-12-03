import { useState } from 'react'
import type { Locale } from '../content/curriculum'
import { ARCHITECTURE_DOSSIERS, ARCHITECTURE_DOSSIERS_VERSION } from '../content/architecture-dossiers'

export default function ArchitectureReferences({chapterId,locale}:{chapterId:string;locale:Locale}) {
  const [selected,setSelected]=useState('')
  const dossiers=ARCHITECTURE_DOSSIERS.filter(item=>item.chapter===Number(chapterId))
  const dossier=dossiers.find(item=>item.id===selected)
  if(!dossiers.length)return null
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  return <section className="my-4 rounded-xl border border-amber-800/60 bg-slate-950/50 p-4" aria-label={t('Références d’architecture','Architecture references')}>
    <h3 className="font-semibold text-amber-100">{t('Références d’architecture','Architecture references')}</h3>
    <label className="mt-3 block text-xs text-slate-300">{t('Modèle et variante documentés','Documented model and variant')}<select aria-label={t('Modèle et variante documentés','Documented model and variant')} value={selected} onChange={event=>setSelected(event.target.value)} className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm"><option value="">{t('Choisir une référence…','Choose a reference…')}</option>{dossiers.map(item=><option key={item.id} value={item.id}>{item.publisher} · {item.model}</option>)}</select></label>
    {dossier&&<div className="mt-4 space-y-3 text-sm text-slate-300"><p>{dossier.scope[locale]}</p><p className="break-all text-xs text-slate-400">{dossier.variant} · {t('Révision','Revision')} {dossier.revision} · {ARCHITECTURE_DOSSIERS_VERSION}</p><dl className="grid gap-2 sm:grid-cols-2">{Object.entries(dossier.configuration).map(([key,value])=><div key={key} className="rounded bg-slate-900 p-2 text-xs"><dt className="text-slate-400">{key}</dt><dd className="break-all font-mono">{String(value)}</dd></div>)}</dl><h4 className="font-medium text-cyan-100">{t('Mécanismes à étudier','Mechanisms to study')}</h4><ul className="list-disc space-y-2 pl-5">{dossier.mechanisms[locale].map((line,index)=><li key={index}>{line}</li>)}</ul><h4 className="font-medium text-cyan-100">{t('Portée de l’exercice réduit','Reduced exercise scope')}</h4><ul className="list-disc space-y-2 pl-5">{dossier.limits[locale].map((line,index)=><li key={index}>{line}</li>)}</ul><ul className="space-y-2">{dossier.sources.map(source=><li key={source.url}><a href={source.url} target="_blank" rel="noreferrer" className="text-xs text-cyan-300 underline">{source.title}</a></li>)}</ul></div>}
  </section>
}
