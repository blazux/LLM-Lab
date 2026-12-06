import type { Locale } from '../content/curriculum'
import { chapterTeaching, teachingOptions, type ObservationPlace } from '../content/chapter-teaching'

/** Explanations stay beside the result or choice they describe. */
export function ObservationGuide({ chapterId, place, locale }: { chapterId: string; place: ObservationPlace; locale: Locale }) {
  const t = (fr:string,en:string)=>locale==='fr'?fr:en
  const guide = chapterTeaching(chapterId)?.observations?.[place]
  if (!guide) return null
  return <div className="mt-3 space-y-1.5 border-l-2 border-cyan-900 pl-3 text-xs leading-relaxed">
    <p className="text-slate-300"><span className="font-medium">{t('Lecture : ','Reading: ')}</span>{guide.what[locale]}</p>
    <p className="text-slate-400"><span className="font-medium text-slate-300">{t('Interprétation : ','Interpretation: ')}</span>{guide.interpret[locale]}</p>
    <p className="text-slate-400"><span className="font-medium text-slate-300">{t('À surveiller : ','Watch for: ')}</span>{guide.watch[locale]}</p>
  </div>
}

export function TechniqueOptions({ chapterId, optionKeys, locale, compact=false }: { chapterId: string; optionKeys: string[]; locale: Locale; compact?:boolean }) {
  const options = teachingOptions(chapterId)
  const items = [...new Set(optionKeys)].flatMap(key => options[key] ? [{key,...options[key]}] : [])
  if (!items.length) return null
  return <dl className={`mt-3 grid gap-3 ${compact?'grid-cols-1':items.length===3?'grid-cols-3':items.length>1?'grid-cols-2':''}`}>{items.map(option=><div key={option.key}>
    <dt className="text-xs font-medium text-cyan-100">{option.title[locale]}</dt>
    <dd className="mt-1 text-xs leading-relaxed text-slate-400">{option.body[locale]}</dd>
  </div>)}</dl>
}

export default ObservationGuide
