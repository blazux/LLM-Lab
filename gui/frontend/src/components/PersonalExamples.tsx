import GrayscaleImage from './GrayscaleImage'
import { imageMetadata, imageClassLabel } from '../utils/image-datasets'
import type { Locale } from '../content/curriculum'

type Sample = { inputs: number[]; label: number; split?: string }

export default function PersonalExamples({ samples, locale, dataset, editing, onEdit, onRemove }: {
  samples: Sample[]; locale: Locale; dataset?:string; editing?: number; onEdit: (index: number) => void; onRemove: (index: number) => void
}) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  return <ul aria-label={t('Exemples personnels', 'Personal examples')} className="mt-3 grid max-h-96 gap-3 overflow-auto sm:grid-cols-2 lg:grid-cols-3">
    {samples.map((sample, index) => <li key={index} className={`rounded-lg border p-3 ${editing===index?'border-cyan-400 bg-cyan-950/30':'border-slate-700 bg-slate-950'}`}>
      <p className="mb-2 text-xs text-slate-300">{t('Exemple', 'Example')} {index+1} · {t('étiquette', 'label')} {imageClassLabel(dataset,sample.label,locale)} · {sample.split==='train'?t('entraînement','training'):sample.split||t('groupe non choisi','split not chosen')}</p>
      {sample.inputs.length===64||sample.inputs.length===784 ? <GrayscaleImage values={sample.inputs} image={imageMetadata(dataset,undefined,sample.inputs.length)} label={`${t('Dessin ajouté','Added drawing')} ${index+1}`} className="w-20"/> : <p className="font-mono text-xs text-slate-300">{sample.inputs.map(value=>new Intl.NumberFormat(locale,{maximumSignificantDigits:5}).format(value)).join(' ; ')}</p>}
      <div className="mt-3 flex flex-wrap gap-2 text-xs"><button type="button" aria-label={`${t('Modifier l’exemple', 'Edit example')} ${index+1}`} className="rounded border border-cyan-800 px-2 py-1 text-cyan-200" onClick={()=>onEdit(index)}>{t('Modifier', 'Edit')}</button><button type="button" aria-label={`${t('Retirer l’exemple', 'Remove example')} ${index+1}`} className="rounded border border-slate-700 px-2 py-1 text-slate-300" onClick={()=>onRemove(index)}>{t('Retirer', 'Remove')}</button></div>
    </li>)}
  </ul>
}
