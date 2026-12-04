import type { Locale } from '../content/curriculum'
import { RECOMMENDED_IMAGE_AUGMENTATION, type ImageAugmentationField } from '../utils/image-augmentation'

export default function ImageAugmentation({ value, onChange, locale, supported, error }: {
  value: unknown; onChange: (value:Record<string,number|string>|undefined)=>void;
  locale:Locale; supported:boolean; error?:string;
}) {
  const t=(fr:string,en:string)=>locale==='fr'?fr:en
  const enabled=value!==undefined&&value!==null
  const settings=typeof value==='object'&&value!==null&&!Array.isArray(value)?value as Record<string,unknown>:{}
  const fields: [ImageAugmentationField,string,string][]=[
    ['translate_pixels','Déplacement maximal (pixels)','Maximum translation (pixels)'],
    ['rotation_degrees','Rotation maximale (°)','Maximum rotation (°)'],
    ['scale_min','Échelle minimale','Minimum scale'],
    ['scale_max','Échelle maximale','Maximum scale'],
  ]
  return <section id="education-setting-augmentation" role="group" aria-label={t('Variations des images d’entraînement','Training image variations')} aria-invalid={!!error} aria-describedby={error?'education-error-augmentation':undefined} className={`mt-4 rounded-xl border p-3 ${error?'border-rose-500':'border-slate-700'}`}>
    <label className="flex items-start gap-2 text-sm text-cyan-100"><input type="checkbox" checked={enabled} disabled={!supported&&!enabled} onChange={event=>onChange(event.target.checked?{...RECOMMENDED_IMAGE_AUGMENTATION}:undefined)} className="mt-1"/>{t('Varier les images pendant l’entraînement','Vary images during training')}</label>
    <p className="mt-2 text-xs leading-relaxed text-slate-400">{t('Créer des copies des images avec de petits déplacements, changements de taille et rotations, en conservant leur étiquette. Les variations changent à chaque époque.','Create copies of images with small translations, size changes and rotations, keeping their labels. Variations change each epoch.')}</p>
    <p className="mt-1 text-xs text-slate-400">{t('Les images de validation, de test et les dessins à prédire gardent leurs pixels.','Validation images, test images and drawings for prediction keep their pixels.')}</p>
    {!supported&&<p className="mt-2 text-xs text-amber-200">{t('Cette option concerne les images MNIST et Fashion-MNIST.','This option applies to MNIST and Fashion-MNIST images.')}</p>}
    {enabled&&<div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">{fields.map(([key,fr,en])=><label key={key} className="text-xs text-slate-300">{t(fr,en)}<input aria-label={t(fr,en)} type="number" step="any" value={String(settings[key]??'')} onChange={event=>onChange({...settings,[key]:event.target.value===''?'':Number(event.target.value)} as Record<string,number|string>)} className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-2 text-sm text-slate-100"/></label>)}<p className="text-xs text-slate-400 sm:col-span-2 lg:col-span-4">{t('L’échelle multiplie la taille du chiffre : 1 la conserve, 0,7 la réduit à 70 %.','Scale multiplies the digit’s size: 1 keeps it unchanged, 0.7 reduces it to 70%.')}</p></div>}
    {error&&<p id="education-error-augmentation" className="mt-2 text-xs text-rose-300">{error}</p>}
  </section>
}
