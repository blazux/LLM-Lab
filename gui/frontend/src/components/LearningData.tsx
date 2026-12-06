import type { Locale } from '../content/curriculum'
import { RECOMMENDED_IMAGE_AUGMENTATION } from '../utils/image-augmentation'

export interface LearningDataProps {
  dataset: unknown
  locale: Locale
  onSelect: (dataset: string) => void
  disabled?: boolean
}

export default function LearningData({ dataset, locale, onSelect, disabled = false }: LearningDataProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const selected = typeof dataset === 'string' ? dataset : ''
  const mnist = selected === 'mnist'
  const variations = RECOMMENDED_IMAGE_AUGMENTATION
  const number = (value: number) => new Intl.NumberFormat(locale).format(value)

  return <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
    <h3 className="text-sm font-semibold text-slate-100">{t('MNIST · chiffres manuscrits', 'MNIST · handwritten digits')}</h3>
    {!mnist&&<button id="education-setting-dataset" className="mt-2 rounded-lg border border-cyan-800 bg-cyan-950 px-3 py-1.5 text-sm text-cyan-100 disabled:opacity-40" disabled={disabled} onClick={()=>onSelect('mnist')}>{t('Utiliser MNIST','Use MNIST')}</button>}
    <p className="mt-2 text-sm leading-relaxed text-slate-400">{t('À l’entraînement, les pixels 28 × 28 sont ramenés entre 0 et 1. Le modèle apprend sur 54 000 images ; 6 000 images suivent sa progression et 10 000 mesurent le résultat final. Les images sont chargées au lancement de l’entraînement.', 'During training, 28 × 28 pixels are scaled between 0 and 1. The model learns from 54,000 images; 6,000 track its progress and 10,000 measure the final result. Images load when training starts.')}</p>
    <p className="mt-2 text-xs leading-relaxed text-slate-400"><strong className="font-medium text-cyan-100">{t('Variations d’images activées', 'Image variations enabled')}</strong> · {t('déplacement', 'shift')} ±{variations.translate_pixels} px · {t('rotation', 'rotation')} ±{variations.rotation_degrees}° · {t('zoom', 'zoom')} ×{number(variations.scale_min)}–×{number(variations.scale_max)}.<br/>{t('Elles s’appliquent aux images d’entraînement. Les images de validation, de test et le dessin libre gardent leurs pixels.', 'They apply to training images. Validation images, test images and freehand drawings retain their pixels.')}</p>
  </section>
}
