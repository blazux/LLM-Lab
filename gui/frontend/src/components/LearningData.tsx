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
  const mnist = selected === 'mnist' || selected === 'fashion_mnist'
  const legacy = selected && !mnist
  const legacyLabel = selected === 'digits' ? t('Chiffres 8 × 8', 'Digits 8 × 8')
    : selected === 'circles' ? t('Cercles 2D', '2D circles') : selected
  const variations = RECOMMENDED_IMAGE_AUGMENTATION
  const number = (value: number) => new Intl.NumberFormat(locale).format(value)

  return <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
    <label htmlFor="education-setting-dataset" className="block text-xs text-slate-300">{t('Jeu de données', 'Dataset')}</label>
    <select id="education-setting-dataset" aria-label={t('Jeu de données', 'Dataset')} value={selected} disabled={disabled} onChange={event => onSelect(event.target.value)} className="mt-1 w-full max-w-md rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm text-slate-100 disabled:opacity-60">
      <option value="">{t('Choisir les images…', 'Choose the images…')}</option>
      <option value="mnist">{t('MNIST · chiffres manuscrits', 'MNIST · handwritten digits')}</option>
      <option value="fashion_mnist">{t('Fashion-MNIST · vêtements', 'Fashion-MNIST · clothing')}</option>
      {legacy && <option value={selected}>{legacyLabel}</option>}
    </select>
    <p className="mt-2 text-sm leading-relaxed text-slate-400">{mnist
      ? t('À l’entraînement, les pixels 28 × 28 sont ramenés entre 0 et 1. Le modèle apprend sur 54 000 images ; 6 000 images suivent sa progression et 10 000 mesurent le résultat final.', 'During training, 28 × 28 pixels are scaled between 0 and 1. The model learns from 54,000 images; 6,000 track its progress and 10,000 measure the final result.')
      : legacy
        ? t('Ce projet conserve son jeu de données enregistré. Choisir MNIST pour utiliser les chiffres manuscrits de ce chapitre.', 'This project retains its saved dataset. Choose MNIST to use this chapter’s handwritten digits.')
        : t('MNIST contient des chiffres manuscrits. Fashion-MNIST utilise le même format pour reconnaître des vêtements. Les images seront chargées au lancement de l’entraînement.', 'MNIST contains handwritten digits. Fashion-MNIST uses the same format to recognize clothing. Images will load when training starts.')}</p>
    {mnist && <p className="mt-2 text-xs leading-relaxed text-slate-400"><strong className="font-medium text-cyan-100">{t('Variations d’images activées', 'Image variations enabled')}</strong> · {t('déplacement', 'shift')} ±{variations.translate_pixels} px · {t('rotation', 'rotation')} ±{variations.rotation_degrees}° · {t('zoom', 'zoom')} ×{number(variations.scale_min)}–×{number(variations.scale_max)}.<br/>{t('Elles s’appliquent aux images d’entraînement. Les images de validation, de test et le dessin libre gardent leurs pixels.', 'They apply to training images. Validation images, test images and freehand drawings retain their pixels.')}</p>}
  </section>
}
