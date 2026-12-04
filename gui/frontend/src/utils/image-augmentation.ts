export const RECOMMENDED_IMAGE_AUGMENTATION = Object.freeze({
  translate_pixels: 4, rotation_degrees: 15, scale_min: .7, scale_max: 1.2,
})
export type ImageAugmentationField = keyof typeof RECOMMENDED_IMAGE_AUGMENTATION

export function imageAugmentationIssue(dataset: unknown, value: unknown): {fr:string;en:string}|undefined {
  if (value === undefined || value === null) return
  if (typeof value !== 'object' || Array.isArray(value)) return {
    fr:'Renseigner les réglages des variations ou désactiver cette option.',
    en:'Complete the image variation settings or disable this option.',
  }
  const settings = value as Record<string,unknown>, keys = Object.keys(RECOMMENDED_IMAGE_AUGMENTATION)
  if (!Object.keys(settings).length) return
  if (Object.keys(settings).some(key=>!keys.includes(key)) || keys.some(key=>typeof settings[key]!=='number'||!Number.isFinite(settings[key]))) return {
    fr:'Renseigner les quatre réglages des variations avec des nombres finis.',
    en:'Enter finite numbers for all four image variation settings.',
  }
  const {translate_pixels,rotation_degrees,scale_min,scale_max}=settings as Record<ImageAugmentationField,number>
  if (translate_pixels<0 || rotation_degrees<0 || scale_min<=0 || scale_max<scale_min) return {
    fr:'Le déplacement et la rotation doivent être positifs ou nuls. Les échelles doivent être positives et le maximum au moins égal au minimum.',
    en:'Translation and rotation must be nonnegative. Scales must be positive, with the maximum at least as large as the minimum.',
  }
  if ((translate_pixels!==0||rotation_degrees!==0||scale_min!==1||scale_max!==1) && dataset!=='mnist' && dataset!=='fashion_mnist') return {
    fr:'Les variations nécessitent MNIST ou Fashion-MNIST. Désactiver cette option pour ce jeu de données.',
    en:'Image variations require MNIST or Fashion-MNIST. Disable this option for this dataset.',
  }
}
