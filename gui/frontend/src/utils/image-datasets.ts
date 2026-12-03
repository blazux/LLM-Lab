export interface ImageMetadata { width: number; height: number; pixel_max: number }
export const isMnistDataset = (dataset: unknown) => dataset === 'mnist' || dataset === 'fashion_mnist'
export const isImageDataset = (dataset: unknown) => dataset === 'digits' || isMnistDataset(dataset)
export function imageMetadata(dataset?: unknown, metadata?: Partial<ImageMetadata>, count?: number): ImageMetadata {
  if (metadata?.width && metadata.height && metadata.pixel_max) return metadata as ImageMetadata
  if (isMnistDataset(dataset) || count === 784) return {width: 28, height: 28, pixel_max: 255}
  return {width: 8, height: 8, pixel_max: 16}
}
const fashionLabels = {
  fr: ['T-shirt / haut', 'Pantalon', 'Pull', 'Robe', 'Manteau', 'Sandale', 'Chemise', 'Basket', 'Sac', 'Bottine'],
  en: ['T-shirt / top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'],
}
export function imageClassLabel(dataset: unknown, label: number, locale: 'fr'|'en', labels?: string[]): string {
  return dataset === 'fashion_mnist' ? fashionLabels[locale][label] ?? String(label) : labels?.[label] ?? String(label)
}

/** Render actual grayscale pixels without adding one DOM element per pixel. */
export function grayscaleImageUrl(values: number[], image: ImageMetadata): string {
  const paths = new Map<number, string[]>()
  values.slice(0,image.width*image.height).forEach((value,index) => {
    const gray = Math.max(0,Math.min(255,Math.round(Number(value)/image.pixel_max*255)))
    if (!gray) return
    const commands=paths.get(gray)||[]
    commands.push(`M${index%image.width} ${Math.floor(index/image.width)}h1v1h-1z`)
    paths.set(gray,commands)
  })
  const svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${image.width} ${image.height}" shape-rendering="crispEdges"><path fill="black" d="M0 0h${image.width}v${image.height}H0z"/>${[...paths].map(([gray,commands])=>`<path fill="rgb(${gray},${gray},${gray})" d="${commands.join('')}"/>`).join('')}</svg>`
  return `data:image/svg+xml,${encodeURIComponent(svg)}`
}
