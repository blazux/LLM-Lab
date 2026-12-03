import { useMemo } from 'react'
import { grayscaleImageUrl, type ImageMetadata } from '../utils/image-datasets'

export default function GrayscaleImage({values,image,label,className='w-32'}:{values:number[];image:ImageMetadata;label:string;className?:string}) {
  const src=useMemo(()=>grayscaleImageUrl(values,image),[values,image.width,image.height,image.pixel_max])
  return <img src={src} width={image.width} height={image.height} alt={label} className={`${className} aspect-square rounded border border-slate-700 bg-black`} style={{imageRendering:'pixelated'}}/>
}
