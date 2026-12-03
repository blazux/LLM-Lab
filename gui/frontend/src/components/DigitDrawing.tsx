import { useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import type { Locale } from '../content/curriculum'

const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400 disabled:opacity-40'

export default function DigitDrawing({ pixels, onChange, label, locale, disabled = false, width = 8, height = width, pixelMax = 16 }: {
  pixels: number[]
  onChange: (pixels: number[]) => void
  label: string
  locale: Locale
  disabled?: boolean
  width?: number
  height?: number
  pixelMax?: number
}) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const [tool, setTool] = useState<'pencil' | 'eraser'>('pencil')
  const stroke = useRef<{ pointerId: number; last: number }>()
  const currentPixels = useRef(pixels)
  currentPixels.current = pixels
  const change = (next: number[]) => { currentPixels.current = next; onChange(next) }
  const paint = (index: number, previous = index) => {
    if (disabled || index < 0 || index >= width*height) return
    const next = [...currentPixels.current]
    const x0 = previous % width, y0 = Math.floor(previous / width)
    const x1 = index % width, y1 = Math.floor(index / width)
    const steps = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0), 1)
    for (let step = 0; step <= steps; step++) {
      const x = Math.round(x0 + (x1 - x0) * step / steps)
      const y = Math.round(y0 + (y1 - y0) * step / steps)
      const radius = width > 8 ? 1.4 : 0
      for (let dy=-Math.ceil(radius);dy<=Math.ceil(radius);dy++) for(let dx=-Math.ceil(radius);dx<=Math.ceil(radius);dx++) {
        const px=x+dx,py=y+dy,distance=Math.sqrt(dx*dx+dy*dy)
        if(px<0||px>=width||py<0||py>=height||distance>radius+.5)continue
        const strength=radius===0?1:Math.min(1,Math.max(0,radius+.5-distance))
        const value=Math.round(pixelMax*strength)
        next[py*width+px] = tool==='pencil'?Math.max(next[py*width+px]||0,value):0
      }
    }
    if (next.some((value, i) => value !== currentPixels.current[i])) change(next)
  }
  const position = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    if (!bounds.width || !bounds.height) return undefined
    const x = Math.floor((event.clientX - bounds.left) / bounds.width * width)
    const y = Math.floor((event.clientY - bounds.top) / bounds.height * height)
    return x >= 0 && x < width && y >= 0 && y < height ? y * width + x : undefined
  }
  const endStroke = () => { stroke.current = undefined }
  return <div className="w-64 max-w-full">
    <p className="mb-2 text-xs text-slate-400">{t('Dessiner en maintenant le bouton de la souris ou le doigt appuyé. Utiliser la gomme pour corriger un trait.', 'Draw while holding down the mouse button or keeping a finger on the grid. Use the eraser to correct a stroke.')}</p>
    <div role="group" aria-label={label} style={{gridTemplateColumns:`repeat(${width}, minmax(0, 1fr))`,gap:width>8?0:undefined}} className="grid w-full touch-none gap-px overflow-hidden rounded-xl border border-slate-600 bg-slate-700"
      onPointerDown={event => {
        if (disabled || event.button > 0) return
        const pixel = (event.target as Element).closest<HTMLElement>('[data-pixel]')
        const index = pixel ? Number(pixel.dataset.pixel) : position(event)
        if (index === undefined) return
        event.preventDefault()
        stroke.current = { pointerId: event.pointerId, last: index }
        event.currentTarget.setPointerCapture?.(event.pointerId)
        paint(index)
      }}
      onPointerMove={event => {
        if (!stroke.current || stroke.current.pointerId !== event.pointerId) return
        const index = position(event)
        if (index === undefined) { endStroke(); return }
        paint(index, stroke.current.last)
        stroke.current.last = index
      }}
      onPointerUp={endStroke} onPointerCancel={endStroke} onLostPointerCapture={endStroke}>
      {pixels.map((value, index) => <button key={index} data-pixel={index} type="button" disabled={disabled}
        aria-label={`${label} ${index + 1}`} title={`${index + 1}: ${value}`}
        onClick={event => { if (event.detail === 0) paint(index) }}
        style={{ backgroundColor: `rgb(${Math.max(0, Math.min(255, value / pixelMax * 255))},${Math.max(0, Math.min(255, value / pixelMax * 255))},${Math.max(0, Math.min(255, value / pixelMax * 255))})` }}
        className="aspect-square focus:z-10 focus:outline focus:outline-2 focus:outline-cyan-300"/>)}
    </div>
    <div className="mt-3 flex flex-wrap gap-2">
      <button type="button" className={button} disabled={disabled} aria-pressed={tool === 'pencil'} aria-label={`${t('Crayon', 'Pencil')} · ${label}`} onClick={() => setTool('pencil')}>{t('Crayon', 'Pencil')}</button>
      <button type="button" className={button} disabled={disabled} aria-pressed={tool === 'eraser'} aria-label={`${t('Gomme', 'Eraser')} · ${label}`} onClick={() => setTool('eraser')}>{t('Gomme', 'Eraser')}</button>
      <button type="button" className={button} disabled={disabled} aria-label={`${t('Effacer le dessin', 'Clear drawing')} · ${label}`} onClick={() => { endStroke(); setTool('pencil'); change(Array(width*height).fill(0)) }}>{t('Effacer le dessin', 'Clear drawing')}</button>
    </div>
  </div>
}
