import { useWorkshopText } from "../content/workshop-locale"
import { useId, useState } from 'react'
import { ChevronDown, ChevronRight, Search, X } from 'lucide-react'
import { BRICK_CATEGORIES, BRICK_PRESETS, describeBrick, type BrickPreset } from '../content/workshop-bricks'
import { defaultTransformerConfig } from '../types'
import BrickGlyph from './BrickGlyph'

interface Props { onAdd: (preset: BrickPreset) => void; nested: boolean; canRepeat: boolean }

const previewConfig = defaultTransformerConfig()

export default function BrickPalette({ onAdd, nested, canRepeat }: Props) {
  const wt = useWorkshopText()
  const id = useId()
  const [query, setQuery] = useState('')
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set(BRICK_CATEGORIES.filter(category => category.expanded).map(category => category.title)))
  const search = query.trim().toLocaleLowerCase('en-US')
  const presets = BRICK_PRESETS.filter(preset => (nested ? preset.kind !== 'embedding' : preset.category !== 'Block interfaces') &&
    (!search || `${wt(preset.title)} ${wt(preset.subtitle)} ${preset.category}`.toLocaleLowerCase('en-US').includes(search)))

  return <nav aria-label={wt("Layer palette")} className="space-y-4">
    <div><h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">{wt("Layers & blocks")}</h2><p className="mt-2 text-[11px] leading-5 text-slate-500">{wt("Drag a brick onto the canvas, or select it to add.")}</p></div>
    <div className="relative"><label htmlFor={id} className="sr-only">{wt("Search layers and blocks")}</label><Search size={14} aria-hidden="true" className="pointer-events-none absolute left-2.5 top-2.5 text-slate-500" /><input id={id} type="search" value={query} onChange={event => setQuery(event.target.value)} placeholder={wt("Search bricks…")} className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-8 pr-8 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400 focus:outline-none" />{query && <button type="button" aria-label={wt("Clear brick search")} onClick={() => setQuery('')} className="absolute right-2 top-2 text-slate-400 hover:text-slate-100"><X size={16} /></button>}</div>
    {search && <p role="status" className="text-[11px] text-slate-500">{presets.length}{wt(" matching ")}{wt(presets.length === 1 ? 'brick' : 'bricks')}</p>}
    {!presets.length && <p className="text-xs leading-5 text-slate-400">{wt("No matching bricks. Try attention, PLE or normalization.")}</p>}
    {BRICK_CATEGORIES.map((category, index) => {
      const items = presets.filter(preset => preset.category === category.title)
      if (!items.length) return null
      const open = !!search || expanded.has(category.title)
      const panelId = `${id}-category-${index}`
      return <section key={wt(category.title)} aria-label={wt(category.title)}>
        <h3><button type="button" aria-expanded={open} aria-controls={panelId} onClick={() => setExpanded(previous => { const next = new Set(previous); if (next.has(category.title)) next.delete(category.title); else next.add(category.title); return next })} className="flex w-full items-center gap-1.5 py-1.5 text-left text-[11px] font-semibold uppercase tracking-wider text-slate-400 hover:text-slate-200">{open ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}<span className="flex-1">{wt(category.title)}</span><span className="text-[10px] font-normal text-slate-600">{items.length}</span></button></h3>
        <div id={panelId} hidden={!open} className="mt-1 space-y-2">
          {category.title === 'Positions' && <p className="pb-1 text-[11px] leading-5 text-slate-500">{wt("RoPE and ALiBi act inside attention. Fixed and learned position vectors are added after embedding.")}</p>}
          {category.title === 'Block interfaces' && <p className="pb-1 text-[11px] leading-5 text-slate-500">{wt("Add an interface here, then connect its port on the parent block.")}</p>}
          {items.map(preset => {
            const disabled = preset.kind === 'repeat' && !canRepeat
            const appearance = describeBrick({ id: preset.id, kind: preset.kind, params: preset.params }, previewConfig)
            const name = preset.id === 'ffn-swiglu' ? `Feed-Forward Network · ${wt(preset.title)}`
              : preset.id === 'position-sinusoidal' ? `Positional Encoding · ${wt(preset.title)}` : preset.title
            return <button key={preset.id} type="button" aria-label={`＋ ${wt(name)}`} disabled={disabled} draggable={!disabled} onClick={() => onAdd(preset)}
              onDragStart={event => { event.dataTransfer.setData('application/llmlab-preset', preset.id); event.dataTransfer.effectAllowed = 'copy' }}
              title={disabled ? wt('The decoder block template is still loading.') : wt(preset.subtitle)}
              className="group flex w-full items-start gap-2.5 rounded-xl border border-slate-800 bg-slate-900 px-2.5 py-2.5 text-left transition-colors hover:border-slate-500 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40">
              <span className="mt-0.5 w-10 flex-none rounded-md border border-slate-700 bg-slate-950 p-1" style={{ color: appearance.color }}><BrickGlyph glyph={appearance.glyph} color={appearance.color} node={{ id: preset.id, kind: preset.kind, params: preset.params }} className="h-5 w-full" /></span>
              <span className="min-w-0"><span className="block text-xs font-semibold leading-5 text-slate-200">{wt(preset.title)}</span><span className="mt-0.5 block text-[10px] leading-4 text-slate-500 group-hover:text-slate-400">{wt(preset.subtitle)}</span></span>
            </button>
          })}
        </div>
      </section>
    })}
  </nav>
}
