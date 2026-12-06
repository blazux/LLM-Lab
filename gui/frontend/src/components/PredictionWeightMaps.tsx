import { useState } from 'react'
import type { Locale } from '../content/curriculum'
import { tensorColor } from '../utils/training-tensors'

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

/** A neuron's incoming values, saved weights and products, without training gradients. */
export default function PredictionWeightMaps({ inspection, locale }: { inspection: Record<string, any>; locale: Locale }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const [chosen, setChosen] = useState(0)
  const full = inspection.connection_view
  const view = full || inspection
  const inputs: (number | null)[] = view.inputs || []
  const weights: (number | null)[] = view.weights || []
  const products: (number | null)[] = view.products || []
  const count = Math.min(inputs.length, weights.length, products.length)
  if (!count) return null
  const selected = Math.min(chosen, count - 1)
  const offset = full ? 0 : inspection.input_start || 0
  const image = full?.image
  const columns = image?.width || Math.min(16, count)
  const rows = image?.height || Math.ceil(count / columns)
  const format = (value: unknown) => finite(value) ? new Intl.NumberFormat(locale, { maximumSignificantDigits: 6 }).format(value) : '—'
  const panels = [
    { title: image ? t('Pixels normalisés · x', 'Normalized pixels · x') : t('Activations reçues · x', 'Incoming activations · x'), values: inputs, grayscale: !!image },
    { title: t('Poids du neurone · w', 'Neuron weights · w'), values: weights, grayscale: false },
    { title: t('Contributions · x × w', 'Contributions · x × w'), values: products, grayscale: false },
  ]
  return <div className="mt-3">
    <div className="grid grid-cols-3 gap-3">{panels.map(panel => {
      const scale = Math.max(1e-12, ...panel.values.filter(finite).map(Math.abs))
      const grayScale = inspection.normalization === 'unit' ? 1 : scale
      return <figure key={panel.title} className="min-w-0 rounded-lg border border-slate-800 bg-slate-950 p-2">
        <figcaption className="mb-2 text-xs text-slate-300">{panel.title}</figcaption>
        <svg role="img" tabIndex={0} aria-label={`${panel.title} · ${t('entrée', 'input')} ${offset + selected}: ${format(panel.values[selected])}`} viewBox={`0 0 ${columns} ${rows}`} className="mx-auto h-40 w-full cursor-crosshair focus-visible:outline focus-visible:outline-cyan-300" onClick={event => {
          const box = event.currentTarget.getBoundingClientRect()
          const ratio = Math.min(box.width / columns, box.height / rows)
          const left = (box.width - columns * ratio) / 2, top = (box.height - rows * ratio) / 2
          const x = Math.floor((event.clientX - box.left - left) / ratio), y = Math.floor((event.clientY - box.top - top) / ratio)
          if (x >= 0 && x < columns && y >= 0 && y < rows && y * columns + x < count) setChosen(y * columns + x)
        }} onKeyDown={event => {
          const change = ({ ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns } as Record<string, number>)[event.key]
          if (change !== undefined) { event.preventDefault(); setChosen(Math.max(0, Math.min(count - 1, selected + change))) }
        }}>
          {panel.values.slice(0, count).map((value, index) => {
            const gray = finite(value) ? Math.round(Math.max(0, Math.min(1, value / grayScale)) * 255) : 0
            return <rect key={index} x={index % columns} y={Math.floor(index / columns)} width="1" height="1" fill={panel.grayscale ? `rgb(${gray},${gray},${gray})` : tensorColor(value, scale)}/>
          })}
          <rect x={selected % columns + .08} y={Math.floor(selected / columns) + .08} width=".84" height=".84" fill="none" stroke="white" strokeWidth=".15"/>
        </svg>
        {!panel.grayscale && <p className="mt-1 text-[10px] text-slate-400">{t('Orange : négatif · sombre : 0 · cyan : positif', 'Orange: negative · dark: 0 · cyan: positive')} · {t('Échelle', 'Scale')} : −{format(scale)} {t('à', 'to')} +{format(scale)}</p>}
      </figure>
    })}</div>
    <p className="mt-2 font-mono text-xs text-cyan-100">{image ? `${t('Pixel', 'Pixel')} [${Math.floor(selected / columns)}, ${selected % columns}]` : `${t('Entrée', 'Input')} ${offset + selected}`} · {format(inputs[selected])} × {format(weights[selected])} = {format(products[selected])}</p>
    <p className="mt-1 text-xs text-slate-400">{t('Dans les cartes colorées, une couleur plus vive indique une valeur plus éloignée de zéro. Chaque carte utilise sa propre échelle ; l’intensité n’est pas proportionnelle à la valeur.', 'In the colored maps, a brighter color indicates a value farther from zero. Each map uses its own scale; intensity is not proportional to the value.')}</p>
    <p className="mt-1 text-xs text-slate-400">{image ? t('Chaque case garde la position du même pixel dans les trois grilles.', 'Each cell keeps the same pixel position across the three grids.') : t('Chaque case correspond à une entrée du neurone.', 'Each cell corresponds to one neuron input.')}{!full && <> {t('Extrait affiché', 'Displayed excerpt')} : {count} / {inspection.total_inputs}.</>}</p>
  </div>
}
