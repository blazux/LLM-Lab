import type { EducationEvent, EducationRun } from '../services/education'

type Translate = (fr: string, en: string) => string

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function loss(row: EducationEvent, split: 'train' | 'validation'): number | undefined {
  const value = split === 'train'
    ? row.train_loss ?? row.metrics?.train_loss ?? row.loss
    : row.validation_loss ?? row.val_loss ?? row.metrics?.validation_loss ?? row.metrics?.val_loss
  return finite(value) ? value : undefined
}

function position(row: EducationEvent): number | undefined {
  return finite(row.step) ? row.step : finite(row.epoch) ? row.epoch : undefined
}

function coordinates(row: EducationEvent, t: Translate): string {
  return [
    finite(row.epoch) ? `${t('époque', 'epoch')} ${row.epoch}` : undefined,
    finite(row.step) ? `${t('mise à jour', 'update')} ${row.step}` : undefined,
  ].filter(Boolean).join(' · ')
}

export default function NumericMetrics({ runs, t, learning = false, labels }: { runs: EducationRun[]; t: Translate; learning?: boolean; labels?: string[] }) {
  const colors=['#22d3ee','#fbbf24','#c084fc','#4ade80']
  const rows = runs.map(run => (run.events || []).filter(event => event.type === 'metric'
    && (loss(event, 'train') !== undefined || loss(event, 'validation') !== undefined)))
  const maximum = rows.reduce((largest, values) => values.reduce((current, row) => Math.max(current, loss(row, 'train') ?? 0, loss(row, 'validation') ?? 0), largest), 1e-6)
  const maxStep = rows.reduce((largest, values) => values.reduce((current, row) => Math.max(current, position(row) ?? 0), largest), 1)
  if (!rows.some(values => values.length)) return <p className="text-sm text-slate-400">{learning ? t('Les premières mesures apparaîtront pendant l’entraînement.', 'The first measurements will appear during training.') : t('Aucune mesure de perte enregistrée pour cette tentative.', 'No loss measurement has been recorded for this attempt.')}</p>

  return <div>
    <p className="mb-2 text-sm">{t('Perte entraînement et validation', 'Training and validation loss')}</p>
    {!learning && <ul className="mb-3 space-y-1 text-xs text-slate-400" aria-label={t('Origine des courbes', 'Curve starting points')}>
      {rows.map((values, runIndex) => {
        const first = values[0]
        if (!first) return null
        return <li key={runs[runIndex].id}>
          {t('Tentative', 'Attempt')} {runs[runIndex].id.slice(0, 8)} : {t('premier point enregistré', 'first recorded point')} · {coordinates(first, t) || t('position non renseignée', 'position not recorded')}.
          {first.evaluation_stage === 'initial' && first.step === 0 && <> {t('Avant la première mise à jour des poids.', 'Before the first weight update.')}</>}
          {first.evaluation_stage === 'resumed_checkpoint' && <> {t('Mesure du checkpoint de reprise, avant de poursuivre l’entraînement.', 'Measurement of the resumed checkpoint, before training continues.')}</>}
        </li>
      })}
    </ul>}
    <svg role="img" aria-label={t('Courbes de perte', 'Loss curves')} viewBox="0 0 640 190" className="w-full rounded-lg bg-slate-950">
      <path d="M45 15V155H625" fill="none" stroke="#475569" />
      {rows.flatMap((values, runIndex) => (['train', 'validation'] as const).map((split, splitIndex) => {
        const samples = values.flatMap(row => {
          const value = loss(row, split), step = position(row)
          return value === undefined || step === undefined ? [] : [{ row, value, x: 45 + step / maxStep * 575, y: 155 - value / maximum * 140 }]
        })
        const color = colors[runIndex%colors.length]
        return <g key={`${runIndex}-${split}`}>
          <polyline points={samples.map(({ x, y }) => `${x},${y}`).join(' ')} fill="none" stroke={color} strokeWidth="2" strokeDasharray={splitIndex ? '5 4' : undefined} />
          {samples.map(({ row, value, x, y }, index) => {
            const title = `${learning ? '' : `${t('Tentative', 'Attempt')} ${runs[runIndex].id.slice(0, 8)} · `}${split === 'train' ? t('entraînement', 'training') : t('validation', 'validation')} · ${t('perte', 'loss')} ${value} · ${coordinates(row, t)}`
            return <circle key={index} cx={x} cy={y} r="3" fill={splitIndex ? '#020617' : color} stroke={color} strokeWidth="1.5" role="img" aria-label={title}><title>{title}</title></circle>
          })}
        </g>
      }))}
      <text x="3" y="18" fill="#94a3b8" fontSize="10">{maximum.toPrecision(3)}</text>
      <text x="22" y="156" fill="#94a3b8" fontSize="10">0</text>
      <text x="43" y="171" fill="#94a3b8" fontSize="10">0</text>
      <text x="603" y="171" fill="#94a3b8" fontSize="10">{maxStep}</text>
      <text x="180" y="185" fill="#94a3b8" fontSize="10">{rows.some(values => values.some(row => finite(row.step))) ? t('Mises à jour', 'Updates') : t('Époques', 'Epochs')}</text>
    </svg>
    {labels&&<ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs" aria-label={t('Modèles comparés','Compared models')}>{runs.map((run,index)=><li key={run.id} style={{color:colors[index%colors.length]}}><span aria-hidden="true">━ </span>{labels[index]}</li>)}</ul>}
    <p className="mt-1 text-xs text-slate-400">{!labels&&runs.length > 1 ? t('Trait plein : entraînement · Pointillés : validation. Cyan : essai sélectionné ; jaune : comparaison.', 'Solid: training · Dashed: validation. Cyan: selected attempt; yellow: comparison.') : t('Trait plein : entraînement · Pointillés : validation.', 'Solid: training · Dashed: validation.')}</p>
  </div>
}
