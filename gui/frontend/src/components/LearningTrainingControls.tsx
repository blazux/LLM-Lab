import type { Locale } from '../content/curriculum'

export interface LearningTrainingControlsProps {
  chapterId: '01' | '02'
  training: Record<string, unknown>
  locale: Locale
  running: boolean
  pending: boolean
  disabled?: boolean
  onChange: (patch: Record<string, unknown>) => void
  onStart: () => void
  onStop: () => void
}

const control = 'mt-1 block w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm text-slate-100 disabled:opacity-60'

export default function LearningTrainingControls({ chapterId, training, locale, running, pending, disabled = false, onChange, onStart, onStop }: LearningTrainingControlsProps) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const controlsDisabled = running || pending || disabled
  const settings = [
    { key: 'epochs', label: t('Époques', 'Epochs'), hint: t('Un passage sur toutes les images. Exemple : 3.', 'One pass through all images. Example: 3.'), step: '1', min: '1' },
    { key: 'batch_size', label: t('Taille de batch', 'Batch size'), hint: t('Le nombre d’images par mise à jour. Exemple : 64.', 'The number of images per update. Example: 64.'), step: '1', min: '1' },
    { key: 'learning_rate', label: t('Taux d’apprentissage', 'Learning rate'), hint: chapterId === '02'
      ? t('Exemples : 0,05 avec SGD ; 0,001 avec Adam.', 'Examples: 0.05 with SGD; 0.001 with Adam.')
      : t('La taille des corrections. Exemple : 0,001.', 'The size of weight updates. Example: 0.001.'), step: 'any', min: '0' },
  ]

  return <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
    <div className="grid grid-cols-2 items-start gap-x-3 gap-y-3">
      {settings.map(({ key, label, hint, step, min }) => <label key={key} htmlFor={`education-setting-${key}`} className="block text-xs text-slate-300">
        {label}<input id={`education-setting-${key}`} aria-label={label} aria-describedby={`education-hint-${key}`} type="number" step={step} min={min} value={String(training[key] ?? '')} disabled={controlsDisabled} onChange={event => onChange({ [key]: event.target.value === '' ? '' : Number(event.target.value) })} className={control}/>
        <span id={`education-hint-${key}`} className="mt-1 block text-xs text-slate-400">{hint}</span>
      </label>)}
      {chapterId === '02' && <label htmlFor="education-setting-optimizer" className="block text-xs text-slate-300">{t('Optimiseur', 'Optimizer')}
        <select id="education-setting-optimizer" aria-label={t('Optimiseur', 'Optimizer')} value={String(training.optimizer ?? '')} disabled={controlsDisabled} onChange={event => onChange({ optimizer: event.target.value })} className={control}>
          <option value="">{t('Choisir…', 'Choose…')}</option><option value="sgd">SGD</option><option value="adam">Adam</option>
        </select>
      </label>}
      <label htmlFor="education-setting-device" className="block text-xs text-slate-300">{t('Périphérique', 'Device')}
        <select id="education-setting-device" aria-label={t('Périphérique', 'Device')} aria-describedby="education-hint-device" value={String(training.device ?? '')} disabled={controlsDisabled} onChange={event => onChange({ device: event.target.value })} className={control}>
          <option value="">{t('Choisir…', 'Choose…')}</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option>
        </select>
        <span id="education-hint-device" className="mt-1 block text-xs text-slate-400">{t('CPU : processeur. CUDA : carte graphique NVIDIA compatible.', 'CPU: processor. CUDA: compatible NVIDIA graphics card.')}</span>
      </label>
    </div>
    {chapterId === '02' && <p className="mt-3 text-sm leading-relaxed text-slate-300">{t('SGD suit la pente mesurée à chaque étape, tandis qu’Adam s’appuie sur la tendance des pentes précédentes et adapte ses pas pour atténuer les zigzags d’un batch à l’autre.', 'SGD follows the slope measured at each step, while Adam draws on the trend of previous slopes and adjusts its steps to soften zigzags from one batch to the next.')}</p>}
    <button className={`mt-3 rounded-lg border px-3 py-2 text-sm text-slate-100 disabled:opacity-50 ${running ? 'border-rose-700 bg-rose-950/30' : 'border-cyan-700 bg-cyan-950'}`} disabled={pending || disabled} onClick={running ? onStop : onStart}>{pending ? t('Démarrage…', 'Starting…') : running ? t('Arrêter', 'Stop') : t('Entraîner', 'Train')}</button>
  </section>
}
