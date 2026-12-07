import { useEffect, useId, useRef, useState } from 'react'
import type { Locale } from '../content/curriculum'
import { acknowledgeEducationAchievements, getEducationAchievements } from '../services/achievements'
import type { AchievementAward, AchievementCategory, EducationAchievement, EducationAchievementCatalog } from '../services/achievements'

const panel = 'rounded-2xl border border-slate-800 bg-slate-900/50 p-4 sm:p-5'
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400 disabled:opacity-40'
const field = 'rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'
// The durable acknowledgment is server-side. This also suppresses duplicate
// notifications if the curriculum changes views while an acknowledgment is in flight.
const displayedAwards = new Set<string>()

type Props = {
  locale: Locale
  revision?: string | number
  onOpenEvidence?: (runId: string) => void
  initiallyOpen?: boolean
}
type Filter = 'all' | 'unlocked' | 'locked' | 'secret'

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function EvidenceValue({ value, locale }: { value: unknown; locale: Locale }) {
  if (value === null || value === undefined) return <span>—</span>
  if (typeof value === 'boolean') return <span>{locale === 'fr' ? value ? 'Oui' : 'Non' : value ? 'Yes' : 'No'}</span>
  if (typeof value === 'number') return <span>{finite(value) ? new Intl.NumberFormat(locale, { maximumSignificantDigits: 7 }).format(value) : '—'}</span>
  if (typeof value === 'string') return <span className="break-words">{value}</span>
  return <pre className="max-h-44 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px]">{JSON.stringify(value, null, 2)}</pre>
}

export default function EducationAchievements({ locale, revision, onOpenEvidence, initiallyOpen = false }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const headingId = useId()
  const [catalog, setCatalog] = useState<EducationAchievementCatalog>()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(false)
  const [reload, setReload] = useState(0)
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')
  const [notifications, setNotifications] = useState<EducationAchievement[]>([])
  const [selectedAward, setSelectedAward] = useState<string>()
  const detailsRef = useRef<HTMLDetailsElement>(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    setError(false)
    getEducationAchievements().then(value => {
      if (!active) return
      setCatalog(value)
      const pending = new Set(value.notifications || [])
      const fresh = value.achievements.filter(item => item.unlocked && item.award &&
        (item.award.notification_pending || pending.has(item.award.id)) && !displayedAwards.has(item.award.id))
      if (fresh.length) {
        setNotifications(previous => [...previous, ...fresh.filter(item => !previous.some(other => other.award?.id === item.award!.id))])
      }
    }).catch(() => { if (active) setError(true) }).finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [revision, reload])

  useEffect(() => {
    // Only the three rendered notifications have actually been presented. The
    // queued awards remain pending if the learner navigates away before seeing them.
    const presented = notifications.slice(0, 3).filter(item => !displayedAwards.has(item.award!.id))
    if (!presented.length) return
    presented.forEach(item => displayedAwards.add(item.award!.id))
    void acknowledgeEducationAchievements(presented.map(item => item.award!.id)).catch(() => {
      // The durable receipt remains pending after a failed acknowledgment.
    })
  }, [notifications])

  const entries = catalog?.achievements || []
  const unlocked = catalog?.totals?.unlocked ?? entries.filter(item => item.unlocked).length
  const total = catalog?.totals?.total ?? entries.length
  const remainingSecrets = entries.filter(item => item.secret && !item.unlocked).length
  const categoryLabel = (category?: AchievementCategory) => ({
    foundations: t('Premiers pas', 'First steps'), mastery: t('Maîtrise', 'Mastery'),
    exploration: t('Exploration', 'Exploration'), laboratory: t('Laboratoire', 'Laboratory'),
  })[category || 'foundations']
  const unitLabel = (unit?: string) => ({
    runs: t('tentatives', 'attempts'), comparisons: t('comparaisons', 'comparisons'),
    updates: t('mises à jour', 'updates'), examples: t('exemples', 'examples'),
    accuracy_percent: '%', documents: t('documents', 'documents'), merges: t('fusions', 'merges'),
    splits: t('partitions', 'splits'), compared_steps: t('positions comparées', 'compared positions'),
    evaluation_items: t('exemples ou cibles', 'examples or targets'),
    mechanisms: t('mécanismes', 'mechanisms'), masks: t('masques', 'masks'), heads: t('têtes', 'heads'),
    decode_steps: t('étapes de décodage', 'decode steps'), ratio_percent: '%', seeds: 'seeds',
    verifications: t('vérifications', 'verifications'),
  } as Record<string, string>)[unit || ''] || unit || ''
  const evidenceLabel = (key: string) => ({
    parameter_count: t('Paramètres', 'Parameters'), parameters: t('Paramètres', 'Parameters'),
    test_accuracy: t('Exactitude sur le test', 'Test accuracy'), accuracy: t('Exactitude', 'Accuracy'),
    test_count: t('Exemples de test', 'Test examples'), count: t('Effectif', 'Count'),
    validation_loss: t('Perte de validation', 'Validation loss'), loss: t('Perte', 'Loss'),
    step: t('Mises à jour', 'Updates'), steps: t('Mises à jour', 'Updates'), tokens: t('Tokens actifs', 'Active tokens'),
    device: t('Périphérique', 'Device'), seed: 'Seed', seeds: 'Seeds',
    code: t('Code du résultat', 'Result code'), message: t('Message enregistré', 'Recorded message'),
    graph_node: t('Opération', 'Operation'), kind: t('Type', 'Kind'),
    checkpoint: 'Checkpoint', artifact: t('Observation enregistrée', 'Saved observation'),
    comparisons: t('Comparaisons', 'Comparisons'), maximum_logit_difference: t('Écart maximal des scores de sortie', 'Maximum output-score difference'),
    train_loss: t('Perte d’entraînement', 'Training loss'), train_count: t('Effectif d’entraînement', 'Training count'),
    predicted_examples: t('Exemples prédits', 'Predicted examples'), generated_tokens: t('Tokens générés', 'Generated tokens'),
    evaluation_protocol: t('Protocole d’évaluation', 'Evaluation protocol'),
    resumed_step: t('Étape de reprise', 'Resumed step'), final_step: t('Étape finale', 'Final step'),
    validation_count: t('Effectif de validation', 'Validation count'), test_loss: t('Perte sur le test', 'Test loss'),
    challenge_protocol: t('Protocole du défi', 'Challenge protocol'),
    retained_documents: t('Documents conservés', 'Retained documents'), checked_splits: t('Partitions contrôlées', 'Checked splits'),
    cross_split_exact_duplicates: t('Doublons exacts entre partitions', 'Exact cross-split duplicates'),
    cross_split_normalized_duplicates: t('Doublons normalisés entre partitions', 'Normalized cross-split duplicates'),
    merge_count: t('Fusions apprises', 'Learned merges'), chapter_id: t('Chapitre', 'Chapter'),
    mechanisms: t('Mécanismes', 'Mechanisms'), distinct_mask_settings: t('Réglages de masque distincts', 'Distinct mask settings'),
    repeats: t('Répétitions K/V', 'K/V repeats'), query_heads: t('Têtes Q', 'Q heads'),
    scenario_index: t('Indice du scénario', 'Scenario index'), compared_steps: t('Positions comparées', 'Compared positions'),
    cache_bytes: t('Octets du cache', 'Cache bytes'), decode_calls: t('Étapes de décodage', 'Decode calls'),
    smaller_parameters: t('Paramètres du petit modèle', 'Smaller model parameters'), larger_parameters: t('Paramètres du grand modèle', 'Larger model parameters'),
    smaller_validation_loss: t('Perte de validation du petit modèle', 'Smaller model validation loss'),
    larger_validation_loss: t('Perte de validation du grand modèle', 'Larger model validation loss'),
    maximum_relative_loss_increase: t('Dégradation relative maximale autorisée', 'Maximum allowed relative loss increase'),
    changed_field: t('Champ modifié', 'Changed field'), validation_losses: t('Pertes de validation', 'Validation losses'),
    completed_step: t('Étape atteinte', 'Completed step'), verification_kind: t('Type de vérification', 'Verification kind'),
    passed: t('Vérification réussie', 'Verification passed'), stage: t('Étape du calcul', 'Computation stage'),
    consecutive_cuda_ooms: t('OOM CUDA consécutifs', 'Consecutive CUDA OOMs'),
  } as Record<string, string>)[key] || key.replace(/_/g, ' ')
  const text = (item: EducationAchievement, key: 'title' | 'description' | 'condition') => item[key]?.[locale] || ''
  const visible = entries.filter(item => {
    if (filter === 'unlocked' && !item.unlocked || filter === 'locked' && item.unlocked || filter === 'secret' && !item.secret) return false
    // Never index or render concealed metadata, even if a stale server supplied it.
    const searchable = item.secret && !item.unlocked ? t('Succès caché', 'Hidden achievement') : [text(item, 'title'), text(item, 'description'), text(item, 'condition')].join(' ')
    return searchable.toLocaleLowerCase(locale).includes(query.trim().toLocaleLowerCase(locale))
  })
  const showProof = (awardId: string) => {
    setSelectedAward(awardId)
    setFilter('all')
    setQuery('')
    if (detailsRef.current) detailsRef.current.open = true
  }

  function proof(award: AchievementAward) {
    const runIds = Array.from(new Set([...(award.run_ids || []), ...(award.evidence?.run_ids || [])]))
    const measures = Object.entries(award.evidence || {}).filter(([key]) => key !== 'run_ids')
    const date = new Date(award.awarded_at)
    return <details open={selectedAward === award.id} className="mt-3 border-t border-slate-700 pt-3">
      <summary className="cursor-pointer text-xs text-cyan-200">{t('Preuves et tentatives', 'Evidence and attempts')}</summary>
      <div className="mt-3 space-y-3 text-xs text-slate-400">
        <p>{t('Règle', 'Rule')} {award.rule_version}{Number.isNaN(date.getTime()) ? '' : ` · ${new Intl.DateTimeFormat(locale, { dateStyle: 'medium', timeStyle: 'short' }).format(date)}`}</p>
        {runIds.length > 0 && <ul className="flex flex-wrap gap-2">{runIds.map(runId => <li key={runId}>{onOpenEvidence
          ? <button className={`${button} font-mono text-xs`} onClick={() => onOpenEvidence(runId)} aria-label={`${t('Ouvrir la tentative', 'Open attempt')} ${runId}`}>{t('Tentative', 'Attempt')} {runId.slice(0, 8)} ↗</button>
          : <span className="break-all font-mono">{t('Tentative', 'Attempt')} {runId}</span>}</li>)}</ul>}
        {measures.length > 0 && <dl className="space-y-2">{measures.map(([key, value]) => <div key={key} className="grid gap-1 sm:grid-cols-[minmax(8rem,1fr)_2fr]"><dt>{evidenceLabel(key)}</dt><dd className="min-w-0 text-slate-200"><EvidenceValue value={value} locale={locale}/></dd></div>)}</dl>}
        {!!award.artifact_refs?.length && <details><summary className="cursor-pointer">{t('Observations associées', 'Associated observations')}</summary><pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words text-[11px]">{JSON.stringify(award.artifact_refs, null, 2)}</pre></details>}
      </div>
    </details>
  }

  return <section aria-labelledby={headingId} className={panel}>
    <div className="flex flex-wrap items-center gap-3">
      <h2 id={headingId} className="mr-auto font-semibold">{t('Succès', 'Achievements')}</h2>
      {catalog && <p className="text-sm text-amber-200">{unlocked} / {total} {t('débloqués', 'unlocked')}</p>}
    </div>
    <p className="mt-2 text-xs text-slate-400">{t('Les succès et leurs preuves sont conservés dans cette installation. Aucun succès ne verrouille les chapitres.', 'Achievements and their evidence are saved in this installation. Achievements never lock chapters.')}</p>
    {loading && !catalog && <p role="status" className="mt-3 text-sm text-slate-400">{t('Chargement des succès…', 'Loading achievements…')}</p>}
    {error && <div role="status" className="mt-3 flex flex-wrap items-center gap-3 text-xs text-amber-200"><p>{t('Les succès ne sont pas disponibles pour le moment.', 'Achievements are unavailable right now.')}</p><button className={button} onClick={() => setReload(value => value + 1)}>{t('Réessayer', 'Retry')}</button></div>}
    {catalog && <details ref={detailsRef} open={initiallyOpen} className="mt-3">
      <summary className="cursor-pointer text-sm text-cyan-200">{t('Voir les succès', 'Browse achievements')}{remainingSecrets > 0 && <span className="ml-2 text-xs text-slate-400">· {remainingSecrets} {t('secrets à découvrir', 'secrets to discover')}</span>}</summary>
      <div className="mt-4 flex flex-wrap gap-3">
        <label className="text-xs text-slate-400">{t('Afficher', 'Show')}<select aria-label={t('Filtrer les succès', 'Filter achievements')} className={`${field} ml-2`} value={filter} onChange={event => setFilter(event.target.value as Filter)}><option value="all">{t('Tous', 'All')}</option><option value="unlocked">{t('Débloqués', 'Unlocked')}</option><option value="locked">{t('À décrocher', 'To unlock')}</option><option value="secret">{t('Secrets', 'Secrets')}</option></select></label>
        <input aria-label={t('Rechercher un succès', 'Search achievements')} value={query} onChange={event => setQuery(event.target.value)} placeholder={t('Rechercher un succès…', 'Search achievements…')} className={`${field} min-w-48 flex-1`}/>
      </div>
      <ul className="mt-4 grid gap-3 lg:grid-cols-2">{visible.map(item => {
        const concealed = item.secret && !item.unlocked
        const progress = !concealed && item.progress && finite(item.progress.current) && finite(item.progress.target) && item.progress.target > 0 ? item.progress : undefined
        return <li key={item.id} className={`min-w-0 rounded-xl border p-4 ${item.unlocked ? 'border-amber-500/40 bg-amber-400/5' : 'border-slate-700 bg-slate-950/50'}`}>
          <div className="flex items-start gap-3"><span aria-hidden="true" className={`text-xl ${item.unlocked ? 'text-amber-300' : 'text-slate-500'}`}>{concealed ? '?' : item.unlocked ? '★' : '☆'}</span><div className="min-w-0 flex-1"><p className="text-[11px] text-slate-400">{concealed ? t('Secret', 'Secret') : categoryLabel(item.category)}{item.secret && item.unlocked ? ` · ${t('Secret découvert', 'Secret discovered')}` : ''}</p><h3 className={`mt-1 text-sm font-semibold ${item.unlocked ? 'text-amber-100' : 'text-slate-200'}`}>{concealed ? t('Succès caché', 'Hidden achievement') : text(item, 'title')}</h3></div><span className="text-[11px] text-slate-400">{item.unlocked ? t('Débloqué', 'Unlocked') : concealed ? '' : t('À décrocher', 'To unlock')}</span></div>
          {concealed ? <p className="mt-3 text-xs text-slate-500">{t('Son nom et ses conditions se révèlent une fois décroché.', 'Its name and conditions are revealed once unlocked.')}</p> : <>
            {text(item, 'description') && <p className="mt-3 text-sm text-slate-300">{text(item, 'description')}</p>}
            <p className="mt-3 text-xs text-slate-400"><span className="font-semibold text-slate-300">{t('Condition', 'Condition')} : </span>{text(item, 'condition')}</p>
            {progress && <div className="mt-3"><div className="mb-1 flex justify-between gap-3 text-xs text-slate-400"><span>{t('Progression', 'Progress')}</span><span>{new Intl.NumberFormat(locale, { maximumFractionDigits: 3 }).format(progress.current)} / {new Intl.NumberFormat(locale, { maximumFractionDigits: 3 }).format(progress.target)} {unitLabel(progress.unit)}</span></div><progress aria-label={`${t('Progression', 'Progress')}: ${text(item, 'title')}`} className="h-2 w-full accent-cyan-400" value={Math.min(progress.target, Math.max(0, progress.current))} max={progress.target}/></div>}
            {item.unlocked && item.award && proof(item.award)}
          </>}
        </li>
      })}</ul>
      {!visible.length && <p className="mt-4 text-sm text-slate-400">{t('Aucun succès ne correspond à cette recherche.', 'No achievements match this search.')}</p>}
    </details>}
    {notifications.length > 0 && <div className="fixed bottom-5 right-5 z-50 flex w-[min(24rem,calc(100vw-2.5rem))] flex-col gap-3" aria-label={t('Succès déverrouillés', 'Unlocked achievements')}>{notifications.slice(0, 3).map(item => <div key={item.award!.id} role="status" aria-live="polite" aria-atomic="true" className="rounded-xl border border-amber-400/70 bg-slate-900 p-4 shadow-xl shadow-black/40">
      <div className="flex gap-3"><span aria-hidden="true" className="text-2xl">🏆</span><div className="min-w-0 flex-1"><p className="text-xs text-amber-300">{t('Succès déverrouillé', 'Achievement unlocked')}</p><p className="mt-1 font-semibold text-slate-100">{text(item, 'title')}</p></div><button aria-label={`${t('Fermer la notification', 'Dismiss notification')}: ${text(item, 'title')}`} onClick={() => setNotifications(previous => previous.filter(other => other.award!.id !== item.award!.id))} className="self-start text-slate-400 hover:text-white">×</button></div>
      <button className="mt-3 text-xs text-cyan-200 underline underline-offset-2" onClick={() => showProof(item.award!.id)}>{t('Voir les preuves', 'View evidence')}</button>
    </div>)}</div>}
  </section>
}
