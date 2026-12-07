import { useEffect, useRef, useState } from 'react'
import { useLocale } from '../context/LocaleContext'
import { educationError, educationExportUrl, generateEducationLanguage, getEducationArtifact, getLanguageRun, inspectEducationLanguage, listLanguageRuns, type LanguageRun } from '../services/education'
import { hasLanguageCheckpoint } from './AdvancedControls'
import { LanguageComputation, TokenStrip } from './LanguageObservations'
import { RuntimeControls, runtimeOptions } from './DenseObservations'
import { RecordedSampling } from './LanguageInvestigations'

const field = 'mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'
const button = 'rounded-lg border border-cyan-800 px-3 py-2 text-sm text-cyan-200 disabled:opacity-40'

/** Use the saved curriculum model through its native inference and export APIs. */
export default function CurriculumModelTools({ tab }: { tab: 'export' | 'playground' | 'merge' }) {
  const { locale, t } = useLocale()
  const [loading, setLoading] = useState(true)
  const [runs, setRuns] = useState<LanguageRun[]>([])
  const [runId, setRunId] = useState('')
  const [run, setRun] = useState<LanguageRun>()
  const [form, setForm] = useState<Record<string, string>>({})
  const [result, setResult] = useState<Record<string, any>>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [node, setNode] = useState<string>()
  const [artifact, setArtifact] = useState('')
  const generation = useRef(0)
  const pending = useRef(0)
  useEffect(() => {
    let active = true
    listLanguageRuns().then(value => { if (active) setRuns(value.filter(item => !['starting', 'running', 'stopping', 'queued'].includes(item.status) && !!(item.result?.checkpoint || item.events.some(event => event.type === 'checkpoint' && event.artifact)))) }).catch(reason => { if (active) setError(educationError(reason)) }).finally(() => { if (active) setLoading(false) })
    return () => { active = false; generation.current++; pending.current = 0 }
  }, [])
  useEffect(() => {
    const request = ++generation.current
    pending.current = 0
    setRun(undefined); setResult(undefined); setError(''); setForm({}); setArtifact(''); setBusy(false); setNode(undefined)
    if (runId) getLanguageRun(runId).then(value => { if (request === generation.current) setRun(value) }).catch(reason => { if (request === generation.current) setError(educationError(reason)) })
  }, [runId])
  const invalidateInputs = () => { generation.current++; setResult(undefined); setArtifact(''); setError('') }
  const change = (key: string, value: string) => { invalidateInputs(); setForm(previous => ({ ...previous, [key]: value })) }
  const changeOptions = (values: Record<string,string>) => { invalidateInputs(); setForm(values) }
  const language = !!run && hasLanguageCheckpoint(run)
  const ready = language && ['max_new_tokens', 'temperature', 'seed'].every(key => form[key] !== undefined && form[key] !== '')
  const numeric = (key: string, label: string, help?: string) => <label className="text-sm text-slate-400">{label}<input aria-label={label} type="number" step={['temperature', 'top_p'].includes(key) ? 'any' : 1} className={field} value={form[key] ?? ''} onChange={event => change(key, event.target.value)}/>{help && <span className="mt-1 block text-xs text-slate-500">{help}</span>}</label>
  async function compute(inspect: boolean) {
    if (!run) return
    const request = ++generation.current
    pending.current = request
    setBusy(true); setError(''); setResult(undefined); setArtifact('')
    try {
      const options = { ...runtimeOptions(form), checkpoint: 'final' as const, ...(form.temperature !== undefined && form.temperature !== '' ? { temperature: Number(form.temperature) } : {}), ...(form.top_k ? { top_k: Number(form.top_k) } : {}), ...(form.top_p ? { top_p: Number(form.top_p) } : {}) }
      const value = inspect ? await inspectEducationLanguage(run.id, form.prompt || '', options) : await generateEducationLanguage(run.id, { ...options, prompt: form.prompt || '', max_new_tokens: Number(form.max_new_tokens), temperature: Number(form.temperature), seed: Number(form.seed) })
      const updated = await getLanguageRun(run.id)
      if (request === generation.current) { setResult(value); setRun(updated) }
    } catch (reason) { if (request === generation.current) setError(educationError(reason)) }
    finally { if (request === pending.current) setBusy(false) }
  }
  async function replay(name: string) {
    setArtifact(name); setError(''); setResult(undefined)
    const request = ++generation.current
    if (!run || !name) return
    pending.current = request
    setBusy(true)
    try { const value = await getEducationArtifact(run.id, name); if (request === generation.current) setResult(value) }
    catch (reason) { if (request === generation.current) setError(educationError(reason)) }
    finally { if (request === pending.current) setBusy(false) }
  }
  const inferences = (run?.events || []).filter(event => event.type === 'inference' && ['generate', 'inspect'].includes(String(event.mode)) && event.artifact)
  return <section className="max-w-4xl space-y-5" aria-label={t('Modèles du cursus', 'Curriculum models')}>
    <p className="text-sm leading-6 text-slate-400">{t('Retrouver un modèle entraîné dans un chapitre, le tester ou télécharger son export autonome.', 'Select a model trained in a chapter, test it or download its standalone export.')}</p>
    <label className="block text-sm text-slate-400">{t('Modèle du cursus', 'Curriculum model')}<select aria-label={t('Modèle du cursus', 'Curriculum model')} className={field} value={runId} onChange={event => setRunId(event.target.value)}><option value="">{t('Choisir une tentative sauvegardée…', 'Choose a saved attempt…')}</option>{runs.map(item => <option key={item.id} value={item.id}>{t('Chapitre', 'Chapter')} {item.chapter_id} · {item.id.slice(0, 8)}</option>)}</select></label>
    {loading && <p role="status" className="text-sm text-slate-400">{t('Chargement des modèles…', 'Loading models…')}</p>}
    {!loading && !runs.length && !error && <p className="text-sm text-slate-400">{t('Aucun modèle sauvegardé disponible. Enregistrer un projet puis lancer un entraînement dans le cursus.', 'No saved model is available. Save a project and run training in the curriculum.')} <a className="text-cyan-300 underline" href="#view=curriculum">{t('Ouvrir le cursus', 'Open the curriculum')}</a></p>}
    {run && <p className="text-xs text-slate-400"><a className="text-cyan-300 underline" href={`#view=curriculum&chapter=${run.chapter_id}&attempt=${run.id}`}>{t('Ouvrir le chapitre', 'Open chapter')} {run.chapter_id}</a> · {run.id}</p>}
    {run && tab === 'export' && <div className="space-y-3 rounded-xl border border-slate-800 p-4"><h2 className="font-semibold text-slate-100">{t('Export autonome', 'Standalone export')}</h2><p className="text-sm leading-6 text-slate-400">{t('L’archive contient les poids, le graphe, le tokenizer ou le prétraitement, ainsi qu’un script Python d’utilisation. Installer PyTorch puis suivre le fichier README de l’archive.', 'The archive includes weights, graph, tokenizer or preprocessing, and a Python inference script. Install PyTorch and follow the archive README.')}</p><a className={`${button} inline-block`} href={educationExportUrl(run.id)}>{t('Télécharger le modèle et son script', 'Download model and inference script')}</a><p className="text-xs text-slate-500">{t('Le vocabulaire peut contenir des fragments du corpus d’entraînement. Vérifier les fichiers avant de partager l’archive.', 'The vocabulary can contain fragments of the training corpus. Inspect the files before sharing the archive.')}</p><a className="inline-block text-xs text-cyan-300 underline" href="#view=curriculum&chapter=43">{t('Chapitre 43 : livrer un modèle', 'Chapter 43: deliver a model')}</a></div>}
    {tab === 'merge' && <p className="text-sm leading-6 text-slate-400">{t('L’export autonome du cursus contient les adaptateurs nécessaires au modèle. Aucune fusion n’est requise pour cet export. La fusion de fichiers LoRA séparés est disponible pour les modèles de Projets LLM.', 'Curriculum standalone exports contain the adapters required by the model. No merge is required for this export. Separate LoRA file merging is available for LLM project models.')} <a className="text-cyan-300 underline" href="#view=curriculum&chapter=39">{t('Revoir LoRA au chapitre 39', 'Review LoRA in chapter 39')}</a></p>}
    {run && tab === 'playground' && !language && <p className="text-sm text-slate-400">{t('Ce modèle reconnaît des images ou des exemples numériques. Les dessins et prédictions se testent dans son chapitre.', 'This model classifies images or numerical examples. Test drawings and predictions in its chapter.')} <a className="text-cyan-300 underline" href={`#view=curriculum&chapter=${run.chapter_id}&attempt=${run.id}`}>{t('Ouvrir les prédictions', 'Open predictions')}</a></p>}
    {run && tab === 'playground' && language && <>
      <p className="text-sm leading-6 text-slate-400">{t("Le tokenizer sauvegardé découpe le texte de départ en tokens. Le modèle propose la suite, dans la limite de son contexte. « Observer le calcul » affiche ses calculs sans ajouter de token.", "The saved tokenizer splits the starting text into tokens. The model proposes a continuation within its context limit. “Inspect computation” displays its computations without adding a token.")}</p>
      <label className="block text-sm text-slate-400">{t('Format du texte', 'Prompt format')}<select aria-label={t('Format du texte', 'Prompt format')} className={field} value={form.prompt_mode || ''} onChange={event => change('prompt_mode', event.target.value)}><option value="">{t('Texte brut par défaut', 'Raw text by default')}</option><option value="raw">{t('Texte brut à compléter', 'Raw text continuation')}</option><option value="assistant">{t('Question à un assistant', 'Question to an assistant')}</option></select><span className="mt-1 block text-xs text-slate-500">{t('Pour un modèle adapté à la conversation, le format assistant ajoute les en-têtes de rôles utilisés pendant son adaptation.', 'For a conversation-adapted model, assistant format adds the role headers used during adaptation.')}</span></label>
      <label className="block text-sm text-slate-400">{t('Début du texte', 'Text prefix')}<textarea aria-label={t('Début du texte', 'Text prefix')} className={field} value={form.prompt || ''} onChange={event => change('prompt', event.target.value)}/></label>
      <div className="grid gap-4 sm:grid-cols-3">{numeric('max_new_tokens', t('Nouveaux tokens', 'New tokens'))}{numeric('temperature', t('Température', 'Temperature'), t('0 choisit le token le plus probable ; une valeur positive permet le tirage.', '0 selects the most likely token; positive values allow sampling.'))}{numeric('seed', t('Graine de génération', 'Generation seed'))}{numeric('top_k', 'Top-k (' + t('facultatif', 'optional') + ')')}{numeric('top_p', 'Top-p (' + t('facultatif', 'optional') + ')')}</div>
      <details className="rounded-lg border border-slate-800 p-3"><summary className="cursor-pointer text-sm text-cyan-200">{t('Options d’exécution', 'Execution options')}</summary><RuntimeControls values={form} onChange={changeOptions} t={t}/></details>
      <div className="flex flex-wrap gap-3"><button className={button} disabled={busy || !ready} onClick={() => void compute(false)}>{busy ? t('Calcul en cours…', 'Computing…') : t('Générer une continuation', 'Generate continuation')}</button><button className={button} disabled={busy} onClick={() => void compute(true)}>{t('Inspecter ce contexte', 'Inspect this context')}</button></div>
      {!!inferences.length && <label className="block text-sm text-slate-400">{t('Revoir un calcul enregistré', 'Replay a saved computation')}<select aria-label={t('Revoir un calcul enregistré', 'Replay a saved computation')} className={field} value={artifact} onChange={event => void replay(event.target.value)} disabled={busy}><option value="">{t('Choisir un calcul…', 'Choose a computation…')}</option>{inferences.map((event, index) => <option key={event.artifact} value={event.artifact}>{index + 1} · {event.mode === 'inspect' ? t('Inspection', 'Inspection') : t('Génération', 'Generation')} · {event.prompt || '∅'}</option>)}</select><span className="mt-1 block text-xs text-slate-500">{t('La relecture utilise les résultats sauvegardés et ne relance pas le modèle.', 'Replay uses saved results without running the model again.')}</span></label>}
      {result && <div className="space-y-4 rounded-xl border border-slate-700 p-4"><p className="text-xs text-cyan-200" role="status">{artifact ? t('Calcul enregistré relu.', 'Saved computation replayed.') : t('Calcul terminé et enregistré.', 'Computation finished and saved.')}</p>{typeof result.continuation === 'string' && <p className="whitespace-pre-wrap break-words text-slate-100">{result.continuation || t('Aucun nouveau token.', 'No new token.')}</p>}{result.observation?.sample?.input_ids && <TokenStrip label={t('Tokens effectifs', 'Effective tokens')} ids={result.observation.sample.input_ids} pieces={result.observation.sample.input_tokens || []}/>}{result.sampling && <RecordedSampling sampling={result.sampling} locale={locale} chosenId={result.generated_ids?.[0]}/>}<details><summary className="cursor-pointer text-sm text-cyan-200">{t('Activations et attention', 'Activations and attention')}</summary>{result.observation && <LanguageComputation observation={result.observation} replay={true} graph={run.request?.graph} vocabulary={result.tokenizer?.vocab || []} selectedNode={node} onSelectNode={setNode} t={t}/>}</details></div>}
    </>}
    {error && <div role="alert" className="rounded-lg border border-rose-900 p-3 text-sm text-rose-200"><p>{t('Le calcul ou le chargement a échoué.', 'The computation or loading failed.')}</p><details className="mt-2 text-xs"><summary>{t('Détails techniques', 'Technical details')}</summary><p className="whitespace-pre-wrap">{error}</p></details></div>}
  </section>
}
