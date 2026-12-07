import { useEffect, useId, useState } from 'react'
import type { Translate } from './LanguageObservations'

const field = 'mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100 hover:border-cyan-400'
const number = (value: string) => value === '' ? '' : Number(value)
const hint = 'mt-1 block text-xs leading-relaxed text-slate-500'

export function PretrainingControls({ training, onChange, t }: { training: Record<string, any>; onChange: (training: Record<string, any>) => void; t: Translate }) {
  const id = useId()
  const set = (key: string, value: unknown) => {
    const next = { ...training }
    if (value === '') delete next[key]
    else next[key] = value
    onChange(next)
  }
  const fields = [
    ['max_steps', t('Budget de mises à jour (facultatif)', 'Update budget (optional)')],
    ['max_tokens', t('Budget de tokens actifs (facultatif)', 'Active token budget (optional)')],
    ['accumulation_steps', t('Microbatches par mise à jour (facultatif)', 'Microbatches per update (optional)')],
    ['warmup_steps', t('Mises à jour de warmup (facultatif)', 'Warmup updates (optional)')],
    ['min_lr_ratio', t('Ratio final du taux (facultatif)', 'Final learning rate ratio (optional)')],
    ['checkpoint_interval', t('Intervalle de checkpoints (mises à jour)', 'Checkpoint interval (updates)')],
    ['evaluation_interval', t('Intervalle d’évaluation (mises à jour)', 'Evaluation interval (updates)')],
  ]
  const help:Record<string,string> = {
    max_steps:t('Nombre total de pas d’optimiseur autorisés, y compris ceux déjà effectués avant une reprise.','Total permitted optimizer steps, including steps performed before a resume.'),
    max_tokens:t('Nombre de cibles contribuant aux mises à jour. PAD ne compte pas ; une cible consommée à une autre époque compte à nouveau. Un groupe dépassant le budget n’est pas appliqué.','Number of targets contributing to updates. PAD does not count; a target consumed in another epoch counts again. A group exceeding the budget is not applied.'),
    accumulation_steps:t('Nombre de batchs avant un pas d’optimiseur. Batch 8 et accumulation 2 regroupent au plus 16 exemples ; le dernier groupe peut être plus petit.','Number of batches before an optimizer step. Batch 8 and accumulation 2 group at most 16 examples; the last group can be smaller.'),
    warmup_steps:t('Augmenter progressivement le taux pendant ce nombre de mises à jour. La première utilise le taux de base divisé par ce nombre.','Gradually increase the rate for this many updates. The first uses the base learning rate divided by this count.'),
    min_lr_ratio:t('Plancher du programme linéaire ou cosinus, entre 0 et 1. Par exemple 0,1 conserve 10 % du taux de base à la fin de son horizon.','Floor of a linear or cosine schedule, between 0 and 1. For example, 0.1 retains 10% of the base rate at the end of its horizon.'),
    checkpoint_interval:t('Conserver un état séparé toutes les N mises à jour. Les fichiers step-N.pt permettent de choisir une reprise plus ancienne ; le fichier courant est remplacé à chaque sauvegarde.','Retain a separate state every N updates. Files named step-N.pt allow resuming an earlier state; the current file is replaced on each save.'),
    evaluation_interval:t('Mesurer train et validation toutes les N mises à jour, en plus des fins d’époque. Ces mesures n’ajustent pas les poids.','Measure training and validation every N updates, in addition to epoch ends. These measurements do not update weights.'),
  }
  return <details className="mt-4 rounded-xl border border-slate-800 p-3">
    <summary className="cursor-pointer text-sm text-cyan-200">{t('Budgets, AdamW et précision', 'Budgets, AdamW and precision')}</summary>
    <div className="mt-3 grid gap-3 sm:grid-cols-2">
      {fields.map(([key, label]) => <label key={key} className="text-xs text-slate-400">{label}<input aria-label={label} aria-describedby={`${id}-${key}`} type="number" step={key === 'min_lr_ratio' ? 'any' : '1'} value={String(training[key] ?? '')} onChange={event => set(key, number(event.target.value))} className={field}/><span id={`${id}-${key}`} className={hint}>{help[key]}</span></label>)}
      <label className="text-xs text-slate-400">{t('Programme du taux (facultatif)', 'Learning rate schedule (optional)')}<select aria-label={t('Programme du taux', 'Learning rate schedule')} aria-describedby={`${id}-schedule`} value={training.lr_schedule ?? ''} onChange={event => set('lr_schedule', event.target.value)} className={field}><option value="">{t('Non renseigné', 'Not specified')}</option>{[['constant',t('Constant','Constant')],['linear',t('Linéaire','Linear')],['cosine',t('Cosinus','Cosine')]].map(([value,label]) => <option key={value} value={value}>{label}</option>)}</select><span id={`${id}-schedule`} className={hint}>{t('Constant garde le taux après le warmup ; linéaire ou cosinus le réduit vers le ratio final. L’horizon vient du budget de mises à jour ou du nombre d’époques et reste celui du checkpoint en reprise.','Constant retains the rate after warmup; linear or cosine reduces it toward the final ratio. The horizon comes from the update budget or epoch count and is retained from the checkpoint when resuming.')}</span></label>
      <label className="text-xs text-slate-400">{t('Précision d’entraînement (facultative)', 'Training precision (optional)')}<select aria-label={t('Précision d’entraînement', 'Training precision')} aria-describedby={`${id}-precision`} value={training.precision ?? ''} onChange={event => set('precision', event.target.value)} className={field}><option value="">{t('Non renseignée', 'Not specified')}</option>{['float32', 'bfloat16', 'float16'].map(value => <option key={value}>{value}</option>)}</select><span id={`${id}-precision`} className={hint}>{t('Float32 fournit une référence. Bfloat16/float16 utilisent une précision mixte pour les opérations compatibles, sans convertir tous les états en 16 bits. Float16 d’entraînement demande CUDA ; bfloat16 dépend des opérations et du périphérique disponibles.','Float32 provides a reference. Bfloat16/float16 use mixed precision for supported operations without converting all states to 16 bits. Float16 training requires CUDA; bfloat16 depends on available operations and device support.')}</span></label>
      {[0, 1].map(index => <label key={index} className="text-xs text-slate-400">{`Adam / AdamW β${index + 1} (${t('facultatif', 'optional')})`}<input aria-label={`Adam beta ${index + 1}`} type="number" step="any" value={String(training.betas?.[index] ?? '')} onChange={event => { const betas = [...(training.betas || ['', ''])]; betas[index] = number(event.target.value); if (betas.every(value => value === '')) set('betas', ''); else set('betas', betas) }} className={field}/></label>)}
    </div>
    <p className="mt-3 text-xs text-slate-400">{t('Un batch est un microbatch. L’accumulation regroupe plusieurs microbatches avant une mise à jour de l’optimiseur. Le budget de tokens compte les cibles actives de la perte ; les tokens de remplissage sont exclus. Les intervalles et le warmup comptent les mises à jour.', 'A batch is one microbatch. Accumulation groups microbatches before an optimizer update. The token budget counts active loss targets, excluding padding. Intervals and warmup count updates.')}</p>
    <p className="mt-2 text-xs text-slate-500">{t('Un champ vide laisse le réglage absent de la demande. Les limites de précision du périphérique apparaissent dans le résultat ou l’erreur du calcul.', 'An empty field leaves that setting absent from the request. Device precision limitations appear in the computation result or error.')}</p>
  </details>
}

export function CorpusControls({ task, onChange, t }: { task: Record<string, any>; onChange: (task: Record<string, any>) => void; t: Translate }) {
  const id = useId()
  const [text, setText] = useState('')
  const [split, setSplit] = useState('auto')
  const [metadata, setMetadata] = useState<Record<string, string>>({})
  const [sourceName, setSourceName] = useState('')
  const [message, setMessage] = useState('')
  const documents: (string | Record<string, any>)[] = task.documents || []
  const corpus = task.corpus || {}
  const [languagesText,setLanguagesText] = useState((corpus.languages || []).join(', '))
  const languageKey=JSON.stringify(corpus.languages||[])
  useEffect(()=>setLanguagesText((corpus.languages||[]).join(', ')),[languageKey])
  const metadataHelp:Record<string,string> = {
    source:t('Origine ou collection à retrouver dans le rapport. Employer le même nom pour les documents d’une même source.','Origin or collection to locate in the report. Use the same name for documents from one source.'),
    language:t('Langue déclarée, par exemple fr ou en. Elle n’est pas détectée automatiquement ; les filtres utilisent ce libellé.','Declared language, for example fr or en. It is not detected automatically; filters use this label.'),
    license:t('Licence connue du document. Ce champ conserve une information de provenance ; il ne vérifie pas les droits d’utilisation.','Known document license. This field retains provenance information; it does not verify usage rights.'),
    weight:t('Poids positif des exemples issus de ce document. Un poids de 2 les rend deux fois plus probables qu’un poids de 1 au sein de la même source.','Positive weight of examples from this document. Weight 2 makes them twice as likely as weight 1 within the same source.'),
  }
  const setCorpus = (key: string, value: unknown) => {
    const next = { ...corpus }
    if (value === '' || value === undefined) delete next[key]
    else next[key] = value
    const updated = { ...task }
    if (!Object.keys(next).length) delete updated.corpus
    else updated.corpus = next
    onChange(updated)
  }
  return <div className="mt-4 space-y-3">
    <label className="block text-xs text-slate-400">{t('Ajouter un document', 'Add a document')}<textarea aria-label={t('Nouveau document', 'New document')} value={text} onChange={event => setText(event.target.value)} rows={4} className={field}/></label>
    <div className="grid gap-3 sm:grid-cols-2">
      {['source', 'language', 'license', 'weight'].map(key => {
        const label = ({source:t('Source du document', 'Document source'),language:t('Langue du document', 'Document language'),license:t('Licence du document', 'Document license'),weight:t('Poids du document (facultatif)', 'Document weight (optional)')} as Record<string,string>)[key]
        return <label key={key} className="text-xs text-slate-400">{label}<input aria-label={label} aria-describedby={`${id}-${key}`} type={key === 'weight' ? 'number' : 'text'} step={key === 'weight' ? 'any' : undefined} value={metadata[key] ?? ''} onChange={event => setMetadata(previous => ({...previous,[key]:event.target.value}))} className={field}/><span id={`${id}-${key}`} className={hint}>{metadataHelp[key]}</span></label>
      })}
    </div>
    <div className="flex flex-wrap gap-2"><select aria-label={t('Groupe du document', 'Document split')} value={split} onChange={event => setSplit(event.target.value)} className={`${field} w-auto`}><option value="auto">{t('Découpage par la graine', 'Split using seed')}</option><option value="train">{t('Entraînement', 'Training')}</option><option value="validation">Validation</option><option value="test">Test</option></select><button className={button} onClick={() => {
      if (!text.trim()) { setMessage(t('Saisir un document avant de l’ajouter.', 'Enter a document before adding it.')); return }
      onChange({...task, documents:[...documents, {text, ...(split === 'auto' ? {} : {split}), ...Object.fromEntries(Object.entries(metadata).filter(([,value]) => value !== '').map(([key,value]) => [key,key === 'weight' ? Number(value) : value]))}]})
      setText(''); setMessage('')
    }}>{t('Ajouter au corpus', 'Add to corpus')}</button></div>
    {message && <p role="alert" className="text-xs text-rose-200">{message}</p>}
    <ul className="max-h-52 space-y-1 overflow-auto">{documents.map((document,index) => {
      const item = typeof document === 'string' ? {text:document} : document
      const splitLabel=item.split==='train'?t('Entraînement','Training'):item.split==='validation'?'Validation':item.split==='test'?'Test':item.split||t('par la graine','using seed')
      const metadataLabels:Record<string,string>={source:t('source','source'),language:t('langue','language'),license:t('licence','license'),weight:t('poids','weight')}
      return <li key={index} className="flex items-start gap-2 rounded bg-slate-950 p-2 text-xs"><span className="min-w-0 flex-1 whitespace-pre-wrap">{item.text.slice(0,160)} · {splitLabel}<span className="mt-1 block text-slate-400">{['source','language','license','weight'].filter(key => item[key] !== undefined).map(key => `${metadataLabels[key]}: ${item[key]}`).join(' · ')}</span></span><button aria-label={`${t('Retirer document', 'Remove document')} ${index+1}`} onClick={() => onChange({...task,documents:documents.filter((_,i) => i !== index)})}>×</button></li>
    })}</ul>
    <details className="rounded-xl border border-slate-800 p-3"><summary className="cursor-pointer text-sm text-cyan-200">{t('Préparer et mélanger le corpus', 'Prepare and mix the corpus')}</summary><div className="mt-3 grid gap-3 sm:grid-cols-2">
      <label className="text-xs text-slate-400">{t('Déduplication', 'Deduplication')}<select aria-label={t('Déduplication', 'Deduplication')} value={corpus.deduplicate === undefined ? '' : String(corpus.deduplicate)} onChange={event => setCorpus('deduplicate',event.target.value === '' ? '' : event.target.value === 'true')} className={field}><option value="">{t('Non renseignée', 'Not specified')}</option><option value="false">{t('Conserver les doublons', 'Keep duplicates')}</option><option value="true">{t('Retirer les doublons', 'Remove duplicates')}</option></select></label>
      <label className="text-xs text-slate-400">{t('Critère de doublon', 'Duplicate criterion')}<select aria-label={t('Critère de doublon', 'Duplicate criterion')} value={corpus.deduplication || ''} onChange={event => setCorpus('deduplication',event.target.value)} className={field}><option value="">{t('Non renseigné', 'Not specified')}</option><option value="exact">{t('Texte exact', 'Exact text')}</option><option value="normalized">{t('Texte normalisé', 'Normalized text')}</option></select></label>
      {[['min_characters',t('Longueur minimale (caractères)', 'Minimum length (characters)')],['max_characters',t('Longueur maximale (caractères)', 'Maximum length (characters)')]].map(([key,label]) => <label key={key} className="text-xs text-slate-400">{label}<input type="number" aria-label={label} value={String(corpus[key] ?? '')} onChange={event => setCorpus(key,number(event.target.value))} className={field}/></label>)}
      <label className="text-xs text-slate-400">{t('Langues retenues (séparées par des virgules)', 'Included languages (comma separated)')}<input aria-label={t('Langues retenues', 'Included languages')} value={languagesText} onChange={event => {setLanguagesText(event.target.value);setCorpus('languages',event.target.value.trim() ? event.target.value.split(',').map(value => value.trim()).filter(Boolean) : '')}} className={field}/><span className={hint}>{t('Employer les libellés déclarés dans les documents, par exemple fr, en. Le filtre ne détecte pas la langue du texte.','Use document language labels, for example fr, en. The filter does not detect the text’s language.')}</span></label>
      <label className="text-xs text-slate-400">{t('Construction des exemples', 'Example construction')}<select aria-label={t('Construction des exemples', 'Example construction')} className={field} value={task.example_mode ?? ''} onChange={event => {const next={...task};if(event.target.value==='')delete next.example_mode;else next.example_mode=event.target.value;onChange(next)}}><option value="">{t('Non renseignée', 'Not specified')}</option><option value="prefix">{t('Préfixes avec remplissage gauche', 'Prefixes with left padding')}</option><option value="blocks">{t('Blocs sans chevauchement', 'Nonoverlapping blocks')}</option></select></label>
    </div><div className="mt-3 space-y-2"><p className="text-xs text-slate-400">{t('Poids de mélange par source', 'Mixture weight by source')}</p>{Array.from(new Set([...Object.keys(corpus.source_weights||{}),...documents.flatMap(document => typeof document !== 'string' && document.source ? [String(document.source)] : [])])).map(source => <label key={source} className="flex items-center gap-3 text-xs text-slate-400"><span className="min-w-24">{source}</span><input aria-label={`${t('Poids de source', 'Source weight')} ${source}`} type="number" step="any" className={field} value={String(corpus.source_weights?.[source] ?? '')} onChange={event => {const weights = {...corpus.source_weights};if(event.target.value === '')delete weights[source];else weights[source]=Number(event.target.value);setCorpus('source_weights',Object.keys(weights).length ? weights : '')}}/></label>)}<div className="flex flex-wrap items-end gap-2"><label className="flex-1 text-xs text-slate-400">{t('Nom de source à pondérer','Source name to weight')}<input aria-label={t('Nom de source à pondérer','Source name to weight')} value={sourceName} onChange={event=>setSourceName(event.target.value)} className={field}/></label><button className={button} disabled={!sourceName.trim()} onClick={()=>{setCorpus('source_weights',{...corpus.source_weights,[sourceName.trim()]:''});setSourceName('')}}>{t('Ajouter la source','Add source')}</button></div><p className="text-xs text-slate-500">{t('Renseigner un poids positif pour chaque source d’entraînement retenue, avec les noms affichés dans l’aperçu. Une pondération incomplète produit une erreur.','Enter a positive weight for every retained training source, using the names shown in preview. An incomplete weighting produces an error.')}</p></div><p className="mt-3 text-xs text-slate-500">{t('Les métadonnées sont celles du corpus fourni. L’aperçu calcule les doublons et les distributions ; il ne vérifie pas les droits de licence. Seuls les filtres choisis sont appliqués. La pondération concerne l’entraînement. Les blocs gardent les frontières des documents et utilisent des scores de sortie séquentiels.','Metadata comes from the supplied corpus. Preview computes duplicates and distributions; it does not verify license rights. Only selected filters are applied. Weighting concerns training. Blocks retain document boundaries and use sequential output scores.')}</p></details>
    <p className="text-xs text-slate-500">{t('Les documents restent dans le projet et l’historique local. L’export du modèle conserve le tokenizer et la provenance ; le vocabulaire appris peut contenir des fragments de texte. Vérifier ces éléments avant le partage.', 'Documents remain in the project and local history. Model export retains the tokenizer and provenance; learned vocabulary can contain text fragments. Check these elements before sharing.')}</p>
  </div>
}
