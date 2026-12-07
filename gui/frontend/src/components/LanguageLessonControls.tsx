import { useState } from 'react'
import type { Locale } from '../content/curriculum'
import { TechniqueOptions } from './ChapterTeaching'
import type { LanguageGraph } from '../services/education'

const control = 'mt-1 block w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-sm text-slate-100 disabled:opacity-50'
const button = 'rounded-lg border border-cyan-800 bg-cyan-950 px-3 py-2 text-sm text-slate-100 disabled:opacity-40'
const panel = 'rounded-xl border border-slate-800 bg-slate-900/40 p-3'
const number = (value: string) => value === '' ? '' : Number(value)
type Values = Record<string, unknown>

export function LanguageLessonData({ chapterId, task, locale, onChange, part }: { chapterId: string; task: Values; locale: Locale; onChange: (task: Values) => void; part?: 'corpus'|'tokenizer' }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const chapter = Number(chapterId)
  const tokenizer = (task.tokenizer || {}) as Values
  const documents = Array.isArray(task.documents) ? task.documents as (string | Record<string, any>)[] : []
  const [document, setDocument] = useState('')
  const [split, setSplit] = useState('train')
  const [documentPage,setDocumentPage]=useState(0)
  const page=Math.min(documentPage,Math.max(0,Math.ceil(documents.length/6)-1))
  const offset=page*6
  const set = (key: string, value: unknown) => onChange({ ...task, [key]: value })
  const setTokenizer = (key: string, value: unknown) => set('tokenizer', { ...tokenizer, [key]: value })
  const corpus = (task.corpus || {}) as Values
  if(![5,6,7,8,9,12,34,37].includes(chapter))return <section className={panel}><p className="text-xs text-slate-300">{task.dataset==='names'?t('Noms fictifs','Fictional names'):task.dataset==='sentences'?t('Petites phrases','Short sentences'):t('Documents repris','Reused documents')} · {t('contexte','context')} {String(task.context_length??'—')} · {tokenizer.type==='character'?t('caractères','characters'):tokenizer.type==='byte'?t('octets','bytes'):String(tokenizer.type||'—')}</p></section>
  return <section className={panel}>
    <div className="grid grid-cols-2 items-start gap-3">
      {part!=='tokenizer'&&<label className="text-xs text-slate-300">{t('Textes d’apprentissage', 'Training texts')}<select aria-label={t('Textes d’apprentissage', 'Training texts')} value={String(task.dataset || '')} onChange={event => set('dataset', event.target.value)} className={control}>
        <option value="">{t('Choisir les textes…', 'Choose the texts…')}</option><option value="names">{t('Noms fictifs', 'Fictional names')}</option><option value="sentences">{t('Petites phrases', 'Short sentences')}</option>{(chapter === 12 || task.dataset === 'custom_text') && <option value="custom_text">{t('Documents ajoutés', 'Added documents')}</option>}
      </select></label>}
      {(chapter <= 9 && chapter !== 7 || [12,34,37].includes(chapter)) && <label className="text-xs text-slate-300">{t('Longueur du contexte', 'Context length')}<input aria-label={t('Longueur du contexte', 'Context length')} type="number" min="1" step="1" value={String(task.context_length ?? '')} onChange={event => set('context_length', number(event.target.value))} className={control}/><span className="mt-1 block text-slate-400">{t('Nombre de tokens lus pour une prédiction.', 'Number of tokens read for a prediction.')}</span></label>}
      {[7,37].includes(chapter) && part!=='corpus' && <>
        <label className="text-xs text-slate-300">{t('Découpage du texte', 'Text tokenization')}<select aria-label={t('Type de tokenizer', 'Tokenizer type')} value={String(tokenizer.type || '')} onChange={event => setTokenizer('type', event.target.value)} className={control}><option value="">{t('Choisir…', 'Choose…')}</option><option value="character">{t('Caractères', 'Characters')}</option><option value="byte">{t('Octets UTF-8', 'UTF-8 bytes')}</option><option value="bpe">BPE</option></select></label>
        {chapter === 7 && tokenizer.type === 'bpe' && <><label className="text-xs text-slate-300">{t('Taille cible du vocabulaire', 'Target vocabulary size')}<input aria-label={t('Taille cible BPE', 'BPE target size')} type="number" min="260" step="1" value={String(tokenizer.vocab_size ?? '')} onChange={event => setTokenizer('vocab_size', number(event.target.value))} className={control}/></label><label className="text-xs text-slate-300">{t('Fréquence minimale d’une paire', 'Minimum pair frequency')}<input aria-label={t('Fréquence minimale BPE', 'BPE minimum frequency')} type="number" min="1" step="1" value={String(tokenizer.min_frequency ?? '')} onChange={event => setTokenizer('min_frequency', number(event.target.value))} className={control}/></label></>}
      </>}
    </div>
    {chapter === 5 && part !== 'tokenizer' && <div className="mt-3 space-y-2 text-xs leading-relaxed text-slate-400">
      <div className="grid grid-cols-2 gap-3">
        <p><strong className="text-slate-200">{t('Noms fictifs', 'Fictional names')}</strong>{t(' — « ala », « alan », « alara »… Des noms courts inventés avec des débuts et des fins récurrents. À choisir pour un premier essai : observer quelles lettres peuvent suivre et quand un nom se termine.', ' — “ala”, “alan”, “alara”… Short invented names with recurring beginnings and endings. Choose these for a first experiment: observe which letters can come next and when a name ends.')}</p>
        <p><strong className="text-slate-200">{t('Petites phrases', 'Short sentences')}</strong>{t(' — « Ada finds a red book. », « Ada trouve une clé rouge. »… Des phrases artificielles en anglais et en français, avec des personnes, actions, couleurs et objets qui varient. À choisir pour explorer les suites de mots, les espaces et la ponctuation.', ' — “Ada finds a red book.”, “Ada trouve une clé rouge.”… Artificial English and French sentences with varying people, actions, colours and objects. Choose these to explore word sequences, spaces and punctuation.')}</p>
      </div>
      <p>{t('Ici, un token correspond à un caractère. Un contexte court couvre souvent un nom entier, mais seulement un fragment de phrase ; l’allonger permet de lire davantage de caractères pour chaque prédiction. Le modèle apprend à poursuivre les motifs de ces textes.', 'Here, one token is one character. A short context often covers a whole name, but only a sentence fragment; increasing it lets the network read more characters for each prediction. The model learns to continue the patterns in these texts.')}</p>
    </div>}
    {[7,37].includes(chapter)&&part!=='corpus'&&<TechniqueOptions chapterId="07" optionKeys={chapter===7?['tokenizer:character','tokenizer:byte','tokenizer:bpe']:[`tokenizer:${String(tokenizer.type||'byte')}`]} locale={locale}/>}
    {chapter === 12 ? <div className="mt-3 space-y-3">
      <label className="block text-xs text-slate-300">{t('Construction des exemples', 'Example construction')}<select aria-label={t('Construction des exemples', 'Example construction')} value={String(task.example_mode || 'prefix')} onChange={event => set('example_mode', event.target.value)} className={control}><option value="prefix">{t('Débuts de texte (préfixes) : un contexte avant chaque token', 'Text prefixes: one context before each token')}</option><option value="blocks">{t('Blocs successifs dans chaque document', 'Successive blocks within each document')}</option></select></label>
      <TechniqueOptions chapterId={chapterId} optionKeys={['examples:prefix','examples:blocks']} locale={locale}/>
      <label className="block text-xs text-slate-300">{t('Document à ajouter', 'Document to add')}<textarea aria-label={t('Document à ajouter', 'Document to add')} rows={3} value={document} onChange={event => setDocument(event.target.value)} className={control}/></label>
      <div className="flex items-end gap-3"><label className="flex-1 text-xs text-slate-300">{t('Groupe', 'Split')}<select aria-label={t('Groupe du document', 'Document split')} value={split} onChange={event => setSplit(event.target.value)} className={control}><option value="train">{t('Entraînement', 'Training')}</option><option value="validation">Validation</option><option value="test">Test</option></select></label><button className={button} disabled={!document.trim()} onClick={() => { set('documents', [...documents, { text: document, split }]); setDocument('') }}>{t('Ajouter le document', 'Add document')}</button></div>
      <ul className="space-y-2">{documents.slice(offset,offset+6).map((item, position) => {const index=offset+position;return <li key={index} className="flex items-start gap-2 rounded bg-slate-950 px-2 py-1 text-xs text-slate-300"><p className="min-w-0 flex-1 whitespace-pre-wrap">{typeof item === 'string' ? item.slice(0, 180) : `${String(item.text || '').slice(0, 180)} · ${item.split || t('répartition automatique', 'automatic split')}`}</p><button aria-label={`${t('Retirer le document', 'Remove document')} ${index + 1}`} onClick={() => set('documents', documents.filter((_, position) => position !== index))}>×</button></li>})}</ul>{documents.length>6&&<div className="flex items-center gap-3 text-xs text-slate-400"><button className={button} disabled={page===0} onClick={()=>setDocumentPage(page-1)}>←</button><span>{offset+1}–{Math.min(offset+6,documents.length)} / {documents.length}</span><button className={button} disabled={offset+6>=documents.length} onClick={()=>setDocumentPage(page+1)}>→</button></div>}
      <label className="flex items-center gap-2 text-xs text-slate-300"><input type="checkbox" checked={corpus.deduplicate === true} onChange={event => set('corpus', { ...corpus, deduplicate: event.target.checked })}/>{t('Retirer les doublons', 'Remove duplicates')}</label><TechniqueOptions chapterId={chapterId} optionKeys={['corpus:deduplicate']} locale={locale}/>
      <div className="grid grid-cols-2 gap-3">{[['train_fraction', t('Fraction entraînement', 'Training fraction')], ['validation_fraction', t('Fraction validation', 'Validation fraction')]].map(([key, label]) => <label key={key} className="text-xs text-slate-300">{label}<input aria-label={label} type="number" min="0" max="1" step="any" value={String(task[key] ?? '')} onChange={event => set(key, number(event.target.value))} className={control}/></label>)}</div>
      <p className="text-xs text-slate-400">{t('Le vocabulaire est appris sur les documents d’entraînement. Les exemples restent dans les frontières de leur document.', 'Vocabulary is fitted on training documents. Examples remain within their document boundaries.')}</p>
    </div> : part!=='corpus'&&<p className="mt-2 text-xs text-slate-400">{t('Le vocabulaire et les exemples sont préparés à partir des textes d’entraînement.', 'Vocabulary and examples are prepared from training texts.')}</p>}
  </section>
}

export function LanguageLessonTraining({ chapterId, training, graph, locale, busy, running, onChange, onStart, onStop }: { chapterId: string; training: Values; graph?: LanguageGraph; locale: Locale; busy: boolean; running: boolean; onChange: (training: Values) => void; onStart: () => void; onStop: () => void }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const chapter = Number(chapterId), disabled = busy || running
  const set = (key: string, value: unknown) => {
    const next = { ...training, [key]: value }
    if (value === '' && ['max_steps', 'max_tokens', 'accumulation_steps', 'warmup_steps', 'min_lr_ratio', 'checkpoint_interval', 'gradient_clip'].includes(key)) delete next[key]
    onChange(next)
  }
  const numeric = (key: string, label: string, hint?: string, integer = false) => <label key={key} className="text-xs text-slate-300">{label}<input aria-label={label} type="number" step={integer ? '1' : 'any'} value={String(training[key] ?? '')} disabled={disabled} onChange={event => set(key, number(event.target.value))} className={control}/>{hint && <span className="mt-1 block text-slate-400">{hint}</span>}</label>
  const techniqueKeys = chapter===11?['initialization:default','initialization:xavier','initialization:kaiming','training:gradient_clip']
    : chapter===13?[`schedule:${String(training.lr_schedule||'constant')}`,'budget:accumulation',`precision:${String(training.precision||'float32')}`]
    : chapter===31?['optimizer:adamw','optimizer:muon']
    : chapter===39?['stage:lora','stage:qlora']
    : chapter===40?['dpo_beta']
    : chapter===41?['grpo_group_size','grpo_temperature','grpo_kl_beta']
    : chapter===42?['distillation_temperature','distillation_alpha']:[]
  return <section className={panel}>
    <div className="grid grid-cols-2 items-start gap-3">
      {numeric('epochs', t('Époques', 'Epochs'), t('Passages sur les exemples. Exemple : 3.', 'Passes through the examples. Example: 3.'), true)}
      {numeric('batch_size', t('Taille de batch', 'Batch size'), t('Exemples traités ensemble. Exemple : 16.', 'Examples processed together. Example: 16.'), true)}
      {numeric('learning_rate', t('Taux d’apprentissage', 'Learning rate'), t('Taille des corrections des poids. Exemple : 0,003.', 'Size of weight updates. Example: 0.003.'))}
      <label className="text-xs text-slate-300">{t('Périphérique', 'Device')}<select aria-label={t('Périphérique langage', 'Language device')} value={String(training.device || '')} disabled={disabled} onChange={event => set('device', event.target.value)} className={control}><option value="">{t('Choisir…', 'Choose…')}</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option></select></label>
      {chapter === 11 && <>{numeric('gradient_clip', t('Norme maximale du gradient', 'Maximum gradient norm'), t('Exemple : 1 pour limiter une correction trop grande.', 'Example: 1 to limit an excessively large update.'))}<label className="text-xs text-slate-300">{t('Initialisation', 'Initialization')}<select aria-label={t('Initialisation', 'Initialization')} value={String(training.initialization || 'default')} disabled={disabled} onChange={event => set('initialization', event.target.value)} className={control}><option value="default">{t('Standard', 'Standard')}</option><option value="xavier">Xavier</option><option value="kaiming">Kaiming</option></select></label></>}
      {chapter === 13 && <>
        {numeric('max_steps', t('Budget de mises à jour', 'Update budget'), undefined, true)}
        {numeric('max_tokens', t('Budget de tokens', 'Token budget'), undefined, true)}
        {numeric('accumulation_steps', t('Batchs par mise à jour', 'Batches per update'), undefined, true)}
        <label className="text-xs text-slate-300">{t('Précision des calculs', 'Compute precision')}<select aria-label={t('Précision des calculs', 'Compute precision')} value={String(training.precision || 'float32')} disabled={disabled} onChange={event => set('precision', event.target.value)} className={control}><option value="float32">Float32</option><option value="bfloat16">BFloat16</option><option value="float16" disabled={training.device === 'cpu'}>Float16 · GPU</option></select></label>
        {numeric('warmup_steps', t('Montée progressive du taux (mises à jour)', 'Gradual rate increase (updates)'), undefined, true)}
        <label className="text-xs text-slate-300">{t('Évolution du taux', 'Learning rate schedule')}<select aria-label={t('Programme du taux', 'Learning rate schedule')} value={String(training.lr_schedule || 'constant')} disabled={disabled} onChange={event => set('lr_schedule', event.target.value)} className={control}><option value="constant">{t('Constant', 'Constant')}</option><option value="linear">{t('Décroissance linéaire', 'Linear decay')}</option><option value="cosine">{t('Décroissance cosinus', 'Cosine decay')}</option></select></label>
        {numeric('min_lr_ratio', t('Fraction finale du taux', 'Final learning rate fraction'))}
        {numeric('checkpoint_interval', t('Mises à jour entre sauvegardes', 'Updates between checkpoints'), undefined, true)}
      </>}
      {chapter === 31 && <><label className="text-xs text-slate-300">{t('Optimiseur', 'Optimizer')}<select aria-label={t('Optimiseur langage', 'Language optimizer')} value={String(training.optimizer || '')} disabled={disabled} onChange={event => set('optimizer', event.target.value)} className={control}><option value="adamw">AdamW</option><option value="muon">Muon</option></select></label>{training.optimizer === 'muon' && numeric('muon_momentum', t('Momentum de Muon', 'Muon momentum'))}</>}
      {chapter === 39 && <><label className="text-xs text-slate-300">{t('Adaptation', 'Adaptation')}<select aria-label={t('Type d’adaptateur', 'Adapter type')} value={String(training.stage || 'lora')} disabled={disabled} onChange={event => set('stage', event.target.value)} className={control}><option value="lora">LoRA</option><option value="qlora">QLoRA · 4 bits</option></select></label>{numeric('lora_rank', t('Rang des petites matrices', 'Small matrix rank'), undefined, true)}</>}
      {chapter === 40 && numeric('dpo_beta', t('Intensité de la préférence', 'Preference strength'))}
      {chapter === 41 && <>{numeric('grpo_group_size', t('Réponses par groupe', 'Responses per group'), undefined, true)}{numeric('grpo_max_new_tokens', t('Tokens par réponse', 'Tokens per answer'), undefined, true)}{numeric('grpo_temperature', t('Température des réponses', 'Response temperature'))}{numeric('grpo_kl_beta', t('Pénalité de divergence', 'Divergence penalty'))}</>}
      {chapter === 42 && <>{numeric('distillation_temperature', t('Température de distillation', 'Distillation temperature'))}{numeric('distillation_alpha', t('Part de distillation', 'Distillation share'))}</>}
    </div>
    {chapter === 39 && graph && <fieldset className="mt-3"><legend className="text-xs text-cyan-200">{t('Projections à adapter', 'Projections to adapt')}</legend><div className="mt-2 flex flex-wrap gap-x-4 gap-y-2">{graph.nodes.filter(node => node.kind === 'linear').map((node, index) => <label key={node.id} className="flex items-center gap-2 text-xs text-slate-300"><input type="checkbox" disabled={disabled} checked={Array.isArray(training.lora_targets) && training.lora_targets.includes(node.id)} onChange={event => { const targets = Array.isArray(training.lora_targets) ? training.lora_targets : []; set('lora_targets', event.target.checked ? [...targets, node.id] : targets.filter(id => id !== node.id)) }}/>{t('Projection', 'Projection')} {index + 1} · {String(node.params.in_features ?? '?')} → {String(node.params.out_features ?? '?')}</label>)}</div></fieldset>}
    <TechniqueOptions chapterId={chapterId} optionKeys={techniqueKeys} locale={locale} compact/>
    <button className={`${button} mt-3`} disabled={busy} onClick={running ? onStop : onStart}>{running ? t('Arrêter', 'Stop') : t('Entraîner', 'Train')}</button>
  </section>
}

export function LanguageLessonGeneration({ chapterId, prompt, options, locale, busy, ready, onPrompt, onOptions, onGenerate, onInspect }: { chapterId: string; prompt: string; options: Record<string, string>; locale: Locale; busy: boolean; ready: boolean; onPrompt: (prompt: string) => void; onOptions: (options: Record<string, string>) => void; onGenerate: () => void; onInspect: () => void }) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const chapter = Number(chapterId)
  const inspect = chapter === 6 || chapter >= 8 && chapter <= 18 || chapter >= 21 && chapter <= 32
  const set = (key: string, value: string) => onOptions({ ...options, [key]: value })
  return <section className={panel}>
    <label className="block text-xs text-slate-300">{chapter >= 38 ? t('Question', 'Question') : t('Texte à observer', 'Text to inspect')}<textarea aria-label={chapter >= 38 ? t('Question', 'Question') : t('Début du texte', 'Prompt')} rows={2} value={prompt} onChange={event => onPrompt(event.target.value)} className={control}/></label>
    {!inspect && <div className="mt-3 flex items-end gap-3"><label className="max-w-40 text-xs text-slate-300">{t('Tokens à générer', 'Tokens to generate')}<input aria-label={t('Nouveaux tokens', 'New tokens')} type="number" min="1" step="1" value={options.max_new_tokens ?? ''} onChange={event => set('max_new_tokens', event.target.value)} className={control}/></label>{chapter === 5 && <label className="max-w-40 text-xs text-slate-300">{t('Température', 'Temperature')}<input aria-label={t('Température', 'Temperature')} type="number" min="0" step="any" value={options.temperature ?? ''} onChange={event => set('temperature', event.target.value)} className={control}/></label>}</div>}
    {(chapter === 13 || chapter >= 38 && chapter <= 42) && <label className="mt-3 block max-w-64 text-xs text-slate-300">{t('État du modèle', 'Model state')}<select aria-label={t('État du modèle', 'Model state')} value={options.checkpoint || 'final'} onChange={event => set('checkpoint', event.target.value)} className={control}><option value="initial">{chapter === 13 ? t('Avant entraînement', 'Before training') : t('Avant adaptation', 'Before adaptation')}</option><option value="final">{chapter === 13 ? t('Après entraînement', 'After training') : t('Après adaptation', 'After adaptation')}</option></select></label>}
    {chapter===5&&<TechniqueOptions chapterId={chapterId} optionKeys={['sampling:greedy','sampling:temperature']} locale={locale}/>}
    <button className={`${button} mt-3`} disabled={busy || !ready} onClick={inspect ? onInspect : onGenerate}>{inspect ? t('Observer le calcul', 'Inspect computation') : t('Générer', 'Generate')}</button>
    {!ready && <p className="mt-2 text-xs text-slate-400">{t('Choisir un modèle entraîné pour poursuivre.', 'Choose a trained model to continue.')}</p>}
  </section>
}
