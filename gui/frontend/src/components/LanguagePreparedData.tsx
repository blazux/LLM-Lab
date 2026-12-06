import { useMemo, useState } from 'react'
import type { Locale } from '../content/curriculum'
import { TokenStrip } from './LanguageObservations'
import ObservationGuide from './ChapterTeaching'

interface Props { data?: Record<string, any>; chapterId: string; locale: Locale }
const bounded = (value: unknown): any[] => Array.isArray(value) ? value.slice(0, 32) : []

/** Replays recorded BPE rules on the inspected text; it never learns new rules. */
function replayMerge(text: string, rules: Record<string, any>[], index: number) {
  let ids = [...new TextEncoder().encode(text)].map(byte => byte + 4)
  let before = ids
  for (const [step, rule] of rules.slice(0, index + 1).entries()) {
    if (![rule.left, rule.right, rule.id].every(Number.isInteger)) return undefined
    before = ids
    const next: number[] = []
    for (let cursor = 0; cursor < ids.length; cursor++) {
      if (ids[cursor] === rule.left && ids[cursor + 1] === rule.right) { next.push(rule.id); cursor++ }
      else next.push(ids[cursor])
    }
    ids = next
    if (step === index) return { before, after: ids }
  }
}

export default function LanguagePreparedData({ data, chapterId, locale }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const chapter = Number(chapterId)
  const prepared = data?.preview || data || {}
  const inspection = prepared.tokenizer_inspection || prepared.inspection || prepared.tokenizer || {}
  const tokenizer = prepared.tokenizer_state || inspection
  const merges: Record<string, any>[] = Array.isArray(inspection.build_trace) ? inspection.build_trace : []
  const [mergeIndex, setMergeIndex] = useState(0)
  const selected = Math.max(0, Math.min(mergeIndex, merges.length - 1))
  const merge = merges[selected]
  const replay = useMemo(() => inspection.type === 'bpe' && typeof inspection.text === 'string' && merges.length ? replayMerge(inspection.text, merges, selected) : undefined, [inspection.text, inspection.type, merges, selected])
  const vocabulary: any[] = inspection.vocabulary || tokenizer.vocab || []
  const pieces = (ids: number[]) => ids.map(id => typeof vocabulary[id] === 'string' ? vocabulary[id] : vocabulary[id]?.piece ?? String(id))
  const examples: Record<string, any>[] = prepared.examples || prepared.samples || []
  const example = examples.find(row => (row.input_ids || row.inputs || []).filter((id: number) => id > 0).length >= 3) || examples[0]
  const inputIds: number[] = example?.input_ids || example?.inputs || []
  const targets: number[] = example?.target_ids || example?.targets || []
  const targetPieces: string[] = example?.target_tokens || example?.target_pieces || []
  const lastTarget = targets.reduce((last, value, index) => value >= 0 ? index : last, -1)
  const stats = prepared.corpus_analysis || {}, report = prepared.preparation_report || {}
  const retainedStats = report.after_preparation || {}
  const label = (name: string) => name === 'train' ? t('Entraînement', 'Training') : name === 'validation' ? 'Validation' : 'Test'
  const strip = (ids: number[], tokens: string[], title: string, active?: boolean[]) => <TokenStrip ids={bounded(ids)} pieces={bounded(tokens)} active={active ? bounded(active) : undefined} label={`${title}${ids.length > 32 ? t(' · 32 premiers tokens', ' · first 32 tokens') : ''}`}/>
  if (!data) return null
  return <section className="mt-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
    <p className="text-xs text-slate-300">{t('Vocabulaire', 'Vocabulary')} : <strong className="text-cyan-100">{prepared.vocab_size ?? inspection.vocab_size ?? '—'}</strong> · {t('Contexte', 'Context')} : <strong className="text-cyan-100">{prepared.context_length ?? '—'}</strong></p>
    {chapter === 7 && <div className="mt-3 space-y-3">
      {typeof inspection.text === 'string' && <p className="whitespace-pre-wrap rounded bg-slate-900 p-2 text-sm"><span className="mr-2 text-xs text-slate-400">{t('Texte', 'Text')}</span>{inspection.text}</p>}
      {replay ? <>
        <label className="block text-xs text-slate-300">{t('Fusion BPE enregistrée', 'Recorded BPE merge')} {selected + 1} / {merges.length}<input aria-label={t('Fusion BPE enregistrée', 'Recorded BPE merge')} className="mt-2 block w-full accent-cyan-400" type="range" min="0" max={merges.length - 1} step="1" value={selected} onChange={event => setMergeIndex(Number(event.target.value))}/></label>
        <p className="font-mono text-sm text-cyan-100">{merge.left_piece} + {merge.right_piece} → {merge.piece}</p>
        <div className="grid grid-cols-2 gap-3">{strip(replay.before, pieces(replay.before), t('Ce texte avant la fusion', 'This text before the merge'))}{strip(replay.after, pieces(replay.after), t('Ce texte après la fusion', 'This text after the merge'))}</div>
        <p className="text-xs text-slate-400">{t('Paire rencontrée dans les textes d’entraînement', 'Pair occurrences in the training texts')} : {merge.pair_count ?? '—'}{merge.tokens_before !== undefined && merge.tokens_after !== undefined && <> · {t('Tokens d’entraînement', 'Training tokens')} : {merge.tokens_before} → {merge.tokens_after}</>}</p>
      </> : strip(inspection.ids || [], inspection.pieces || [], t('Tokens et identifiants', 'Tokens and IDs'))}

      {inspection.unknown_tokens !== undefined && <p className="text-xs text-slate-400">{t('Tokens inconnus', 'Unknown tokens')} : {inspection.unknown_tokens}</p>}
    </div>}
    {chapter === 12 && <div className="mt-3 space-y-3">
      <table className="w-full text-left text-xs"><thead className="text-slate-400"><tr><th>{t('Groupe', 'Split')}</th><th>{t('Documents', 'Documents')}</th><th>{t('Exemples', 'Examples')}</th></tr></thead><tbody>{['train', 'validation', 'test'].map(split => <tr key={split}><td className="py-1.5">{label(split)}</td><td>{prepared.document_counts?.[split] ?? '—'}</td><td>{prepared.example_counts?.[split] ?? prepared.splits?.[split] ?? '—'}</td></tr>)}</tbody></table>
      <p className="text-xs text-slate-400">{report.retained_count !== undefined && <>{t('Documents conservés', 'Retained documents')} : {report.retained_count} / {report.input_count} · </>}{t('Groupes de doublons exacts reçus', 'Input exact duplicate groups')} : {Array.isArray(stats.exact_duplicates) ? stats.exact_duplicates.length : '—'} · {t('reçus après normalisation', 'normalized input groups')} : {Array.isArray(stats.normalized_duplicates) ? stats.normalized_duplicates.length : '—'}{Array.isArray(report.removed) && <> · {t('Doublons retirés', 'Removed duplicates')} : {report.removed.filter((row: any) => row.reason === 'duplicate').length}</>}</p>
      {Array.isArray(retainedStats.cross_split_duplicates?.normalized) && retainedStats.cross_split_duplicates.normalized.length > 0 && <p className="text-xs text-amber-200">{t('Groupes de doublons présents dans plusieurs groupes de données', 'Duplicate groups spanning several data splits')} : {retainedStats.cross_split_duplicates.normalized.length}</p>}
      {example && <div className="grid grid-cols-2 gap-3">{strip(inputIds, example.input_tokens || example.input_pieces || example.pieces || [], t('Contexte d’un exemple', 'One example’s context'))}{strip(targets, targetPieces, t('Cibles attendues', 'Expected targets'), example.loss_mask)}</div>}
    </div>}
    {[5, 6].includes(chapter) && example && <div className="mt-3 grid grid-cols-[1fr_auto_1fr] items-center gap-3">{strip(inputIds, example.input_tokens || example.input_pieces || example.pieces || [], t('Contexte donné au réseau', 'Context given to the network'))}<span aria-hidden="true" className="text-slate-500">→</span>{lastTarget >= 0 && strip([targets[lastTarget]], [targetPieces[lastTarget] ?? pieces([targets[lastTarget]])[0]], t('Prochain token attendu', 'Expected next token'))}</div>}
    {[5,6,7,12].includes(chapter)&&<ObservationGuide chapterId={chapterId} place="data" locale={locale}/>}
  </section>
}
