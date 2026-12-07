import type { Locale } from '../content/curriculum'

interface Props {
  example: Record<string, any>
  prepared: Record<string, any>
  locale: Locale
}

/** A readable next-token example, followed by its actual fixed-width model input. */
export default function TextPredictionExample({ example, prepared, locale }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const tokenizer = prepared.tokenizer_state || prepared.tokenizer || {}
  const vocabulary = prepared.vocabulary || tokenizer.vocab || prepared.tokenizer?.vocabulary || []
  const piece = (id: number) => typeof vocabulary[id] === 'string' ? vocabulary[id] : vocabulary[id]?.piece ?? String(id)
  const ids: number[] = example.input_ids || example.inputs || []
  const tokens: string[] = example.input_tokens || example.input_pieces || example.pieces || ids.map(piece)
  const targets: number[] = example.target_ids || example.targets || []
  const last = targets.reduce((found, id, index) => id >= 0 ? index : found, -1)
  const target: number | undefined = example.last_target ?? (last >= 0 ? targets[last] : undefined)
  const targetPiece = target === undefined ? '' : example.target_tokens?.[last] ?? example.target_pieces?.[last] ?? piece(target)
  const source = prepared.documents?.find((document: Record<string, any>) => document.id === example.document_id)?.text
  const contextText = ids.flatMap((id, index) => id === 0 || id === 2 ? [] : [id === 1 ? t('[inconnu]', '[unknown]') : tokens[index] ?? piece(id)]).join('')
  const characterTokens = (tokenizer.type || prepared.tokenizer?.type) === 'character'
  const hasPadding = ids.includes(0)
  const hasBeginning = ids.includes(2)
  const tokenLabel = (id: number, token: string) => id === 0 ? '—' : id === 1 ? t('Inconnu', 'Unknown') : id === 2 ? t('Début', 'Start') : id === 3 ? t('Fin', 'End') : token === ' ' ? t('Espace', 'Space') : token === '\n' ? t('Nouvelle ligne', 'Newline') : token

  return <div className="space-y-3">
    {typeof source === 'string' && <p className="text-sm text-slate-300"><span className="mr-2 text-xs text-slate-400">{t('Texte d’origine', 'Source text')}</span><span className="whitespace-pre-wrap font-mono">{source}</span></p>}
    <div className="flex items-stretch gap-3">
      <div className="min-w-0 flex-1 rounded-lg bg-slate-900 p-3">
        <p className="mb-1 text-xs text-slate-400">{t('Contexte lu', 'Context read')}</p>
        <p className="whitespace-pre-wrap break-words font-mono text-lg text-cyan-100">{contextText || t('Début du texte', 'Start of text')}</p>
      </div>
      <span aria-hidden="true" className="self-center text-xl text-slate-500">→</span>
      <div className="min-w-0 flex-1 rounded-lg border border-emerald-800/60 bg-emerald-950/20 p-3">
        <p className="mb-1 text-xs text-slate-400">{characterTokens ? t('Caractère suivant à apprendre', 'Next character to learn') : t('Token suivant à apprendre', 'Next token to learn')}</p>
        <p className="whitespace-pre-wrap font-mono text-lg text-emerald-200">{target === undefined ? '—' : tokenLabel(target, targetPiece)}</p>
      </div>
    </div>
    <p className="text-xs leading-relaxed text-slate-400">{characterTokens ? t('Chaque texte fournit plusieurs exemples : un début sert de contexte et le caractère qui vient juste après dans le texte sert de réponse attendue.', 'Each text provides several examples: a prefix supplies the context, and the character immediately after it in the source text supplies the expected answer.') : t('Chaque texte fournit plusieurs exemples : un début sert de contexte et le token qui vient juste après dans le texte sert de réponse attendue.', 'Each text provides several examples: a prefix supplies the context, and the token immediately after it in the source text supplies the expected answer.')}</p>
    <div>
      <p className="mb-2 text-xs text-slate-300">{t('Entrée du réseau', 'Network input')} · {ids.length} {t('positions', 'positions')}</p>
      <ol aria-label={t('Positions du contexte', 'Context positions')} className="flex flex-wrap gap-1.5">
        {ids.map((id, index) => <li key={index} className={`flex min-w-14 flex-col items-center rounded-md border px-2 py-1.5 ${id === 0 ? 'border-dashed border-slate-700 text-slate-500' : id === 2 ? 'border-amber-900/70 bg-amber-950/20 text-amber-100' : 'border-cyan-800/60 bg-cyan-950/30 text-cyan-100'}`}>
          <span className="whitespace-pre-wrap font-mono text-sm">{tokenLabel(id, tokens[index] ?? piece(id))}</span>
          <span className="mt-1 text-[10px] text-slate-400">{id === 0 ? t('vide', 'empty') : `id ${id}`}</span>
        </li>)}
      </ol>
      <p className="mt-2 text-xs leading-relaxed text-slate-400">{hasPadding && t('Les cases vides (<pad>) complètent le contexte pour garder toujours le même nombre de positions. ', 'Empty cells (<pad>) fill the context so it always has the same number of positions. ')}{hasBeginning && t('« Début » (<bos>) marque le commencement du texte. ', '“Start” (<bos>) marks the beginning of the text. ')}{t('Chaque token possède un identifiant utilisé par le réseau.', 'Each token has an ID used by the network.')}</p>
    </div>
    <p className="text-xs text-slate-400">{t('Vocabulaire', 'Vocabulary')} : <strong className="text-cyan-100">{prepared.vocab_size ?? tokenizer.vocab_size ?? vocabulary.length}</strong> {characterTokens ? t('tokens, comprenant les caractères et quatre marqueurs : vide, inconnu, début et fin du texte.', 'tokens, including characters and four markers: empty, unknown, start and end of text.') : t('tokens, comprenant les morceaux de texte et quatre marqueurs : vide, inconnu, début et fin du texte.', 'tokens, including text pieces and four markers: empty, unknown, start and end of text.')}</p>
  </div>
}
