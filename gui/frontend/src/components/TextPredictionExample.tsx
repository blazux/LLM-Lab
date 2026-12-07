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
  const paddingCount = ids.filter(id => id === 0).length
  const textCount = ids.filter(id => id !== 0 && id !== 2).length
  const hasBeginning = ids.includes(2)
  const tokenLabel = (id: number, token: string) => id === 1 ? t('Inconnu', 'Unknown') : id === 2 ? t('Début du texte', 'Start of text') : id === 3 ? t('Fin du texte', 'End of text') : token === ' ' ? t('Espace', 'Space') : token === '\n' ? t('Nouvelle ligne', 'Newline') : token
  const groups: { id: number; index: number; count: number }[] = []
  ids.forEach((id, index) => {
    const previous = groups[groups.length - 1]
    if (id === 0 && previous?.id === 0) previous.count++
    else groups.push({ id, index, count: 1 })
  })
  const textUnit = characterTokens
    ? textCount === 1 ? t('caractère', 'character') : t('caractères', 'characters')
    : textCount === 1 ? 'token' : 'tokens'

  return <div className="space-y-3">
    {typeof source === 'string' && <p className="text-sm text-slate-300"><span className="text-xs text-slate-400">{t('Texte d’origine : ', 'Source text: ')}</span><span className="whitespace-pre-wrap font-mono">« {source} »</span></p>}
    <div className="flex items-stretch gap-3">
      <div className="min-w-0 flex-1 rounded-lg bg-slate-900 p-3">
        <p className="mb-1 text-xs text-slate-400">{t('Contexte lu', 'Context read')}</p>
        <p className="whitespace-pre-wrap break-words font-mono text-lg text-cyan-100">{contextText || t('Début du texte', 'Start of text')}</p>
      </div>
      <span aria-hidden="true" className="self-center text-xl text-slate-500">→</span>
      <div className="min-w-0 flex-1 rounded-lg border border-emerald-800/60 bg-emerald-950/20 p-3">
        <p className="mb-1 text-xs text-slate-400">{characterTokens ? t('Caractère suivant attendu', 'Expected next character') : t('Token suivant attendu', 'Expected next token')}</p>
        <p className="whitespace-pre-wrap font-mono text-lg text-emerald-200">{target === undefined ? '—' : tokenLabel(target, targetPiece)}</p>
      </div>
    </div>
    <p className="text-xs leading-relaxed text-slate-400">{characterTokens ? t('Chaque texte fournit plusieurs exemples : un début sert de contexte et le caractère qui vient juste après dans le texte sert de réponse attendue.', 'Each text provides several examples: a prefix supplies the context, and the character immediately after it in the source text supplies the expected answer.') : t('Chaque texte fournit plusieurs exemples : un début sert de contexte et le token qui vient juste après dans le texte sert de réponse attendue.', 'Each text provides several examples: a prefix supplies the context, and the token immediately after it in the source text supplies the expected answer.')}</p>
    <div>
      <p className="mb-1 text-sm font-medium text-slate-200">{t('Une entrée de taille fixe', 'A fixed-size input')}</p>
      <p className="mb-2 text-xs leading-relaxed text-slate-400">
        {t(`Le MLP utilise une entrée de taille fixe : ici, ${ids.length} cases. `, `The MLP uses a fixed-size input: here, ${ids.length} slots. `)}
        {paddingCount > 0 ? <>
          {textCount > 0
            ? t(`${textCount} ${textUnit}${hasBeginning ? ' et le repère « début du texte »' : ''} ${ids.length - paddingCount === 1 ? 'occupe 1 case' : `occupent ${ids.length - paddingCount} cases`}. `, `${textCount} ${textUnit}${hasBeginning ? ' and the “start of text” marker' : ''} ${ids.length - paddingCount === 1 ? 'occupies 1 slot' : `occupy ${ids.length - paddingCount} slots`}. `)
            : t('Ici, seul le repère « début du texte » est présent. ', 'Here, only the “start of text” marker is present. ')}
          {paddingCount === 1
            ? t('La case restante est complétée par un symbole de remplissage (PAD).', 'The remaining slot is filled with a padding symbol (PAD).')
            : t(`Les ${paddingCount} autres cases sont complétées par un symbole de remplissage (PAD).`, `The other ${paddingCount} slots are filled with a padding symbol (PAD).`)}
        </> : t('Quand le texte dépasse cette taille, seuls les derniers tokens sont conservés dans le contexte.', 'When the text exceeds this size, only its last tokens are kept in the context.')}
      </p>
      <div aria-label={t('Entrée du réseau, de gauche à droite', 'Network input, from left to right')} className="flex flex-wrap items-center gap-1.5">
        {groups.map(({ id, index, count }) => <span key={index} className={`rounded-md border px-3 py-2 text-sm ${id === 0 ? 'border-dashed border-slate-700 text-slate-400' : id === 2 ? 'border-amber-900/70 bg-amber-950/20 text-amber-100' : 'border-cyan-800/60 bg-cyan-950/30 font-mono text-cyan-100'}`}>
          {id === 0 ? t(`${count} ${count === 1 ? 'case' : 'cases'} de remplissage`, `${count} padding ${count === 1 ? 'slot' : 'slots'}`) : tokenLabel(id, tokens[index] ?? piece(id))}
        </span>)}
      </div>
      <p className="mt-2 text-xs leading-relaxed text-slate-400">{paddingCount > 0 && (characterTokens ? t('Le remplissage est placé à gauche : la dernière lettre lue reste ainsi toujours dans la dernière case. ', 'Padding is placed on the left, keeping the last character read in the final slot. ') : t('Le remplissage est placé à gauche : le dernier token lu reste ainsi toujours dans la dernière case. ', 'Padding is placed on the left, keeping the last token read in the final slot. '))}{hasBeginning && t('Le repère « début du texte » est ajouté avant la première lettre.', 'The “start of text” marker is added before the first character.')}</p>
    </div>
    <p className="text-xs text-slate-400">{t('Vocabulaire', 'Vocabulary')} : <strong className="text-cyan-100">{prepared.vocab_size ?? tokenizer.vocab_size ?? vocabulary.length}</strong> {characterTokens ? t('tokens, comprenant les caractères et quatre marqueurs : remplissage, inconnu, début et fin du texte.', 'tokens, including characters and four markers: padding, unknown, start and end of text.') : t('tokens, comprenant les morceaux de texte et quatre marqueurs : remplissage, inconnu, début et fin du texte.', 'tokens, including text pieces and four markers: padding, unknown, start and end of text.')}</p>
  </div>
}
