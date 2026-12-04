import type { Locale, Localized } from '../content/curriculum'
import { LANGUAGE_FIELD_HELP, LANGUAGE_PARAMETER_HELP } from '../content/language-tutorial'

export default function LanguageLearningGuide({ lines, locale, compact = false }: { lines?: Localized<string[]>; locale: Locale; compact?: boolean }) {
  if (!lines?.[locale].length) return null
  return <div className={`mb-4 border-l-2 border-cyan-800 pl-3 text-sm leading-relaxed text-slate-300 ${compact ? 'grid gap-3 lg:grid-cols-2' : 'space-y-2'}`}>{lines[locale].map((line, index) => <p key={index} className="min-w-0">{line}</p>)}</div>
}

export function LanguageFieldHelp({ name, locale, parameter = false }: { name: string; locale: Locale; parameter?: boolean }) {
  const text = (parameter ? LANGUAGE_PARAMETER_HELP : LANGUAGE_FIELD_HELP)[name]?.[locale]
  return text ? <span className="mt-1 block text-xs leading-relaxed text-slate-400">{text}</span> : null
}
