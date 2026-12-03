import type { Locale, Localized } from '../content/curriculum'
import { LANGUAGE_FIELD_HELP, LANGUAGE_PARAMETER_HELP } from '../content/language-tutorial'

export default function LanguageLearningGuide({ lines, locale }: { lines?: Localized<string[]>; locale: Locale }) {
  if (!lines?.[locale].length) return null
  return <div className="mb-4 space-y-2 border-l-2 border-cyan-800 pl-3 text-sm leading-relaxed text-slate-300">{lines[locale].map((line, index) => <p key={index}>{line}</p>)}</div>
}

export function LanguageFieldHelp({ name, locale, parameter = false }: { name: string; locale: Locale; parameter?: boolean }) {
  const text = (parameter ? LANGUAGE_PARAMETER_HELP : LANGUAGE_FIELD_HELP)[name]?.[locale]
  return text ? <span className="mt-1 block text-xs leading-relaxed text-slate-400">{text}</span> : null
}
