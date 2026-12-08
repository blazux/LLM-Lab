import { CHAPTERS, type Locale } from '../content/curriculum'
import { CURRICULUM_THEMES } from '../content/curriculum-themes'

interface Props {
  locale: Locale
  progress: Record<string, { visited?: boolean; attempts?: string[] }>
  resumeChapterId?: string
  onOpen: (id: string) => void
}

export default function CurriculumIndex({ locale, progress, resumeChapterId, onOpen }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const resume=CHAPTERS.find(chapter=>chapter.id===resumeChapterId)
  return <div>
    {resume&&<button className="mb-4 rounded-lg border border-cyan-800 bg-cyan-950/40 px-4 py-3 text-left text-sm text-cyan-100 hover:border-cyan-400" onClick={()=>onOpen(resume.id)}>{t('Reprendre','Continue')} · {resume.number}. {resume.title[locale]}</button>}
    <nav aria-label={t('Thèmes du cursus', 'Curriculum themes')} className="mb-5 flex flex-wrap gap-x-4 gap-y-2 text-xs text-cyan-200">
      {CURRICULUM_THEMES.map(theme => <a key={theme.id} href={`#curriculum-theme-${theme.id}`} className="rounded hover:text-cyan-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300" onClick={event => {
        event.preventDefault()
        document.getElementById(`curriculum-theme-${theme.id}`)?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
      }}>{theme.title[locale]}</a>)}
    </nav>
    <div className="space-y-5">
      {CURRICULUM_THEMES.map(theme => <section key={theme.id} id={`curriculum-theme-${theme.id}`} aria-labelledby={`curriculum-theme-${theme.id}-title`} className="scroll-mt-4">
        <div className="mb-2 flex items-baseline gap-3">
          <h2 id={`curriculum-theme-${theme.id}-title`} className="text-lg font-semibold text-slate-100">{theme.title[locale]}</h2>
          <span className="text-xs tabular-nums text-slate-500">{theme.chapterIds[0]}–{theme.chapterIds[theme.chapterIds.length - 1]}</span>
        </div>
        <p className="mb-3 text-sm text-slate-400">{theme.description[locale]}</p>
        <ol className="grid grid-cols-3 gap-2">
          {theme.chapterIds.map(id => {
            const chapter = CHAPTERS.find(item => item.id === id)
            if (!chapter) return null
            const visited = !!progress[id]?.visited
            return <li key={id}><button onClick={() => onOpen(id)} title={chapter.objective[locale]} className="flex h-full w-full items-center gap-3 rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-3 text-left hover:border-cyan-500 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-300">
              <span className="text-lg tabular-nums text-cyan-300">{id}</span>
              <span className="min-w-0 flex-1 text-sm text-slate-200">{chapter.title[locale]}{chapter.availability === 'planned' && <span className="ml-2 text-xs text-slate-500">{t('à venir', 'coming later')}</span>}</span>
              {visited && <span aria-label={t('Déjà consulté', 'Previously opened')} title={t('Déjà consulté', 'Previously opened')} className="h-1.5 w-1.5 rounded-full bg-cyan-500"/>}
            </button></li>
          })}
        </ol>
      </section>)}
    </div>
  </div>
}
