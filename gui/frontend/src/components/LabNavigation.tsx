import { BookOpen, FolderOpen, UserRound, Wrench } from 'lucide-react'
import { LanguageSelect, useLocale } from '../context/LocaleContext'

export type LabSection = 'curriculum' | 'projects' | 'tools' | 'profile'
export default function LabNavigation({ active, onCurriculum, onProjects, onTools, onProfile }: { active: LabSection; onCurriculum: () => void; onProjects: () => void; onTools: () => void; onProfile: () => void }) {
  const { t } = useLocale('fr')
  return <nav aria-label={t('Navigation principale', 'Main navigation')} className="border-b border-slate-800 bg-slate-950 text-sm">
    <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-2 px-4 py-2 sm:px-6">
      <a href="#view=curriculum" className="mr-2 font-semibold tracking-wide text-slate-100">LLM-Lab</a>
      <div className="flex max-w-full items-center gap-1 overflow-x-auto">
      {[
        { id: 'curriculum', label: t('Cursus', 'Curriculum'), icon: BookOpen, action: onCurriculum },
        { id: 'projects', label: t('Projets LLM', 'Projects'), icon: FolderOpen, action: onProjects },
        { id: 'tools', label: t('Outils LLM', 'Model Tools'), icon: Wrench, action: onTools },
      ].map(item => <button key={item.id} onClick={item.action} aria-current={active === item.id ? 'page' : undefined} className={`flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 transition-colors ${active === item.id ? 'bg-accent/10 font-medium text-accent' : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'}`}><item.icon size={15} />{item.label}</button>)}
      </div>
      <div className="ml-auto flex items-center gap-3"><LanguageSelect/><button onClick={onProfile} aria-current={active === 'profile' ? 'page' : undefined} className={`flex items-center gap-2 rounded-lg px-3 py-2 ${active === 'profile' ? 'bg-accent/10 text-accent' : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'}`}><UserRound size={15}/>{t('Profil', 'Profile')}</button></div>
    </div>
  </nav>
}
