import { BookOpen, FolderOpen, Wrench } from 'lucide-react'
import { useEffect, useState } from 'react'

export type LabSection = 'curriculum' | 'projects' | 'tools' | 'learn'
export default function LabNavigation({ active, onCurriculum, onProjects, onTools, onLearn }: { active: LabSection; onCurriculum: () => void; onProjects: () => void; onTools: () => void; onLearn: () => void }) {
  const [fr, setFr] = useState(() => localStorage.getItem('llmlab-education-locale') !== 'en')
  useEffect(() => {
    const update = () => setFr(localStorage.getItem('llmlab-education-locale') !== 'en')
    window.addEventListener('education-locale', update)
    window.addEventListener('storage', update)
    return () => { window.removeEventListener('education-locale', update); window.removeEventListener('storage', update) }
  }, [])
  return <nav aria-label="Main navigation" className="border-b border-slate-800 bg-slate-950 text-sm">
    <div className="mx-auto flex max-w-7xl items-center gap-1 overflow-x-auto px-4 py-2 sm:px-6">
      {[
        { id: 'curriculum', label: fr ? 'Cursus' : 'Curriculum', icon: BookOpen, action: onCurriculum },
        { id: 'projects', label: fr ? 'Projets LLM' : 'Projects', icon: FolderOpen, action: onProjects },
        { id: 'tools', label: fr ? 'Outils LLM' : 'Model Tools', icon: Wrench, action: onTools },
        { id: 'learn', label: fr ? 'Explorations LLM' : 'Learn', icon: BookOpen, action: onLearn },
      ].map(item => <button key={item.id} onClick={item.action} aria-current={active === item.id ? 'page' : undefined} className={`flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 transition-colors ${active === item.id ? 'bg-accent/10 font-medium text-accent' : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'}`}><item.icon size={15} />{item.label}</button>)}
    </div>
  </nav>
}
