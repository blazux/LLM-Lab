import { useEffect, useState } from 'react'
import { ProjectProvider } from './context/ProjectContext'
import Dashboard from './components/Dashboard'
import ProjectView from './components/ProjectView'
import ToolsView from './components/ToolsView'
import LabNavigation from './components/LabNavigation'
import ProjectPersistenceNotice from './components/ProjectPersistenceNotice'
import CurriculumLab from './components/CurriculumLab'
import ProfileView from './components/ProfileView'
import { LocaleProvider } from './context/LocaleContext'

type AppView =
  | { view: 'curriculum'; chapterId?: string }
  | { view: 'dashboard' }
  | { view: 'project'; projectId: string }
  | { view: 'tools' }
  | { view: 'profile' }

const legacyChapters: Record<string, string> = {
  sampling: '05',
  'small-model-learning': '13',
  'context-attention': '08',
  'residual-connections': '11',
}

function linkedView(): AppView {
  const params = new URLSearchParams(window.location.hash.slice(1))
  const chapterId = legacyChapters[params.get('experiment') || '']
  if (chapterId || params.get('view') === 'learn') {
    const next = new URLSearchParams({ view: 'curriculum' })
    if (chapterId) next.set('chapter', chapterId)
    window.history.replaceState(null, '', `${window.location.pathname}${window.location.search}#${next}`)
    return { view: 'curriculum', chapterId }
  }
  if (params.get('view') === 'profile') return { view: 'profile' }
  if (params.get('view') === 'tools') return { view: 'tools' }
  if (params.get('view') === 'project' && params.get('project')) return { view: 'project', projectId: params.get('project')! }
  if (params.get('view') === 'projects') return { view: 'dashboard' }
  return { view: 'curriculum', chapterId: params.get('chapter') || undefined }
}

export default function App() {
  const [appView, setAppView] = useState<AppView>(linkedView)
  const routeKey = appView.view === 'project' ? `project:${appView.projectId}` : appView.view === 'curriculum' ? `curriculum:${appView.chapterId || ''}` : appView.view
  useEffect(() => { window.scrollTo(0, 0) }, [routeKey])
  useEffect(() => {
    const navigate = () => setAppView(linkedView())
    window.addEventListener('hashchange', navigate)
    window.addEventListener('popstate', navigate)
    return () => { window.removeEventListener('hashchange', navigate); window.removeEventListener('popstate', navigate) }
  }, [])
  function navigate(params: URLSearchParams, next: AppView) {
    const url = `${window.location.pathname}${window.location.search}#${params}`
    if (window.location.hash !== `#${params}`) window.history.pushState(null, '', url)
    setAppView(next)
  }
  function openProjects() { navigate(new URLSearchParams({ view: 'projects' }), { view: 'dashboard' }) }
  function openCurriculum(chapterId?: string) {
    const params = new URLSearchParams({ view: 'curriculum' })
    if (chapterId) params.set('chapter', chapterId)
    navigate(params, { view: 'curriculum', chapterId })
  }
  function openProfile() { navigate(new URLSearchParams({ view: 'profile' }), { view: 'profile' }) }
  function openTools() { navigate(new URLSearchParams({ view: 'tools' }), { view: 'tools' }) }
  function openProject(projectId: string) { navigate(new URLSearchParams({ view: 'project', project: projectId }), { view: 'project', projectId }) }
  const section = appView.view === 'curriculum' ? 'curriculum' : appView.view === 'tools' ? 'tools' : appView.view === 'profile' ? 'profile' : 'projects'

  return (
    <LocaleProvider><ProjectProvider>
      <LabNavigation active={section} onCurriculum={() => openCurriculum()} onProjects={openProjects} onTools={openTools} onProfile={openProfile} />
      {['project', 'dashboard', 'tools'].includes(appView.view) && <ProjectPersistenceNotice />}
      {appView.view === 'curriculum' ? (
        <CurriculumLab key={appView.chapterId || 'overview'} chapterId={appView.chapterId} onChapter={openCurriculum} />
      ) : appView.view === 'profile' ? (
        <ProfileView />
      ) : appView.view === 'dashboard' ? (
        <Dashboard onOpenProject={openProject} />
      ) : appView.view === 'project' ? (
        <ProjectView key={appView.projectId} projectId={appView.projectId} onBack={openProjects} />
      ) : (
        <ToolsView onBack={openProjects} />
      )}
    </ProjectProvider></LocaleProvider>
  )
}
