import { useEffect, useState } from 'react'
import { ProjectProvider } from './context/ProjectContext'
import Dashboard from './components/Dashboard'
import ProjectView from './components/ProjectView'
import ToolsView from './components/ToolsView'
import LearnHub from './components/LearnHub'
import LabNavigation from './components/LabNavigation'
import ProjectPersistenceNotice from './components/ProjectPersistenceNotice'
import LearningExperiment from './components/LearningExperiment'
import SamplingExperiment from './components/SamplingExperiment'
import ContextAttentionExperiment from './components/ContextAttentionExperiment'
import CurriculumLab from './components/CurriculumLab'
import { SAMPLING_EXPERIMENT_ID } from './services/sampling'
import { CONTEXT_ATTENTION_EXPERIMENT_ID } from './services/contextAttention'
import { isLearningExperimentId, LEARNING_EXPERIMENT_ID, type LearningExperimentId, type LearningPreset } from './services/learning'

type AppView =
  | { view: 'curriculum'; chapterId?: string }
  | { view: 'dashboard' }
  | { view: 'project'; projectId: string }
  | { view: 'tools' }
  | { view: 'learn' }
  | { view: 'learning'; experimentId: LearningExperimentId; preset?: LearningPreset }
  | { view: 'sampling' }
  | { view: 'context-attention' }

function linkedView(): AppView {
  const params = new URLSearchParams(window.location.hash.slice(1))
  const id = params.get('experiment')
  if (id === SAMPLING_EXPERIMENT_ID) return { view: 'sampling' }
  if (id === CONTEXT_ATTENTION_EXPERIMENT_ID) return { view: 'context-attention' }
  if (isLearningExperimentId(id)) return { view: 'learning', experimentId: id }
  if (params.get('view') === 'learn') return { view: 'learn' }
  if (params.get('view') === 'tools') return { view: 'tools' }
  if (params.get('view') === 'project' && params.get('project')) return { view: 'project', projectId: params.get('project')! }
  if (params.get('view') === 'projects') return { view: 'dashboard' }
  return { view: 'curriculum', chapterId: params.get('chapter') || undefined }
}

export default function App() {
  const [appView, setAppView] = useState<AppView>(linkedView)
  const routeKey = appView.view === 'project' ? `project:${appView.projectId}` : appView.view === 'learning' ? `learning:${appView.experimentId}` : appView.view === 'curriculum' ? `curriculum:${appView.chapterId || ''}` : appView.view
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
  function openLearning(experimentId: LearningExperimentId = LEARNING_EXPERIMENT_ID, preset?: LearningPreset) {
    navigate(new URLSearchParams({ experiment: experimentId }), { view: 'learning', experimentId, preset })
  }
  function openProjects() { navigate(new URLSearchParams({ view: 'projects' }), { view: 'dashboard' }) }
  function openCurriculum(chapterId?: string) {
    const params = new URLSearchParams({ view: 'curriculum' })
    if (chapterId) params.set('chapter', chapterId)
    navigate(params, { view: 'curriculum', chapterId })
  }
  function openTools() { navigate(new URLSearchParams({ view: 'tools' }), { view: 'tools' }) }
  function openLearn() { navigate(new URLSearchParams({ view: 'learn' }), { view: 'learn' }) }
  function openProject(projectId: string) { navigate(new URLSearchParams({ view: 'project', project: projectId }), { view: 'project', projectId }) }
  function openSampling(runId?: string) {
    const params = new URLSearchParams({ experiment: SAMPLING_EXPERIMENT_ID })
    if (runId) params.set('run', runId)
    navigate(params, { view: 'sampling' })
  }
  function openContextAttention() { navigate(new URLSearchParams({ experiment: CONTEXT_ATTENTION_EXPERIMENT_ID }), { view: 'context-attention' }) }
  const section = appView.view === 'curriculum' ? 'curriculum' : appView.view === 'dashboard' || appView.view === 'project' ? 'projects' : appView.view === 'tools' ? 'tools' : 'learn'

  return (
    <ProjectProvider>
      <LabNavigation active={section} onCurriculum={() => openCurriculum()} onProjects={openProjects} onTools={openTools} onLearn={openLearn} />
      {appView.view !== 'curriculum' && <ProjectPersistenceNotice />}
      {appView.view === 'curriculum' ? (
        <CurriculumLab key={appView.chapterId || 'overview'} chapterId={appView.chapterId} onChapter={openCurriculum} />
      ) : appView.view === 'dashboard' ? (
        <Dashboard onOpenProject={openProject} />
      ) : appView.view === 'learn' ? (
        <LearnHub onOpenLearning={openLearning} onOpenSampling={() => openSampling()} onOpenContextAttention={openContextAttention} />
      ) : appView.view === 'project' ? (
        <ProjectView key={appView.projectId} projectId={appView.projectId} onBack={openProjects} />
      ) : appView.view === 'learning' ? (
        <LearningExperiment key={appView.experimentId} experimentId={appView.experimentId} initialPreset={appView.preset} onOpenExperiment={openLearning} onOpenSampling={openSampling} onBack={openLearn} />
      ) : appView.view === 'sampling' ? (
        <SamplingExperiment onBack={openLearn} />
      ) : appView.view === 'context-attention' ? (
        <ContextAttentionExperiment onBack={openLearn} />
      ) : (
        <ToolsView onBack={openProjects} />
      )}
    </ProjectProvider>
  )
}
