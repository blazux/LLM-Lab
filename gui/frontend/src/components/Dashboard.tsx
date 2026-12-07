import { useProjectLocale } from '../content/project-copy'
import packageInfo from '../../package.json'
import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Plus, Cpu, Brain, GitBranch, Trash2, ArrowRight, X, FlaskConical } from 'lucide-react'
import { useProjects } from '../context/ProjectContext'
import { listEducationProjects, type EducationProject } from '../services/education'
import { CHAPTERS } from '../content/curriculum'
import type { ProjectType } from '../types'

interface Props {
  onOpenProject: (id: string) => void
}

const TYPE_META: Record<ProjectType, { label: string; description: string; icon: React.ReactNode; color: string }> = {
  pretrain: {
    label: 'Pretrain',
    description: 'Train a model from scratch on raw text corpora',
    icon: <Cpu size={20} />,
    color: 'text-blue-400 border-blue-500/30 bg-blue-500/5',
  },
  sft: {
    label: 'SFT · Experimental',
    description: 'Fine-tune a pretrained model on instruction data',
    icon: <Brain size={20} />,
    color: 'text-purple-400 border-purple-500/30 bg-purple-500/5',
  },
  rlhf: {
    label: 'RLHF · Experimental',
    description: 'Align a model using reinforcement learning from human feedback',
    icon: <GitBranch size={20} />,
    color: 'text-amber-400 border-amber-500/30 bg-amber-500/5',
  },
}

export default function Dashboard({ onOpenProject }: Props) {
  const { tr, locale, t } = useProjectLocale()
  const { projects, createProject, deleteProject, loading, loaded } = useProjects()
  const [showModal, setShowModal] = useState(false)
  const [newName, setNewName] = useState('')
  const [newType, setNewType] = useState<ProjectType>('pretrain')
  const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null)

  const [chapterProjects, setChapterProjects] = useState<EducationProject[]>([])
  const [chapterLoading, setChapterLoading] = useState(true)
  const [chapterError, setChapterError] = useState(false)
  const [chapterRevision, setChapterRevision] = useState(0)
  useEffect(() => {
    let cancelled = false
    setChapterLoading(true); setChapterError(false)
    listEducationProjects().then(projects => {
      if (!cancelled) setChapterProjects(projects.filter(project => project.id))
    }).catch(() => { if (!cancelled) setChapterError(true) })
      .finally(() => { if (!cancelled) setChapterLoading(false) })
    return () => { cancelled = true }
  }, [chapterRevision])

  function handleCreate() {
    if (!newName.trim()) return
    const p = createProject(newName.trim(), newType)
    setShowModal(false)
    setNewName('')
    setNewType('pretrain')
    onOpenProject(p.id)
  }

  return (
    <div className="min-h-screen bg-slate-950">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-900/50 backdrop-blur">
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <FlaskConical size={24} className="text-accent" /><span className="text-xs text-slate-500">{packageInfo.version}</span>
            <span className="text-lg font-semibold text-slate-100">{tr("LLM Lab")}</span>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowModal(true)}
              disabled={!loaded}
              className="flex items-center gap-2 px-4 py-2 bg-accent hover:bg-accent-dim text-slate-950 rounded-lg font-medium text-sm transition-colors"
            >
              <Plus size={16} />{tr(" New Project ")}</button>
          </div>
        </div>
      </header>

      {/* Body */}
      <main className="max-w-6xl mx-auto px-6 py-10">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div><h1 className="text-2xl font-semibold text-slate-100">{tr("Projects")}</h1><p className="mt-2 text-sm text-slate-500">{tr("Configure a model, prepare its data and follow training runs.")}</p></div>
          <a href="#view=curriculum" className="text-sm text-accent hover:underline">{tr("Open curriculum")}<ArrowRight size={14} className="ml-1.5 inline-block" /></a>
        </div>

        <section aria-label={t('Projets du cursus', 'Curriculum projects')} className="mb-10 space-y-4">
          <div><h2 className="text-lg font-semibold text-slate-200">{t('Projets du cursus', 'Curriculum projects')}</h2><p className="mt-1 text-sm leading-6 text-slate-400">{t('Retrouver les constructions enregistrées dans les chapitres, leurs réglages et leurs tentatives.', 'Reopen constructions saved in the chapters, their settings and training attempts.')}</p></div>
          {chapterLoading ? <p role="status" className="text-sm text-slate-400">{t('Chargement des projets du cursus…', 'Loading curriculum projects…')}</p> : chapterError ? <div role="alert" className="text-sm text-amber-200"><p>{t('Les projets du cursus ne peuvent pas être chargés.', 'Curriculum projects could not be loaded.')}</p><button className="mt-2 text-accent underline" onClick={() => setChapterRevision(value => value + 1)}>{t('Réessayer', 'Retry')}</button></div> : chapterProjects.length ? <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">{chapterProjects.map(project => {
            const chapter = CHAPTERS.find(chapter => chapter.id === project.chapter_id)
            return <a key={project.id} href={`#view=curriculum&chapter=${encodeURIComponent(project.chapter_id)}&project=${encodeURIComponent(project.id!)}`} className="rounded-xl border border-slate-700 bg-slate-900 p-4 hover:border-accent/50"><p className="text-xs text-accent">{t('Chapitre', 'Chapter')} {Number(project.chapter_id)}{chapter ? ` · ${chapter.title[locale]}` : ''}</p><h3 className="mt-2 font-semibold text-slate-100">{project.name}</h3>{project.updated_at && <p className="mt-3 text-xs text-slate-500">{tr('Updated')} {new Date(project.updated_at).toLocaleDateString(locale)}</p>}<p className="mt-3 text-sm text-accent">{t('Ouvrir l’atelier', 'Open workshop')} →</p></a>
          })}</div> : <p className="text-sm text-slate-500">{t('Aucun projet de chapitre enregistré. Les ateliers du cursus permettent d’en construire et d’enregistrer.', 'No chapter project is saved yet. Build and save one in a curriculum workshop.')}</p>}
        </section>
        <section aria-label={t('Projets LLM', 'LLM projects')}>
        <h2 className="text-lg font-semibold text-slate-200">{t('Projets LLM', 'LLM projects')}</h2>
        <p className="mb-5 mt-1 text-sm leading-6 text-slate-400">{t('Préparer une expérience libre avec un tokenizer du Hub, des corpus externes et un budget explicite. Le parcours suit les mêmes étapes : réseau, données, entraînement, puis résultats.', 'Prepare an independent experiment using a Hub tokenizer, external corpora and an explicit budget. Follow the same steps: network, data, training, then results.')}</p>
        <details className="mb-5 rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-sm"><summary className="cursor-pointer text-accent">{t('Repères du cursus', 'Curriculum references')}</summary><div className="mt-3 flex flex-wrap gap-3">{[['07',t('Tokenizer','Tokenizer')],['12',t('Textes d’apprentissage','Training texts')],['13',t('Budget et reprise','Budget and resume')],['38',t('Adaptation supervisée','Supervised adaptation')],['40',t('Préférences et récompenses','Preferences and rewards')]].map(([chapter,label]) => <a key={chapter} href={`#view=curriculum&chapter=${chapter}`} className="underline">{Number(chapter)} · {label}</a>)}</div></details>
        {!loaded ? <p role="status" className="py-16 text-center text-sm text-slate-400">{loading ? tr('Loading projects…') : tr('Project data is unavailable. Retry loading to see projects.')}</p> : projects.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-20 text-center">
            <div className="w-16 h-16 rounded-2xl bg-slate-800 flex items-center justify-center mb-6">
              <FlaskConical size={32} className="text-slate-600" />
            </div>
            <h2 className="text-xl font-semibold text-slate-300 mb-2">{tr("No projects yet")}</h2>
            <p className="text-slate-500 mb-8 max-w-sm">{tr(" Create a first project to start configuring and training an LLM. ")}</p>
            <button
              onClick={() => setShowModal(true)}
              className="flex items-center gap-2 px-5 py-2.5 bg-accent hover:bg-accent-dim text-slate-950 rounded-lg font-medium transition-colors"
            >
              <Plus size={16} />{tr(" Create Project ")}</button>
          </div>
        ) : (
          <>
            <div className="mb-8">
              <p className="text-slate-500 mt-1">{projects.length}{tr(" project")}{projects.length !== 1 ? 's' : ''}</p>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              <AnimatePresence>
                {projects.map((project) => {
                  const meta = TYPE_META[project.type]
                  const isDeleting = deleteConfirm === project.id
                  return (
                    <motion.div
                      key={project.id}
                      layout
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, scale: 0.95 }}
                      className="relative bg-slate-900 border border-slate-800 rounded-xl p-5 hover:border-slate-700 transition-colors group"
                    >
                      {/* Type badge */}
                      <div className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-medium mb-4 ${meta.color}`}>
                        {meta.icon}
                        {tr(meta.label)}
                      </div>

                      <h3 className="text-slate-100 font-semibold text-lg mb-1 pr-8">{project.name}</h3>
                      <p className="text-slate-500 text-sm mb-4">{tr(meta.description)}</p>

                      <div className="text-xs text-slate-600">{tr(" Updated ")}{new Date(project.updatedAt).toLocaleDateString(locale)}
                      </div>

                      {/* Actions */}
                      <div className="flex items-center gap-2 mt-4 pt-4 border-t border-slate-800">
                        {isDeleting ? (
                          <>
                            <span className="text-xs text-slate-400 flex-1">{tr("Delete this project?")}</span>
                            <button
                              onClick={() => { deleteProject(project.id); setDeleteConfirm(null) }}
                              className="text-xs px-2 py-1 bg-red-500/20 text-red-400 rounded hover:bg-red-500/30 transition-colors"
                            >{tr(" Yes, delete ")}</button>
                            <button
                              onClick={() => setDeleteConfirm(null)}
                              className="text-xs px-2 py-1 bg-slate-800 text-slate-400 rounded hover:bg-slate-700 transition-colors"
                            >{tr(" Cancel ")}</button>
                          </>
                        ) : (
                          <>
                            <button
                              aria-label={t(`Supprimer ${project.name}`, `Delete ${project.name}`)}
                              onClick={() => setDeleteConfirm(project.id)}
                              className="p-1.5 text-slate-600 hover:text-red-400 rounded transition-colors"
                            >
                              <Trash2 size={14} />
                            </button>
                            <button
                              onClick={() => onOpenProject(project.id)}
                              className="flex items-center gap-1.5 ml-auto px-3 py-1.5 bg-accent/10 text-accent hover:bg-accent/20 rounded-lg text-sm font-medium transition-colors"
                            >{tr(" Open ")}<ArrowRight size={14} />
                            </button>
                          </>
                        )}
                      </div>
                    </motion.div>
                  )
                })}
              </AnimatePresence>
            </div>
          </>
        )}
        </section>
      </main>

      {/* Create Project Modal */}
      <AnimatePresence>
        {showModal && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-black/60 backdrop-blur-xs flex items-center justify-center z-50 p-4"
            onClick={(e) => { if (e.target === e.currentTarget) setShowModal(false) }}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 10 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 10 }}
              className="bg-slate-900 border border-slate-700 rounded-2xl p-6 w-full max-w-md shadow-2xl"
            >
              <div className="flex items-center justify-between mb-6">
                <h2 className="text-lg font-semibold text-slate-100">{tr("New Project")}</h2>
                <button aria-label={t("Fermer", "Close")} onClick={() => setShowModal(false)} className="text-slate-500 hover:text-slate-300 transition-colors">
                  <X size={20} />
                </button>
              </div>

              <div className="space-y-5">
                {/* Name */}
                <div>
                  <label htmlFor="new-project-name" className="block text-sm text-slate-400 mb-1.5">{tr("Project name")}</label>
                  <input
                    id="new-project-name"
                    autoFocus
                    type="text"
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                    onKeyDown={(e) => { if (e.key === 'Enter') handleCreate() }}
                    placeholder={tr("LLM Project")}
                    className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2.5 text-slate-100 placeholder-slate-600 focus:outline-hidden focus:border-accent text-sm"
                  />
                </div>

                {/* Type */}
                <div>
                  <label className="block text-sm text-slate-400 mb-2">{tr("Training type")}</label>
                  <div className="grid grid-cols-3 gap-2">
                    {(Object.entries(TYPE_META) as [ProjectType, typeof TYPE_META[ProjectType]][]).map(([type, meta]) => (
                      <button
                        key={type}
                        onClick={() => setNewType(type)}
                        className={`flex flex-col items-center gap-2 p-3 rounded-xl border text-sm font-medium transition-all ${
                          newType === type
                            ? 'border-accent bg-accent/10 text-accent'
                            : 'border-slate-700 text-slate-400 hover:border-slate-600'
                        }`}
                      >
                        {meta.icon}
                        {tr(meta.label)}
                      </button>
                    ))}
                  </div>
                  <p className="text-xs text-slate-600 mt-2">{tr(TYPE_META[newType].description)}</p>
                </div>

                {/* Actions */}
                <div className="flex gap-3 pt-2">
                  <button
                    onClick={() => setShowModal(false)}
                    className="flex-1 py-2.5 rounded-lg border border-slate-700 text-slate-400 hover:text-slate-300 text-sm transition-colors"
                  >{tr(" Cancel ")}</button>
                  <button
                    onClick={handleCreate}
                    disabled={!newName.trim()}
                    className="flex-1 py-2.5 rounded-lg bg-accent hover:bg-accent-dim text-slate-950 font-medium text-sm transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
                  >{tr(" Create ")}</button>
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
