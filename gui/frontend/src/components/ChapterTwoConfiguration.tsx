import { useState, type ReactNode } from 'react'
import type { Locale } from '../content/curriculum'
import type { EducationProject } from '../services/education'
import { neuronStructure } from './NeuronNetwork'

interface Props {
  projects: EducationProject[]
  draft: EducationProject
  project: EducationProject
  locale: Locale
  disabled: boolean
  onReuse: (source: EducationProject) => void
  children: ReactNode
}

export default function ChapterTwoConfiguration({ projects, draft, project, locale, disabled, onReuse, children }: Props) {
  const t = (fr: string, en: string) => locale === 'fr' ? fr : en
  const [selected, setSelected] = useState('')
  const sources = [
    ...(draft.graph.nodes.length ? [{ key: 'draft', project: draft, label: `${draft.name || t('Brouillon du chapitre 1', 'Chapter 1 draft')} · ${t('ce navigateur', 'this browser')}` }] : []),
    ...projects.filter(item => item.chapter_id === '01' && item.graph.nodes.length).map(item => ({ key: item.id!, project: item, label: item.name || item.id! })),
  ]
  const source = sources.find(item => item.key === selected)?.project
  const configured = project.graph.nodes.length > 0
  const structure = neuronStructure(project.graph)
  const dataset = ({ mnist: 'MNIST', fashion_mnist: 'Fashion-MNIST', digits: t('Chiffres 8 × 8', 'Digits 8 × 8'), circles: t('Cercles 2D', '2D circles') } as Record<string, string>)[String(project.task.dataset)]
  const control = 'rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100'

  return <section className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
    <h3 className="font-semibold">{t('Architecture et données', 'Architecture and data')}</h3>
    <p className="mt-2 text-sm text-slate-300">{t('Reprendre une configuration du chapitre 1, puis choisir les réglages de l’entraînement ci-dessous. Les poids seront initialisés à nouveau avec la graine choisie.', 'Reuse a chapter 1 configuration, then choose the training settings below. Weights will be initialized again using the selected seed.')}</p>
    <div className="mt-3 flex items-end gap-3">
      <label className="min-w-60 flex-1 text-xs text-slate-400">{t('Configuration du chapitre 1', 'Chapter 1 configuration')}
        <select aria-label={t('Configuration du chapitre 1', 'Chapter 1 configuration')} value={selected} disabled={disabled || !sources.length} onChange={event => setSelected(event.target.value)} className={`${control} mt-1 w-full`}>
          <option value="">{t('Choisir une configuration…', 'Choose a configuration…')}</option>
          {sources.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}
        </select>
      </label>
      <button disabled={disabled || !source} className={`${control} border-cyan-800 disabled:opacity-40`} onClick={() => source && onReuse(source)}>{t('Reprendre cette configuration', 'Reuse this configuration')}</button>
    </div>
    {!sources.length && <p className="mt-2 text-xs text-slate-400">{t('Aucune configuration du chapitre 1 disponible. L’éditeur ci-dessous permet de définir l’architecture et les données.', 'No chapter 1 configuration is available. Use the editor below to define the architecture and data.')}</p>}
    {configured && <div aria-label={t('Configuration active', 'Active configuration')} className="mt-4 rounded-lg bg-slate-950 p-3">
      <p className="text-xs text-cyan-200">{t('Configuration active', 'Active configuration')} · {dataset || t('Données à choisir', 'Choose data')} · {t('Graine', 'Seed')} {String(project.training.seed ?? '—')}</p>
      <ol aria-label={t('Architecture résumée', 'Architecture summary')} className="mt-2 flex flex-wrap items-center gap-2 text-xs text-slate-300">
        {structure.nodes.map((node, index) => <li key={node.id} className="flex items-center gap-2">{index > 0 && (structure.edges.some(edge => edge.source === structure.nodes[index - 1].id && edge.target === node.id) ? <span role="img" aria-label={t('Connexion','Connection')}>→</span> : <span aria-hidden="true">·</span>)}<span className="rounded border border-slate-700 px-2 py-1">{node.kind === 'input' ? `${t('Entrée', 'Input')} ${node.params.features ?? '?'}` : node.kind === 'linear' ? `${node.params.in_features ?? '?'} → ${node.params.out_features ?? '?'}` : node.kind === 'activation' ? String(node.params.name || '?') : `Dropout ${node.params.p ?? '?'}`}</span></li>)}
      </ol>
      {!structure.chain && <p className="mt-2 text-xs text-amber-200">{t('Vérifier les connexions dans l’éditeur.', 'Check the connections in the editor.')}</p>}
      <p className="mt-2 text-xs text-slate-400">{t('Normalisation', 'Normalization')} : {project.task.normalization === 'unit' ? t('Échelle unité', 'Unit scale') : project.task.normalization === 'none' ? t('Aucune', 'None') : '—'} · {t('Fraction entraînement', 'Training fraction')} {String(project.task.train_fraction ?? '—')} · {t('Fraction validation', 'Validation fraction')} {String(project.task.validation_fraction ?? '—')}</p>
    </div>}
    <details className="mt-4">
      <summary className="cursor-pointer text-sm text-cyan-200">{t('Modifier l’architecture et les données', 'Edit architecture and data')}</summary>
      <div className="mt-3 space-y-3">{children}</div>
    </details>
  </section>
}
